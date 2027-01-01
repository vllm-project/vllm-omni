# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native H3 mappings group lazy checkpoint descriptors before layerwise quantization."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.loader import test_quant as quant_fixtures
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.models.minimax_h3.encoder import (
    MiniMaxH3Qwen3VLEncoder,
    MiniMaxH3Qwen3VLMergedColumnParallelLinear,
    MiniMaxH3Qwen3VLQKVParallelLinear,
    MiniMaxH3Qwen3VLRowParallelLinear,
)
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.reader import NativeReader
from vllm_omni.quantization.factory import build_quant_config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
quant_loader = quant_fixtures.quant_loader


class EncoderPipeline(nn.Module):
    """Use native H3 mapper, fused-shard checks and original custom TP loaders."""

    def __init__(self, root):
        """Construct the smallest encoder subtree that exhibits checkpoint interleaving."""
        super().__init__()
        encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
        nn.Module.__init__(encoder)
        encoder._unified_weights = True
        encoder.quant_config = build_quant_config("fp8")
        encoder.text_model = nn.Module()
        encoder.text_model.layers = nn.ModuleList([nn.Module()])
        block = encoder.text_model.layers[0]
        block.self_attn = nn.Module()
        block.mlp = nn.Module()
        group = get_tp_group()
        block.self_attn.qkv_proj = MiniMaxH3Qwen3VLQKVParallelLinear(group, 4, 2, 1, 2, torch.float32)
        block.self_attn.o_proj = MiniMaxH3Qwen3VLRowParallelLinear(group, 4, 4, torch.float32)
        block.mlp.gate_up_proj = MiniMaxH3Qwen3VLMergedColumnParallelLinear(group, 4, 6, torch.float32)
        block.mlp.down_proj = MiniMaxH3Qwen3VLRowParallelLinear(group, 6, 4, torch.float32)
        for layer in (block.self_attn.qkv_proj, block.self_attn.o_proj, block.mlp.gate_up_proj, block.mlp.down_proj):
            layer.quant_method = quant_fixtures.TinyMethod()
        self.encoder = encoder
        declare_components(self, (ComponentDecl("text_encoder", "text_encoder", "encoder"),))
        declare_weights(encoder, sources=WeightSource(str(root), files=("model.safetensors",)))


def test_real_h3_encoder_groups_qkv_and_gate_up_lazy_sources(quant_loader, monkeypatch, tmp_path):
    """Lexical K/O/Q/V keys cannot allocate overlapping layer preweights."""
    root = Path(quant_loader.ctx.od_config.model)
    prefix = "model.language_model.layers.0."
    save_file(
        {
            prefix + "self_attn.k_proj.weight": torch.full((2, 4), 4.0),
            prefix + "self_attn.o_proj.weight": torch.full((4, 4), 8.0),
            prefix + "self_attn.q_proj.weight": torch.full((4, 4), 2.0),
            prefix + "self_attn.v_proj.weight": torch.full((2, 4), 6.0),
            prefix + "mlp.down_proj.weight": torch.full((4, 6), 14.0),
            prefix + "mlp.gate_proj.weight": torch.full((6, 4), 10.0),
            prefix + "mlp.up_proj.weight": torch.full((6, 4), 12.0),
        },
        root / "model.safetensors",
    )
    config = VllmConfig()
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=f"file://{tmp_path / 'dist'}",
        backend="gloo",
    )
    with set_current_vllm_config(config):
        initialize_model_parallel(backend="gloo")
    quant_loader.ctx = replace(quant_loader.ctx, vllm_config=config)
    monkeypatch.setattr(quant_loader, "_construct", lambda: EncoderPipeline(root))
    try:
        model, catalog = quant_loader.build_structure()
        preflight = quant_loader.preflight(catalog, None)
        iterate = preflight.reader_state.iter_tensors
        read = preflight.reader_state._read
        consumed: list[bool] = []
        payloads: list[str] = []

        def descriptors(*args, **kwargs):
            """Record full descriptor consumption without retaining checkpoint values."""
            yield from iterate(*args, **kwargs)
            consumed.append(True)

        def payload(file, header, *args):
            """Every payload read must occur after metadata-only source grouping."""
            assert consumed == [True]
            payloads.append(header.name)
            return read(file, header, *args)

        monkeypatch.setattr(preflight.reader_state, "iter_tensors", descriptors)
        monkeypatch.setattr(preflight.reader_state, "_read", payload)
        storage = Storage(preflight.expected_manifest, {entry.name for entry in preflight.expected_manifest.entries})
        quant_loader.write(model, storage, Transaction(storage))
        quant_loader.finalize(model, storage)
        block = model.encoder.text_model.layers[0]
        assert torch.equal(block.self_attn.qkv_proj.weight[0], torch.tensor([1, 1, 1, 1, 2, 2, 3, 3], dtype=torch.int8))
        assert torch.equal(block.mlp.gate_up_proj.weight[0], torch.tensor([5] * 6 + [6] * 6, dtype=torch.int8))
        assert torch.equal(block.self_attn.o_proj.weight, torch.full((4, 4), 4, dtype=torch.int8))
        assert torch.equal(block.mlp.down_proj.weight, torch.full((6, 4), 7, dtype=torch.int8))
        assert len(payloads) == 7 and len(set(payloads)) == 7
    finally:
        quant_loader.close()
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("unified,quantized", [(False, True), (False, False), (True, False)])
def test_other_h3_encoder_paths_keep_streaming_source_order(tmp_path, monkeypatch, unified, quantized):
    """Legacy and unquantized encoders consume each payload before requesting the next."""
    encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
    nn.Module.__init__(encoder)
    encoder._unified_weights = unified
    encoder.quant_config = build_quant_config("fp8") if quantized else None
    encoder.text_model = nn.Module()
    encoder.text_model.first = nn.Linear(1, 1, bias=False)
    encoder.text_model.second = nn.Linear(1, 1, bias=False)
    events: list[str] = []

    checkpoint = tmp_path / "model.safetensors"
    save_file(
        {
            "model.language_model.first.weight": torch.tensor([[1.0]]),
            "model.language_model.second.weight": torch.tensor([[2.0]]),
        },
        checkpoint,
    )
    with StructureContext() as context:
        reader = NativeReader(make_startup_context(), context.trap)
        try:
            reader.streams = (reader.resolve("", WeightSource(str(checkpoint))),)
            original_read = reader._read

            def read(file, header, plan):
                """Observe real payload materialization after yielding its descriptor."""
                events.append("read:" + header.name.split(".")[-2])
                return original_read(file, header, plan)

            monkeypatch.setattr(reader, "_read", read)

            def source():
                """Keep source iteration observable without constructing lazy internals."""
                for name, tensor in reader.iter_tensors():
                    events.append("source:" + name.split(".")[-2])
                    yield name, tensor

            with torch.no_grad():
                encoder.load_weights(source())
            context.check_violations()
        finally:
            reader.close()
    assert events == ["source:first", "read:first", "source:second", "read:second"]
    assert torch.equal(encoder.text_model.first.weight, torch.tensor([[1.0]]))
    assert torch.equal(encoder.text_model.second.weight, torch.tensor([[2.0]]))
