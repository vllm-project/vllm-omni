# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from tests.helpers.distributed import start_collective_workers
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.lora.loader import _apply_diffusers_lora_alpha_scaling, _prepare_lora_delta
from vllm_omni.diffusion.lora.manager import LoRABackend
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights, is_building_structure
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend
from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization.factory import build_quant_config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=2)]


class NativeFusionPipeline(nn.Module):
    def __init__(self, root):
        super().__init__()
        quant = build_quant_config("fp8")
        self.transformer = nn.ModuleList(
            [
                ColumnParallelLinear(32, 64, bias=False, params_dtype=torch.bfloat16, quant_config=quant),
                RowParallelLinear(
                    64, 32, bias=False, input_is_parallel=True, params_dtype=torch.bfloat16, quant_config=quant
                ),
            ]
        )
        if is_building_structure():
            declare_components(self, (ComponentDecl("dit", "dit", "transformer"),))
            declare_weights(self.transformer, sources=WeightSource(str(root), files=("model.safetensors",)))


def fusion_worker(rank, root, tp, placement):
    root = Path(root)
    device = current_omni_platform.get_torch_device(rank)
    current_omni_platform.set_device(device)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(root / "config"), dtype="bfloat16", skip_tokenizer_init=True, max_model_len=16, enforce_eager=True
        )
    )
    init_distributed_environment(
        world_size=tp, rank=rank, local_rank=rank, distributed_init_method=f"file://{root / 'dist'}", backend="nccl"
    )
    with set_current_vllm_config(config):
        initialize_model_parallel(tensor_parallel_size=tp, backend="nccl")
    owner = object()
    loader = None
    try:
        base = load_file(root / "model.safetensors")
        factors = _apply_diffusers_lora_alpha_scaling(load_file(root / "adapter.safetensors"))
        with set_current_vllm_config(config), set_default_torch_dtype(torch.bfloat16), torch.device(device):
            baseline = NativeFusionPipeline(root)
        for index, layer in enumerate(baseline.transformer):
            delta, _ = _prepare_lora_delta(factors, f"transformer.{index}", compute_device=device)
            fused = base[f"{index}.weight"].to(device) + delta
            layer.weight.weight_loader(layer.weight, fused)
            layer.quant_method.process_weights_after_loading(layer)
        del delta, fused, base, factors
        set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
        od_config = OmniDiffusionConfig(
            model=str(root),
            dtype=torch.bfloat16,
            enforce_eager=True,
            lora_path=str(root / "adapter.safetensors"),
            lora_backend=LoRABackend.DISTILL,
            parallel_config=DiffusionParallelConfig(tensor_parallel_size=tp),
        )
        ctx = replace(
            make_startup_context(rank=rank, world_size=tp), od_config=od_config, vllm_config=config, device=device
        )
        loader = UnifiedLoader(ctx)
        loader._construct = lambda: NativeFusionPipeline(root)
        model, catalog = loader.build_structure()
        preflight = loader.preflight(catalog, None)
        names = {entry.name for entry in preflight.expected_manifest.entries}
        storage = Storage(preflight.expected_manifest, names if placement == "host" else set())
        refs: list[StorageWeakRef] = []
        reads = []
        read = preflight.reader_state._read
        adapter_read = preflight.reader_state.read_adapter

        def observed(file, header, plan):
            if header.key.endswith(".weight") and "lora_" not in header.key:
                assert all(ref.expired() for ref in refs)
            reads.append((header.key, tuple(plan.meta.shape)))
            return read(file, header, plan)

        def observed_adapter(reference, target_device):
            result = adapter_read(reference, target_device)
            refs.append(StorageWeakRef(result.untyped_storage()))
            return result

        preflight.reader_state._read = observed
        preflight.reader_state.read_adapter = observed_adapter
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        assert refs and all(ref.expired() for ref in refs)
        for actual, expected in zip(model.transformer, baseline.transformer):
            for name in ("weight", "weight_scale"):
                left, right = getattr(actual, name), getattr(expected, name)
                assert (left.dtype, left.shape, left.stride()) == (right.dtype, right.shape, right.stride())
                assert torch.equal(left.detach().to(device).view(torch.uint8), right.detach().view(torch.uint8))
            assert actual.input_scale is expected.input_scale is None
            assert actual.processed_weight_dims == expected.processed_weight_dims
            assert (
                actual.quant_method.fp8_linear.logical_output_size
                == expected.quant_method.fp8_linear.logical_output_size
            )
        assert [key for key, _ in reads if key.endswith(".weight") and "lora_" not in key] == ["0.weight", "1.weight"]
        print(
            json.dumps(
                {
                    "rank": rank,
                    "tp": tp,
                    "placement": placement,
                    "reads": reads,
                    "adapter_scratch_bound": catalog.write_transient.adapter_delta_bytes,
                    "quant_preweight_bound": catalog.write_transient.quant_layer_bytes,
                }
            ),
            flush=True,
        )
    finally:
        if loader is not None:
            loader.close()
        clear_process_weight_backend(owner=owner)
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("placement", ["resident", "host"])
def test_fused_native_fp8_bytes_and_scales_at_tp1_and_tp2(tmp_path, tp, placement):
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < tp:
        pytest.skip("requires allocated CUDA devices")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "config.json").write_text(
        json.dumps(
            dict(
                model_type="llama",
                architectures=["LlamaForCausalLM"],
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=2,
                num_hidden_layers=1,
                num_key_value_heads=2,
                vocab_size=32,
                max_position_embeddings=32,
            )
        )
    )
    values = {
        f"{index}.weight": ((torch.arange(n * k).reshape(n, k) % 31 - 15) / 11).to(torch.bfloat16)
        for index, (n, k) in enumerate(((64, 32), (32, 64)))
    }
    factors = {}
    for index, (n, k) in enumerate(((64, 32), (32, 64))):
        factors[f"transformer.{index}.alpha"] = torch.tensor(3.7)
        factors[f"transformer.{index}.lora_A.weight"] = ((torch.arange(4 * k).reshape(4, k) % 7 - 3) / 17).to(
            torch.bfloat16
        )
        factors[f"transformer.{index}.lora_B.weight"] = ((torch.arange(n * 4).reshape(n, 4) % 11 - 5) / 19).to(
            torch.bfloat16
        )
    save_file(values, tmp_path / "model.safetensors")
    save_file(factors, tmp_path / "adapter.safetensors")
    start_collective_workers(fusion_worker, args=(str(tmp_path), tp, placement), nprocs=tp, device_kind="cuda")
