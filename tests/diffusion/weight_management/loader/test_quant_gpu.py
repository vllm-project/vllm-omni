# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native CUDA FP8 methods match their unified final-storage materialization."""

import json
from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerTensorOnlineLinearMethod
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.loader.test_quant import QuantShardedPlan
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


class Fp8Layer(nn.Module):
    """Construct the real per-tensor method and its original vLLM parameter class."""

    def __init__(self, n, k):
        """Use a single nonsharded layer so the test needs one allocated GPU."""
        super().__init__()
        self.tp_size = 1
        self.input_size = k
        self.output_size = n
        self.bias = None
        self.quant_method = Fp8PerTensorOnlineLinearMethod()
        self.quant_method.create_weights(self, k, [n], k, n, torch.bfloat16, weight_loader=default_weight_loader)


class Fp8Pipeline(nn.Module):
    """Expose a real FP8 method through ordinary native Loader declarations."""

    def __init__(self, root, n, k):
        """Build the layer without reading its checkpoint payload."""
        super().__init__()
        self.part = Fp8Layer(n, k)
        declare_components(self, (ComponentDecl("dit", "dit", "part"),))
        declare_weights(self.part, sources=WeightSource(str(root), files=("model.safetensors",)))


@pytest.fixture
def native_config(tmp_path):
    """Initialize genuine native distributed state from a tiny local JSON config."""
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < 1:
        pytest.skip("requires one allocated CUDA device")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text(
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
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(config_dir),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            max_model_len=16,
            enforce_eager=True,
        )
    )
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=f"file://{tmp_path / 'dist'}",
        backend="nccl",
    )
    with set_current_vllm_config(config):
        initialize_model_parallel(tensor_model_parallel_size=1, backend="nccl")
    try:
        yield config
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("n,k", [(32, 32), (19, 23)])
@pytest.mark.parametrize("placement", ["host", "resident", "weight", "weight_scale", "meta"])
def test_native_fp8_outputs_and_runtime_match_legacy_processing(tmp_path, monkeypatch, native_config, n, k, placement):
    """Preserve native FP8 bytes, scale, padding and kernel/runtime attributes."""
    device = current_omni_platform.get_torch_device(0)
    values = (torch.arange(n * k).reshape(n, k) % 31 - 15).to(torch.bfloat16)
    save_file({"weight": values}, tmp_path / "model.safetensors")
    with set_current_vllm_config(native_config), set_default_torch_dtype(torch.bfloat16):
        baseline = Fp8Layer(n, k)
        baseline.weight = nn.Parameter(values.to(device), requires_grad=False)
        baseline.quant_method.process_weights_after_loading(baseline)
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    config = OmniDiffusionConfig(model=str(tmp_path), dtype=torch.bfloat16, enforce_eager=True)
    loader = UnifiedLoader(replace(make_startup_context(), od_config=config, vllm_config=native_config, device=device))
    monkeypatch.setattr(loader, "_construct", lambda: Fp8Pipeline(tmp_path, n, k))
    try:
        model, catalog = loader.build_structure()
        original = model.part.weight
        sharded = placement in ("weight", "weight_scale", "meta")
        plan = QuantShardedPlan(("part.weight", "part.weight_scale")) if sharded else None
        preflight = loader.preflight(catalog, plan)
        names = {entry.name for entry in preflight.expected_manifest.entries}
        storage = Storage(preflight.expected_manifest, names if placement != "resident" else set())
        if sharded:
            for entry in preflight.expected_manifest.entries:
                if entry.name != f"part.{placement}":
                    storage.views[entry.name] = torch.empty_strided(
                        entry.shape, entry.stride, dtype=entry.dtype, device="meta"
                    )
        read = preflight.reader_state._read
        reads = []

        def observed(file, header, *args):
            reads.append(header.name)
            return read(file, header, *args)

        monkeypatch.setattr(preflight.reader_state, "_read", observed)
        loader.write(model, storage, Transaction(storage))
        final = loader.finalize(model, storage)
        assert model.part.weight is original
        for name in ("weight", "weight_scale"):
            actual = getattr(model.part, name)
            expected = getattr(baseline, name)
            assert (
                actual.dtype == expected.dtype
                and actual.shape == expected.shape
                and actual.stride() == expected.stride()
            )
            if sharded and name != placement:
                assert actual.is_meta
            else:
                assert torch.equal(actual.detach().to(device).view(torch.uint8), expected.detach().view(torch.uint8))
        assert model.part.processed_weight_dims == baseline.processed_weight_dims == (0, 1)
        assert model.part.input_scale is baseline.input_scale is None
        assert model.part._already_called_process_weights_after_loading
        assert model.part.quant_method.fp8_linear.logical_output_size == n
        assert final.live("part.weight")[0] is model.part.weight
        assert set(storage.notes) == (names if placement != "resident" else set())
        assert reads == ([] if placement == "meta" else ["weight"])
    finally:
        loader.close()
        clear_process_weight_backend(owner=owner)


class Fp8SequencePipeline(nn.Module):
    """Two native layers sharing a component but no temporary storage."""

    def __init__(self, root):
        """Declare layer-ordered sources with both outputs owned by each layer."""
        super().__init__()
        self.part = nn.ModuleList([Fp8Layer(32, 32), Fp8Layer(32, 32)])
        declare_components(self, (ComponentDecl("dit", "dit", "part"),))
        declare_weights(self.part, sources=WeightSource(str(root), files=("model.safetensors",)))


def test_native_preweight_storage_expires_before_next_layer(tmp_path, monkeypatch, native_config):
    """Device preweights are freed while Loader rollback metadata remains alive."""
    from torch.multiprocessing.reductions import StorageWeakRef

    device = current_omni_platform.get_torch_device(0)
    values = (torch.arange(1024).reshape(32, 32) % 31 - 15).to(torch.bfloat16)
    save_file({"0.weight": values, "1.weight": values + 1}, tmp_path / "model.safetensors")
    refs: list[StorageWeakRef] = []
    process = Fp8PerTensorOnlineLinearMethod.process_weights_after_loading

    def observed(method, layer):
        """Observe native c10 storage lifetime without retaining a device allocation."""
        assert layer.weight.device.type == "cuda"
        assert all(reference.expired() for reference in refs)
        refs.append(StorageWeakRef(layer.weight.untyped_storage()))
        return process(method, layer)

    monkeypatch.setattr(Fp8PerTensorOnlineLinearMethod, "process_weights_after_loading", observed)
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    config = OmniDiffusionConfig(model=str(tmp_path), dtype=torch.bfloat16, enforce_eager=True)
    loader = UnifiedLoader(replace(make_startup_context(), od_config=config, vllm_config=native_config, device=device))
    monkeypatch.setattr(loader, "_construct", lambda: Fp8SequencePipeline(tmp_path))
    try:
        model, catalog = loader.build_structure()
        preflight = loader.preflight(catalog, None)
        iterate = preflight.reader_state.iter_tensors

        def observed_inputs(*args, **kwargs):
            """Check storage release before yielding the next layer to its loader."""
            for item in iterate(*args, **kwargs):
                assert all(reference.expired() for reference in refs)
                yield item

        monkeypatch.setattr(preflight.reader_state, "iter_tensors", observed_inputs)
        storage = Storage(preflight.expected_manifest, {entry.name for entry in preflight.expected_manifest.entries})
        loader.write(model, storage, Transaction(storage))
        assert len(refs) == 2 and all(reference.expired() for reference in refs)
        assert catalog.write_transient.quant_layer_bytes == values.nbytes
        loader.finalize(model, storage)
    finally:
        loader.close()
        clear_process_weight_backend(owner=owner)


def test_native_meta_consumer_processes_without_payload_reads(tmp_path, monkeypatch, native_config):
    """The real native method initializes meta consumers without dummy device preweights."""
    device = current_omni_platform.get_torch_device(0)
    save_file({"weight": torch.ones(19, 23, dtype=torch.bfloat16)}, tmp_path / "model.safetensors")
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    config = OmniDiffusionConfig(model=str(tmp_path), dtype=torch.bfloat16, enforce_eager=True)
    loader = UnifiedLoader(replace(make_startup_context(), od_config=config, vllm_config=native_config, device=device))
    monkeypatch.setattr(loader, "_construct", lambda: Fp8Pipeline(tmp_path, 19, 23))
    try:
        model, catalog = loader.build_structure()
        preflight = loader.preflight(catalog, None)
        storage = Storage(preflight.expected_manifest, {entry.name for entry in preflight.expected_manifest.entries})
        storage.views = {
            entry.name: torch.empty_strided(entry.shape, entry.stride, dtype=entry.dtype, device="meta")
            for entry in preflight.expected_manifest.entries
        }

        def forbidden_read(*args):
            """A native meta consumer must never materialize source values."""
            raise AssertionError("native meta consumer read checkpoint payload")

        def forbidden_quant(*args, **kwargs):
            raise AssertionError("native meta consumer quantized dummy weights")

        from vllm import _custom_ops

        monkeypatch.setattr(_custom_ops, "scaled_fp8_quant", forbidden_quant)
        monkeypatch.setattr(preflight.reader_state, "_read", forbidden_read)
        loader.write(model, storage, Transaction(storage))
        assert model.part.weight.is_meta and model.part.weight_scale.is_meta
        assert model.part.weight.shape == (32, 32) and model.part.weight.stride() == (1, 32)
        assert model.part.processed_weight_dims == (0, 1)
        assert model.part.input_scale is None and model.part._already_called_process_weights_after_loading
        assert model.part.quant_method.fp8_linear.logical_output_size == 19
    finally:
        loader.close()
        clear_process_weight_backend(owner=owner)
