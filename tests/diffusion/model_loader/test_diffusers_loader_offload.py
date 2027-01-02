# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.config.load import LoadConfig
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

from tests.diffusion.offloader.helpers import DummyStream
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import (
    DiffusersPipelineLoader,
    _is_offline_quantized_checkpoint,
)
from vllm_omni.diffusion.offloader.layerwise_backend import LayerwiseOffloadHook
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
from vllm_omni.diffusion.offloader.prebound_storage import get_prebound_storage
from vllm_omni.quantization.factory import build_quant_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    ("prefix", "should_prebind"),
    [("text_encoder.", True), ("text_encoder", True), ("", False), (".", False)],
)
def test_loader_prebinds_encoder_storage_for_layerwise_hook(tmp_path: Path, prefix: str, should_prebind: bool) -> None:
    class Pipeline(nn.Module):
        _offload_plan = OffloadPlan(encoder_block_attrs={"text_encoder": ("layers",)})

    model = Pipeline()
    first = nn.Linear(2, 2, bias=False)
    second = nn.Linear(2, 2, bias=False)
    model.text_encoder = nn.Module()
    model.text_encoder.layers = nn.ModuleList([first, second])
    source = DiffusersPipelineLoader.ComponentSource(str(tmp_path), None, None, prefix=prefix)
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        diffusion_offload_config={
            "mode": "layer",
            "components": ["text_encoder"],
            "pin_memory": False,
            "low_cpu_mem_usage": True,
        },
    )
    loader = DiffusersPipelineLoader(LoadConfig(), config)
    original_ptr = second.weight.data_ptr()

    loader._prebind_encoder_storage(model, sources=(source,))

    prebound = get_prebound_storage(second)
    if not should_prebind:
        assert prebound is None
        assert get_prebound_storage(first) is None
        assert second.weight.data_ptr() == original_ptr
        return

    assert prebound is not None
    assert get_prebound_storage(first) is not None
    weights = torch.arange(4, dtype=second.weight.dtype).reshape_as(second.weight)
    with torch.no_grad():
        second.weight.copy_(weights)
    hook = LayerwiseOffloadHook(second, torch.device("cpu"), stream=DummyStream(), pin_memory=False)
    hook.initialize_hook(first)

    assert hook.dtype_cpu_flattened_weights is prebound.flats
    assert get_prebound_storage(second) is None
    hook.restore_next_block()
    assert torch.equal(second.weight, weights)


@pytest.mark.parametrize(
    "attrs,expected",
    [
        ({"data_type": "mx_fp"}, True),
        ({"is_checkpoint_quantized": True}, True),
        ({"is_checkpoint_fp8_serialized": True}, True),
        ({"is_checkpoint_nvfp4_serialized": True}, True),
        ({}, False),
        ({"is_checkpoint_quantized": False}, False),
        ({"is_checkpoint_fp8_serialized": False}, False),
        ({"is_checkpoint_nvfp4_serialized": False}, False),
    ],
)
def test_offload_quant_checkpoint_detection(attrs, expected):
    assert _is_offline_quantized_checkpoint(SimpleNamespace(**attrs)) is expected


class _StopBeforeModelInitializationError(Exception):
    pass


@pytest.mark.parametrize(
    "quant_spec,load_device,expected_device",
    [
        pytest.param(
            {"quant_method": "modelopt", "quant_algo": "FP8", "ignore": []},
            "cpu",
            "cpu",
            id="modelopt-fp8-offload",
        ),
        pytest.param(
            {"quant_method": "modelopt", "quantization": {"quant_algo": "FP8"}},
            "cpu",
            "cpu",
            id="legacy-modelopt-fp8-offload",
        ),
        pytest.param(
            {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16},
            "cpu",
            "cpu",
            id="modelopt-nvfp4-offload",
        ),
        pytest.param(
            {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {"a": {"quant_algo": "FP8"}, "b": {"quant_algo": "NVFP4", "group_size": 16}},
            },
            "cpu",
            "cpu",
            id="modelopt-fp8-nvfp4-offload",
        ),
        pytest.param("fp8", "cpu", "cuda", id="online-fp8-offload"),
        pytest.param(None, "cpu", "cpu", id="unquantized-offload"),
        pytest.param(
            {"quant_method": "modelopt", "quant_algo": "FP8", "ignore": []},
            "cuda",
            "cuda",
            id="modelopt-fp8-resident",
        ),
    ],
)
def test_offload_model_initialization_device(monkeypatch, quant_spec, load_device, expected_device):
    loader = DiffusersPipelineLoader(
        LoadConfig(),
        od_config=SimpleNamespace(
            dtype=torch.float32,
            quantization_config=build_quant_config(quant_spec),
            parallel_config=SimpleNamespace(use_hsdp=False),
        ),
    )

    def stop_before_model_initialization(load_format, target_device, custom_pipeline_name, *, is_hsdp):
        assert target_device == torch.device(expected_device)
        raise _StopBeforeModelInitializationError

    monkeypatch.setattr(loader, "_init_from_load_format", stop_before_model_initialization)
    with pytest.raises(_StopBeforeModelInitializationError):
        loader.load_model(load_device=load_device, device=torch.device("cuda"))


@pytest.mark.parametrize("algo", ["FP8", "NVFP4"])
def test_cpu_offload_stages_one_layer_at_a_time_for_marlin(monkeypatch, algo):
    config = OmniDiffusionConfig(
        model="",
        dtype=torch.float32,
        quantization_config={"quant_method": "modelopt", "quant_algo": algo, "group_size": 16, "ignore": []},
        enable_layerwise_offload=True,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config=config)
    device = torch.device("cuda:0")

    class PackedLayer(torch.nn.Module):
        weight_scale: torch.Tensor

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(8, dtype=torch.uint8), requires_grad=False)

        def to(self, device):
            # Avoid swapping FakeTensor parameters in Module._apply.
            self.weight = torch.nn.Parameter(self.weight.to(device), requires_grad=False)
            if hasattr(self, "weight_scale"):
                self.weight_scale = self.weight_scale.to(device)
            return self

    model = torch.nn.ModuleList([PackedLayer(), PackedLayer()])

    def load_weights(module):
        assert all(param.device.type == "cpu" for param in module.parameters())

    def repack(layer):
        assert layer.weight.device == device
        assert all(other.weight.device.type == "cpu" for other in model if other is not layer)
        layer.register_buffer("weight_scale", torch.empty(1, device=device))

    for layer in model:
        method = Mock(spec=QuantizeMethodBase)
        method.uses_meta_device = False
        method.process_weights_after_loading.side_effect = repack
        layer.quant_method = method

    monkeypatch.setattr(loader, "_init_from_load_format", lambda *args, **kwargs: model)
    monkeypatch.setattr(loader, "load_weights", load_weights)
    with FakeTensorMode(allow_non_fake_inputs=True):
        loader.load_model(load_device="cpu", device=device)
    for layer in model:
        assert layer.weight_scale.device == layer.weight.device == torch.device("cpu")
