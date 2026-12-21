# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.config.load import LoadConfig
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import (
    DiffusersPipelineLoader,
    _is_offline_quantized_checkpoint,
)
from vllm_omni.diffusion.offloader.config import resolve_offload
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
from vllm_omni.quantization.factory import build_quant_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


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


class _TrackedLeaf(torch.nn.Module):
    def __init__(self, shape: tuple[int, ...] = (4, 4), *, device: str = "cpu"):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(shape, dtype=torch.float32, device=device), requires_grad=False)
        self.move_history: list[torch.device] = []

    def to(self, device):
        target = torch.device(device)
        self.move_history.append(target)
        self.weight = torch.nn.Parameter(self.weight.to(target), requires_grad=False)
        return self


class _StackedComponent(torch.nn.Module):
    def __init__(self, attr_name: str, *, num_blocks: int = 2, device: str = "cpu"):
        super().__init__()
        blocks = torch.nn.ModuleList([_TrackedLeaf(device=device) for _ in range(num_blocks)])
        setattr(self, attr_name, blocks)
        self._blocks_attr = attr_name
        self.head = _TrackedLeaf(device=device)

    def to(self, device):
        for block in getattr(self, self._blocks_attr):
            block.to(device)
        self.head.to(device)
        return self


class _MixedOffloadPipeline(torch.nn.Module):
    _dit_modules = ["transformer"]
    _encoder_modules = ["text_encoder"]
    _vae_modules = ["vae"]
    _offload_plan = OffloadPlan(
        block_attrs={"transformer": ("blocks",)},
        encoder_block_attrs={"text_encoder": ("layers",)},
    )

    def __init__(self, *, dit_device: str = "cpu", vae_device: str = "cpu"):
        super().__init__()
        self.transformer = _StackedComponent("blocks", device=dit_device)
        self.text_encoder = _StackedComponent("layers")
        self.vae = _TrackedLeaf(device=vae_device)


def _run_load_model_with_pipeline(
    monkeypatch,
    loader: DiffusersPipelineLoader,
    pipeline: _MixedOffloadPipeline,
    device: torch.device,
    *,
    on_load_weights: Callable[[_MixedOffloadPipeline], None] | None = None,
) -> dict[str, torch.device]:
    seen_devices: dict[str, torch.device] = {}

    def fake_load_weights(module):
        seen_devices["dit"] = module.transformer.head.weight.device
        seen_devices["vae"] = module.vae.weight.device
        seen_devices["te"] = module.text_encoder.head.weight.device
        if on_load_weights is not None:
            on_load_weights(module)

    def init_pipeline(
        load_format: str,
        target_device: torch.device,
        custom_pipeline_name: object,
        *,
        is_hsdp: bool = False,
    ) -> torch.nn.Module:
        return pipeline

    monkeypatch.setattr(loader, "_init_from_load_format", init_pipeline)
    monkeypatch.setattr(loader, "load_weights", fake_load_weights)
    loader.load_model(load_device="cpu", device=device)
    return seen_devices


def test_preplace_resident_components_for_text_encoder_offload(monkeypatch):
    config = OmniDiffusionConfig(
        model="",
        dtype=torch.float32,
        diffusion_offload_config={"mode": "layer", "components": ["text_encoder"]},
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config=config)
    device = torch.device("cuda:0")

    with FakeTensorMode(allow_non_fake_inputs=True):
        pipeline = _MixedOffloadPipeline()
        preplaced_method = Mock(spec=QuantizeMethodBase)
        preplaced_method.uses_meta_device = False
        preplaced_postprocess_devices: list[torch.device] = []
        preplaced_method.process_weights_after_loading.side_effect = lambda mod: preplaced_postprocess_devices.append(
            mod.weight.device
        )
        pipeline.transformer.head.quant_method = preplaced_method

        untouched_method = Mock(spec=QuantizeMethodBase)
        untouched_method.uses_meta_device = False
        untouched_postprocess_devices: list[torch.device] = []
        untouched_method.process_weights_after_loading.side_effect = lambda mod: untouched_postprocess_devices.append(
            mod.weight.device
        )
        pipeline.text_encoder.head.quant_method = untouched_method

        def materialize_untouched_on_device(mod: _MixedOffloadPipeline) -> None:
            mod.text_encoder.head.weight = torch.nn.Parameter(
                torch.empty((4, 4), dtype=torch.float32, device=device),
                requires_grad=False,
            )

        seen_devices = _run_load_model_with_pipeline(
            monkeypatch,
            loader,
            pipeline,
            device,
            on_load_weights=materialize_untouched_on_device,
        )

        assert seen_devices == {
            "dit": device,
            "vae": device,
            "te": torch.device("cpu"),
        }
        assert preplaced_postprocess_devices == [device]
        assert pipeline.transformer.head.move_history == [device]
        assert untouched_postprocess_devices == [torch.device("cpu")]
        assert pipeline.text_encoder.head.move_history == [torch.device("cpu"), device]
        assert pipeline.text_encoder.head.weight.device == device

        direct_leaf = _TrackedLeaf(device="cuda:0")
        direct_method = Mock(spec=QuantizeMethodBase)
        direct_method.uses_meta_device = False
        direct_postprocess_devices: list[torch.device] = []
        direct_method.process_weights_after_loading.side_effect = lambda mod: direct_postprocess_devices.append(
            mod.weight.device
        )
        direct_leaf.quant_method = direct_method

        loader._process_weights_after_loading(direct_leaf, torch.device("cpu"))

        assert direct_postprocess_devices == [torch.device("cpu")]
        assert direct_leaf.move_history == [torch.device("cpu"), device]
        assert direct_leaf.weight.device == device


def test_preplace_resident_components_for_dit_offload(monkeypatch):
    config = OmniDiffusionConfig(
        model="",
        dtype=torch.float32,
        diffusion_offload_config={"mode": "layer", "components": ["dit"]},
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config=config)
    device = torch.device("cuda:0")

    with FakeTensorMode(allow_non_fake_inputs=True):
        pipeline = _MixedOffloadPipeline()
        seen_devices = _run_load_model_with_pipeline(monkeypatch, loader, pipeline, device)

        assert seen_devices == {
            "dit": torch.device("cpu"),
            "vae": device,
            "te": device,
        }


def test_preplace_skips_model_level_offload(monkeypatch):
    config = OmniDiffusionConfig(
        model="",
        dtype=torch.float32,
        diffusion_offload_config={"mode": "module", "components": ["text_encoder"]},
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config=config)
    device = torch.device("cuda:0")

    with FakeTensorMode(allow_non_fake_inputs=True):
        pipeline = _MixedOffloadPipeline()
        seen_devices = _run_load_model_with_pipeline(monkeypatch, loader, pipeline, device)

        assert seen_devices == {
            "dit": torch.device("cpu"),
            "vae": torch.device("cpu"),
            "te": torch.device("cpu"),
        }


def test_preplace_skips_meta_shared_and_planned_components():
    config = OmniDiffusionConfig(
        model="",
        dtype=torch.float32,
        diffusion_offload_config={"mode": "layer", "components": ["text_encoder"]},
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config=config)
    device = torch.device("cuda:0")
    resolved = resolve_offload(config)

    with FakeTensorMode(allow_non_fake_inputs=True):
        pipeline = _MixedOffloadPipeline(dit_device="meta")
        pipeline.vae.weight = pipeline.text_encoder.head.weight
        placed = loader._preplace_resident_components(
            pipeline,
            device=device,
            target_device=torch.device("cpu"),
            resolved_offload=resolved,
            offload_after_quant=False,
        )
        assert placed == ()
        assert pipeline.transformer.head.weight.device == torch.device("meta")
        assert pipeline.vae.weight.device == torch.device("cpu")

        pipeline_planned = _MixedOffloadPipeline()
        placed_planned = loader._preplace_resident_components(
            pipeline_planned,
            device=device,
            target_device=torch.device("cpu"),
            resolved_offload=resolved,
            offload_after_quant=False,
            planned_source_prefixes=("transformer.",),
        )
        assert placed_planned == (pipeline_planned.vae,)
        assert pipeline_planned.transformer.head.weight.device == torch.device("cpu")
        assert pipeline_planned.vae.weight.device == device

        pipeline_root_planned = _MixedOffloadPipeline()
        placed_root = loader._preplace_resident_components(
            pipeline_root_planned,
            device=device,
            target_device=torch.device("cpu"),
            resolved_offload=resolved,
            offload_after_quant=False,
            planned_source_prefixes=("",),
        )
        assert placed_root == ()
        assert pipeline_root_planned.transformer.head.weight.device == torch.device("cpu")
        assert pipeline_root_planned.vae.weight.device == torch.device("cpu")


def test_preplace_skips_real_storage_view_aliased_with_offloaded_component():
    config = OmniDiffusionConfig(
        model="",
        dtype=torch.float32,
        diffusion_offload_config={"mode": "layer", "components": ["text_encoder"]},
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config=config)
    resolved = resolve_offload(config)
    pipeline = _MixedOffloadPipeline(dit_device="meta")
    shared_backing = torch.zeros(16, dtype=torch.float32)
    pipeline.text_encoder.head.weight = torch.nn.Parameter(shared_backing.view(4, 4), requires_grad=False)
    pipeline.vae.weight = torch.nn.Parameter(shared_backing.view(4, 4), requires_grad=False)
    assert id(pipeline.vae.weight) != id(pipeline.text_encoder.head.weight)
    assert pipeline.vae.weight.untyped_storage().data_ptr() == (
        pipeline.text_encoder.head.weight.untyped_storage().data_ptr()
    )

    placed = loader._preplace_resident_components(
        pipeline,
        device=torch.device("cuda:0"),
        target_device=torch.device("cpu"),
        resolved_offload=resolved,
        offload_after_quant=False,
    )
    assert placed == ()
    assert pipeline.vae.weight.device == torch.device("cpu")
    assert pipeline.vae.move_history == []
