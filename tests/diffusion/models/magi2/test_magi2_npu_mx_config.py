# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check MAGI-2 online quantization routing without loading a checkpoint or accelerator."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.magi2 import modeling, weight_loading
from vllm_omni.diffusion.models.magi2.configuration import Magi2Config, Magi2MoEConfig
from vllm_omni.quantization import build_quant_config

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

_MXFP8 = {"transformer": {"method": "mxfp8"}}
_MIXED = {"transformer": {"method": "mxfp4"}, "transformer.shared_experts": {"method": "mxfp8"}}


def test_mx_layout_must_be_supported_and_unambiguous():
    with pytest.raises(ValueError, match="Unknown MAGI-2 NPU MX"):
        Magi2MoEConfig(npu_precision_mode="mxfp4")
    with pytest.raises(ValueError, match="another expert weight layout"):
        Magi2MoEConfig(npu_precision_mode="mxfp8", online_mxfp8=True)


def _platform(monkeypatch, name):
    platform = SimpleNamespace(
        is_npu=lambda: name == "npu",
        is_xpu=lambda: name == "xpu",
        is_cuda=lambda: name == "cuda",
        is_musa=lambda: name == "musa",
    )
    monkeypatch.setattr(weight_loading, "current_omni_platform", platform)


def _config(spec, **kwargs):
    kwargs.setdefault("enable_distributed_layerwise_offload", True)
    kwargs.setdefault("dlo_use_allgather", False)
    return SimpleNamespace(
        dtype=torch.bfloat16,
        parallel_config=SimpleNamespace(ulysses_degree=8, sequence_parallel_size=8, tensor_parallel_size=1),
        quantization_config=build_quant_config(spec),
        **kwargs,
    )


def _moe_config(monkeypatch, config):
    # Capture the effective configuration at the transformer boundary, before any device allocation.
    monkeypatch.setattr(modeling, "Magi2Transformer", lambda config, parallel_config: SimpleNamespace(config=config))
    return weight_loading.build_base_transformer(Magi2Config(), config).config.moe


@pytest.mark.parametrize("spec, mode", [(_MXFP8, "mxfp8"), (_MIXED, "mxfp4_mxfp8")])
@pytest.mark.parametrize("resident", [0, 8])
def test_npu_online_mx_uses_rank_local_loader(monkeypatch, spec, mode, resident):
    _platform(monkeypatch, "npu")
    config = _config(spec, dlo_resident_layers=resident)
    assert weight_loading.Magi2WeightsMixin.supports_cpu_load_with_online_quantization(
        config.quantization_config, torch.device("cpu")
    )
    weight_loading.validate_base_weights(config)
    assert weight_loading.flashinfer_precision(config) is None
    moe = _moe_config(monkeypatch, config)
    assert moe.npu_precision_mode == mode
    assert not (moe.online_fp8 or moe.online_mxfp8 or moe.stage_experts_on_cpu)


@pytest.mark.parametrize(
    "spec",
    [
        {"transformer": {"method": "mxfp4"}},
        {"transformer.shared_experts": {"method": "mxfp8"}},
        {**_MIXED, "transformer": {"method": "mxfp8"}},
        {**_MIXED, "transformer.shared_experts": {"method": "mxfp4"}},
        {**_MIXED, "transformer.linear_qkv": {"method": "mxfp8"}},
        {**_MIXED, "transformer": {"method": "mxfp4", "w4a8_fallback_steps": [1]}},
        {**_MIXED, "transformer.shared_experts": {"method": "mxfp8", "ignored_layers": ["linear_proj"]}},
        {"transformer": {"method": "mxfp8", "is_checkpoint_mxfp8_serialized": True}},
    ],
)
def test_npu_rejects_unsupported_mx_specs(monkeypatch, spec):
    _platform(monkeypatch, "npu")
    config = _config(spec)
    with pytest.raises(ValueError, match="MAGI-2"):
        weight_loading.validate_base_weights(config)


@pytest.mark.parametrize(
    "options, error",
    [
        ({"enable_distributed_layerwise_offload": False}, "pinned rank-local"),
        ({"pin_cpu_memory": False}, "pinned rank-local"),
        ({"dlo_use_allgather": True}, "dlo-no-use-allgather"),
        ({"host_weight_runtime_mode": "restore"}, "HWR"),
        ({"weight_transfer_config": object()}, "weight updates"),
    ],
)
def test_npu_mx_rejects_incompatible_placement(monkeypatch, options, error):
    _platform(monkeypatch, "npu")
    with pytest.raises(ValueError, match=error):
        weight_loading.validate_base_weights(_config(_MIXED, **options))


def test_xpu_mxfp8_still_uses_the_xpu_expert_path(monkeypatch):
    _platform(monkeypatch, "xpu")
    config = _config(_MXFP8, enable_distributed_layerwise_offload=False)
    weight_loading.validate_base_weights(config)
    moe = _moe_config(monkeypatch, config)
    assert moe.online_mxfp8 and moe.npu_precision_mode is None
    with pytest.raises(ValueError, match="does not support offload"):
        weight_loading.validate_base_weights(_config(_MXFP8))


def test_cuda_mxfp8_still_requires_the_flashinfer_spec(monkeypatch):
    _platform(monkeypatch, "cuda")
    with pytest.raises(ValueError, match="requires XPU or NPU"):
        weight_loading.validate_base_weights(_config(_MXFP8))
    config = _config({"moe": "mxfp8"})
    weight_loading.validate_base_weights(config)
    assert weight_loading.flashinfer_precision(config) == "mxfp8"
    moe = _moe_config(monkeypatch, config)
    assert moe.stage_experts_on_cpu and not moe.online_mxfp8 and moe.npu_precision_mode is None


@pytest.mark.parametrize("platform", ["cuda", "xpu", "musa"])
def test_npu_mixed_override_stays_platform_specific(monkeypatch, platform):
    _platform(monkeypatch, platform)
    with pytest.raises(ValueError, match="MAGI-2"):
        weight_loading.validate_base_weights(_config(_MIXED))


@pytest.mark.parametrize("platform", ["cuda", "npu", "xpu", "musa"])
def test_diffusion_fp8_still_quantizes_only_routed_weights(monkeypatch, platform):
    _platform(monkeypatch, platform)
    config = _config({"transformer": {"method": "fp8"}})
    weight_loading.validate_base_weights(config)
    moe = _moe_config(monkeypatch, config)
    assert moe.online_fp8 and not moe.online_mxfp8 and moe.npu_precision_mode is None
