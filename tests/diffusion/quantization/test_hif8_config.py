# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the HiFloat8 (HiF8) quantization config (CPU only, no NPU required).

Coverage:
- DiffusionHif8Config name / class methods and from_config roundtrips
- The is_layer_skipped_hif8 layer-scope rules as a prefix table
- get_quant_method dispatch (allowlisted layers stay unquantized)
- Factory registration
- The per-tensor weight scale anchor (amax / 15)
- Device and anchor validation
- Weight encoding and post-load processing against a stubbed torch_npu
"""

import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from torch.nn import Module
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.factory import SUPPORTED_QUANTIZATION_METHODS
from vllm_omni.quantization.hif8_config import (
    HIF8_ANCHOR,
    DiffusionHif8Config,
    Hif8OnlineLinearMethod,
    _hif8_encode,
    _hif8_scale,
    _validate_hif8_device,
    is_layer_skipped_hif8,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _npu_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)


@pytest.fixture(autouse=True)
def _tp_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    """``ModelWeightParameter`` reads the TP rank and world size when it is built; a unit test has no group."""
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1)


@pytest.fixture(autouse=True)
def _clear_device_cache() -> None:
    """The device check runs once per process; a test must not see the previous test's device."""
    _validate_hif8_device.cache_clear()


def test_get_name() -> None:
    assert DiffusionHif8Config.get_name() == "hif8"
    assert DiffusionHif8Config().get_name() == "hif8"
    assert DiffusionHif8Config.get_supported_act_dtypes() == [torch.bfloat16]
    assert DiffusionHif8Config.get_min_capability() == 80
    assert DiffusionHif8Config.get_config_filenames() == []


def test_from_config_defaults() -> None:
    config = DiffusionHif8Config.from_config({})

    assert config.quantization_config == {"transformer": {"method": "hif8"}}
    assert config.anchor == HIF8_ANCHOR == 15.0
    assert config.drop_bf16_weight is True


def test_from_config_overrides_roundtrip() -> None:
    raw = {
        "quantization_config": {"transformer": {"method": "hif8"}},
        "anchor": 7.0,
        "drop_bf16_weight": False,
    }

    config = DiffusionHif8Config.from_config(raw)

    assert config.quantization_config == raw["quantization_config"]
    assert config.anchor == 7.0
    assert config.drop_bf16_weight is False
    assert config.to_dict() == raw
    assert DiffusionHif8Config.from_dict(config.to_dict()).to_dict() == raw


def test_factory_builds_hif8() -> None:
    config = build_quant_config("hif8")

    assert isinstance(config, DiffusionHif8Config)
    assert config.get_name() == "hif8"
    assert "hif8" in SUPPORTED_QUANTIZATION_METHODS

    with_anchor = build_quant_config({"method": "hif8", "anchor": 7.0})
    assert isinstance(with_anchor, DiffusionHif8Config)
    assert with_anchor.anchor == 7.0


@pytest.mark.parametrize(
    ("prefix", "quantized"),
    [
        ("transformer.blocks.0.attn.qkv_proj", True),
        ("transformer.blocks.0.attn.out_proj", True),
        ("transformer.blocks.0.mlp.fc1", True),
        ("transformer.blocks.0.mlp.fc2", True),
        ("blocks.0.attn.qkv_proj", True),
        ("blocks.49.mlp.fc2", True),
        ("transformer.blocks.0.adaln", False),
        ("blocks.0.adaln", False),
        ("transformer.blocks.0.attn.to_q", False),
        ("blocks.0.adaln.qkv_proj", False),
        ("transformer.blocks.0.time_embedder.fc1", False),
        ("transformer.blocks.0.patch_embed.fc2", False),
        ("transformer.final_layer", False),
        ("transformer.final_layer.linear", False),
        ("text_encoder.blocks.0.attn.qkv_proj", False),
        ("vae.encoder.conv_in", False),
        ("xblocks.0.attn.qkv_proj", False),
    ],
)
def test_layer_scope(prefix: str, quantized: bool) -> None:
    assert is_layer_skipped_hif8(prefix) is not quantized


def test_get_quant_method_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_torch_npu(monkeypatch)
    config = DiffusionHif8Config()
    layer = Mock(spec=LinearBase)

    method = config.get_quant_method(layer, "blocks.0.attn.qkv_proj")
    assert isinstance(method, Hif8OnlineLinearMethod)
    assert method.anchor == HIF8_ANCHOR

    skipped = config.get_quant_method(layer, "transformer.final_layer.linear")
    assert isinstance(skipped, UnquantizedLinearMethod)


def test_get_quant_method_rejects_non_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)

    with pytest.raises(NotImplementedError):
        DiffusionHif8Config().get_quant_method(Mock(spec=LinearBase), "blocks.0.attn.qkv_proj")


@pytest.mark.parametrize("device_name", ["Ascend910B3", "Ascend910_9391", "Ascend310P3"])
def test_get_quant_method_rejects_unsupported_device(monkeypatch: pytest.MonkeyPatch, device_name: str) -> None:
    _stub_torch_npu(monkeypatch, device_name=device_name)

    with pytest.raises(NotImplementedError, match="950PR/950DT"):
        DiffusionHif8Config().get_quant_method(Mock(spec=LinearBase), "blocks.0.attn.qkv_proj")


@pytest.mark.parametrize("device_name", ["Ascend950PR_9581", "Ascend950DT_9582"])
def test_get_quant_method_accepts_supported_device(monkeypatch: pytest.MonkeyPatch, device_name: str) -> None:
    _stub_torch_npu(monkeypatch, device_name=device_name)

    method = DiffusionHif8Config().get_quant_method(Mock(spec=LinearBase), "blocks.0.attn.qkv_proj")

    assert isinstance(method, Hif8OnlineLinearMethod)


def test_from_config_rejects_fractional_anchor() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        DiffusionHif8Config(anchor=7.5)
    with pytest.raises(ValueError, match="positive integer"):
        DiffusionHif8Config.from_config({"anchor": 7.5})


@pytest.mark.parametrize("anchor", [0, 0.5, -15.0, float("inf"), float("nan")])
def test_from_config_rejects_invalid_anchor(anchor: float) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        DiffusionHif8Config.from_config({"anchor": anchor})


def test_hif8_scale_is_amax_over_anchor() -> None:
    weight = torch.tensor([[1.5, -3.0], [0.0, 2.0]], dtype=torch.bfloat16)

    scale = _hif8_scale(weight)

    assert scale.dtype == torch.float32
    assert float(scale) == pytest.approx(3.0 / 15.0)
    assert float(_hif8_scale(weight, anchor=7.5)) == pytest.approx(3.0 / 7.5)


@pytest.mark.parametrize(
    "weight",
    [torch.zeros(4, 4), torch.full((2, 2), float("inf")), torch.full((2, 2), float("nan"))],
)
def test_hif8_scale_guards_zero_and_non_finite(weight: torch.Tensor) -> None:
    assert float(_hif8_scale(weight)) == pytest.approx(1.0 / HIF8_ANCHOR)


def test_create_weights_accepts_positional_dimensions() -> None:
    """vLLM's ReplicatedLinear calls create_weights positionally."""
    method = Hif8OnlineLinearMethod(DiffusionHif8Config())
    layer = Module()
    layer.quant_method = method

    method.create_weights(layer, 8, [16], 8, 16, torch.bfloat16, weight_loader=None)

    assert layer.quant_method is method
    assert layer.weight.shape == (16, 8)
    assert layer.weight_scale.shape == (1,)


def _stub_torch_npu(
    monkeypatch: pytest.MonkeyPatch,
    npu_quantize: Any = None,
    device_name: str = "Ascend950DT_9582",
) -> Any:
    """Register a minimal torch_npu stand-in so the lazy import inside the config resolves."""
    fake: Any = ModuleType("torch_npu")
    fake.hifloat8 = torch.uint8
    fake.npu_quantize = npu_quantize or (lambda x, scale, offset, dtype: torch.zeros_like(x, dtype=torch.uint8))
    fake.npu = SimpleNamespace(get_device_name=lambda device: device_name, current_device=lambda: 0)
    monkeypatch.setitem(sys.modules, "torch_npu", fake)
    return fake


def _make_layer(method: Hif8OnlineLinearMethod, weight: torch.Tensor) -> Module:
    layer = Module()
    layer.quant_method = method
    out_features, in_features = weight.shape
    method.create_weights(
        layer,
        input_size_per_partition=in_features,
        output_partition_sizes=[out_features],
        input_size=in_features,
        output_size=out_features,
        params_dtype=torch.bfloat16,
        weight_loader=None,
    )
    layer.weight.data.copy_(weight)
    return layer


def test_encode_transposes_weight_and_reshapes_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def npu_quantize(x, scale, offset, dtype):
        seen.update(x=x, scale=scale, offset=offset, dtype=dtype)
        return torch.zeros_like(x, dtype=torch.uint8)

    fake = _stub_torch_npu(monkeypatch, npu_quantize)

    encoded = _hif8_encode(torch.randn(8, 4, dtype=torch.bfloat16), torch.tensor(0.25))

    assert seen["x"].shape == (4, 8)
    assert seen["x"].is_contiguous()
    assert seen["scale"].shape == (1,)
    assert seen["offset"] is None
    assert seen["dtype"] is fake.hifloat8
    assert encoded.shape == (4, 8)
    assert encoded.dtype == torch.uint8


@pytest.mark.parametrize("drop_bf16_weight", [True, False])
def test_process_weights_after_loading(monkeypatch: pytest.MonkeyPatch, drop_bf16_weight: bool) -> None:
    _stub_torch_npu(monkeypatch)
    config = DiffusionHif8Config(drop_bf16_weight=drop_bf16_weight)
    method = config.get_quant_method(None, "blocks.0.attn.qkv_proj")
    weight = torch.tensor([[1.5, -3.0], [0.0, 2.0]], dtype=torch.bfloat16)
    layer = _make_layer(method, weight)

    method.process_weights_after_loading(layer)

    assert layer.hif8_weight.shape == (2, 2)
    assert layer.hif8_weight.dtype == torch.uint8
    assert float(layer.weight_scale) == pytest.approx(3.0 / 15.0)
    assert layer.weight.numel() == (0 if drop_bf16_weight else weight.numel())
    method.process_weights_after_loading(layer)
    assert layer.weight.numel() == (0 if drop_bf16_weight else weight.numel())


def test_apply_uses_per_tensor_activation_quantization(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    def npu_dynamic_quant(x, **kwargs):
        calls["dynamic_quant"] = kwargs
        return x.to(torch.uint8), torch.ones(1, dtype=torch.float32)

    def npu_quant_matmul(a_q, b_q, scale, **kwargs):
        calls["quant_matmul"] = (a_q, b_q, scale, kwargs)
        return torch.zeros(a_q.shape[0], b_q.shape[1], dtype=torch.bfloat16)

    fake = _stub_torch_npu(monkeypatch)
    fake.npu_dynamic_quant = npu_dynamic_quant
    fake.npu_quant_matmul = npu_quant_matmul

    method = Hif8OnlineLinearMethod(DiffusionHif8Config())
    layer = Module()
    layer.weight_scale = torch.nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
    layer.hif8_weight = torch.nn.Parameter(torch.zeros(8, 16, dtype=torch.uint8), requires_grad=False)

    out = method.apply(layer, torch.randn(2, 3, 8, dtype=torch.bfloat16), torch.ones(16, dtype=torch.bfloat16))

    dynamic_quant = calls["dynamic_quant"]
    assert dynamic_quant["quant_mode"] == "pertensor"
    assert dynamic_quant["dst_type_max"] == 15
    assert dynamic_quant["dst_type"] is fake.hifloat8
    assert dynamic_quant["smooth_scales"] is None
    assert dynamic_quant["group_index"] is None

    a_q, b_q, scale, matmul_kwargs = calls["quant_matmul"]
    assert a_q.shape == (6, 8)
    assert a_q.is_contiguous()
    assert b_q is layer.hif8_weight
    assert scale.dtype == torch.float32
    assert matmul_kwargs["pertoken_scale"] is not None
    assert matmul_kwargs["x1_dtype"] is fake.hifloat8
    assert matmul_kwargs["x2_dtype"] is fake.hifloat8
    assert matmul_kwargs["output_dtype"] is torch.bfloat16
    assert matmul_kwargs["bias"] is not None
    assert matmul_kwargs["bias"].dtype == torch.float32
    assert torch.equal(matmul_kwargs["bias"], torch.ones(16, dtype=torch.float32))

    assert out.shape == (2, 3, 16)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, torch.zeros(2, 3, 16, dtype=torch.bfloat16))

    method.apply(layer, torch.randn(2, 3, 8, dtype=torch.bfloat16))
    assert calls["quant_matmul"][3]["bias"] is None
