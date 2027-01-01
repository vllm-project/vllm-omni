# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for MXFP8 quantization config and linear method dispatch.

Coverage:
- DiffusionMXFP8Config.from_config roundtrips (CPU, no NPU required)
- get_quant_method dispatch (mocked platform)
- MXFPLinearMethodBase.apply() reshape skeleton (CPU)
- Weight / scale shape-transform arithmetic from process_weights_after_loading (CPU)
- build_quant_config integration
- MXFP8_QUANT_CONFIG structure as the auto-detection contract
- Offload-after-quant capability of the shared online-method mixin (CPU)
"""

import pytest
import torch
from pytest_mock import MockerFixture
from torch.nn import Module
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization import build_quant_config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

npu_available = pytest.mark.skipif(not current_omni_platform.is_npu(), reason="NPU platform not available")


# ---------------------------------------------------------------------------
# DiffusionMXFP8Config — from_config roundtrips
# ---------------------------------------------------------------------------


def test_mxfp8_config_get_name():
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    assert DiffusionMXFP8Config.get_name() == "mxfp8"


def test_mxfp8_config_from_config_defaults():
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    cfg = DiffusionMXFP8Config.from_config({})
    assert cfg.is_checkpoint_mxfp8_serialized is False
    assert cfg.ignored_layers == []


def test_mxfp8_config_from_config_serialized():
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    cfg = DiffusionMXFP8Config.from_config({"is_checkpoint_mxfp8_serialized": True})
    assert cfg.is_checkpoint_mxfp8_serialized is True


def test_mxfp8_config_from_config_ignored_layers():
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    cfg = DiffusionMXFP8Config.from_config({"ignored_layers": ["proj_out"]})
    assert cfg.ignored_layers == ["proj_out"]


def test_mxfp8_config_from_config_modules_to_not_convert_fallback():
    """modules_to_not_convert must be accepted as an alias for ignored_layers."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    cfg = DiffusionMXFP8Config.from_config({"modules_to_not_convert": ["proj_out"]})
    assert cfg.ignored_layers == ["proj_out"]


# ---------------------------------------------------------------------------
# build_quant_config integration
# ---------------------------------------------------------------------------


def test_build_quant_config_mxfp8_string():
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    cfg = build_quant_config("mxfp8")
    assert isinstance(cfg, DiffusionMXFP8Config)
    assert cfg.get_name() == "mxfp8"
    assert cfg.is_checkpoint_mxfp8_serialized is False


def test_build_quant_config_mxfp8_dict():
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    cfg = build_quant_config({"method": "mxfp8", "is_checkpoint_mxfp8_serialized": True})
    assert isinstance(cfg, DiffusionMXFP8Config)
    assert cfg.is_checkpoint_mxfp8_serialized is True


def test_build_quant_config_mxfp8_config_json_format():
    """Verify that the exact quantization_config injected by merge_mxfp8_checkpoint.py
    is accepted by build_quant_config and selects the offline (serialized) path.

    This is the critical auto-detection contract: TransformerConfig.from_dict()
    reads quant_method + is_checkpoint_mxfp8_serialized to pick NPUMxfp8LinearMethod.
    """
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config
    from vllm_omni.quantization.tools.merge_mxfp8_checkpoint import MXFP8_QUANT_CONFIG

    cfg = build_quant_config(MXFP8_QUANT_CONFIG)
    assert isinstance(cfg, DiffusionMXFP8Config)
    assert cfg.is_checkpoint_mxfp8_serialized is True


def test_mxfp8_quant_config_structure():
    """MXFP8_QUANT_CONFIG must contain exactly the keys that auto-detection reads."""
    from vllm_omni.quantization.tools.merge_mxfp8_checkpoint import MXFP8_QUANT_CONFIG

    assert MXFP8_QUANT_CONFIG.get("quant_method") == "mxfp8"
    assert MXFP8_QUANT_CONFIG.get("is_checkpoint_mxfp8_serialized") is True


# ---------------------------------------------------------------------------
# get_quant_method dispatch
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="Native MXFP8 offline only supported on NPU")
def test_get_quant_method_offline_npu(mocker: MockerFixture):
    """Offline (serialized) path must return NPUMxfp8LinearMethod on NPU."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    config = DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=True)
    layer = mocker.Mock(spec=LinearBase)

    method = config.get_quant_method(layer, "blocks.0.attn1.to_q")
    assert type(method).__name__ == "NPUMxfp8LinearMethod"


@pytest.mark.skipif(not current_omni_platform.is_xpu(), reason="XPU platform not available")
def test_get_quant_method_offline_xpu_raises(mocker: MockerFixture):
    """XPU offline mode must raise NotImplementedError (use AutoRound MXFP8 instead)."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    config = DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=True)
    layer = mocker.Mock(spec=LinearBase)

    with pytest.raises(NotImplementedError, match="Native MXFP8 offline mode is not supported on XPU"):
        config.get_quant_method(layer, "blocks.0.attn1.to_q")


@pytest.mark.skipif(
    not (current_omni_platform.is_npu() or current_omni_platform.is_xpu()), reason="MXFP8 only supported on NPU and XPU"
)
def test_get_quant_method_online(mocker: MockerFixture):
    """Online (BF16 checkpoint) path must return platform-specific method on current platform."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    # Mock the vLLM online method to avoid config dependency for XPU
    if current_omni_platform.is_xpu():
        mock_inner = mocker.Mock()
        mocker.patch(
            "vllm_omni.quantization.mxfp8_config.VllmMxfp8OnlineLinearMethod.__init__",
            lambda self: setattr(self, "_inner", mock_inner),
        )

    config = DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=False)
    layer = mocker.Mock(spec=LinearBase)

    method = config.get_quant_method(layer, "blocks.0.attn1.to_q")

    if current_omni_platform.is_npu():
        assert type(method).__name__ == "NPUMxfp8OnlineLinearMethod"
    elif current_omni_platform.is_xpu():
        assert type(method).__name__ == "VllmMxfp8OnlineLinearMethod"


def test_get_quant_method_online_moe_xpu_passes_moe_config(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch):
    """XPU online MXFP8 experts must hand vLLM's MoE method the FusedMoEConfig as the
    keyword-only ``moe``; ``layer=`` raised TypeError for every MoE model at load."""
    import inspect

    from vllm.model_executor.layers.fused_moe import RoutedExperts

    import vllm_omni.quantization.mxfp8_config as mxfp8_config

    assert "moe" in inspect.signature(mxfp8_config.VllmMxfp8OnlineMoEMethod.__init__).parameters

    calls: list[dict] = []
    sentinel = object()

    def fake_moe_method(**kwargs):
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(mxfp8_config, "VllmMxfp8OnlineMoEMethod", fake_moe_method)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: True)

    layer = mocker.Mock(spec=RoutedExperts)
    layer.moe_config = object()
    method = mxfp8_config.DiffusionMXFP8Config().get_quant_method(layer, "model.layers.0.mlp.experts")

    assert method is sentinel
    assert calls == [{"moe": layer.moe_config}]


def test_xpu_online_method_keeps_vllm_weight_lifecycle():
    """XPU online MXFP8 must not replace vLLM's create_weights: that is where vLLM
    builds the meta-device weight and selects the shape-dependent MXFP8 kernel."""
    from vllm.model_executor.layers.quantization.online.mxfp8 import Mxfp8OnlineLinearMethod

    from vllm_omni.quantization.mxfp8_config import VllmMxfp8OnlineLinearMethod

    for name in ("create_weights", "process_weights_after_loading"):
        assert getattr(VllmMxfp8OnlineLinearMethod, name) is getattr(Mxfp8OnlineLinearMethod, name)


def test_get_quant_method_unsupported_platform_raises(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch):
    """Platforms without an MXFP8 implementation must fail explicitly."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    config = DiffusionMXFP8Config()
    layer = mocker.Mock(spec=LinearBase)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: False)

    with pytest.raises(NotImplementedError):
        config.get_quant_method(layer, "blocks.0.attn1.to_q")


def test_cuda_mxfp8_rejects_native_offline(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch):
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    layer = mocker.Mock(spec=LinearBase)
    with pytest.raises(NotImplementedError, match="offline mode is not supported on CUDA"):
        DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=True).get_quant_method(layer, "linear")


@pytest.mark.parametrize("capability", [None, (9, 0), (8, 0)])
def test_cuda_mxfp8_rejects_unsupported_device(monkeypatch: pytest.MonkeyPatch, capability):
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.quantization import mxfp8_cuda

    monkeypatch.setattr(mxfp8_cuda.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        mxfp8_cuda.current_platform,
        "get_device_capability",
        lambda: DeviceCapability(*capability) if capability else None,
    )
    with pytest.raises(NotImplementedError, match="SM100, SM103, SM107, SM120 or SM121"):
        mxfp8_cuda.CUDAMxfp8OnlineLinearMethod()


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_cuda_mxfp8_accepts_sm12x(monkeypatch: pytest.MonkeyPatch, capability):
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.quantization import mxfp8_cuda

    monkeypatch.setattr(mxfp8_cuda.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(mxfp8_cuda.current_platform, "get_device_capability", lambda: DeviceCapability(*capability))
    monkeypatch.setattr(mxfp8_cuda.VllmMxfp8OnlineLinearMethod, "__init__", lambda self: None)
    assert isinstance(mxfp8_cuda.CUDAMxfp8OnlineLinearMethod(), mxfp8_cuda.VllmMxfp8OnlineLinearMethod)


def test_get_quant_method_ignored_layer(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch):
    """A prefix in ignored_layers must bypass quantization → UnquantizedLinearMethod."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    config = DiffusionMXFP8Config(ignored_layers=["proj_out"])
    layer = mocker.Mock(spec=LinearBase)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)

    method = config.get_quant_method(layer, "proj_out")
    assert isinstance(method, UnquantizedLinearMethod)


def test_ignored_layers_default_match_mode_is_exact():
    """Subtrees are only excluded when a pipeline opts into substring matching."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    config = DiffusionMXFP8Config(ignored_layers=["model.visual"])
    assert config.ignored_layers_match_mode == "exact"


def test_get_quant_method_ignored_subtree_with_substring_mode(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch):
    """Qwen-Image-2.1 excludes whole subtrees (``model.visual``, ``lm_head``) from
    MXFP8 by switching ignored_layers_match_mode to "substring"."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    config = DiffusionMXFP8Config(ignored_layers=["model.visual", "lm_head"])
    config.ignored_layers_match_mode = "substring"
    layer = mocker.Mock(spec=LinearBase)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)

    method = config.get_quant_method(layer, "model.visual.blocks.0.mlp.linear_fc1")
    assert isinstance(method, UnquantizedLinearMethod)


def test_get_quant_method_ignored_subtree_requires_substring_mode(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
):
    """Under the default exact mode the same prefix is quantized, not skipped."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config, VllmMxfp8OnlineLinearMethod

    # The method reads the model dtype from the active vLLM config, which no test has.
    mocker.patch(
        "vllm_omni.quantization.mxfp8_config.VllmMxfp8OnlineLinearMethod.__init__",
        lambda self: None,
    )
    config = DiffusionMXFP8Config(ignored_layers=["model.visual"])
    layer = mocker.Mock(spec=LinearBase)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)

    method = config.get_quant_method(layer, "model.visual.blocks.0.mlp.linear_fc1")
    assert isinstance(method, VllmMxfp8OnlineLinearMethod)


def test_get_quant_method_non_linear_returns_none(monkeypatch: pytest.MonkeyPatch):
    """Non-LinearBase layers (norms, embeddings) must get None → no quantization."""
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    config = DiffusionMXFP8Config()
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)

    norm_layer = torch.nn.LayerNorm(64)
    assert config.get_quant_method(norm_layer, "blocks.0.norm1") is None


# ---------------------------------------------------------------------------
# MXFPLinearMethodBase.apply() — reshape skeleton (CPU, no NPU)
# ---------------------------------------------------------------------------


def test_apply_reshape_skeleton():
    """apply() must flatten batch dims → _apply_inner → restore original leading dims."""
    from vllm_omni.quantization.mxfp8_config import MXFPLinearMethodBase

    OUT_FEATURES = 4

    class _StubMethod(MXFPLinearMethodBase):
        def create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        ):
            pass

        def _quantize_activation(self, x):
            return x, None

        def _quant_matmul(self, x_q, x_scale, layer, bias, ori_dtype):
            return torch.zeros(x_q.shape[0], OUT_FEATURES, dtype=ori_dtype)

    method = _StubMethod()
    x = torch.randn(2, 3, 8)  # (batch=2, seq=3, K=8)
    out = method.apply(None, x)
    assert out.shape == (2, 3, OUT_FEATURES)


def test_apply_reshape_with_bias():
    """apply() must pass bias through to _apply_inner unchanged."""
    from vllm_omni.quantization.mxfp8_config import MXFPLinearMethodBase

    received_bias = []

    class _StubMethod(MXFPLinearMethodBase):
        def create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        ):
            pass

        def _quantize_activation(self, x):
            return x, None

        def _quant_matmul(self, x_q, x_scale, layer, bias, ori_dtype):
            received_bias.append(bias)
            return torch.zeros(x_q.shape[0], 4, dtype=ori_dtype)

    method = _StubMethod()
    bias = torch.zeros(4)
    method.apply(None, torch.randn(2, 8), bias=bias)
    assert received_bias[0] is bias


# ---------------------------------------------------------------------------
# process_weights_after_loading shape arithmetic (pure torch, no NPU ops)
#
# These tests replicate the CPU-safe portions of process_weights_after_loading
# to guard the key layout contract: (N,K) weight → (K,N) and (N,S) scale →
# (S/2,N,2). They do NOT call NPU ops; they test only the math.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, k",
    [(64, 128), (32, 64), (16, 96)],
    ids=["64x128", "32x64", "16x96"],
)
def test_weight_transpose_contract(n: int, k: int):
    """Weight must be transposed from (N, K) to (K, N) and be contiguous."""
    w = torch.zeros(n, k, dtype=torch.uint8)
    w = w.transpose(0, 1).contiguous()
    assert w.shape == (k, n)
    assert w.is_contiguous()


@pytest.mark.parametrize(
    "n, k_groups, expected_groups",
    [
        (64, 4, 2),  # even K_groups — no padding
        (64, 3, 2),  # odd  K_groups — padded to 4
        (32, 1, 1),  # odd  K_groups — padded to 2
    ],
    ids=["even", "odd-to-4", "odd-to-2"],
)
def test_weight_scale_reshape_contract(n: int, k_groups: int, expected_groups: int):
    """Scale must be reshaped from (N, K_groups) to (K_groups_even//2, N, 2).

    Odd K_groups must be padded to even before the reshape.
    """
    s = torch.zeros(n, k_groups, dtype=torch.uint8)
    if k_groups % 2 == 1:
        s = torch.cat([s, torch.zeros(n, 1, dtype=s.dtype)], dim=1)
        k_groups += 1
    s = s.reshape(n, k_groups // 2, 2).transpose(0, 1).contiguous()
    assert s.shape == (expected_groups, n, 2)
    assert s.is_contiguous()


def test_num_groups_formula():
    """K_groups formula: ceil(K / 32) — spot-check boundary values."""
    assert (31 + 31) // 32 == 1  # K=31 → 1 group
    assert (32 + 31) // 32 == 1  # K=32 → 1 group
    assert (33 + 31) // 32 == 2  # K=33 → 2 groups
    assert (128 + 31) // 32 == 4  # K=128 → 4 groups (even)
    assert (96 + 31) // 32 == 3  # K=96  → 3 groups (odd → needs padding)


# ---------------------------------------------------------------------------
# SUPPORTED_QUANTIZATION_METHODS
# ---------------------------------------------------------------------------


def test_supported_methods_include_mxfp8():
    from vllm_omni.quantization import SUPPORTED_QUANTIZATION_METHODS

    assert "mxfp8" in SUPPORTED_QUANTIZATION_METHODS


# ---------------------------------------------------------------------------
# Offload-after-quant capability (CPU, no NPU ops)
# ---------------------------------------------------------------------------


class TestOffloadAfterQuant:
    """Online MXFP methods advertise ``supports_offload_after_quant`` so the
    diffusion loader can stream each layer back to host memory right after it
    is quantized, instead of accumulating the whole model on the accelerator
    until the final ``model.to("cpu")``.

    The capability lives on ``_LazyWeightMixin``, which is shared by all
    online MXFP8/MXFP4 methods, so pinning it here covers mxfp4 too.
    """

    @pytest.fixture(autouse=True)
    def _mock_tp(self, mocker: MockerFixture):
        # create_weights resolves the TP group while computing per-partition
        # shapes; these tests never initialize torch.distributed.
        mock_group = mocker.Mock()
        mock_group.rank_in_group = 0
        mocker.patch("vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size", return_value=1)
        mocker.patch("vllm.model_executor.layers.linear.get_tensor_model_parallel_rank", return_value=0)
        mocker.patch("vllm.distributed.parallel_state.get_tp_group", return_value=mock_group)

    def _make_method(self):
        from vllm_omni.quantization.mxfp8_config import (
            DiffusionMXFP8Config,
            NPUMxfp8OnlineLinearMethod,
        )

        return NPUMxfp8OnlineLinearMethod(DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=False))

    def test_only_methods_advertising_the_capability_are_asked(self):
        from vllm_omni.diffusion.model_loader.diffusers_loader import (
            DiffusersPipelineLoader,
        )

        class MetaDeviceOnlyMethod:
            """Stands in for upstream online FP8: lazy, but no offload hook."""

            uses_meta_device = True

        model = torch.nn.Sequential(Module(), Module())
        lazy_mxfp8 = self._make_method()
        model[0].quant_method = lazy_mxfp8
        model[1].quant_method = MetaDeviceOnlyMethod()

        marked = DiffusersPipelineLoader._request_offload_after_quant(model)

        assert marked == 1
        assert lazy_mxfp8._offload_after_quant

    def _load_layer_in_one_chunk(self, method, layer):
        method.create_weights(
            layer,
            input_size_per_partition=8,
            output_partition_sizes=[4],
            input_size=8,
            output_size=4,
            params_dtype=torch.bfloat16,
            weight_loader=lambda param, loaded_weight, *args, **kwargs: param.copy_(loaded_weight),
        )
        full_weight = torch.randn(4, 8, dtype=torch.bfloat16)
        layer.weight.weight_loader(layer.weight, full_weight)

    def test_finished_layer_returns_to_cpu_when_enabled(self, mocker: MockerFixture):
        method = self._make_method()
        method.enable_offload_after_quant()
        mocker.patch.object(method, "process_weights_after_loading")

        layer = Module()
        moved_to = []
        layer.to = lambda device, *args, **kwargs: moved_to.append(device)  # type: ignore[method-assign]

        self._load_layer_in_one_chunk(method, layer)

        method.process_weights_after_loading.assert_called_once_with(layer)
        assert layer._already_called_process_weights_after_loading
        assert moved_to == ["cpu"]

    def test_finished_layer_stays_put_by_default(self, mocker: MockerFixture):
        method = self._make_method()
        mocker.patch.object(method, "process_weights_after_loading")

        layer = Module()
        moved_to = []
        layer.to = lambda device, *args, **kwargs: moved_to.append(device)  # type: ignore[method-assign]

        self._load_layer_in_one_chunk(method, layer)

        method.process_weights_after_loading.assert_called_once_with(layer)
        assert layer._already_called_process_weights_after_loading
        assert moved_to == []


class TestROCmMXFP8Dispatch:
    """CPU unit tests for AMD ROCm MXFP8 config dispatch and GCN arch guards."""

    @staticmethod
    def _mock_rocm_platform(
        monkeypatch: pytest.MonkeyPatch,
        gcn_arch: str = "gfx950:sramecc+:xnack-",
        vllm_is_rocm: bool = True,
    ) -> None:
        from types import SimpleNamespace

        import vllm_omni.quantization.mxfp8_rocm as mxfp8_rocm

        monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
        monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: False)
        monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
        monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: True)
        monkeypatch.setattr(mxfp8_rocm, "current_platform", SimpleNamespace(is_rocm=lambda: vllm_is_rocm))
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda *args, **kwargs: SimpleNamespace(gcnArchName=gcn_arch),
        )

    @pytest.mark.parametrize("gcn_arch", ["gfx950", "gfx950:sramecc+:xnack-"])
    def test_get_quant_method_online_linear_rocm_gfx950(
        self, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, gcn_arch: str
    ):
        import vllm_omni.quantization.mxfp8_rocm as mxfp8_rocm
        from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config, VllmMxfp8OnlineLinearMethod

        self._mock_rocm_platform(monkeypatch, gcn_arch=gcn_arch)
        super_init = mocker.patch.object(VllmMxfp8OnlineLinearMethod, "__init__", return_value=None)

        layer = mocker.Mock(spec=LinearBase)
        method = DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=False).get_quant_method(
            layer, "blocks.0.attn1.to_q"
        )
        assert isinstance(method, mxfp8_rocm.ROCmMxfp8OnlineLinearMethod)
        super_init.assert_called_once_with()

    @pytest.mark.parametrize("gcn_arch", ["gfx950", "gfx950:sramecc+:xnack-"])
    def test_get_quant_method_online_moe_rocm_gfx950(
        self, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, gcn_arch: str
    ):
        from vllm.model_executor.layers.fused_moe import RoutedExperts

        import vllm_omni.quantization.mxfp8_rocm as mxfp8_rocm
        from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config, VllmMxfp8OnlineMoEMethod

        self._mock_rocm_platform(monkeypatch, gcn_arch=gcn_arch)
        super_init = mocker.patch.object(VllmMxfp8OnlineMoEMethod, "__init__", return_value=None)

        layer = mocker.Mock(spec=RoutedExperts)
        layer.moe_config = object()
        method = DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=False).get_quant_method(
            layer, "model.layers.0.mlp.experts"
        )
        assert isinstance(method, mxfp8_rocm.ROCmMxfp8OnlineMoEMethod)
        super_init.assert_called_once_with(moe=layer.moe_config)

    @pytest.mark.parametrize(
        "gcn_arch",
        [
            "gfx942:sramecc+:xnack-",
            "gfx1100",
            "gfx1200",
            "gfx9500",
            "",
        ],
    )
    def test_get_quant_method_online_linear_rocm_rejects_unsupported_arch(
        self, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, gcn_arch: str
    ):
        from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config, VllmMxfp8OnlineLinearMethod

        self._mock_rocm_platform(monkeypatch, gcn_arch=gcn_arch)
        super_init = mocker.patch.object(VllmMxfp8OnlineLinearMethod, "__init__", return_value=None)

        layer = mocker.Mock(spec=LinearBase)
        with pytest.raises(NotImplementedError, match="gfx950"):
            DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=False).get_quant_method(layer, "blocks.0.attn1.to_q")
        super_init.assert_not_called()

    @pytest.mark.parametrize(
        "gcn_arch",
        [
            "gfx942:sramecc+:xnack-",
            "gfx1100",
            "gfx1200",
            "gfx9500",
            "",
        ],
    )
    def test_get_quant_method_online_moe_rocm_rejects_unsupported_arch(
        self, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, gcn_arch: str
    ):
        from vllm.model_executor.layers.fused_moe import RoutedExperts

        from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config, VllmMxfp8OnlineMoEMethod

        self._mock_rocm_platform(monkeypatch, gcn_arch=gcn_arch)
        super_init = mocker.patch.object(VllmMxfp8OnlineMoEMethod, "__init__", return_value=None)

        layer = mocker.Mock(spec=RoutedExperts)
        layer.moe_config = object()
        with pytest.raises(NotImplementedError, match="gfx950"):
            DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=False).get_quant_method(
                layer, "model.layers.0.mlp.experts"
            )
        super_init.assert_not_called()

    def test_get_quant_method_offline_linear_rocm_raises(self, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch):
        from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

        self._mock_rocm_platform(monkeypatch, gcn_arch="gfx950:sramecc+:xnack-")

        layer = mocker.Mock(spec=LinearBase)
        with pytest.raises(NotImplementedError, match="Native MXFP8 offline mode is not supported on ROCm"):
            DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=True).get_quant_method(layer, "blocks.0.attn1.to_q")

    def test_get_quant_method_offline_moe_rocm_raises(self, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch):
        from vllm.model_executor.layers.fused_moe import RoutedExperts

        from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

        self._mock_rocm_platform(monkeypatch, gcn_arch="gfx950:sramecc+:xnack-")

        layer = mocker.Mock(spec=RoutedExperts)
        layer.moe_config = object()
        with pytest.raises(NotImplementedError, match="Native MXFP8 offline mode is not supported on ROCm"):
            DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=True).get_quant_method(
                layer, "model.layers.0.mlp.experts"
            )

    def test_get_quant_method_ignored_layers_rocm_return_unquantized(
        self, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
    ):
        from vllm.model_executor.layers.fused_moe import RoutedExperts, UnquantizedFusedMoEMethod
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

        self._mock_rocm_platform(monkeypatch, gcn_arch="gfx942:sramecc+:xnack-")
        cfg = DiffusionMXFP8Config(
            is_checkpoint_mxfp8_serialized=False,
            ignored_layers=["proj_out", "model.layers.0.mlp.experts"],
        )

        linear_layer = mocker.Mock(spec=LinearBase)
        assert isinstance(cfg.get_quant_method(linear_layer, "proj_out"), UnquantizedLinearMethod)

        moe_layer = mocker.Mock(spec=RoutedExperts)
        moe_layer.moe_config = object()
        mocker.patch.object(UnquantizedFusedMoEMethod, "__init__", return_value=None)
        assert isinstance(cfg.get_quant_method(moe_layer, "model.layers.0.mlp.experts"), UnquantizedFusedMoEMethod)

    def test_rocm_mxfp8_guard_rejects_non_rocm_vllm_platform(
        self, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
    ):
        from vllm.model_executor.layers.fused_moe import RoutedExperts

        from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

        self._mock_rocm_platform(monkeypatch, gcn_arch="gfx950:sramecc+:xnack-", vllm_is_rocm=False)
        cfg = DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=False)

        linear_layer = mocker.Mock(spec=LinearBase)
        with pytest.raises(NotImplementedError, match="gfx950"):
            cfg.get_quant_method(linear_layer, "blocks.0.attn1.to_q")

        moe_layer = mocker.Mock(spec=RoutedExperts)
        moe_layer.moe_config = object()
        with pytest.raises(NotImplementedError, match="gfx950"):
            cfg.get_quant_method(moe_layer, "model.layers.0.mlp.experts")
