# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ConvRot rotated W8A8 / W4A4 diffusion quantization."""

import math
from types import SimpleNamespace

import pytest
import torch
from pytest_mock import MockerFixture
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

import vllm_omni.quantization.convrot_config as convrot_config
from tests.helpers.mark import hardware_test
from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.convrot_config import (
    ConvRotInt4OnlineLinearMethod,
    ConvRotInt8OnlineLinearMethod,
    ConvRotMxfp4OnlineLinearMethod,
    ConvRotMxfp8OnlineLinearMethod,
    DiffusionConvRotMxfp4Config,
    DiffusionConvRotMxfp8Config,
    pack_int4,
    quantize_int4,
    regular_hadamard,
    rotate,
    rotation_group_size,
    unpack_int4,
)
from vllm_omni.quantization.factory import SUPPORTED_QUANTIZATION_METHODS

try:
    from vllm.model_executor.kernels.linear import MxFp4LinearKernel, Mxfp8LinearKernel
except ImportError:

    class MxFp4LinearKernel:  # type: ignore[no-redef]
        pass

    class Mxfp8LinearKernel:  # type: ignore[no-redef]
        pass


pytestmark = [pytest.mark.diffusion]

cuda_available = pytest.mark.skipif(not current_omni_platform.is_cuda(), reason="GPU platform not available.")
accelerator_available = pytest.mark.skipif(
    not (current_omni_platform.is_cuda() or current_omni_platform.is_xpu()),
    reason="GPU platform not available.",
)
mxfp_available = pytest.mark.skipif(not convrot_config._MXFP_AVAILABLE, reason="vLLM MXFP kernels not available.")


def accelerator_device() -> str:
    return "xpu" if current_omni_platform.is_xpu() else "cuda"


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("size", [4, 16, 64, 256, 1024])
def test_regular_hadamard_is_orthogonal_regular_and_exact(size):
    h = regular_hadamard(size).double()
    torch.testing.assert_close(h @ h.T, torch.eye(size, dtype=torch.float64))
    torch.testing.assert_close(h, h.T)
    # Regular: every row and column of sqrt(n) * H sums to +-sqrt(n).
    assert torch.allclose(h.sum(0).abs(), torch.ones(size, dtype=torch.float64))
    assert torch.allclose(h.sum(1).abs(), torch.ones(size, dtype=torch.float64))
    # Entries are +-2^-k, exact in half precision.
    assert torch.equal(h.abs().unique(), torch.tensor([1 / math.sqrt(size)], dtype=torch.float64))
    assert torch.equal(regular_hadamard(size).to(torch.bfloat16).float(), regular_hadamard(size))


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("size", [0, 2, 8, 32, 48])
def test_rotation_group_size_must_be_a_power_of_four(size):
    with pytest.raises(ValueError, match="power of four"):
        regular_hadamard(size)


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    "in_features,requested,expected",
    [(3072, 256, 256), (320, 256, 64), (5120, 1024, 1024), (30, 256, None), (36, 256, 4)],
)
def test_group_size_falls_back_to_a_power_of_four_that_tiles_the_input(in_features, requested, expected):
    assert rotation_group_size(in_features, requested) == expected


@pytest.mark.core_model
@pytest.mark.cpu
def test_rotation_preserves_the_product_and_spreads_outliers():
    torch.manual_seed(0)
    x = torch.randn(32, 512, dtype=torch.float64)
    x[:, 7] *= 100.0  # one outlier channel, as in DiT activations
    w = torch.randn(96, 512, dtype=torch.float64)
    h = regular_hadamard(256).double()
    torch.testing.assert_close(rotate(x, h) @ rotate(w, h).T, x @ w.T)
    assert rotate(x, h).abs().amax() < x.abs().amax() / 8


@pytest.mark.core_model
@pytest.mark.cpu
def test_int4_values_pack_two_per_byte():
    values = torch.arange(-8, 8, dtype=torch.int8).repeat(3, 2)
    packed = pack_int4(values)
    assert packed.dtype == torch.uint8 and packed.shape == (3, 16)
    assert torch.equal(unpack_int4(packed), values)
    with pytest.raises(ValueError, match="even"):
        pack_int4(torch.zeros(2, 3, dtype=torch.int8))


@pytest.mark.core_model
@pytest.mark.cpu
def test_int4_quantization_is_symmetric_per_row():
    x = torch.tensor([[0.0, 7.0, -7.0, 3.5], [0.0, 0.0, 0.0, 0.0]])
    q, scale = quantize_int4(x)
    assert torch.equal(q, torch.tensor([[0, 7, -7, 4], [0, 0, 0, 0]], dtype=torch.int8))
    assert scale.shape == (2, 1) and scale[0, 0] == 1.0 and scale[1, 0] > 0


@pytest.mark.core_model
@pytest.mark.cpu
def test_factory_builds_all_methods():
    assert {"convrot_int8", "convrot_int4", "convrot_mxfp4", "convrot_mxfp8"} <= set(SUPPORTED_QUANTIZATION_METHODS)
    int8 = build_quant_config("convrot_int8")
    assert int8.get_name() == "convrot_int8" and int8.rotation_group_size == 256
    int4 = build_quant_config(
        {"method": "convrot_int4", "rotation_group_size": 64, "ignored_layers": ["proj_out"], "int8_layers": ["to_out"]}
    )
    assert (int4.get_name(), int4.rotation_group_size, int4.ignored_layers, int4.int8_layers) == (
        "convrot_int4",
        64,
        ["proj_out"],
        ["to_out"],
    )
    with pytest.raises(ValueError, match="convrot_int4 only"):
        build_quant_config({"method": "convrot_int8", "int8_layers": ["to_out"]})
    with pytest.raises(ValueError, match="power of four"):
        build_quant_config({"method": "convrot_int4", "rotation_group_size": 128})

    mxfp4 = build_quant_config({"method": "convrot_mxfp4", "rotation_group_size": 64, "ignored_layers": ["proj_out"]})
    assert (mxfp4.get_name(), mxfp4.rotation_group_size) == ("convrot_mxfp4", 64)
    with pytest.raises(ValueError, match="int8_layers"):
        build_quant_config({"method": "convrot_mxfp4", "int8_layers": ["to_out"]})

    mixed = build_quant_config(
        {
            "method": "convrot_mxfp4",
            "rotation_group_size": 64,
            "ignored_layers": ["proj_out"],
            "mxfp8_layers": ["attn.out_proj"],
        }
    )
    assert mixed.mxfp8_layers == ["attn.out_proj"]
    mxfp8 = build_quant_config({"method": "convrot_mxfp8", "rotation_group_size": 64, "ignored_layers": ["proj_out"]})
    assert (mxfp8.get_name(), mxfp8.rotation_group_size, mxfp8.ignored_layers) == (
        "convrot_mxfp8",
        64,
        ["proj_out"],
    )
    with pytest.raises(ValueError, match="int8_layers"):
        build_quant_config({"method": "convrot_mxfp8", "int8_layers": ["to_out"]})


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("config_cls", [DiffusionConvRotMxfp4Config, DiffusionConvRotMxfp8Config])
def test_mxfp_from_config_rejects_int8_layers(config_cls):
    with pytest.raises(ValueError, match="int8_layers"):
        config_cls.from_config({"int8_layers": ["to_out"]})


@pytest.mark.core_model
@pytest.mark.cpu
def test_kernel_bias_prefers_prepared_layer_bias_only_when_layer_has_bias():
    layer_with_bias = SimpleNamespace(has_bias=True, bias="prepared")
    assert convrot_config._resolve_kernel_bias(layer_with_bias, "caller") == "prepared"
    assert convrot_config._resolve_kernel_bias(layer_with_bias, None) is None

    layer_without_bias = SimpleNamespace(has_bias=False)
    assert convrot_config._resolve_kernel_bias(layer_without_bias, "caller") == "caller"


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("method_cls", "config_name", "factory_name", "quantize_name"),
    [
        (ConvRotMxfp4OnlineLinearMethod, "convrot_mxfp4", "init_mxfp4_linear_kernel", "mxfp4_quantize"),
        (ConvRotMxfp8OnlineLinearMethod, "convrot_mxfp8", "init_mxfp8_linear_kernel", "mxfp8_e4m3_quantize"),
    ],
)
@pytest.mark.parametrize("skip_bias_add", [False, True])
def test_mxfp_kernel_prep_preserves_caller_owned_bias(
    mocker: MockerFixture, method_cls, config_name, factory_name, quantize_name, skip_bias_add
):
    class PermutingKernel:
        def process_weights_after_loading(self, layer):
            layer.bias = torch.nn.Parameter(layer.bias.detach().flip(0), requires_grad=False)

    mocker.patch.object(convrot_config, factory_name, return_value=PermutingKernel())
    mocker.patch.object(
        convrot_config, quantize_name, return_value=(torch.zeros(4, 16, dtype=torch.uint8), torch.ones(4, 1))
    )

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.randn(4, 32, dtype=torch.bfloat16), requires_grad=False)
    original_bias = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0]), requires_grad=False)
    layer.bias = original_bias
    layer.has_bias = True
    layer.skip_bias_add = skip_bias_add
    layer.orig_dtype = torch.bfloat16
    layer.input_size_per_partition = 32
    layer.output_size_per_partition = 4
    layer.logical_widths = [4]

    method_cls(build_quant_config(config_name)).process_weights_after_loading(layer)

    if skip_bias_add:
        assert layer.bias is original_bias
        torch.testing.assert_close(layer.bias, torch.tensor([1.0, 2.0, 3.0, 4.0]))
    else:
        assert layer.bias is not original_bias
        torch.testing.assert_close(layer.bias, torch.tensor([4.0, 3.0, 2.0, 1.0]))


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("method_cls", "config_name", "factory_name"),
    [
        (ConvRotMxfp4OnlineLinearMethod, "convrot_mxfp4", "init_mxfp4_linear_kernel"),
        (ConvRotMxfp8OnlineLinearMethod, "convrot_mxfp8", "init_mxfp8_linear_kernel"),
    ],
)
@pytest.mark.parametrize("rewrites_bias", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
def test_mxfp_defers_finalize_only_for_bias_rewriting_kernels(
    mocker: MockerFixture, method_cls, config_name, factory_name, rewrites_bias, has_bias
):
    class BiasRewritingKernel:
        pass

    class PlainKernel:
        pass

    mocker.patch.object(convrot_config, "_BIAS_REWRITING_KERNELS", (BiasRewritingKernel,))
    mocker.patch.object(
        convrot_config, factory_name, return_value=BiasRewritingKernel() if rewrites_bias else PlainKernel()
    )
    layer = SimpleNamespace(weight=torch.empty(4, 32), has_bias=has_bias)

    ready = method_cls(build_quant_config(config_name))._ready_to_finalize(layer)

    assert ready is not (has_bias and rewrites_bias)


@pytest.mark.core_model
@pytest.mark.cpu
def test_missing_mxfp_support_only_disables_mxfp_methods(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    mocker.patch.object(convrot_config, "_MXFP_AVAILABLE", False)
    mocker.patch.object(ConvRotMxfp4OnlineLinearMethod, "__init__", lambda self, quant_config: None)
    mocker.patch.object(ConvRotMxfp8OnlineLinearMethod, "__init__", lambda self, quant_config: None)
    mocker.patch.object(ConvRotInt8OnlineLinearMethod, "__init__", lambda self, quant_config: None)
    layer = mocker.Mock(spec=LinearBase)

    for method in ("convrot_mxfp4", "convrot_mxfp8"):
        config = build_quant_config(method)
        with pytest.raises(ImportError, match="MXFP"):
            config.get_quant_method(layer, "blocks.0.ff.net.2")

    int8 = build_quant_config("convrot_int8")
    assert isinstance(int8.get_quant_method(layer, "blocks.0.ff.net.2"), ConvRotInt8OnlineLinearMethod)


@pytest.mark.core_model
@pytest.mark.cpu
def test_layers_route_to_int4_int8_or_unquantized(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (10, 0))
    for cls in (
        ConvRotInt8OnlineLinearMethod,
        ConvRotInt4OnlineLinearMethod,
        ConvRotMxfp4OnlineLinearMethod,
        ConvRotMxfp8OnlineLinearMethod,
    ):
        mocker.patch.object(cls, "__init__", lambda self, quant_config: None)
    layer = mocker.Mock(spec=LinearBase)
    config = build_quant_config(
        {"method": "convrot_int4", "ignored_layers": ["proj_out"], "int8_layers": ["attn.to_out"]}
    )
    assert isinstance(config.get_quant_method(layer, "blocks.0.ff.net.2"), ConvRotInt4OnlineLinearMethod)
    assert isinstance(config.get_quant_method(layer, "blocks.0.attn.to_out"), ConvRotInt8OnlineLinearMethod)
    assert isinstance(config.get_quant_method(layer, "proj_out"), UnquantizedLinearMethod)
    # Whole path components only; a subtree name covers every layer below it.
    subtree = build_quant_config(
        {"method": "convrot_int4", "ignored_layers": ["token_refiner"], "int8_layers": ["proj"]}
    )
    assert isinstance(subtree.get_quant_method(layer, "token_refiner.blocks.0.attn.qkv_proj"), UnquantizedLinearMethod)
    assert isinstance(subtree.get_quant_method(layer, "blocks.0.attn.out_proj"), ConvRotInt4OnlineLinearMethod)
    subtree.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    subtree.int8_layers = ["attn.v_proj"]
    assert isinstance(subtree.get_quant_method(layer, "blocks.0.attn.qkv_proj"), ConvRotInt8OnlineLinearMethod)
    assert config.get_quant_method(torch.nn.Module(), "norm") is None
    assert isinstance(build_quant_config("convrot_int8").get_quant_method(layer, "x"), ConvRotInt8OnlineLinearMethod)
    mxfp4 = build_quant_config(
        {"method": "convrot_mxfp4", "ignored_layers": ["proj_out"], "mxfp8_layers": ["attn.out_proj"]}
    )
    assert isinstance(mxfp4.get_quant_method(layer, "blocks.0.ff.net.2"), ConvRotMxfp4OnlineLinearMethod)
    assert isinstance(mxfp4.get_quant_method(layer, "blocks.0.attn.out_proj"), ConvRotMxfp8OnlineLinearMethod)
    assert isinstance(mxfp4.get_quant_method(layer, "proj_out"), UnquantizedLinearMethod)
    mxfp8 = build_quant_config({"method": "convrot_mxfp8", "ignored_layers": ["proj_out"]})
    assert isinstance(mxfp8.get_quant_method(layer, "blocks.0.ff.net.2"), ConvRotMxfp8OnlineLinearMethod)
    assert isinstance(mxfp8.get_quant_method(layer, "proj_out"), UnquantizedLinearMethod)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    with pytest.raises(NotImplementedError, match="CUDA"):
        config.get_quant_method(layer, "blocks.0.ff.net.2")


@cuda_available
@hardware_test(res={"cuda": ["H100", "H200", "B200"]}, num_cards=1)
@pytest.mark.full_model
class TestCudaConvRot:
    """Real kernels: rotated quantization tracks BF16 and beats unrotated quantization on outliers."""

    @pytest.fixture(autouse=True)
    def _skip_without_int8_gemm(self):
        # vLLM's CUTLASS INT8 GEMM is not available on SM100+ (Blackwell).
        if torch.cuda.get_device_capability() >= (10, 0):
            pytest.skip("vLLM has no CUTLASS INT8 GEMM on SM100+")

    @staticmethod
    def _layer(weight):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
        layer.logical_widths = [weight.shape[0]]
        layer.input_size_per_partition = weight.shape[1]
        layer.output_size_per_partition = weight.shape[0]
        layer.orig_dtype = weight.dtype
        return layer

    @staticmethod
    def _inputs():
        torch.manual_seed(0)
        x = torch.randn(4, 64, 1024, dtype=torch.bfloat16, device="cuda")
        x[..., [3, 500, 777]] *= 80.0  # massive activation channels
        weight = torch.randn(768, 1024, dtype=torch.bfloat16, device="cuda") / 32
        weight[:, 11] *= 30.0  # an outlier input column in the weight
        bias = torch.randn(768, dtype=torch.bfloat16, device="cuda")
        return x, weight, bias

    @staticmethod
    def _error(out, ref):
        return ((out.float() - ref.float()).norm() / ref.float().norm()).item()

    def _quantized_error(self, method, weight, x, bias):
        layer = self._layer(weight)
        method.process_weights_after_loading(layer)
        out = method.apply(layer, x, bias)
        assert out.shape == (*x.shape[:-1], weight.shape[0]) and out.dtype == torch.bfloat16
        return layer, self._error(out, torch.nn.functional.linear(x, weight, bias))

    def test_int8_rotation_removes_the_outlier_error_of_plain_int8(self):
        from vllm_omni.quantization.int8_config import DiffusionInt8Config, Int8OnlineLinearMethod

        x, weight, bias = self._inputs()
        _, plain = self._quantized_error(Int8OnlineLinearMethod(DiffusionInt8Config()), weight, x, bias)
        layer, rotated = self._quantized_error(
            ConvRotInt8OnlineLinearMethod(build_quant_config("convrot_int8")), weight, x, bias
        )
        assert layer.weight.dtype == torch.int8 and layer.convrot_hadamard.shape == (256, 256)
        assert rotated < 0.02 and rotated < plain / 4

    def test_int4_rotation_bounds_w4a4_error_on_outliers(self):
        x, weight, bias = self._inputs()
        unrotated = ConvRotInt4OnlineLinearMethod(build_quant_config("convrot_int4"))
        unrotated.rotation_group_size = 1  # no power-of-four group: quantize without rotation
        _, plain = self._quantized_error(unrotated, weight, x, bias)
        layer, rotated = self._quantized_error(
            ConvRotInt4OnlineLinearMethod(build_quant_config("convrot_int4")), weight, x, bias
        )
        # Packed INT4 weights: a quarter of BF16 storage.
        assert layer.weight.dtype == torch.uint8 and layer.weight.shape == (768, 512)
        assert rotated < 0.25 and rotated < plain / 3

    def test_int8_layers_inside_convrot_int4_run_rotated_int8(self):
        x, weight, bias = self._inputs()
        config = build_quant_config({"method": "convrot_int4", "int8_layers": ["attn.to_out"]})
        layer, error = self._quantized_error(ConvRotInt8OnlineLinearMethod(config), weight, x, bias)
        assert layer.weight.dtype == torch.int8 and error < 0.02


class _GpuConvRotMxfpTestBase:
    @staticmethod
    def _layer(weight, bias=None):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
        layer.logical_widths = [weight.shape[0]]
        layer.input_size_per_partition = weight.shape[1]
        layer.output_size_per_partition = weight.shape[0]
        layer.output_partition_sizes = [weight.shape[0]]
        layer.orig_dtype = weight.dtype
        layer.params_dtype = weight.dtype
        layer.has_bias = bias is not None
        if bias is not None:
            layer.bias = torch.nn.Parameter(bias.clone(), requires_grad=False)
        return layer

    @staticmethod
    def _inputs():
        torch.manual_seed(0)
        x = torch.randn(4, 64, 1024, dtype=torch.bfloat16, device=accelerator_device())
        x[..., [3, 500, 777]] *= 80.0
        weight = torch.randn(768, 1024, dtype=torch.bfloat16, device=accelerator_device()) / 32
        weight[:, 11] *= 30.0
        bias = torch.randn(768, dtype=torch.bfloat16, device=accelerator_device())
        return x, weight, bias

    @staticmethod
    def _error(out, ref):
        return ((out.float() - ref.float()).norm() / ref.float().norm()).item()

    def _quantized_error(self, method, weight, x, bias):
        layer = self._layer(weight, bias)
        method.process_weights_after_loading(layer)
        out = method.apply(layer, x, bias)
        assert out.shape == (*x.shape[:-1], weight.shape[0]) and out.dtype == torch.bfloat16
        return layer, self._error(out, torch.nn.functional.linear(x, weight, bias))


@mxfp_available
@accelerator_available
@hardware_test(res={"cuda": ["H100", "H200", "B200"], "xpu": "B60"}, num_cards=1)
@pytest.mark.full_model
class TestGpuConvRotMxfp4(_GpuConvRotMxfpTestBase):
    """Real MXFP4 kernels selected by vLLM for the current accelerator."""

    def test_selects_a_vllm_mxfp4_kernel(self):
        x, weight, bias = self._inputs()
        method = ConvRotMxfp4OnlineLinearMethod(build_quant_config("convrot_mxfp4"))
        layer = self._layer(weight, bias)
        method.process_weights_after_loading(layer)
        out = method.apply(layer, x, bias)
        assert isinstance(method.kernel, MxFp4LinearKernel)
        assert out.shape == (*x.shape[:-1], weight.shape[0])
        assert self._error(out, torch.nn.functional.linear(x, weight, bias)) < 0.3

    def test_rotation_bounds_mxfp4_error_on_outliers(self):
        x, weight, bias = self._inputs()
        config = build_quant_config("convrot_mxfp4")
        unrotated = ConvRotMxfp4OnlineLinearMethod(config)
        unrotated.rotation_group_size = 1
        _, plain = self._quantized_error(unrotated, weight, x, bias)
        method = ConvRotMxfp4OnlineLinearMethod(config)
        _, rotated = self._quantized_error(method, weight, x, bias)
        assert isinstance(method.kernel, MxFp4LinearKernel)
        assert rotated < 0.3 and rotated < plain / 1.8


@mxfp_available
@accelerator_available
@hardware_test(res={"cuda": ["H100", "H200", "B200"], "xpu": "B60"}, num_cards=1)
@pytest.mark.full_model
class TestGpuConvRotMxfp8(_GpuConvRotMxfpTestBase):
    """Real MXFP8 kernels selected by vLLM for the current accelerator."""

    def test_gemm_matches_the_dequantized_payload(self):
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            dequant_mxfp8_to_bf16,
            mxfp8_e4m3_quantize,
        )

        x, weight, bias = self._inputs()
        method = ConvRotMxfp8OnlineLinearMethod(build_quant_config("convrot_mxfp8"))
        h = regular_hadamard(256).to(dtype=weight.dtype, device=weight.device)
        rotated_weight = rotate(weight, h).contiguous()
        weight_dequant = dequant_mxfp8_to_bf16(*mxfp8_e4m3_quantize(rotated_weight))
        rotated_x = rotate(x, h).reshape(-1, x.shape[-1]).contiguous()
        x_dequant = dequant_mxfp8_to_bf16(*mxfp8_e4m3_quantize(rotated_x))

        layer = self._layer(weight, bias)
        method.process_weights_after_loading(layer)
        out = method.apply(layer, x, bias)
        weight_only_ref = rotated_x @ weight_dequant.T + bias
        activation_quantized_ref = x_dequant @ weight_dequant.T + bias
        errors = {
            "weight_only": self._error(out.reshape(-1, weight.shape[0]), weight_only_ref),
            "activation_quantized": self._error(out.reshape(-1, weight.shape[0]), activation_quantized_ref),
        }
        # Marlin and emulation keep BF16 activations (W8A16); FlashInfer, XPU and
        # Torch quantize them (W8A8). Humming's mode depends on the device.
        kernel_name = type(method.kernel).__name__
        matched = min(errors, key=lambda name: errors[name])
        assert errors[matched] < 5e-3, (kernel_name, errors)
        if kernel_name in ("MarlinMxfp8LinearKernel", "EmulationMxfp8LinearKernel"):
            assert matched == "weight_only", (kernel_name, errors)
        elif kernel_name.startswith(("FlashInfer", "XPU", "Torch")):
            assert matched == "activation_quantized", (kernel_name, errors)

    def test_rotation_keeps_mxfp8_error_bounded_on_outliers(self):
        x, weight, bias = self._inputs()
        unrotated = ConvRotMxfp8OnlineLinearMethod(build_quant_config("convrot_mxfp8"))
        unrotated.rotation_group_size = 1
        _, plain = self._quantized_error(unrotated, weight, x, bias)
        method = ConvRotMxfp8OnlineLinearMethod(build_quant_config("convrot_mxfp8"))
        _, rotated = self._quantized_error(method, weight, x, bias)
        assert isinstance(method.kernel, Mxfp8LinearKernel)
        # MXFP8's E4M3 range and block-32 scales already tolerate these
        # outliers, so rotation need not beat unrotated quantization here.
        assert plain < 0.1 and rotated < 0.1

    def test_unaligned_output_width_is_supported(self):
        x = torch.randn(2, 1024, dtype=torch.bfloat16, device=accelerator_device())
        weight = torch.randn(504, 1024, dtype=torch.bfloat16, device=accelerator_device()) / 32
        bias = torch.randn(504, dtype=torch.bfloat16, device=accelerator_device())
        _, error = self._quantized_error(
            ConvRotMxfp8OnlineLinearMethod(build_quant_config("convrot_mxfp8")), weight, x, bias
        )
        assert error < 0.12
