# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for LayerNorm and RMSNorm custom ops in diffusion layers."""

import gc
import sys
import types
import weakref

import pytest
import torch
from pytest_mock import MockerFixture

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


# ── Import tests ──


@pytest.mark.cpu
def test_layernorm_import():
    """Verify LayerNorm can be imported from the norm module."""
    from vllm_omni.diffusion.layers.norm import LayerNorm  # noqa: F401


@pytest.mark.cpu
def test_rmsnorm_import():
    """Verify RMSNorm can be imported from the norm module."""
    from vllm_omni.diffusion.layers.norm import RMSNorm  # noqa: F401


# ── LayerNorm tests ──


@pytest.mark.cpu
def test_layernorm_forward_shape():
    """LayerNorm produces correct output shapes."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 64
    batch = 2
    seq_len = 4
    norm = LayerNorm(dim)

    x = torch.randn(batch, seq_len, dim)
    out = norm(x)

    assert out.shape == (batch, seq_len, dim)


@pytest.mark.cpu
def test_layernorm_forward_shape_2d():
    """LayerNorm works with 2D input tensors."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 64
    batch = 2
    norm = LayerNorm(dim)

    x = torch.randn(batch, dim)
    out = norm(x)

    assert out.shape == (batch, dim)


@pytest.mark.cpu
def test_layernorm_preserves_dtype_fp32():
    """LayerNorm preserves float32 dtype."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 64
    norm = LayerNorm(dim)

    x = torch.randn(2, 4, dim, dtype=torch.float32)
    out = norm(x)

    assert out.dtype == torch.float32


@pytest.mark.cpu
def test_layernorm_preserves_dtype_fp16():
    """LayerNorm preserves float16 dtype."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 64
    norm = LayerNorm(dim)

    x = torch.randn(2, 4, dim, dtype=torch.float16)
    out = norm(x)

    assert out.dtype == torch.float16


@pytest.mark.cpu
def test_layernorm_preserves_dtype_bf16():
    """LayerNorm preserves bfloat16 dtype."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 64
    norm = LayerNorm(dim)

    x = torch.randn(2, 4, dim, dtype=torch.bfloat16)
    out = norm(x)

    assert out.dtype == torch.bfloat16


@pytest.mark.cpu
def test_layernorm_without_elementwise_affine():
    """LayerNorm works without elementwise_affine (no learned parameters)."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 64
    norm = LayerNorm(dim, elementwise_affine=False)

    assert norm.weight is None
    assert norm.bias is None

    x = torch.randn(2, 4, dim)
    out = norm(x)

    assert out.shape == (2, 4, dim)


@pytest.mark.cpu
def test_layernorm_custom_eps():
    """LayerNorm accepts custom epsilon value."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 64
    eps = 1e-5
    norm = LayerNorm(dim, eps=eps)

    assert norm.eps == eps


@pytest.mark.cpu
def test_layernorm_has_learnable_parameters():
    """LayerNorm has learnable weight and bias by default."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 64
    norm = LayerNorm(dim)

    assert norm.weight is not None
    assert norm.bias is not None
    assert norm.weight.shape == (dim,)
    assert norm.bias.shape == (dim,)


@pytest.mark.cpu
def test_layernorm_matches_fp32_reference():
    """Verify LayerNorm produces identical output to FP32 nn.LayerNorm."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 64
    eps = 1e-6
    torch.manual_seed(42)

    ours = LayerNorm(dim, eps=eps)
    ref = torch.nn.LayerNorm(dim, eps=eps)

    # Copy weights
    ref.weight.data.copy_(ours.weight.data)
    ref.bias.data.copy_(ours.bias.data)

    x = torch.randn(2, 4, dim)

    out_ours = ours(x)
    out_ref = ref(x.float()).to(x.dtype)

    torch.testing.assert_close(out_ours, out_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.cpu
def test_layernorm_matches_diffusers_fp32layernorm():
    """Verify LayerNorm produces identical output to diffusers FP32LayerNorm."""
    from diffusers.models.normalization import FP32LayerNorm

    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 64
    eps = 1e-6
    torch.manual_seed(42)

    ours = LayerNorm(dim, eps=eps)
    ref = FP32LayerNorm(dim, eps=eps)

    # Copy weights
    ref.weight.data.copy_(ours.weight.data)
    ref.bias.data.copy_(ours.bias.data)

    # Test with fp16 input to verify FP32 computation
    x = torch.randn(2, 4, dim, dtype=torch.float16)

    out_ours = ours(x)
    out_ref = ref(x)

    torch.testing.assert_close(out_ours, out_ref, atol=1e-3, rtol=1e-3)


# ── RMSNorm tests ──


@pytest.mark.cpu
def test_rmsnorm_eps_is_read_only_alias():
    from vllm_omni.diffusion.layers.norm import RMSNorm

    norm = RMSNorm(4, eps=1e-4)
    assert norm.eps == 1e-4
    norm.variance_epsilon = 1e-5
    assert norm.eps == 1e-5
    with pytest.raises(AttributeError):
        norm.eps = 0.0


@pytest.mark.cpu
def test_rmsnorm_forward_shape():
    """RMSNorm produces correct output shapes."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 64
    batch = 2
    seq_len = 4
    norm = RMSNorm(hidden_size)

    x = torch.randn(batch, seq_len, hidden_size)
    out = norm(x)

    assert out.shape == (batch, seq_len, hidden_size)


@pytest.mark.cpu
def test_rmsnorm_forward_shape_2d():
    """RMSNorm works with 2D input tensors."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 64
    batch = 2
    norm = RMSNorm(hidden_size)

    x = torch.randn(batch, hidden_size)
    out = norm(x)

    assert out.shape == (batch, hidden_size)


@pytest.mark.cpu
def test_rmsnorm_preserves_dtype_fp32():
    """RMSNorm preserves float32 dtype."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 64
    norm = RMSNorm(hidden_size)

    x = torch.randn(2, 4, hidden_size, dtype=torch.float32)
    out = norm(x)

    assert out.dtype == torch.float32


@pytest.mark.cpu
def test_rmsnorm_preserves_dtype_fp16():
    """RMSNorm preserves float16 dtype."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 64
    norm = RMSNorm(hidden_size)

    x = torch.randn(2, 4, hidden_size, dtype=torch.float16)
    out = norm(x)

    assert out.dtype == torch.float16


@pytest.mark.cpu
def test_rmsnorm_preserves_dtype_bf16():
    """RMSNorm preserves bfloat16 dtype."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 64
    norm = RMSNorm(hidden_size)

    x = torch.randn(2, 4, hidden_size, dtype=torch.bfloat16)
    out = norm(x)

    assert out.dtype == torch.bfloat16


@pytest.mark.cpu
def test_rmsnorm_custom_eps():
    """RMSNorm accepts custom epsilon value."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 64
    eps = 1e-5
    norm = RMSNorm(hidden_size, eps=eps)

    assert norm.variance_epsilon == eps


@pytest.mark.cpu
def test_rmsnorm_has_weight_parameter():
    """RMSNorm has learnable weight parameter initialized to ones."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 64
    norm = RMSNorm(hidden_size)

    assert norm.weight is not None
    assert norm.weight.shape == (hidden_size,)
    torch.testing.assert_close(norm.weight, torch.ones(hidden_size))


@pytest.mark.cpu
def test_rmsnorm_numerical_correctness():
    """Verify RMSNorm produces numerically correct output."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 64
    eps = 1e-6
    torch.manual_seed(42)

    norm = RMSNorm(hidden_size, eps=eps)
    x = torch.randn(2, 4, hidden_size)

    # Compute expected output manually
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim=True)
    expected = x_fp32 * torch.rsqrt(variance + eps)
    expected = norm.weight.to(torch.float32) * expected
    expected = expected.to(x.dtype)

    out = norm(x)

    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.cpu
def test_rmsnorm_dtype_matches_parameter_and_fp32_accumulation_contract():
    """dtype controls gamma storage; reduced-precision inputs still use fp32 accumulation."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 64
    eps = 1e-6
    norm = RMSNorm(hidden_size, eps=eps, dtype=torch.bfloat16)
    x = torch.randn(2, 4, hidden_size, dtype=torch.bfloat16)

    assert norm.weight.dtype == torch.bfloat16

    x_fp32 = x.float()
    expected = (x_fp32 * torch.rsqrt(x_fp32.square().mean(-1, keepdim=True) + eps) * norm.weight.float()).to(x.dtype)

    torch.testing.assert_close(norm.forward_native(x), expected, atol=0, rtol=0)


@pytest.mark.cpu
def test_rmsnorm_npu_receives_gamma_with_configured_dtype(monkeypatch: pytest.MonkeyPatch):
    """Without a residual, NPU RMSNorm receives the configured checkpoint gamma."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    captured: dict[str, torch.Tensor] = {}

    def npu_rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float):
        captured["gamma"] = gamma
        captured["epsilon"] = torch.tensor(epsilon)
        return (x,)

    monkeypatch.setitem(sys.modules, "torch_npu", types.SimpleNamespace(npu_rms_norm=npu_rms_norm))
    monkeypatch.setattr("vllm_omni.diffusion.layers.norm._is_npu_tensor", lambda _: True)
    norm = RMSNorm(64, eps=1e-5, dtype=torch.bfloat16)
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)

    assert norm.forward_npu(x) is x
    assert captured["gamma"] is norm.weight
    assert captured["gamma"].dtype == torch.bfloat16
    assert captured["epsilon"].item() == pytest.approx(1e-5)


@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.cpu
def test_rmsnorm_npu_dispatch_falls_back_for_cpu_tensor(with_residual: bool):
    from vllm_omni.diffusion.layers.norm import RMSNorm

    norm = RMSNorm(64, eps=1e-5, dtype=torch.bfloat16)
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    residual = torch.randn_like(x) if with_residual else None

    actual = norm.forward_npu(x, residual)
    expected = norm.forward_native(x, residual)

    if with_residual:
        actual_output, actual_residual = actual
        expected_output, expected_residual = expected
        torch.testing.assert_close(actual_output, expected_output)
        torch.testing.assert_close(actual_residual, expected_residual)
    else:
        torch.testing.assert_close(actual, expected)


# ── RMSNorm residual tests ──


@pytest.mark.cpu
def test_rmsnorm_matches_native_residual_contract():
    """The non-NPU path preserves separate residual-add and RMSNorm math."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    eps = 1e-6
    norm = RMSNorm(4, eps=eps, dtype=torch.bfloat16)
    norm.weight.data.copy_(torch.tensor([1.0, 0.5, 1.5, 2.0], dtype=torch.bfloat16))
    x = torch.tensor([[1.0, -2.0, 3.0, -4.0]], dtype=torch.bfloat16)
    residual = torch.tensor([[0.00390625, 0.0078125, -0.0078125, 0.015625]], dtype=torch.bfloat16)

    expected_residual = residual + x
    expected_fp32 = expected_residual.float()
    expected_output = expected_fp32 * torch.rsqrt(expected_fp32.square().mean(-1, keepdim=True) + eps)
    expected_output = (expected_output * norm.weight.float()).to(x.dtype)
    output, updated_residual = norm.forward_native(x, residual)

    torch.testing.assert_close(updated_residual, expected_residual, atol=0, rtol=0)
    torch.testing.assert_close(output, expected_output, atol=0, rtol=0)


@pytest.mark.parametrize(
    "forward_name",
    ["forward_cuda", "forward_hip", "forward_musa", "forward_xpu"],
)
@pytest.mark.cpu
def test_rmsnorm_non_npu_residual_delegates_to_native(
    monkeypatch: pytest.MonkeyPatch,
    forward_name: str,
):
    """Platform wrappers keep residual arithmetic in forward_native."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    norm = RMSNorm(4, eps=1e-5, dtype=torch.bfloat16)
    x = torch.randn(2, 4, dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    expected_output = torch.randn_like(x)
    expected_residual = torch.randn_like(x)
    captured: dict[str, object] = {}

    def forward_native(native_x: torch.Tensor, native_residual: torch.Tensor | None = None):
        captured.update(x=native_x, residual=native_residual)
        return expected_output, expected_residual

    monkeypatch.setattr(norm, "forward_native", forward_native)

    output, updated_residual = getattr(norm, forward_name)(x, residual)

    assert output is expected_output
    assert updated_residual is expected_residual
    assert captured["x"] is x
    assert captured["residual"] is residual


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.cpu
def test_rmsnorm_npu_matching_residual_dtypes_use_fused_op(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture, dtype: torch.dtype
):
    """Public NPU dispatch retains fused AddRMSNorm for matching input dtypes."""
    from vllm_omni.diffusion.layers import custom_op
    from vllm_omni.diffusion.layers.norm import RMSNorm

    captured: dict[str, object] = {}
    fused_output = torch.randn(2, 4, dtype=dtype)
    fused_residual = torch.randn(2, 4, dtype=dtype)

    def npu_add_rms_norm(
        x: torch.Tensor,
        residual: torch.Tensor,
        gamma: torch.Tensor,
        epsilon: float,
    ):
        captured.update(x=x, residual=residual, gamma=gamma, epsilon=epsilon)
        return fused_output, torch.empty(0), fused_residual

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_add_rms_norm=npu_add_rms_norm),
    )
    mocker.patch.object(custom_op.current_omni_platform, "is_rocm", return_value=False)
    mocker.patch.object(custom_op.current_omni_platform, "is_cuda", return_value=False)
    mocker.patch.object(custom_op.current_omni_platform, "is_npu", return_value=True)
    monkeypatch.setattr("vllm_omni.diffusion.layers.norm._is_npu_tensor", lambda _: True)
    norm = RMSNorm(4, eps=1e-5, dtype=dtype)
    x = torch.randn(2, 4, dtype=dtype)
    residual = torch.randn(2, 4, dtype=dtype)

    output, updated_residual = norm(x, residual)

    assert output is fused_output
    assert updated_residual is fused_residual
    assert captured["x"] is x
    assert captured["residual"] is residual
    assert captured["gamma"] is norm.weight
    assert captured["epsilon"] == 1e-5


@pytest.mark.parametrize(
    ("x_dtype", "residual_dtype"),
    [
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float16),
    ],
)
@pytest.mark.cpu
def test_rmsnorm_npu_mixed_residual_dtypes_preserve_promotion(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    x_dtype: torch.dtype,
    residual_dtype: torch.dtype,
):
    """Mixed NPU inputs use separate addition with PyTorch dtype promotion."""
    from vllm_omni.diffusion.layers import custom_op
    from vllm_omni.diffusion.layers.norm import RMSNorm

    captured: dict[str, object] = {}

    def npu_rms_norm(value: torch.Tensor, gamma: torch.Tensor, epsilon: float):
        captured.update(value=value, gamma=gamma, epsilon=epsilon)
        output = torch.nn.functional.rms_norm(value.float(), (value.shape[-1],), gamma.float(), epsilon)
        return (output.to(value.dtype),)

    fused_add_norm = mocker.Mock(side_effect=AssertionError("Mixed input dtypes must not use fused AddRMSNorm"))
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_rms_norm=npu_rms_norm, npu_add_rms_norm=fused_add_norm),
    )
    mocker.patch.object(custom_op.current_omni_platform, "is_rocm", return_value=False)
    mocker.patch.object(custom_op.current_omni_platform, "is_cuda", return_value=False)
    mocker.patch.object(custom_op.current_omni_platform, "is_npu", return_value=True)
    monkeypatch.setattr("vllm_omni.diffusion.layers.norm._is_npu_tensor", lambda _: True)

    eps = 1e-5
    norm = RMSNorm(4, eps=eps, dtype=x_dtype)
    norm.weight.data.copy_(torch.tensor([1.0, 0.5, 1.5, 2.0], dtype=x_dtype))
    weight_before = norm.weight.detach().clone()
    x = torch.tensor([[1.0, -2.0, 3.0, -4.0]], dtype=x_dtype)
    residual = torch.tensor([[0.00390625, 0.0078125, -0.0078125, 0.015625]], dtype=residual_dtype)
    x_before = x.clone()
    residual_before = residual.clone()

    expected_residual = torch.tensor([[1.00390625, -1.9921875, 2.9921875, -3.984375]], dtype=torch.float32)
    expected_output = expected_residual * torch.rsqrt(expected_residual.square().mean(-1, keepdim=True) + eps)
    expected_output = expected_output * norm.weight.float()

    output, updated_residual = norm(x, residual)

    fused_add_norm.assert_not_called()
    assert captured["value"] is updated_residual
    gamma = captured["gamma"]
    assert isinstance(gamma, torch.Tensor)
    assert gamma.dtype == updated_residual.dtype
    torch.testing.assert_close(gamma, weight_before.float(), atol=0, rtol=0)
    assert captured["epsilon"] == eps
    assert output.dtype == updated_residual.dtype == torch.promote_types(x_dtype, residual_dtype)
    torch.testing.assert_close(updated_residual, expected_residual, atol=0, rtol=0)
    torch.testing.assert_close(output, expected_output, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x, x_before, atol=0, rtol=0)
    torch.testing.assert_close(residual, residual_before, atol=0, rtol=0)
    torch.testing.assert_close(norm.weight, weight_before, atol=0, rtol=0)


# ── RMSNorm compile-path regression tests ──


@pytest.mark.cpu
def test_rmsnorm_forward_cuda_does_not_call_fused_during_compile(mocker: MockerFixture) -> None:
    """Regression: _forward_fused must not be called during torch.compile tracing.

    Under HSDP, RMSNorm.weight is a DTensor. Accessing .data on a DTensor inside
    _forward_fused during tracing produces an orphan all-gather node outside the
    compile boundary, causing inductor's compute_ancestors to raise KeyError.
    The is_compiling() guard in forward_cuda/forward_hip prevents this by routing
    to forward_native during tracing.

    If someone removes the guard, this test will catch the regression by asserting
    that _forward_fused was not called while is_compiling() returns True.
    """
    from vllm_omni.diffusion.layers.norm import RMSNorm

    norm = RMSNorm(hidden_size=64)
    x = torch.randn(2, 4, 64)

    mock_fused = mocker.patch.object(norm, "_forward_fused", wraps=norm._forward_fused)
    mocker.patch("torch.compiler.is_compiling", return_value=True)

    out = norm.forward_cuda(x)

    mock_fused.assert_not_called()
    assert out.shape == x.shape


@pytest.mark.cpu
def test_rmsnorm_forward_hip_does_not_call_fused_during_compile(mocker: MockerFixture) -> None:
    """Regression: same guard must be present in forward_hip.

    forward_hip is the entry point on ROCm (AMD GPU). It must behave identically
    to forward_cuda with respect to the is_compiling() guard.
    """
    from vllm_omni.diffusion.layers.norm import RMSNorm

    norm = RMSNorm(hidden_size=64)
    x = torch.randn(2, 4, 64)

    mock_fused = mocker.patch.object(norm, "_forward_fused", wraps=norm._forward_fused)
    mocker.patch("torch.compiler.is_compiling", return_value=True)

    out = norm.forward_hip(x)

    mock_fused.assert_not_called()
    assert out.shape == x.shape


@pytest.mark.cpu
def test_rmsnorm_skips_fused_kernel_for_empty_input(mocker: MockerFixture) -> None:
    """Regression: the fused kernel fails to launch on a zero-token tensor and leaves a sticky CUDA error."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    norm = RMSNorm(hidden_size=64)
    x = torch.randn(1, 0, 64)
    mock_fused = mocker.patch.object(norm, "_forward_fused", wraps=norm._forward_fused)

    assert norm.forward_cuda(x).shape == x.shape
    assert norm.forward_hip(x).shape == x.shape
    mock_fused.assert_not_called()


@pytest.mark.cpu
def test_rmsnorm_matches_reference_implementation():
    """Verify RMSNorm matches a reference implementation."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    def reference_rmsnorm(x, weight, eps):
        """Reference RMSNorm implementation."""
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        out = x * torch.rsqrt(variance + eps)
        out = weight.to(torch.float32) * out
        return out.to(input_dtype)

    hidden_size = 128
    eps = 1e-6
    torch.manual_seed(123)

    norm = RMSNorm(hidden_size, eps=eps)

    # Test with various dtypes
    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        x = torch.randn(4, 8, hidden_size, dtype=dtype)
        expected = reference_rmsnorm(x, norm.weight, eps)
        out = norm(x)
        torch.testing.assert_close(out, expected, atol=1e-3, rtol=1e-3)


# ── CustomOp dispatch tests ──


@pytest.mark.cpu
def test_layernorm_inherits_from_customop():
    """LayerNorm inherits from CustomOp for platform dispatch."""
    from vllm_omni.diffusion.layers.custom_op import CustomOp
    from vllm_omni.diffusion.layers.norm import LayerNorm

    norm = LayerNorm(64)
    assert isinstance(norm, CustomOp)


@pytest.mark.cpu
def test_rmsnorm_inherits_from_customop():
    """RMSNorm inherits from CustomOp for platform dispatch."""
    from vllm_omni.diffusion.layers.custom_op import CustomOp
    from vllm_omni.diffusion.layers.norm import RMSNorm

    norm = RMSNorm(64)
    assert isinstance(norm, CustomOp)


@pytest.mark.cpu
def test_layernorm_has_platform_methods():
    """LayerNorm has forward methods for each platform."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    norm = LayerNorm(64)

    assert hasattr(norm, "forward_cuda")
    assert hasattr(norm, "forward_hip")
    assert hasattr(norm, "forward_xpu")
    assert hasattr(norm, "forward_npu")
    assert hasattr(norm, "forward_native")


@pytest.mark.cpu
def test_rmsnorm_has_platform_methods():
    """RMSNorm has forward methods for each platform."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    norm = RMSNorm(64)

    assert hasattr(norm, "forward_cuda")
    assert hasattr(norm, "forward_hip")
    assert hasattr(norm, "forward_xpu")
    assert hasattr(norm, "forward_npu")
    assert hasattr(norm, "forward_native")


@pytest.mark.cpu
def test_layernorm_forward_native_directly():
    """LayerNorm.forward_native can be called directly."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 64
    norm = LayerNorm(dim)
    x = torch.randn(2, 4, dim)

    out = norm.forward_native(x)

    assert out.shape == (2, 4, dim)


@pytest.mark.cpu
def test_rmsnorm_forward_native_directly():
    """RMSNorm.forward_native can be called directly."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 64
    norm = RMSNorm(hidden_size)
    x = torch.randn(2, 4, hidden_size)

    out = norm.forward_native(x)

    assert out.shape == (2, 4, hidden_size)


# ── Edge case tests ──


@pytest.mark.cpu
def test_layernorm_with_large_dim():
    """LayerNorm works with large hidden dimensions."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 4096
    norm = LayerNorm(dim)
    x = torch.randn(1, 16, dim)

    out = norm(x)

    assert out.shape == (1, 16, dim)


@pytest.mark.cpu
def test_rmsnorm_with_large_dim():
    """RMSNorm works with large hidden dimensions."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 4096
    norm = RMSNorm(hidden_size)
    x = torch.randn(1, 16, hidden_size)

    out = norm(x)

    assert out.shape == (1, 16, hidden_size)


@pytest.mark.cpu
def test_layernorm_with_single_element_batch():
    """LayerNorm works with batch size of 1."""
    from vllm_omni.diffusion.layers.norm import LayerNorm

    dim = 64
    norm = LayerNorm(dim)
    x = torch.randn(1, 1, dim)

    out = norm(x)

    assert out.shape == (1, 1, dim)


@pytest.mark.cpu
def test_rmsnorm_with_single_element_batch():
    """RMSNorm works with batch size of 1."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 64
    norm = RMSNorm(hidden_size)
    x = torch.randn(1, 1, hidden_size)

    out = norm(x)

    assert out.shape == (1, 1, hidden_size)


# ── Fused vs Native correctness tests ──


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_rmsnorm_fused_native_parity_cuda():
    """Verify fused and native RMSNorm parity on CUDA and ROCm.

    Call the fused kernel directly so the runtime fallback to forward_native
    cannot hide a missing or failing vllm._custom_ops.rms_norm kernel.
    """
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 128
    eps = 1e-6
    torch.manual_seed(42)

    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        torch.manual_seed(42)
        norm = RMSNorm(hidden_size, eps=eps).cuda()
        norm.weight.data = norm.weight.data.to(dtype)

        x = torch.randn(4, 8, hidden_size, dtype=dtype, device="cuda")

        out_fused = norm._forward_fused(x)
        out_native = norm.forward_native(x)

        torch.testing.assert_close(out_fused, out_native, atol=1e-3, rtol=1e-3)


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_rmsnorm_fused_native_parity_large_tensor():
    """Verify fused and native RMSNorm parity with large tensors.

    Tests realistic tensor sizes used in diffusion models.
    """
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 4096
    batch_size = 16
    seq_len = 1024
    eps = 1e-6

    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        torch.manual_seed(123)
        norm = RMSNorm(hidden_size, eps=eps).cuda()
        norm.weight.data = norm.weight.data.to(dtype)

        x = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, device="cuda")

        out_fused = norm._forward_fused(x)
        out_native = norm.forward_native(x)

        torch.testing.assert_close(out_fused, out_native, atol=1e-2, rtol=1e-2)


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_rmsnorm_fused_native_parity_2d_input():
    """Verify fused and native RMSNorm parity with 2D input tensors."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 256
    batch_size = 32
    eps = 1e-6

    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        torch.manual_seed(456)
        norm = RMSNorm(hidden_size, eps=eps).cuda()
        norm.weight.data = norm.weight.data.to(dtype)

        x = torch.randn(batch_size, hidden_size, dtype=dtype, device="cuda")

        out_fused = norm._forward_fused(x)
        out_native = norm.forward_native(x)

        torch.testing.assert_close(out_fused, out_native, atol=1e-3, rtol=1e-3)


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_rmsnorm_fused_native_parity_custom_weight():
    """Verify fused and native RMSNorm parity with non-default weights.

    Note: bfloat16 requires wider tolerance because the fused CUDA kernel
    (vllm._custom_ops.rms_norm) computes in bf16 precision internally,
    while forward_native uses float32 intermediates. With random custom
    weights (not the default ones-weight), this precision gap exceeds 1e-3.

    The gap surfaced after upstream vLLM routed RMSNorm through the vLLM IR
    op (ir.ops.rms_norm) — see upstream commit 40bb17502
    "[vLLM IR] 1/N Implement IR skeleton and rms_norm op (#33825)" — which
    changed which fused kernel/precision path the layer dispatches to.
    """
    from vllm_omni.diffusion.layers.norm import RMSNorm

    hidden_size = 64
    eps = 1e-6

    # Per-dtype tolerances: bf16 fused kernel has inherent precision limit
    atol_map = {torch.float32: 1e-3, torch.float16: 1e-3, torch.bfloat16: 2e-2}
    rtol_map = {torch.float32: 1e-3, torch.float16: 1e-3, torch.bfloat16: 1e-2}

    for dtype in [torch.float32, torch.float16, torch.bfloat16]:
        torch.manual_seed(789)
        norm = RMSNorm(hidden_size, eps=eps).cuda()
        norm.weight.data = torch.randn(hidden_size, dtype=dtype, device="cuda")

        x = torch.randn(2, 4, hidden_size, dtype=dtype, device="cuda")

        out_fused = norm._forward_fused(x)
        out_native = norm.forward_native(x)

        torch.testing.assert_close(out_fused, out_native, atol=atol_map[dtype], rtol=rtol_map[dtype])


@pytest.mark.cpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_residual", [False, True])
def test_rmsnorm_hip_avoids_precompiled_cuda_kernel(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, with_residual: bool
) -> None:
    from vllm_omni.diffusion.layers.norm import RMSNorm

    monkeypatch.setenv("VLLM_OMNI_ROCM_NATIVE_DIFFUSION_OPS", "1")
    cuda_forward = mocker.patch.object(RMSNorm, "forward_cuda", side_effect=AssertionError("unsupported fused kernel"))
    norm = RMSNorm(128, eps=1e-5, dtype=dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 1.5, 128, dtype=dtype))
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(2, 3, 128, generator=generator, dtype=dtype)
    residual = torch.randn(2, 3, 128, generator=generator, dtype=dtype) if with_residual else None
    combined = x + residual if residual is not None else x
    expected = torch.nn.functional.rms_norm(combined.float(), (128,), norm.weight.float(), norm.variance_epsilon).to(
        dtype
    )

    result = norm.forward_hip(x, residual)
    cuda_forward.assert_not_called()
    if residual is not None:
        output, updated_residual = result
        torch.testing.assert_close(updated_residual, combined)
    else:
        output = result
    torch.testing.assert_close(output, expected)
    assert output.dtype == dtype


@pytest.mark.cpu
def test_rmsnorm_hip_uses_cuda_path_by_default(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.layers.norm import RMSNorm

    monkeypatch.delenv("VLLM_OMNI_ROCM_NATIVE_DIFFUSION_OPS", raising=False)
    sentinel = torch.zeros(1)
    cuda_forward = mocker.patch.object(RMSNorm, "forward_cuda", return_value=sentinel)
    x = torch.randn(2, 16)

    assert RMSNorm(16).forward_hip(x) is sentinel
    cuda_forward.assert_called_once_with(x, None)


@pytest.mark.cpu
def test_layernorm_forward_npu_falls_back_to_native_on_cpu_tensor(monkeypatch: pytest.MonkeyPatch) -> None:
    """LayerNorm.forward_npu must fall back to forward_native for CPU tensors even when mindiesd is present."""
    from vllm_omni.diffusion.layers import norm as norm_mod
    from vllm_omni.diffusion.layers.norm import LayerNorm

    fake_mindiesd = types.ModuleType("mindiesd")

    def _boom(*_args, **_kwargs):
        raise AssertionError("mindiesd.fast_layernorm must not be called on CPU tensors")

    setattr(fake_mindiesd, "fast_layernorm", _boom)
    monkeypatch.setattr(norm_mod, "_HAS_MINDIESD", True)
    monkeypatch.setitem(sys.modules, "mindiesd", fake_mindiesd)

    layer = LayerNorm(32, eps=1e-6)
    x = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    out = layer.forward_npu(x)
    expected = layer.forward_native(x)
    torch.testing.assert_close(out, expected)
    assert out.dtype == torch.bfloat16


@pytest.mark.cpu
def test_wan_rmsnorm_vae_forward_npu_falls_back_to_native_on_cpu_tensor() -> None:
    """RMSNormVAE.forward_npu must fall back to forward_native on CPU tensors without calling torch_npu."""
    from vllm_omni.diffusion.models.wan2_2.norm import RMSNormVAE

    layer = RMSNormVAE(16, channel_first=True, images=False, bias=True)
    x = torch.randn(1, 16, 2, 4, 4, dtype=torch.float32)
    out = layer.forward_npu(x)
    expected = layer.forward_native(x)
    torch.testing.assert_close(out, expected)


@pytest.mark.cpu
def test_wan_rmsnorm_vae_forward_npu_uses_current_gamma_after_offload(monkeypatch: pytest.MonkeyPatch) -> None:
    """RMSNormVAE.forward_npu must not retain a stale gamma view across CPU offload cycles."""
    from vllm_omni.diffusion.models.wan2_2.norm import RMSNormVAE

    seen_storage_ptrs: list[int] = []

    class _FakeNpuTensor:
        device = types.SimpleNamespace(type="npu")

        def __init__(self, data: torch.Tensor) -> None:
            self.data = data

        def transpose(self, dim0: int, dim1: int) -> "_FakeNpuTensor":
            return _FakeNpuTensor(self.data.transpose(dim0, dim1))

    fake_torch_npu = types.ModuleType("torch_npu")

    def _fake_npu_rms_norm(x: _FakeNpuTensor, gamma: torch.Tensor, epsilon: float = 1e-6) -> tuple[torch.Tensor]:
        seen_storage_ptrs.append(gamma.untyped_storage().data_ptr())
        out = torch.nn.functional.rms_norm(x.data, (gamma.shape[0],), gamma, eps=epsilon)
        return (out,)

    setattr(fake_torch_npu, "npu_rms_norm", _fake_npu_rms_norm)
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)

    layer = RMSNormVAE(16, channel_first=True, images=False, bias=False)
    x_data = torch.randn(1, 16, 2, 4, 4, dtype=torch.float32)

    # First encode: gamma has initial storage filled with 1.0.
    first_gamma_data = layer.gamma.data
    first_ptr = first_gamma_data.untyped_storage().data_ptr()
    first_ref = weakref.ref(first_gamma_data)
    out1 = layer.forward_npu(_FakeNpuTensor(x_data))
    assert seen_storage_ptrs[-1] == first_ptr

    # Simulate CPU offload and re-upload replacing parameter storage with same device/dtype.
    layer.to("cpu")
    layer.gamma.data = torch.full_like(layer.gamma.data, 2.0)
    second_ptr = layer.gamma.untyped_storage().data_ptr()
    assert second_ptr != first_ptr
    del first_gamma_data
    gc.collect()
    assert first_ref() is None

    # Second encode must read from the current parameter storage, not the previous allocation.
    out2 = layer.forward_npu(_FakeNpuTensor(x_data))
    assert seen_storage_ptrs[-1] == second_ptr
    torch.testing.assert_close(out2, out1 * 2.0)
