# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression contracts for H3 RoPE dispatch, shared coefficients and compile selection."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.models.minimax_h3.test_minimax_h3_vae_omni_ops import _model, _reference_rope
from vllm_omni.diffusion.models.minimax_h3 import vae_ops

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _NPUTensor(torch.Tensor):
    """Expose NPU metadata while executing a dispatch contract with CPU tensors."""

    @property
    def device(self):
        return SimpleNamespace(type="npu", index=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "soc,jit,rotary_width,fused_calls",
    [
        ("Ascend910B4", True, 48, 0),
        ("Ascend910B4", False, 48, 2),
        ("Ascend910B4", True, 128, 2),
        ("Ascend910_9391", False, 48, 2),
    ],
)
def test_attention_rope_dispatch_keeps_a2_jit_outside_unsupported_width(
    monkeypatch, dtype, soc, jit, rotary_width, fused_calls
):
    """Unsupported A2 JIT calls retain the native result and unrotated suffix."""
    head_dim = 128 if rotary_width == 128 else 64
    projection = torch.randn(1, 3, 1, 3 * head_dim, dtype=dtype)
    cos = torch.randn(1, 3, 1, rotary_width, dtype=dtype)
    sin = torch.randn_like(cos)
    query, key, value = projection.chunk(3, dim=-1)
    expected = (_reference_rope(query, cos, sin) + _reference_rope(key, cos, sin) + value).flatten(2)
    calls = []
    backend = SimpleNamespace(is_jit_compile_false=lambda: not jit, get_device_name=lambda _: soc)
    monkeypatch.setattr(torch, "npu", backend, raising=False)
    monkeypatch.setattr(vae_ops.current_omni_platform, "is_npu", lambda: True)

    def fused(tensor, coefficients_cos, coefficients_sin):
        calls.append(tensor.shape)
        return _reference_rope(tensor, coefficients_cos, coefficients_sin)

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=fused))
    attn = SimpleNamespace(
        dim_head=head_dim,
        spatial_parallel=False,
        to_qkv=lambda _: projection.as_subclass(_NPUTensor),
        norm_q=None,
        norm_k=None,
        perform_attention=lambda q, k, v, _: q + k + v,
        to_out=nn.Identity(),
    )
    result = vae_ops._patched_attention_forward(
        attn,
        torch.empty(1, 3, head_dim),
        (cos.as_subclass(_NPUTensor), sin.as_subclass(_NPUTensor)),
    )
    assert len(calls) == fused_calls
    assert torch.equal(result.as_subclass(torch.Tensor), expected)


@pytest.mark.parametrize("value", ["1", "true", " yes ", "ON", "0", "false"])
def test_rope_compile_selection_preserves_native_attention_and_optimized_norms(monkeypatch, value):
    """The checkpoint compile option owns RoPE without disabling norm replacement."""
    monkeypatch.setenv("MINIMAX_H3_VAE_DECODER_VIT_ROPE_TORCH_COMPILE", value)
    for backend in ("is_rocm", "is_cuda", "is_npu", "is_xpu", "is_musa"):
        monkeypatch.setattr(vae_ops.current_omni_platform, backend, lambda: False)
    model = _model().eval()
    block = model.decoder.transformer_blocks[0]
    original_forward = block.attn.forward.__func__
    vae_ops.patch_minimax_h3_video_vae(model)
    assert isinstance(block.attn.norm_q, vae_ops._NonAffineRMSNorm)
    assert isinstance(block.attn.norm_k, vae_ops._NonAffineRMSNorm)
    assert (block.attn.forward.__func__ is original_forward) is (value.strip().lower() in ("1", "true", "yes", "on"))
    norm = block.attn.norm_q
    forward = block.attn.forward.__func__
    vae_ops.patch_minimax_h3_video_vae(model)
    assert block.attn.norm_q is norm
    assert block.attn.forward.__func__ is forward


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch,coefficient_batch,matching_dtype", [(1, 1, False), (2, 2, False), (2, 1, True)])
def test_attention_prepares_shared_rotary_coefficients_once(
    monkeypatch, dtype, batch, coefficient_batch, matching_dtype
):
    """Only the two coefficient tensors are materialized, not one pair per Q/K."""
    for backend in ("is_rocm", "is_cuda", "is_npu", "is_xpu", "is_musa"):
        monkeypatch.setattr(vae_ops.current_omni_platform, backend, lambda: False)
    monkeypatch.delenv("MINIMAX_H3_VAE_DECODER_VIT_ROPE_TORCH_COMPILE", raising=False)
    attn = _model().decoder.transformer_blocks[0].attn.to(dtype=dtype).eval()
    input_ = torch.randn(batch, 3, 16, dtype=dtype)
    coefficient_dtype = dtype if matching_dtype else torch.float32
    cos = torch.randn(coefficient_batch, 3, 1, 6, dtype=coefficient_dtype)
    sin = torch.randn_like(cos)
    reference = attn(input_, (cos, sin))
    vae_ops._patch_attention(attn)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        result = attn(input_, (cos, sin))
    copies = [
        event
        for event in profile.events()
        if event.name == "aten::_to_copy" and event.input_shapes and event.input_shapes[0] == list(cos.shape)
    ]
    assert len(copies) == (0 if matching_dtype else 2)
    assert torch.equal(result, reference)


def test_supported_rotary_kernel_failure_remains_visible(monkeypatch):
    """The new capability gate must not swallow failures in a supported kernel."""
    projection = torch.randn(1, 2, 1, 192, dtype=torch.float16).as_subclass(_NPUTensor)
    cos = torch.randn(1, 2, 1, 48, dtype=torch.float16).as_subclass(_NPUTensor)
    error = RuntimeError("injected supported rotary failure")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_jit_compile_false=lambda: True), raising=False)
    monkeypatch.setattr(vae_ops.current_omni_platform, "is_npu", lambda: True)

    def fail(*args):
        raise error

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=fail))
    attn = SimpleNamespace(
        dim_head=64,
        spatial_parallel=False,
        to_qkv=lambda _: projection,
        norm_q=None,
        norm_k=None,
        perform_attention=lambda *args: pytest.fail("attention must not run after the rotary failure"),
        to_out=nn.Identity(),
    )
    with pytest.raises(RuntimeError) as raised:
        vae_ops._patched_attention_forward(attn, torch.empty(1, 2, 64), (cos, cos))
    assert raised.value is error


@pytest.mark.parametrize(
    "batch,heads,fused_calls",
    [(1000, 1, 2), (1001, 1, 0), (1, 1000, 2), (1, 1001, 0), (4, 256, 2), (4, 257, 0)],
)
def test_a2_jit_batch_head_and_broadcast_limits(monkeypatch, batch, heads, fused_calls):
    """Exact limits remain eligible; oversized layouts execute the native arithmetic."""
    projection = torch.ones(batch, 1, heads, 384, dtype=torch.float16).as_subclass(_NPUTensor)
    cos = torch.ones(1, 1, 1, 128, dtype=torch.float16).as_subclass(_NPUTensor)
    calls = []
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_jit_compile_false=lambda: False, get_device_name=lambda _: "Ascend910B4"),
        raising=False,
    )
    monkeypatch.setattr(vae_ops.current_omni_platform, "is_npu", lambda: True)

    def fused(tensor, coefficients_cos, coefficients_sin):
        calls.append(tensor.shape)
        return tensor

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=fused))
    attn = SimpleNamespace(
        dim_head=128,
        spatial_parallel=False,
        to_qkv=lambda _: projection,
        norm_q=None,
        norm_k=None,
        perform_attention=lambda q, k, v, _: q + k + v,
        to_out=nn.Identity(),
    )
    result = vae_ops._patched_attention_forward(attn, torch.empty(batch, 1, 128), (cos, torch.zeros_like(cos)))
    assert len(calls) == fused_calls
    assert torch.equal(result.as_subclass(torch.Tensor), torch.full((batch, 1, heads * 128), 3.0, dtype=torch.float16))
