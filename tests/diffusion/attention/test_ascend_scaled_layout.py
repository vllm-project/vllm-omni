# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.platforms.npu.attention import scaled_layout

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@torch.inference_mode()
@pytest.mark.parametrize(("length", "used", "heads"), [(65, 61, 7), (32, 32, 14)])
def test_a5_scaled_layout_preserves_prefix_attention(monkeypatch, length, used, heads):
    monkeypatch.setattr(scaled_layout, "HAS_TRITON", True)
    monkeypatch.setattr(scaled_layout, "is_a5", lambda device: True)

    def transpose(x, *, to_bnsd):
        return (x * (1 / 256.0 if to_bnsd else 256.0)).transpose(1, 2).contiguous()

    monkeypatch.setattr(scaled_layout, "_scale_transpose", transpose)
    q, k, v = torch.randn(3, 1, length, heads, 128, dtype=torch.bfloat16).unbind()
    cu = torch.tensor([0, used, length] if used < length else [0, used], dtype=torch.int32)
    extra = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=used, max_seqlen_k=used, laser_input_scale=256.0)
    result = torch.randn_like(q).transpose(1, 2).contiguous()
    forward = Mock(return_value=result)
    monkeypatch.setitem(sys.modules, "mindiesd", Mock(attention_forward=forward))
    impl = FlashAttentionImpl(num_heads=heads, head_size=128, softmax_scale=0.5, causal=False)
    actual = impl._forward_prefix_kv_slice_npu(q, k, v, extra)
    assert forward.call_count == 1
    assert forward.call_args.kwargs == dict(
        attn_mask=None,
        opt_mode="manual",
        op_type="fused_attn_score",
        layout="BNSD",
        head_first=True,
        scale=0.5 * 256.0**2,
    )
    for tensor, source in zip(forward.call_args.args, (q, k[:, :used], v[:, :used]), strict=True):
        assert tensor.is_contiguous()
        assert torch.equal(tensor.view(torch.int16), (source / 256.0).transpose(1, 2).view(torch.int16))
    assert torch.equal(actual.view(torch.int16), (result.transpose(1, 2) * 256.0).view(torch.int16))


@torch.inference_mode()
@pytest.mark.parametrize("case", ["no_triton", "other_device", "strided", "dtype", "head_width", "grad", "compile"])
def test_a5_scaled_layout_declines_unsupported_inputs(monkeypatch, case):
    monkeypatch.setattr(scaled_layout, "HAS_TRITON", case != "no_triton")
    monkeypatch.setattr(scaled_layout, "is_a5", lambda device: case != "other_device")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: case == "compile")
    dtype = torch.float32 if case == "dtype" else torch.bfloat16
    q = torch.zeros(1, 64, 2, 64 if case == "head_width" else 128, dtype=dtype)
    if case == "strided":
        q = q[:, ::2]
    with torch.set_grad_enabled(case == "grad"):
        assert scaled_layout.try_scaled_attention(Mock(), q, q, q, 0.5) is None


@pytest.mark.parametrize("scale", [1.0, 128.0])
@torch.inference_mode()
def test_prefix_attention_keeps_other_scale_factors(monkeypatch, scale):
    forward = Mock(side_effect=lambda q, k, v, **kwargs: q)
    monkeypatch.setitem(sys.modules, "mindiesd", Mock(attention_forward=forward))
    monkeypatch.setattr(
        scaled_layout, "try_scaled_attention", Mock(side_effect=AssertionError("unexpected fused path"))
    )
    impl = FlashAttentionImpl(num_heads=2, head_size=128, softmax_scale=0.5, causal=False)
    q = torch.ones((1, 33, 2, 128), dtype=torch.bfloat16)
    cu = torch.tensor([0, 33], dtype=torch.int32)
    extra = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=33, max_seqlen_k=33, laser_input_scale=scale)
    actual = impl._forward_prefix_kv_slice_npu(q, q, q, extra)
    assert torch.equal(actual, q)
    assert forward.call_args.kwargs["scale"] == 0.5 * scale**2
    assert forward.call_args.kwargs.get("head_first", False) is False
