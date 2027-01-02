# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.npu import is_a5
from vllm_omni.platforms.npu.attention import scaled_layout

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _prefix_metadata(length, used, device, scale=256.0):
    cu = torch.tensor([0, used, length] if used < length else [0, used], dtype=torch.int32, device=device)
    return AttentionMetadata(
        extra={
            "npu_attn_varlen": True,
            "cu_seqlens_q": cu,
            "cu_seqlens_k": cu,
            "max_seqlen_q": used,
            "max_seqlen_k": used,
            "laser_input_scale": scale,
        }
    )


@pytest.mark.cpu
@torch.inference_mode()
@pytest.mark.parametrize(("length", "used", "heads"), [(65, 61, 7), (32, 32, 14)])
def test_a5_scaled_layout_preserves_prefix_attention(monkeypatch, mocker, length, used, heads):
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    monkeypatch.setattr(scaled_layout, "HAS_TRITON", True)
    monkeypatch.setattr(scaled_layout, "is_a5", lambda device: True)

    def transpose(x, *, to_bnsd):
        return (x * (1 / 256.0 if to_bnsd else 256.0)).transpose(1, 2).contiguous()

    monkeypatch.setattr(scaled_layout, "_scale_transpose", transpose)
    q, k, v = torch.randn(3, 1, length, heads, 128, dtype=torch.bfloat16).unbind()
    extra = _prefix_metadata(length, used, q.device).extra
    result = torch.randn_like(q).transpose(1, 2).contiguous()
    forward = mocker.Mock(return_value=result)
    monkeypatch.setitem(sys.modules, "mindiesd", mocker.Mock(attention_forward=forward))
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


@pytest.mark.cpu
@pytest.mark.parametrize("case", ["no_triton", "other_device", "strided", "dtype", "head_width", "grad", "compile"])
def test_a5_scaled_layout_falls_back_to_eager(monkeypatch, mocker, case):
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    monkeypatch.setattr(scaled_layout, "HAS_TRITON", case != "no_triton")
    monkeypatch.setattr(scaled_layout, "is_a5", lambda device: case != "other_device")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: case == "compile")
    dtype = torch.float32 if case == "dtype" else torch.bfloat16
    q = torch.ones(1, 64, 2, 64 if case == "head_width" else 128, dtype=dtype)
    if case == "strided":
        q = q[:, ::2]
    k, v = q * 2, q * 3
    used = q.size(1) - 5
    forward = mocker.Mock(return_value=q * 4)
    monkeypatch.setitem(sys.modules, "mindiesd", mocker.Mock(attention_forward=forward))
    impl = FlashAttentionImpl(num_heads=2, head_size=q.size(-1), softmax_scale=0.5, causal=False)
    with torch.set_grad_enabled(case == "grad"):
        actual = impl.forward_fa_npu(q, k, v, _prefix_metadata(q.size(1), used, q.device))

    assert forward.call_count == 1
    assert not forward.call_args.kwargs.get("head_first", False)
    assert forward.call_args.kwargs["scale"] == 0.5 * 256.0**2
    assert forward.call_args.kwargs["attn_mask"] is None
    for got, source in zip(forward.call_args.args, (q, k[:, :used], v[:, :used]), strict=True):
        assert torch.equal(got, source / 256.0)
    assert torch.equal(actual, forward.return_value * 256.0)


@pytest.mark.cpu
@pytest.mark.parametrize("scale", [1.0, 128.0])
@torch.inference_mode()
def test_prefix_attention_keeps_other_scale_factors(monkeypatch, mocker, scale):
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    forward = mocker.Mock(side_effect=lambda q, k, v, **kwargs: q)
    monkeypatch.setitem(sys.modules, "mindiesd", mocker.Mock(attention_forward=forward))
    monkeypatch.setattr(
        scaled_layout, "try_scaled_attention", mocker.Mock(side_effect=AssertionError("unexpected fused path"))
    )
    impl = FlashAttentionImpl(num_heads=2, head_size=128, softmax_scale=0.5, causal=False)
    q = torch.ones((1, 33, 2, 128), dtype=torch.bfloat16)
    extra = _prefix_metadata(33, 33, q.device, scale).extra
    actual = impl._forward_prefix_kv_slice_npu(q, q, q, extra)
    assert torch.equal(actual, q)
    assert forward.call_args.kwargs["scale"] == 0.5 * scale**2
    assert forward.call_args.kwargs.get("head_first", False) is False


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.parametrize(
    ("used", "strided", "heads"),
    [
        pytest.param(104064, False, 14, id="full-kv"),
        pytest.param(104018, False, 14, id="sliced-kv"),
        pytest.param(104018, True, 14, id="strided-query-fallback"),
        pytest.param(104018, False, 11, id="sliced-kv-11-heads"),
    ],
)
@torch.inference_mode()
def test_a5_native_prefix_attention_parity(monkeypatch, mocker, used, strided, heads):
    if not current_omni_platform.is_npu() or not is_a5():
        pytest.skip("Requires an Ascend 950 NPU")

    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    from mindiesd import attention_forward

    device = current_omni_platform.get_torch_device()
    length, width = 104064, 128
    scale = width**-0.5
    rng = torch.Generator().manual_seed(1101)
    q, k, v = (torch.randn(1, length, heads, width, generator=rng, dtype=torch.bfloat16).to(device) for _ in range(3))
    if strided:
        q = q.transpose(1, 2).contiguous().transpose(1, 2)
        assert not q.is_contiguous()
    if used < length:
        v[:, used:].fill_(256.0)

    expected = (
        attention_forward(
            q / 256.0,
            k[:, :used] / 256.0,
            v[:, :used] / 256.0,
            attn_mask=None,
            opt_mode="manual",
            op_type="fused_attn_score",
            layout="BNSD",
            scale=scale * 256.0**2,
        )
        * 256.0
    )
    dispatch = mocker.spy(scaled_layout, "try_scaled_attention")
    impl = FlashAttentionImpl(num_heads=heads, head_size=width, softmax_scale=scale, causal=False)
    actual = impl.forward_fa_npu(q, k, v, _prefix_metadata(length, used, device))

    assert dispatch.call_count == 1
    assert actual is not None
    if strided:
        assert dispatch.spy_return is None
    else:
        assert dispatch.spy_return is actual
    assert actual.shape == expected.shape == q.shape
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert torch.isfinite(actual).all().item()
    assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))
