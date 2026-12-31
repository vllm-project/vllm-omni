# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-GPU D128 parity with the noncausal BF16 cases in test_flash_attn_fp8_cuda_native."""

from importlib import import_module
from importlib.util import find_spec
from inspect import signature

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_BACKEND = "vllm_omni.diffusion.attention.backends.aiter_mha_v4"
_DIM = 128


@pytest.fixture
def fp8_forward(mocker):
    """Exercise the Omni adapter when available and identify direct AITER qualification separately."""
    from aiter.jit.utils.chip_info import get_gfx

    mha = import_module("aiter.ops.mha_v4")
    backend = import_module(_BACKEND) if find_spec(_BACKEND) is not None else None
    fmt = mha.native_fp8_format()
    arch = get_gfx()
    assert arch in ("gfx942", "gfx950")
    dtype = torch.float8_e4m3fnuz if arch == "gfx942" else torch.float8_e4m3fn
    print(f"arch={arch} format={fmt.name} path={'Omni AITER_MHA_V4' if backend else 'AITER only'}")

    packed_signature = signature(mha.mha_v4_packed)
    packed = mocker.spy(mha, "mha_v4_packed")

    def run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        packed.reset_mock()
        if backend is None:
            out = mha.mha_v4(q.contiguous(), k.contiguous(), v.contiguous(), fmt, fmt, fmt, softmax_scale=_DIM**-0.5)
        else:
            impl = backend.AiterMhaV4Impl(
                num_heads=q.shape[2],
                num_kv_heads=k.shape[2],
                head_size=_DIM,
                softmax_scale=_DIM**-0.5,
                backend_kwargs={"format": "fp8"},
            )
            out = impl.forward_hip(q, k, v)

        packed.assert_called_once()
        args = packed_signature.bind(*packed.call_args.args, **packed.call_args.kwargs).arguments
        for name in ("q", "k", "v"):
            assert args[name].dtype == dtype
            assert args[f"{name}_format"] == fmt
            assert args[f"{name}_scale_mode"] == mha.AttentionScaleMode.F32_PER_TENSOR
            scale = args[f"{name}_descale"]
            assert scale.dtype == torch.float32 and scale.numel() == 1
            assert torch.isfinite(scale).all() and scale.item() > 0
        assert out.shape == q.shape and out.dtype == q.dtype and out.device == q.device
        assert torch.isfinite(out).all()
        return out

    return run


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("q_heads,kv_heads", [(4, 4), (4, 2), (8, 2), (4, 1)])
@torch.inference_mode()
def test_fp8_per_tensor(fp8_forward, q_heads, kv_heads):
    torch.manual_seed(17)
    q = torch.randn(2, q_heads, 128, _DIM, device="cuda", dtype=torch.bfloat16)
    q *= torch.linspace(0.25, 2.0, q_heads, device=q.device)[None, :, None, None]
    q = q.transpose(1, 2)
    k = torch.randn(2, 192, kv_heads, _DIM, device=q.device, dtype=q.dtype)
    v = torch.randn_like(k)
    repeat = q_heads // kv_heads
    reference = F.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().repeat_interleave(repeat, dim=2).transpose(1, 2),
        v.float().repeat_interleave(repeat, dim=2).transpose(1, 2),
    ).transpose(1, 2)
    actual = fp8_forward(q, k, v)
    axes = (0, 1, 3)
    relative_l1 = (actual.float() - reference).abs().mean(dim=axes) / reference.abs().mean(dim=axes)
    print(f"heads={q_heads}/{kv_heads} relative_l1_per_head={relative_l1.tolist()}")
    assert (relative_l1 < 0.08).all(), relative_l1


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@torch.inference_mode()
def test_fp8_fused_qkv_views(fp8_forward):
    torch.manual_seed(17)
    qkv = torch.randn(2, 256, 3, 4, _DIM, device="cuda", dtype=torch.bfloat16)
    original = qkv.clone()
    q, k, v = qkv.unbind(2)
    actual = fp8_forward(q, k, v)
    torch.testing.assert_close(qkv, original, rtol=0, atol=0)
    reference = F.scaled_dot_product_attention(
        q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2)
    ).transpose(1, 2)
    relative_l1 = (actual.float() - reference).abs().mean((0, 1, 3)) / reference.abs().mean((0, 1, 3))
    assert (relative_l1 < 0.08).all(), relative_l1
    expected = fp8_forward(q.contiguous(), k.contiguous(), v.contiguous())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@torch.inference_mode()
def test_fp8_constant_v(fp8_forward):
    torch.manual_seed(17)
    q = torch.randn(1, 256, 2, _DIM, dtype=torch.bfloat16, device="cuda") * 0.1
    value = q.new_tensor([0.5, -0.5]).view(1, 1, 2, 1).expand_as(q).contiguous()
    out = fp8_forward(q, q, value)
    torch.testing.assert_close(out.float(), value.float(), rtol=0.02, atol=0.02)
