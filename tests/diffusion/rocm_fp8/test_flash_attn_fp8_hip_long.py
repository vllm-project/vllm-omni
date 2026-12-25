# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Long-context normalization through the Omni ROCm FP8 FlashAttention path."""

import math

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl

pytestmark = [pytest.mark.full_model, pytest.mark.diffusion]


def _attend(mocker, q, k, value):
    from aiter import dtypes
    from aiter.ops.triton.attention import mha_v3

    kernel = mocker.spy(mha_v3, "flash_attn_func")
    impl = FlashAttentionImpl(num_heads=2, head_size=256, softmax_scale=256**-0.5)
    out = impl.forward_hip(q, k, value, AttentionMetadata(extra={"kv_cache_dtype": "fp8"}))
    kernel.assert_called_once()
    for operand, name in zip(kernel.call_args.args[:3], ("q_descale", "k_descale", "v_descale"), strict=True):
        scale = kernel.call_args.kwargs[name]
        assert operand.dtype == dtypes.fp8 and operand.shape == q.shape
        assert (
            scale.dtype == torch.float32
            and scale.shape == (1, 2)
            and scale.is_contiguous()
            and torch.all(scale == scale[0, 0])
            and torch.isfinite(scale).all()
            and scale[0, 0].item() > 0
        )
    assert out.shape == q.shape and out.dtype == q.dtype and torch.isfinite(out).all()
    return out


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("seq_len", [19320, 75600])
@torch.inference_mode()
def test_fp8_hip_d256_long_constant_v(mocker, seq_len):
    torch.manual_seed(17)
    q = torch.randn(1, seq_len, 2, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    value = q.new_tensor([0.5, -0.5]).view(1, 1, 2, 1).expand_as(q).contiguous()
    out = _attend(mocker, q, q, value)
    max_abs_error = (out.float() - value.float()).abs().max().item()
    print(f"{seq_len=} {max_abs_error=}")
    torch.testing.assert_close(out.float(), value.float(), rtol=0.02, atol=0.02)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@torch.inference_mode()
def test_fp8_hip_d256_long_two_groups(mocker):
    """Two equal groups with logits +1 and -1 have a closed-form weighted mean."""
    q = torch.ones(1, 19320, 2, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.full_like(q, 1 / 16)
    k[:, k.shape[1] // 2 :].neg_()
    value = q.new_tensor([0.5, -0.5]).view(1, 1, 2, 1).expand_as(q).contiguous()
    value[:, value.shape[1] // 2 :].neg_()
    out = _attend(mocker, q, k, value)
    expected = value[:, :1].float() * math.tanh(1.0)
    torch.testing.assert_close(out.float(), expected.expand_as(out), rtol=0.02, atol=0.02)
