# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native D128 ROCm FP8 attention and FP16 projection contracts."""

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, OmniDiffusionConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.fixture
def fp8_kernel(mocker):
    from aiter.ops import mha

    kernel = mocker.spy(mha, "flash_attn_fp8_pertensor_func")
    return kernel


def _assert_fp8(kernel):
    from aiter import dtypes

    kernel.assert_called_once()
    args = kernel.call_args.args
    assert all(x.dtype == dtypes.fp8 for x in args[:3])
    for scale in args[3:6]:
        assert scale.numel() == 1 and scale.dtype == torch.float32
        assert torch.isfinite(scale).all() and scale.item() > 0


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("dtype,causal", [(torch.float16, False), (torch.float16, True), (torch.bfloat16, True)])
@pytest.mark.parametrize("q_heads,kv_heads", [(4, 4), (4, 2), (8, 2), (4, 1)])
@torch.inference_mode()
def test_fp8_per_tensor_hip(fp8_kernel, q_heads, kv_heads, dtype, causal):
    torch.manual_seed(17)
    q = torch.randn(2, q_heads, 128, 128, device="cuda", dtype=dtype)
    q *= torch.linspace(0.25, 2.0, q_heads, device=q.device)[None, :, None, None]
    q = q.transpose(1, 2)
    k = torch.randn(2, 192, kv_heads, 128, device=q.device, dtype=dtype)
    v = torch.randn_like(k)
    impl = FlashAttentionImpl(
        num_heads=q_heads, num_kv_heads=kv_heads, head_size=128, softmax_scale=128**-0.5, causal=causal
    )
    out = impl.forward_hip(q, k, v, AttentionMetadata(extra={"kv_cache_dtype": "fp8"}))
    assert out.shape == q.shape and out.dtype == q.dtype and torch.isfinite(out).all()
    _assert_fp8(fp8_kernel)
    assert fp8_kernel.call_args.kwargs["causal"] is causal
    repeat = q_heads // kv_heads
    mask = None
    if causal:
        q_pos = torch.arange(q.shape[1], device=q.device)[:, None]
        k_pos = torch.arange(k.shape[1], device=q.device)[None, :]
        mask = k_pos <= q_pos + k.shape[1] - q.shape[1]
    ref = F.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().repeat_interleave(repeat, dim=2).transpose(1, 2),
        v.float().repeat_interleave(repeat, dim=2).transpose(1, 2),
        attn_mask=mask,
    ).transpose(1, 2)
    axes = (0, 1, 3)
    relative_l1 = (out.float() - ref).abs().mean(dim=axes) / ref.abs().mean(dim=axes)
    print(f"{causal=} {dtype=} heads={q_heads}/{kv_heads} relative_l1_per_head={relative_l1.tolist()}")
    assert (relative_l1 < 0.08).all(), relative_l1


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("kv_len", [192, 2561])
@torch.inference_mode()
def test_fp8_hip_fp16_output_projection(fp8_kernel, kv_len):
    torch.manual_seed(17)
    config = OmniDiffusionConfig(
        dtype=torch.float16,
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="FLASH_ATTN")),
        diffusion_kv_cache_dtype="fp8",
    )
    with set_current_diffusion_config(config):
        attention = Attention(
            num_heads=4,
            num_kv_heads=2,
            head_size=128,
            softmax_scale=128**-0.5,
            causal=False,
            skip_sequence_parallel=True,
        )
    projection = torch.nn.Linear(512, 512, device="cuda", dtype=config.dtype)
    q = torch.randn(2, 128, 4, 128, device="cuda", dtype=config.dtype)
    k = torch.randn(2, kv_len, 2, 128, device="cuda", dtype=config.dtype)
    out = attention(q, k, torch.randn_like(k))
    projected = projection(out.flatten(2))
    assert out.shape == q.shape and out.dtype == q.dtype
    assert projected.shape == (2, 128, 512) and projected.dtype == torch.float16
    assert torch.isfinite(projected).all()
    _assert_fp8(fp8_kernel)
