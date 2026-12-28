# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight-free rectangular BSA on one A5 with the five local heads of LingBot SP8."""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.ops.block_sparse import block_sparse_attn_bshd, build_protected_block_map
from vllm_omni.diffusion.models.lingbot_world.block_sparse import BLOCK_SIZE
from vllm_omni.platforms.npu import is_a5

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A5"}, num_cards=1)]


@pytest.mark.parametrize(
    "q_len,kv_len,plan,v_scale",
    [
        (129, 513, None, 1),
        (4680, 28080, (13, 37, 60), 16),
        (4680, 28088, (13, 37, 60), 16),
        (4680, 28096, (13, 37, 60), 16),
        (11520, 69120, (30, 90, 150), 16),
    ],
)
@torch.inference_mode()
def test_rectangular_bsa_matches_selected_rows(q_len, kv_len, plan, v_scale):
    if not is_a5():
        pytest.skip("An Ascend A5 device is required")
    rng = torch.Generator().manual_seed(42)

    def inputs(length):
        return torch.randn(1, length, 5, 128, generator=rng).to(device="npu", dtype=torch.bfloat16)

    # Only long KV sequences need amplification to keep the averaged output
    # above the absolute tolerance. Scaling the short case amplifies BF16 error.
    q, k, v = inputs(q_len), inputs(kv_len), inputs(kv_len) * v_scale
    if plan is None:
        mask = torch.ones(1, 5, 2, 5, device="npu", dtype=torch.int8)
    else:
        mask = build_protected_block_map(q, k, *plan, block_size=BLOCK_SIZE, dtype=torch.int8)
        assert (mask.sum(-1) == sum(plan)).all()
    scale = q.size(-1) ** -0.5
    out = block_sparse_attn_bshd(q, k, v, mask, None, scale, provider="mindiesd", block_size=BLOCK_SIZE)
    assert out.shape == q.shape and out.dtype == q.dtype
    assert torch.isfinite(out).all()
    assert out.ne(0).any(dim=(0, 1, 3)).all(), "BSA returned an all-zero head"

    # Only expand sampled rows. A full token mask for 768p would exceed 3 GiB.
    rows = torch.tensor([0, 127, 128, q_len // 2, q_len - 1])
    keep = mask.cpu()[:, :, rows // BLOCK_SIZE].repeat_interleave(BLOCK_SIZE, dim=-1)[..., :kv_len].bool()
    q_rows = q.cpu()[:, rows].transpose(1, 2).float()
    scores = q_rows @ k.cpu().float().permute(0, 2, 3, 1) * scale
    ref = scores.masked_fill(~keep, -torch.inf).softmax(-1) @ v.cpu().float().transpose(1, 2)
    torch.testing.assert_close(out.cpu()[:, rows].float(), ref.transpose(1, 2), atol=0.02, rtol=0.02)

    if plan is None:
        # Uniform attention makes the single token in the last KV block
        # contribute 512 / 513 to every output, including the last query.
        tail_v = torch.zeros_like(v)
        tail_value = 512.0
        tail_v[:, -1] = tail_value
        tail_out = block_sparse_attn_bshd(
            torch.zeros_like(q),
            torch.zeros_like(k),
            tail_v,
            mask,
            None,
            scale,
            provider="mindiesd",
            block_size=BLOCK_SIZE,
        )
        expected = torch.full_like(tail_out, tail_value / kv_len, dtype=torch.float32)
        torch.testing.assert_close(tail_out.float(), expected, atol=0.02, rtol=0.02)
