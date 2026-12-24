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
    "q_len,kv_len,plan",
    [
        (129, 513, None),
        (4680, 28080, (13, 37, 60)),
        (4680, 28088, (13, 37, 60)),
        (4680, 28096, (13, 37, 60)),
        (11520, 69120, (30, 90, 150)),
    ],
)
@torch.inference_mode()
def test_rectangular_bsa_matches_selected_rows(q_len, kv_len, plan):
    if not is_a5():
        pytest.skip("An Ascend A5 device is required")
    rng = torch.Generator().manual_seed(42)

    def inputs(length):
        return torch.randn(1, length, 5, 128, generator=rng).to(device="npu", dtype=torch.bfloat16)

    # Amplify V so a dropped head or an all-zero result exceeds the absolute tolerance.
    q, k, v = inputs(q_len), inputs(kv_len), inputs(kv_len) * 16
    if plan is None:
        mask = torch.ones(1, 5, 2, 5, device="npu", dtype=torch.int8)
    else:
        mask = build_protected_block_map(q, k, *plan, block_size=BLOCK_SIZE, dtype=torch.int8)
        assert (mask.sum(-1) == sum(plan)).all()
    scale = q.size(-1) ** -0.5
    out = block_sparse_attn_bshd(q, k, v, mask, None, scale, provider="mindiesd", block_size=BLOCK_SIZE)
    assert out.shape == q.shape and out.dtype == q.dtype
    assert torch.isfinite(out).all()

    # Only expand sampled rows. A full token mask for 768p would exceed 3 GiB.
    rows = torch.tensor([0, 127, 128, q_len // 2, q_len - 1])
    keep = mask.cpu()[:, :, rows // BLOCK_SIZE].repeat_interleave(BLOCK_SIZE, dim=-1)[..., :kv_len].bool()
    q_rows = q.cpu()[:, rows].transpose(1, 2).float()
    scores = q_rows @ k.cpu().float().permute(0, 2, 3, 1) * scale
    ref = scores.masked_fill(~keep, -torch.inf).softmax(-1) @ v.cpu().float().transpose(1, 2)
    torch.testing.assert_close(out.cpu()[:, rows].float(), ref.transpose(1, 2), atol=0.02, rtol=0.02)
