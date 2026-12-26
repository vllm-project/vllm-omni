# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Index-width and parity checks for the sub-block pool / score / top-k Triton kernels."""

import math

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "L4"}, num_cards=1),
]


def _require_cuda():
    if not HAS_TRITON:
        pytest.skip("triton not available")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")


def _ttirs(jit_fn):
    ttirs = [ck.asm["ttir"] for cache in jit_fn.device_caches.values() for ck in cache[0].values()]
    assert ttirs, f"no compiled Triton kernel found for {jit_fn}"
    return ttirs


def _assert_no_32bit_offset_mul(ir):
    bad = [line.strip() for line in ir.splitlines() if "arith.muli" in line and "i32" in line]
    assert not bad, "32-bit pointer-offset multiply:\n" + "\n".join(bad[:5])


def test_pool_kernel_values_and_width():
    _require_cuda()
    from vllm_omni.diffusion.attention.block_selection import subblock_topk as st

    B, S, H, D, SUB = 2, 256, 4, 128, 32
    torch.manual_seed(0)
    x = torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda")
    n_cells = S // SUB
    out = torch.empty(B * H, n_cells, D, dtype=torch.bfloat16, device="cuda")
    st._fused_pool(x, n_cells, SUB, out, scale=1.0)
    torch.accelerator.synchronize()

    ref = x.float().reshape(B, n_cells, SUB, H, D).mean(2).permute(0, 2, 1, 3).reshape(B * H, n_cells, D)
    torch.testing.assert_close(out.float(), ref, atol=0.02, rtol=0.02)

    for ir in _ttirs(st._pool_kernel):
        _assert_no_32bit_offset_mul(ir)


def test_score_and_topk_kernels_width():
    _require_cuda()
    from vllm_omni.diffusion.attention.block_selection import subblock_topk as st

    L, pooled_q, D = 2, 64, 128
    nk, nq = 2, 2
    torch.manual_seed(0)
    qp = torch.randn(L, pooled_q, D, dtype=torch.bfloat16, device="cuda")
    kp = torch.randn(L, pooled_q, D, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(L, pooled_q // nq, pooled_q // nk, dtype=torch.float32, device="cuda")
    st._fused_scores(qp, kp, out, n_k=nk, n_valid=pooled_q, n_q=nq, m_valid=pooled_q)
    torch.accelerator.synchronize()

    logits = qp.float() @ kp.float().transpose(-1, -2)
    logits = logits.reshape(L, out.shape[1], nq, out.shape[2], nk)
    m1 = logits.amax(-1)
    lse1 = m1 + torch.log2(torch.exp2(logits - m1[..., None]).sum(-1))
    m2 = lse1.amax(2)
    lse2 = m2 + torch.log2(torch.exp2(lse1 - m2[..., None, :]).sum(2))
    torch.testing.assert_close(out, lse2 * math.log(2), atol=1e-3, rtol=1e-3)

    for ir in _ttirs(st._score_kernel):
        _assert_no_32bit_offset_mul(ir)

    scores = torch.randn(8, 64, dtype=torch.float32, device="cuda")
    idx = st._fused_topk(scores, 8)
    torch.accelerator.synchronize()
    expected = scores.topk(8, dim=-1).indices.sort(-1).values
    assert torch.equal(idx.long(), expected)
    for ir in _ttirs(st._topk_kernel):
        _assert_no_32bit_offset_mul(ir)
