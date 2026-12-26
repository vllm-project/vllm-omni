# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"npu": ["A3"]}),
    pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires Ascend NPU"),
]


def test_fused_mtp_post_embed_matches_reference():
    from vllm_omni.platforms.npu.layers.triton_paged_attention import fused_mtp_post_embed

    device = torch.device("npu:0")
    torch.manual_seed(0)
    bsz, q, vocab, hidden = 8, 16, 2048, 2048
    audio_codes = torch.randint(0, vocab, (bsz, q), device=device, dtype=torch.long)
    audio_codes[0, 0] = vocab + 5
    audio_codes[3, 0] = -1
    embed_weight = torch.randn(q - 1, vocab, hidden, device=device, dtype=torch.bfloat16)
    last_id_hidden = torch.randn(bsz, 1, hidden, device=device, dtype=torch.bfloat16)
    text_step = torch.randn(bsz, 1, hidden, device=device, dtype=torch.bfloat16)

    got_embeds, got_codes = fused_mtp_post_embed(audio_codes, embed_weight, last_id_hidden, text_step, vocab)

    invalid0 = (audio_codes[:, :1] < 0) | (audio_codes[:, :1] >= vocab)
    ref_codes = torch.where(invalid0.expand_as(audio_codes), torch.zeros_like(audio_codes), audio_codes)
    row_idx = torch.arange(q - 1, device=device).unsqueeze(0).expand(bsz, -1)
    gathered = embed_weight[row_idx, ref_codes[:, 1:]]
    ref_embeds = ((last_id_hidden.squeeze(1) + gathered.sum(dim=1)).unsqueeze(1) + text_step).reshape(bsz, -1)

    assert torch.equal(got_codes, ref_codes)
    assert torch.allclose(got_embeds.float(), ref_embeds.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("q_lens", "seq_lens"),
    [
        ([1, 1, 1, 1], [37, 135, 229, 64]),
        ([3, 1, 4], [12, 135, 70]),
    ],
)
def test_triton_paged_attention_varlen_matches_reference(q_lens: list[int], seq_lens: list[int]):
    from vllm_omni.platforms.npu.layers.triton_paged_attention import triton_paged_attention_varlen

    device = torch.device("npu:0")
    torch.manual_seed(0)
    num_reqs = len(seq_lens)
    total_q = sum(q_lens)
    num_heads, num_kv_heads, head_dim, block_size = 16, 8, 128, 128
    max_blocks = 4
    total_blocks = num_reqs * max_blocks
    scale = 1.0 / math.sqrt(head_dim)

    query = torch.randn(total_q, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    k_cache = torch.randn(total_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
    v_cache = torch.randn(total_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
    block_tables = torch.arange(total_blocks, device=device, dtype=torch.int32).reshape(num_reqs, max_blocks)
    q_starts = [0]
    for ql in q_lens:
        q_starts.append(q_starts[-1] + ql)
    query_start_loc = torch.tensor(q_starts, device=device, dtype=torch.int32)
    seq_lens_t = torch.tensor(seq_lens, device=device, dtype=torch.int32)
    out = torch.empty_like(query)

    triton_paged_attention_varlen(
        query,
        k_cache,
        v_cache,
        block_tables,
        seq_lens_t,
        query_start_loc,
        out,
        scale,
        num_heads,
        num_kv_heads,
    )

    refs = []
    q_off = 0
    for b, (ql, slen) in enumerate(zip(q_lens, seq_lens, strict=True)):
        blocks = block_tables[b]
        ks = k_cache[blocks].reshape(-1, num_kv_heads, head_dim)[:slen]
        vs = v_cache[blocks].reshape(-1, num_kv_heads, head_dim)[:slen]
        ks = ks.repeat_interleave(num_heads // num_kv_heads, dim=1)
        vs = vs.repeat_interleave(num_heads // num_kv_heads, dim=1)
        for j in range(ql):
            kv_end = slen - ql + 1 + j
            scores = torch.einsum("hd,shd->hs", query[q_off + j].float(), ks[:kv_end].float()) * scale
            probs = torch.softmax(scores, dim=-1)
            refs.append(torch.einsum("hs,shd->hd", probs, vs[:kv_end].float()).to(torch.bfloat16))
        q_off += ql
    ref = torch.stack(refs, dim=0)
    assert torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)
