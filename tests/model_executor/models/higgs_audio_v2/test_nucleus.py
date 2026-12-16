# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from vllm.platforms import current_platform

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.higgs_audio_v2.higgs_audio_v2_talker import (
    HiggsAudioV2TalkerForConditionalGeneration,
)
from vllm_omni.model_executor.models.higgs_audio_v2.nucleus import apply_nucleus_mask_

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": ["L4", "H100", "B200"]}, num_cards=1),
    pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA nucleus sampling"),
]


@pytest.mark.parametrize("width", [1, 33, 1026, 2048])
def test_nucleus_boundary_and_ties(width):
    logits = torch.zeros((5, width), device="cuda")
    logits[0, :] = -torch.inf
    logits[-1, 1:] = -torch.inf
    sorted_logits, indices = logits.sort(dim=-1, descending=True)
    cumulative = sorted_logits.softmax(-1).cumsum(-1)
    exclude = torch.zeros_like(logits, dtype=torch.bool)
    exclude[:, 1:] = cumulative[:, :-1] > 0.5
    expected = logits.masked_fill(torch.zeros_like(exclude).scatter_(1, indices, exclude), -torch.inf)
    apply_nucleus_mask_(logits, cumulative, indices, 0.5)
    torch.testing.assert_close(logits, expected, atol=0, rtol=0)


@pytest.mark.parametrize("top_k", [None, 50])
@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_audio_nucleus_preserves_draws_and_inputs(top_k, invalid, dtype):
    logits = torch.randn((32, 1026), device="cuda", dtype=dtype)
    logits[0] = 0
    if invalid:
        logits[1] = -torch.inf
        logits[2, 0] = torch.nan
    original = logits.clone()
    x = logits.float()
    if top_k:
        x = x.masked_fill(x < x.topk(top_k).values[:, -1:], -torch.inf)
    ordered, indices = x.sort(dim=-1, descending=True)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, 1:] = ordered.softmax(-1).cumsum(-1)[:, :-1] > 0.95
    probs = x.masked_fill(torch.zeros_like(mask).scatter_(1, indices, mask), -torch.inf).softmax(-1)
    valid = probs.sum(-1) > 0
    expected = logits.float().argmax(-1)
    with torch.random.fork_rng(devices=[logits.device]):
        expected[valid] = torch.multinomial(probs[valid], 1).squeeze(-1)
        next_draw = torch.rand(32, device=logits.device)
    actual = HiggsAudioV2TalkerForConditionalGeneration._sample_audio_codes_upstream(logits, 1.0, top_k, 0.95)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.rand(32, device=logits.device), next_draw, atol=0, rtol=0)
    torch.testing.assert_close(logits, original, atol=0, rtol=0, equal_nan=True)
