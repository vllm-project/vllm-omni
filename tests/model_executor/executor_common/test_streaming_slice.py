# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for zero-copy streaming prompt alignment and slicing."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.model_executor.common.streaming_slice import (
    VirtualPaddedPrompt,
    resolve_preprocess_phase,
    slice_streaming_step_inputs,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_resolve_preprocess_phase_supports_mrv2_and_legacy_keys() -> None:
    assert resolve_preprocess_phase({"_omni_prompt_len": 120, "_omni_num_computed_tokens": 107}) == (120, 107, False)
    assert resolve_preprocess_phase({"_omni_prompt_len": 120, "_omni_num_computed_tokens": 120}) == (120, 120, True)
    assert resolve_preprocess_phase({"duplex_prompt_len": 30, "duplex_token_offset": 35}) == (30, 35, True)
    # Invalid / negative / boolean values are handled safely.
    assert resolve_preprocess_phase({"_omni_prompt_len": True, "_omni_num_computed_tokens": -5}) == (None, 0, False)
    assert resolve_preprocess_phase({"_omni_prompt_len": "bad", "_omni_num_computed_tokens": "bad"}) == (None, 0, False)


def test_steady_state_incremental_slice_skips_pad_embedding_lookup() -> None:
    suffix_embeds = torch.arange(13 * 4, dtype=torch.float32).reshape(13, 4)
    suffix_ids = list(range(100, 113))
    prompt = VirtualPaddedPrompt(
        suffix_embeds=suffix_embeds,
        suffix_token_ids=suffix_ids,
        prompt_len=6013,
        pad_token_id=99,
    )
    assert prompt.pad_len == 6000

    pad_calls = 0

    def pad_embed_fn() -> torch.Tensor:
        nonlocal pad_calls
        pad_calls += 1
        return torch.full((1, 4), 99.0)

    sliced = slice_streaming_step_inputs(
        prompt,
        input_ids=torch.zeros(13, dtype=torch.long),
        token_offset=6000,
        pad_embed_fn=pad_embed_fn,
        embed_tokens=lambda ids: ids.float().unsqueeze(-1).expand(-1, 4),
    )
    assert sliced is not None
    req_ids, req_embeds = sliced
    assert pad_calls == 0
    assert req_ids.tolist() == suffix_ids
    torch.testing.assert_close(req_embeds, suffix_embeds)
    assert req_embeds.data_ptr() == suffix_embeds.data_ptr()


def test_partial_pad_overlap_expands_single_pad_row() -> None:
    suffix_embeds = torch.tensor([[10.0, 10.0], [11.0, 11.0], [12.0, 12.0]])
    prompt = VirtualPaddedPrompt(
        suffix_embeds=suffix_embeds,
        suffix_token_ids=[10, 11, 12],
        prompt_len=8,
        pad_token_id=99,
    )
    assert prompt.pad_len == 5

    pad_calls = 0

    def pad_embed_fn() -> torch.Tensor:
        nonlocal pad_calls
        pad_calls += 1
        return torch.tensor([[99.0, 99.0]])

    embeds, ids = prompt.slice_range(3, 7, pad_embed_fn=pad_embed_fn)
    assert pad_calls == 1
    assert ids == [99, 99, 10, 11]
    torch.testing.assert_close(
        embeds,
        torch.tensor([[99.0, 99.0], [99.0, 99.0], [10.0, 10.0], [11.0, 11.0]]),
    )


def test_all_pad_slice_and_zero_prompt_rows() -> None:
    suffix_embeds = torch.tensor([[10.0, 10.0]])
    prompt = VirtualPaddedPrompt(
        suffix_embeds=suffix_embeds,
        suffix_token_ids=[10],
        prompt_len=6,
        pad_token_id=7,
    )
    embeds, ids = prompt.slice_range(1, 4, pad_embed_fn=lambda: torch.tensor([[7.0, 7.0]]))
    assert ids == [7, 7, 7]
    assert embeds.is_contiguous()
    torch.testing.assert_close(embeds, torch.full((3, 2), 7.0))

    assert (
        slice_streaming_step_inputs(
            prompt,
            input_ids=torch.tensor([42], dtype=torch.long),
            token_offset=6,
            pad_embed_fn=lambda: torch.tensor([[7.0, 7.0]]),
            embed_tokens=lambda t: t.float().unsqueeze(-1).expand(-1, 2),
        )
        is None
    )


def test_mixed_prompt_and_generated_suffix_stitches_runner_ids() -> None:
    suffix_embeds = torch.tensor([[14.0, 14.0], [15.0, 15.0]])
    prompt = VirtualPaddedPrompt(
        suffix_embeds=suffix_embeds,
        suffix_token_ids=[14, 15],
        prompt_len=10,
        pad_token_id=99,
    )
    sliced = slice_streaming_step_inputs(
        prompt,
        input_ids=torch.tensor([0, 0, 16, 17], dtype=torch.long),
        token_offset=8,
        pad_embed_fn=lambda: (_ for _ in ()).throw(AssertionError("should not pad")),
        embed_tokens=lambda ids: ids.float().unsqueeze(-1).expand(-1, 2),
    )
    assert sliced is not None
    req_ids, req_embeds = sliced
    assert req_ids.tolist() == [14, 15, 16, 17]
    assert req_embeds[:, 0].tolist() == [14.0, 15.0, 16.0, 17.0]
    assert prompt.materialize_token_ids() == [99] * 8 + [14, 15]
