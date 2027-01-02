# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 Talker K-step wiring: draft alias, spans, and multi-frame gating."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
    MiniCPMO45OmniTTSForConditionalGeneration,
)
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner
from vllm_omni.worker.talker_cuda_graph import MixedTalkerStep

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _cuda_runner_platform(monkeypatch):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)


def _runner():
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    model = MiniCPMO45OmniTTSForConditionalGeneration.__new__(MiniCPMO45OmniTTSForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model._request_audio_states = {}
    model._request_codec_history = {}
    model._codec_eos_id = 0
    model.batch_stop_logits = None
    runner.model = model
    return runner


@pytest.mark.parametrize("frames", [0, 8])
def test_model_load_skips_rejection_sampler_only_for_talker_kstep(monkeypatch, frames):
    runner = _runner()
    runner.num_speculative_steps = 7
    runner.is_last_pp_rank = True
    runner.rejection_sampler = None
    monkeypatch.setattr(OmniGPUModelRunner, "load_model", lambda self: None)
    runner._kstep_frames = frames
    if frames:
        runner.load_model()
    else:
        with pytest.raises(ValueError, match="requires a rejection sampler"):
            runner.load_model()


def test_cuda_kstep_requires_model_hooks_before_execution():
    runner = _runner()
    runner.model_config = SimpleNamespace(model_stage="tts")
    runner.vllm_config = SimpleNamespace(speculative_config={"method": "ngram", "num_speculative_tokens": 7})
    runner.model = SimpleNamespace(
        supports_multi_frame_decode=True,
        batch_stop_logits=None,
        take_batch_stop_logits=lambda: None,
        set_batch_stop_logits=lambda logits: None,
        merge_frame_outputs=lambda outputs, stop_logits: outputs,
    )
    with pytest.raises(TypeError, match="kstep_rows_ready"):
        runner._resolve_talker_kstep_frames()


def _scheduled_batch(*counts):
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    return SimpleNamespace(num_reqs=len(counts), num_scheduled_tokens=counts, query_start_loc_np=starts)


def test_kstep_spans_from_schedule():
    runner = _runner()
    batch = _scheduled_batch(8, 8)
    buffers = [{"audio_state": {"step": 1}}, {"audio_state": {"step": 1}}]
    extra = runner._build_kstep_model_kwargs_extra({"model_intermediate_buffer": buffers}, batch)
    assert extra["request_token_spans"] == [(0, 8), (8, 16)]
    assert extra["request_sample_eligible"] == [True, True]
    assert extra["request_sampling_params"] == [None, None]


@dataclass
class _MixedBatch:
    num_reqs: int
    num_scheduled_tokens: np.ndarray
    query_start_loc_np: np.ndarray
    is_prefilling_np: np.ndarray
    prefill_len_np: np.ndarray
    num_computed_prefill_tokens_np: np.ndarray
    num_draft_tokens_per_req: np.ndarray
    input_ids: torch.Tensor


def _mixed_inputs(prompts, decoders=1):
    counts = np.asarray([13] * decoders + [n + 12 for n in prompts])
    starts = np.cumsum([0, *counts])
    n = len(counts)
    cached = np.arange(n) * 8
    return _MixedBatch(
        n,
        counts,
        starts,
        np.arange(n) >= decoders,
        cached + np.asarray([0] * decoders + list(prompts)),
        cached,
        np.full(n, 12),
        torch.arange(starts[-1]),
    )


@pytest.mark.parametrize("suffix", [(3,), (4, 4), (2, 13, 5)])
def test_first_decode_shares_frame_zero_without_overwriting_the_prompt(suffix):
    batch = _mixed_inputs(suffix)
    layout = MixedTalkerStep.from_batch(batch, 13)
    inputs = layout.preprocess_batch(batch, 0)
    assert inputs.num_scheduled_tokens.tolist() == [13, *suffix]
    assert batch.num_scheduled_tokens.tolist() == [13, *[n + 12 for n in suffix]]
    assert layout.prefix_lengths == [p - 1 for p in suffix]
    original = torch.arange(batch.query_start_loc_np[-1]).reshape(-1, 1)
    blocks = layout.blocks(original)
    prefix = layout.prefixes(original)
    torch.testing.assert_close(layout.restore_hidden(prefix, blocks), original)
    for i, (start, end) in enumerate(layout.spans):
        if i:
            assert batch.input_ids[start : end - 12].tolist() == list(range(start, end - 12))
            assert batch.input_ids[end - 12 : end].tolist() == [0] * 12
        assert blocks[i * 13].item() == end - 13
    logits = torch.cat([torch.arange(end - 13, end) for _, end in layout.spans])
    torch.testing.assert_close(original[logits], blocks)


@pytest.mark.parametrize("bad", ["order", "prefill", "decode", "truncated", "draft", "single", "overrun"])
def test_mixed_step_declines_unsupported_layout(bad):
    batch = _mixed_inputs([1 if bad == "single" else 4, 3])
    if bad == "order":
        batch.is_prefilling_np[:] = [True, False, True]
    elif bad == "prefill":
        batch.is_prefilling_np[:] = True
    elif bad == "decode":
        batch.is_prefilling_np[:] = False
    elif bad == "draft":
        batch.num_draft_tokens_per_req[1] -= 1
    elif bad == "truncated":
        batch.query_start_loc_np[-1] -= 1
    elif bad == "overrun":
        batch.prefill_len_np[1] -= 1
    with pytest.raises(ValueError, match="Mixed Talker"):
        MixedTalkerStep.from_batch(batch, 13)


def test_mixed_step_history_cannot_replace_last_condition_embedding():
    model = _runner().model
    embedding = torch.nn.Embedding(80, 4)
    model.emb_code = torch.nn.ModuleList([embedding])
    model._request_codec_history = {"a": [12], "b": [17]}
    infos: list[dict[str, Any]] = [
        {"req_id": "a", "audio_state": {"step": 1}},
        {"req_id": "b", "_omni_is_prefill": True, "audio_state": {"step": 0}},
    ]
    embeds = torch.arange(26 * 4, dtype=torch.float).reshape(26, 4)
    saved = embeds[1:].clone()
    model.rewrite_kstep_initial_embeds(embeds, {"model_intermediate_buffer": infos}, [(0, 13), (13, 26)])
    torch.testing.assert_close(embeds[0], embedding.weight[12])
    torch.testing.assert_close(embeds[1:], saved)
    assert infos[1]["audio_state"] == {"step": 0}
    infos[1]["audio_state"].update(step=1, _kstep_last_code=torch.tensor([29]))
    _, feedback, _ = model.preprocess(input_ids=torch.tensor([0]), input_embeds=None, **infos[1])
    torch.testing.assert_close(feedback, embedding.weight[29:30])


@pytest.mark.parametrize(("eos_index", "finished"), [(1, []), (12, [0]), (25, [1]), (30, [2]), (42, [])])
def test_mixed_step_eos_uses_each_request_tail(eos_index, finished):
    runner = _runner()
    runner._kstep_frames = 13
    runner.model._codec_eos_id = 99
    batch = _mixed_inputs([5], decoders=2)
    batch.num_draft_tokens = 36
    batch.query_start_loc = torch.tensor(batch.query_start_loc_np, dtype=torch.int32)
    batch.input_ids[eos_index] = 99
    batch.logits_indices = torch.tensor([*range(26), *range(30, 43)])
    buffers = [{"req_id": str(i), "audio_state": {"step": int(i < 2)}} for i in range(3)]
    extra = runner._build_kstep_model_kwargs_extra({"model_intermediate_buffer": buffers}, batch)
    rows = extra["model_intermediate_buffer"]
    assert [i for i, row in enumerate(rows) if row["audio_state"].get("finished")] == finished


@pytest.mark.parametrize(
    "handoff",
    [
        {"audio_codes": {"accumulated": torch.tensor([17, 23])}},
        {"codes": {"current": [17, 23]}},
        {"codes": {"audio": torch.tensor([23])}},
    ],
)
def test_initial_seed_uses_handoff(handoff):
    runner = _runner()
    state: dict[str, Any] = {}
    info = {"req_id": "seed-test", "audio_state": state, **handoff}
    batch = _scheduled_batch(8)
    extra = runner._build_kstep_model_kwargs_extra(
        {"model_intermediate_buffer": [info], "input_ids": torch.zeros(8, dtype=torch.long)}, batch
    )
    assert extra["request_sample_eligible"] == [True]
    assert info["audio_state"] is state
    assert info["request_id"] == "seed-test"
    assert state["last_code"] == 23
    assert state["_kstep_last_code"].item() == 23
    assert state["step"] == 1


def test_missing_seed_declines_kstep():
    runner = _runner()
    state: dict[str, Any] = {}
    info = {"req_id": "missing-seed", "audio_state": state}
    batch = _scheduled_batch(8)
    extra = runner._build_kstep_model_kwargs_extra(
        {"model_intermediate_buffer": [info], "input_ids": torch.zeros(8, dtype=torch.long)}, batch
    )
    assert extra["request_sample_eligible"] == [False]
    assert "last_code" not in state


def test_existing_state_is_not_reseeded():
    runner = _runner()
    state = {"step": 9, "last_code": 37}
    info = {"req_id": "existing-state", "audio_state": state, "codes": {"audio": [23]}}
    batch = _scheduled_batch(8)
    runner._build_kstep_model_kwargs_extra({"model_intermediate_buffer": [info]}, batch)
    assert info["audio_state"] is state
    assert state == {"step": 9, "last_code": 37}


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("width", [7, 8])
def test_propose_kstep_drafts_records_booked_width(dtype, width):
    runner = _runner()
    runner._kstep_frames = 8
    runner.num_speculative_steps = width
    runner.model._request_audio_states = {"request-a": {"step": 1}}
    buffer = torch.full((3, width), -1, dtype=dtype)
    runner.req_states = SimpleNamespace(draft_tokens=buffer)
    captured = []
    runner.draft_tokens_handler = SimpleNamespace(set_draft_tokens=lambda batch, tokens: captured.append(tokens))
    batch = SimpleNamespace(num_reqs=1, req_ids=["request-a"], idx_mapping=torch.tensor([1]))
    runner._propose_draft_tokens(batch, SimpleNamespace(num_spec_tokens=7), torch.tensor([1]), torch.tensor([0]), None)

    assert len(captured) == 1
    assert captured[0].dtype == dtype
    assert captured[0].device == buffer.device
    assert captured[0].tolist() == [[0] * 7]
    assert buffer.tolist() == [[-1] * width, [0] * 7 + [-1] * (width - 7), [-1] * width]


def test_propose_drafts_unready_request_emits_empty_drafts():
    """An unseeded request keeps the next batch in single-frame mode."""
    runner = _runner()
    runner._kstep_frames = 8
    runner.num_speculative_steps = 7
    runner.model._request_audio_states = {"request-a": {"step": 0}}
    runner.req_states = SimpleNamespace(draft_tokens=torch.full((3, 7), -1, dtype=torch.int32))
    captured = []
    runner.draft_tokens_handler = SimpleNamespace(set_draft_tokens=lambda batch, tokens: captured.append(tokens))

    def _fail(*args, **kwargs):
        raise AssertionError("ngram speculator must not propose for Talker K-step")

    runner.speculator = SimpleNamespace(propose=_fail)
    runner.sampler = SimpleNamespace()
    batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["request-a"],
        idx_mapping=torch.tensor([1]),
        input_ids=torch.zeros(1, dtype=torch.int32),
    )
    runner._propose_draft_tokens(batch, SimpleNamespace(num_spec_tokens=7), torch.tensor([1]), torch.tensor([0]), None)
    assert len(captured) == 1
    assert captured[0].shape == (1, 0)
    # The draft buffer itself must stay untouched (no stale row rewrite).
    assert runner.req_states.draft_tokens.tolist() == [[-1] * 7] * 3


def test_propose_drafts_nonkstep_model_keeps_generic_buffer_slice():
    """With no speculator, the generic handler records the existing drafts."""
    runner = _runner()
    runner._kstep_frames = 0
    runner.num_speculative_steps = 7
    runner.model._request_audio_states = {"request-a": {"step": 1}}
    runner.req_states = SimpleNamespace(draft_tokens=torch.tensor([[5, 5, 5, 5, 5, 5, 5]] * 3, dtype=torch.int32))
    captured = []
    runner.draft_tokens_handler = SimpleNamespace(set_draft_tokens=lambda batch, tokens: captured.append(tokens))
    runner.speculator = None
    runner.pp_handler = None
    batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["request-a"],
        idx_mapping=torch.tensor([1]),
        input_ids=torch.zeros(1, dtype=torch.int32),
    )
    runner._propose_draft_tokens(batch, SimpleNamespace(num_spec_tokens=7), torch.tensor([1]), torch.tensor([0]), None)
    # Not the (1, 0) empty-draft shape: the generic tail recorded a slice.
    assert len(captured) == 1
    assert captured[0].shape == (1, 7)
    assert captured[0].tolist() == [[5] * 7]


@pytest.mark.parametrize(("frames", "prefill_tokens"), [(8, 5), (13, 10)])
def test_kstep_control_sampler_packs_and_truncates(monkeypatch, frames, prefill_tokens):
    from vllm_omni.model_executor.models.minicpmo_4_5 import minicpmo_4_5_omni_tts as tts

    def counts(sampled, seq_lens, cu, mapping, prefill):
        unfinished = seq_lens < prefill[mapping]
        sampled = sampled.masked_fill(unfinished, 0)
        return sampled, (cu[1:] - cu[:-1] - sampled).masked_fill(unfinished, 0)

    monkeypatch.setattr(tts, "get_num_sampled_and_rejected", counts)
    sampler = object.__new__(tts.MiniCPMO45TalkerSampler)
    sampler.talker = SimpleNamespace(_k_step_frames=frames)
    sampler.req_states = SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.tensor([1, 1, 10])))
    batch = SimpleNamespace(
        cu_num_logits=torch.tensor([0, frames, 2 * frames, 2 * frames + 1]),
        seq_lens=torch.tensor([frames, frames, prefill_tokens]),
        idx_mapping=torch.tensor([0, 1, 2]),
    )
    tokens = torch.tensor([0] * frames + [0, 0, 1, 0, 1] + [0] * (frames - 5) + [0])
    logits = torch.nn.functional.one_hot(tokens, 2).float()
    output = sampler._sample_kstep_controls(logits, batch)
    prefill_sampled = int(prefill_tokens == 10)
    assert output.num_sampled.tolist() == [frames, 3, prefill_sampled]
    assert output.num_rejected.tolist() == [0, frames - 3, 0]
    assert output.sampled_token_ids.tolist() == [
        [0] * frames,
        [0, 0, 1] + [-1] * (frames - 3),
        [0] * prefill_sampled + [-1] * (frames - prefill_sampled),
    ]
