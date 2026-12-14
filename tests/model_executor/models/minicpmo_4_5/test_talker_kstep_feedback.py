# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""No-device regression tests for the MiniCPM-o Talker K-step feedback chain.

Layers pinned down here:

- ``make_omni_output`` must record each frame's codec sample in the request
  state (``last_code``) while the multi-frame loop owns sampling: the rows
  vLLM schedules for the next step carry placeholder continue ids, so
  without the record every frame after the first embeds a placeholder
  instead of the real previous frame (silent audio corruption).
- The decode preprocess must prefer that state record over input_ids.
- The scheduler-side K-frame guard must drop continuation drafts whenever
  prefill work is pending, so no step ever mixes prefill rows with
  multi-row decode spans (the mixed batch that crashed a 64/4 run).
- The multi-frame gate matrix: non-uniform decode spans stay blocked at
  ``applies()``; the runner raise remains the assertion of last resort for
  a combination the guard makes unschedulable.
- The draft rule: a stop-truncated row (a request that accepted fewer
  tokens than the step ran) folds the whole batch to a draft-free step,
  the same way an empty row already did.
- The MRv2 batched decode preprocess re-embeds every live row from its own
  state record, once per step for the whole batch.
- Model Runner V2 arms the frame loop from the configured draft count.
- A turn-end chunk masks, allows or forces codec EOS at the same frame as
  on the single-frame path, for every drain kind.
"""

import logging
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
    _DRAIN_BOUNDARY_MASK,
    _DRAIN_NONE,
    _DRAIN_UNTIL_SILENT,
    _QUIET_CODEC_IDS,
    _SILENT_CODEC_IDS,
    _TURN_END_QUIET_STOP_FRAMES,
    MiniCPMO45OmniTTSForConditionalGeneration,
    _codec_int_param,
    _KStepPendingRow,
)
from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import (
    codec_sample_result,
    make_device_state,
)
from vllm_omni.worker import talker_multiframe

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_NUM_AUDIO_TOKENS = 6562
_EOS_ID = _NUM_AUDIO_TOKENS - 1


def _make_talker(*, k_step_frames: int, scripted_samples: list[int]):
    """Bare talker instance: no config, no weights, deterministic sampler.

    ``emb_code`` is crafted so the placeholder fallback (row 0) is all
    zeros while real codec rows are not -- a sharp contrast for asserting
    which id got embedded.
    """
    model = MiniCPMO45OmniTTSForConditionalGeneration.__new__(MiniCPMO45OmniTTSForConditionalGeneration)
    nn.Module.__init__(model)
    model._k_step_frames = k_step_frames
    model.supports_multi_frame_decode = k_step_frames > 0
    model._codec_temperature = 0.0
    model._codec_min_tokens = 0
    model._codec_max_tokens = 4032
    model._num_audio_tokens = _NUM_AUDIO_TOKENS
    model._codec_eos_id = _EOS_ID
    model._request_audio_states = {}
    model._request_codec_history = {}
    model._request_generators = {}
    # `__init__` is bypassed here: `_codec_sample_setup` still reads the
    # fused-prelude switch, so set it explicitly (eager chain, no kernels).
    model._codec_fused_prelude = False
    model._codec_fused_tail = False
    emb = nn.Embedding(_NUM_AUDIO_TOKENS, 4)
    with torch.no_grad():
        emb.weight.zero_()
        emb.weight[42] = 1.0
        emb.weight[43] = 2.0
    model.emb_code = nn.ModuleList([emb])
    model.head_code = nn.ModuleList([nn.Linear(8, _NUM_AUDIO_TOKENS)])
    queue = iter(scripted_samples)

    def _greedy(_hidden, codes, _request_id, step, _min_tokens, max_tokens, _eos_window_masked=False, *, logits=None):
        # Return a real sample result, not a bare tensor: the device state
        # inside it owns the eos/limit transition, and the production
        # bare-tensor fallback the old stub used to hit has been removed
        # (review follow-up).
        device_state = make_device_state(codes, step=step, max_tokens=max_tokens, finished=False)
        return codec_sample_result(device_state, torch.tensor(next(queue), dtype=torch.long), eos_token_id=_EOS_ID)

    model._sample_audio_code_greedy = _greedy
    return model


def _frame_call(model, hidden):
    return model.make_omni_output(
        hidden,
        model_intermediate_buffer=[{"request_id": "r1"}],
        request_token_spans=[(0, 1)],
        request_sample_eligible=[True],
    )


def test_kstep_frame_sample_is_recorded_for_next_frame():
    model = _make_talker(k_step_frames=8, scripted_samples=[42, 43, _EOS_ID])
    state = {"step": 0, "codes": torch.tensor([10, 11])}
    model._request_audio_states["r1"] = state
    hidden = torch.randn(1, 8)

    out0 = _frame_call(model, hidden)
    assert state["last_code"] == 42
    assert state["step"] == 1
    assert out0.multimodal_outputs["codes"]["audio"][0].reshape(-1).tolist() == [42]

    out1 = _frame_call(model, hidden)
    assert state["last_code"] == 43
    assert out1.multimodal_outputs["codes"]["audio"][0].reshape(-1).tolist() == [43]

    # The EOS frame terminates the request: the record keeps the last real
    # sample (there is no next frame to feed), and the delta goes empty.
    out2 = _frame_call(model, hidden)
    assert state["last_code"] == 43
    assert state["finished"] is True
    assert out2.multimodal_outputs["codes"]["audio"][0].numel() == 0
    # Only confirmed frames are recorded: the terminating frame carries no
    # codec id for the next step to embed, so streaming prompt recompute must
    # not see it in the history either.
    assert model._request_codec_history["r1"] == [42, 43]


def test_kstep_lazy_projection_skips_finished_and_ineligible_rows():
    model = _make_talker(k_step_frames=8, scripted_samples=[42])

    class CountingHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, hidden):
            self.calls += 1
            return torch.zeros(hidden.shape[0], _NUM_AUDIO_TOKENS)

    head = CountingHead()
    model.head_code = nn.ModuleList([head])
    model._request_audio_states.update(
        {
            "finished": {"finished": True, "step": 1},
            "ineligible": {"step": 0},
        }
    )
    hidden = torch.randn(2, 8)
    out = model.make_omni_output(
        hidden,
        model_intermediate_buffer=[{"request_id": "finished"}, {"request_id": "ineligible"}],
        request_token_spans=[(0, 1), (1, 2)],
        request_sample_eligible=[True, False],
    )
    assert head.calls == 0
    assert [delta.numel() for delta in out.multimodal_outputs["codes"]["audio"]] == [0, 0]


def test_kstep_lazy_projection_keeps_mixed_row_alignment():
    model = _make_talker(k_step_frames=8, scripted_samples=[])
    model._codec_repetition_penalty = 1.0
    real_greedy = type(model)._sample_audio_code_greedy
    model._sample_audio_code_greedy = real_greedy.__get__(model, type(model))

    class CountingHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0
            self.batch_sizes = []

        def forward(self, hidden):
            self.calls += 1
            self.batch_sizes.append(hidden.shape[0])
            logits = torch.zeros(hidden.shape[0], _NUM_AUDIO_TOKENS)
            logits[:, 42] = 10.0
            return logits

    head = CountingHead()
    model.head_code = nn.ModuleList([head])
    model._request_audio_states["finished"] = {"finished": True, "step": 1}
    for request_id in ("live1", "live2"):
        model._request_audio_states[request_id] = {"step": 0, "codes": torch.tensor([10, 11])}
    for frame in range(3):
        out = model.make_omni_output(
            torch.randn(3, 8),
            model_intermediate_buffer=[{"request_id": name} for name in ("finished", "live1", "live2")],
            request_token_spans=[(0, 1), (1, 2), (2, 3)],
            request_sample_eligible=[True, True, True],
        )
        assert head.calls == frame + 1
        assert head.batch_sizes == [2] * (frame + 1)
        assert [delta.reshape(-1).tolist() for delta in out.multimodal_outputs["codes"]["audio"]] == [[], [42], [42]]
        for request_id in ("live1", "live2"):
            assert model._request_audio_states[request_id]["step"] == frame + 1
            assert model._request_codec_history[request_id] == [42] * (frame + 1)


def test_decode_preprocess_embeds_state_last_code():
    model = _make_talker(k_step_frames=8, scripted_samples=[])
    state = {"step": 3, "codes": torch.tensor([42]), "last_code": 42}
    model._request_audio_states["r1"] = state
    # The scheduled row carries the placeholder continue id (0), not the
    # real previous frame's sample.
    input_ids = torch.zeros(1, dtype=torch.long)

    _, embeds, out = model.preprocess(
        input_ids,
        None,
        request_id="r1",
        audio_state=state,
        _omni_is_prefill=False,
    )
    assert torch.equal(embeds, model.emb_code[0](torch.tensor([42])))
    # Row 0 (the placeholder fallback) is all zeros in this fixture, so a
    # non-zero embed proves the state record won.
    assert torch.count_nonzero(embeds) == embeds.numel()
    assert out["codes"]["audio"].reshape(-1).tolist() == [42]


class _CountingEmbedding(nn.Embedding):
    """Same table as the factory's, plus a forward counter."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__(num_embeddings, embedding_dim)
        self.calls = 0

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return super().forward(ids)


def _batch_talker() -> tuple[MiniCPMO45OmniTTSForConditionalGeneration, _CountingEmbedding]:
    """Bare talker whose real codec rows (42, 43) and scheduled id (5) differ."""
    model = _make_talker(k_step_frames=8, scripted_samples=[])
    emb = _CountingEmbedding(_NUM_AUDIO_TOKENS, 4)
    with torch.no_grad():
        emb.weight.zero_()
        emb.weight[42] = 1.0
        emb.weight[43] = 2.0
        emb.weight[5] = torch.tensor([0.0, 0.0, 3.0, 0.0])
    model.emb_code = nn.ModuleList([emb])
    return model, emb


def test_decode_batch_reembeds_live_rows_from_last_code():
    model, emb = _batch_talker()
    states = {
        "r1": {"step": 3, "codes": torch.tensor([42]), "last_code": 42},
        "r2": {"step": 3, "codes": torch.tensor([43]), "last_code": 43},
        # A starved request riding the single-frame path inside a K-step
        # batch: no record, so its scheduled id stays the real sample.
        "r3": {"step": 3, "codes": torch.tensor([5])},
    }
    model._request_audio_states.update(states)
    # K-step rows are scheduled with a placeholder continue id, never the real
    # previous frame's sample; r3's own id is what the runner gathered.
    input_ids = torch.tensor([0, 0, 5], dtype=torch.long)
    req_infos = [{"request_id": request_id, "audio_state": states[request_id]} for request_id in ("r1", "r2", "r3")]

    _, embeds, _, _, updates = model.preprocess_decode_batch_mrv2(
        input_ids=input_ids, input_embeds=torch.zeros(3, 4), req_infos=req_infos
    )

    # The two recorded rows won and the placeholder-only row kept its id; a
    # fallback to the scheduled placeholder would be an all-zero row.
    assert embeds.tolist() == [
        [1.0, 1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0, 2.0],
        [0.0, 0.0, 3.0, 0.0],
    ]
    # One host-to-device copy and one embedding launch for the whole step.
    assert emb.calls == 1
    assert all(update["codes"]["audio"].numel() == 0 for update in updates)

    # Parity with the scalar decode hook this batched path replaces.
    _, scalar_embeds, _ = model.preprocess(
        torch.tensor([0], dtype=torch.long),
        None,
        request_id="r1",
        audio_state=states["r1"],
        _omni_is_prefill=False,
    )
    assert torch.equal(scalar_embeds[0], embeds[0])


def test_multi_frame_decode_arms_under_mrv2():
    config = SimpleNamespace(
        model_config=SimpleNamespace(model_stage="tts"),
        speculative_config={"method": "ngram", "num_speculative_tokens": 7},
    )
    assert MiniCPMO45OmniTTSForConditionalGeneration._parse_k_step_frames(config) == 8


def _make_scheduler(*, num_spec: int, waiting=(), running=(), stage: str = "tts"):
    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

    sched = OmniARScheduler.__new__(OmniARScheduler)
    sched._omni_talker_kstep_cache = None
    # The armed check reads the stage and the n-gram fingerprint off the engine
    # config; the real Scheduler exposes neither as a plain attribute.
    sched.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model_stage=stage),
        speculative_config=SimpleNamespace(method="ngram", num_speculative_tokens=num_spec),
    )
    # vLLM's Scheduler stores the count here (vllm_config.num_speculative_tokens);
    # the guard predicts row widths from it.
    sched.num_spec_tokens = num_spec
    sched.max_model_len = 40960
    sched.waiting = list(waiting)
    sched.running = list(running)
    return sched


def _req(*, computed: int, prompt: int, spec: list[int], total: int | None = None, req_id: str = "r0"):
    return SimpleNamespace(
        request_id=req_id,
        num_computed_tokens=computed,
        prompt_token_ids=[0] * prompt,
        # num_tokens is prompt + generated; the guard reads the difference to
        # predict how many rows this request will schedule this step.
        num_tokens=prompt if total is None else total,
        spec_token_ids=list(spec),
        # Real disabled default of upstream Request.has_encoder_inputs
        # (num_encoder_inputs == 0); these requests carry no encoder inputs.
        has_encoder_inputs=False,
    )


def test_buffer_alignment_fills_a_stale_short_buffer():
    """A request whose draft buffer survived from an earlier state (a duplex
    takeover snapshot, a step whose schedule clipped it mid-batch) sits next
    to neighbours with full buffers; the next ``schedule()`` would book 8-
    and 4-wide spans in one step and the runner dies on the refusal. The
    alignment pass fills the short buffer to ``num_spec`` so the step books a
    uniform K-wide span instead of forcing the batch onto a single-frame
    round trip (a c1..c32 sweep measured 21368 eight-frame steps against
    86032 single-frame ones under the old clear). The schedule-time
    uniformity rewrite still collapses any span the step cannot actually
    run, so filling stays safe."""
    good = _req(computed=100, prompt=100, spec=[0] * 7, total=108, req_id="good")
    stale = _req(computed=100, prompt=100, spec=[0] * 3, total=104, req_id="stale")
    sched = _make_scheduler(num_spec=7, waiting=[], running=[good, stale])

    sched.update_draft_token_ids(SimpleNamespace(req_ids=[], draft_token_ids=[]))
    assert good.spec_token_ids == [0] * 7
    assert stale.spec_token_ids == [0] * 7


def test_buffer_alignment_fills_an_all_empty_batch():
    """Every buffer holding the same length is uniform, but an all-empty
    batch is undrafted: the alignment pass fills it to ``num_spec`` so the
    next step books the K span (the convergence contract). An all-full batch
    stays untouched."""
    full_a = _req(computed=100, prompt=100, spec=[0] * 7, total=108, req_id="a")
    full_b = _req(computed=110, prompt=100, spec=[0] * 7, total=118, req_id="b")
    sched = _make_scheduler(num_spec=7, waiting=[], running=[full_a, full_b])
    sched.update_draft_token_ids(SimpleNamespace(req_ids=[], draft_token_ids=[]))
    assert full_a.spec_token_ids == [0] * 7
    assert full_b.spec_token_ids == [0] * 7

    empty_a = _req(computed=100, prompt=100, spec=[], total=101, req_id="a")
    empty_b = _req(computed=110, prompt=100, spec=[], total=111, req_id="b")
    sched = _make_scheduler(num_spec=7, waiting=[], running=[empty_a, empty_b])
    sched.update_draft_token_ids(SimpleNamespace(req_ids=[], draft_token_ids=[]))
    assert empty_a.spec_token_ids == [0] * 7
    assert empty_b.spec_token_ids == [0] * 7


def _sched_out(num_scheduled: dict, spec: dict):
    return SimpleNamespace(
        num_scheduled_tokens=num_scheduled,
        scheduled_spec_decode_tokens=spec,
        total_num_scheduled_tokens=sum(num_scheduled.values()),
        # Real SchedulerOutput field: upstream's bookkeeping ORs into it.
        has_structured_output_requests=False,
    )


def test_the_rewrite_books_the_span_that_runs():
    """The rewrite must land *before* upstream books the step (P1 on #7929).

    Upstream advances ``num_computed_tokens`` and ``num_in_flight_tokens`` by
    the scheduled span inside ``_update_after_schedule`` -- the last thing its
    ``schedule()`` does (vllm/v1/core/sched/scheduler.py:1516) -- while
    ``update_from_output`` drains only what the dispatched output says
    (:2023). Rewriting afterwards left every shrunk row carrying
    ``booked - 1`` tokens in flight for good and an inflated computed count for
    the next admission to book from: two requests booked 8/4 and executed as
    1/1 settled at 108/104 instead of 101/101. Running the upstream body here
    asserts both halves at once -- the spans it books and the ledger it moves.
    """
    good = _req(computed=100, prompt=100, spec=[0] * 7, total=108, req_id="good")
    stale = _req(computed=100, prompt=100, spec=[0] * 3, total=104, req_id="stale")
    sched = _make_scheduler(num_spec=7, waiting=[], running=[good, stale])
    out = _sched_out({"good": 8, "stale": 4}, {"good": [0] * 7, "stale": [0] * 3})

    # The bookkeeping half of the scheduler: what upstream's body reads.
    for req in (good, stale):
        req.num_in_flight_tokens = 0
        req.num_output_placeholders = 0
        req.use_structured_output = False
    sched.requests = {req.request_id: req for req in (good, stale)}
    sched.defer_block_free = False
    sched._inflight_prefills = set()
    sched.finished_req_ids = set()
    sched.reset_preempted_req_ids = set()

    sched._update_after_schedule(out)

    assert out.num_scheduled_tokens == {"good": 1, "stale": 1}
    assert out.scheduled_spec_decode_tokens == {}
    for req in (good, stale):
        assert req.num_computed_tokens == 101, "booked span leaked into the ledger"
        assert req.num_in_flight_tokens == 1, "booked span stayed in flight"


def test_enforce_drops_uneven_decode_spans_to_single_frame():
    """The live repro: five decode requests leave upstream schedule() with
    span widths 4/5/5/6/6 (per-request spec frame counts 3/4/4/5/5 derived
    from each request's own token budget). The static-shape decode backend
    has no graph for a narrower K-step (10-09: a uniform 3-frame rewrite
    stalled the runner silently; stage 2 then waited 600s for chunks that
    never came), so the batch drops to a single-frame step -- the shape the
    backend ran at warmup -- and constant_drafts re-arms the K-step on the
    next draftless step."""
    reqs = {
        f"r{i}": r
        for i, r in enumerate(
            [
                _req(computed=100, prompt=100, spec=[0] * 3, total=104, req_id="r0"),
                _req(computed=100, prompt=100, spec=[0] * 4, total=105, req_id="r1"),
                _req(computed=100, prompt=100, spec=[0] * 4, total=105, req_id="r2"),
                _req(computed=100, prompt=100, spec=[0] * 5, total=106, req_id="r3"),
                _req(computed=100, prompt=100, spec=[0] * 5, total=106, req_id="r4"),
            ]
        )
    }
    sched = _make_scheduler(num_spec=5, waiting=[], running=list(reqs.values()))
    out = _sched_out(
        {"r0": 4, "r1": 5, "r2": 5, "r3": 6, "r4": 6},
        {"r0": [0] * 3, "r1": [0] * 4, "r2": [0] * 4, "r3": [0] * 5, "r4": [0] * 5},
    )

    sched._enforce_kstep_span_uniformity(out)

    assert out.num_scheduled_tokens == {r: 1 for r in reqs}
    # The dict itself must be emptied, not just the per-request lists: a
    # non-empty dict still builds spec-decode metadata and sends the
    # draftless step through the rejection sampler, which faults on NPU
    # (10-09: temp_q.exponential_ crash -> EngineDeadError).
    assert out.scheduled_spec_decode_tokens == {}
    assert out.total_num_scheduled_tokens == 5


def test_enforce_drops_drafts_when_a_plain_row_joins():
    """A width-1 decode row (cold or drained buffer) booked next to drafted
    rows is still uneven; the whole batch goes single-frame."""
    cold = _req(computed=100, prompt=100, spec=[], total=101, req_id="cold")
    armed_req = _req(computed=100, prompt=100, spec=[0] * 4, total=105, req_id="armed")
    sched = _make_scheduler(num_spec=4, waiting=[], running=[cold, armed_req])
    out = _sched_out({"cold": 1, "armed": 5}, {"armed": [0] * 4})

    sched._enforce_kstep_span_uniformity(out)

    assert out.num_scheduled_tokens == {"cold": 1, "armed": 1}
    assert out.scheduled_spec_decode_tokens == {}
    assert out.total_num_scheduled_tokens == 2


def test_enforce_drops_drafts_in_a_mixed_extend_step():
    """A streaming extend row (width > 1, no drafts) only tolerates
    single-frame decode rows beside it."""
    extend = _req(computed=100, prompt=100, spec=[], total=104, req_id="extend")
    armed_req = _req(computed=100, prompt=100, spec=[0] * 4, total=105, req_id="armed")
    sched = _make_scheduler(num_spec=4, waiting=[], running=[extend, armed_req])
    out = _sched_out({"extend": 4, "armed": 5}, {"armed": [0] * 4})

    sched._enforce_kstep_span_uniformity(out)

    assert out.num_scheduled_tokens == {"extend": 4, "armed": 1}
    assert out.scheduled_spec_decode_tokens == {}
    assert out.total_num_scheduled_tokens == 5


def test_enforce_keeps_a_uniform_batch_untouched():
    """A batch that already books uniform spans must pass through with no
    rewrite at all (no trim, no re-summary)."""
    reqs = [_req(computed=100 + i, prompt=100, spec=[0] * 4, total=105 + i, req_id=f"r{i}") for i in range(3)]
    sched = _make_scheduler(num_spec=4, waiting=[], running=reqs)
    out = _sched_out(
        {"r0": 5, "r1": 5, "r2": 5},
        {"r0": [0] * 4, "r1": [0] * 4, "r2": [0] * 4},
    )

    sched._enforce_kstep_span_uniformity(out)

    assert out.num_scheduled_tokens == {"r0": 5, "r1": 5, "r2": 5}
    assert out.total_num_scheduled_tokens == 15
    assert all(len(v) == 4 for v in out.scheduled_spec_decode_tokens.values())


def test_enforce_noop_when_not_armed():
    """Off the talker stage the pass must not rewrite upstream's output."""
    a = _req(computed=100, prompt=100, spec=[0] * 4, total=105, req_id="a")
    b = _req(computed=100, prompt=100, spec=[0] * 2, total=103, req_id="b")
    sched = _make_scheduler(num_spec=4, waiting=[], running=[a, b], stage="thinker")
    out = _sched_out({"a": 5, "b": 3}, {"a": [0] * 4, "b": [0] * 2})

    sched._enforce_kstep_span_uniformity(out)

    assert out.num_scheduled_tokens == {"a": 5, "b": 3}
    assert out.total_num_scheduled_tokens == 8


def test_guard_drops_drafts_when_padded_width_cannot_fit():
    """A request too close to max_model_len to carry the padded 1+num_spec
    width schedules 1 row against the neighbours' 1+num_spec. The guard must
    NOT finish the starved request: finishing here bypasses the final output,
    so the downstream stage never sees a terminal chunk and its input-stall
    watchdog fails the request after 600s (seed-tts WER regression: 8/20
    requests). Instead the whole batch drops its drafts and rides a uniform
    single-frame step until the engine's own FINISHED_LENGTH_CAPPED closes
    the request through the normal output path."""
    healthy = _req(computed=100, prompt=100, spec=[0] * 7, total=101, req_id="healthy")
    # 4090 + 1 + 7 + 1 > 4096: the padded width does not fit.
    starved = _req(computed=4090, prompt=100, spec=[0] * 7, total=4091, req_id="starved")
    sched = _make_scheduler(num_spec=7, waiting=[], running=[healthy, starved])
    sched.max_model_len = 4096
    finished = []
    sched.finish_requests = lambda ids, status: finished.append((ids, status))

    sched._drop_talker_drafts_if_prefill_pending()
    assert not finished
    assert starved in sched.running and healthy in sched.running
    # Uniform single-frame ride-along: every draft goes so the step books
    # one row per request; constant_drafts re-arms the K-step afterwards.
    assert healthy.spec_token_ids == []
    assert starved.spec_token_ids == []


def test_guard_drops_drafts_when_waiting_request_pending():
    decode_req = _req(computed=100, prompt=100, spec=[0] * 7)
    sched = _make_scheduler(num_spec=7, waiting=[object()], running=[decode_req])

    sched._drop_talker_drafts_if_prefill_pending()
    assert decode_req.spec_token_ids == []


def test_guard_keeps_drafts_when_no_prefill_pending():
    decode_req = _req(computed=100, prompt=100, spec=[0] * 7, total=101)
    sched = _make_scheduler(num_spec=7, waiting=[], running=[decode_req])

    sched._drop_talker_drafts_if_prefill_pending()
    assert decode_req.spec_token_ids == [0] * 7


def test_guard_drops_drafts_when_chunked_prefill_in_flight():
    decoding_req = _req(computed=100, prompt=100, spec=[0] * 7, total=101)
    chunking_req = _req(computed=50, prompt=100, spec=[])
    sched = _make_scheduler(num_spec=7, waiting=[], running=[decoding_req, chunking_req])

    sched._drop_talker_drafts_if_prefill_pending()
    assert decoding_req.spec_token_ids == []


def test_guard_noop_for_text_stage_spec_config():
    # The text stage may carry its own n-gram config; only the Talker stage runs
    # the multi-frame loop, so the guard must stay a no-op there.
    text_req = _req(computed=100, prompt=100, spec=[0] * 15)
    sched = _make_scheduler(num_spec=15, stage="llm", waiting=[object()], running=[text_req])

    sched._drop_talker_drafts_if_prefill_pending()
    assert text_req.spec_token_ids == [0] * 15


def test_guard_arms_from_vllm_config_and_drops_drafts_for_a_running_chunk():
    # Real vLLM Scheduler instances expose no .speculative_config attribute
    # (and SchedulerConfig has no num_speculative_tokens), so the armed check
    # must read vllm_config.speculative_config -- otherwise the whole guard
    # silently stays off while the engine-side loop is armed.
    #
    # Steady-state decode sharing a step with a 7-token streaming chunk: both
    # spec_token_ids lists look innocent ([] and 7 placeholders), so the guard
    # must predict row widths from num_tokens - num_computed_tokens instead.
    from types import SimpleNamespace

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

    sched = OmniARScheduler.__new__(OmniARScheduler)
    sched._omni_talker_kstep_cache = None
    sched.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model_stage="tts"),
        speculative_config=SimpleNamespace(method="ngram", num_speculative_tokens=7),
    )
    assert sched._talker_kstep_armed() is True
    sched.num_spec_tokens = 7
    sched.max_model_len = 40960

    steady = _req(computed=100, prompt=100, spec=[0] * 7, total=101)  # 1 token -> 8 rows
    chunk = _req(computed=107, prompt=107, spec=[], total=114)  # 7-token chunk -> 7 rows
    sched.waiting = []
    sched.running = [steady, chunk]

    sched._drop_talker_drafts_if_prefill_pending()
    assert steady.spec_token_ids == []
    assert chunk.spec_token_ids == []


def test_guard_keeps_drafts_when_all_decodes_share_the_padded_width():
    # A first-step decode (no placeholders yet) and a steady-state decode both
    # schedule 1 token this step, so vLLM gives both the same 1+num_spec row
    # width: spans stay uniform and nothing may drop.
    steady = _req(computed=100, prompt=100, spec=[0] * 7, total=101)
    first_step = _req(computed=100, prompt=100, spec=[], total=101)
    sched = _make_scheduler(num_spec=7, waiting=[], running=[steady, first_step])

    sched._drop_talker_drafts_if_prefill_pending()
    assert steady.spec_token_ids == [0] * 7
    assert first_step.spec_token_ids == []


def test_talker_stop_token_ids_match_the_multi_frame_head():
    """Stage 1's stop id must be one the head that actually runs can emit.

    The default follows the head: the two-wide continue/stop row next to the
    NPU worker, and the codec EOS on every platform without that worker.
    """
    from vllm_omni.model_executor.models.minicpmo_4_5 import pipeline as mcp_pipeline

    assert talker_multiframe.STOP_TOKEN_ID == 1
    # The pipeline default cannot depend on the platform: the block that
    # collapses the head is a deploy-config decision, so the marker is added
    # there (test_minicpmo_talker_multi_frame_is_platform_scoped pins the merge).
    assert mcp_pipeline._talker_stop_token_ids() == [mcp_pipeline._CODEC_EOS_TOKEN_ID]


def test_multiframe_gate_matrix():
    model = _contract_stub(armed=True)
    state = {"step": 5}

    # Uniform K-row decode: the loop engages with K=8.
    uniform = {
        "request_token_spans": [(0, 8), (8, 16)],
        "model_intermediate_buffer": [
            {"audio_state": dict(state)},
            {"audio_state": dict(state)},
        ],
    }
    assert talker_multiframe.applies(model, uniform) == 8

    # Mixed decode spans (an 8-row drafted decode plus a 1-row decode):
    # blocked, and flagged as a multi-token decode step.
    mixed_decode = {
        "request_token_spans": [(0, 8), (8, 9)],
        "model_intermediate_buffer": [
            {"audio_state": dict(state)},
            {"audio_state": dict(state)},
        ],
    }
    assert talker_multiframe.applies(model, mixed_decode) == 0
    assert talker_multiframe.is_multi_token_decode(model, mixed_decode) is True

    # Prefill rows mixed with a drafted decode: blocked the same way.
    mixed_prefill = {
        "request_token_spans": [(0, 515), (515, 523)],
        "model_intermediate_buffer": [
            {"audio_state": dict(state), "_omni_is_prefill": True},
            {"audio_state": dict(state)},
        ],
    }
    assert talker_multiframe.applies(model, mixed_prefill) == 0
    assert talker_multiframe.is_multi_token_decode(model, mixed_prefill) is True


def test_constant_drafts_fold_when_a_stop_truncates_a_row():
    """A request whose codec stop row fired mid-step accepted fewer tokens
    than the step ran; its next-step schedule is short the same way, so the
    batch folds and the whole step takes the single-frame path instead of
    scheduling a non-uniform span set that ``applies`` would refuse (and
    ``_model_forward`` would turn into a fatal error).

    The fold is decided by the caller: only a request that already ran the
    multi-frame loop -- tracked per-request in the runner's
    ``_kstep_drafted_reqs`` -- turns ``fold_short_rows`` on. With the flag
    off (the default) the same shape keeps drafting, which is the caller's
    way of saying the short row belongs to a request that has never
    multi-framed and must re-arm the K-step.
    """
    # Five staggered codecs, K=6: one stopped at frame 3 (4 tokens), three
    # at frame 4 (5 tokens), one ran the step out (6 tokens). Every request
    # ran on a drafted step (5 drafts each), so the short rows are real
    # truncations.
    sampled = [
        [1, 2, 3, 4],
        [1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5, 6],
    ]
    scheduled = [5, 5, 5, 5, 5]
    assert talker_multiframe.constant_drafts(
        sampled, frames=6, num_reqs=5, scheduled_draft_counts=scheduled, fold_short_rows=True
    ) == [[] for _ in range(5)]
    # Default keeps the caller-decides contract: no fold without the flag.
    assert talker_multiframe.constant_drafts(sampled, frames=6, num_reqs=5, scheduled_draft_counts=scheduled) == [
        [talker_multiframe.CONTINUE_TOKEN_ID] * 5 for _ in range(5)
    ]


def test_constant_drafts_cold_start_short_row_still_drafts():
    """A short row from a request that never multi-framed must draft even
    with ``fold_short_rows`` on, or the K-step deadlocks on "no drafts
    emitted": the step after a fold schedules one token per request again,
    so every row looks short, and folding those too would starve the loop
    forever (the three-tier bench stall, 31/32 requests)."""
    # Both rows sat on a draftless step (scheduled=0): one produced one
    # token, the other a full-width row. Neither is a stop truncation.
    sampled = [[5], [1, 2, 3, 4, 5, 6]]
    scheduled = [0, 0]
    drafts = talker_multiframe.constant_drafts(
        sampled, frames=6, num_reqs=2, scheduled_draft_counts=scheduled, fold_short_rows=True
    )
    assert drafts == [[talker_multiframe.CONTINUE_TOKEN_ID] * 5 for _ in range(2)]


def test_constant_drafts_fold_when_a_row_samples_nothing():
    sampled = [[1, 2, 3, 4, 5, 6], [], [1, 2, 3, 4, 5, 6]]
    scheduled = [5, 5, 5]
    assert talker_multiframe.constant_drafts(sampled, frames=6, num_reqs=3, scheduled_draft_counts=scheduled) == [
        [] for _ in range(3)
    ]


def test_constant_drafts_keep_drafts_when_every_row_is_full():
    """No stop anywhere: every request accepted the step's K tokens and the
    drafts arm the next K-frame step exactly as before the fold rule."""
    sampled = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]]
    scheduled = [5, 5]
    drafts = talker_multiframe.constant_drafts(sampled, frames=6, num_reqs=2, scheduled_draft_counts=scheduled)
    assert drafts == [[talker_multiframe.CONTINUE_TOKEN_ID] * 5 for _ in range(2)]


def test_constant_drafts_start_kstep_after_a_draftless_step():
    """A one-token row on a step the scheduler ran without drafts is the
    expected shape of a prefill result or of an ordinary single-frame step --
    not a truncation. These are exactly where the K-step span starts or
    resumes: the drafts must be emitted, or the loop never engages (the
    next step schedules one token again, produces another one-token row,
    and no drafts ever appear). Regression for the three-tier bench stall
    where 31/32 requests hung on this exact shape.
    """
    # Prefill just completed for both requests: one token each, zero drafts.
    sampled = [[42], [43]]
    scheduled = [0, 0]
    drafts = talker_multiframe.constant_drafts(sampled, frames=8, num_reqs=2, scheduled_draft_counts=scheduled)
    assert drafts == [[talker_multiframe.CONTINUE_TOKEN_ID] * 7 for _ in range(2)]

    # Same shape after an intentional single-frame fallback step: the span
    # must resume on the next step.
    sampled = [[7]]
    drafts = talker_multiframe.constant_drafts(sampled, frames=8, num_reqs=1, scheduled_draft_counts=[0])
    assert drafts == [[talker_multiframe.CONTINUE_TOKEN_ID] * 7]


def _contract_stub(*, armed: bool):
    """Minimal model that satisfies the multi-frame runner contract.

    The gate helpers verify the contract members whenever the flag is on, so a
    stub that only sets the flag is no longer a valid stand-in for the wrapper.
    """
    return SimpleNamespace(
        supports_multi_frame_decode=armed,
        batch_stop_logits=None,
        take_batch_stop_logits=lambda: None,
        set_batch_stop_logits=lambda logits: None,
        merge_frame_outputs=lambda frame_outputs, frame_stop_logits: frame_outputs,
    )


def _vocab_runner(*, supports_multi_frame: bool, vocab_size: int):
    return SimpleNamespace(
        model=_contract_stub(armed=supports_multi_frame),
        input_batch=SimpleNamespace(vocab_size=vocab_size),
    )


def test_stop_vocab_gate_reports_the_two_wide_stop_row_not_the_hidden_width():
    """``input_batch.vocab_size`` must be the stop row's width (2), not hidden.

    ``InputBatch.add_request`` keeps ``top_k = vocab_size`` as its "no top-k"
    sentinel and ``RejectionSampler.parse_output`` filters accepted tokens
    against it; both only hold at 0 or 2. The gate used to be handed
    ``text_hidden_states``, so it wrote the hidden width (768): that passes the
    ``parse_output`` filter by accident while taking ``top_k`` out of its
    sentinel range, and the two-wide stop row then never reaches the request's
    token list -- every request runs to ``max_tokens`` instead of stopping on
    EOS (the 910C scene where stage 1 reported ``finished_reason=length`` for
    all 34 requests).
    """
    assert talker_multiframe.STOP_ROW_WIDTH == 2

    runner = _vocab_runner(supports_multi_frame=True, vocab_size=0)
    # Hidden-width rows on purpose: the width of this tensor is not the answer.
    talker_multiframe.ensure_stop_token_vocab(runner, torch.randn(4, 768))
    assert runner.input_batch.vocab_size == 2

    # Idempotent: arming again must not move it.
    talker_multiframe.ensure_stop_token_vocab(runner, torch.randn(4, 768))
    assert runner.input_batch.vocab_size == 2


def test_stop_vocab_gate_stays_off_without_multi_frame_or_rows():
    # Single-frame models (K=1, stage 0/2) never take the branch that reads
    # vocab_size; the gate must leave them exactly as they were.
    single = _vocab_runner(supports_multi_frame=False, vocab_size=0)
    talker_multiframe.ensure_stop_token_vocab(single, torch.randn(4, 768))
    assert single.input_batch.vocab_size == 0

    # No rows at hand: None must not be read as "width unknown, arm anyway".
    armed = _vocab_runner(supports_multi_frame=True, vocab_size=0)
    talker_multiframe.ensure_stop_token_vocab(armed, None)
    assert armed.input_batch.vocab_size == 0


class _MinTokensLogitsProcessor:
    """The name is the contract: the implementation matches on ``type(proc).__name__``."""

    def __init__(self, min_toks):
        self.min_toks = min_toks


def test_kstep_min_tokens_neutralization_clears_the_censor_list():
    """The vLLM-level ``min_tokens`` mask list must be cleared under multi-frame decode.

    It masks the request's only stop signal (id 1 of the binary stop row) and
    unmasks only once ``len(output_token_ids) >= min_tokens`` -- a counter owned
    by vLLM's spec bookkeeping, so a request whose counter does not advance can
    never stop (observed: stage 1 all ``length``, zero ``stop``). The model-side
    guard already holds the codec EOS back with ``state.step < min_tokens``, so
    this layer is redundant.
    """
    censor = _MinTokensLogitsProcessor({0: (50, [0, 0, 0], {1})})
    untouched = _MinTokensLogitsProcessor({0: (50, [0], {1})})
    untouched.__class__ = type("SomeOtherProcessor", (object,), {})  # not the target processor

    talker_multiframe.neutralize_kstep_min_tokens(SimpleNamespace(non_argmax_invariant=[untouched, censor]))
    assert censor.min_toks == {}
    assert untouched.min_toks == {0: (50, [0], {1})}

    # An empty list and odd inputs must not raise either.
    talker_multiframe.neutralize_kstep_min_tokens(SimpleNamespace(non_argmax_invariant=[]))
    talker_multiframe.neutralize_kstep_min_tokens(None)


def test_incomplete_prefill_chunk_skips_sampling():
    """The runner's eligibility flag must gate the K-step sampling branch.

    A request whose prompt spans several prefill chunks reports
    ``request_sample_eligible=False`` for the incomplete chunks; sampling
    there would advance codec history and RNG state, making the generated
    audio depend on how the prompt happened to be chunked (review on PR
    #7929). The flag only reaches the Talker while the outer wrapper
    forwards ``requires_request_sample_eligibility`` -- without that forward
    the runner never sends the flag and this branch degrades to the
    ``[True] * len(infos)`` fallback.
    """
    model = _make_talker(k_step_frames=8, scripted_samples=[42])
    state = {"step": 0, "codes": torch.tensor([10, 11])}
    model._request_audio_states["r1"] = state

    out = model.make_omni_output(
        torch.randn(1, 8),
        model_intermediate_buffer=[{"request_id": "r1"}],
        request_token_spans=[(0, 1)],
        request_sample_eligible=[False],
    )
    # No codec frame, no state advance, no history touch.
    assert out.multimodal_outputs["codes"]["audio"][0].numel() == 0
    assert state["step"] == 0
    assert "last_code" not in state
    assert model._request_codec_history.get("r1", []) == []

    # Eligible again (the chunking completed): sampling resumes.
    out2 = _frame_call(model, torch.randn(1, 8))
    assert state["last_code"] == 42
    assert out2.multimodal_outputs["codes"]["audio"][0].reshape(-1).tolist() == [42]


def test_draftless_mixed_step_samples_only_eligible_rows_and_stops():
    model = _make_talker(k_step_frames=8, scripted_samples=[42, _EOS_ID])
    decode = {"step": 7, "last_code": 43}
    model._request_audio_states["decode"] = decode
    buffers = [{"req_id": rid} for rid in ("prefill", "decode", "partial")]
    out = model.make_omni_output(
        torch.randn(10, 8),
        model_intermediate_buffer=buffers,
        request_token_spans=[(0, 5), (5, 6), (6, 10)],
        request_sample_eligible=[True, True, False],
    )
    assert [delta.flatten().tolist() for delta in out.multimodal_outputs["codes"]["audio"]] == [[42], [], []]
    assert model.batch_stop_logits.argmax(dim=1).tolist() == [0, 1, 0]
    assert model._request_codec_history == {"prefill": [42]}
    assert model._request_audio_states["prefill"]["step"] == 1
    assert model._request_audio_states["partial"].get("step", 0) == 0
    assert decode["finished"] is True


def test_outer_wrapper_forwards_sampling_eligibility_flag():
    """The runner only sees the wrapper, so the flag must resolve through it.

    gpu/npu runners arm the ``request_sample_eligible`` transmission with
    ``getattr(self.model, "requires_request_sample_eligibility", False)``,
    and ``self.model`` is the stage's registered architecture -- the outer
    ``MiniCPMO45OmniForConditionalGeneration`` wrapper, never the inner
    Talker that declares the flag.
    """
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import (
        MiniCPMO45OmniForConditionalGeneration,
    )

    wrapper = MiniCPMO45OmniForConditionalGeneration.__new__(MiniCPMO45OmniForConditionalGeneration)
    nn.Module.__init__(wrapper)
    # A wrapper without a Talker (stage 0 LLM) must not arm the transmission.
    assert wrapper.requires_request_sample_eligibility is False

    wrapper.talker = _make_talker(k_step_frames=8, scripted_samples=[])
    assert wrapper.requires_request_sample_eligibility is True


def test_request_sampling_params_pin_codec_knobs():
    """Per-request SamplingParams override the statically resolved knobs.

    Single-frame contract: temperature/seed/top-k/top-p/penalty overrides
    steer the codec stream exactly like they steer the vLLM sampler in the
    single-frame path. A request pinning temperature to 0 must also take
    the deterministic boundary sampler.
    """
    model = _make_talker(k_step_frames=8, scripted_samples=[42])
    # Deployment resolved a warm stochastic profile; the request pins its own.
    model._codec_temperature = 0.8
    model._codec_top_k = 100
    model._codec_top_p = 0.8
    model._codec_repetition_penalty = 1.05
    model._codec_seed = 42
    state = {"step": 0, "codes": torch.tensor([10, 11])}
    model._request_audio_states["r1"] = state

    model.make_omni_output(
        torch.randn(1, 8),
        model_intermediate_buffer=[{"request_id": "r1"}],
        request_token_spans=[(0, 1)],
        request_sample_eligible=[True],
        request_sampling_params=[
            SimpleNamespace(temperature=0.0, top_k=25, top_p=0.85, repetition_penalty=1.0, seed=7)
        ],
    )
    # temperature 0 -> the deterministic boundary sampler was taken.
    assert state["last_code"] == 42
    # The knobs are pinned for this request's samplers.
    assert state["codec_temperature"] == 0.0
    assert state["codec_top_k"] == 25
    assert state["codec_top_p"] == 0.85
    assert state["codec_repetition_penalty"] == 1.0
    gen = model._request_generator("r1", torch.device("cpu"))
    assert gen.initial_seed() == 7

    # A request without SamplingParams (dummy runs, CPU tests) keeps the
    # statically resolved deployment profile.
    model2 = _make_talker(k_step_frames=8, scripted_samples=[43])
    model2._codec_seed = 42
    model2._request_audio_states["r2"] = {"step": 0, "codes": torch.tensor([10, 11])}
    model2.make_omni_output(
        torch.randn(1, 8),
        model_intermediate_buffer=[{"request_id": "r2"}],
        request_token_spans=[(0, 1)],
        request_sample_eligible=[True],
    )
    gen2 = model2._request_generator("r2", torch.device("cpu"))
    assert gen2.initial_seed() == 42


def test_request_max_tokens_remaining_caps_kstep_frames():
    """The request's remaining output budget caps the K-step frame ceiling.

    The scheduler truncates the sampled ids at the request limit while the
    connector concatenates every emitted codec frame, so a request whose limit
    falls inside a K-frame step must stop emitting frames at the limit instead
    of running on to the stage's codec budget (review on PR #7929).
    """
    model = _make_talker(k_step_frames=8, scripted_samples=[42])
    model._codec_max_tokens = 4032
    state = {"step": 0, "max_tokens": 4032, "codes": torch.tensor([10, 11])}
    model._request_audio_states["r1"] = state

    model.make_omni_output(
        torch.randn(1, 8),
        model_intermediate_buffer=[{"request_id": "r1"}],
        request_token_spans=[(0, 1)],
        request_sample_eligible=[True],
        request_sampling_params=[
            SimpleNamespace(temperature=0.0, top_k=25, top_p=0.85, repetition_penalty=1.0, seed=7)
        ],
        request_max_tokens_remaining=[3],
    )
    # K=8 frames were available, but the request had only 3 tokens left.
    assert state["max_tokens"] == 3

    # A request without a limit keeps the stage-resolved codec budget.
    model2 = _make_talker(k_step_frames=8, scripted_samples=[43])
    model2._codec_max_tokens = 4032
    state2 = {"step": 0, "max_tokens": 4032, "codes": torch.tensor([10, 11])}
    model2._request_audio_states["r2"] = state2
    model2.make_omni_output(
        torch.randn(1, 8),
        model_intermediate_buffer=[{"request_id": "r2"}],
        request_token_spans=[(0, 1)],
        request_sample_eligible=[True],
        request_sampling_params=[
            SimpleNamespace(temperature=0.0, top_k=25, top_p=0.85, repetition_penalty=1.0, seed=7)
        ],
        request_max_tokens_remaining=[None],
    )
    assert state2["max_tokens"] == 4032


def test_reused_device_state_follows_tightened_max_tokens():
    """A reused codec device state picks up the caller's tightened ceiling.

    ``_merge_request_codec_params`` clamps ``state["max_tokens"]`` to the
    request's remaining output budget on later steps, but the device state is
    built once and reused. If it kept its creation-time budget, the codec loop
    would emit past the frame the engine stops accepting ids at -- the
    alignment the review asked to close (PR #7929).
    """
    model = _make_talker(k_step_frames=8, scripted_samples=[42])
    model._codec_max_tokens = 4032
    model._codec_repetition_penalty = 1.05
    model.head_code = nn.ModuleList([nn.Linear(8, _NUM_AUDIO_TOKENS, bias=False)])
    # _make_talker installs a scripted stub; this test needs the real boundary.
    real_greedy = type(model)._sample_audio_code_greedy
    model._sample_audio_code_greedy = real_greedy.__get__(model, type(model))
    state = {"step": 0, "max_tokens": 4032, "codes": torch.tensor([10, 11])}
    model._request_audio_states["r1"] = state
    hidden = torch.randn(1, 8)

    # Step 1: no request limit, so the device state starts at the stage budget.
    model._sample_audio_code_greedy(hidden, state["codes"], "r1", 0, 0, state["max_tokens"])
    assert int(model._request_codec_device_states["r1"].max_tokens.item()) == 4032

    # Step 2: the host ceiling was tightened to 3; the reused device state has
    # to follow it instead of staying at 4032.
    state["max_tokens"] = 3
    model._sample_audio_code_greedy(hidden, state["codes"], "r1", 1, 0, state["max_tokens"])
    assert int(model._request_codec_device_states["r1"].max_tokens.item()) == 3


def test_reused_device_state_follows_tightened_max_tokens_stochastic():
    """The stochastic boundary refreshes the reused device state the same way.

    ``_sample_audio_code`` reads the ceiling from the request state rather than
    from an argument, so it needs its own check that a reused device state does
    not keep the creation-time budget (PR #7929).
    """
    model = _make_talker(k_step_frames=8, scripted_samples=[42])
    model._codec_max_tokens = 4032
    model._codec_temperature = 0.8
    model._codec_repetition_penalty = 1.05
    model._codec_top_k = 0
    model._codec_top_p = 1.0
    model._codec_seed = 42
    model.head_code = nn.ModuleList([nn.Linear(8, _NUM_AUDIO_TOKENS, bias=False)])
    real_sample = type(model)._sample_audio_code
    model._sample_audio_code = real_sample.__get__(model, type(model))
    state = {"step": 0, "max_tokens": 4032, "codes": torch.tensor([10, 11])}
    model._request_audio_states["r1"] = state
    hidden = torch.randn(1, 8)

    model._sample_audio_code(hidden, state["codes"], "r1", 0)
    assert int(model._request_codec_device_states["r1"].max_tokens.item()) == 4032

    state["max_tokens"] = 5
    model._sample_audio_code(hidden, state["codes"], "r1", 1)
    assert int(model._request_codec_device_states["r1"].max_tokens.item()) == 5


def test_default_sampling_params_feed_codec_resolution():
    """``default_sampling_params`` sits between the YAML block and tts_config.

    It is the source the single-frame path's SamplingParams are built from,
    so a deployment tuning stage 1 through it must control the K-step codec
    sampler too (review on PR #7929). The explicit YAML block still wins key
    by key, and untouched keys fall through to the checkpoint config.
    """
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
        resolve_codec_sampling_params,
    )

    tts_config = SimpleNamespace(
        seed=42,
        temperature=0.8,
        top_k=100,
        top_p=0.8,
        repetition_penalty=1.05,
        min_new_tokens=50,
        max_new_tokens=2048,
    )

    # No YAML block: the stage defaults drive the knobs the deployment set,
    # untouched keys keep the checkpoint values.
    resolved = resolve_codec_sampling_params(
        None, tts_config, deploy_defaults={"top_k": 25, "top_p": 0.85, "max_tokens": 4096}
    )
    assert resolved["top_k"] == 25
    assert resolved["top_p"] == 0.85
    assert resolved["max_tokens"] == 4096
    assert resolved["temperature"] == 0.8
    assert resolved["min_tokens"] == 50

    # The explicit YAML block still wins key by key.
    resolved2 = resolve_codec_sampling_params({"top_k": 9}, tts_config, deploy_defaults={"top_k": 25})
    assert resolved2["top_k"] == 9

    # No stage defaults either: back to the old chain (tts_config, then
    # module fallbacks).
    resolved3 = resolve_codec_sampling_params(None, tts_config)
    assert resolved3["top_k"] == 100
    assert resolved3["seed"] == 42


def test_request_min_tokens_reaches_codec_state():
    """The resolved request ``min_tokens`` reaches the K-step state, zero included.

    The NPU runner neutralizes vLLM's MinTokensLogitsProcessor, so the
    in-model codec sampler is the only min-length guard left (PR #7929
    review). The value merged here is the *resolved* request parameter:
    both entrypoints fold the deploy defaults in before the engine sees
    it (``serving_chat._merge_llm_sampling_params`` and
    ``omni_base.resolve_sampling_params_list``), so the deployment
    minimum arrives as a positive 50, and an explicit caller 0 arrives
    as 0 -- floor disabled. vLLM 0.30.0's SamplingParams is a plain
    ``omit_defaults`` msgspec.Struct without ``model_fields_set``, so no
    provenance check survives here; tests use the real class.
    """
    from vllm import SamplingParams

    model = _make_talker(k_step_frames=8, scripted_samples=[42])
    model._codec_min_tokens = 50

    # The real class validates min_tokens <= max_tokens; the engine default
    # max_tokens is 16, so carry a realistic budget.
    base = dict(
        temperature=0.8,
        top_k=25,
        top_p=0.85,
        repetition_penalty=1.05,
        seed=None,
        max_tokens=2048,
    )

    # A positive request floor overrides the stage-resolved minimum.
    state = {"step": 0}
    model._merge_request_codec_params(state, SamplingParams(min_tokens=100, **base))
    assert state["min_tokens"] == 100

    # An explicit 0 pins 0 and turns the floor off, mirroring the
    # single-frame semantics (MinTokensLogitsProcessor skips 0).
    state_zero = {"step": 0}
    model._merge_request_codec_params(state_zero, SamplingParams(min_tokens=0, **base))
    assert state_zero["min_tokens"] == 0
    assert _codec_int_param(state_zero, "min_tokens", 50) == 0

    # Resolved deploy defaults keep the floor: this is what a request
    # that never mentions min_tokens resolves to online, and what the
    # offline entrypoint substitutes when the caller passes no params.
    state_default = {"step": 0}
    model._merge_request_codec_params(state_default, SamplingParams(min_tokens=50, **base))
    assert state_default["min_tokens"] == 50

    # No request params at all: the state stays unset and the K-step
    # loop keeps falling back to ``self._codec_min_tokens``.
    state_none = {"step": 0}
    model._merge_request_codec_params(state_none, None)
    assert "min_tokens" not in state_none

    # The min_new_tokens alias is honored too (older stubs may only set it).
    state_alias = {"step": 0}
    model._merge_request_codec_params(state_alias, SimpleNamespace(min_new_tokens=7, **base))
    assert state_alias["min_tokens"] == 7


def test_control_stop_ids_stay_out_of_codec_censor_set():
    """The scheduler's control-head ids never join the codec censor set.

    Under multi-frame decode the default NPU K=8 profile merges the request
    list to [1, 6561]: 1 finishes the request on the two-wide continue/stop
    control row, 6561 is the codec EOS. Inside the 6562-wide codec
    vocabulary 1 is an ordinary audio code -- censoring it would skew the
    below-floor distribution and truncate real speech once sampled. The
    single-frame path (no stop_token_ids: [1] block) never carries it.
    """
    model = _make_talker(k_step_frames=8, scripted_samples=[1, 42, _EOS_ID])
    model._codec_min_tokens = 50

    # The merge drops the control ids and keeps the codec-side stop ids.
    state = {"step": 0}
    model._merge_request_codec_params(state, SimpleNamespace(stop_token_ids=[1, 6561], min_tokens=50))
    assert state["codec_stop_token_ids"] == [6561]

    # The drop is gated on the multi-frame arm: a non-armed deployment keeps
    # the legacy verbatim copy (the control-row contract does not apply).
    model_legacy = _make_talker(k_step_frames=1, scripted_samples=[1])
    state_legacy = {"step": 0}
    model_legacy._merge_request_codec_params(state_legacy, SimpleNamespace(stop_token_ids=[1, 6561], min_tokens=50))
    assert state_legacy["codec_stop_token_ids"] == [1, 6561]

    # End to end across the sampling boundary: a codec 1 sampled past the
    # floor is emitted as ordinary audio and does not finish the request;
    # a later codec EOS still terminates it normally.
    state_stream = {"step": 0}
    model._request_audio_states["r1"] = state_stream
    params = SimpleNamespace(stop_token_ids=[1, 6561], min_tokens=50)

    def _frame():
        return model.make_omni_output(
            torch.randn(1, 8),
            model_intermediate_buffer=[{"request_id": "r1"}],
            request_token_spans=[(0, 1)],
            request_sample_eligible=[True],
            request_sampling_params=[params],
        )

    out0 = _frame()
    assert out0.multimodal_outputs["codes"]["audio"][0].reshape(-1).tolist() == [1]
    assert not state_stream.get("finished")

    out1 = _frame()
    assert out1.multimodal_outputs["codes"]["audio"][0].reshape(-1).tolist() == [42]
    assert not state_stream.get("finished")

    out2 = _frame()
    assert out2.multimodal_outputs["codes"]["audio"][0].numel() == 0
    assert state_stream["finished"] is True


def test_top_k_then_top_p_matches_single_frame_order():
    """K-step filtering follows the engine's order: top-k, then top-p.

    The single-frame path applies top-k first and then computes top-p over the
    top-k-filtered distribution, keeping at least one candidate
    (vllm/v1/sample/ops/topk_topp_sampler.py:392/:404/:415). Filtering top-p
    first -- or holding a floor of three candidates -- changes the sampling
    distribution even for identical logits and sampling parameters, so enabling
    K-step decoding would silently alter the single-frame contract
    (PR #7929 review).
    """
    from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import (
        make_device_state,
        prepare_codec_logits,
    )

    device_state = make_device_state(torch.zeros(0, dtype=torch.int32), step=0, max_tokens=100, finished=False)
    kwargs = dict(
        state=device_state,
        min_tokens=torch.tensor([0]),
        temperature=torch.tensor([1.0]),
        repetition_penalty=torch.tensor([1.0]),
        eos_token_id=_EOS_ID,
    )
    # The review's example: candidate weights [40, 30, 20, 10] with top_k=3 and
    # top_p=0.5. The engine keeps two candidates -- top-p runs over the
    # renormalized top-3 distribution [0.444, 0.333, 0.222], whose ascending
    # cumsum first exceeds 0.5 at the second candidate. Keeping three
    # candidates was the reported bug.
    weights = torch.tensor([40.0, 30.0, 20.0, 10.0])
    logits = torch.full((1, _NUM_AUDIO_TOKENS), -1e4)
    logits[0, 10:14] = weights.log()
    filtered = prepare_codec_logits(logits.clone(), top_k=3, top_p=0.5, **kwargs)
    assert int(torch.isfinite(filtered).sum()) == 2
    # An explicit top_k is honored exactly: top_k=1 keeps a single candidate.
    filtered_top_k_one = prepare_codec_logits(logits.clone(), top_k=1, top_p=1.0, **kwargs)
    assert int(torch.isfinite(filtered_top_k_one).sum()) == 1
    # top-p alone keeps at least one candidate, like the engine's `at least one`
    # row (topk_topp_sampler.py:415).
    filtered_top_p_only = prepare_codec_logits(logits.clone(), top_k=0, top_p=0.01, **kwargs)
    assert int(torch.isfinite(filtered_top_p_only).sum()) >= 1


def test_eos_window_mask_hides_codec_eos():
    """``eos_window_masked=True`` masks codec EOS regardless of the step.

    This is the turn-end drain path: duplex meta ``turn_end`` pins
    ``state["turn_end_drain"]`` (tts preprocess), the K-step loop forwards it
    as ``eos_window_masked``, and the sampler must hide EOS so the chunk can
    drain its remaining cadence frames instead of ending early.
    """
    from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import (
        make_device_state,
        prepare_codec_logits,
    )

    logits = torch.full((1, _NUM_AUDIO_TOKENS), 1.0)
    logits[0, _EOS_ID] = 10.0
    device_state = make_device_state(torch.zeros(0, dtype=torch.int32), step=5, max_tokens=100, finished=False)
    kwargs = dict(
        state=device_state,
        min_tokens=torch.tensor([0]),
        temperature=torch.tensor([0.8]),
        repetition_penalty=torch.tensor([1.0]),
        eos_token_id=_EOS_ID,
        top_p=1.0,
        top_k=0,
    )
    # step >= min_tokens: EOS is eligible and keeps its dominant logit.
    unmasked = prepare_codec_logits(logits.clone(), eos_window_masked=False, **kwargs)
    assert unmasked[0, _EOS_ID] != float("-inf")
    # Drain window: EOS is forced out even though the step allows it.
    masked = prepare_codec_logits(logits.clone(), eos_window_masked=True, **kwargs)
    assert masked[0, _EOS_ID] == float("-inf")


_STOP_ID = 6561  # in-vocabulary for the codec head, not the codec EOS


def _real_boundary_talker(temperature: float):
    """A talker on the real (non-stub) greedy or stochastic boundary."""
    model = _make_talker(k_step_frames=8, scripted_samples=[])
    model._codec_temperature = temperature
    model._codec_repetition_penalty = 1.05
    model.head_code = nn.ModuleList([nn.Linear(8, _NUM_AUDIO_TOKENS, bias=False)])
    if temperature == 0.0:
        real_greedy = type(model)._sample_audio_code_greedy
        model._sample_audio_code_greedy = real_greedy.__get__(model, type(model))
    else:
        model._codec_top_k = 0
        model._codec_top_p = 1.0
        model._codec_seed = 42
        real_sample = type(model)._sample_audio_code
        model._sample_audio_code = real_sample.__get__(model, type(model))
    return model


def _cuda_prepare_stub():
    states = {
        "a": {"step": 2, "finished": False},
        "b": {"step": 4, "finished": False},
    }
    model = SimpleNamespace(
        head_code=[SimpleNamespace(weight=torch.empty((_NUM_AUDIO_TOKENS, 1)))],
        _request_audio_states=states,
        _request_codec_history={"a": [11], "b": [22]},
        _codec_min_tokens=0,
        _codec_max_tokens=100,
        _codec_temperature=0.0,
        _codec_repetition_penalty=1.0,
        _codec_top_k=0,
        _codec_top_p=1.0,
        _codec_seed=42,
        _codec_eos_id=_EOS_ID,
        _codec_fused_prelude=False,
        _codec_fused_tail=False,
        _merge_request_codec_params=lambda *args, **kwargs: None,
        _request_generator=lambda request_id, device: None,
    )
    hidden = torch.zeros(2, 8)

    def prepare(order=("a", "b")):
        return MiniCPMO45OmniTTSForConditionalGeneration.prepare_cuda_kstep(
            model,
            hidden,
            1,
            model_intermediate_buffer=[{"request_id": request_id} for request_id in order],
            request_token_spans=[(index, index + 1) for index in range(len(order))],
        )

    return model, states, prepare


def test_cuda_kstep_feedback_updates_the_latest_committed_code():
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
        _apply_cuda_kstep_host_frames,
    )

    state = {"step": 1, "last_code": 11}
    model = SimpleNamespace(
        _request_audio_states={"a": state},
        _request_codec_history={"a": [11]},
    )
    frames = [[[22, 1, 0]], [[_EOS_ID, 0, 1]], [[33, 0, 1]]]
    _apply_cuda_kstep_host_frames(model, frames, 3, [state], ["a"], [None], [None], [None])
    assert model._request_codec_history["a"] == [11, 22]
    assert state == {"step": 3, "last_code": 22, "finished": True}


@pytest.mark.parametrize("confirm_frames", [25, 103])
def test_kstep_streaming_recompute_embeds_confirmed_frames(confirm_frames):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
        _apply_cuda_kstep_host_frames,
    )

    model = _make_talker(k_step_frames=8, scripted_samples=[])
    model.emb_code = nn.ModuleList([nn.Embedding(_NUM_AUDIO_TOKENS, 4)])
    with torch.no_grad():
        model.emb_code[0].weight.copy_(
            torch.arange(_NUM_AUDIO_TOKENS * 4, dtype=torch.float32).reshape(_NUM_AUDIO_TOKENS, 4)
        )
    previous_condition = torch.ones(2, 4)
    current_condition = torch.full((2, 4), 2.0)
    model._request_condition_states = {
        "r1": {"condition_seq": 0, "condition": previous_condition, "base_recent_codes": ()}
    }
    state = {"step": 0, "codes": torch.empty(0, dtype=torch.long)}
    model._request_audio_states["r1"] = state
    confirmed = [500 + frame for frame in range(confirm_frames)]
    _apply_cuda_kstep_host_frames(
        model, [[[code, 1, 0]] for code in confirmed], confirm_frames, [state], ["r1"], [None], [None], [None]
    )
    assert model._request_codec_history["r1"] == confirmed
    full_embeds = model._build_streaming_recompute_embeddings(
        current_condition,
        request_id="r1",
        info_dict={"ids": {"streaming_prompt_previous_codes": [0] * confirm_frames}},
        meta={"streaming_condition_seq": 1, "streaming_prompt_recompute": True},
    )
    assert torch.equal(
        full_embeds,
        torch.cat([previous_condition, model.emb_code[0](torch.tensor(confirmed)), current_condition], dim=0),
    )


@pytest.mark.parametrize("count, error", [(25, "missing confirmed codec frames"), (105, "too many codec ids")])
def test_kstep_recompute_rejects_invalid_slice(count, error):
    model = _make_talker(k_step_frames=8, scripted_samples=[])
    model._request_condition_states = {"r1": {"condition_seq": 0, "condition": torch.ones(2, 4)}}
    with pytest.raises(ValueError, match=error):
        model._build_streaming_recompute_embeddings(
            torch.ones(2, 4),
            request_id="r1",
            info_dict={"ids": {"streaming_prompt_previous_codes": [0] * count}},
            meta={"streaming_condition_seq": 1, "streaming_prompt_recompute": True},
        )


@pytest.mark.parametrize("boundary", [None, "floor", "no_audio", "turn_end", "finished", "disabled"])
def test_native_kstep_requires_guaranteed_frames_and_preserves_condition(boundary):
    model, states, _ = _cuda_prepare_stub()
    model.config = SimpleNamespace(duplex_talker_nonterminal_graph=boundary != "disabled")
    state = states["a"]
    state.update(min_tokens=3 if boundary == "floor" else 8, max_tokens=3 if boundary == "no_audio" else 9)
    state["finished"] = boundary == "finished"
    state["codes"] = torch.tensor([9, 10, 11])
    info = {
        "native_duplex": True,
        "request_id": "a",
        "duplex": {"epoch": 5, "turn_id": 3},
        "meta": {
            "streaming_condition_seq": 2,
            "native_duplex_segment_text": "语音",
            "turn_end": boundary == "turn_end",
        },
    }
    hidden = torch.zeros(1, 8)
    workspace = MiniCPMO45OmniTTSForConditionalGeneration.prepare_cuda_kstep(
        model, hidden, 2, model_intermediate_buffer=[info], request_token_spans=[(0, 1)]
    )
    if boundary:
        assert workspace is None
        return
    # Confirmed request history contains only 11; retain the preceding condition as well.
    assert workspace.history[0][workspace.history[0] >= 0].tolist() == [9, 10, 11]
    for frame, code in enumerate((13, 14)):
        workspace.advance(torch.tensor([code]), frame, _EOS_ID)
    output = MiniCPMO45OmniTTSForConditionalGeneration.commit_cuda_kstep(model, hidden)
    data = output.multimodal_outputs
    assert data["codes"]["audio"][0].flatten().tolist() == [13, 14]
    meta = data["meta"]
    assert meta["codec_frame_valid"][0].tolist() == [True, True]
    assert [
        meta[k][0].item() for k in ("native_duplex", "duplex_epoch", "duplex_turn_id", "streaming_condition_seq")
    ] == [True, 5, 3, 2]
    assert bytes(meta["llm_output_text_utf8"][0].tolist()).decode() == "语音"
    assert not meta["turn_end"][0].item()
    assert state["codes"].tolist() == [9, 10, 11, 13, 14]
    assert model._request_codec_history["a"] == [11, 13, 14]


def test_native_kstep_condition_ceiling_crops_each_history_before_fallback():
    model, states, _ = _cuda_prepare_stub()
    model.config = SimpleNamespace(duplex_talker_nonterminal_graph=True)
    infos = []
    for request_id, ceiling, initial in [("a", 5, [9, 10, 11]), ("b", 10, [21, 22])]:
        states[request_id].update(min_tokens=ceiling, max_tokens=ceiling, codes=torch.tensor(initial))
        infos.append({"native_duplex": True, "request_id": request_id, "duplex": {"epoch": 0, "turn_id": 1}})
    hidden = torch.zeros(2, 8)
    workspace = MiniCPMO45OmniTTSForConditionalGeneration.prepare_cuda_kstep(
        model, hidden, 4, model_intermediate_buffer=infos, request_token_spans=[(0, 1), (1, 2)]
    )
    for frame in range(4):
        workspace.advance(torch.tensor([30 + frame, 40 + frame]), frame, _EOS_ID)
    output = MiniCPMO45OmniTTSForConditionalGeneration.commit_cuda_kstep(model, hidden)
    meta = output.multimodal_outputs["meta"]
    assert [row.tolist() for row in meta["codec_frame_valid"]] == [[True, True, False, False], [True] * 4]
    assert [row.item() for row in meta["finished"]] == [True, False]
    audio_codes = infos[0]["audio_codes"]
    assert isinstance(audio_codes, dict)
    assert audio_codes["current"].tolist() == [30, 31]
    assert states["a"]["codes"].tolist() == [9, 10, 11, 30, 31]
    assert states["b"]["codes"].tolist() == [21, 22, 40, 41, 42, 43]
    assert model._request_codec_history["a"] == [11, 30, 31]
    assert states["a"]["step"] == 5 and states["b"]["step"] == 8


def test_cuda_kstep_bank_migrates_rows_without_host_refresh(monkeypatch):
    model, states, prepare = _cuda_prepare_stub()
    workspace = prepare()
    pointers = workspace.storage_key()
    bank = model._cuda_kstep_request_bank
    bank.scatter(workspace, model._cuda_kstep_bank_indices)
    refreshes = []
    gather = bank.gather

    def tracked_gather(workspace, slots, refresh):
        refreshes.extend(refresh)
        return gather(workspace, slots, refresh)

    monkeypatch.setattr(bank, "gather", tracked_gather)
    assert prepare(("b", "a")) is workspace
    assert workspace.steps.tolist() == [4, 2]
    assert workspace.last_tokens.tolist() == [22, 11]
    assert workspace.storage_key() == pointers
    assert not refreshes
    # An eager step invalidates the device mirror even with an unchanged id.
    states["a"]["step"] = 3
    prepare()
    assert [row[0] for row in refreshes] == [bank.entries["a"].slot]
    assert workspace.steps.tolist() == [3, 4]
    refreshes.clear()
    # Replacing the state object is a new request lifetime.
    states["b"] = dict(states["b"])
    prepare()
    assert [row[0] for row in refreshes] == [bank.entries["b"].slot]


def test_cuda_kstep_parameters_reuse_staging_and_refresh_changes(monkeypatch):
    model, states, prepare = _cuda_prepare_stub()
    workspace = prepare()
    pointers = {key: value.data_ptr() for key, value in model._cuda_kstep_host_staging.items()}
    states["a"]["codec_temperature"] = 0.0
    states["a"]["codec_top_k"] = 7
    prepare()
    assert workspace.top_k.tolist() == [7, 0]
    states["a"]["codec_stop_token_ids"] = [3, 9]
    prepare()
    assert workspace.stop_mask[0].nonzero().flatten().tolist() == [3, 9]
    assert not workspace.stop_mask[1].any()
    states["a"]["codec_stop_token_ids"] = [7]
    prepare(("b", "a"))
    assert not workspace.stop_mask[0].any()
    assert workspace.stop_mask[1].nonzero().flatten().tolist() == [7]
    assert pointers == {key: value.data_ptr() for key, value in model._cuda_kstep_host_staging.items()}


def test_cuda_kstep_cleanup_drops_request_bank_and_rng_binding():
    model, _, prepare = _cuda_prepare_stub()
    prepare()
    bank = model._cuda_kstep_request_bank
    released = bank.entries["a"].slot
    model._deferred_cleanup_ids = {"a"}
    model._cuda_kstep_rng_bindings = {(1, 0): ("a", 1, 2, 3), (1, 1): ("b", 4, 5, 6)}
    MiniCPMO45OmniTTSForConditionalGeneration._flush_deferred_cleanup(model)
    assert set(bank.entries) == {"b"}
    assert set(model._cuda_kstep_rng_bindings) == {(1, 1)}
    model._request_audio_states["c"] = {"step": 9, "finished": False}
    model._request_codec_history["c"] = [99]
    workspace = prepare(("c", "b"))
    assert bank.entries["c"].slot == released
    assert workspace.steps.tolist() == [9, 4]
    assert workspace.last_tokens.tolist() == [99, 22]


def _bias_head_to(model, token_id: int):
    """Make the head's argmax land exactly on ``token_id``."""
    with torch.no_grad():
        model.head_code[0].weight.zero_()
        model.head_code[0].weight[token_id] = 1.0


def test_frame_loop_repetition_stop_surfaces_as_stop_row():
    """Repetition detection must surface as a stop row in the detecting step.

    Review follow-up (PR #9733): ``_codec_repetition_detected`` runs in
    ``flush_kstep_pending``, which now runs before the stop rows freeze into
    ``batch_stop_logits``. The detecting step rewrites its own row from
    continue to stop, so the stop slot wins the batch stop logits lookup in
    the same step -- previously the rewrite waited for a next step that a
    duplex turn-boundary request may never get scheduled, and the scheduler
    never learned the request ended (it ran on to ``max_tokens``).
    """
    model = _make_talker(k_step_frames=8, scripted_samples=[42] * 16)
    state = {
        "step": 0,
        "codes": torch.tensor([10, 11]),
        "codec_full_ids": [10, 11],
        "codec_repetition_detection": SimpleNamespace(min_pattern_size=1, max_pattern_size=1, min_count=2),
    }
    model._request_audio_states["r1"] = state
    hidden = torch.randn(1, 8)

    warming = _frame_call(model, hidden)
    # One sample is not a repetition yet; the frame is a normal continue row.
    assert state["finished"] is False
    assert warming.multimodal_outputs["codes"]["audio"][0].reshape(-1).tolist() == [42]
    assert int(model.batch_stop_logits[0].argmax()) == 0

    detecting = _frame_call(model, hidden)
    # The flush that notices the repeating tail rewrites this step's row, so
    # the detecting frame still carries audio *and* its stop row is a stop.
    assert state["finished"] is True
    assert detecting.multimodal_outputs["codes"]["audio"][0].reshape(-1).tolist() == [42]
    logits = model.batch_stop_logits
    assert logits is not None and logits.shape[0] >= 1
    assert int(logits[0].argmax()) == 1

    stopping = _frame_call(model, hidden)
    # The finished early-exit packs the row as a stop row and emits no
    # further audio.
    assert stopping.multimodal_outputs["codes"]["audio"][0].numel() == 0
    assert int(model.batch_stop_logits[0].argmax()) == 1


def test_mid_block_stop_keeps_late_frames_as_stop_rows():
    """A stop mid-block keeps every later frame in the block a stop row.

    Review follow-up (PR #9733): in an 8-frame block a repetition stop on
    frame 3 leaves frames 4-8 on the finished early-exit. Each of those
    frames must still pack its own row as a stop -- no audio delta, the stop
    slot winning the batch logits, and the terminal flag high on every frame
    the finished request still occupies.
    """
    model = _make_talker(k_step_frames=8, scripted_samples=[42] * 16)
    state = {
        "step": 0,
        "codes": torch.tensor([10, 11]),
        "codec_full_ids": [10, 11],
        "codec_repetition_detection": SimpleNamespace(min_pattern_size=1, max_pattern_size=1, min_count=2),
    }
    model._request_audio_states["r1"] = state
    hidden = torch.randn(1, 8)

    frames: list = []
    deltas: list[int] = []
    stops: list[int] = []
    for _ in range(8):
        out = _frame_call(model, hidden)
        frames.append(out)
        audio = out.multimodal_outputs["codes"]["audio"][0]
        deltas.append(audio.numel())
        logits = model.batch_stop_logits
        stops.append(int(logits[0].argmax()) if logits is not None and logits.shape[0] else -1)

    # Frame 1 warms the window: one sample is not yet a repetition.
    assert deltas[0] == 1 and stops[0] == 0
    # Frame 2 detects the repeating tail: audio and stop in the same step.
    assert deltas[1] == 1 and stops[1] == 1
    # Frames 3-8 run the finished early-exit: silent rows, stop id, and the
    # merged terminal flag high every time.
    assert deltas[2:] == [0] * 6
    assert stops[2:] == [1] * 6
    assert all(bool(out.multimodal_outputs["meta"]["finished"][0]) for out in frames[2:])
    assert state["finished"] is True


def test_terminal_kstep_tail_preserves_stop_rows_without_emitting_audio():
    model = _make_talker(k_step_frames=8, scripted_samples=[])
    model._host_sample_empty_delta = torch.empty((0, 1), dtype=torch.long)
    model._request_audio_states["finished"] = {"finished": True}
    model._request_audio_states["running"] = {"finished": False}
    hidden = torch.zeros((16, 8))
    finished = {"req_id": "finished"}
    running = {"req_id": "running"}

    assert model.terminal_kstep_tail(hidden, [finished, running]) is None
    assert model.terminal_kstep_tail(hidden, [{**finished, "native_duplex": True}]) is None

    tail = model.terminal_kstep_tail(hidden, [finished])
    assert tail is not None
    out, stops = tail
    assert out.text_hidden_states is hidden
    assert out.multimodal_outputs["codes"]["audio"][0].shape == (0, 1)
    assert out.multimodal_outputs["meta"]["codec_frame_valid"][0].numel() == 0
    assert bool(out.multimodal_outputs["meta"]["finished"][0])
    assert stops.argmax(dim=1).tolist() == [1]


def test_stop_id_finishes_request_through_device_state_greedy():
    """A codec stop id finishes the request via the device state alone.

    Review follow-up (PR #7929): make_omni_output used to recompute the
    eos/stop-id/limit transition host-side while codec_sample_result ran the
    same transition on the device. The device state is now the single source,
    so a stop-id frame finishes the request and drops out of the audio stream
    without the host ever recomputing the stop set.
    """
    model = _real_boundary_talker(0.0)
    state = {
        "step": 0,
        "max_tokens": 4032,
        "codes": torch.tensor([10, 11]),
        "codec_stop_token_ids": [_STOP_ID],
    }
    model._request_audio_states["r1"] = state
    _bias_head_to(model, _STOP_ID)

    out = _frame_call(model, torch.ones(1, 8))

    assert state["finished"] is True
    # The stop frame itself must not join the emitted audio stream.
    assert out.multimodal_outputs["codes"]["audio"][0].numel() == 0
    # K-step bookkeeping: a terminating frame records no confirmed codec id.
    assert "last_code" not in state
    assert model._request_codec_history.get("r1", []) == []
    # The device state is what decided this.
    assert bool(model._request_codec_device_states["r1"].finished.item()) is True


def test_normal_frame_then_stop_id_frame_device_routing():
    """A normal frame emits and records; the following stop frame terminates."""
    model = _real_boundary_talker(0.0)
    state = {
        "step": 0,
        "max_tokens": 4032,
        "codes": torch.tensor([10, 11]),
        "codec_stop_token_ids": [_STOP_ID],
    }
    model._request_audio_states["r1"] = state
    _bias_head_to(model, 42)
    out0 = _frame_call(model, torch.ones(1, 8))
    assert state["last_code"] == 42
    assert state["finished"] is False
    assert out0.multimodal_outputs["codes"]["audio"][0].reshape(-1).tolist() == [42]

    _bias_head_to(model, _STOP_ID)
    out1 = _frame_call(model, torch.ones(1, 8))
    assert state["finished"] is True
    assert out1.multimodal_outputs["codes"]["audio"][0].numel() == 0
    # Only confirmed frames reach the history: the stop frame does not.
    assert model._request_codec_history["r1"] == [42]


def test_stop_id_finishes_request_stochastic_path():
    """The stochastic boundary routes stop ids through the same device state."""
    model = _real_boundary_talker(0.8)
    state = {
        "step": 0,
        "max_tokens": 4032,
        "codes": torch.tensor([10, 11]),
        "codec_stop_token_ids": [_STOP_ID],
    }
    model._request_audio_states["r1"] = state
    _bias_head_to(model, _STOP_ID)

    _frame_call(model, torch.ones(1, 8))

    assert state["finished"] is True
    assert bool(model._request_codec_device_states["r1"].finished.item()) is True


def test_ignore_eos_does_not_ignore_stop_ids():
    """``ignore_eos`` blanks the EOS id, not the request's stop ids.

    The engine treats the two independently (a sampled stop id finishes the
    request even when ``ignore_eos`` is set), and the device-side transition
    keeps that split: only the EOS comparison is blanked.
    """
    model = _real_boundary_talker(0.0)
    state = {
        "step": 0,
        "max_tokens": 4032,
        "codes": torch.tensor([10, 11]),
        "codec_stop_token_ids": [_STOP_ID],
        "codec_ignore_eos": True,
    }
    model._request_audio_states["r1"] = state
    _bias_head_to(model, _STOP_ID)

    _frame_call(model, torch.ones(1, 8))

    assert state["finished"] is True
    assert bool(model._request_codec_device_states["r1"].finished.item()) is True


_SPEECH = 42
_SILENT = _SILENT_CODEC_IDS[0]
_QUIET = next(code for code in _QUIET_CODEC_IDS if code not in _SILENT_CODEC_IDS)


def _single_frame_eos(drain: int, previous: list[int], current: list[int]) -> tuple[bool, bool]:
    """Replay MRv2 single-frame output and return its (forced, masked) EOS flags.

    Retained codes belong to the prompt's conditioning prefix; only this
    condition's decode frames advance the silent and quiet run counters.
    """
    from tests.model_executor.models.minicpmo_4_5.test_minicpmo_talker_output import _batch, _req_states, _talker

    talker = _talker()
    prefix = [0] * 4 + previous
    prompt_len = len(prefix)
    states = _req_states({0: prompt_len}, token_ids={0: prefix + current})
    info: dict[str, object] = {"audio_state": {"finished": False, "recent_codes": previous}}
    if drain != _DRAIN_NONE:
        info.update(
            native_duplex=True,
            duplex={"epoch": 0, "turn_id": 0},
            meta={"turn_end": True, "turn_text_ends_sentence": drain == _DRAIN_UNTIL_SILENT},
        )
    for step in range(len(current) + 1):
        batch, _ = _batch(
            [
                dict(
                    slot=0,
                    prompt_len=prompt_len,
                    computed=prompt_len + step - 1 if step else 0,
                    span=[current[step - 1]] if step else prefix,
                    prefill=step == 0,
                )
            ]
        )
        talker.make_omni_output_mrv2(
            torch.ones(batch.input_ids.numel(), 2),
            input_batch=batch,
            req_states=states,
            model_intermediate_buffer=[info],
        )
    forced = talker.take_mrv2_forced_eos(batch, states, 1).item()
    masked = talker._mrv2_masked_eos
    return forced, masked is not None and masked[0].item()


def _kstep_eos(drain: int, previous: list[int], current: list[int], temperature: float) -> tuple[bool, bool]:
    """(forced, masked) codec EOS on one K-step frame whose head strongly prefers EOS."""
    model = _real_boundary_talker(temperature)
    with torch.no_grad():
        model.head_code[0].weight.zero_()
        model.head_code[0].weight[_EOS_ID] = 10.0
    history = previous + current
    model._request_audio_states["r1"] = {
        "step": len(current),
        "max_tokens": 104,
        "min_tokens": 0,
        "codes": torch.tensor(history[-16:], dtype=torch.long),
        "turn_end_drain": drain,
    }
    if history:
        model._request_codec_history["r1"] = list(history)
    out = _frame_call(model, torch.ones(1, 8))
    state = model._request_audio_states["r1"]
    sampled = "r1" in getattr(model, "_request_codec_device_states", {})
    if not state["finished"]:
        # EOS was the head's choice, so any other sample means it was masked.
        assert out.multimodal_outputs["codes"]["audio"][0].numel() == 1
    assert bool(out.multimodal_outputs["meta"]["finished"][0]) is state["finished"]
    # Under K-step the stop row is what the scheduler acts on.
    assert model.take_batch_stop_logits()[0].argmax().item() == int(state["finished"])
    return state["finished"] and not sampled, not state["finished"]


_QUIET_RUN = _TURN_END_QUIET_STOP_FRAMES * [_QUIET]
# (previous condition, this condition, expected (forced, masked) per drain kind).
# Frames 8/16/24/32 start K=8 steps.
_DRAIN_CASES = [
    pytest.param(
        [],
        [],
        {_DRAIN_NONE: (False, False), _DRAIN_BOUNDARY_MASK: (False, False), _DRAIN_UNTIL_SILENT: (False, True)},
        id="start",
    ),
    pytest.param(
        [],
        [_SPEECH] * 24,
        {_DRAIN_NONE: (False, False), _DRAIN_BOUNDARY_MASK: (False, False), _DRAIN_UNTIL_SILENT: (False, True)},
        id="speech-24",
    ),
    pytest.param(
        [],
        [_SPEECH] * 25,
        {_DRAIN_NONE: (False, False), _DRAIN_BOUNDARY_MASK: (False, True), _DRAIN_UNTIL_SILENT: (False, True)},
        id="speech-25",
    ),
    pytest.param(
        [],
        [_SPEECH] * 15 + [_SILENT],
        {_DRAIN_NONE: (False, False), _DRAIN_BOUNDARY_MASK: (False, False), _DRAIN_UNTIL_SILENT: (False, True)},
        id="one-silent",
    ),
    pytest.param(
        [],
        [_SPEECH] * 15 + [_SILENT] * 2,
        {_DRAIN_NONE: (False, False), _DRAIN_BOUNDARY_MASK: (False, False), _DRAIN_UNTIL_SILENT: (False, False)},
        id="silent-pair-across-step-16",
    ),
    pytest.param(
        [],
        [_SPEECH] * 26 + [_SILENT] * 2,
        {_DRAIN_NONE: (False, False), _DRAIN_BOUNDARY_MASK: (False, True), _DRAIN_UNTIL_SILENT: (False, False)},
        id="silent-pair-in-cadence-window",
    ),
    pytest.param(
        [],
        [_SPEECH] * 20 + _QUIET_RUN[:-1],
        {_DRAIN_NONE: (False, False), _DRAIN_BOUNDARY_MASK: (False, True), _DRAIN_UNTIL_SILENT: (False, True)},
        id="quiet-7",
    ),
    pytest.param(
        [],
        [_SPEECH] * 20 + _QUIET_RUN,
        {_DRAIN_NONE: (False, False), _DRAIN_BOUNDARY_MASK: (False, True), _DRAIN_UNTIL_SILENT: (True, False)},
        id="quiet-8",
    ),
    pytest.param(
        [],
        [_SPEECH] * 20 + [_QUIET, _SILENT] * (_TURN_END_QUIET_STOP_FRAMES // 2),
        {_DRAIN_NONE: (False, False), _DRAIN_BOUNDARY_MASK: (False, True), _DRAIN_UNTIL_SILENT: (True, False)},
        id="quiet-silent-mix-8",
    ),
    pytest.param(
        [],
        [_SPEECH] * 24 + _QUIET_RUN,
        {_DRAIN_NONE: (False, False), _DRAIN_BOUNDARY_MASK: (False, False), _DRAIN_UNTIL_SILENT: (True, False)},
        id="quiet-8-at-step-start",
    ),
    # Codes retained from the previous condition do not count toward either run.
    pytest.param(
        [_SILENT] * 7,
        [_SILENT],
        {_DRAIN_NONE: (False, False), _DRAIN_BOUNDARY_MASK: (False, False), _DRAIN_UNTIL_SILENT: (False, True)},
        id="retained-silence",
    ),
    pytest.param(
        _QUIET_RUN,
        [],
        {_DRAIN_NONE: (False, False), _DRAIN_BOUNDARY_MASK: (False, False), _DRAIN_UNTIL_SILENT: (False, True)},
        id="retained-quiet-run",
    ),
]


@pytest.mark.parametrize("temperature", [0.0, 0.8], ids=["greedy", "stochastic"])
@pytest.mark.parametrize(
    "drain", [_DRAIN_NONE, _DRAIN_BOUNDARY_MASK, _DRAIN_UNTIL_SILENT], ids=["none", "boundary-mask", "until-silent"]
)
@pytest.mark.parametrize("previous,current,expected", _DRAIN_CASES)
def test_kstep_turn_end_drain_matches_single_frame(drain, previous, current, expected, temperature):
    single = _single_frame_eos(drain, previous, current)
    assert single == expected[drain]
    assert _kstep_eos(drain, previous, current, temperature) == single


def test_kstep_drain_until_silent_across_steps():
    """Step by step, as the multi-frame loop runs: the closing stop lands in the same step.

    The quiet run only completes when the closing silent code commits in
    ``flush_kstep_pending``; the flush re-checks the drain condition with that
    frame confirmed and rewrites the closing frame's stop row in the same
    step, so the request finishes without waiting for a next frame (which a
    duplex turn boundary may never schedule).
    """
    # The silent pair straddles the step boundary at frame 16, the closing
    # silence fills the fourth step, and the stop lands on its closing frame.
    k = 8
    script = [_SPEECH] * 15 + [_SILENT] * 2 + [_SPEECH] * 7 + [_SILENT] * _TURN_END_QUIET_STOP_FRAMES
    model = _make_talker(k_step_frames=k, scripted_samples=[])
    queue = iter(script)
    masked = []

    def _greedy(_hidden, codes, _request_id, step, _min_tokens, max_tokens, eos_window_masked=False, *, logits=None):
        masked.append(eos_window_masked)
        device_state = make_device_state(codes, step=step, max_tokens=max_tokens, finished=False)
        return codec_sample_result(device_state, torch.tensor(next(queue), dtype=torch.long), eos_token_id=_EOS_ID)

    model._sample_audio_code_greedy = _greedy
    state = {"step": 0, "max_tokens": 104, "min_tokens": 0, "turn_end_drain": _DRAIN_UNTIL_SILENT}
    model._request_audio_states["r1"] = state
    hidden = torch.randn(1, 8)
    full_steps = len(script) // k
    for step_index in range(full_steps + 1):
        frames, frame_stops = [], []
        for _ in range(k):
            frames.append(_frame_call(model, hidden))
            frame_stops.append(model.take_batch_stop_logits())
        merged = model.merge_frame_outputs(frames, frame_stops)
        stops = model.take_batch_stop_logits().argmax(dim=-1).tolist()
        codes = merged.multimodal_outputs["codes"]["audio"][0].reshape(-1).tolist()
        finished = bool(merged.multimodal_outputs["meta"]["finished"][0])
        if step_index < full_steps - 1:
            assert codes == script[step_index * k : (step_index + 1) * k], step_index
            assert stops == [0] * k, step_index
            assert not finished, step_index
        elif step_index == full_steps - 1:
            # The closing frame's flush confirms the eighth quiet code and
            # flips that frame's stop row: audio still emits, and the request
            # finishes in this same step.
            assert codes == script[step_index * k : (step_index + 1) * k], step_index
            assert stops == [0] * (k - 1) + [1], step_index
            assert finished, step_index
        else:
            # The finished early-exit emits no further audio.
            assert codes == []
            assert stops == [1] * k
            assert finished
    assert state["finished"] is True
    assert model._request_codec_history["r1"] == script
    assert len(masked) == len(script)
    # Each sampled frame saw the single-frame path's EOS mask, and the
    # single-frame path forces EOS on the same frame.
    for frame, flag in enumerate(masked):
        assert _single_frame_eos(_DRAIN_UNTIL_SILENT, [], script[:frame]) == (False, flag), frame
    assert _single_frame_eos(_DRAIN_UNTIL_SILENT, [], script) == (True, False)
    # EOS was open only right after the silent pair and during the closing silence.
    assert [frame for frame, flag in enumerate(masked) if not flag] == [17, 26, 27, 28, 29, 30, 31]


@pytest.mark.parametrize("length", [0, 1, 15, 16])
def test_kstep_commits_variable_length_history(length):
    model = _make_talker(k_step_frames=8, scripted_samples=[42])
    state = {"codes": torch.arange(length), "step": length}
    model._request_audio_states["r1"] = state
    _frame_call(model, torch.randn(1, 8))
    assert state["codes"].tolist() == list(range(length))[-15:] + [42]
    assert model._request_codec_history["r1"] == [42]
    assert not model._kstep_pending_packed


@pytest.mark.parametrize("replaced", [False, True])
def test_kstep_flush_discards_stale_request(replaced):
    model = _make_talker(k_step_frames=8, scripted_samples=[])
    old_state = {"codes": torch.empty(0, dtype=torch.long)}
    model._request_audio_states["r1"] = {} if replaced else old_state
    model._deferred_cleanup_ids = set() if replaced else {"r1"}
    model._kstep_pending_packed = [
        _KStepPendingRow(
            packed=torch.tensor([42, 0, 1]),
            request_id="r1",
            state=old_state,
            info=None,
            deltas=None,
            delta_slot=0,
            stop_rows=None,
            terminal_flags=None,
            stop_slot=0,
            row_stop=None,
            flag_true=None,
        )
    ]
    model.flush_kstep_pending()
    assert model._request_codec_history == {}
    assert "last_code" not in old_state


def test_kstep_eos_does_not_consume_later_frame_rng():
    model = _make_talker(k_step_frames=8, scripted_samples=[_EOS_ID])
    hidden = torch.randn(1, 8)
    for _ in range(8):
        output = _frame_call(model, hidden)
        assert output.multimodal_outputs["codes"]["audio"][0].numel() == 0
    assert model._request_audio_states["r1"]["finished"]
    assert model._request_audio_states["r1"]["step"] == 1


_TALKER_LOGGER = talker_multiframe.__name__


def test_kstep_log_reasons_are_deduped_by_reason_set(caplog, monkeypatch):
    """Each distinct log reason is emitted once; a repeat is suppressed.

    The dedupe has to be by *reason set*, not by "whatever the last reason
    was": the fold reasons alternate at concurrency, and one decline reason
    carries the step's own row count, so a single-slot guard either logs on
    every alternation or never suppresses at all. Both shapes regressed once,
    so this pins the behaviour. The module-level sets are reset so test order
    cannot change the outcome.
    """
    monkeypatch.setattr(talker_multiframe, "_LOGGED_BLOCKS", set())
    monkeypatch.setattr(talker_multiframe, "_LOGGED_FOLDS", set())
    from vllm_omni.platforms.npu.worker import talker_narrow_replay

    monkeypatch.setattr(talker_narrow_replay, "_LOGGED_NARROW_BLOCKS", set())

    stopped_mid_step = "a request stopped mid-step, short of its drafts; no drafts this step"
    mixed_batch = "a batch mixed drafted and undrafted requests; no drafts this step"
    never_engaged = "request token spans are not uniform"

    with (
        caplog.at_level(logging.INFO, logger=_TALKER_LOGGER),
        caplog.at_level(logging.INFO, logger=talker_narrow_replay.__name__),
    ):
        talker_multiframe._log_fold_once(stopped_mid_step)
        talker_multiframe._log_fold_once(mixed_batch)
        talker_multiframe._log_fold_once(stopped_mid_step)
        folds = [r.getMessage() for r in caplog.records if "folded this step" in r.getMessage()]

        caplog.clear()
        talker_multiframe._log_block_once(never_engaged)
        talker_multiframe._log_block_once(never_engaged)
        blocks = [r.getMessage() for r in caplog.records if "not engaged" in r.getMessage()]

        caplog.clear()
        talker_narrow_replay._decline("no one-query graph captured for 3 rows")
        talker_narrow_replay._decline("no one-query graph captured for 5 rows")
        talker_narrow_replay._decline("no one-query graph captured for 3 rows")
        declines = [r.getMessage() for r in caplog.records if "one-query Talker replay" in r.getMessage()]

    assert folds == [
        "[minicpmo] multi-frame Talker decode folded this step: " + stopped_mid_step,
        "[minicpmo] multi-frame Talker decode folded this step: " + mixed_batch,
    ]
    assert blocks == ["[minicpmo] multi-frame Talker decode not engaged: " + never_engaged]
    assert declines == [
        "[minicpmo] one-query Talker replay not engaged: no one-query graph captured for 3 rows",
        "[minicpmo] one-query Talker replay not engaged: no one-query graph captured for 5 rows",
    ]


@pytest.mark.parametrize("graph_first", [False, True])
def test_kstep_mixed_outputs_preserve_codec_validity(graph_first):
    """Eager frames and graph padding must share one full-payload row mask."""
    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
        _OmniConnectorPayloadTransportMixin,
    )
    from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import _extract_codec_delta

    model = _make_talker(k_step_frames=8, scripted_samples=[42])
    model._request_audio_states["r1"] = {"step": 0}
    eager = _frame_call(model, torch.zeros(1, 8)).multimodal_outputs
    eager_payload = {"codes.audio": eager["codes"]["audio"][0]}
    if "codec_frame_valid" in eager["meta"]:
        eager_payload["meta.codec_frame_valid"] = eager["meta"]["codec_frame_valid"][0]
    # CUDA commit retains all eight rows, including padding after EOS.
    graph_payload = {
        "codes.audio": torch.tensor([[70], [71], [0], [0], [0], [0], [0], [0]]),
        "meta.codec_frame_valid": torch.tensor([True, True, False, False, False, False, False, False]),
    }
    transport = _OmniConnectorPayloadTransportMixin()
    transport._pending_full_payload_send = {}
    transport._full_payload_replace_keys_cached = frozenset()
    outputs = [graph_payload, eager_payload] if graph_first else [eager_payload, graph_payload]
    for output in outputs:
        transport.accumulate_full_payload_output("r1", output, None)
    full, _ = transport._materialize_full_payload_entry(transport._pending_full_payload_send["r1"])
    assert _extract_codec_delta(full, "r1") == ([70, 71, 42] if graph_first else [42, 70, 71])


@pytest.mark.parametrize("samples", [[42, 43, _EOS_ID], [_EOS_ID]])
def test_kstep_merged_frames_preserve_codec_validity(samples):
    """Validity follows codec rows, including empty frames after a stop."""
    model = _make_talker(k_step_frames=8, scripted_samples=samples)
    model._request_audio_states["r1"] = {"step": 0}
    frames, stops = [], []
    for _ in range(8):
        frames.append(_frame_call(model, torch.zeros(1, 8)))
        stops.append(model.take_batch_stop_logits())
    merged = model.merge_frame_outputs(frames, stops).multimodal_outputs
    audio = merged["codes"]["audio"][0].reshape(-1)
    valid = merged["meta"]["codec_frame_valid"][0]
    assert valid.dtype == torch.bool
    assert valid.tolist() == [True] * (len(samples) - 1)
    assert audio[valid].tolist() == samples[:-1]
