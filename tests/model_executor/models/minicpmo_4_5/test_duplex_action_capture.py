# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Action capture from the MiniCPM-o 4.5 duplex stage-0 sampler.

The parity test recomputes every recorded log-probability independently in
float32 (raw-softmax Bernoulli for stage 1, forbidden-masked logits at the
row's temperature for stage 2) and must match within tolerance on all sampled
tokens and on the raw draw of every forced emission; a second test pins that
truncation and the repetition penalty steer the draw but not the record.
Taxonomy, seeded replay, cap-without-draw, the two mask-pinned classes, the
listen early return, same-step publication, the generator device, the per-unit
capture seq and the unit counter stamp are pinned beside it; two forced
draws in one scope keep their own provenance, the early-return marker stays on
its own action beside both listen rewrites, and a BF16 boundary hit records
the fp32 probability without touching the draw.
"""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.model_executor.models.minicpmo_4_5.test_native_duplex_sampling import (
    CHUNK_EOS,
    LISTEN,
    TOKEN_IDS,
    TTS_PAD,
    _setup,
)
from vllm_omni.engine.duplex.session.action_ledger import SessionActionLedger
from vllm_omni.model_executor.duplex_action_capture import capture_seed
from vllm_omni.model_executor.duplex_sampling import DuplexSamplingRow
from vllm_omni.model_executor.models.minicpmo_4_5 import minicpmo_4_5_omni
from vllm_omni.protocol.duplex.action_records import decode_unit_payload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

Model = minicpmo_4_5_omni.MiniCPMO45OmniForConditionalGeneration
TTS_BOS = TOKEN_IDS["tts_bos_token_id"]
CAP_REASONS = ("chunk_token_cap", "chunk_char_cap", "request_token_cap")
MISS_FLOOR = 1e-7


def _capture_row(
    row: int, *, seq: int | None = None, epoch: int = 0, payload: dict[str, object] | None = None
) -> DuplexSamplingRow:
    """A capture-on row as ``DuplexSamplingHelper.rows`` builds it from the request envelope."""
    return DuplexSamplingRow(
        row_idx=row,
        request_id=f"req-{row}",
        session_id="sess-capture",
        seq=100 + row if seq is None else seq,
        payload=payload,
        max_tokens=None,
        epoch=epoch,
        action_capture={"enabled": True, "seed": 11, "response_index": 0},
    )


def _enable_capture(model, *, seed: int | None = 11, response_index: int = 0, payloads=None) -> None:
    """Begin the capture step on the fixture's rows exactly as ``prepare_duplex_sampling`` would."""
    envelope = {"enabled": True, "seed": seed, "response_index": response_index}
    rows = tuple(
        replace(_capture_row(row), action_capture=envelope, payload=None if payloads is None else payloads.get(row))
        for row in range(6)
    )
    model._minicpmo45_capture_step = model._action_capture().begin_step(rows, device=torch.device("cpu"))


def _published(model) -> dict[str, Any]:
    """The payloads stashed for this step, as ``MiniCPMO45DuplexSampler.sample_step`` publishes them.

    Capture rows force the synchronous path, so the payloads are complete the
    moment the sampler returns.
    """
    entries = model._action_capture_producer.take_step()
    assert isinstance(entries, dict) and entries, "no capture payloads published"
    return dict(entries)


def _stage2_reference_logprob(logits_row: torch.Tensor, temperature: float, token: int) -> float:
    """Independent recompute in float32: ``log_softmax(forbidden-masked logits / T)[token]``."""
    masked = logits_row.clone()
    masked[TTS_PAD] = float("-inf")
    masked[CHUNK_EOS] = float("-inf")
    return float(torch.log_softmax(masked.float() / temperature, dim=-1)[token])


def _joint(logits_row: torch.Tensor, temperature: float, token: int) -> float:
    """The two-stage joint: the boundary miss plus the stage-2 measure; a greedy row's argmax takes temperature 1."""
    p0 = float(torch.softmax(logits_row, dim=-1)[CHUNK_EOS])
    stage_temperature = 1.0 if temperature <= 0 else temperature
    return math.log(max(1.0 - p0, MISS_FLOOR)) + _stage2_reference_logprob(logits_row, stage_temperature, token)


@pytest.mark.parametrize("seed", range(3))
def test_capture_logprobs_match_independent_recomputation(seed: int) -> None:
    model, states, md, steps = _setup(seed)
    _enable_capture(model)
    out = model._sample_minicpmo45_native_duplex_stage0(steps[0].clone(), md, duplex_rows=list(range(6)))
    tokens = out.sampled_token_ids.squeeze(-1).tolist()
    entries = _published(model)

    row_params = list(zip(md.temperature.tolist(), md.top_k.tolist(), md.top_p.tolist(), strict=True))
    for row in range(6):
        payload = decode_unit_payload(entries[f"req-{row}"])
        token = tokens[row]
        assert payload["token_ids"] == [token]
        assert payload["session_id"] == "sess-capture"
        assert payload["seq"] == 100 + row
        assert payload["effective_seed"] is not None
        kind, reason = payload["action_kinds"][0], payload["reason_codes"][0] or None
        logprob = payload["logprobs"][0]
        extension = payload["model"]["minicpmo_duplex"]
        temperature = float(row_params[row][0])
        p0 = float(torch.softmax(steps[0][row], dim=-1)[CHUNK_EOS])
        assert "sampled_token" not in extension
        if reason in CAP_REASONS:
            # A budget cap resolved before any draw: forced, no logprob.
            assert kind == "forced" and logprob is None
            continue
        if row == 1:
            # Sampled listen rewritten to tts_bos mid-turn: forced emission of
            # the policy's own draw, recorded as that draw.
            assert kind == "forced" and reason == "mid_turn_listen_rewrite"
            assert payload["model_actions"] == [{"minicpmo_duplex": {"sampled_token": LISTEN}}]
            token = LISTEN
        else:
            assert kind == "sampled", (row, kind, reason)
            assert "model_actions" not in payload
        assert extension["repetition_penalty"] == 1.05
        if token == CHUNK_EOS:
            # Boundary hit: the exact Bernoulli parameter on the raw softmax.
            assert math.isclose(logprob, math.log(p0), rel_tol=1e-4, abs_tol=1e-5)
            continue
        assert math.isclose(logprob, _joint(steps[0][row], temperature, token), rel_tol=1e-3, abs_tol=1e-4), (
            row,
            logprob,
        )


def test_capture_logprobs_ignore_truncation_and_repetition_penalty() -> None:
    """Top-k/top-p and the repetition history steer the draw, not the recorded measure."""
    runs = []
    for top_k, top_p, history in (
        (None, None, {}),
        (3, 0.5, {}),
        (0, 1.0, {}),
        # The drawn tokens themselves in the penalty window.
        (None, None, {0: [23, 22, 21], 4: [22, 21, 20]}),
    ):
        model, states, md, steps = _setup(0)
        _enable_capture(model)
        if top_k is not None:
            md.top_k, md.top_p = torch.full((6,), top_k), torch.full((6,), top_p)
        for row, tokens in history.items():
            states[row].generated_tokens = list(tokens)
        out = model._sample_minicpmo45_native_duplex_stage0(steps[0].clone(), md, duplex_rows=list(range(6)))
        runs.append(
            (
                out.sampled_token_ids.squeeze(-1).tolist(),
                {k: decode_unit_payload(v) for k, v in _published(model).items()},
            )
        )
    tokens, baseline = runs[0]
    drawn = [row for row in range(6) if baseline[f"req-{row}"]["logprobs"][0] is not None]
    assert drawn, "no row recorded a draw"
    for varied_tokens, entries in runs[1:]:
        assert varied_tokens == tokens, "a varied input changed the draw; the record comparison needs the same token"
        for row in drawn:
            record, reference = entries[f"req-{row}"]["logprobs"][0], baseline[f"req-{row}"]["logprobs"][0]
            assert math.isclose(record, reference, abs_tol=1e-6), (row, record, reference)


def test_capture_records_the_effective_sampling_params() -> None:
    model, states, md, steps = _setup(0)
    _enable_capture(model)
    model._sample_minicpmo45_native_duplex_stage0(steps[0].clone(), md, duplex_rows=list(range(6)))
    payload = decode_unit_payload(_published(model)["req-0"])
    assert payload["streams"] == [
        {"name": "boundary", "stage": 0, "modality": "audio"},
        {"name": "content", "stage": 0, "modality": "audio"},
    ]
    assert payload["sampling_params"] == pytest.approx({"temperature": 0.8, "top_k": 10, "top_p": 0.9})
    assert payload["response_index"] == 0 and payload["stage_id"] == 0 and payload["unit_index"] == 0
    assert payload["stream_names"] == ["content"]


def test_capture_off_publishes_nothing_and_computes_no_probabilities(monkeypatch) -> None:
    """With capture off no payload is stashed, ``masked_log_softmax`` never runs and the boundary hit stays the entry."""
    hits: list[dict[str, Any]] = []
    original_hits = Model._minicpmo45_duplex_boundary_hits
    original_probs = Model._duplex_boundary_chunk_eos_probs
    softmaxes: list[int] = []

    def counting_hits(self, *args, **kwargs):
        hits.append(kwargs)
        return original_hits(self, *args, **kwargs)

    def counting_probs(*args):
        softmaxes.append(1)
        return original_probs(*args)

    monkeypatch.setattr(Model, "_minicpmo45_duplex_boundary_hits", counting_hits)
    monkeypatch.setattr(Model, "_duplex_boundary_chunk_eos_probs", staticmethod(counting_probs))

    def forbidden(*args, **kwargs):
        raise AssertionError("the capture measure ran with capture off")

    monkeypatch.setattr(minicpmo_4_5_omni, "masked_log_softmax", forbidden)
    counts = {}
    for all_greedy in (False, True):
        model, _, md, steps = _setup(1, all_greedy=all_greedy)
        rows = tuple(replace(_capture_row(row), action_capture=None) for row in range(6))
        model.prepare_duplex_sampling(steps[0].clone(), md, rows)
        assert model._minicpmo45_capture_step.rows == {} and model._minicpmo45_capture_step.generators == {}
        out = model._sample_minicpmo45_native_duplex_stage0(steps[0].clone(), md, duplex_rows=list(range(6)))
        assert out is not None and len(out.sampled_token_ids) == 6
        assert model._action_capture_producer.take_step() == {}
        model._commit_minicpmo45_duplex_pending_samples()
        counts[all_greedy] = (len(hits), len(softmaxes))
    assert all("probs_out" not in kwargs for kwargs in hits), "the capture side channel was requested with capture off"
    # Every boundary decision went through the capture-off entry: the sampled
    # path's Bernoulli computes its one parameter, the greedy decision none.
    assert counts[False][0] >= 1 and counts[False][1] == counts[False][0]
    assert counts[True] == (counts[False][0] + 1, counts[False][1])


def test_seeded_capture_replays_identical_tokens_and_logprobs() -> None:
    runs = []
    for _ in range(2):
        model, states, md, steps = _setup(2)
        _enable_capture(model, seed=99, response_index=3)
        out = model._sample_minicpmo45_native_duplex_stage0(steps[0].clone(), md, duplex_rows=list(range(6)))
        runs.append(
            (
                out.sampled_token_ids.squeeze(-1).tolist(),
                {k: decode_unit_payload(v) for k, v in _published(model).items()},
            )
        )
    assert runs[0][0] == runs[1][0]
    assert {k: p["logprobs"] for k, p in runs[0][1].items()} == {k: p["logprobs"] for k, p in runs[1][1].items()}
    # The derived effective seed is recorded and differs per response index.
    seeds = {p["effective_seed"] for p in runs[0][1].values()}
    assert len(seeds) == 1
    assert all(p["response_index"] == 3 for p in runs[0][1].values())
    model2, _, md2, steps2 = _setup(2)
    _enable_capture(model2, seed=99, response_index=4)
    model2._sample_minicpmo45_native_duplex_stage0(steps2[0].clone(), md2, duplex_rows=list(range(6)))
    entries2 = {k: decode_unit_payload(v) for k, v in _published(model2).items()}
    assert next(iter(seeds)) != next(iter({p["effective_seed"] for p in entries2.values()}))


def test_terminator_reemit_records_no_draw() -> None:
    model, states, md, steps = _setup(3)
    _enable_capture(model)
    # Row 0's last accepted token is a chunk terminator: the lookahead re-emits it
    # without consuming RNG, under the terminator's unit (the next has not opened).
    states[0].audio_chunk_idx = 2
    md.output_token_ids[0].append(CHUNK_EOS)
    out = model._sample_minicpmo45_native_duplex_stage0(steps[0].clone(), md, duplex_rows=list(range(6)))
    assert out.sampled_token_ids.squeeze(-1).tolist()[0] == CHUNK_EOS
    payload = decode_unit_payload(_published(model)["req-0"])
    assert payload["action_kinds"] == ["reemit"]
    assert payload["reason_codes"] == ["terminator_reemit"]
    assert payload["logprobs"] == [None]
    assert payload["terminators"] == [{"token_id": CHUNK_EOS, "kind": "chunk_eos"}]
    assert payload["unit_index"] == 2 and payload["stream_names"] == ["boundary"]


def test_capture_rows_force_the_synchronous_path() -> None:
    """Records arrive per unit at unit time.

    The deferred step commits host state one sampling step later, so a
    deferred capture payload would ride the next unit's delivery and the
    response-terminal unit's record would seal into the wrong scope (or
    surface as a missing payload). Capture rows therefore never defer, even
    with per-row generators installed.
    """
    model, states, md, steps = _setup(4)
    _enable_capture(model, seed=7, response_index=1)
    out = model._sample_minicpmo45_native_duplex_stage0(steps[0].clone(), md, duplex_rows=list(range(6)))
    assert getattr(model, "_minicpmo45_duplex_pending_samples", None) is None
    tokens = out.sampled_token_ids.squeeze(-1).tolist()
    entries = {k: decode_unit_payload(v) for k, v in _published(model).items()}
    # Same-step publication: every capture row's payload is already stashed.
    assert set(entries) == {f"req-{row}" for row in range(6)}
    for request_id, payload in entries.items():
        if payload["action_kinds"][0] == "sampled":
            assert payload["logprobs"][0] is not None and math.isfinite(payload["logprobs"][0])
        else:
            assert payload["reason_codes"][0]
        assert payload["response_index"] == 1
    assert tokens


def test_capture_unit_index_is_the_session_unit_counter() -> None:
    """``unit_index`` is the row's session unit counter, which the ledger folds a unit's steps by.

    The stamp holds across a unit's decode steps and changes only when the session opens its
    next unit, while the capture ``seq`` advances with every step. A row without a session
    state stamps 0.
    """
    model, states, md, steps = _setup(0)
    for row, state in states.items():
        state.audio_chunk_idx = row
    del states[5]
    _enable_capture(model)

    def sample(logits: torch.Tensor) -> dict[str, dict[str, Any]]:
        model._sample_minicpmo45_native_duplex_stage0(logits.clone(), md, duplex_rows=list(range(6)))
        return {k: decode_unit_payload(v) for k, v in _published(model).items()}

    first = sample(steps[0])
    assert [first[f"req-{row}"]["unit_index"] for row in range(6)] == [0, 1, 2, 3, 4, 0]
    model._minicpmo45_duplex_state_for_row = lambda row: (
        SimpleNamespace(audio_chunk_idx=9) if row == 0 else states.get(row)
    )
    second = sample(steps[1])
    assert [second[f"req-{row}"]["unit_index"] for row in range(6)] == [9, 1, 2, 3, 4, 0]
    assert second["req-0"]["seq"] > first["req-0"]["seq"]


_DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
]


@pytest.mark.parametrize("device", _DEVICES)
def test_capture_generators_live_on_the_logits_device(device: str) -> None:
    """The boundary and stage-2 draws run on the logits device with these generators."""
    model, _, _, _ = _setup(0)
    logits = torch.empty(0, device=device)
    step = model._action_capture().begin_step(tuple(_capture_row(row) for row in range(6)), device=logits.device)
    assert set(step.generators) == set(range(6))
    assert all(generator.device == logits.device for generator in step.generators.values())
    # Reusing the derived generator of a (session, epoch, response) keeps its device.
    again = model._action_capture().begin_step(tuple(_capture_row(row) for row in range(6)), device=logits.device)
    assert all(again.generators[row] is step.generators[row] for row in range(6))


def test_capture_seq_advances_per_unit_within_a_session_epoch() -> None:
    """The envelope seq is frozen at request creation; the capture seq is not.

    Every unit of one (session, epoch) repeats the frozen envelope seq, and the
    ledger rejects the second (``seq N is not after N`` per scope). The capture
    seq seeds at the envelope seq (the ledger joins a unit to its input
    annotation by it), advances per stashed unit, lifts to a later request's
    envelope seq when that outran the counter, and restarts with a new epoch:
    ledger scopes never span epochs.
    """
    model, _, md, steps = _setup(0)
    rows = (_capture_row(0, seq=7), *(replace(_capture_row(row), action_capture=None) for row in range(1, 6)))
    seqs = []
    for logits in steps:
        model.prepare_duplex_sampling(logits, md, rows)
        model._sample_minicpmo45_native_duplex_stage0(logits.clone(), md, duplex_rows=list(range(6)))
        seqs.append(decode_unit_payload(_published(model)["req-0"])["seq"])
    assert model._minicpmo45_capture_step.rows[0].envelope_seq == 7
    assert seqs[0] == 7
    assert seqs[1] == seqs[0] + 1

    def sample_req0(epoch: int, seq: int | None) -> int:
        step = tuple(replace(rows[row], epoch=epoch, seq=seq) if row == 0 else rows[row] for row in range(6))
        model.prepare_duplex_sampling(steps[0], md, step)
        model._sample_minicpmo45_native_duplex_stage0(steps[0].clone(), md, duplex_rows=list(range(6)))
        return decode_unit_payload(_published(model)["req-0"])["seq"]

    assert sample_req0(epoch=0, seq=7) == seqs[1] + 1  # same request: the counter resumes
    assert sample_req0(epoch=0, seq=20) == 20  # a later request whose envelope seq outran the counter
    assert sample_req0(epoch=0, seq=7) == 21  # ... and the counter stays above it
    assert sample_req0(epoch=1, seq=3) == 3  # a new epoch restarts at its own envelope seq


def test_finished_session_frees_its_capture_state() -> None:
    model, _, _, _ = _setup(0)
    model.model = SimpleNamespace()
    producer = model._action_capture()
    first = producer.begin_step(
        (_capture_row(0, seq=4), replace(_capture_row(1, seq=9), session_id="sid-b")), device=torch.device("cpu")
    )
    producer.next_seq("sess-capture", 0, 4)
    producer.next_seq("sid-b", 0, 9)
    model._minicpmo45_duplex_request_sessions = {"req-a": "sess-capture"}
    model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(sessions={"sess-capture": object(), "sid-b": object()})
    model.on_requests_finished({"req-a"})
    assert producer.next_seq("sess-capture", 0, 4) == 4  # the ended session's counter is gone
    assert producer.next_seq("sid-b", 0, 9) == 10  # a live session keeps its own
    again = producer.begin_step(
        (_capture_row(0, seq=4), replace(_capture_row(1, seq=9), session_id="sid-b")), device=torch.device("cpu")
    )
    assert again.generators[0] is not first.generators[0] and again.generators[1] is first.generators[1]
    # The state still resolves after the forget: the re-derived seed is the same derivation.
    assert again.rows[0].effective_seed == first.rows[0].effective_seed


@pytest.mark.parametrize("source", ["payload", "turn_ended"])
def test_capture_records_force_listen_as_forced_without_logprob(source: str) -> None:
    """A row the force-listen policy masked to p(listen)=1 is an override, not a decision.

    Both forcing classes pin the same way: the payload's ``force_listen`` flag
    (VAD speech) and the turn-ended latch on a silent unit. Sampled as-is, the
    pinned distribution yields ``sampled`` with logprob exactly 0 (log 1):
    indistinguishable from the policy choosing to listen. The record is
    ``forced``/``force_listen`` with the protocol's no-draw logprob slot. Only
    the record changes: the draws still run, so the generator advances as
    before (the trainer's replay mirrors that sequence) and the other rows'
    records are those of the same step without the mask.
    """
    forced = {0, 4}  # a sampled row and a greedy one: the mask, not the argmax, decides
    records: dict[bool, tuple[list[int], dict[str, dict[str, Any]]]] = {}
    pinned_rows: dict[bool, dict[int, str]] = {}
    for pinned in (False, True):
        model, _, md, steps = _setup(0)
        if source == "turn_ended":
            # The latch forces a silent unit to listen; pending speech releases it.
            model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(
                sessions={"sess-capture": SimpleNamespace(current_turn_ended=True, pending_speech_context=not pinned)}
            )
            payload: dict[str, object] | None = {"is_speech": False}
        else:
            payload = {"force_listen": pinned}
        rows = tuple(_capture_row(row, payload=payload if row in forced else None) for row in range(6))
        model._minicpmo45_duplex_payload_for_row = lambda row, rows=rows: rows[row].payload
        logits = steps[0].clone()
        model.prepare_duplex_sampling(logits, md, rows)
        pinned_rows[pinned] = dict(getattr(model, "_minicpmo45_duplex_pinned_rows", {}))
        step = model._minicpmo45_capture_step
        before = {row: gen.get_state().clone() for row, gen in step.generators.items()}
        out = model._sample_minicpmo45_native_duplex_stage0(logits, md, duplex_rows=list(range(6)))
        records[pinned] = (
            out.sampled_token_ids.squeeze(-1).tolist(),
            {k: decode_unit_payload(v) for k, v in _published(model).items()},
        )
        if pinned:
            assert all(
                not torch.equal(step.generators[row].get_state(), before[row])
                for row in forced
                if row in step.generators
            )

    tokens, entries = records[True]
    baseline_tokens, baseline = records[False]
    for row in forced:
        record = entries[f"req-{row}"]
        assert tokens[row] == LISTEN
        assert record["token_ids"] == [LISTEN]
        assert record["action_kinds"] == ["forced"]
        assert record["reason_codes"] == ["force_listen"]
        assert record["logprobs"] == [None]
        assert record["model"]["minicpmo_duplex"] == {"repetition_penalty": 1.05}
        assert record["terminators"] == [{"token_id": LISTEN, "kind": "listen"}]
        assert record["stream_names"] == ["boundary"]
    for row in set(range(6)) - forced:
        assert tokens[row] == baseline_tokens[row]
        assert entries[f"req-{row}"] == baseline[f"req-{row}"]
    # The mask is per step: a step without it pins nothing.
    assert pinned_rows == {False: {}, True: {row: "force_listen" for row in forced}}


def test_capture_records_interrupt_reply_frame_as_forced_without_logprob() -> None:
    """The post-interruption text framing pins the row to tts_bos exactly as force-listen pins listen.

    Sampled as-is, the pinned distribution yields ``sampled`` at logprob 0. The
    record is ``forced``/``interrupt_reply_frame`` with no draw; the draw still
    runs, and the other rows record as the same step without the pin.
    """
    pinned = {0, 4}
    records = {}
    for interrupted in (False, True):
        model, _, md, steps = _setup(0, turns_open=False)
        model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(
            sessions={"sess-capture": SimpleNamespace(interrupted_turn=interrupted, current_turn_ended=False)}
        )
        rows = tuple(_capture_row(row, payload={"type": "text"} if row in pinned else None) for row in range(6))
        model._minicpmo45_duplex_payload_for_row = lambda row, rows=rows: rows[row].payload
        logits = steps[0].clone()
        model.prepare_duplex_sampling(logits, md, rows)
        step = model._minicpmo45_capture_step
        before = {row: gen.get_state().clone() for row, gen in step.generators.items()}
        out = model._sample_minicpmo45_native_duplex_stage0(logits, md, duplex_rows=list(range(6)))
        records[interrupted] = (
            dict(getattr(model, "_minicpmo45_duplex_pinned_rows", {})),
            out.sampled_token_ids.squeeze(-1).tolist(),
            {k: decode_unit_payload(v) for k, v in _published(model).items()},
            all(not torch.equal(step.generators[row].get_state(), before[row]) for row in pinned),
        )
    assert records[False][0] == {}
    assert records[True][0] == {row: "interrupt_reply_frame" for row in pinned}
    _, tokens, entries, advanced = records[True]
    baseline_tokens, baseline = records[False][1], records[False][2]
    assert advanced, "the pinned rows' draws still run"
    for row in pinned:
        record = entries[f"req-{row}"]
        assert tokens[row] == TTS_BOS and record["token_ids"] == [TTS_BOS]
        assert record["action_kinds"] == ["forced"] and record["reason_codes"] == ["interrupt_reply_frame"]
        assert record["logprobs"] == [None]
        assert record["model"]["minicpmo_duplex"] == {"repetition_penalty": 1.05}
        assert record["terminators"] == [] and record["stream_names"] == ["content"]
    for row in set(range(6)) - pinned:
        assert tokens[row] == baseline_tokens[row]
        assert entries[f"req-{row}"] == baseline[f"req-{row}"]


def test_capture_records_listen_top_k_early_as_forced_with_the_raw_draw() -> None:
    """The listen early return replaces the policy's draw with listen and rewinds its uniform.

    The record is ``forced``/``listen_top_k_early``: the action's ``model_actions`` entry carries
    the replaced draw as ``sampled_token`` with the rewind marker ``listen_top_k_early``, and
    ``logprob`` is its two-stage joint (never the forced listen's), with the listen knobs in the
    scope's model extension. The greedy row's draw is its argmax, so its replaced token is known.
    """
    knobs: dict[int, dict[str, Any]] = {0: {"listen_prob_scale": 1.5, "listen_top_k": 2}, 4: {"listen_top_k": 2}}
    model, _, md, steps = _setup(0, max_chars=10**6, turns_open=False, payloads=knobs)
    _enable_capture(model, payloads=knobs)
    logits = steps[0].clone()
    for row in knobs:  # listen ranks second unscaled, first after the 1.5 scale: within the bound either way
        logits[row, 17] = 10.0
        logits[row, LISTEN] = 8.0
    row_params = list(zip(md.temperature.tolist(), md.top_k.tolist(), md.top_p.tolist(), strict=True))
    out = model._sample_minicpmo45_native_duplex_stage0(logits, md, duplex_rows=list(range(6)))
    tokens = out.sampled_token_ids.squeeze(-1).tolist()
    entries = {k: decode_unit_payload(v) for k, v in _published(model).items()}
    for row in (0, 4):
        record = entries[f"req-{row}"]
        extension = record["model"]["minicpmo_duplex"]
        raw = record["model_actions"][0]["minicpmo_duplex"]["sampled_token"]
        assert tokens[row] == LISTEN and record["token_ids"] == [LISTEN]
        assert record["action_kinds"] == ["forced"] and record["reason_codes"] == ["listen_top_k_early"]
        assert record["model_actions"] == [{"minicpmo_duplex": {"sampled_token": raw, "listen_top_k_early": True}}]
        assert extension == {"repetition_penalty": 1.05, **knobs[row]}
        assert record["terminators"] == [{"token_id": LISTEN, "kind": "listen"}]
        assert math.isclose(
            record["logprobs"][0], _joint(logits[row], row_params[row][0], raw), rel_tol=1e-3, abs_tol=1e-4
        )
    # The greedy row's draw is its unscaled argmax, so its replaced token is known.
    assert entries["req-4"]["model_actions"][0]["minicpmo_duplex"]["sampled_token"] == 17
    for row in (1, 2, 3, 5):
        record = entries[f"req-{row}"]
        assert record["model"]["minicpmo_duplex"] == {"repetition_penalty": 1.05}
        assert "model_actions" not in record


def test_capture_early_listen_rewritten_to_tts_bos_records_the_rewrite() -> None:
    """Stacked overrides: the mid-turn rewrite owns the reason; the action's entry keeps the draw and the early return."""
    knobs = {"listen_top_k": 1}
    model, states, md, steps = _setup(0, max_chars=10**6, payloads={1: knobs})  # row 1's turn is open
    _enable_capture(model, payloads={1: knobs})
    logits = steps[0].clone()  # listen dominates row 1: rank 0, within 1
    temperature = float(md.temperature[1])
    model._sample_minicpmo45_native_duplex_stage0(logits, md, duplex_rows=list(range(6)))
    record = decode_unit_payload(_published(model)["req-1"])
    extension = record["model"]["minicpmo_duplex"]
    assert record["token_ids"] == [TTS_BOS]
    assert record["action_kinds"] == ["forced"] and record["reason_codes"] == ["mid_turn_listen_rewrite"]
    assert extension == {"repetition_penalty": 1.05, "listen_top_k": 1}
    raw = record["model_actions"][0]["minicpmo_duplex"]["sampled_token"]
    assert record["model_actions"] == [{"minicpmo_duplex": {"sampled_token": raw, "listen_top_k_early": True}}]
    assert math.isclose(record["logprobs"][0], _joint(logits[1], temperature, raw), rel_tol=1e-3, abs_tol=1e-4)
    assert record["terminators"] == [] and record["stream_names"] == ["content"]


def test_two_early_listens_in_one_scope_keep_their_own_sampled_token() -> None:
    """A scope's forced emissions each carry their own replaced draw through the ledger.

    The scope-level extension merges across the scope, so a per-scope ``sampled_token`` would pair
    every action with the last draw. The draw rides the per-action column instead: two units of one
    listening scope, each an early listen forced over a different draw (row 0 samples 18, greedy row 4
    takes 17; listen ranks second in both), drain with their own entry.
    """
    knobs = {0: {"listen_top_k": 2}, 4: {"listen_top_k": 2}}
    model, states, md, steps = _setup(0, max_chars=10**6, turns_open=False, payloads=knobs)
    _enable_capture(model, payloads=knobs)
    states[4].audio_chunk_idx = 1
    logits = steps[0].clone()
    logits[0, 18], logits[0, LISTEN], logits[0, 17] = 60.0, 11.0, 10.0
    logits[4, 17], logits[4, LISTEN] = 10.0, 8.0
    model._sample_minicpmo45_native_duplex_stage0(logits, md, duplex_rows=list(range(6)))
    entries = {k: decode_unit_payload(v) for k, v in _published(model).items()}
    ledger = SessionActionLedger(session_id="sess-capture")
    for row in (0, 4):
        ledger.ingest(entries[f"req-{row}"], epoch=0, turn_id=1, response_id=None, stage_id=0)
    ledger.seal_for_close()
    [record_set] = ledger.take_terminal_sets()
    assert record_set.response_id is None and record_set.num_units() == 2
    scope_extension = {"minicpmo_duplex": {"repetition_penalty": 1.05, "listen_top_k": 2}}
    assert record_set.model == scope_extension
    assert record_set.model_actions == (
        ({"minicpmo_duplex": {"sampled_token": 18, "listen_top_k_early": True}},),
        ({"minicpmo_duplex": {"sampled_token": 17, "listen_top_k_early": True}},),
    )
    first, second = (record.actions[0] for record in record_set.records())
    assert [record.model for record in record_set.records()] == [scope_extension] * 2
    for action, raw in ((first, 18), (second, 17)):
        assert action.action_kind == "forced" and action.reason == "listen_top_k_early" and action.token_id == LISTEN
        assert action.model == {"minicpmo_duplex": {"sampled_token": raw, "listen_top_k_early": True}}


def test_early_return_marker_stays_on_its_action_beside_every_listen_rewrite() -> None:
    """Both listen rewrites share the reason ``mid_turn_listen_rewrite``; the rewind marker rides the action, not the scope.

    One unit of one scope holds the three listen classes: row 1 draws listen in its open turn and is rewritten with no
    early return; row 0's early return (listen ranks second, within its ``listen_top_k`` of 2) is then rewritten too,
    so the rewrite owns the reason and both read ``mid_turn_listen_rewrite``; greedy row 4's early return stands in a
    closed turn as ``listen_top_k_early``. The scope extension carries the knobs and no marker; only the early rows'
    entries carry ``listen_top_k_early``.
    """
    knobs = {0: {"listen_top_k": 2}, 4: {"listen_top_k": 2}}
    model, states, md, steps = _setup(0, max_chars=10**6, payloads=knobs)
    states[0].current_turn_ended = False
    _enable_capture(model, payloads=knobs)
    logits = steps[0].clone()
    logits[0, 18], logits[0, LISTEN], logits[0, 17] = 60.0, 11.0, 10.0
    logits[4, 17], logits[4, LISTEN] = 10.0, 8.0
    out = model._sample_minicpmo45_native_duplex_stage0(logits, md, duplex_rows=list(range(6)))
    tokens = out.sampled_token_ids.squeeze(-1).tolist()
    assert [tokens[row] for row in (0, 1, 4)] == [TTS_BOS, TTS_BOS, LISTEN]
    entries = {k: decode_unit_payload(v) for k, v in _published(model).items()}
    ledger = SessionActionLedger(session_id="sess-capture")
    for row in (0, 1, 4):
        ledger.ingest(entries[f"req-{row}"], epoch=0, turn_id=1, response_id=None, stage_id=0)
    ledger.seal_for_close()
    [record_set] = ledger.take_terminal_sets()
    assert record_set.model == {"minicpmo_duplex": {"repetition_penalty": 1.05, "listen_top_k": 2}}
    assert record_set.unit_offsets == (0, 3)
    [record] = record_set.records()
    assert [action.reason for action in record.actions] == [
        "mid_turn_listen_rewrite",
        "mid_turn_listen_rewrite",
        "listen_top_k_early",
    ]
    assert [action.token_id for action in record.actions] == [TTS_BOS, TTS_BOS, LISTEN]
    assert [action.model for action in record.actions] == [
        {"minicpmo_duplex": {"sampled_token": 18, "listen_top_k_early": True}},
        {"minicpmo_duplex": {"sampled_token": LISTEN}},
        {"minicpmo_duplex": {"sampled_token": 17, "listen_top_k_early": True}},
    ]


def test_capture_boundary_logprob_is_fp32_on_bf16_logits_and_the_draw_is_unchanged() -> None:
    """BF16 logits with ``chunk_eos`` seven nats above the only other finite logit round ``p0`` to 1.0.

    The draw keeps that probability, so the hit is certain either way; the record carries the fp32
    ``log p0``, neither ``0.0`` nor outside the parity tolerance. With one generator seeded as the
    capture path derives it, capture off samples the same tokens.
    """
    logits = _setup(0)[3][0].to(torch.bfloat16)
    logits[3] = float("-inf")
    logits[3, CHUNK_EOS] = 0.0
    logits[3, 20] = -7.0
    tokens = {}
    entries: dict[str, Any] = {}
    for capture in (False, True):
        model, _, md, _ = _setup(0)
        if capture:
            _enable_capture(model)
        generator = torch.Generator().manual_seed(capture_seed(11, 0, 0))
        md.generators = dict.fromkeys(range(6), generator)
        out = model._sample_minicpmo45_native_duplex_stage0(logits.clone(), md, duplex_rows=list(range(6)))
        tokens[capture] = out.sampled_token_ids.squeeze(-1).tolist()
        if capture:
            entries = {k: decode_unit_payload(v) for k, v in _published(model).items()}
    assert tokens[False] == tokens[True] and tokens[True][3] == CHUNK_EOS
    record = entries["req-3"]
    assert record["action_kinds"] == ["sampled"] and record["token_ids"] == [CHUNK_EOS]
    reference = math.log(float(torch.softmax(logits[3].float(), dim=-1)[CHUNK_EOS]))
    assert reference == pytest.approx(-0.00091, abs=1e-5)
    assert record["logprobs"][0] != 0.0
    assert math.isclose(record["logprobs"][0], reference, rel_tol=1e-4, abs_tol=1e-5)
