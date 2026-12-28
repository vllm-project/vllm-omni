# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU suite driving the whole engine-side action-capture path.

The harness is the real session stack (manager, runner, model channel) hosted
on an existing concrete duplex plugin with the capture capability and stage
declared by the test subclass; only the stage port is fake and stage outputs
are scripted, exactly like the session-stats suite beside it. Nothing here
exercises a model sampler. Pinned: complete, ordered, schema-valid records
including forced kinds; a unit's per-step deliveries fold into one record;
each forced action drains with its own per-action provenance; capture off
stamps nothing; each scope's appends carry their own index and each set
derives its own seed, a unit in flight when its scope seals folding back into
that set, a response cancelled before its first payload still claiming that
payload; validation failure closes the session; retention
spills into the terminal cache so a multi-turn episode never overflows; the
terminating funnel owns the seal status; close mid-response returns the partial
set sealed; a client close waits (bounded) for submitted audio to reach the
ledger before it seals; the weight-sync fence counts a submit in flight,
refuses input while armed or dirty and forgets a closed session.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from tests.engine.duplex.test_minicpmo_window_plugin import _stub_tokenizer
from tests.engine.duplex.test_session_runner import (
    LISTEN_TOKEN_ID,
    SESSION_ID,
    Harness,
    append_audio,
    close_harness,
    find,
    listen_output,
    open_harness,
    types,
)
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.config import DuplexSessionState
from vllm_omni.engine.duplex.events import DuplexEvent
from vllm_omni.engine.duplex.messages import CloseDuplexSessionMessage, CollectActionRecordsMessage, DuplexSessionError
from vllm_omni.engine.duplex.session import runner as runner_module
from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
from vllm_omni.engine.duplex.session.runner import (
    GRACEFUL_CLOSE_FIRST_UNIT_TIMEOUT_S,
    GRACEFUL_CLOSE_FLUSH_TIMEOUT_S,
    capture_flush_status,
)
from vllm_omni.model_executor.duplex_action_capture import capture_seed
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin
from vllm_omni.protocol.duplex.action_records import (
    DuplexActionRecordSet,
    build_unit_payload,
    decode_unit_payload,
    encode_unit_payload,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class CapturePlugin(MiniCPMO45DuplexPlugin):
    """MiniCPM-o plugin with the capture capability declared for testing."""

    def capabilities(self, *, max_sessions: int):
        return replace(super().capabilities(max_sessions=max_sessions), supports_action_capture=True)

    def action_capture_stage_ids(self) -> frozenset[int]:
        return frozenset({0})


def _unit_payload(
    *,
    seq: int,
    session_id: str = SESSION_ID,
    epoch: int = 0,
    unit_index: int | None = None,
    token_ids: tuple[int, ...] = (11, LISTEN_TOKEN_ID),
    logprobs: tuple[float | None, ...] | None = None,
    kinds: tuple[str, ...] | None = None,
    reasons: tuple[str | None, ...] | None = None,
    seed: int | None = 7,
    response_index: int | None = None,
    model: dict | None = None,
    model_actions: tuple[dict | None, ...] | None = None,
) -> bytes:
    return encode_unit_payload(
        build_unit_payload(
            session_id=session_id,
            stage_id=0,
            unit_index=seq if unit_index is None else unit_index,
            seq=seq,
            epoch=epoch,
            token_ids=list(token_ids),
            logprobs=list(logprobs or (-0.5,) * len(token_ids)),
            action_kinds=list(kinds or ("sampled",) * len(token_ids)),
            reason_codes=list(reasons) if reasons is not None else None,
            streams=[{"name": "content", "stage": 0, "modality": "audio"}],
            sampling_params={"temperature": 0.7},
            effective_seed=seed,
            response_index=response_index,
            model={"rep_penalty": 1.05} if model is None else model,
            model_actions=model_actions,
        )
    )


def _stamped_scope(h: Harness, submission: int = -1) -> int:
    """The scope index the engine stamped on one submitted append's capture envelope."""
    duplex = h.port.submissions[submission].prompt["model_intermediate_buffer"]["duplex"]
    return duplex["action_capture"]["response_index"]


def _drawn_payload(
    h: Harness,
    *,
    seq: int,
    submission: int = -1,
    unit_index: int | None = None,
    token_ids: tuple[int, ...] = (11, LISTEN_TOKEN_ID),
) -> bytes:
    """A payload as the producer builds it: drawn under the envelope of the append that fed the unit."""
    envelope = h.port.submissions[submission].prompt["model_intermediate_buffer"]["duplex"]["action_capture"]
    scope = envelope["response_index"]
    return _unit_payload(
        seq=seq,
        unit_index=unit_index,
        token_ids=token_ids,
        seed=capture_seed(envelope["seed"], h.session.epoch, scope),
        response_index=scope,
    )


def _speak_output(request_id: str, *, token_id: int) -> SimpleNamespace:
    """A mid-response Stage0 unit that sampled one content token."""
    return SimpleNamespace(
        request_id=request_id,
        finished=False,
        outputs=[SimpleNamespace(text="", token_ids=[token_id], multimodal_output={})],
        multimodal_output={},
    )


def _turn_end_output(request_id: str) -> SimpleNamespace:
    """A finished Stage0 segment that ends the turn with no listen decision: the response ends."""
    return SimpleNamespace(
        request_id=request_id,
        finished=True,
        outputs=[SimpleNamespace(text="", token_ids=[11, 12], stop_reason=None, multimodal_output={})],
        multimodal_output={"turn_end": True},
    )


async def open_capture_harness(**kwargs: Any) -> Harness:
    from tests.engine.duplex.test_session_runner import _fake_encode_audio

    plugin = CapturePlugin(_fake_encode_audio)
    harness = await open_harness(plugin=plugin, action_capture=True, seed=7, **kwargs)  # type: ignore[arg-type]
    assert harness.session.capabilities.supports_action_capture is True
    assert harness.session.actions is not None
    return harness


async def drain_after_close(h: Harness) -> list[DuplexActionRecordSet]:
    """The post-close drain is the suite's only observation window."""
    await h.manager.shutdown()
    drained: list[DuplexActionRecordSet] = []
    while (set_ := h.manager.take_terminal_action_records(SESSION_ID)) is not None:
        drained.append(set_)
    return drained


async def settle_closed(h: Harness, *, timeout_s: float = 3.0) -> list[DuplexEvent]:
    """Wait for the terminal event, which follows runner removal and stage cleanup."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    start = len(h.events)
    while not any(event.is_terminal for event in h.events):
        remaining = deadline - loop.time()
        assert remaining > 0, f"Timed out waiting for session closure: {types(h.events)}"
        await h.settle(timeout_s=remaining)
    return h.events[start:]


async def open_response_scope_with_units(h: Harness) -> str:
    """Arrange one listening unit pre-bind plus a bound response scope with one unit."""
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(
        listen_output(request_id),
        stage_id=0,
        segment_finished=True,
        capture_payload=_unit_payload(seq=1),
    )
    response_id = h.session.begin_response(turn_id=h.session.turn_id)
    h.session.actions.ingest(
        _unit_payload(seq=2, token_ids=(12,)),
        epoch=h.session.epoch,
        turn_id=h.session.turn_id,
        response_id=response_id,
        stage_id=0,
        input_modality="audio",
    )
    return response_id


# --------------------------------------------------------------------------- #
# Capture off: nothing is stamped, nothing is ingested                       #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_capture_off_appends_no_envelope_and_drains_nothing_post_close() -> None:
    h = await open_harness()
    try:
        assert h.session.actions is None
        await h.run(append_audio())
        for submission in h.port.submissions:
            duplex = submission.prompt["model_intermediate_buffer"].get("duplex", {})
            assert "action_capture" not in duplex

        await h.manager.shutdown()
        assert h.manager.take_terminal_action_records(SESSION_ID) is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_capture_on_stamps_the_envelope_with_seed_and_listening_scope_index() -> None:
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        stamped = [
            sub.prompt["model_intermediate_buffer"]["duplex"].get("action_capture") for sub in h.port.submissions
        ]
        assert stamped
        for entry in stamped:
            assert entry == {"enabled": True, "seed": 7, "response_index": -1}
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_listening_append_after_a_response_carries_its_own_scope_and_seed() -> None:
    """Every scope's appends carry their own index, so every drained set derives its own seed.

    A listening append after a response ends in the same epoch must not reuse
    the response's index: the producer keys its generator on the envelope, and
    a record set replayed from a shared, advanced seed would not start at its
    own RNG position. The unit in flight at the bind folds back into the
    listening set it was drawn under.
    """
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        events = await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_drawn_payload(h, seq=1),
        )
        h.session.begin_response(turn_id=h.session.turn_id)
        events += await h.deliver_and_settle(
            _speak_output(request_id, token_id=20),
            stage_id=0,
            segment_finished=False,
            capture_payload=_drawn_payload(h, seq=2, submission=0, unit_index=2, token_ids=(20,)),
        )
        await h.run(append_audio())
        events += await h.deliver_and_settle(
            _speak_output(request_id, token_id=21),
            stage_id=0,
            segment_finished=False,
            capture_payload=_drawn_payload(h, seq=3, unit_index=3, token_ids=(21,)),
        )
        h.session.complete_model_turn(h.session.turn_id)
        h.session.end_response(commit_text=False)
        await h.run(append_audio())
        events += await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_drawn_payload(h, seq=4, unit_index=4),
        )
        assert "error" not in types(events), events
        assert [_stamped_scope(h, i) for i in range(len(h.port.submissions))] == [-1, 1, -2]
        sets = await drain_after_close(h)
        assert [(set_.response_id is None, set_.status, set_.token_ids, set_.effective_seed) for set_ in sets] == [
            (True, "truncated_close", (11, LISTEN_TOKEN_ID), capture_seed(7, 0, -2)),
            (False, "completed", (21,), capture_seed(7, 0, 1)),
            (True, "completed", (11, LISTEN_TOKEN_ID, 20), capture_seed(7, 0, -1)),
        ]
        assert len({set_.effective_seed for set_ in sets}) == 3
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_cancelled_response_unit_in_flight_folds_into_its_sealed_set() -> None:
    """The response unit drawn before a cancel lands after the cancel sealed its set.

    It belongs to the response it was drawn under, not to the listening scope
    the interruption control opens: recorded there, that scope would carry two
    generators and the next listening unit would contradict its seed.
    """
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        events = await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_drawn_payload(h, seq=1),
        )
        response_id = h.session.begin_response(turn_id=h.session.turn_id)
        await h.run(append_audio())
        events += await h.deliver_and_settle(
            _speak_output(request_id, token_id=20),
            stage_id=0,
            segment_finished=False,
            capture_payload=_drawn_payload(h, seq=2, unit_index=2, token_ids=(20,)),
        )
        events += await h.run(commands.CancelResponse(event_id="evt_cancel"))
        events += await h.deliver_and_settle(
            _speak_output(request_id, token_id=21),
            stage_id=0,
            segment_finished=False,
            capture_payload=_drawn_payload(h, seq=3, submission=1, unit_index=3, token_ids=(21,)),
        )
        events += await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_drawn_payload(h, seq=4, unit_index=4),
        )
        assert "error" not in types(events), events
        assert [_stamped_scope(h, i) for i in range(len(h.port.submissions))] == [-1, 1, -2]
        sets = await drain_after_close(h)
        assert [(set_.response_id, set_.status, set_.token_ids, set_.effective_seed) for set_ in sets] == [
            (None, "truncated_close", (11, LISTEN_TOKEN_ID), capture_seed(7, 0, -2)),
            (response_id, "truncated_cancel", (20, 21), capture_seed(7, 0, 1)),
            (None, "completed", (11, LISTEN_TOKEN_ID), capture_seed(7, 0, -1)),
        ]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_listen_payload_landing_after_a_bind_folds_into_its_sealed_listening_set() -> None:
    """A response bound between a listening append's submission and its payload.

    The cancel's control append opened the listening scope when it was submitted,
    so the next bind seals that scope with its index; the late payload folds back
    into it instead of seeding the response scope, and the response's own payload
    contradicts nothing.
    """
    h = await open_capture_harness()
    try:
        first_response = h.session.begin_response(turn_id=h.session.turn_id)
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        events = await h.deliver_and_settle(
            _speak_output(request_id, token_id=20),
            stage_id=0,
            segment_finished=False,
            capture_payload=_drawn_payload(h, seq=1, token_ids=(20,)),
        )
        events += await h.run(commands.CancelResponse(event_id="evt_cancel"))
        second_response = h.session.begin_response(turn_id=h.session.turn_id)
        await h.run(append_audio())
        events += await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_drawn_payload(h, seq=2, submission=1, unit_index=2),
        )
        events += await h.deliver_and_settle(
            _speak_output(request_id, token_id=21),
            stage_id=0,
            segment_finished=False,
            capture_payload=_drawn_payload(h, seq=3, submission=2, unit_index=3, token_ids=(21,)),
        )
        assert "error" not in types(events), events
        assert [_stamped_scope(h, i) for i in range(len(h.port.submissions))] == [1, -1, 2]
        sets = await drain_after_close(h)
        assert [(set_.response_id, set_.status, set_.token_ids, set_.effective_seed) for set_ in sets] == [
            (second_response, "truncated_close", (21,), capture_seed(7, 0, 2)),
            (None, "completed", (11, LISTEN_TOKEN_ID), capture_seed(7, 0, -1)),
            (first_response, "truncated_cancel", (20,), capture_seed(7, 0, 1)),
        ]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_cancel_before_the_first_response_payload_folds_that_payload_into_its_sealed_set() -> None:
    """A response cancelled after its append was submitted but before any payload landed.

    Its scope index is recorded at the bind, so the sealed empty set still claims
    the unit drawn under it. Opened as listening instead, that unit would seed
    the scope the cancel's control opened, and the next listening unit would
    contradict it.
    """
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        events = await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_drawn_payload(h, seq=1),
        )
        response_id = h.session.begin_response(turn_id=h.session.turn_id)
        await h.run(append_audio())
        events += await h.run(commands.CancelResponse(event_id="evt_cancel"))
        events += await h.deliver_and_settle(
            _speak_output(request_id, token_id=20),
            stage_id=0,
            segment_finished=False,
            capture_payload=_drawn_payload(h, seq=2, submission=1, unit_index=2, token_ids=(20,)),
        )
        events += await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_drawn_payload(h, seq=3, unit_index=3),
        )
        assert "error" not in types(events), events
        assert [_stamped_scope(h, i) for i in range(len(h.port.submissions))] == [-1, 1, -2]
        sets = await drain_after_close(h)
        assert [(set_.response_id, set_.status, set_.token_ids, set_.effective_seed) for set_ in sets] == [
            (None, "truncated_close", (11, LISTEN_TOKEN_ID), capture_seed(7, 0, -2)),
            (response_id, "truncated_cancel", (20,), capture_seed(7, 0, 1)),
            (None, "completed", (11, LISTEN_TOKEN_ID), capture_seed(7, 0, -1)),
        ]
        cancelled = next(set_ for set_ in sets if set_.response_id == response_id)
        assert cancelled.num_units() == 1
        assert cancelled.unit_offsets == (0, 1)
        assert cancelled.input_origins == ("client",)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_late_unit_of_a_spilled_scope_is_dropped_not_folded_into_the_next_response(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The cancel-before-first-payload case with one more seal in between.

    A text append binds its response at submission; the cancel ends that response
    before its first unit lands; the next text append's bind seals the cancel's
    listening scope and spills the cancelled response's empty set. The late unit
    then finds no retained set to fold into: it is dropped and counted, never
    recorded as the next response's first unit.
    """
    _stub_tokenizer(monkeypatch)
    h = await open_capture_harness()
    try:
        events = await h.run(commands.AppendText(text="First question."))
        first_response = h.session.active_response_id
        request_id = h.stage0_request_id()
        events += await h.run(commands.CancelResponse(event_id="evt_cancel"))
        events += await h.run(commands.AppendText(text="Second question."))
        second_response = h.session.active_response_id
        with caplog.at_level(logging.WARNING):
            events += await h.deliver_and_settle(
                _speak_output(request_id, token_id=20),
                stage_id=0,
                segment_finished=False,
                capture_payload=_drawn_payload(h, seq=1, submission=0, token_ids=(20,)),
            )
            events += await h.deliver_and_settle(
                listen_output(request_id),
                stage_id=0,
                segment_finished=True,
                capture_payload=_drawn_payload(h, seq=2, submission=1, unit_index=2),
            )
            events += await h.deliver_and_settle(
                _speak_output(request_id, token_id=21),
                stage_id=0,
                segment_finished=False,
                capture_payload=_drawn_payload(h, seq=3, submission=2, unit_index=3, token_ids=(21,)),
            )
        assert "error" not in types(events), events
        assert [_stamped_scope(h, i) for i in range(len(h.port.submissions))] == [1, -1, 2]
        assert h.session.actions.dropped_stragglers == 1
        dropped = [
            record.getMessage()
            for record in caplog.records
            if SESSION_ID in record.getMessage() and "action capture payload dropped" in record.getMessage()
        ]
        assert len(dropped) == 1, caplog.records
        sets = await drain_after_close(h)
        assert [(set_.response_id, set_.status, set_.token_ids, set_.effective_seed) for set_ in sets] == [
            (second_response, "truncated_close", (21,), capture_seed(7, 0, 2)),
            (None, "completed", (11, LISTEN_TOKEN_ID), capture_seed(7, 0, -1)),
            (first_response, "truncated_cancel", (), None),
        ]
        assert next(set_ for set_ in sets if set_.response_id == first_response).num_units() == 0
    finally:
        await close_harness(h)


# --------------------------------------------------------------------------- #
# Records flow end to end and collection is draining                         #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_records_reach_retrieval_with_forced_kinds_and_origin() -> None:
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        # Unit 1: a forced listen (silent unit turn ended) + a sampled token.
        await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            segment_token_ids=(11, LISTEN_TOKEN_ID),
            capture_payload=_unit_payload(
                seq=1,
                token_ids=(11, LISTEN_TOKEN_ID),
                logprobs=(-0.5, None),
                kinds=("sampled", "forced"),
                reasons=(None, "silent_unit_turn_ended"),
            ),
        )
        sets = await drain_after_close(h)
        assert len(sets) == 1
        record_set = sets[0]
        assert record_set.status == "truncated_close"
        assert record_set.epoch == 0
        assert record_set.token_ids == (11, LISTEN_TOKEN_ID)
        assert record_set.action_kinds == ("sampled", "forced")
        assert record_set.reason_codes[-1] == "silent_unit_turn_ended"
        assert record_set.effective_seed == 7
        assert record_set.model == {"rep_penalty": 1.05}
        records = list(record_set.records())
        assert len(records) == 1
        assert records[0].actions[-1].action_kind == "forced"
        # The drain emptied the terminal cache.
        assert h.manager.take_terminal_action_records(SESSION_ID) is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_decisionless_unit_delivery_reaches_the_ledger_and_still_forwards() -> None:
    """A mid-response per-unit delivery is not finished, so the plugin has no decision for it.

    It must still reach the mailbox for ingest while the output forwards to the
    next stage exactly as before; returning early dropped every per-unit
    delivery of a multi-stage pipeline.
    """
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        unit = SimpleNamespace(
            request_id=request_id,
            finished=False,
            outputs=[SimpleNamespace(text="", token_ids=[11, 12], multimodal_output={})],
            multimodal_output={},
        )
        forwards = h.deliver(
            unit, stage_id=0, segment_finished=False, capture_payload=_unit_payload(seq=1, token_ids=(11, 12))
        )
        assert forwards is False
        events = await h.settle()
        assert "error" not in types(events)
        sets = await drain_after_close(h)
        assert len(sets) == 1
        record_set = sets[0]
        assert (record_set.token_ids, record_set.num_units()) == ((11, 12), 1)
    finally:
        await close_harness(h)


def test_unit_payload_fixture_stamps_one_model_unit_per_seq() -> None:
    """Every scripted delivery is its own model unit unless a test passes ``unit_index``."""
    assert decode_unit_payload(_unit_payload(seq=3))["unit_index"] == 3
    assert decode_unit_payload(_unit_payload(seq=3, unit_index=1))["unit_index"] == 1


@pytest.mark.asyncio
async def test_a_spoken_units_decode_steps_fold_into_one_record() -> None:
    """A spoken model unit reaches the ledger as one delivery per decode step.

    Content, content, then the ``chunk_eos`` boundary share the unit's ``unit_index``; the
    next unit's listen opens its own record beside it.
    """
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        events = []
        # seq, sampled token, segment closed: content, content, then the chunk_eos boundary.
        for seq, token, closed in ((1, 20, False), (2, 21, False), (3, 5, True)):
            events += await h.deliver_and_settle(
                SimpleNamespace(
                    request_id=request_id,
                    finished=False,
                    outputs=[SimpleNamespace(text="", token_ids=[token], multimodal_output={})],
                    multimodal_output={},
                ),
                stage_id=0,
                segment_finished=closed,
                capture_payload=_unit_payload(seq=seq, unit_index=1, token_ids=(token,), kinds=("sampled",)),
            )
        events += await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_unit_payload(seq=4, unit_index=2, token_ids=(LISTEN_TOKEN_ID,)),
        )
        assert "error" not in types(events), events
        [record_set] = await drain_after_close(h)
        assert record_set.token_ids == (20, 21, 5, LISTEN_TOKEN_ID)
        assert record_set.unit_offsets == (0, 3, 4)
        records = list(record_set.records())
        assert [len(record.actions) for record in records] == [3, 1]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_each_forced_action_drains_with_its_own_sampled_token() -> None:
    """Two units of one listening scope, each a ``listen_top_k_early`` emission over a different raw draw.

    The scope-level ``minicpmo_duplex`` extension merges across the scope, so the per-action column is
    what keeps each action's draw: both units carry the same scope constants, and each drained action
    reads its own ``sampled_token``.
    """
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        scope_extension = {"minicpmo_duplex": {"repetition_penalty": 1.05}}
        for seq, unit_index, raw in ((1, 1, 17), (2, 2, 23)):
            unit = SimpleNamespace(
                request_id=request_id,
                finished=False,
                outputs=[SimpleNamespace(text="", token_ids=[LISTEN_TOKEN_ID], multimodal_output={})],
                multimodal_output={},
            )
            events = await h.deliver_and_settle(
                unit,
                stage_id=0,
                segment_finished=False,
                capture_payload=_unit_payload(
                    seq=seq,
                    unit_index=unit_index,
                    token_ids=(LISTEN_TOKEN_ID,),
                    logprobs=(-0.5,),
                    kinds=("forced",),
                    reasons=("listen_top_k_early",),
                    model=scope_extension,
                    model_actions=({"minicpmo_duplex": {"sampled_token": raw, "listen_top_k_early": True}},),
                ),
            )
            assert "error" not in types(events), events
        [record_set] = await drain_after_close(h)
        assert record_set.response_id is None and record_set.unit_offsets == (0, 1, 2)
        assert record_set.model == scope_extension
        actions = [action for record in record_set.records() for action in record.actions]
        assert [action.action_kind for action in actions] == ["forced", "forced"]
        assert [action.model["minicpmo_duplex"]["sampled_token"] for action in actions] == [17, 23]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_terminal_delivery_still_ingests_its_capture_payload() -> None:
    """The data plane marks a request terminal at turn end or drain; the stage's
    terminal poll can still deliver that response's final unit."""
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        h.session.begin_response(turn_id=h.session.turn_id)
        response_id = h.session.active_response_id
        # What the turn-end and drain paths do once a request's stream is closed.
        h.manager.plugin.data_plane.mark_terminal(request_id)
        assert h.manager.plugin.data_plane.is_terminal(request_id)
        events = await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_unit_payload(seq=1),
        )
        assert "error" not in types(events)
        h.session.end_response(commit_text=False)
        sets = await drain_after_close(h)
        record_set = next(s for s in sets if s.response_id == response_id)
        assert (record_set.status, record_set.token_ids) == ("completed", (11, LISTEN_TOKEN_ID))
    finally:
        await close_harness(h)


# --------------------------------------------------------------------------- #
# Validation failure is session-fatal and loud                               #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_invalid_payload_closes_the_session_with_typed_error() -> None:
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        bad = _unit_payload(seq=1)
        bad = bad.replace(b'"schema_version":1', b'"schema_version":99')
        events = await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=bad,
        )
        assert "error" in types(events)
        error = next(event for event in events if types([event]) == ["error"])
        assert error.code == "action_capture_invalid"
        assert any(event_type == "session.closed" for event_type in types(events))
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_unit_delivery_without_payload_is_fatal() -> None:
    """A non-finished delivery of a capture stage is a sampled unit: no payload is a transit loss."""
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        events = await h.deliver_and_settle(
            SimpleNamespace(
                request_id=request_id,
                finished=False,
                outputs=[SimpleNamespace(text="", token_ids=[11, 12], multimodal_output={})],
                multimodal_output={},
            ),
            stage_id=0,
            segment_finished=False,
            capture_payload=None,
        )
        assert "error" in types(events)
        error = next(event for event in events if types([event]) == ["error"])
        assert error.code == "action_capture_invalid"
        assert "without payload" in error.message
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_payload_less_non_unit_delivery_is_skipped_and_the_session_keeps_recording() -> None:
    """A poll that sampled nothing is not a transit loss, and later units still record."""
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        parked = SimpleNamespace(
            request_id=request_id,
            finished=False,
            outputs=[SimpleNamespace(text="", token_ids=[11], multimodal_output={})],
            multimodal_output={},
        )
        events = await h.deliver_and_settle(
            parked,
            stage_id=0,
            segment_finished=False,
            capture_payload=None,
            segment_unit_bearing=False,
        )
        assert "error" not in types(events)
        assert h.session.state.name == "OPEN"
        await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_unit_payload(seq=1),
        )
        sets = await drain_after_close(h)
        assert sets[0].num_units() == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_payload_less_unit_bearing_delivery_stays_fatal() -> None:
    """The producer said this delivery sampled a unit; a missing payload is still fatal."""
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        events = await h.deliver_and_settle(
            SimpleNamespace(
                request_id=request_id,
                finished=False,
                outputs=[SimpleNamespace(text="", token_ids=[11], multimodal_output={})],
                multimodal_output={},
            ),
            stage_id=0,
            segment_finished=False,
            capture_payload=None,
            segment_unit_bearing=True,
        )
        assert "error" in types(events)
        error = next(event for event in events if types([event]) == ["error"])
        assert error.code == "action_capture_invalid"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_terminal_unit_bearing_delivery_without_payload_stays_fatal() -> None:
    """The producer's expected flag decides: a finished step that sampled a unit owes its payload."""
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        events = await h.deliver_and_settle(
            _turn_end_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=None,
            segment_unit_bearing=True,
        )
        assert "error" in types(events)
        assert next(event for event in events if event.type == "error").code == "action_capture_invalid"
        assert h.session.state.name == "CLOSED"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_closure_without_payload_is_skipped_and_the_response_seals_completed() -> None:
    """A natural turn end samples no unit, so its closure is not unit-bearing and carries no payload.

    Treating that as a transit loss killed every episode of a thinker-only
    capture session, where a response closes within seconds of its commit.
    """
    h = await open_capture_harness(auto_response=False, stage_count=1)
    try:
        await h.run(append_audio())
        events = await h.run(commands.Commit(create_response=True))
        assert "response.created" in types(events), types(events)
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        events = await h.deliver_and_settle(
            _turn_end_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=None,
            segment_unit_bearing=False,
        )
        assert "error" not in types(events)
        assert h.session.state.name == "OPEN"
        assert find(events, "response.done").status == "completed"
        sets = await drain_after_close(h)
        record_set = next(s for s in sets if s.response_id == response_id)
        assert record_set.status == "completed"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_non_capture_stage_deliveries_do_not_require_payloads() -> None:
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        # Stage 1 (TTS) deliveries carry no capture payload and must not fail.
        await h.deliver_and_settle(
            SimpleNamespace(
                request_id=request_id,
                finished=False,
                outputs=[SimpleNamespace(text="hi", token_ids=[], multimodal_output={})],
                multimodal_output={},
            ),
            stage_id=1,
            segment_finished=True,
        )
        assert h.session.state.name == "OPEN"
    finally:
        await close_harness(h)


# --------------------------------------------------------------------------- #
# Sealing semantics                                                           #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_close_mid_response_returns_partial_set_via_terminal_cache() -> None:
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_unit_payload(seq=1),
        )
        h.session.begin_response(turn_id=h.session.turn_id)
        await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_unit_payload(seq=2, token_ids=(12, LISTEN_TOKEN_ID)),
        )
        await h.manager.shutdown()
        sets = h.manager.take_terminal_action_records(SESSION_ID)
        assert sets is not None
        assert sets.status == "truncated_close"
        assert sets.num_units() >= 1
        # Drain the remaining retained sets; the entry then disappears.
        while h.manager.take_terminal_action_records(SESSION_ID) is not None:
            pass
        assert h.manager.take_terminal_action_records(SESSION_ID) is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_abandoned_terminal_records_expire_in_one_error_line(caplog: pytest.LogCaptureFixture) -> None:
    """An abandoned session logs one ERROR naming the dropped set count."""
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_unit_payload(seq=1),
        )
        h.session.begin_response(turn_id=h.session.turn_id)
        await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_unit_payload(seq=2, token_ids=(12, LISTEN_TOKEN_ID)),
        )
        await h.manager.shutdown()
        deadline, sets = h.manager._terminal_action_records[SESSION_ID]
        assert sets
        h.manager._terminal_action_records[SESSION_ID] = (h.manager._clock() - 1.0, sets)
        retained = len(sets)
        with caplog.at_level(logging.ERROR):
            assert h.manager.take_terminal_action_records(SESSION_ID) is None
        matching = [
            record
            for record in caplog.records
            if (
                SESSION_ID in record.getMessage() and f"expired with {retained} uncollected sets" in record.getMessage()
            )
        ]
        assert len(matching) == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_barge_in_seals_interruption_and_cancel_seals_truncated_cancel() -> None:
    def cancel_then_barge_in(session: DuplexEngineSession) -> int:
        session.capture_epoch_cause = "truncated_cancel"
        return session.barge_in()

    for seal, expected in (
        (lambda session: session.barge_in(), "truncated_interruption"),
        (cancel_then_barge_in, "truncated_cancel"),
    ):
        h = await open_capture_harness()
        try:
            await h.run(append_audio())
            request_id = h.stage0_request_id()
            await h.deliver_and_settle(
                listen_output(request_id),
                stage_id=0,
                segment_finished=True,
                capture_payload=_unit_payload(seq=1),
            )
            h.session.begin_response(turn_id=h.session.turn_id)
            # Spill the just-sealed listening scope so the interruption seal
            # below fits the one-set retention window.
            assert h.session.actions.pop_oldest_sealed() is not None
            assert h.session.actions is not None
            h.session.actions.ingest(
                _unit_payload(seq=2, token_ids=(12,)),
                epoch=h.session.epoch,
                turn_id=h.session.turn_id,
                response_id=h.session.active_response_id,
                stage_id=0,
                input_modality="audio",
            )
            # barge_in is the epoch-advance funnel every cancel path rides; the
            # delivery path is covered by the retrieval tests above.
            response_id = h.session.active_response_id
            seal(h.session)
            sets = await drain_after_close(h)
            record_set = next(s for s in sets if s.response_id == response_id)
            assert record_set.status == expected
            assert record_set.num_units() == 1
        finally:
            await close_harness(h)


@pytest.mark.asyncio
async def test_multi_turn_scopes_spill_into_the_terminal_cache_and_close_drains_every_set() -> None:
    """A live episode seals the next scope before any client collect can land.

    The engine spills sealed sets past the retention window into the manager's
    terminal cache (no `action_capture_retention_overflow`), and the terminal
    stash merges with the spills, so the post-close drain returns every set.
    """
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        all_events = []
        response_ids = []
        turn = 0
        for seq in (1, 2, 3):
            all_events += await h.deliver_and_settle(
                listen_output(request_id),
                stage_id=0,
                segment_finished=True,
                capture_payload=_unit_payload(seq=seq, token_ids=(10 + seq, LISTEN_TOKEN_ID)),
            )
            response_ids.append(h.session.begin_response(turn_id=turn))
            h.session.complete_model_turn(turn)
            h.session.end_response(commit_text=False)
            turn += 1
        # Three listen→response scope pairs sealed inside one session, no
        # collect in between: the engine spilled instead of erroring.
        assert "error" not in types(all_events)
        assert h.session.state.name == "OPEN"

        await h.manager.shutdown()
        drained: list[DuplexActionRecordSet] = []
        while (set_ := h.manager.take_terminal_action_records(SESSION_ID)) is not None:
            drained.append(set_)
        # Most recent first; the close-time stash merged the last response with
        # the mid-session spills instead of replacing them.
        assert [set_.response_id for set_ in drained] == [
            response_ids[2],
            None,
            response_ids[1],
            None,
            response_ids[0],
            None,
        ]
        assert all(set_.status == "completed" for set_ in drained)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_barge_in_through_the_cancel_funnel_seals_truncated_interruption() -> None:
    """The runner's cancel funnel — not ``barge_in`` directly — terminates the

    response mid-speech, so its ``end_response`` seal carries the funnel's
    status; the later ``barge_in`` seal finds no open scope and cannot double-seal.
    """
    h = await open_capture_harness()
    try:
        response_id = await open_response_scope_with_units(h)
        events = await h.run(commands.BargeIn())
        assert "error" not in types(events)
        sets = await drain_after_close(h)
        record_set = next(s for s in sets if s.response_id == response_id)
        assert record_set.status == "truncated_interruption"
        assert record_set.num_units() == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_response_cancel_through_the_cancel_funnel_seals_truncated_cancel() -> None:
    h = await open_capture_harness()
    try:
        response_id = await open_response_scope_with_units(h)
        events = await h.run(commands.CancelResponse(event_id="evt_cancel"))
        assert "error" not in types(events)
        sets = await drain_after_close(h)
        record_set = next(s for s in sets if s.response_id == response_id)
        assert record_set.status == "truncated_cancel"
        assert record_set.num_units() == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_rejected_cancel_leaves_no_cause_for_the_next_interruption() -> None:
    """A cancel with no active response is rejected and seals nothing; the
    next barge-in must still seal ``truncated_interruption``."""
    h = await open_capture_harness()
    try:
        events = await h.run(commands.CancelResponse(event_id="evt_stray"))
        assert types(events) == ["error"]
        assert events[0].code == "response_not_active"
        response_id = await open_response_scope_with_units(h)
        events = await h.run(commands.BargeIn())
        assert "error" not in types(events)
        sets = await drain_after_close(h)
        record_set = next(s for s in sets if s.response_id == response_id)
        assert record_set.status == "truncated_interruption"
        assert record_set.num_units() == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_accepted_cancel_then_barge_in_seals_interruption() -> None:
    """An accepted cancel's cause is consumed by the scope it seals.

    The cancel funnel runs through the resident interruption here and never
    reaches the epoch advance, so a cause left behind would mislabel the next
    interruption as ``truncated_cancel``.
    """
    h = await open_capture_harness()
    try:
        cancelled_id = await open_response_scope_with_units(h)
        events = await h.run(commands.CancelResponse(event_id="evt_cancel"))
        assert "error" not in types(events)
        assert h.session.capture_epoch_cause is None
        interrupted_id = await open_response_scope_with_units(h)
        events = await h.run(commands.BargeIn())
        assert "error" not in types(events)
        sets = await drain_after_close(h)
        assert next(s for s in sets if s.response_id == cancelled_id).status == "truncated_cancel"
        assert next(s for s in sets if s.response_id == interrupted_id).status == "truncated_interruption"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_client_close_mid_response_seals_truncated_close_via_terminal_cache() -> None:
    """The client-close funnel cuts the response (`truncated_close`) and the

    pre-bind listening scope it spilled arrives `completed` after it.
    """
    h = await open_capture_harness()
    try:
        response_id = await open_response_scope_with_units(h)
        await h.manager.handle(
            CloseDuplexSessionMessage(control_id="c-close-capture", session_id=SESSION_ID, reason="client_close")
        )
        await asyncio.wait_for(h.results.get(), timeout=2.0)
        await h.settle()
        drained: list[DuplexActionRecordSet] = []
        while (set_ := h.manager.take_terminal_action_records(SESSION_ID)) is not None:
            drained.append(set_)
        assert [set_.response_id is None for set_ in drained] == [False, True]
        assert (drained[0].response_id, drained[0].status) == (response_id, "truncated_close")
        assert drained[0].num_units() == 1
        assert (drained[1].response_id, drained[1].status) == (None, "completed")
    finally:
        await close_harness(h)


async def commit_with_unit_in_flight(h: Harness) -> str:
    """Commit the appended audio as a response whose Stage-0 unit is submitted but not delivered."""
    await h.run(append_audio())
    events = await h.run(commands.Commit(event_id="evt-commit", create_response=True))
    assert "error" not in types(events), events
    assert h.session.actions.capture_account(h.session.epoch) == (0, 1)
    return h.session.active_response_id


@pytest.mark.asyncio
async def test_client_close_waits_for_the_submitted_unit_before_sealing(caplog: pytest.LogCaptureFixture) -> None:
    """A unit submitted but not yet delivered lands during the close drain and is sealed with its response."""
    h = await open_capture_harness(auto_response=False)
    try:
        response_id = await commit_with_unit_in_flight(h)
        request_id = h.stage0_request_id()

        async def deliver_once_draining() -> None:
            while not h.runner.run.draining:
                await asyncio.sleep(0.005)
            h.deliver(
                _speak_output(request_id, token_id=20),
                stage_id=0,
                segment_finished=False,
                capture_payload=_drawn_payload(h, seq=1, token_ids=(20,)),
            )

        with caplog.at_level(logging.ERROR):
            deliverer = asyncio.create_task(deliver_once_draining())
            events = await h.run(commands.CloseSession(reason="client_close"))
            events += await settle_closed(h)
            await asyncio.wait_for(deliverer, timeout=2.0)
        assert "session.closed" in types(events), events
        assert "action_capture_incomplete" not in caplog.text, caplog.records
        assert h.session.actions.capture_account(h.session.epoch) == (0, 0)
        sets = await drain_after_close(h)
        assert [(set_.response_id, set_.status, set_.num_units()) for set_ in sets] == [
            (response_id, "truncated_close", 1)
        ]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_client_close_gives_up_on_a_unit_that_never_lands_at_the_first_unit_bound(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Nothing recorded by ``GRACEFUL_CLOSE_FIRST_UNIT_TIMEOUT_S``: one error line, then the seal at that bound."""
    monkeypatch.setattr(runner_module, "GRACEFUL_CLOSE_FIRST_UNIT_TIMEOUT_S", 0.2)
    h = await open_capture_harness(auto_response=False)
    try:
        response_id = await commit_with_unit_in_flight(h)
        with caplog.at_level(logging.ERROR):
            started = asyncio.get_running_loop().time()
            events = await h.run(commands.CloseSession(reason="client_close"))
            events += await settle_closed(h)
            elapsed = asyncio.get_running_loop().time() - started
        assert "session.closed" in types(events), events
        assert 0.2 <= elapsed < GRACEFUL_CLOSE_FIRST_UNIT_TIMEOUT_S
        incomplete = [record for record in caplog.records if "action_capture_incomplete" in record.getMessage()]
        assert [(record.levelno, record.getMessage()) for record in incomplete] == [
            (
                logging.ERROR,
                f"action_capture_incomplete session={SESSION_ID}: 0 unit(s) recorded, 1 submitted unit(s) unrecorded",
            )
        ]
        sets = await drain_after_close(h)
        assert [(set_.response_id, set_.status, set_.num_units()) for set_ in sets] == [
            (response_id, "truncated_close", 0)
        ]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_client_close_while_listening_seals_the_listening_set_as_truncated_close() -> None:
    """A client close ends a listening scope like a response: the set is truncated by the close, not by an interruption."""
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        events = await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_drawn_payload(h, seq=1),
        )
        events += await h.run(commands.CloseSession(reason="client_close"))
        events += await settle_closed(h)
        assert "error" not in types(events), events
        sets = await drain_after_close(h)
        assert [(set_.response_id, set_.status, set_.num_units()) for set_ in sets] == [(None, "truncated_close", 1)]
    finally:
        await close_harness(h)


async def test_capture_off_close_drains_nothing() -> None:
    """Without capture the wire close tears down at once: no drain flag, no wait."""
    h = await open_harness()
    try:
        await h.run(append_audio())
        assert h.session.actions is None
        started = asyncio.get_running_loop().time()
        events = await h.run(commands.CloseSession(reason="client_close"))
        events += await settle_closed(h, timeout_s=1.0)
        elapsed = asyncio.get_running_loop().time() - started
        assert "session.closed" in types(events), events
        assert h.runner.run.draining is False
        assert elapsed < GRACEFUL_CLOSE_FIRST_UNIT_TIMEOUT_S
    finally:
        await close_harness(h)


@pytest.mark.parametrize(
    ("recorded", "unclaimed", "elapsed", "expected"),
    [
        (0, 0, 0.0, "ready"),
        (3, 0, 0.0, "ready"),
        (0, 1, 0.0, "wait"),
        (2, 1, GRACEFUL_CLOSE_FLUSH_TIMEOUT_S / 2, "wait"),
        (0, 1, GRACEFUL_CLOSE_FIRST_UNIT_TIMEOUT_S, "incomplete"),
        (2, 1, GRACEFUL_CLOSE_FLUSH_TIMEOUT_S, "ready"),
        (2, 2, GRACEFUL_CLOSE_FLUSH_TIMEOUT_S, "incomplete"),
        (0, 1, GRACEFUL_CLOSE_FLUSH_TIMEOUT_S, "incomplete"),
    ],
)
def test_capture_flush_status_table(recorded: int, unclaimed: int, elapsed: float, expected: str) -> None:
    assert capture_flush_status(recorded, unclaimed, elapsed=elapsed) == expected


@pytest.mark.asyncio
async def test_expiry_during_capture_drain_runs_one_teardown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lease expiry landing during a close drain owns the single teardown; the close does not overwrite it."""
    from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig

    monkeypatch.setattr(runner_module, "GRACEFUL_CLOSE_FIRST_UNIT_TIMEOUT_S", 10.0)
    monkeypatch.setattr(runner_module, "GRACEFUL_CLOSE_FLUSH_TIMEOUT_S", 10.0)
    now = 100.0
    h = await open_capture_harness(
        auto_response=False,
        runtime_config=DuplexSessionRuntimeConfig(idle_ttl_s=2.0),
        clock=lambda: now,
    )
    cleanup_gate = asyncio.Event()
    cleanup_started = asyncio.Event()
    cleanup_entered = 0
    original_cleanup = h.port.cleanup

    async def gated_first_cleanup(request_ids: list[str], *, abort: bool = False) -> None:
        nonlocal cleanup_entered
        cleanup_entered += 1
        if cleanup_entered == 1:
            cleanup_started.set()
            await cleanup_gate.wait()
        await original_cleanup(request_ids, abort=abort)

    monkeypatch.setattr(h.port, "cleanup", gated_first_cleanup)
    try:
        await commit_with_unit_in_flight(h)
        request_id = h.stage0_request_id()
        close_task = asyncio.create_task(
            h.manager.handle(
                CloseDuplexSessionMessage(control_id="c-close-race", session_id=SESSION_ID, reason="client_close")
            )
        )
        deadline = asyncio.get_running_loop().time() + 2.0
        while not h.runner.run.draining:
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.005)
        now += 3.0
        reap_task = asyncio.create_task(h.manager.reap_expired())
        await asyncio.wait_for(cleanup_started.wait(), timeout=2.0)
        pending_expire = h.manager._closing[SESSION_ID]
        assert pending_expire.kind == "expired"

        await asyncio.wait_for(close_task, timeout=2.0)
        await asyncio.wait_for(h.results.get(), timeout=2.0)
        assert h.manager._closing.get(SESSION_ID) is pending_expire
        assert cleanup_entered == 1

        cleanup_gate.set()
        assert await asyncio.wait_for(reap_task, timeout=2.0) == 1
        events = await settle_closed(h)
        assert h.port.cleanups == [([request_id], True)]
        assert SESSION_ID not in h.manager._closing
        assert SESSION_ID not in h.manager.runners
        assert types(events) == ["session.expired"]
        assert events[0].reason == "idle_ttl_expired"
    finally:
        cleanup_gate.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_fail_sessions_during_capture_drain_cuts_drain_short(monkeypatch: pytest.MonkeyPatch) -> None:
    """A replica failure during a capture drain sets ``run.closing`` so the drain exits early."""
    monkeypatch.setattr(runner_module, "GRACEFUL_CLOSE_FIRST_UNIT_TIMEOUT_S", 10.0)
    monkeypatch.setattr(runner_module, "GRACEFUL_CLOSE_FLUSH_TIMEOUT_S", 10.0)
    h = await open_capture_harness(auto_response=False)
    try:
        await commit_with_unit_in_flight(h)
        request_id = h.stage0_request_id()
        h.submit(commands.CloseSession(reason="client_close"))
        deadline = asyncio.get_running_loop().time() + 2.0
        while not h.runner.run.draining:
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.005)
        assert h.runner.run.closing is False
        assert h.runner.closing is True

        started = asyncio.get_running_loop().time()
        await h.manager.fail_sessions([SESSION_ID], reason="replica died")
        assert h.runner.run.closing is True
        events = await settle_closed(h, timeout_s=2.0)
        if h.manager._dispatched_control_tasks:
            await asyncio.wait_for(asyncio.gather(*tuple(h.manager._dispatched_control_tasks)), timeout=2.0)
        events += await h.settle()
        elapsed = asyncio.get_running_loop().time() - started
        assert elapsed < 2.0
        assert types(events) == ["error", "session.closed"]
        assert events[0].code == "replica_unavailable"
        assert h.port.cleanups == [([request_id], True)]
        assert SESSION_ID not in h.manager.runners
        assert SESSION_ID not in h.manager._closing
    finally:
        await close_harness(h)


# --------------------------------------------------------------------------- #
# Weight-sync fence                                                           #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_session_is_appending_from_its_first_submit_in_flight_until_it_closes() -> None:
    """The fence counts a submit in flight and a completed one; an open session that never submitted counts for nothing."""
    h = await open_harness()
    h.port.submit_gate = asyncio.Event()
    try:
        fence = h.manager.weight_sync_fence
        assert fence.state() == {"armed": False, "dirty": False, "sessions": []}
        h.submit(append_audio(event_id="in-flight"))
        await asyncio.wait_for(h.port.submit_started.wait(), timeout=2.0)
        assert h.port.submissions == []
        assert fence.state()["sessions"] == [SESSION_ID]
        h.port.submit_gate.set()
        await h.settle()
        assert len(h.port.submissions) == 1
        assert fence.state()["sessions"] == [SESSION_ID]
        await h.manager.handle(
            CloseDuplexSessionMessage(control_id="c-close-fence", session_id=SESSION_ID, reason="client_close")
        )
        await asyncio.wait_for(h.results.get(), timeout=2.0)
        await settle_closed(h)
        assert fence.state()["sessions"] == []
    finally:
        h.port.submit_gate.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_fence_keeps_closing_session_until_stage_cleanup_completes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A closing session stays in the fence while cleanup is parked or failed, leaving only when cleanup succeeds."""
    from vllm_omni.entrypoints.duplex_omni import DuplexOmni

    h = await open_harness()
    cleanup_gate = asyncio.Event()
    cleanup_started = asyncio.Event()
    cleanup_entered = 0
    original_cleanup = h.port.cleanup

    async def gated_first_cleanup(request_ids: list[str], *, abort: bool = False) -> None:
        nonlocal cleanup_entered
        cleanup_entered += 1
        if cleanup_entered == 1:
            cleanup_started.set()
            await cleanup_gate.wait()
        await original_cleanup(request_ids, abort=abort)

    monkeypatch.setattr(h.port, "cleanup", gated_first_cleanup)
    try:
        fence = h.manager.weight_sync_fence
        await h.run(append_audio(event_id="submitted"))
        request_id = h.stage0_request_id()
        assert fence.state()["sessions"] == [SESSION_ID]

        h.port.cleanup_failures_remaining = 1
        close_task = asyncio.create_task(
            h.manager.handle(
                CloseDuplexSessionMessage(control_id="c-close-cleanup", session_id=SESSION_ID, reason="client_close")
            )
        )
        await asyncio.wait_for(cleanup_started.wait(), timeout=2.0)
        assert SESSION_ID in h.manager._closing
        assert fence.state()["sessions"] == [SESSION_ID]
        with pytest.raises(DuplexSessionError) as exc_info:
            DuplexOmni._refuse_sessions_open(fence, "start_weight_update")
        assert exc_info.value.code == "weight_sync_sessions_open"

        cleanup_gate.set()
        await asyncio.wait_for(close_task, timeout=2.0)
        await asyncio.wait_for(h.results.get(), timeout=2.0)
        assert SESSION_ID in h.manager._closing
        assert fence.state()["sessions"] == [SESSION_ID]
        with pytest.raises(DuplexSessionError) as retry_exc:
            DuplexOmni._refuse_sessions_open(fence, "start_weight_update")
        assert retry_exc.value.code == "weight_sync_sessions_open"

        assert await h.manager.reap_expired() == 1
        assert h.port.cleanups == [([request_id], True), ([request_id], True)]
        assert SESSION_ID not in h.manager._closing
        assert fence.state()["sessions"] == []
    finally:
        cleanup_gate.set()
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_path", ["orchestrator_finalize", "reaper_retry"])
async def test_fence_keeps_request_cleanup_session_until_finalized(cleanup_path: str) -> None:
    """``close_sessions_for_request_ids`` keeps the session fenced until cleanup finalizes."""
    from vllm_omni.entrypoints.duplex_omni import DuplexOmni

    h = await open_harness()
    try:
        fence = h.manager.weight_sync_fence
        await h.run(append_audio(event_id="submitted"))
        request_id = h.stage0_request_id()
        assert fence.state()["sessions"] == [SESSION_ID]

        closed = h.manager.close_sessions_for_request_ids([request_id], abort=True, cleanup_in_progress=True)
        assert closed == {SESSION_ID: [request_id]}
        assert fence.state()["sessions"] == [SESSION_ID]
        with pytest.raises(DuplexSessionError) as exc_info:
            DuplexOmni._refuse_sessions_open(fence, "start_weight_update")
        assert exc_info.value.code == "weight_sync_sessions_open"

        if cleanup_path == "orchestrator_finalize":
            await h.manager.finalize_closed_sessions([SESSION_ID])
        else:
            h.port.cleanup_failures_remaining = 1
            h.manager.defer_request_cleanups([SESSION_ID])
            assert await h.manager.reap_expired() == 0
            assert fence.state()["sessions"] == [SESSION_ID]
            assert await h.manager.reap_expired() == 1
            assert h.port.cleanups == [([request_id], True), ([request_id], True)]

        await h.settle()
        assert SESSION_ID not in h.manager._closing
        assert fence.state()["sessions"] == []
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", [False, True])
async def test_an_armed_fence_refuses_new_input_at_admission_and_the_session_stays_open(capture: bool) -> None:
    """Armed, the fence refuses an append and a commit with the client's event id and buffers nothing.

    It is a weight-sync guard, not a capture feature: capture on or off changes
    nothing.
    """
    h = await (open_capture_harness() if capture else open_harness())
    try:
        await h.run(append_audio(event_id="before"))
        submitted = len(h.port.submissions)
        fence = h.manager.weight_sync_fence
        fence.arm()
        events = await h.run(append_audio(event_id="evt-append"))
        events += await h.run(commands.Commit(final=True, event_id="evt-commit"))
        assert [(event.code, event.related_event_id, event.error["retryable"]) for event in events] == [
            ("weight_sync_in_progress", "evt-append", True),
            ("weight_sync_in_progress", "evt-commit", True),
        ]
        assert "finish_weight_update" in events[0].message
        assert h.session.state == DuplexSessionState.OPEN
        assert not h.runner.closing
        assert len(h.port.submissions) == submitted
        assert h.session.pending_input_bytes == 0
        assert not h.runner.model_state.audio_buffer.has_pending()
        fence.disarm()
        await h.run(append_audio(event_id="evt-append"))
        assert len(h.port.submissions) == submitted + 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_a_failed_update_keeps_appends_refused_through_retried_start_until_finish() -> None:
    """A failed chunk leaves appends refused through a retried start until finish succeeds."""
    h = await open_harness()
    try:
        fence = h.manager.weight_sync_fence
        fence.begin_update()
        events = await h.run(append_audio(event_id="evt-started"))
        assert [event.code for event in events] == ["weight_sync_in_progress"]
        assert "finish_weight_update" in events[0].message
        assert h.port.submissions == []
        assert fence.state() == {"armed": True, "dirty": False, "sessions": []}

        fence.mark_failed()
        events = await h.run(append_audio(event_id="evt-failed"))
        assert [event.code for event in events] == ["weight_sync_in_progress"]
        assert "update_weights" in events[0].message
        assert "finish_weight_update" in events[0].message
        assert "start_weight_update" in events[0].message
        assert h.port.submissions == []
        assert fence.state() == {"armed": True, "dirty": True, "sessions": []}

        fence.begin_update()
        events = await h.run(append_audio(event_id="evt-retry"))
        assert [event.code for event in events] == ["weight_sync_in_progress"]
        assert h.port.submissions == []
        assert fence.state() == {"armed": True, "dirty": True, "sessions": []}

        fence.end_update()
        assert fence.state() == {"armed": False, "dirty": False, "sessions": []}
        await h.run(append_audio(event_id="evt-recovered"))
        assert len(h.port.submissions) == 1
        assert fence.state()["sessions"] == [SESSION_ID]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_input_admitted_before_the_fence_armed_is_refused_at_the_submit_site_and_dropped() -> None:
    """An append already inside the runner when the fence arms meets the gate at its submit.

    It is refused once and dropped, not buffered for a later drain, and the
    session stays open for the client to send it again.
    """
    h = await open_harness()
    try:
        await h.run(append_audio(event_id="settled"))
        h.port.submit_gate = asyncio.Event()
        h.submit(append_audio(event_id="in-flight"))
        await asyncio.wait_for(h.port.submit_started.wait(), timeout=2.0)
        h.submit(append_audio(event_id="queued"))
        h.manager.weight_sync_fence.arm()
        h.port.submit_gate.set()
        events = await h.settle(timeout_s=2.0)
        assert [event.code for event in events if event.type == "error"] == ["weight_sync_in_progress"]
        assert h.session.state == DuplexSessionState.OPEN
        assert len(h.port.submissions) == 2
        assert h.session.pending_input_bytes == 0
        h.manager.weight_sync_fence.disarm()
        await h.run(append_audio(event_id="queued"))
        assert len(h.port.submissions) == 3
    finally:
        await close_harness(h)


# --------------------------------------------------------------------------- #
# Admission                                                                   #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_open_with_capture_is_rejected_when_the_plugin_does_not_support_it() -> None:
    from tests.engine.duplex.test_session_runner import _fake_encode_audio
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
    from vllm_omni.engine.duplex.messages import OpenDuplexSessionMessage

    class NoCapturePlugin(MiniCPMO45DuplexPlugin):
        """A duplex model whose sampler never gained capture emission."""

        def capabilities(self, *, max_sessions: int):
            return replace(super().capabilities(max_sessions=max_sessions), supports_action_capture=False)

    plugin = NoCapturePlugin(_fake_encode_audio)
    assert plugin.capabilities(max_sessions=1).supports_action_capture is False
    h = await open_harness(plugin=plugin)
    try:
        message = OpenDuplexSessionMessage(
            control_id="c2",
            session_id="duplex-second",
            session_config=DuplexSessionConfig(action_capture=True),
            output_buffer=DuplexOutputBuffer(max_bytes=1024 * 1024, max_events=64),
        )
        await h.manager.handle(message)
        # The typed admission rejection rolled back: no runner, no ledger.
        assert "duplex-second" not in h.manager.runners
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_open_with_capture_is_rejected_when_the_deployment_vetoes_it() -> None:
    """The deployment gate is a veto: a capable plugin advertises and admits nothing under it."""
    from tests.engine.duplex.test_session_runner import _fake_encode_audio
    from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
    from vllm_omni.engine.duplex.messages import OpenDuplexSessionMessage

    plugin = CapturePlugin(_fake_encode_audio)
    assert plugin.capabilities(max_sessions=1).supports_action_capture is True
    h = await open_harness(plugin=plugin, runtime_config=DuplexSessionRuntimeConfig(allow_action_capture=False))
    try:
        assert h.session.capabilities.supports_action_capture is False
        message = OpenDuplexSessionMessage(
            control_id="c-veto",
            session_id="duplex-vetoed",
            session_config=DuplexSessionConfig(action_capture=True),
            output_buffer=DuplexOutputBuffer(max_bytes=1024 * 1024, max_events=64),
        )
        await h.manager.handle(message)
        results = [h.results.get_nowait() for _ in range(h.results.qsize())]
        assert any(r.error_code == "action_capture_unsupported" for r in results)
        assert "duplex-vetoed" not in h.manager.runners
    finally:
        await close_harness(h)


# --------------------------------------------------------------------------- #
# Origin of a commit flush, liveness of the terminal cache                    #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_commit_flush_audio_is_client_origin_until_the_model_replays_it() -> None:
    """The first submission of committed audio is the model's first look at it.

    Only a later resubmission of audio the model already consumed is engine
    origin; trainers replay engine-injected units, so the label decides what
    they replay.
    """
    h = await open_capture_harness(auto_response=False)
    try:
        await h.run(append_audio())
        events = await h.run(commands.Commit(event_id="evt-commit", create_response=True))
        assert "error" not in types(events)
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            capture_payload=_unit_payload(seq=1),
        )
        sets = await drain_after_close(h)
        [set_] = [s for s in sets if s.num_units()]
        assert set_.input_origins == ("client",)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_collect_while_the_session_is_open_is_refused() -> None:
    """Retrieval is post-close only: an in-flight read would take sets the drain owes."""
    h = await open_capture_harness()
    try:
        await open_response_scope_with_units(h)
        with pytest.raises(DuplexSessionError) as exc_info:
            h.manager.take_terminal_action_records(SESSION_ID)
        assert exc_info.value.code == "action_capture_session_open"
        await h.manager.handle(CollectActionRecordsMessage(control_id="c-early", session_id=SESSION_ID))
        result = await asyncio.wait_for(h.results.get(), timeout=2.0)
        assert result.error_code == "action_capture_session_open"
        sets = await drain_after_close(h)
        assert [s.response_id is None for s in sets] == [False, True]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_live_spills_outlive_their_deadline_until_close() -> None:
    """The TTL bounds a closed session's cache entry, never a live session's spills."""
    h = await open_capture_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        for seq in (1, 2, 3):
            await h.deliver_and_settle(
                listen_output(request_id),
                stage_id=0,
                segment_finished=True,
                capture_payload=_unit_payload(seq=seq, token_ids=(10 + seq, LISTEN_TOKEN_ID)),
            )
            h.session.begin_response(turn_id=seq - 1)
            h.session.complete_model_turn(seq - 1)
            h.session.end_response(commit_text=False)
        deadline, sets = h.manager._terminal_action_records[SESSION_ID]
        assert len(sets) == 5
        h.manager._terminal_action_records[SESSION_ID] = (h.manager._clock() - 1.0, sets)
        h.manager._evict_expired_terminal_action_records()
        assert h.manager._terminal_action_records[SESSION_ID][1] is sets
        drained = await drain_after_close(h)
        assert len(drained) == 6
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_request_cleanup_end_stashes_the_records() -> None:
    """A session ended by request cleanup, not the close path, still hands its sealed sets over."""
    h = await open_capture_harness()
    try:
        response_id = await open_response_scope_with_units(h)
        request_id = h.stage0_request_id()
        closed = h.manager.close_sessions_for_request_ids([request_id], abort=True, cleanup_in_progress=True)
        assert closed == {SESSION_ID: [request_id]}
        await h.manager.finalize_closed_sessions([SESSION_ID])
        await h.settle()
        set_ = h.manager.take_terminal_action_records(SESSION_ID)
        assert set_ is not None
        assert (set_.response_id, set_.status) == (response_id, "truncated_close")
    finally:
        await close_harness(h)


@pytest.mark.parametrize("patch", [{"action_capture": None}, {"action_capture": 1}])
@pytest.mark.asyncio
async def test_session_update_rejects_non_boolean_action_capture(patch: dict[str, object]) -> None:
    h = await open_capture_harness()
    try:
        events = await h.run(commands.UpdateSession(patch=patch, event_id="evt-type"))
        assert types(events) == ["error"]
        assert events[0].code == "invalid_action_capture"
        assert h.session.config.action_capture is True
    finally:
        await close_harness(h)


def test_open_rejects_a_null_action_capture() -> None:
    from vllm_omni.engine.duplex.config import DuplexConfigError, DuplexSessionConfig

    assert DuplexSessionConfig.from_event({}).action_capture is False
    with pytest.raises(DuplexConfigError) as exc_info:
        DuplexSessionConfig.from_event({"action_capture": None})
    assert exc_info.value.code == "invalid_action_capture"


# --------------------------------------------------------------------------- #
# Mid-session capture toggles #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_session_update_cannot_change_action_capture_or_seed_after_open() -> None:
    h = await open_capture_harness()
    try:
        events = await h.run(commands.UpdateSession(patch={"action_capture": False}, event_id="evt-capture"))
        assert types(events) == ["error"]
        assert events[0].code == "action_capture_update_unsupported"
        assert events[0].related_event_id == "evt-capture"
        assert h.session.config.action_capture is True
        assert h.session.actions is not None
        events = await h.run(commands.UpdateSession(patch={"seed": 8}, event_id="evt-seed"))
        assert types(events) == ["error"]
        assert events[0].code == "action_capture_update_unsupported"
        assert events[0].related_event_id == "evt-seed"
        assert h.session.config.seed == 7
        events = await h.run(commands.UpdateSession(patch={"seed": "8"}, event_id="evt-seed-type"))
        assert types(events) == ["error"]
        assert events[0].code == "invalid_seed"
        assert h.session.config.seed == 7
        events = await h.run(commands.UpdateSession(patch={"action_capture": 1}, event_id="evt-capture-type"))
        assert types(events) == ["error"]
        assert events[0].code == "invalid_action_capture"
        assert h.session.config.action_capture is True
        # Realtime clients resend the whole session object, so the current
        # values must not read as a change.
        events = await h.run(commands.UpdateSession(patch={"action_capture": True, "seed": 7}, event_id="evt-echo"))
        assert types(events) == ["session.updated"]
        assert h.session.config.action_capture is True
        assert h.session.config.seed == 7
    finally:
        await close_harness(h)
    # The other polarity: a capture-off session cannot turn capture on either.
    h = await open_harness()
    try:
        events = await h.run(commands.UpdateSession(patch={"action_capture": True}, event_id="evt-on"))
        assert types(events) == ["error"]
        assert events[0].code == "action_capture_update_unsupported"
        assert h.session.config.action_capture is False
        assert h.session.actions is None
    finally:
        await close_harness(h)
