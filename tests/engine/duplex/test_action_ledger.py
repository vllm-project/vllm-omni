# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the duplex action-capture ledger and wire payload."""

from __future__ import annotations

from dataclasses import replace

import pytest

from vllm_omni.engine.duplex.session.action_ledger import (
    RETAINED_SEALED_SETS,
    ActionLedgerError,
    SessionActionLedger,
)
from vllm_omni.model_executor.duplex_action_capture import capture_seed
from vllm_omni.protocol.duplex.action_records import (
    ACTION_CAPTURE_WIRE_VERSION,
    RECORD_STATUSES,
    STATUS_IN_PROGRESS,
    ActionPayloadError,
    DuplexActionRecordSet,
    build_unit_payload,
    decode_unit_payload,
    encode_unit_payload,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _payload(
    *,
    seq: int,
    unit_index: int | None = None,
    session_id: str = "s1",
    stage_id: int = 0,
    epoch: int = 0,
    token_ids: tuple[int, ...] = (11,),
    logprobs: tuple[float | None, ...] = (-0.25,),
    kinds: tuple[str, ...] = ("sampled",),
    reasons: tuple[str | None, ...] | None = (None,),
    streams: tuple[dict, ...] | None = ({"name": "content", "stage": 0, "modality": "audio"},),
    terminators: tuple[dict, ...] | None = None,
    seed: int | None = 42,
    response_index: int | None = None,
    model: dict | None = None,
    model_actions: tuple[dict | None, ...] | None = None,
) -> bytes:
    return encode_unit_payload(
        build_unit_payload(
            session_id=session_id,
            stage_id=stage_id,
            unit_index=seq if unit_index is None else unit_index,
            seq=seq,
            epoch=epoch,
            token_ids=list(token_ids),
            logprobs=list(logprobs),
            action_kinds=list(kinds),
            reason_codes=list(reasons) if reasons is not None else None,
            streams=list(streams) if streams is not None else None,
            terminators=list(terminators) if terminators is not None else None,
            sampling_params={"temperature": 0.7, "top_p": 0.8, "top_k": 20},
            effective_seed=seed,
            response_index=response_index,
            model=model if model is not None else {"rep_penalty": 1.05},
            model_actions=model_actions,
        )
    )


def _ingest_r1(ledger: SessionActionLedger, payload: bytes) -> int:
    """Ingest into the ``r1`` scope of epoch 0 / turn 1, as the model channel does."""
    return ledger.ingest(payload, epoch=0, turn_id=1, response_id="r1", stage_id=0, input_modality="")


# ---- wire payload ----


def test_payload_roundtrip_and_strict_top_level_keys() -> None:
    data = _payload(seq=1)
    decoded = decode_unit_payload(data)
    assert decoded["schema_version"] == ACTION_CAPTURE_WIRE_VERSION
    assert decoded["token_ids"] == [11]
    assert decoded["unit_index"] == 1  # one model unit per payload unless a test stamps another

    bad = dict(decode_unit_payload(data))
    bad["mystery_field"] = 1
    with pytest.raises(ActionPayloadError, match="unknown action capture fields"):
        decode_unit_payload(bad)


def test_payload_rejects_unknown_schema_version_and_bad_columns() -> None:
    bad = dict(decode_unit_payload(_payload(seq=1)))
    bad["schema_version"] = 99
    with pytest.raises(ActionPayloadError, match="schema_version"):
        decode_unit_payload(bad)

    bad = dict(decode_unit_payload(_payload(seq=1)))
    bad["action_kinds"] = ["sampled", "sampled"]
    with pytest.raises(ActionPayloadError, match="parallel"):
        decode_unit_payload(bad)

    bad = dict(decode_unit_payload(_payload(seq=1)))
    bad["logprobs"] = [float("nan")]
    with pytest.raises(ActionPayloadError, match="finite"):
        decode_unit_payload(bad)


def test_payload_rejects_invalid_action_kind_and_namespaced_pass_through() -> None:
    bad = dict(decode_unit_payload(_payload(seq=1)))
    bad["action_kinds"] = ["telepathic"]
    with pytest.raises(ActionPayloadError, match="action kind"):
        decode_unit_payload(bad)

    good = dict(decode_unit_payload(_payload(seq=1)))
    good["model"] = {"minicpmo": {"stage1_prob": 0.2, "unknown_future_key": [1, 2]}}
    decoded = decode_unit_payload(good)
    assert decoded["model"]["minicpmo"]["unknown_future_key"] == [1, 2]


def test_payload_model_actions_column_is_optional_and_strict() -> None:
    """The per-action provenance column is absent by default and, when present, parallel to the tokens with object or null entries."""
    assert "model_actions" not in decode_unit_payload(_payload(seq=1))
    with pytest.raises(ActionPayloadError, match="model_actions length 1 != 2 tokens"):
        _payload(
            seq=1, token_ids=(11, 12), logprobs=(-0.25, -0.5), kinds=("sampled", "sampled"), model_actions=({"k": 1},)
        )
    base = dict(
        decode_unit_payload(_payload(seq=1, token_ids=(11, 12), logprobs=(-0.25, None), kinds=("sampled", "reemit")))
    )
    base["model_actions"] = [{"k": 1}, None]
    assert decode_unit_payload(base)["model_actions"] == [{"k": 1}, None]
    for bad in ([{"k": 1}], [{"k": 1}, None, None], {"k": 1}, [[1]], ["x", None]):
        with pytest.raises(ActionPayloadError, match="model_actions"):
            decode_unit_payload({**base, "model_actions": bad})


# ---- ledger semantics ----


def test_ingest_orders_units_and_derives_records() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.note_input_unit(0, 1, modality="audio", origin="client", commit_ns=101)
    ledger.note_input_unit(0, 2, modality="silence", origin="engine")
    ledger.ingest(_payload(seq=1), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    ledger.ingest(_payload(seq=2), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    # A new response beginning seals the listening period as completed.
    ledger.bind_response("r1", epoch=0, turn_id=2, response_index=1)

    [set_] = ledger.take_terminal_sets()
    assert set_.status == "completed"
    assert set_.num_units() == 2
    assert set_.input_origins == ("client", "engine")
    assert set_.input_modalities[1] == "silence"
    records = list(set_.records())
    assert [record.unit_index for record in records] == [0, 1]
    assert records[0].input_chunk.origin == "client"
    assert records[0].actions[0].token_id == 11
    assert records[0].effective_seed == 42
    assert records[0].model == {"rep_penalty": 1.05}


def test_failed_submit_annotation_does_not_label_the_next_unit() -> None:
    ledger = SessionActionLedger(session_id="s1")
    failed = ledger.note_input_unit(0, 1, modality="audio", origin="client", commit_ns=1)
    kept = ledger.note_input_unit(0, 2, modality="audio", origin="client", commit_ns=2)
    ledger.discard_input_annotation(0, failed)
    ledger.discard_input_annotation(0, failed)
    ledger.ingest(_payload(seq=4, unit_index=0), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    ledger.bind_response("r1", epoch=0, turn_id=2, response_index=1)
    [set_] = ledger.take_terminal_sets()
    assert set_.input_origins == ("client",)
    assert set_.input_commit_ns == (2,)
    assert kept != failed


def test_capture_account_counts_open_units_and_the_current_epochs_notes() -> None:
    """A submitted note stays outstanding until a unit claims it; a stale epoch's never clear."""
    ledger = SessionActionLedger(session_id="s1")
    assert ledger.capture_account(0) == (0, 0)
    ledger.note_input_unit(0, 1, modality="audio", origin="client", commit_ns=1)
    ledger.note_input_unit(0, 2, modality="audio", origin="client", commit_ns=2)
    assert ledger.capture_account(0) == (0, 2)
    assert ledger.capture_account(1) == (0, 0)
    ledger.ingest(_payload(seq=1, unit_index=0), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    assert ledger.capture_account(0) == (1, 1)
    ledger.ingest(_payload(seq=2, unit_index=1), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    assert ledger.capture_account(0) == (2, 0)
    ledger.seal_for_close()
    assert ledger.capture_account(0) == (2, 0)


def test_capture_account_forgets_a_dropped_stragglers_note() -> None:
    """A straggler of a spilled scope takes its note with it: a close drain does not wait for what landed."""
    ledger = SessionActionLedger(session_id="s1")
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    ledger.note_input_unit(0, 1, modality="audio", origin="client", commit_ns=1)
    ledger.seal_for_cancel()
    assert ledger.pop_oldest_sealed() is not None
    ledger.bind_response("r2", epoch=0, turn_id=2, response_index=2)
    assert ledger.capture_account(0) == (0, 1)
    late = _payload(seq=1, seed=capture_seed(7, 0, 1), response_index=1, token_ids=(12,))
    assert ledger.ingest(late, epoch=0, turn_id=2, response_id="r2", stage_id=0, input_modality="") == -1
    assert ledger.capture_account(0) == (0, 0)
    assert ledger.dropped_stragglers == 1


def test_commit_flush_origin_is_engine() -> None:
    from vllm_omni.engine.duplex.session.model_channel import capture_input_origin
    from vllm_omni.protocol.duplex.action_records import ORIGIN_CLIENT, ORIGIN_ENGINE

    assert capture_input_origin({"type": "audio"}) == ORIGIN_CLIENT
    assert capture_input_origin({"engine_injected_unit": True}) == ORIGIN_ENGINE
    assert capture_input_origin({"retained_committed_unit": True, "type": "audio"}) == ORIGIN_ENGINE


def test_input_origin_follows_submit_order_not_the_capture_seq() -> None:
    """A unit's capture seq is the model's counter, not the append reservation."""
    ledger = SessionActionLedger(session_id="s1")
    ledger.note_input_unit(0, 1, modality="audio", origin="client", commit_ns=1)
    ledger.note_input_unit(0, 2, modality="audio", origin="client", commit_ns=2)
    # Several decode steps share a unit and must not consume the next append.
    ledger.ingest(_payload(seq=7, unit_index=0), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    ledger.ingest(
        _payload(seq=8, unit_index=0, token_ids=(12,)),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.ingest(_payload(seq=9, unit_index=1), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    # A continuation the model minted has no append behind it.
    ledger.ingest(_payload(seq=10, unit_index=2), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    ledger.bind_response("r1", epoch=0, turn_id=2, response_index=1)
    [set_] = ledger.take_terminal_sets()
    assert set_.input_origins == ("client", "client", "engine")
    assert set_.input_commit_ns == (1, 2, None)


def test_reordering_and_stale_seq_are_session_fatal() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(_payload(seq=5), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    with pytest.raises(ActionLedgerError, match="not after"):
        ledger.ingest(_payload(seq=5), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    with pytest.raises(ActionLedgerError, match="not after"):
        ledger.ingest(_payload(seq=4), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")


def test_decode_steps_of_one_unit_fold_into_a_single_record() -> None:
    """A model unit arrives as one payload per decode step, all stamped with the unit's counter."""
    ledger = SessionActionLedger(session_id="s1")
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    ledger.note_input_unit(0, 1, modality="audio", origin="engine", commit_ns=101)
    boundary = {"token_id": 5, "kind": "chunk_eos"}
    restated = {"token_id": 5, "kind": "chunk_eos"}
    steps = (
        _payload(seq=1, unit_index=4),
        _payload(seq=2, unit_index=4, token_ids=(12,), logprobs=(-0.5,)),
        _payload(seq=3, unit_index=4, token_ids=(5,), logprobs=(-0.75,), terminators=(boundary,)),
        # The next unit's open restates the terminator under the closing unit's counter.
        _payload(
            seq=4,
            unit_index=4,
            token_ids=(5,),
            logprobs=(None,),
            kinds=("reemit",),
            reasons=("terminator_reemit",),
            terminators=(restated,),
        ),
    )
    # Each step joins unit 0 of the scope; the unit's row stays its first step's.
    assert [_ingest_r1(ledger, step) for step in steps] == [0, 0, 0, 0]
    ledger.seal_active_response("r1")
    [set_] = ledger.take_terminal_sets()
    assert set_.num_units() == 1
    assert set_.token_ids == (11, 12, 5, 5)
    assert set_.unit_offsets == (0, 4)
    assert set_.logprobs == (-0.25, -0.5, -0.75, None)
    assert set_.action_kinds == ("sampled", "sampled", "sampled", "reemit")
    assert set_.terminators == ((boundary, restated),)
    # The unannotated later steps leave the unit its first step's input annotation.
    assert (set_.input_origins, set_.input_commit_ns) == (("engine",), (101,))
    [record] = set_.records()
    assert [action.action_kind for action in record.actions] == ["sampled"] * 3 + ["reemit"]
    assert [action.token_id for action in record.actions] == [11, 12, 5, 5]


def test_a_new_unit_counter_opens_a_record_and_a_behind_one_is_fatal() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    assert _ingest_r1(ledger, _payload(seq=1, unit_index=7)) == 0
    assert _ingest_r1(ledger, _payload(seq=2, unit_index=7)) == 0
    assert _ingest_r1(ledger, _payload(seq=3, unit_index=8, token_ids=(13,), logprobs=(-0.5,))) == 1
    with pytest.raises(ActionLedgerError, match="unit_index 7 is behind the scope's unit 8") as exc_info:
        _ingest_r1(ledger, _payload(seq=4, unit_index=7))
    assert exc_info.value.code == "action_capture_invalid"
    ledger.seal_active_response("r1")
    [set_] = ledger.take_terminal_sets()
    assert set_.num_units() == 2
    assert set_.unit_offsets == (0, 2, 3)
    assert set_.token_ids == (11, 11, 13)


def test_epoch_mismatch_and_stage_mismatch_are_invalid() -> None:
    ledger = SessionActionLedger(session_id="s1")
    with pytest.raises(ActionLedgerError, match="epoch"):
        ledger.ingest(_payload(seq=1, epoch=3), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    with pytest.raises(ActionLedgerError, match="stage"):
        ledger.ingest(_payload(seq=1, stage_id=2), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")


def test_response_binding_promotes_listening_scope() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(_payload(seq=1), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    # The response binding trails the speaking unit; the listening scope is
    # promoted in place so ordering holds.
    ledger.ingest(_payload(seq=2), epoch=0, turn_id=1, response_id="r1", stage_id=0, input_modality="")
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)

    # Promoted in place: the scope keeps its units and now answers to r1.
    assert ledger.open_scope_response_id == "r1"
    ledger.seal_active_response("r1")
    [spoken] = ledger.take_terminal_sets()
    assert spoken.response_id == "r1"
    assert spoken.num_units() == 2


def test_bind_response_seals_a_pure_listening_scope() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(_payload(seq=1), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    # No promotion ever happened (the response's first payload has not
    # arrived); the engine opening the response seals the listening period.
    ledger.bind_response("r1", epoch=0, turn_id=2, response_index=1)
    [listening] = ledger.take_terminal_sets()
    assert listening.response_id is None
    assert listening.status == "completed"
    assert listening.num_units() == 1


def test_retention_window_is_bounded_and_overflow_is_loud() -> None:
    assert RETAINED_SEALED_SETS == 1
    ledger = SessionActionLedger(session_id="s1")
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    ledger.ingest(_payload(seq=1), epoch=0, turn_id=1, response_id="r1", stage_id=0, input_modality="")
    ledger.seal_active_response("r1")  # sealed slot now holds r1
    ledger.bind_response("r2", epoch=0, turn_id=2, response_index=2)
    ledger.ingest(_payload(seq=2), epoch=0, turn_id=2, response_id="r2", stage_id=0, input_modality="")
    with pytest.raises(ActionLedgerError, match="not spilled") as exc_info:
        ledger.seal_active_response("r2")  # overflow: r1 uncollected
    assert exc_info.value.code == "action_capture_retention_overflow"
    # Spilling the oldest sealed set clears the window; the next seal succeeds.
    assert ledger.pop_oldest_sealed() is not None
    ledger.seal_active_response("r2")


def test_seal_statuses_for_close_interruption_and_cancel() -> None:
    for seal, expected in (
        (lambda ledger: ledger.seal_for_close(), "truncated_close"),
        (lambda ledger: ledger.seal_for_interruption(), "truncated_interruption"),
        (lambda ledger: ledger.seal_for_cancel(), "truncated_cancel"),
    ):
        ledger = SessionActionLedger(session_id="s1")
        ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
        ledger.ingest(_payload(seq=1), epoch=0, turn_id=1, response_id="r1", stage_id=0, input_modality="")
        seal(ledger)
        set_ = ledger.take_terminal_sets()[0]
        assert set_.status == expected
        assert set_.num_units() == 1  # partial set kept, never dropped


def test_seed_contradiction_within_scope_is_invalid() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(_payload(seq=1, seed=7), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    with pytest.raises(ActionLedgerError, match="seed"):
        ledger.ingest(_payload(seq=2, seed=8), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")


def test_record_set_wire_roundtrip() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    provenance = {"minicpmo_duplex": {"sampled_token": 4}}
    ledger.ingest(
        _payload(
            seq=1,
            token_ids=(11, 12),
            logprobs=(-0.25, None),
            kinds=("sampled", "reemit"),
            reasons=(None, ""),
            terminators=({"token_id": 12, "kind": "chunk_eos"},),
            model_actions=(provenance, None),
        ),
        epoch=0,
        turn_id=1,
        response_id="r1",
        stage_id=0,
        input_modality="",
    )
    ledger.seal_active_response("r1")
    set_ = ledger.take_terminal_sets()[0]
    wire = set_.to_wire()
    restored = DuplexActionRecordSet.from_wire(wire)
    assert restored.token_ids == set_.token_ids
    assert restored.logprobs == (-0.25, None)
    assert restored.action_kinds == ("sampled", "reemit")
    assert restored.terminators == (({"token_id": 12, "kind": "chunk_eos"},),)
    assert [record.actions[0].token_id for record in restored.records()] == [11]
    assert restored.unit_offsets == set_.unit_offsets
    assert wire["model_actions"] == [[provenance, {}]]
    assert restored.model_actions == set_.model_actions == ((provenance, {}),)
    assert [action.model for record in restored.records() for action in record.actions] == [provenance, {}]
    bare = DuplexActionRecordSet.from_wire({key: value for key, value in wire.items() if key != "model_actions"})
    assert bare.model_actions == (({}, {}),)
    columns: list[object] = [[[{}]], [[{}, {}, {}]], [[{}, "x"]], {"k": 1}, [{"k": 1}], 0]
    for column in columns:
        with pytest.raises(ActionPayloadError, match="model_actions"):
            DuplexActionRecordSet.from_wire({**wire, "model_actions": column})


def test_pop_oldest_sealed_spills_in_seal_order_until_the_window_has_room() -> None:
    ledger = SessionActionLedger(session_id="s1")
    assert ledger.pop_oldest_sealed() is None
    ledger.ingest(_payload(seq=1), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    ledger.bind_response("r1", epoch=0, turn_id=2, response_index=1)  # seals the listening period: window full
    spilled = ledger.pop_oldest_sealed()
    assert (spilled.response_id, spilled.num_units()) == (None, 1)
    ledger.ingest(_payload(seq=2), epoch=0, turn_id=2, response_id="r1", stage_id=0, input_modality="")
    ledger.seal_active_response("r1")
    next_ = ledger.pop_oldest_sealed()
    assert (next_.response_id, next_.num_units()) == ("r1", 1)
    # The window is empty again; there is nothing more to spill.
    assert ledger.pop_oldest_sealed() is None


def test_in_flight_listening_unit_joins_the_sealed_scope() -> None:
    """A unit sampled under the listening seed lands there after the response bind.

    The seeds are the producer's, derived from the scope indexes the engine stamps:
    ``-1`` for a session's first listening scope, the response's bind count for it.
    """
    listen_seed, response_seed = capture_seed(7, 0, -1), capture_seed(7, 0, 1)
    ledger = SessionActionLedger(session_id="s1")
    ledger.note_input_unit(0, 1, modality="audio", origin="client", commit_ns=5)
    ledger.ingest(
        _payload(seq=1, unit_index=3, seed=listen_seed, response_index=-1),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    # The step still in flight shares the listening unit's counter, then one more unit of that draw.
    ledger.ingest(
        _payload(seq=2, unit_index=3, seed=listen_seed, response_index=-1, token_ids=(12,), logprobs=(-0.5,)),
        epoch=0,
        turn_id=1,
        response_id="r1",
        stage_id=0,
        input_modality="",
    )
    ledger.ingest(
        _payload(seq=3, unit_index=4, seed=listen_seed, response_index=-1, token_ids=(13,), logprobs=(-0.4,)),
        epoch=0,
        turn_id=1,
        response_id="r1",
        stage_id=0,
        input_modality="",
    )
    ledger.ingest(
        _payload(seq=4, unit_index=5, seed=response_seed, response_index=1, token_ids=(14,), logprobs=(-0.1,)),
        epoch=0,
        turn_id=1,
        response_id="r1",
        stage_id=0,
        input_modality="",
    )
    ledger.seal_for_close()
    sets = ledger.take_terminal_sets()
    listening = next(item for item in sets if item.response_id is None)
    response = next(item for item in sets if item.response_id == "r1")
    assert listening.num_units() == 2
    assert listening.effective_seed == listen_seed
    assert listening.token_ids == (11, 12, 13)
    assert listening.unit_offsets == (0, 2, 3)
    assert response.num_units() == 1
    assert response.effective_seed == response_seed
    assert response.token_ids == (14,)


def test_unit_in_flight_when_cancel_seals_its_response_joins_the_sealed_response() -> None:
    """A response unit sampled before a cancel lands after the cancel sealed its response.

    It returns to that response, and the listening scope the next unit opens is
    a new one: a second listening scope of the same turn seals under its own key.
    """
    response_seed, second_listen_seed = capture_seed(7, 0, 1), capture_seed(7, 0, -2)
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(
        _payload(seq=1, seed=capture_seed(7, 0, -1), response_index=-1),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    ledger.ingest(
        _payload(seq=2, seed=response_seed, response_index=1, token_ids=(12,)),
        epoch=0,
        turn_id=1,
        response_id="r1",
        stage_id=0,
        input_modality="",
    )
    spilled = ledger.pop_oldest_sealed()
    ledger.seal_for_cancel()
    ledger.ingest(
        _payload(seq=3, seed=response_seed, response_index=1, token_ids=(13,)),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.ingest(
        _payload(seq=4, seed=second_listen_seed, response_index=-2, token_ids=(14,)),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.seal_for_close()
    [response, second_listen] = ledger.take_terminal_sets()
    assert (spilled.response_id, spilled.token_ids, spilled.effective_seed) == (None, (11,), capture_seed(7, 0, -1))
    assert (response.response_id, response.status, response.token_ids, response.effective_seed) == (
        "r1",
        "truncated_cancel",
        (12, 13),
        response_seed,
    )
    assert (second_listen.response_id, second_listen.status, second_listen.effective_seed) == (
        None,
        "truncated_close",
        second_listen_seed,
    )


def test_listen_payload_after_a_bind_joins_the_listening_set_opened_at_submission() -> None:
    """The listening scope opened at submission seals with its index at the bind and takes its first late unit."""
    ledger = SessionActionLedger(session_id="s1")
    ledger.open_listening_scope(-2, epoch=0, turn_id=1)
    ledger.note_input_unit(0, 2, modality="audio", origin="client", commit_ns=5)
    ledger.bind_response("r2", epoch=0, turn_id=1, response_index=2)
    assert ledger.has_open_scope is True
    late = _payload(seq=2, seed=capture_seed(7, 0, -2), response_index=-2, token_ids=(11,), unit_index=2)
    assert ledger.ingest(late, epoch=0, turn_id=1, response_id="r2", stage_id=0, input_modality="") == 0
    sealed = ledger.pop_oldest_sealed()
    assert sealed.response_id is None and sealed.token_ids == (11,)
    assert sealed.effective_seed == capture_seed(7, 0, -2) and sealed.unit_offsets == (0, 1)
    assert ledger.open_scope_response_id == "r2"


def test_first_payload_of_a_response_cancelled_before_any_payload_joins_its_sealed_set() -> None:
    """The bind records the response's scope index, so a set sealed empty still takes its first late unit.

    Left to the listening scope the cancel opened, that unit would hand it the
    response's seed, and the next listening unit would contradict it.
    """
    response_seed, second_listen_seed = capture_seed(7, 0, 1), capture_seed(7, 0, -2)
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(
        _payload(seq=1, seed=capture_seed(7, 0, -1), response_index=-1),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.note_input_unit(0, 1, modality="audio", origin="client", commit_ns=5)
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    spilled = ledger.pop_oldest_sealed()
    ledger.seal_for_cancel()
    late = _payload(seq=2, seed=response_seed, response_index=1, token_ids=(12,), model_actions=({"draw": 1},))
    assert ledger.ingest(late, epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="") == 0
    assert ledger.has_open_scope is False
    with pytest.raises(ActionLedgerError, match="not a monotone continuation"):
        ledger.ingest(
            _payload(seq=2, seed=response_seed, response_index=1, token_ids=(13,), logprobs=(-0.5,)),
            epoch=0,
            turn_id=1,
            response_id=None,
            stage_id=0,
            input_modality="",
        )
    ledger.ingest(
        _payload(seq=3, seed=second_listen_seed, response_index=-2, token_ids=(14,)),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.seal_for_close()
    [response, second_listen] = ledger.take_terminal_sets()
    assert (spilled.response_id, spilled.token_ids, spilled.effective_seed) == (None, (11,), capture_seed(7, 0, -1))
    assert (response.response_id, response.status, response.token_ids, response.effective_seed) == (
        "r1",
        "truncated_cancel",
        (12,),
        response_seed,
    )
    assert response.num_units() == 1
    assert response.unit_offsets == (0, 1)
    assert response.stage_ids == (0,)
    assert response.input_modalities == ("audio",)
    assert response.input_origins == ("client",)
    assert response.input_commit_ns == (5,)
    assert len(response.emission_ns) == 1
    assert response.sampling_params == ({"temperature": 0.7, "top_p": 0.8, "top_k": 20},)
    assert response.terminators == ((),)
    assert response.model_actions == (({"draw": 1},),)
    assert [(stream.name, stream.stage, stream.modality) for stream in response.streams] == [("content", 0, "audio")]
    assert response.model == {"rep_penalty": 1.05}
    assert [record.effective_seed for record in response.records()] == [response_seed]
    assert (second_listen.response_id, second_listen.status, second_listen.token_ids, second_listen.effective_seed) == (
        None,
        "truncated_close",
        (14,),
        second_listen_seed,
    )


def test_straggler_of_a_spilled_scope_is_dropped_not_folded_into_the_open_scope() -> None:
    """A late unit of a sealed set already spilled lands in no other scope.

    Its scope index is still sealed, so it cannot seed the open response; its
    input annotation leaves with it, so the response's own unit keeps its own.
    """
    ledger = SessionActionLedger(session_id="s1")
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    ledger.note_input_unit(0, 1, modality="audio", origin="client", commit_ns=1)
    ledger.seal_for_cancel()
    spilled = ledger.pop_oldest_sealed()
    assert (spilled.response_id, spilled.status, spilled.num_units()) == ("r1", "truncated_cancel", 0)
    ledger.open_listening_scope(-1, epoch=0, turn_id=2)
    ledger.bind_response("r2", epoch=0, turn_id=2, response_index=2)
    ledger.note_input_unit(0, 2, modality="audio", origin="client", commit_ns=2)
    late = _payload(seq=1, seed=capture_seed(7, 0, 1), response_index=1, token_ids=(12,))
    assert ledger.ingest(late, epoch=0, turn_id=2, response_id="r2", stage_id=0, input_modality="") == -1
    assert ledger.has_open_scope is True
    assert ledger.open_scope_response_id == "r2"
    assert ledger.dropped_stragglers == 1
    later_step = _payload(seq=2, unit_index=1, seed=capture_seed(7, 0, 1), response_index=1, token_ids=(14,))
    assert ledger.ingest(later_step, epoch=0, turn_id=2, response_id="r2", stage_id=0, input_modality="") == -1
    assert ledger.dropped_stragglers == 1
    own = _payload(seq=3, seed=capture_seed(7, 0, 2), response_index=2, token_ids=(13,))
    assert ledger.ingest(own, epoch=0, turn_id=2, response_id="r2", stage_id=0, input_modality="") == 0
    ledger.seal_for_close()
    [listening, response] = ledger.take_terminal_sets()
    assert (listening.response_id, listening.num_units()) == (None, 0)
    assert (response.response_id, response.token_ids, response.num_units()) == ("r2", (13,), 1)
    assert (response.effective_seed, response.input_commit_ns) == (capture_seed(7, 0, 2), (2,))


def test_payload_whose_scope_index_contradicts_the_open_scope_is_invalid() -> None:
    """A payload stamped under a scope that is neither open nor sealed belongs to no scope the ledger knows."""
    ledger = SessionActionLedger(session_id="s1")
    ledger.bind_response("r2", epoch=0, turn_id=1, response_index=2)
    with pytest.raises(ActionLedgerError, match="scope index 3 contradicts open scope index 2") as exc_info:
        ledger.ingest(
            _payload(seq=1, response_index=3), epoch=0, turn_id=1, response_id="r2", stage_id=0, input_modality=""
        )
    assert exc_info.value.code == "action_capture_invalid"
    ledger.seal_active_response("r2")
    [set_] = ledger.take_terminal_sets()
    assert set_.num_units() == 0


def test_late_listening_steps_keep_their_per_action_provenance() -> None:
    """A straggler folds into the sealed set's last unit or opens a new one; either way its entry lands on its own action."""
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(
        _payload(seq=1, unit_index=3, seed=11, response_index=0, model_actions=({"draw": 1},)),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    for seq, unit_index, token_id, entry in ((2, 3, 12, {"draw": 2}), (3, 4, 13, {"draw": 3})):
        ledger.ingest(
            _payload(
                seq=seq,
                unit_index=unit_index,
                token_ids=(token_id,),
                logprobs=(-0.5,),
                seed=11,
                response_index=0,
                model_actions=(entry,),
            ),
            epoch=0,
            turn_id=1,
            response_id="r1",
            stage_id=0,
            input_modality="",
        )
    [listening] = ledger.take_terminal_sets()
    assert listening.model_actions == (({"draw": 1}, {"draw": 2}), ({"draw": 3},))


def test_non_monotone_listening_straggler_does_not_enter_the_response_scope() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(
        _payload(seq=2, unit_index=3, seed=11, response_index=0),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    with pytest.raises(ActionLedgerError, match="not a monotone continuation"):
        ledger.ingest(
            _payload(seq=1, unit_index=3, seed=11, response_index=0, token_ids=(12,), logprobs=(-0.5,)),
            epoch=0,
            turn_id=1,
            response_id="r1",
            stage_id=0,
            input_modality="",
        )
    assert ledger.open_scope_response_id == "r1"


def test_response_seeded_payload_does_not_join_the_listening_scope() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(
        _payload(seq=1, unit_index=1, seed=11),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    ledger.ingest(
        _payload(seq=2, unit_index=2, seed=22, token_ids=(9,), logprobs=(-0.2,)),
        epoch=0,
        turn_id=1,
        response_id="r1",
        stage_id=0,
        input_modality="",
    )
    ledger.seal_for_close()
    sets = ledger.take_terminal_sets()
    listening = next(item for item in sets if item.response_id is None)
    response = next(item for item in sets if item.response_id == "r1")
    assert listening.num_units() == 1
    assert listening.token_ids == (11,)
    assert response.token_ids == (9,)
    assert response.effective_seed == 22


def test_unreserved_capture_seq_is_engine_origin() -> None:
    """A later unit of one append consumes no new client chunk."""
    ledger = SessionActionLedger(session_id="s1")
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    ledger.note_input_unit(0, 1, modality="audio", origin="client", commit_ns=9)
    _ingest_r1(ledger, _payload(seq=1, unit_index=1))
    _ingest_r1(ledger, _payload(seq=2, unit_index=2, token_ids=(12,), logprobs=(-0.5,)))
    ledger.seal_active_response("r1")
    [set_] = ledger.take_terminal_sets()
    assert set_.input_origins == ("client", "engine")
    assert set_.input_commit_ns == (9, None)


def test_take_terminal_sets_drains_everything() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(_payload(seq=1), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality="")
    ledger.bind_response("r1", epoch=0, turn_id=2, response_index=1)
    ledger.ingest(_payload(seq=2), epoch=0, turn_id=2, response_id="r1", stage_id=0, input_modality="")
    ledger.seal_for_close()
    sets = ledger.take_terminal_sets()
    assert [set_.response_id for set_ in sets] == [None, "r1"]
    assert ledger.take_terminal_sets() == []


def test_empty_model_namespace_keeps_an_earlier_entry() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    ledger.note_input_unit(0, 1, modality="audio", origin="client", commit_ns=1)
    _ingest_r1(ledger, _payload(seq=1, unit_index=1, model={"producer": {"raw_draw": 7}}))
    ledger.note_input_unit(0, 2, modality="audio", origin="client", commit_ns=2)
    _ingest_r1(
        ledger,
        _payload(seq=2, unit_index=2, token_ids=(12,), logprobs=(-0.1,), model={"producer": {}}),
    )
    ledger.seal_active_response("r1")
    [set_] = ledger.take_terminal_sets()
    assert set_.num_units() == 2
    assert set_.model == {"producer": {"raw_draw": 7}}


def test_per_action_provenance_stays_with_its_action_across_the_scope() -> None:
    """The scope-level ``model`` merges; ``model_actions`` never does: each action keeps its own step's entry.

    Two decode steps of one unit with different draws, a unit whose payloads carry no column, and a later unit
    that does: the folded unit's actions keep their own mappings, the unannotated unit's action an empty one.
    """
    first = {"minicpmo_duplex": {"sampled_token": 17}}
    second = {"minicpmo_duplex": {"sampled_token": 23}}
    third = {"minicpmo_duplex": {"sampled_token": 29}}
    ledger = SessionActionLedger(session_id="s1")
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    assert (
        _ingest_r1(
            ledger,
            _payload(
                seq=1,
                unit_index=1,
                token_ids=(11, 12),
                logprobs=(-0.25, None),
                kinds=("sampled", "reemit"),
                model_actions=(first, None),
            ),
        )
        == 0
    )
    assert (
        _ingest_r1(ledger, _payload(seq=2, unit_index=1, token_ids=(13,), logprobs=(-0.5,), model_actions=(second,)))
        == 0
    )
    assert _ingest_r1(ledger, _payload(seq=3, unit_index=2, token_ids=(14,), logprobs=(-0.5,))) == 1
    assert (
        _ingest_r1(ledger, _payload(seq=4, unit_index=3, token_ids=(15,), logprobs=(-0.5,), model_actions=(third,)))
        == 2
    )
    ledger.seal_active_response("r1")
    [set_] = ledger.take_terminal_sets()
    assert set_.unit_offsets == (0, 3, 4, 5)
    assert set_.model_actions == ((first, {}, second), ({},), (third,))
    assert [action.model for record in set_.records() for action in record.actions] == [first, {}, second, {}, third]
    assert set_.model == {"rep_penalty": 1.05}


@pytest.mark.parametrize(
    ("model_actions", "expected"),
    [
        pytest.param(None, [{}, {}, {}], id="absent-column"),
        pytest.param((({"k": 1}, {"k": 2}),), [{"k": 1}, {"k": 2}, {}], id="short-column"),
        pytest.param((({"k": 1},), ({"k": 3},)), [{"k": 1}, {}, {"k": 3}], id="short-unit"),
    ],
)
def test_records_tolerate_a_missing_or_partial_model_actions_column(model_actions, expected) -> None:
    """Direct construction skips ``from_wire``'s fill-in: an absent column, a unit it does not reach, or an action a unit's tuple does not reach reads as an empty ``model``."""
    set_ = DuplexActionRecordSet(
        session_id="s1",
        response_id="r1",
        epoch=0,
        turn_id=1,
        status="completed",
        token_ids=(11, 12, 13),
        logprobs=(-0.25, None, -0.5),
        action_kinds=("sampled", "reemit", "sampled"),
        reason_codes=("", "terminator_reemit", ""),
        stream_names=("content", "boundary", "content"),
        unit_offsets=(0, 2, 3),
        stage_ids=(0, 0),
        input_modalities=("audio", "audio"),
        input_origins=("client", "client"),
        input_commit_ns=(101, None),
        emission_ns=(1000, 1001),
        sampling_params=({"temperature": 0.7}, {"temperature": 0.7}),
    )
    if model_actions is not None:
        set_ = replace(set_, model_actions=model_actions)
    assert [action.model for record in set_.records() for action in record.actions] == expected


def test_rejected_seed_mismatch_leaves_the_scope_unchanged() -> None:
    """A step whose seed contradicts its scope is rejected whole, tokens included."""
    ledger = SessionActionLedger(session_id="s1")
    ledger.bind_response("r1", epoch=0, turn_id=1, response_index=1)
    ledger.ingest(_payload(seq=1), epoch=0, turn_id=1, response_id="r1", stage_id=0, input_modality="")
    with pytest.raises(ActionLedgerError, match="contradicts scope seed"):
        ledger.ingest(
            _payload(seq=2, unit_index=2, token_ids=(12,), seed=43),
            epoch=0,
            turn_id=1,
            response_id="r1",
            stage_id=0,
            input_modality="",
        )
    ledger.seal_active_response("r1")
    [set_] = ledger.take_terminal_sets()
    assert set_.token_ids == (11,)
    assert set_.effective_seed == 42


def test_payload_for_another_session_is_rejected_before_any_change() -> None:
    ledger = SessionActionLedger(session_id="s1")
    with pytest.raises(ActionLedgerError, match="does not belong to session"):
        ledger.ingest(
            _payload(seq=1, session_id="s2"), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality=""
        )
    assert ledger.has_open_scope is False


def test_straggler_without_a_seed_folds_into_the_sealed_listening_scope() -> None:
    """A unit in flight when listening seals returns to its own set without a seed to match on."""
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(
        _payload(seq=1, seed=None, response_index=0),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.bind_response("r1", epoch=0, turn_id=2, response_index=1)
    ledger.ingest(
        _payload(seq=2, unit_index=1, seed=None, response_index=0),
        epoch=0,
        turn_id=2,
        response_id="r1",
        stage_id=0,
        input_modality="",
    )
    [listening] = ledger.take_terminal_sets()
    assert listening.response_id is None
    assert listening.num_units() == 1
    assert listening.unit_offsets == (0, 2)
    assert listening.token_ids == (11, 11)


def test_straggler_with_a_contradicting_seed_is_invalid() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(
        _payload(seq=1, seed=42, response_index=0), epoch=0, turn_id=1, response_id=None, stage_id=0, input_modality=""
    )
    ledger.bind_response("r1", epoch=0, turn_id=2, response_index=1)
    with pytest.raises(ActionLedgerError, match="contradicts sealed scope"):
        ledger.ingest(
            _payload(seq=2, unit_index=1, seed=43, response_index=0),
            epoch=0,
            turn_id=2,
            response_id="r1",
            stage_id=0,
            input_modality="",
        )


def test_decode_rejects_mistyped_columns_with_the_typed_error() -> None:
    """Every schema violation surfaces as ActionPayloadError, never as a bare TypeError or KeyError."""
    base = dict(decode_unit_payload(_payload(seq=1)))
    bad_payloads = {
        "kind not a string": {
            **base,
            "action_kinds": [["sampled"], "sampled"],
            "token_ids": [11, 12],
            "logprobs": [-0.1, -0.1],
        },
        "stream missing stage": {**base, "streams": [{"name": "content"}]},
        "sampled without logprob": {**base, "logprobs": [None]},
        "reemit with logprob": {**base, "action_kinds": ["reemit"]},
        "session id not a string": {**base, "session_id": 7},
        "reason code not a string": {**base, "reason_codes": [1]},
        "terminators not a list": {**base, "terminators": {"token_id": 1, "kind": "chunk_eos"}},
        "seed not an integer": {**base, "effective_seed": []},
        "seed string": {**base, "effective_seed": "bad"},
        "seed boolean": {**base, "effective_seed": True},
        "seed float": {**base, "effective_seed": 1.5},
    }
    for name, bad in bad_payloads.items():
        with pytest.raises(ActionPayloadError):
            decode_unit_payload(bad)
        assert name  # each case is its own assertion target
    forced_with_the_policy_draw = {**base, "action_kinds": ["forced"], "logprobs": [-0.25]}
    assert decode_unit_payload(forced_with_the_policy_draw)["action_kinds"] == ["forced"]
    forced_without_a_draw = {**base, "action_kinds": ["forced"], "logprobs": [None]}
    assert decode_unit_payload(forced_without_a_draw)["logprobs"] == [None]


def test_late_listening_step_seed_is_recorded_and_later_steps_must_agree() -> None:
    """A sealed listening scope without a seed takes the first late step's seed, then holds it."""
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(
        _payload(seq=1, seed=None, response_index=0),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.bind_response("r1", epoch=0, turn_id=2, response_index=1)
    ledger.ingest(
        _payload(seq=2, unit_index=1, seed=42, response_index=0),
        epoch=0,
        turn_id=2,
        response_id="r1",
        stage_id=0,
        input_modality="",
    )
    [listening] = ledger.take_terminal_sets()
    assert listening.effective_seed == 42
    assert listening.num_units() == 1


def test_late_listening_step_with_another_seed_is_rejected_once_the_scope_has_one() -> None:
    ledger = SessionActionLedger(session_id="s1")
    ledger.ingest(
        _payload(seq=1, seed=None, response_index=0),
        epoch=0,
        turn_id=1,
        response_id=None,
        stage_id=0,
        input_modality="",
    )
    ledger.bind_response("r1", epoch=0, turn_id=2, response_index=1)
    ledger.ingest(
        _payload(seq=2, unit_index=1, seed=42, response_index=0),
        epoch=0,
        turn_id=2,
        response_id="r1",
        stage_id=0,
        input_modality="",
    )
    with pytest.raises(ActionLedgerError, match="contradicts sealed scope"):
        ledger.ingest(
            _payload(seq=3, unit_index=1, seed=43, response_index=0),
            epoch=0,
            turn_id=2,
            response_id="r1",
            stage_id=0,
            input_modality="",
        )


def test_in_progress_is_exported_beside_the_seal_statuses() -> None:
    """Consumers pin their status vocabulary to this module: the engine seals only the four."""
    assert STATUS_IN_PROGRESS == "in_progress"
    assert STATUS_IN_PROGRESS not in RECORD_STATUSES
    assert RECORD_STATUSES == {"completed", "truncated_close", "truncated_interruption", "truncated_cancel"}
