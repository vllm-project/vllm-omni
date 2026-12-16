# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""A delayed listen from earlier input must not complete a committed clip."""

import pytest

from vllm_omni.benchmarks.duplex.omni_duplex_eval_runner import _residual_unit_decided

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]


def commit():
    return {
        "type": "input_audio_buffer.committed",
        "item_id": "clip-end",
        "event": {"epoch": 0, "processing_required": True},
    }


def listen():
    return {"type": "response.listen", "response": {"metadata": {"model_listen": True}}}


def processed(*, item_id="clip-end", epoch=0, model_listen=True):
    return {
        "type": "duplex.input.processed",
        "event": {"item_id": item_id, "epoch": epoch, "model_listen": model_listen},
    }


@pytest.mark.parametrize("timeout_fallback", [False, True])
def test_old_listen_cannot_close_clip_with_unconsumed_input(timeout_fallback):
    # Reproduced cold C8: commit arrives at 20.6 s, but the first input unit's
    # listen only arrives at 23.6 s. Event arrival order does not identify the unit.
    events = [commit(), listen()]
    assert not _residual_unit_decided(events, 0, settled_silence_is_terminal=timeout_fallback)
    events.append(processed())
    assert _residual_unit_decided(events, 0, settled_silence_is_terminal=timeout_fallback)


@pytest.mark.parametrize("wrong", [processed(item_id="previous-clip"), processed(epoch=1)])
def test_consumption_ack_must_match_committed_item_and_epoch(wrong):
    assert not _residual_unit_decided([commit(), wrong, listen()], 0)


def test_old_response_done_does_not_satisfy_input_barrier():
    events = [
        commit(),
        {"type": "response.created", "response_id": "old"},
        {"type": "response.done", "response": {"id": "old", "status": "completed"}},
    ]
    assert not _residual_unit_decided(events, 0)
    events.append(processed(model_listen=False))
    assert not _residual_unit_decided(events, 0)
    events.extend(
        [
            {"type": "response.created", "response_id": "last"},
            {"type": "response.done", "response": {"id": "last", "status": "completed"}},
        ]
    )
    assert _residual_unit_decided(events, 0)


def test_processing_ack_does_not_finish_open_response():
    events = [{"type": "response.created", "response_id": "speaking"}, commit(), processed()]
    assert not _residual_unit_decided(events, 1)
    events.append({"type": "response.done", "response": {"id": "speaking", "status": "completed"}})
    assert _residual_unit_decided(events, 1)


def test_legacy_server_without_processing_contract_keeps_existing_behavior():
    assert _residual_unit_decided([{"type": "input_audio_buffer.committed"}, listen()], 0)


def test_uncorrelated_failed_response_settles_only_at_deadline_without_processing_ack():
    events = [commit(), {"type": "response.done", "response": {"id": "failed", "status": "failed"}}]
    assert not _residual_unit_decided(events, 0)
    assert _residual_unit_decided(events, 0, settled_silence_is_terminal=True)


@pytest.mark.parametrize("timeout_fallback", [False, True])
@pytest.mark.parametrize("already_open", [False, True])
def test_speaking_unit_waits_for_its_turn_despite_padding(timeout_fallback, already_open):
    def created(response_id, turn):
        return {
            "type": "response.created",
            "response": {"id": response_id, "metadata": {"duplex_event": {"epoch": 0, "model_turn_id": turn}}},
        }

    def done(response_id):
        return {"type": "response.done", "response": {"id": response_id, "status": "completed"}}

    ack = processed(model_listen=False)
    ack["event"]["model_turn_id"] = 7
    reply = created("clip", 7)
    events = [reply] if already_open else []
    start = len(events)
    events.extend([commit(), ack, listen(), created("other", 6), done("other")])
    assert not _residual_unit_decided(events, start, settled_silence_is_terminal=timeout_fallback)
    if not already_open:
        events.append(reply)
    events.append(done("clip"))
    assert _residual_unit_decided(events, start, settled_silence_is_terminal=timeout_fallback)


def test_speaking_ack_without_turn_id_ignores_padding_and_timeout_fallback():
    events = [
        {"type": "response.created", "response_id": "old"},
        commit(),
        processed(model_listen=False),
        {"type": "response.done", "response": {"id": "old", "status": "completed"}},
        listen(),
    ]
    assert not _residual_unit_decided(events, 1, settled_silence_is_terminal=True)


def test_cancelled_bound_response_cannot_be_replaced_by_another_completion_for_the_same_turn():
    ack = processed(model_listen=False)
    ack["event"].update(model_turn_id=7, response_id="bound")
    terminal_listen = listen()
    terminal_listen["response"]["metadata"].update(
        reason="model_turn_completed_without_output", epoch=0, vllm_omni={"model_turn_id": 7}
    )
    events = [
        commit(),
        {"type": "response.created", "response_id": "bound"},
        ack,
        {"type": "response.done", "response": {"id": "bound", "status": "cancelled"}},
        {
            "type": "response.created",
            "response": {"id": "other", "metadata": {"duplex_event": {"epoch": 0, "model_turn_id": 7}}},
        },
    ]
    assert not _residual_unit_decided([*events, {"type": "response.done", "response_id": "other"}], 0)
    assert not _residual_unit_decided([*events[:4], terminal_listen], 0)


def test_malformed_processing_promise_reports_missing_item():
    event = commit()
    del event["item_id"]
    with pytest.raises(ValueError, match="missing its item_id"):
        _residual_unit_decided([event], 0)


@pytest.mark.parametrize(
    ("reason", "turn", "epoch"),
    [
        ("model_listen", 7, 0),
        ("model_turn_completed_without_output", 6, 0),
        ("model_turn_completed_without_output", 7, 1),
        ("continuation_limit", 6, 0),
        ("continuation_limit", 7, 1),
    ],
)
def test_other_terminal_listen_cannot_close_speaking_turn(reason, turn, epoch):
    ack = processed(model_listen=False)
    ack["event"]["model_turn_id"] = 7
    event = listen()
    event["response"]["metadata"].update(reason=reason, epoch=epoch, vllm_omni={"model_turn_id": turn})
    assert not _residual_unit_decided([commit(), ack, event], 0, settled_silence_is_terminal=True)


@pytest.mark.parametrize("accepted", [commit(), {"type": "input_audio_buffer.committed"}], ids=["promised", "legacy"])
def test_unattributed_error_alone_can_only_settle_a_commit_at_the_deadline(accepted):
    events = [accepted, {"type": "error", "error": {"code": "runtime_data_plane_unterminated_unit"}}]
    assert not _residual_unit_decided(events, 0, last_unanswered_error=1)
    assert _residual_unit_decided(events, 0, last_unanswered_error=1, settled_silence_is_terminal=True)


def test_speaking_ack_supersedes_an_unanswered_error_after_commit():
    error = {"type": "error", "error": {"code": "runtime_data_plane_unterminated_unit"}}
    events = [commit(), error, processed(model_listen=False)]
    assert not _residual_unit_decided(events, 0, last_unanswered_error=1, settled_silence_is_terminal=True)
    events.append(error)
    assert not _residual_unit_decided(events, 0, last_unanswered_error=3)
    assert _residual_unit_decided(events, 0, last_unanswered_error=3, settled_silence_is_terminal=True)
