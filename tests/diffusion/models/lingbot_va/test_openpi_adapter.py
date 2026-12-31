# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import numpy as np
import pytest

from vllm_omni.diffusion.models.lingbot_va.actions import native_actions_to_openpi
from vllm_omni.diffusion.models.lingbot_va.adapter import LingBotOpenPIAdapter
from vllm_omni.diffusion.models.lingbot_va.session import (
    LingBotRequestRejectedError,
    LingBotSessionStateError,
    LingBotSlotPhase,
    LingBotWorkerBusyError,
)

from tests.diffusion.models.lingbot_va.fakes import FakeLingBotBackend, camera_observation, native_actions

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SESSION = "openpi-test:task-0"
PROMPT = "put both the alphabet soup and the tomato sauce in the basket"


def _reset_obs(prompt: str = PROMPT) -> dict[str, object]:
    return {**camera_observation(), "prompt": prompt}


def _feedback_obs(state: np.ndarray, *, frames: int = 12, **extra: object) -> dict[str, object]:
    return {
        "key_frames": [camera_observation(i, i + 1) for i in range(frames)],
        "state": state,
        **extra,
    }


def test_first_chunk_resets_then_infers() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)

    result = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs(), seed=100)

    assert [op["op"] for op in backend.ops] == ["reset", "infer"]
    assert backend.ops[0] == {"op": "reset", "prompt": PROMPT, "seed": 100}
    assert backend.ops[1]["agent_value"] == 0
    assert result.session_id == SESSION
    assert result.generation == 1
    assert result.chunk_index == 0
    assert result.context_updated is False
    assert np.array_equal(result.native_actions, native_actions())
    assert np.array_equal(result.wire_actions, native_actions_to_openpi(native_actions()))
    snapshot = adapter.snapshot()
    assert snapshot.phase is LingBotSlotPhase.AWAITING_UPDATE
    assert snapshot.next_chunk_index == 1


def test_next_chunk_updates_context_before_infer() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    first = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs(), seed=100)

    second = adapter.update_and_infer(
        session_id=SESSION,
        robot_obs=_feedback_obs(first.wire_actions, prompt=PROMPT),
    )

    assert [op["op"] for op in backend.ops] == ["reset", "infer", "update", "infer"]
    update = backend.ops[2]
    assert update["frames"] == 12
    assert update["first_agent"] == 0
    assert np.array_equal(update["state"], first.native_actions)
    assert backend.ops[3]["agent_value"] == 0
    assert second.generation == 1
    assert second.chunk_index == 1
    assert second.context_updated is True
    assert np.array_equal(second.native_actions, native_actions(1000))
    assert np.array_equal(second.wire_actions, native_actions_to_openpi(native_actions(1000)))
    assert adapter.snapshot().next_chunk_index == 2


def test_feedback_state_accepts_native_actions() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    first = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())

    adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(first.native_actions))

    assert np.array_equal(backend.ops[2]["state"], first.native_actions)


def test_third_chunk_uses_committed_chunk_index() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    first = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    second = adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(first.wire_actions))
    third = adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(second.wire_actions, frames=16))

    assert third.chunk_index == 2
    assert third.generation == 1
    assert [op["op"] for op in backend.ops] == ["reset", "infer", "update", "infer", "update", "infer"]
    assert backend.ops[4]["frames"] == 16
    assert np.array_equal(backend.ops[4]["state"], second.native_actions)


def test_replayed_feedback_is_rejected_before_backend_call_and_retry_succeeds() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    first = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    second = adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(first.wire_actions))
    third = adapter.update_and_infer(
        session_id=SESSION,
        robot_obs=_feedback_obs(second.wire_actions, frames=16),
    )
    replayed_feedback = _feedback_obs(second.wire_actions, frames=16)
    ops_before = list(backend.ops)
    snapshot_before = adapter.snapshot()

    with pytest.raises(LingBotRequestRejectedError, match="most recent action chunk"):
        adapter.update_and_infer(session_id=SESSION, robot_obs=replayed_feedback)

    assert backend.ops == ops_before
    assert adapter.snapshot() == snapshot_before
    assert snapshot_before.phase is LingBotSlotPhase.AWAITING_UPDATE
    assert snapshot_before.next_chunk_index == 3

    fourth = adapter.update_and_infer(
        session_id=SESSION,
        robot_obs=_feedback_obs(third.wire_actions, frames=16),
    )
    assert fourth.chunk_index == 3
    assert [op["op"] for op in backend.ops][-2:] == ["update", "infer"]


def test_mutating_returned_native_actions_does_not_change_feedback_validation() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    first = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    original_wire = first.wire_actions.copy()

    # An in-process caller reaches native_actions through the diagnostics payload.
    first.native_actions[0, 0, 0] = np.float32(123.0)
    mutated_wire = native_actions_to_openpi(first.native_actions)
    assert not np.array_equal(mutated_wire, original_wire)
    ops_before = list(backend.ops)
    snapshot_before = adapter.snapshot()

    with pytest.raises(LingBotRequestRejectedError, match="most recent action chunk"):
        adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(mutated_wire))

    assert backend.ops == ops_before
    assert adapter.snapshot() == snapshot_before

    second = adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(original_wire))
    assert second.chunk_index == 1
    assert [op["op"] for op in backend.ops][-2:] == ["update", "infer"]


def test_feedback_key_frame_count_follows_the_pending_chunk() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    first = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    ops_before = list(backend.ops)

    for wrong_frames in (11, 13, 16):
        with pytest.raises(ValueError, match="exactly 12 key frames"):
            adapter.update_and_infer(
                session_id=SESSION,
                robot_obs=_feedback_obs(first.wire_actions, frames=wrong_frames),
            )
        assert backend.ops == ops_before
        assert adapter.snapshot().phase is LingBotSlotPhase.AWAITING_UPDATE
        assert adapter.snapshot().next_chunk_index == 1

    second = adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(first.wire_actions))
    assert second.chunk_index == 1
    ops_before = list(backend.ops)

    for wrong_frames in (12, 15, 17):
        with pytest.raises(ValueError, match="exactly 16 key frames"):
            adapter.update_and_infer(
                session_id=SESSION,
                robot_obs=_feedback_obs(second.wire_actions, frames=wrong_frames),
            )
        assert backend.ops == ops_before
        assert adapter.snapshot().phase is LingBotSlotPhase.AWAITING_UPDATE
        assert adapter.snapshot().next_chunk_index == 2

    third = adapter.update_and_infer(
        session_id=SESSION,
        robot_obs=_feedback_obs(second.wire_actions, frames=16),
    )
    assert third.chunk_index == 2


def test_invalid_feedback_does_not_mutate_session_or_native_state() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    first = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    ops_before = list(backend.ops)

    with pytest.raises(ValueError, match="state"):
        adapter.update_and_infer(session_id=SESSION, robot_obs={"key_frames": [camera_observation()]})
    with pytest.raises(ValueError, match="differs"):
        adapter.update_and_infer(
            session_id=SESSION,
            robot_obs=_feedback_obs(first.wire_actions, prompt="a different task"),
        )

    assert backend.ops == ops_before
    assert adapter.snapshot().phase is LingBotSlotPhase.AWAITING_UPDATE
    retry = adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(first.wire_actions))
    assert retry.chunk_index == 1


def test_feedback_before_reset_is_rejected() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    with pytest.raises(LingBotSessionStateError, match="empty"):
        adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(native_actions()))
    assert backend.ops == []


def test_invalid_reset_does_not_clear_existing_native_session() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    first = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs(), seed=100)
    ops_before = list(backend.ops)

    with pytest.raises(ValueError, match="prompt"):
        adapter.reset_and_infer(session_id=SESSION, robot_obs=camera_observation())

    assert backend.ops == ops_before
    snapshot = adapter.snapshot()
    assert snapshot.phase is LingBotSlotPhase.AWAITING_UPDATE
    assert snapshot.generation == first.generation
    assert adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(first.wire_actions)).chunk_index == 1


def test_second_session_cannot_steal_worker() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    ops_before = list(backend.ops)

    with pytest.raises(LingBotWorkerBusyError):
        adapter.reset_and_infer(session_id="openpi-test:task-1", robot_obs=_reset_obs())

    assert backend.ops == ops_before
    assert adapter.snapshot().session_id == SESSION


def test_cross_session_feedback_is_rejected() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    first = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())

    with pytest.raises(LingBotRequestRejectedError):
        adapter.update_and_infer(session_id="openpi-test:other", robot_obs=_feedback_obs(first.wire_actions))

    assert [op["op"] for op in backend.ops] == ["reset", "infer"]


def test_reset_same_session_advances_generation() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    first = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs(), seed=100)
    second = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs("pick up the soup"), seed=7)

    assert first.generation == 1
    assert second.generation == 2
    assert second.chunk_index == 0
    assert backend.ops[-2] == {"op": "reset", "prompt": "pick up the soup", "seed": 7}
    assert adapter.snapshot().generation == 2


def test_backend_reset_failure_marks_worker_failed_and_reset_recovers() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    backend.fail_on = "reset"

    with pytest.raises(RuntimeError, match="injected reset failure"):
        adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    snapshot = adapter.snapshot()
    assert snapshot.phase is LingBotSlotPhase.FAILED
    assert "native reset failed" in (snapshot.failure_reason or "")

    backend.fail_on = None
    recovered = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    assert recovered.generation == 2
    assert adapter.snapshot().phase is LingBotSlotPhase.AWAITING_UPDATE


def test_backend_action_failure_marks_worker_failed() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    backend.fail_on = "infer"

    with pytest.raises(RuntimeError, match="injected infer failure"):
        adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    assert adapter.snapshot().phase is LingBotSlotPhase.FAILED
    assert adapter.snapshot().session_id == SESSION
    with pytest.raises(LingBotWorkerBusyError):
        adapter.reset_and_infer(session_id="openpi-test:other", robot_obs=_reset_obs())

    backend.fail_on = None
    recovered = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    assert recovered.generation == 2
    assert adapter.snapshot().phase is LingBotSlotPhase.AWAITING_UPDATE


def test_invalid_native_actions_mark_worker_failed() -> None:
    backend = FakeLingBotBackend()
    backend.next_action = np.zeros((16, 7), dtype=np.float32)
    adapter = LingBotOpenPIAdapter(backend)
    with pytest.raises(ValueError, match="native actions"):
        adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    snapshot = adapter.snapshot()
    assert snapshot.phase is LingBotSlotPhase.FAILED
    assert "native action failed" in (snapshot.failure_reason or "")


def test_backend_update_failure_marks_worker_failed() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    first = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    backend.fail_on = "update"

    with pytest.raises(RuntimeError, match="injected update failure"):
        adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(first.wire_actions))
    snapshot = adapter.snapshot()
    assert snapshot.phase is LingBotSlotPhase.FAILED
    assert "native context update failed" in (snapshot.failure_reason or "")
    with pytest.raises(LingBotSessionStateError, match="failed"):
        adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(first.wire_actions))


def test_close_session_clears_native_caches_and_releases_worker() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())

    assert adapter.close_session(SESSION) is True
    assert backend.closed is True
    assert backend.ops[-1]["op"] == "close"
    assert adapter.snapshot().phase is LingBotSlotPhase.EMPTY
    assert adapter.close_session(SESSION) is False
    assert [op["op"] for op in backend.ops].count("close") == 1

    next_session = adapter.reset_and_infer(session_id="openpi-test:next", robot_obs=_reset_obs())
    assert next_session.generation == 2


def test_close_wrong_session_does_not_clear_native_caches() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    first = adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())

    with pytest.raises(LingBotWorkerBusyError):
        adapter.close_session("openpi-test:other")
    assert "close" not in [op["op"] for op in backend.ops]
    assert adapter.snapshot().session_id == SESSION
    assert adapter.update_and_infer(session_id=SESSION, robot_obs=_feedback_obs(first.wire_actions)).chunk_index == 1


def test_close_failure_marks_worker_failed_without_releasing_owner() -> None:
    backend = FakeLingBotBackend()
    adapter = LingBotOpenPIAdapter(backend)
    adapter.reset_and_infer(session_id=SESSION, robot_obs=_reset_obs())
    backend.fail_on = "close"

    with pytest.raises(RuntimeError, match="injected close failure"):
        adapter.close_session(SESSION)
    snapshot = adapter.snapshot()
    assert snapshot.phase is LingBotSlotPhase.FAILED
    assert snapshot.session_id == SESSION
    assert "native close failed" in (snapshot.failure_reason or "")
