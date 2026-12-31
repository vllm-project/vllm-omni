# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

import pytest

from vllm_omni.diffusion.models.lingbot_va.session import (
    LingBotChunkRequest,
    LingBotContextUpdateLease,
    LingBotPolicyIdentity,
    LingBotRequestRejectedError,
    LingBotSessionStateError,
    LingBotSlotPhase,
    LingBotWorkerBusyError,
    LingBotWorkerSession,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

POLICY = LingBotPolicyIdentity(
    name="lingbot-va",
    revision="0e89d1e753019988aba484e8da2dc0810e264d9f",
    config_sha256="a" * 64,
)


def _request(
    epoch,
    chunk_index: int = 0,
    *,
    session_id: str | None = None,
    generation: int | None = None,
    policy: LingBotPolicyIdentity | None = None,
) -> LingBotChunkRequest:
    return LingBotChunkRequest(
        session_id=session_id or epoch.session_id,
        generation=generation or epoch.generation,
        chunk_index=chunk_index,
        policy=policy or epoch.policy,
    )


def _advance_after_chunk(slot: LingBotWorkerSession, epoch, chunk_index: int) -> None:
    update = slot.start_context_update(_request(epoch, chunk_index))
    slot.commit_context_update(update)


def test_native_sequence_requires_feedback_between_chunks() -> None:
    slot = LingBotWorkerSession()
    epoch = slot.reset("session-a", POLICY)
    assert epoch.generation == 1
    assert slot.snapshot().phase is LingBotSlotPhase.READY
    assert slot.snapshot().next_chunk_index == 0

    first = slot.start_chunk(_request(epoch, 0))
    assert slot.snapshot().phase is LingBotSlotPhase.ACTION_IN_FLIGHT
    slot.commit_chunk(first)
    assert slot.snapshot().phase is LingBotSlotPhase.AWAITING_UPDATE
    assert slot.snapshot().next_chunk_index == 1

    with pytest.raises(LingBotSessionStateError, match="context update is required"):
        slot.start_chunk(_request(epoch, 1))

    update = slot.start_context_update(_request(epoch, 0))
    assert slot.snapshot().phase is LingBotSlotPhase.UPDATE_IN_FLIGHT
    slot.commit_context_update(update)
    assert slot.snapshot().phase is LingBotSlotPhase.READY

    second = slot.start_chunk(_request(epoch, 1))
    slot.commit_chunk(second)
    assert slot.snapshot().phase is LingBotSlotPhase.AWAITING_UPDATE
    assert slot.snapshot().next_chunk_index == 2


@pytest.mark.parametrize("chunk_index", [1, 7])
def test_first_chunk_must_start_at_zero(chunk_index: int) -> None:
    slot = LingBotWorkerSession()
    epoch = slot.reset("session-a", POLICY)

    with pytest.raises(LingBotRequestRejectedError, match="expected chunk 0"):
        slot.start_chunk(_request(epoch, chunk_index))

    assert slot.snapshot().phase is LingBotSlotPhase.READY
    assert slot.snapshot().next_chunk_index == 0


def test_duplicate_chunk_is_rejected_after_feedback() -> None:
    slot = LingBotWorkerSession()
    epoch = slot.reset("session-a", POLICY)
    slot.commit_chunk(slot.start_chunk(_request(epoch, 0)))
    _advance_after_chunk(slot, epoch, 0)

    with pytest.raises(LingBotRequestRejectedError, match="expected chunk 1, got 0"):
        slot.start_chunk(_request(epoch, 0))

    assert slot.snapshot().phase is LingBotSlotPhase.READY
    assert slot.snapshot().next_chunk_index == 1


def test_reset_invalidates_old_generation_and_restarts_chunk_order() -> None:
    slot = LingBotWorkerSession()
    first_epoch = slot.reset("session-a", POLICY)
    slot.commit_chunk(slot.start_chunk(_request(first_epoch, 0)))

    second_epoch = slot.reset("session-a", POLICY)
    assert second_epoch.generation == first_epoch.generation + 1
    assert slot.snapshot().next_chunk_index == 0

    with pytest.raises(LingBotRequestRejectedError, match="stale generation"):
        slot.start_chunk(_request(first_epoch, 0))
    assert slot.snapshot().generation == second_epoch.generation
    assert slot.snapshot().next_chunk_index == 0


def test_policy_change_requires_reset() -> None:
    slot = LingBotWorkerSession()
    epoch = slot.reset("session-a", POLICY)
    other_policy = replace(POLICY, revision="sft-checkpoint")

    with pytest.raises(LingBotRequestRejectedError, match="policy"):
        slot.start_chunk(_request(epoch, 0, policy=other_policy))

    new_epoch = slot.reset("session-a", other_policy)
    slot.commit_chunk(slot.start_chunk(_request(new_epoch, 0)))
    assert slot.snapshot().policy == other_policy


def test_second_session_cannot_steal_or_reset_active_worker() -> None:
    slot = LingBotWorkerSession()
    epoch = slot.reset("session-a", POLICY)

    with pytest.raises(LingBotWorkerBusyError, match="session-a"):
        slot.reset("session-b", POLICY)
    with pytest.raises(LingBotRequestRejectedError, match="session-a"):
        slot.start_chunk(_request(epoch, 0, session_id="session-b"))

    snapshot = slot.snapshot()
    assert snapshot.session_id == "session-a"
    assert snapshot.generation == epoch.generation
    assert snapshot.next_chunk_index == 0


def test_only_one_operation_can_be_in_flight() -> None:
    slot = LingBotWorkerSession()
    epoch = slot.reset("session-a", POLICY)
    slot.start_chunk(_request(epoch, 0))

    with pytest.raises(LingBotWorkerBusyError, match="already in flight"):
        slot.start_chunk(_request(epoch, 1))
    with pytest.raises(LingBotWorkerBusyError, match="in flight"):
        slot.reset("session-a", POLICY)
    with pytest.raises(LingBotWorkerBusyError, match="in flight"):
        slot.close("session-a")


def test_context_update_has_its_own_ordered_lifecycle() -> None:
    slot = LingBotWorkerSession()
    epoch = slot.reset("session-a", POLICY)
    with pytest.raises(LingBotSessionStateError, match="no context update is pending"):
        slot.start_context_update(_request(epoch, 0))

    slot.commit_chunk(slot.start_chunk(_request(epoch, 0)))
    update = slot.start_context_update(_request(epoch, 0))
    assert slot.snapshot().phase is LingBotSlotPhase.UPDATE_IN_FLIGHT
    assert slot.snapshot().inflight_chunk_index == 0
    with pytest.raises(LingBotWorkerBusyError, match="already in flight"):
        slot.start_chunk(_request(epoch, 1))
    with pytest.raises(LingBotWorkerBusyError, match="in flight"):
        slot.reset("session-a", POLICY)
    with pytest.raises(LingBotWorkerBusyError, match="in flight"):
        slot.close("session-a")

    slot.commit_context_update(update)
    with pytest.raises(LingBotSessionStateError, match="no update is in flight"):
        slot.commit_context_update(update)


def test_context_update_lease_must_match_inflight_feedback() -> None:
    slot = LingBotWorkerSession()
    epoch = slot.reset("session-a", POLICY)
    slot.commit_chunk(slot.start_chunk(_request(epoch, 0)))
    slot.start_context_update(_request(epoch, 0))
    forged = LingBotContextUpdateLease(
        session_id=epoch.session_id,
        generation=epoch.generation,
        chunk_index=1,
        policy=POLICY,
    )

    with pytest.raises(LingBotSessionStateError, match="does not match"):
        slot.commit_context_update(forged)
    assert slot.snapshot().phase is LingBotSlotPhase.UPDATE_IN_FLIGHT


def test_action_failure_requires_reset_and_stale_lease_cannot_mutate_recovery() -> None:
    slot = LingBotWorkerSession()
    epoch = slot.reset("session-a", POLICY)
    failed_lease = slot.start_chunk(_request(epoch, 0))
    slot.fail_chunk(failed_lease, "simulated action failure")

    snapshot = slot.snapshot()
    assert snapshot.phase is LingBotSlotPhase.FAILED
    assert snapshot.next_chunk_index == 0
    assert snapshot.failure_reason == "simulated action failure"
    with pytest.raises(LingBotSessionStateError, match="requires reset or close"):
        slot.start_chunk(_request(epoch, 0))

    recovered = slot.reset("session-a", POLICY)
    assert recovered.generation == epoch.generation + 1
    assert slot.snapshot().failure_reason is None
    with pytest.raises(LingBotSessionStateError, match="no chunk is in flight"):
        slot.commit_chunk(failed_lease)

    assert slot.snapshot().phase is LingBotSlotPhase.READY
    assert slot.snapshot().generation == recovered.generation


def test_update_failure_requires_reset_and_preserves_failed_generation() -> None:
    slot = LingBotWorkerSession()
    epoch = slot.reset("session-a", POLICY)
    slot.commit_chunk(slot.start_chunk(_request(epoch, 0)))
    update = slot.start_context_update(_request(epoch, 0))
    slot.fail_context_update(update, "partial cache update")

    assert slot.snapshot().phase is LingBotSlotPhase.FAILED
    assert slot.snapshot().next_chunk_index == 1
    with pytest.raises(LingBotSessionStateError, match="requires reset or close"):
        slot.start_chunk(_request(epoch, 1))
    with pytest.raises(LingBotSessionStateError, match="no update is in flight"):
        slot.commit_context_update(update)

    recovered = slot.reset("session-a", POLICY)
    assert recovered.generation == epoch.generation + 1
    assert slot.snapshot().next_chunk_index == 0


def test_final_chunk_can_close_without_feedback_and_generation_never_reuses_old_leases() -> None:
    slot = LingBotWorkerSession()
    old_epoch = slot.reset("session-a", POLICY)
    old_lease = slot.start_chunk(_request(old_epoch, 0))
    slot.commit_chunk(old_lease)

    with pytest.raises(LingBotWorkerBusyError, match="session-a"):
        slot.close("session-b")
    assert slot.close("session-a") is True
    assert slot.close("session-a") is False
    assert slot.snapshot().phase is LingBotSlotPhase.EMPTY

    new_epoch = slot.reset("session-a", POLICY)
    assert new_epoch.generation > old_epoch.generation
    with pytest.raises(LingBotRequestRejectedError, match="stale generation"):
        slot.start_chunk(_request(old_epoch, 1))


def test_failed_worker_can_be_closed_after_cleanup() -> None:
    slot = LingBotWorkerSession()
    epoch = slot.reset("session-a", POLICY)
    lease = slot.start_chunk(_request(epoch, 0))
    slot.fail_chunk(lease, "bad action forward")

    assert slot.close("session-a") is True
    assert slot.snapshot().phase is LingBotSlotPhase.EMPTY


def test_chunk_identity_validation() -> None:
    with pytest.raises(ValueError, match="session_id"):
        LingBotChunkRequest(" ", 1, 0, POLICY)
    with pytest.raises(ValueError, match="generation"):
        LingBotChunkRequest("session-a", 0, 0, POLICY)
    with pytest.raises(ValueError, match="chunk_index"):
        LingBotChunkRequest("session-a", 1, -1, POLICY)
    with pytest.raises(ValueError, match="revision"):
        replace(POLICY, revision=" ")


def test_fail_outside_lease_invalidates_ready_and_awaiting_update_states() -> None:
    slot = LingBotWorkerSession()
    with pytest.raises(LingBotSessionStateError, match="empty"):
        slot.fail("nothing to fail")

    epoch = slot.reset("session-a", POLICY)
    slot.fail("native reset failed")
    assert slot.snapshot().phase is LingBotSlotPhase.FAILED
    assert slot.snapshot().failure_reason == "native reset failed"
    assert slot.snapshot().generation == epoch.generation

    recovered = slot.reset("session-a", POLICY)
    slot.commit_chunk(slot.start_chunk(_request(recovered, 0)))
    slot.fail("native close failed")
    assert slot.snapshot().phase is LingBotSlotPhase.FAILED
    assert slot.snapshot().next_chunk_index == 1


def test_fail_rejects_inflight_operation_without_mutating_lease() -> None:
    slot = LingBotWorkerSession()
    epoch = slot.reset("session-a", POLICY)
    lease = slot.start_chunk(_request(epoch, 0))

    with pytest.raises(LingBotWorkerBusyError, match="in flight"):
        slot.fail("must fail the lease")
    assert slot.snapshot().phase is LingBotSlotPhase.ACTION_IN_FLIGHT
    slot.commit_chunk(lease)
    assert slot.snapshot().phase is LingBotSlotPhase.AWAITING_UPDATE
