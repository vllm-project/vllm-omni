# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Parked duplex stage-0 sessions do not fill the admission cap."""

from __future__ import annotations

from pathlib import Path

import pytest
from vllm.v1.core.sched.scheduler import Scheduler as VLLMScheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from tests.helpers.duplex_scheduler import (
    duplex_append,
    engine_step,
    make_engine_duplex_scheduler,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_parked_stage0_sessions_do_not_block_the_next_unit(tmp_path: Path) -> None:
    """Four parked sessions against ``max_num_seqs`` 4: a fifth unit is admitted
    on the step that lists the parked ids, their KV stays, and the cap is restored."""
    sched = make_engine_duplex_scheduler(tmp_path, max_model_len=64)
    for index in range(4):
        sched.add_request(duplex_append(f"parked-{index}", 4))
    pending = {f"parked-{index}" for index in range(4)}
    for _ in range(8):
        if not pending:
            break
        sampled, _outputs = engine_step(sched)
        pending -= set(sampled)
    assert not pending
    assert sched.num_waiting_for_streaming_input == 4
    parked = {f"parked-{index}" for index in range(4)}
    assert all(sched.requests[req_id].status == RequestStatus.WAITING_FOR_STREAMING_REQ for req_id in parked)
    assert sched.reset_preempted_req_ids == parked
    for req_id in parked:
        assert sched.requests[req_id].num_computed_tokens > 0

    sched.add_request(duplex_append("fresh", 4))
    scheduled = sched.schedule()
    assert "fresh" in scheduled.num_scheduled_tokens
    assert scheduled.preempted_req_ids == parked
    assert scheduled.parked_duplex_req_ids == parked
    assert sched.max_num_active_reqs == 4
    assert not sched.schedule().parked_duplex_req_ids


def test_aborted_duplex_session_is_not_reported_as_parked(tmp_path: Path) -> None:
    sched = make_engine_duplex_scheduler(tmp_path, max_model_len=64)
    sched.add_request(duplex_append("s", 4))
    engine_step(sched)
    assert sched.requests["s"].status == RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.finish_requests("s", RequestStatus.FINISHED_ABORTED)
    step = sched.schedule()
    assert step.finished_req_ids == {"s"}
    assert not step.parked_duplex_req_ids


def test_parked_sessions_add_headroom_that_running_requests_consume(tmp_path: Path) -> None:
    """Three parked sessions raise the cap from 4 to 7; four running requests
    fill it, so a fifth unit waits exactly as it would without the parked ones."""
    sched = make_engine_duplex_scheduler(tmp_path, max_model_len=64)
    for index in range(3):
        sched.add_request(duplex_append(f"parked-{index}", 4))
    pending = {f"parked-{index}" for index in range(3)}
    while pending:
        sampled, _outputs = engine_step(sched)
        pending -= set(sampled)
    for index in range(4):
        sched.add_request(duplex_append(f"running-{index}", 4))
    scheduled = sched.schedule()
    assert {f"running-{index}" for index in range(4)} <= set(scheduled.num_scheduled_tokens)

    sched.add_request(duplex_append("fresh", 4))
    scheduled = sched.schedule()
    assert "fresh" not in scheduled.num_scheduled_tokens
    assert sched.max_num_active_reqs == 4


def test_runner_table_of_max_num_seqs_holds_a_larger_joining_wave(tmp_path: Path) -> None:
    """64 joins through a 16-slot table, finished and preempted freed before each add.

    The admitting step already lists the parked ids, so freeing them first keeps
    the table inside ``max_num_seqs``. Adding the new id before that free does not.
    """
    sched = make_engine_duplex_scheduler(tmp_path, max_model_len=64, max_num_seqs=16)
    for index in range(64):
        sched.add_request(duplex_append(f"s{index}", 4))
    table = _RunnerTable(16)
    sampled: set[str] = set()
    reversed_order_overflows = False
    for _ in range(8):
        output = sched.schedule()
        new_ids = [req.req_id for req in output.scheduled_new_reqs]
        released = set(output.finished_req_ids) | set(output.preempted_req_ids)
        fresh = [req_id for req_id in new_ids if req_id not in released]
        if output.preempted_req_ids and fresh:
            occupied = _RunnerTable(16)
            for req_id in output.preempted_req_ids:
                occupied.add(req_id)
            with pytest.raises(AssertionError, match="No free indices"):
                occupied.add(fresh[0])
            reversed_order_overflows = True
        for req_id in released:
            table.finish(req_id)
        for req_id in new_ids:
            table.add(req_id)
        req_ids = list(output.num_scheduled_tokens)
        if not req_ids:
            break
        sampled_token_ids: list[list[int]] = []
        for req_id in req_ids:
            request = sched.requests[req_id]
            if request.num_computed_tokens < request.num_tokens:
                sampled_token_ids.append([])
                continue
            sampled_token_ids.append([3])
            sampled.add(req_id)
        sched.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=sampled_token_ids,
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        if len(sampled) == 64:
            break
    assert reversed_order_overflows
    assert sampled == {f"s{index}" for index in range(64)}
    assert len(table) == 16


@pytest.mark.parametrize("next_id", ["peer", "queued"])
def test_queued_append_releases_stage0_row_before_readmission(tmp_path: Path, next_id: str) -> None:
    """A queued append can resume immediately or yield the only runner row to an older session."""
    sched = make_engine_duplex_scheduler(tmp_path, max_model_len=64, max_num_seqs=1)
    sched.add_request(duplex_append("peer", 4))
    engine_step(sched)
    assert sched.requests["peer"].status == RequestStatus.WAITING_FOR_STREAMING_REQ

    table = _RunnerTable(1)

    def admit(req_id: str):
        step = sched.schedule()
        assert [r.req_id for r in step.scheduled_new_reqs] == [req_id]
        assert not step.finished_req_ids
        for released in step.preempted_req_ids:
            table.finish(released)
        table.add(req_id)
        return step

    def sample(step) -> None:
        (req_id,) = step.num_scheduled_tokens
        sched.update_from_output(
            step,
            ModelRunnerOutput(
                req_ids=[req_id],
                sampled_token_ids=[[3]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )

    sched.add_request(duplex_append("queued", 4))
    first = admit("queued")
    blocks = first.scheduled_new_reqs[0].block_ids
    assert any(blocks)
    append = duplex_append("queued", 4)
    append.model_intermediate_buffer = {"unit": 2}
    sched.add_request(append)
    sample(first)
    assert sched.requests["queued"].status == RequestStatus.WAITING
    assert sched.num_waiting_for_streaming_input == 1

    if next_id == "peer":
        sched.add_request(duplex_append("peer", 4))
    step = admit(next_id)
    assert step.preempted_req_ids == {"queued"}, "missing queued row release"
    assert step.parked_duplex_req_ids == {"queued"}
    if next_id == "peer":
        assert sched.requests["queued"].num_computed_tokens == 4
        assert sched.kv_cache_manager.get_block_ids("queued") == blocks
        sample(step)
        step = admit("queued")
        assert step.preempted_req_ids == {"peer"}
        assert step.parked_duplex_req_ids == {"peer"}

    resumed = step.scheduled_new_reqs[0]
    assert resumed.num_computed_tokens == 4
    assert resumed.block_ids == blocks
    assert list(resumed.prefill_token_ids) == [0] * 8
    assert resumed.model_intermediate_buffer == {"unit": 2}
    assert step.num_scheduled_tokens == {"queued": 4}

    end = duplex_append("queued", 1)
    end.resumable = False
    sched.add_request(end)
    sample(step)
    assert "queued" in sched.finished_req_ids
    assert "queued" not in sched.reset_preempted_req_ids
    assert "queued" not in sched.requests


def _record_active_caps(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Capture ``max_num_active_reqs`` seen by upstream ``Scheduler.schedule``."""
    caps: list[int] = []
    original_schedule = VLLMScheduler.schedule

    def wrapped(self: VLLMScheduler, throttle_prefills: bool = False):
        caps.append(self.max_num_active_reqs)
        return original_schedule(self, throttle_prefills)

    monkeypatch.setattr(VLLMScheduler, "schedule", wrapped)
    return caps


def _park_sessions(sched, count: int) -> set[str]:
    """Run ``count`` single-unit sessions until all are parked on stage 0."""
    parked = {f"parked-{index}" for index in range(count)}
    for req_id in sorted(parked):
        sched.add_request(duplex_append(req_id, 4))
    pending = set(parked)
    for _ in range(8):
        if not pending:
            break
        sampled, _outputs = engine_step(sched)
        pending -= set(sampled)
    assert not pending
    return parked


def test_seeded_solo_step_does_not_stack_parked_headroom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Seeded-solo step on duplex stage 0 counts parked sessions once; zero parked is unchanged."""
    caps = _record_active_caps(monkeypatch)

    sched_empty = make_engine_duplex_scheduler(tmp_path / "empty", max_model_len=64)
    sched_empty.add_request(duplex_append("seeded", 4, seed=42, seeded_isolation=True))
    sched_empty.add_request(duplex_append("plain", 4))
    scheduled_empty = sched_empty.schedule()
    assert caps[-1] == 1
    assert set(scheduled_empty.num_scheduled_tokens) == {"seeded"}
    assert sched_empty.max_num_active_reqs == 4

    sched = make_engine_duplex_scheduler(tmp_path / "parked", max_model_len=64)
    parked = _park_sessions(sched, 2)
    assert sched.num_waiting_for_streaming_input == 2

    sched.add_request(duplex_append("seeded", 4, seed=42, seeded_isolation=True))
    sched.add_request(duplex_append("plain", 4))
    scheduled = sched.schedule()
    assert caps[-1] == 3
    assert caps[-1] - sched.num_waiting_for_streaming_input == 1
    assert set(scheduled.num_scheduled_tokens) == {"seeded"}
    assert scheduled.preempted_req_ids == parked
    assert sched.max_num_active_reqs == 4


def test_seeded_solo_step_admits_at_full_parked_capacity_with_single_headroom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four parked sessions against ``max_num_seqs`` 4 leave one solo slot and keep the runner inside 4."""
    sched = make_engine_duplex_scheduler(tmp_path, max_model_len=64)
    parked = _park_sessions(sched, 4)
    assert sched.num_waiting_for_streaming_input == 4

    caps = _record_active_caps(monkeypatch)
    sched.add_request(duplex_append("seeded", 4, seed=42, seeded_isolation=True))
    sched.add_request(duplex_append("plain", 4))
    scheduled = sched.schedule()
    assert caps[-1] == 5
    assert caps[-1] - sched.num_waiting_for_streaming_input == 1
    assert set(scheduled.num_scheduled_tokens) == {"seeded"}
    assert scheduled.preempted_req_ids == parked
    assert sched.max_num_active_reqs == 4

    table = _RunnerTable(4)
    for req_id in parked:
        table.add(req_id)
    for req_id in scheduled.preempted_req_ids:
        table.finish(req_id)
    for new_req in scheduled.scheduled_new_reqs:
        table.add(new_req.req_id)
    assert len(table) == 1


class _RunnerTable:
    """Free-index rule of ``RequestState.add_request``, without its UVA buffers."""

    def __init__(self, capacity: int) -> None:
        self._free = capacity
        self._ids: set[str] = set()

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, req_id: str) -> None:
        if req_id in self._ids:
            return
        assert self._free > 0, "No free indices"
        self._free -= 1
        self._ids.add(req_id)

    def finish(self, req_id: str) -> None:
        if req_id in self._ids:
            self._ids.remove(req_id)
            self._free += 1
