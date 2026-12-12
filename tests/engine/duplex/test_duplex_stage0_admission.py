# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Parked duplex stage-0 sessions do not fill the admission cap."""

from __future__ import annotations

from pathlib import Path

import pytest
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
    assert sched.max_num_active_reqs == 4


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
