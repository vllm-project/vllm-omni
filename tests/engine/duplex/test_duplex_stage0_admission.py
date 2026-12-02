# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Parked duplex stage-0 sessions do not fill the admission cap."""

from __future__ import annotations

from pathlib import Path

import pytest
from vllm.v1.request import RequestStatus

from tests.helpers.duplex_scheduler import (
    duplex_append,
    engine_step,
    make_engine_duplex_scheduler,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_parked_stage0_sessions_do_not_block_the_next_unit(tmp_path: Path) -> None:
    # max_num_seqs is 4. Four parked sessions used to fill that cap, so a
    # fifth unit stayed in waiting. A short context keeps KV from being the limit.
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
    # The park step queues a runner-slot release. KV is still allocated.
    assert sched.reset_preempted_req_ids == parked
    for req_id in parked:
        assert sched.requests[req_id].num_computed_tokens > 0

    sched.add_request(duplex_append("fresh", 4))
    scheduled = sched.schedule()
    assert "fresh" in scheduled.num_scheduled_tokens
    assert scheduled.preempted_req_ids == parked
