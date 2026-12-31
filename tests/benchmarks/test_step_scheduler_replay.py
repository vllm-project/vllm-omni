# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from benchmarks.diffusion.benchmark_step_scheduler_replay import edge_case_trace, replay_python

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_edge_case_fixture_records_each_scheduling_decision() -> None:
    replay = replay_python(4, edge_case_trace(), report=True)

    assert replay.observations == [
        "batch [1, 2] [] [] 2",
        "terminal 1 aborted",
        "batch [] [2] [1] 2",
        "terminal",
        "batch [] [2] [3] 1",
        "terminal 2 completed 3 aborted",
        "batch [4] [] [2] 0",
        "terminal 4 error",
        "batch [5, 6] [] [4] 0",
        "terminal 5 aborted 6 error",
        "batch [5] [] [5, 6] 0",
        "terminal 5 completed",
        "batch [] [] [5] 0",
        "terminal",
    ]
