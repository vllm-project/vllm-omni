# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json

import pytest

from vllm_omni.entrypoints.cli.benchmark.startup import (
    _iteration_timing_dir,
    _print_startup_timing,
    _summarize_startup_timing,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_iteration_timing_dir_isolated_by_phase_and_run(tmp_path):
    root = str(tmp_path / "timing")

    assert _iteration_timing_dir(root, "cold", 0) == f"{root}/cold/iteration-0"
    assert _iteration_timing_dir(root, "cold", 1) != _iteration_timing_dir(root, "warm", 1)


def test_worker_timing_summary_is_diagnostic_only(capsys):
    rows = [
        {
            "total_startup_time": 3.0,
            "startup_timing": {"stage-0/replica-0/Load model": 2.0},
        },
        {
            "total_startup_time": 4.0,
            "startup_timing": {"stage-1/replica-0/Load model": 3.0},
        },
    ]

    result = _print_startup_timing("COLD", rows)

    assert result == {
        "stage-0/replica-0/Load model": {"avg": 1.0, "max": 2.0},
        "stage-1/replica-0/Load model": {"avg": 1.5, "max": 3.0},
    }
    assert "diagnostic" in capsys.readouterr().out


def test_worker_timing_summary_discovers_attributed_launches(tmp_path):
    root = tmp_path / "timing"
    launch = root / "stage-0" / "replica-0" / "launch-a"
    launch.mkdir(parents=True)

    report = {
        "host": "test-host",
        "pid": 1,
        "rank": 0,
        "process_start": 9.0,
        "written_at": 12.0,
        "flashinfer_log": None,
        "phases": [{"name": "Load model", "start": 10.0, "seconds": 2.0}],
        "events": [],
    }
    (launch / "test-host-1-rank0.json").write_text(json.dumps(report))

    from vllm.tracing import startup_timing

    summary = _summarize_startup_timing(str(root), startup_timing)

    assert summary["stage-0/replica-0/launch-a/rank0/Load model"] == 2.0
    assert summary["stage-0/replica-0/launch-a/rank0/before first phase"] == 1.0
