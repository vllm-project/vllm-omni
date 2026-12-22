# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import builtins
import json
from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.cli.benchmark.startup import (
    _invocation_timing_root,
    _iteration_timing_dir,
    _print_startup_timing,
    _summarize_startup_timing,
    run_startup_in_subprocess,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_iteration_timing_dir_isolated_by_phase_and_run(tmp_path):
    root = str(tmp_path / "timing")

    assert _iteration_timing_dir(root, "cold", 0) == f"{root}/cold/iteration-0"
    assert _iteration_timing_dir(root, "cold", 1) != _iteration_timing_dir(root, "warm", 1)
    assert _iteration_timing_dir(None, "cold", 0) is None


def test_configured_timing_root_gets_a_unique_invocation_directory(tmp_path):
    first, first_owned = _invocation_timing_root(str(tmp_path / "timing"))
    second, second_owned = _invocation_timing_root(str(tmp_path / "timing"))

    assert first != second
    assert first.startswith(str(tmp_path / "timing" / "invocation-"))
    assert second.startswith(str(tmp_path / "timing" / "invocation-"))
    assert not first_owned
    assert not second_owned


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
        "stage-0/replica-0/Load model": {"avg": 2.0, "max": 2.0, "samples": 1.0, "runs": 1.0, "total_runs": 2.0},
        "stage-1/replica-0/Load model": {"avg": 3.0, "max": 3.0, "samples": 1.0, "runs": 1.0, "total_runs": 2.0},
    }
    assert "diagnostic" in capsys.readouterr().out


def test_worker_timing_summary_discovers_attributed_launches(tmp_path):
    root = tmp_path / "timing"
    for launch_id in ("a", "b"):
        launch = root / "stage-0" / "replica-0" / f"launch-{launch_id}"
        launch.mkdir(parents=True)
        report = {
            "host": "test-host",
            "pid": 1,
            "rank": 0,
            "process_start": 9.0,
            "written_at": 12.0,
            "flashinfer_log": None,
            "phases": [{"name": "Load model", "start": 10.0, "seconds": 10.0}],
            "events": [],
        }
        (launch / "test-host-1-rank0.json").write_text(json.dumps(report))

    startup_timing = SimpleNamespace(summarize=lambda _launch_dir: {"Load model": 10.0, "before first phase": 1.0})

    summary = _summarize_startup_timing(str(root), startup_timing)

    assert summary["stage-0/replica-0/rank0/Load model"] == 10.0
    assert summary["stage-0/replica-0/rank0/before first phase"] == 1.0


def test_worker_timing_summary_aggregates_launches_without_zero_fill(capsys):
    rows = [
        {"startup_timing": {"stage-0/replica-0/rank0/Load model": 10.0}},
        {"startup_timing": {}},
    ]

    result = _print_startup_timing("COLD", rows)

    assert result["stage-0/replica-0/rank0/Load model"] == {
        "avg": 10.0,
        "max": 10.0,
        "samples": 1.0,
        "runs": 1.0,
        "total_runs": 2.0,
    }
    assert "samples=1/2" in capsys.readouterr().out


def test_timing_disabled_subprocess_path_does_not_import_collector(monkeypatch):
    import vllm_omni.entrypoints.cli.benchmark.startup as startup_module

    class Queue:
        def empty(self):
            return False

        def get(self):
            return {"total_startup_time": 1.0}

    class Process:
        exitcode = 0

        def __init__(self, **_kwargs):
            pass

        def start(self):
            pass

        def join(self):
            pass

    monkeypatch.setattr(startup_module.multiprocessing, "Queue", Queue)
    monkeypatch.setattr(startup_module.multiprocessing, "Process", Process)
    real_import = builtins.__import__

    def reject_collector(name, *args, **kwargs):
        if name == "vllm.tracing":
            raise AssertionError("timing-disabled benchmark imported the collector")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_collector)

    result = run_startup_in_subprocess(SimpleNamespace(), None)

    assert result == {"total_startup_time": 1.0}
