# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SCRIPT = Path(".buildkite/amd/scripts/check_process_cleanup.py").resolve()
spec = importlib.util.spec_from_file_location("process_cleanup", SCRIPT)
assert spec is not None and spec.loader is not None
cleanup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cleanup)


def write_stat(root: Path, pid: int, start_ticks: int, comm: str = "worker", ppid: int = 1) -> None:
    directory = root / str(pid)
    directory.mkdir(parents=True, exist_ok=True)
    fields = ["S", str(ppid), *(["0"] * 17), str(start_ticks)]
    (directory / "stat").write_text(f"{pid} ({comm}) {' '.join(fields)}\n", encoding="utf-8")


def test_unchanged_process_survives_wall_clock_and_metadata_changes(tmp_path: Path, capsys) -> None:
    write_stat(tmp_path, 100, 123456, "bash")
    before = cleanup.snapshot(tmp_path)
    write_stat(tmp_path, 100, 123456, "new (command)", ppid=2)
    os.utime(tmp_path / "100/stat", (0, 0))
    after = cleanup.snapshot(tmp_path)
    assert cleanup.check_cleanup(before, after) == 0
    assert "status=PASS leaked_processes=0" in capsys.readouterr().out


@pytest.mark.parametrize("reuse_pid", [False, True], ids=["new-pid", "reused-pid"])
def test_new_process_fails_even_when_pid_is_reused(tmp_path: Path, capsys, reuse_pid: bool) -> None:
    write_stat(tmp_path, 100, 123456)
    before = cleanup.snapshot(tmp_path)
    write_stat(tmp_path, 100 if reuse_pid else 200, 654321)
    after = cleanup.snapshot(tmp_path)
    assert cleanup.check_cleanup(before, after) == 1
    report = capsys.readouterr().out
    assert '"start_ticks": 654321' in report
    assert "status=FAIL leaked_processes_detected=1" in report


@pytest.mark.parametrize("comm", ["worker with spaces", "worker (nested) name)", "worker\nname"])
def test_stat_command_delimiters_do_not_change_field_number(tmp_path: Path, comm: str) -> None:
    write_stat(tmp_path, 100, 987654321, comm)
    assert cleanup.snapshot(tmp_path) == [{"pid": 100, "ppid": 1, "start_ticks": 987654321, "comm": comm}]


def test_snapshot_excludes_only_its_own_process(tmp_path: Path) -> None:
    write_stat(tmp_path, os.getpid(), 100)
    write_stat(tmp_path, 100, 200, "ps")
    assert [process["pid"] for process in cleanup.snapshot(tmp_path)] == [100]


def test_process_exiting_during_snapshot_is_not_a_leak(tmp_path: Path) -> None:
    write_stat(tmp_path, 100, 200)
    (tmp_path / "101").mkdir()
    assert [process["pid"] for process in cleanup.snapshot(tmp_path)] == [100]


def test_unreadable_live_process_fails_closed(tmp_path: Path, monkeypatch) -> None:
    write_stat(tmp_path, 100, 200)

    def denied(*args, **kwargs):
        raise PermissionError("stat denied")

    monkeypatch.setattr(Path, "read_text", denied)
    with pytest.raises(PermissionError, match="stat denied"):
        cleanup.snapshot(tmp_path)


@pytest.mark.parametrize("text", ["", "100 (worker) S 1", "101 (worker) " + "0 " * 20])
def test_malformed_live_stat_fails_closed(tmp_path: Path, text: str) -> None:
    write_stat(tmp_path, 100, 200)
    (tmp_path / "100/stat").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed stat"):
        cleanup.snapshot(tmp_path)


def test_empty_snapshot_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        cleanup.snapshot(tmp_path)


@pytest.mark.parametrize("records", [[], [{}], [{"pid": 100, "ppid": 1, "start_ticks": "200", "comm": "worker"}]])
def test_invalid_saved_snapshot_fails_closed(tmp_path: Path, records) -> None:
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    with pytest.raises(ValueError):
        cleanup.load_snapshot(path)


@pytest.mark.parametrize("reuse_pid", [False, True])
def test_cli_preserves_nonzero_leak_exit(tmp_path: Path, reuse_pid: bool) -> None:
    proc = tmp_path / "proc"
    write_stat(proc, 100, 200)
    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    for output in (before, after):
        captured = subprocess.run(
            [sys.executable, str(SCRIPT), "snapshot", "--proc-root", str(proc)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert captured.returncode == 0, captured.stderr
        output.write_text(captured.stdout, encoding="utf-8")
        write_stat(proc, 100 if reuse_pid else 200, 300)
    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "check", str(before), str(after)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 1, checked.stdout + checked.stderr
    assert "leaked_processes_detected=1" in checked.stdout
