# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Record per-file pytest wall time for automatic_shard planning.

Loaded with ``pytest -p pytest_file_timings`` after
``.buildkite/common/scripts`` is on ``PYTHONPATH``. The xdist controller,
or the only process when ``-n`` is not used, writes
``timings/jobs/<job>-<pid>.json`` and refreshes it after every test, including
on SIGTERM, so a later pytest in the same Buildkite job does not replace the
first and a job timeout still leaves the files already finished.

xdist workers load this plugin too and still apply the shard allowlist. They
do not record or write timings. The controller re-emits
``pytest_runtest_logstart`` and ``pytest_runtest_logfinish`` for every test
the workers run, so its file is the whole shard. A worker file under the same
``BUILDKITE_JOB_ID`` would be summed again by ``merge_shard_timings``.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import signal
import time
from pathlib import Path

import pytest

OUTPUT_DIR = Path("timings/jobs")
SCHEMA = "vllm_omni.shard_timings.job.v1"
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
_started: dict[str, float] = {}
_timings: dict[str, float] = {}
_hooks_installed = False


def _output_path() -> Path:
    job = os.environ.get("BUILDKITE_JOB_ID") or "local"
    name = _SAFE.sub("-", f"{job}-{os.getpid()}")
    return OUTPUT_DIR / f"{name}.json"


def _parallel_job() -> int | None:
    raw = os.environ.get("BUILDKITE_PARALLEL_JOB", "").strip()
    if not raw.isdigit():
        return None
    return int(raw)


def _is_xdist_worker(config=None) -> bool:
    """True only in a pytest-xdist worker.

    The controller and a run without ``-n`` do not set ``PYTEST_XDIST_WORKER``
    and have no ``config.workerinput``. Those are the processes that record.
    """
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return True
    return config is not None and hasattr(config, "workerinput")


def _write() -> None:
    if not _timings:
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": SCHEMA,
        "job_id": os.environ.get("BUILDKITE_JOB_ID", ""),
        "build_id": os.environ.get("BUILDKITE_BUILD_ID", ""),
        "build_number": os.environ.get("BUILDKITE_BUILD_NUMBER", ""),
        "step_key": os.environ.get("BUILDKITE_STEP_KEY", ""),
        "label": os.environ.get("BUILDKITE_LABEL", ""),
        "parallel_job": _parallel_job(),
        "queue": os.environ.get("BUILDKITE_AGENT_META_DATA_QUEUE", "").strip(),
        "file_seconds": {key: round(value, 3) for key, value in sorted(_timings.items())},
    }
    _output_path().write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _on_signal(signum: int, _frame) -> None:
    _write()
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def pytest_configure(config) -> None:
    global _hooks_installed
    # Workers must not install the SIGTERM flush. The controller owns the file.
    if _is_xdist_worker(config) or _hooks_installed:
        return
    _hooks_installed = True
    atexit.register(_write)
    for signum in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGINT", None)):
        if signum is None:
            continue
        try:
            signal.signal(signum, _on_signal)
        except (OSError, ValueError):
            continue


def _shard_allowlist() -> set[str] | None:
    raw = os.environ.get("VLLM_OMNI_FILE_SHARD_LIST", "").strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_file():
        raise pytest.UsageError(f"VLLM_OMNI_FILE_SHARD_LIST does not exist: {raw}")
    return {line.strip().replace("\\", "/") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items) -> None:
    # Directory collection loads each directory's conftest.py. The allowlist
    # then keeps only this bin; passing those paths as pytest arguments does not.
    allowed = _shard_allowlist()
    if allowed is not None:
        kept = []
        dropped = []
        for item in items:
            nodeid = getattr(item, "nodeid", "")
            file = nodeid.split("::", 1)[0].replace("\\", "/")
            if file in allowed:
                kept.append(item)
            else:
                dropped.append(item)
        items[:] = kept
        if dropped:
            config.hook.pytest_deselected(items=dropped)


def pytest_runtest_logstart(nodeid: str, location) -> None:
    if _is_xdist_worker():
        return
    _started[nodeid] = time.perf_counter()


def pytest_runtest_logfinish(nodeid: str, location) -> None:
    if _is_xdist_worker():
        return
    begin = _started.pop(nodeid, None)
    if begin is None:
        return
    file = nodeid.split("::", 1)[0].replace("\\", "/")
    _timings[file] = _timings.get(file, 0.0) + (time.perf_counter() - begin)
    _write()


def pytest_sessionfinish(session, exitstatus: int) -> None:
    if _is_xdist_worker():
        return
    _write()
