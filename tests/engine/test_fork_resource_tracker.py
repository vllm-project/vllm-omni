# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
import subprocess
import sys
import textwrap

import pytest

from vllm_omni.fork_resource_tracker import ensure_fork_resource_tracker

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Context:
    def __init__(self, method):
        self.method = method

    def get_start_method(self):
        return self.method


def test_tracker_helper_only_initializes_effective_fork(monkeypatch):
    calls = []
    monkeypatch.setattr("multiprocessing.resource_tracker.ensure_running", lambda: calls.append(True))
    ensure_fork_resource_tracker(_Context("spawn"))
    assert calls == []
    ensure_fork_resource_tracker(_Context("fork"))
    assert calls == [True]


def _run_sibling_probe(initialise_tracker: bool) -> subprocess.CompletedProcess[str]:
    code = textwrap.dedent(
        f"""
        import multiprocessing.resource_tracker as rt
        from multiprocessing import shared_memory
        import os
        import time
        if {initialise_tracker!r}:
            rt.ensure_running()
        name = 'omni_test_' + str(os.getpid()) + '_' + str(time.monotonic_ns())
        ready_r, ready_w = os.pipe()
        producer = os.fork()
        if producer == 0:
            os.close(ready_r)
            shm = shared_memory.SharedMemory(name=name, create=True, size=8)
            shm.close()
            os.write(ready_w, b'1'); os.close(ready_w); os._exit(0)
        os.close(ready_w); os.read(ready_r, 1); os.close(ready_r)
        consumer = os.fork()
        if consumer == 0:
            shm = shared_memory.SharedMemory(name=name)
            shm.close(); shm.unlink(); os._exit(0)
        os.waitpid(producer, 0); os.waitpid(consumer, 0)
        """
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=30,
    )


def test_sibling_fork_tracker_initialization_removes_stale_registration():
    baseline = _run_sibling_probe(False)
    fixed = _run_sibling_probe(True)
    assert baseline.returncode == 0
    assert "leaked shared_memory" in baseline.stderr
    assert "No such file or directory" in baseline.stderr
    assert fixed.returncode == 0
    assert "leaked shared_memory" not in fixed.stderr
    assert "No such file or directory" not in fixed.stderr
