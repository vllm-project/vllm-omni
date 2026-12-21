# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for /dev/shm-constrained MessageQueue chunk sizing."""

from __future__ import annotations

import ast
import logging
import shutil
from collections import namedtuple
from pathlib import Path

import pytest

_Usage = namedtuple("_Usage", ["total", "used", "free"])
_MIB = 1024 * 1024
_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXECUTOR_FILE = _REPO_ROOT / "vllm_omni/diffusion/executor/multiproc_executor.py"
_WORKER_FILE = _REPO_ROOT / "vllm_omni/diffusion/worker/diffusion_worker.py"

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _load_executor_shm_helper():
    source = _EXECUTOR_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_EXECUTOR_FILE))
    namespace: dict = {
        "shutil": shutil,
        "logger": logging.getLogger("test_shm_queue_guard"),
        "_LOW_SHM_THRESHOLD_BYTES": 260 * _MIB,
    }
    target_names = {"_constrained_shm_queue_kwargs"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in target_names]
    assert len(nodes) == 1
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_EXECUTOR_FILE), "exec"), namespace)
    return namespace["_constrained_shm_queue_kwargs"]


def test_plentiful_shm_keeps_default_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    helper = _load_executor_shm_helper()
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: _Usage(1024 * _MIB, 0, 512 * _MIB))
    assert helper(8 * _MIB, 4) == {}


def test_constrained_shm_caps_broadcast_queue_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    helper = _load_executor_shm_helper()
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: _Usage(256 * _MIB, 128 * _MIB, 128 * _MIB))
    assert helper(8 * _MIB, 4) == {"max_chunk_bytes": 8 * _MIB, "max_chunks": 4}


def test_missing_shm_falls_back_to_default_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    helper = _load_executor_shm_helper()

    def _raise_oserror(_path: str) -> None:
        raise OSError("No such file or directory")

    monkeypatch.setattr(shutil, "disk_usage", _raise_oserror)
    assert helper(8 * _MIB, 4) == {}


def test_worker_result_queue_guards_low_shm() -> None:
    source = _WORKER_FILE.read_text(encoding="utf-8")
    assert 'shutil.disk_usage("/dev/shm").free' in source
    assert "max_chunk_bytes" in source
    assert "2 * 1024 * 1024" in source
    assert '"max_chunks": 2' in source
    assert "**result_queue_kwargs" in source
