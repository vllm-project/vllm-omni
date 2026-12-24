# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os

import pytest
from vllm.utils.system_utils import get_mp_context

from vllm_omni.engine.stage_runtime import DistStageRuntime, StageRuntime

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _runtime_without_server() -> DistStageRuntime:
    runtime = object.__new__(DistStageRuntime)
    runtime._head_mp_method_before_spawn = None
    runtime._head_mp_method_overridden = False
    runtime._omni_master_server = None
    runtime._coordinator_runtime = None
    runtime._single_stage_id_filter = None
    runtime._deployment_id = "test"
    return runtime


@pytest.mark.parametrize("requested", ["fork", "spawn", None])
def test_head_owned_launches_use_spawn_and_restore_policy(monkeypatch, requested):
    if requested is None:
        monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    else:
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", requested)
    runtime = _runtime_without_server()

    runtime._enable_head_owned_spawn()
    runtime._enable_head_owned_spawn()
    try:
        assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
        # Both the custom stage manager and upstream CoreEngineProcManager
        # obtain their context while the head owns the reserved sockets.
        assert get_mp_context().get_start_method() == "spawn"
    finally:
        runtime._cleanup_distributed_infra()
    assert os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") == requested


def test_head_owned_policy_precedes_common_stage_preparation(monkeypatch):
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    runtime = _runtime_without_server()
    methods_seen = []

    def prepare(_runtime):
        methods_seen.append(os.environ.get("VLLM_WORKER_MULTIPROC_METHOD"))
        return []

    monkeypatch.setattr(StageRuntime, "_prepare_stage_plans", prepare)
    try:
        assert runtime._prepare_stage_plans() == []
        assert methods_seen == ["spawn"]
        assert runtime._head_mp_method_before_spawn is None
    finally:
        runtime._cleanup_distributed_infra()
    assert "VLLM_WORKER_MULTIPROC_METHOD" not in os.environ


def test_head_owned_policy_restored_when_stage_preparation_fails(monkeypatch):
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    runtime = _runtime_without_server()

    def fail(_runtime):
        assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
        raise RuntimeError("stage preparation failed")

    monkeypatch.setattr(StageRuntime, "_prepare_stage_plans", fail)
    with pytest.raises(RuntimeError, match="stage preparation failed"):
        runtime._prepare_stage_plans()
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "fork"
