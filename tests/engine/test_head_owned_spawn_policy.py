# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os

import pytest
from vllm.utils.system_utils import get_mp_context

from vllm_omni.engine.stage_runtime import DistStageRuntime

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("requested", ["fork", "spawn", None])
def test_head_owned_launches_use_spawn_and_restore_policy(monkeypatch, requested):
    if requested is None:
        monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    else:
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", requested)
    runtime = object.__new__(DistStageRuntime)
    runtime._head_mp_method_before_spawn = None
    runtime._head_mp_method_overridden = False
    runtime._omni_master_server = None
    runtime._coordinator_runtime = None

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
