# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Focused tests for OmniARModelRunner eager KV sender initialization and budget integration."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from vllm.config import CUDAGraphMode

import vllm_omni.distributed.omni_connectors.kv_transfer_manager as ktm_mod
import vllm_omni.worker.base as worker_base
from vllm_omni.worker.base import OmniGPUWorkerBase
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

GIB = 1024**3


def _patch_super_init(monkeypatch, *, vllm_config, model_config):
    """Stub OmniGPUModelRunner.__init__ to bind configs without GPU setup."""

    def _fake_parent_init(self, *args, **kwargs):
        del args, kwargs
        self.vllm_config = vllm_config
        self.model_config = model_config
        self._omni_data_plane = None
        self.model_memory_usage = 10 * GIB

    monkeypatch.setattr(OmniGPUModelRunner, "__init__", _fake_parent_init)


def test_ar_runner_eagerly_initializes_kv_sender_before_profile_and_budget(monkeypatch):
    """When need_send_cache=True and connector_config is present, runner __init__
    creates the KV connector before profile_run() and determine_available_memory()."""
    events: list[str] = []
    created_connectors: list[object] = []

    class _PreallocConnector:
        def __init__(self, slab_bytes: int):
            self._slab_bytes = slab_bytes
            self.closed = False

        def prealloc_non_torch_gpu_bytes(self) -> int:
            return self._slab_bytes

        def close(self) -> None:
            self.closed = True

    def _fake_create_connector(spec):
        events.append(f"create_connector:{spec.name}")
        conn = _PreallocConnector(2 * GIB)
        created_connectors.append(conn)
        return conn

    monkeypatch.setattr(ktm_mod.OmniConnectorFactory, "create_connector", staticmethod(_fake_create_connector))

    model_config = SimpleNamespace(
        stage_id=0,
        omni_kv_config={
            "need_send_cache": True,
            "omni_from_stage": "0",
            "omni_to_stage": "1",
            "connector_config": {
                "type": "RustShmConnector",
                "gpu_ipc": True,
                "wakeup_scope": "/tmp/test_ar_eager_scope",
            },
        },
    )
    vllm_config = SimpleNamespace(
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
    )
    _patch_super_init(monkeypatch, vllm_config=vllm_config, model_config=model_config)

    runner = OmniARModelRunner(vllm_config, "cpu")

    # Connector must already exist right after __init__, before any request or profile_run.
    assert runner.kv_transfer_manager is not None
    assert runner.kv_transfer_manager._connector is created_connectors[0]
    assert events == ["create_connector:RustShmConnector"]

    # Wire the runner into OmniGPUWorkerBase and verify determine_available_memory
    # accounts for the eagerly pre-allocated non-Torch GPU slab under quiescent_window.
    runner.profile_run = lambda: events.append("profile_run")
    worker = object.__new__(OmniGPUWorkerBase)
    worker.model_runner = runner
    worker.vllm_config = vllm_config
    worker.cache_config = SimpleNamespace(
        kv_cache_memory_bytes=0,
        gpu_memory_utilization=0.8,
        resolved_gpu_memory_utilization=0.8,
    )
    worker.init_snapshot = SimpleNamespace(total_memory=40 * GIB, free_memory=40 * GIB)
    worker.requested_memory = 30 * GIB
    worker.local_rank = 0
    worker.profile_in_quiescent_window()

    @contextmanager
    def _fake_mp(snapshot, weights_memory):
        del snapshot
        yield SimpleNamespace(
            before_profile=SimpleNamespace(torch_allocated=weights_memory, non_torch_memory=5 * GIB),
            after_profile=SimpleNamespace(non_torch_memory=6 * GIB),
            non_torch_increase=8 * GIB,
            torch_peak_increase=2 * GIB,
            total_consumed=weights_memory + 8 * GIB,
            transient_peak_headroom=2 * GIB,
            non_kv_cache_memory=weights_memory + 10 * GIB,
        )

    monkeypatch.setattr(worker_base, "memory_profiling", _fake_mp)

    available = worker.determine_available_memory()

    assert events == ["create_connector:RustShmConnector", "profile_run"]
    # weights(10G) + peak(2G) + window_delta(1G) + prealloc(2G) = 15G -> available = 15G.
    assert worker.non_torch_memory == 3 * GIB
    assert worker.total_consumed == 13 * GIB
    assert available == 15 * GIB

    # Shutdown closes the eagerly initialized KV transfer manager.
    parent_shutdown = []
    monkeypatch.setattr(OmniGPUModelRunner, "shutdown", lambda self: parent_shutdown.append(True))
    runner.shutdown()
    assert created_connectors[0].closed is True
    assert parent_shutdown == [True]


@pytest.mark.parametrize(
    ("connector_cfg", "exc_cls"),
    [
        ({"type": "RustShmConnector", "gpu_ipc": True, "wakeup_scope": "/tmp/failfast"}, RuntimeError),
        ({"type": "RustShmConnector", "gpu_ipc_strict": True, "wakeup_scope": "/tmp/failfast"}, OSError),
        ({"type": "SharedMemoryConnector"}, RuntimeError),
    ],
)
def test_ar_runner_eager_init_fails_fast_on_connector_creation_error(monkeypatch, connector_cfg, exc_cls):
    """Connector creation failures during AR runner init must raise instead of
    silently setting _connector = False and skipping KV sends later."""

    def _boom(spec):
        raise exc_cls(f"connector init boom for {spec.name}")

    monkeypatch.setattr(ktm_mod.OmniConnectorFactory, "create_connector", staticmethod(_boom))

    model_config = SimpleNamespace(
        stage_id=0,
        omni_kv_config={
            "need_send_cache": True,
            "omni_from_stage": "0",
            "omni_to_stage": "1",
            "connector_config": connector_cfg,
        },
    )
    vllm_config = SimpleNamespace(kv_transfer_config=None)
    _patch_super_init(monkeypatch, vllm_config=vllm_config, model_config=model_config)

    with pytest.raises((exc_cls, RuntimeError), match="connector init boom"):
        OmniARModelRunner(vllm_config, "cpu")


@pytest.mark.parametrize(
    "omni_kv_config",
    [
        None,
        {"need_send_cache": True, "connector_config": None},
        {"need_send_cache": True, "connector_config": {}},
        {"need_send_cache": False, "connector_config": {"type": "RustShmConnector", "gpu_ipc": True}},
    ],
)
def test_ar_runner_skips_eager_kv_init_when_unconfigured_or_not_sending(monkeypatch, omni_kv_config):
    """Backward compatibility: no eager KV manager creation when connector_config is
    absent or need_send_cache is False."""

    def _forbid_create(spec):
        pytest.fail(f"Unexpected eager connector creation for {spec}")

    monkeypatch.setattr(ktm_mod.OmniConnectorFactory, "create_connector", staticmethod(_forbid_create))

    model_config = SimpleNamespace(stage_id=0, omni_kv_config=omni_kv_config)
    vllm_config = SimpleNamespace(kv_transfer_config=None)
    _patch_super_init(monkeypatch, vllm_config=vllm_config, model_config=model_config)

    runner = OmniARModelRunner(vllm_config, "cpu")

    assert runner.kv_transfer_manager is None
