# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Existing diffusion executor transports preserve orchestration identity."""

import multiprocessing
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace

import pytest

from tests.helpers.stage_metadata import make_stage_metadata
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.executor.abstract import DiffusionExecutor
from vllm_omni.diffusion.executor.uniproc_executor import UniProcDiffusionExecutor

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _ConfigWorker:
    """Capture the real wrapper's worker configuration without device setup."""

    def __init__(self, *, od_config, **kwargs):
        self.od_config = od_config

    def shutdown(self):
        """Keep this resource-free worker compatible with executor cleanup."""


class _CustomExecutor(UniProcDiffusionExecutor):
    """Exercise the public custom executor class selection path."""


@pytest.mark.parametrize("backend", ["uni", "ray", "custom"])
def test_worker_wrapper_preserves_identity_for_builtin_and_custom_executors(monkeypatch, backend):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "get_diffusion_worker_cls", lambda: f"{__name__}._ConfigWorker")
    config = OmniDiffusionConfig(model=None)
    config.deployment_id = "a" * 32
    if backend == "ray":
        from vllm_omni.diffusion.executor.ray_executor import RayDiffusionWorkerWrapper

        actor = RayDiffusionWorkerWrapper(0)
        actor.init_worker(ForkingPickler.loads(ForkingPickler.dumps(config)), 0, "tcp://127.0.0.1:15000")
        try:
            assert actor.worker.worker.od_config.deployment_id == "a" * 32
        finally:
            actor.shutdown()
    else:
        config.distributed_executor_backend = _CustomExecutor if backend == "custom" else "uni"
        executor = DiffusionExecutor.get_class(config)(config)
        try:
            assert executor.driver_worker.worker.od_config is config
            assert executor.driver_worker.worker.od_config.deployment_id == "a" * 32
        finally:
            executor.shutdown()


def test_inline_client_passes_same_identity_to_engine_factory(monkeypatch):
    from vllm_omni.diffusion.inline_stage_diffusion_client import DiffusionEngine, InlineStageDiffusionClient

    config = OmniDiffusionConfig(model=None)
    config.deployment_id = "a" * 32
    monkeypatch.setattr(config, "enrich_config", lambda: None)
    observed = []

    def make_engine(od_config):
        observed.append(od_config)
        raise RuntimeError("engine construction boundary")

    monkeypatch.setattr(DiffusionEngine, "make_engine", make_engine)
    with pytest.raises(RuntimeError, match="engine construction boundary"):
        InlineStageDiffusionClient("unused", config, make_stage_metadata(stage_type="diffusion"))
    assert observed[0] is config
    assert observed[0].deployment_id == "a" * 32


def test_stage_process_launch_serializes_identity(monkeypatch):
    from vllm_omni.diffusion import stage_diffusion_proc

    config = OmniDiffusionConfig(model=None)
    config.deployment_id = "a" * 32
    observed = []

    def process(**kwargs):
        observed.append(ForkingPickler.loads(ForkingPickler.dumps(kwargs["kwargs"]["od_config"])))
        return SimpleNamespace(start=lambda: None)

    monkeypatch.setattr(stage_diffusion_proc, "get_mp_context", lambda: SimpleNamespace(Process=process))
    monkeypatch.setattr(stage_diffusion_proc.StageDiffusionProcManager, "_wait_until_started", lambda *args: None)
    stage_diffusion_proc.StageDiffusionProcManager(model="unused", od_config=config, stage_init_timeout=10)
    assert observed[0].deployment_id == "a" * 32


def _report_deployment_id(rank, config, writer, *args, **kwargs):
    """Report a spawned worker's configuration through the startup pipe."""
    writer.send({"status": "ready", "result_handle": config.deployment_id})
    writer.close()


def test_multiproc_executor_spawn_preserves_identity(monkeypatch):
    from vllm_omni.diffusion.executor import multiproc_executor

    config = OmniDiffusionConfig(model=None)
    config.deployment_id = "a" * 32
    context = multiprocessing.get_context("spawn")
    previous_start_method = multiprocessing.get_start_method(allow_none=True)
    executor = object.__new__(multiproc_executor.MultiprocDiffusionExecutor)
    executor.od_config = config
    executor._mp_context = context
    monkeypatch.setattr(multiproc_executor.WorkerProc, "worker_main", _report_deployment_id)
    processes = []
    try:
        processes, identities = executor._launch_workers(None, [context.Event()])
        assert identities == ["a" * 32]
        for process in processes:
            process.join(30)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(10)
        multiprocessing.set_start_method(previous_start_method, force=True)
