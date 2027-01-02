# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""GC freezing around the startup of an inline diffusion worker."""

import gc
from contextlib import closing

import pytest

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.worker import diffusion_worker
from vllm_omni.entrypoints.omni import Omni

MODEL = "akshan-main/tiny-ernie-image-modular-pipe"


@pytest.mark.core_model
@pytest.mark.diffusion
@pytest.mark.usefixtures("clean_gpu_memory_between_tests")
@hardware_test(res={"cuda": "L4", "rocm": "MI325"})
def test_inline_worker_startup_runs_inside_one_gc_freeze(monkeypatch):
    """The heap is frozen before the worker starts and unfrozen once it is ready."""
    events = []

    def record(owner, name):
        original = getattr(owner, name)

        def recorded(*args, **kwargs):
            events.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, recorded)

    record(diffusion_worker, "freeze_gc_heap")
    record(diffusion_worker.DiffusionWorker, "init_device")
    record(diffusion_worker.DiffusionWorker, "load_model")
    record(gc, "unfreeze")

    with closing(Omni(model=MODEL, enforce_eager=True)):
        assert events == ["freeze_gc_heap", "init_device", "load_model", "unfreeze"]
