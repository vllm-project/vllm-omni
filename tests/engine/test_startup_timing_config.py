# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import ModuleType, SimpleNamespace

import pytest

from vllm_omni.engine import startup_timing_config as module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeTracingModule(ModuleType):
    startup_timing: object


class _FakeVllmModule(ModuleType):
    tracing: _FakeTracingModule


def test_build_startup_timing_dir_attributes_stage_replica_and_launch():
    assert (
        module.build_startup_timing_dir(
            "/tmp/omni-startup",
            stage_id=3,
            replica_id=7,
            launch_id="abc123",
        )
        == "/tmp/omni-startup/stage-3/replica-7/launch-abc123"
    )


def test_repeated_launches_are_isolated_under_one_timing_root():
    first = module.build_startup_timing_dir("/tmp/omni-startup", stage_id=1, replica_id=2, launch_id="first")
    second = module.build_startup_timing_dir("/tmp/omni-startup", stage_id=1, replica_id=2, launch_id="second")

    assert first != second
    assert first.endswith("stage-1/replica-2/launch-first")
    assert second.endswith("stage-1/replica-2/launch-second")


def test_configure_process_startup_timing_requires_the_upstream_api(monkeypatch):
    # The adapter writes the variable directly because this function runs in
    # the child process. Seed it through monkeypatch so the fixture restores
    # the frontend environment after the expected failure.
    monkeypatch.setenv(module.VLLM_STARTUP_TIMING_DIR, "/sentinel-before-test")
    fake_timing = SimpleNamespace(start=object())
    fake_tracing = _FakeTracingModule("vllm.tracing")
    fake_tracing.startup_timing = fake_timing
    fake_vllm = _FakeVllmModule("vllm")
    fake_vllm.tracing = fake_tracing
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.tracing", fake_tracing)

    with pytest.raises(RuntimeError, match="vLLM #74339"):
        module.configure_process_startup_timing("/tmp/omni-startup/stage-0/replica-0/launch-run")
