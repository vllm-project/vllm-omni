# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import os
import socket
import tempfile
from collections.abc import Iterator
from pathlib import Path
from shutil import rmtree

import pytest
from filelock import FileLock, ReadWriteLock, Timeout

from tests.model_tests.diffusion.model_settings import DIFFUSION_TEST_SETTINGS
from tests.model_tests.omni.model_settings import OMNI_TEST_SETTINGS

_MODEL_SETTINGS = {**DIFFUSION_TEST_SETTINGS, **OMNI_TEST_SETTINGS}


@pytest.fixture(scope="session")
def tiny_model_paths(request, run_level, tmp_path_factory):
    """Build or download the tiny models for the selected tests.

    At core_model level, builds tiny models via the builder function.
    At advanced_model / full_model level, uses the real HF model path or asset resolver.

    NOTE: this is session scoped to avoid churn in tiny model creation,
    but will ensure all the tiny models you need are created for the selected tests
    before it starts to execute them."""
    root = tmp_path_factory.getbasetemp()
    if hasattr(request.config, "workerinput"):
        root = root.parent
    base_path = root / f"tiny_models_{run_level}"
    use_lock = ReadWriteLock(base_path.with_suffix(".use.lock"))
    build_lock = ReadWriteLock(base_path.with_suffix(".build.lock"))
    data_file = base_path.with_suffix(".json")

    model_paths = {}
    built_paths = []

    with use_lock.read_lock():
        with build_lock.write_lock():
            if data_file.is_file():
                model_paths = json.loads(data_file.read_text())
            else:
                print("Initializing tiny models...")
                for item in request.session.items:
                    if not hasattr(item, "callspec"):
                        continue
                    model_name = item.callspec.params.get("model_name")
                    if model_name is None or model_name not in _MODEL_SETTINGS:
                        continue
                    if model_name not in model_paths:
                        settings = _MODEL_SETTINGS[model_name]
                        if run_level == "core_model":
                            print(f"Calling tiny model builder for: {model_name}")
                            path = settings.builder()
                            built_paths.append(path)
                        else:
                            print(f"Run level is {run_level}; {model_name} will use the full model")
                            if callable(settings.model):
                                path = settings.model()
                                built_paths.append(path)
                            else:
                                path = settings.model
                        model_paths[model_name] = path
                data_file.write_text(json.dumps(model_paths))

        yield model_paths

    with use_lock.write_lock():
        data_file.unlink(missing_ok=True)
        for path in built_paths:
            print(f"Removing tiny model: {path}")
            rmtree(path, ignore_errors=True)


@pytest.fixture
def diffusion_master_port(monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    """Lease a distributed port across model startup and teardown in parallel tests.

    The advisory lock coordinates model tests before their subprocesses listen.
    It does not reserve the port against unrelated applications.
    """
    owner = getattr(os, "getuid", lambda: 0)()
    for _ in range(128):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
            lock = FileLock(Path(tempfile.gettempdir()) / f"vllm-omni-test-port-{owner}-{port}.lock")
            try:
                lock.acquire(timeout=0)
            except Timeout:
                continue
        monkeypatch.setenv("MASTER_PORT", str(port))
        try:
            yield port
        finally:
            lock.release()
        return
    raise RuntimeError("Could not lease a diffusion test master port after 128 attempts")
