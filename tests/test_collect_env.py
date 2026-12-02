# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def load_collect_env(monkeypatch):
    fake_vllm = ModuleType("vllm")
    fake_vllm_envs = ModuleType("vllm.envs")
    fake_vllm_envs.__dict__["environment_variables"] = {}
    fake_vllm.__dict__["envs"] = fake_vllm_envs

    monkeypatch.setitem(sys.modules, "regex", re)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.envs", fake_vllm_envs)
    monkeypatch.setitem(sys.modules, "vllm_omni", ModuleType("vllm_omni"))

    module_name = "collect_env_pip_under_test"
    path = Path(__file__).parents[1] / "collect_env.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def make_minimal_system_env(collect_env, *, pip_packages):
    return collect_env.SystemEnv(
        torch_version="N/A",
        is_debug_build="N/A",
        cuda_compiled_version="N/A",
        gcc_version=None,
        clang_version=None,
        cmake_version=None,
        os="Linux",
        libc_version="glibc-2.39",
        python_version="3.12.0 (64-bit runtime)",
        python_platform="Linux-x86_64",
        is_cuda_available="N/A",
        cuda_runtime_version=None,
        cuda_module_loading="N/A",
        nvidia_driver_version=None,
        nvidia_gpu_models=None,
        cudnn_version=None,
        pip_version="pip3",
        pip_packages=pip_packages,
        conda_packages=None,
        hip_compiled_version="N/A",
        hip_runtime_version="N/A",
        miopen_runtime_version="N/A",
        caching_allocator_config="",
        is_xnnpack_available="N/A",
        cpu_info="Test CPU",
        rocm_version=None,
        vllm_version="N/A",
        vllm_omni_version="N/A",
        vllm_build_flags="CUDA Archs: Not Set; ROCm: Disabled",
        gpu_topo=None,
        env_vars="",
    )


def test_get_pip_packages_returns_none_when_pip_and_uv_unavailable(monkeypatch):
    collect_env = load_collect_env(monkeypatch)
    monkeypatch.delenv("UV", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "pip" else object())
    monkeypatch.setattr(collect_env, "is_uv_venv", lambda: False)

    called = []
    pip_version, output = collect_env.get_pip_packages(lambda cmd: called.append(cmd) or (0, "", ""))

    assert pip_version == "pip3"
    assert output is None
    assert called == []


def test_get_pip_packages_returns_none_when_uv_command_fails(monkeypatch):
    collect_env = load_collect_env(monkeypatch)
    monkeypatch.setenv("UV", "1")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "pip" else object())

    commands = []

    def fake_run(cmd):
        commands.append(cmd)
        return 127, "", "Command not found: uv"

    pip_version, output = collect_env.get_pip_packages(fake_run)

    assert pip_version == "pip3"
    assert output is None
    assert commands == [["uv", "pip", "list", "--format=freeze"]]


def test_get_pip_packages_returns_none_when_pip_command_fails(monkeypatch):
    collect_env = load_collect_env(monkeypatch)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "pip" else None)

    pip_version, output = collect_env.get_pip_packages(lambda _cmd: (1, "", "pip failed"))

    assert pip_version == "pip3"
    assert output is None


def test_pretty_str_distinguishes_unavailable_and_empty_pip_inventory(monkeypatch):
    collect_env = load_collect_env(monkeypatch)

    unavailable_report = collect_env.pretty_str(make_minimal_system_env(collect_env, pip_packages=None))
    empty_report = collect_env.pretty_str(make_minimal_system_env(collect_env, pip_packages=""))

    assert "[pip3] Could not collect" in unavailable_report
    assert "[pip3] No relevant packages" in empty_report
