# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import builtins
import logging
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import vllm.utils.import_utils

import vllm_omni.platforms as platforms

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _clear_platform_override(monkeypatch):
    monkeypatch.delenv(platforms.OMNI_PLATFORM_ENV, raising=False)


def _install_fake_torch_and_torch_npu(monkeypatch, *, preinstalled_npu: bool, torch_npu_loader):
    fake_torch = ModuleType("torch")
    if preinstalled_npu:
        setattr(fake_torch, "npu", SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "torch_npu", raising=False)

    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch_npu":
            return torch_npu_loader(fake_torch)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    return fake_torch


def test_failing_oot_plugin_is_logged_and_falls_back(monkeypatch, caplog):
    monkeypatch.setattr(platforms, "sail_omni_platform_plugin", lambda: None)
    plugin_name = "raising_oot_plugin"

    def raising_plugin():
        raise RuntimeError("injected platform detection failure")

    monkeypatch.setattr(platforms, "builtin_omni_platform_plugins", {})
    monkeypatch.setattr(
        platforms,
        "load_omni_plugins_by_group",
        lambda _group: {plugin_name: raising_plugin},
    )

    target_logger = logging.getLogger(platforms.__name__)
    target_logger.addHandler(caplog.handler)
    previous_level = target_logger.level
    target_logger.setLevel(logging.DEBUG)
    try:
        platform_cls = platforms.resolve_current_omni_platform_cls_qualname()
    finally:
        target_logger.removeHandler(caplog.handler)
        target_logger.setLevel(previous_level)

    assert platform_cls == "vllm_omni.platforms.interface.UnspecifiedOmniPlatform"
    assert plugin_name in caplog.text
    assert "RuntimeError: injected platform detection failure" in caplog.text


def test_sail_returns_before_other_platform_probes(monkeypatch):
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(platforms, "resolve_obj_by_qualname", lambda _qualname: object)
    cuda = Mock()
    load_plugins = Mock(return_value={})
    monkeypatch.setattr(platforms, "builtin_omni_platform_plugins", {"cuda": cuda})
    monkeypatch.setattr(platforms, "load_omni_plugins_by_group", load_plugins)

    expected = "vllm_omni.platforms.sail.platform.PPUOmniPlatform"
    assert platforms.resolve_current_omni_platform_cls_qualname() == expected
    run.assert_called_once()
    assert run.call_args.args == (["ppu-smi"],)
    assert run.call_args.kwargs["check"]
    assert run.call_args.kwargs["timeout"] > 0
    cuda.assert_not_called()
    load_plugins.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [FileNotFoundError(), subprocess.CalledProcessError(1, "ppu-smi"), subprocess.TimeoutExpired("ppu-smi", 5), None],
)
def test_cuda_detection_when_sail_unavailable(monkeypatch, error):
    warning = Mock()
    monkeypatch.setattr(platforms.logger, "warning", warning)
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=error))
    monkeypatch.setattr(platforms, "resolve_obj_by_qualname", Mock(side_effect=ModuleNotFoundError("vllm_sail")))
    monkeypatch.setattr(platforms, "builtin_omni_platform_plugins", {"cuda": platforms.cuda_omni_platform_plugin})
    nvml = Mock()
    nvml.nvmlDeviceGetCount.return_value = 1
    monkeypatch.setattr(vllm.utils.import_utils, "import_pynvml", lambda: nvml)
    monkeypatch.setattr(platforms, "load_omni_plugins_by_group", lambda _group: {})

    expected = "vllm_omni.platforms.cuda.platform.CudaOmniPlatform"
    assert platforms.resolve_current_omni_platform_cls_qualname() == expected
    if error is None:
        warning.assert_called_once()
        assert "vllm-sail" in warning.call_args.args[0]
    else:
        warning.assert_not_called()


def test_oot_still_overrides_cuda_without_sail(monkeypatch):
    monkeypatch.setattr(platforms, "sail_omni_platform_plugin", lambda: None)
    monkeypatch.setattr(platforms, "builtin_omni_platform_plugins", {"cuda": lambda: "test.CudaPlatform"})
    monkeypatch.setattr(
        platforms, "load_omni_plugins_by_group", lambda _group: {"custom": lambda: "test.CustomPlatform"}
    )

    assert platforms.resolve_current_omni_platform_cls_qualname() == "test.CustomPlatform"


def test_omni_sail_identity_is_owned_by_omni(monkeypatch):
    upstream = pytest.importorskip("vllm_sail.platform")
    from vllm_omni.platforms.sail.platform import PPUOmniPlatform

    monkeypatch.setattr(upstream.PPUPlatform, "is_ppu", classmethod(lambda cls: False), raising=False)
    assert PPUOmniPlatform().is_ppu()
    assert PPUOmniPlatform().is_cuda()


def test_npu_plugin_imports_torch_npu_when_torch_has_no_npu_attr(monkeypatch):
    monkeypatch.setattr(platforms, "sail_omni_platform_plugin", lambda: None)
    imports = []

    def load_torch_npu(fake_torch):
        imports.append("torch_npu")
        setattr(fake_torch, "npu", SimpleNamespace(is_available=lambda: True))
        mod = ModuleType("torch_npu")
        sys.modules["torch_npu"] = mod
        return mod

    fake_torch = _install_fake_torch_and_torch_npu(
        monkeypatch,
        preinstalled_npu=False,
        torch_npu_loader=load_torch_npu,
    )
    assert not hasattr(fake_torch, "npu")

    monkeypatch.setattr(
        platforms,
        "builtin_omni_platform_plugins",
        {"npu": platforms.npu_omni_platform_plugin},
    )
    monkeypatch.setattr(platforms, "load_omni_plugins_by_group", lambda _group: {})

    assert platforms.npu_omni_platform_plugin() == "vllm_omni.platforms.npu.platform.NPUOmniPlatform"
    assert imports == ["torch_npu"]
    assert platforms.resolve_current_omni_platform_cls_qualname() == "vllm_omni.platforms.npu.platform.NPUOmniPlatform"
    assert imports == ["torch_npu"]


def test_npu_plugin_returns_none_when_torch_npu_is_missing(monkeypatch):
    def missing_torch_npu(_fake_torch):
        raise ImportError("No module named 'torch_npu'")

    _install_fake_torch_and_torch_npu(
        monkeypatch,
        preinstalled_npu=False,
        torch_npu_loader=missing_torch_npu,
    )

    assert platforms.npu_omni_platform_plugin() is None


def test_npu_plugin_returns_none_when_torch_npu_raises_runtime_error(monkeypatch):
    def broken_torch_npu(_fake_torch):
        raise RuntimeError("broken CANN")

    _install_fake_torch_and_torch_npu(
        monkeypatch,
        preinstalled_npu=False,
        torch_npu_loader=broken_torch_npu,
    )

    assert platforms.npu_omni_platform_plugin() is None


def test_npu_plugin_uses_existing_torch_npu_without_reimporting(monkeypatch):
    def unexpected_import(_fake_torch):
        raise AssertionError("torch_npu should not be imported when torch.npu is already present")

    _install_fake_torch_and_torch_npu(
        monkeypatch,
        preinstalled_npu=True,
        torch_npu_loader=unexpected_import,
    )

    assert platforms.npu_omni_platform_plugin() == "vllm_omni.platforms.npu.platform.NPUOmniPlatform"


def test_npu_plugin_returns_none_when_npu_not_available(monkeypatch):
    def unavailable_torch_npu(fake_torch):
        fake_torch.npu = SimpleNamespace(is_available=lambda: False)
        return ModuleType("torch_npu")

    _install_fake_torch_and_torch_npu(
        monkeypatch,
        preinstalled_npu=False,
        torch_npu_loader=unavailable_torch_npu,
    )

    assert platforms.npu_omni_platform_plugin() is None
