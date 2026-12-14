# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import logging
import subprocess
from unittest.mock import Mock

import pytest
import vllm.utils.import_utils

import vllm_omni.platforms as platforms

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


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
