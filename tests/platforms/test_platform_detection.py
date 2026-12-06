# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import logging
from types import SimpleNamespace

import pytest
import vllm.platforms

import vllm_omni.platforms as platforms

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_failing_oot_plugin_is_logged_and_falls_back(monkeypatch, caplog):
    plugin_name = "raising_oot_plugin"
    monkeypatch.setattr(vllm.platforms, "current_platform", SimpleNamespace())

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


@pytest.mark.parametrize("oot_plugin", [False, True])
def test_sail_bypasses_cuda_probe_and_preserves_oot_priority(monkeypatch, oot_plugin):
    def probe_cuda():
        pytest.fail("SAIL must bypass CUDA platform detection")

    monkeypatch.setattr(vllm.platforms, "current_platform", SimpleNamespace(is_ppu=lambda: True))
    monkeypatch.setattr(platforms, "builtin_omni_platform_plugins", {"cuda": probe_cuda})
    plugins = {"custom": lambda: "test.CustomPlatform"} if oot_plugin else {}
    monkeypatch.setattr(platforms, "load_omni_plugins_by_group", lambda _group: plugins)
    expected = "test.CustomPlatform" if oot_plugin else "vllm_omni.platforms.sail.platform.PPUOmniPlatform"

    assert platforms.resolve_current_omni_platform_cls_qualname() == expected


def test_cuda_detection_without_vllm_sail(monkeypatch):
    monkeypatch.setattr(vllm.platforms, "current_platform", SimpleNamespace(is_ppu=None))
    monkeypatch.setattr(platforms, "builtin_omni_platform_plugins", {"cuda": lambda: "test.CudaPlatform"})
    monkeypatch.setattr(platforms, "load_omni_plugins_by_group", lambda _group: {})

    assert platforms.resolve_current_omni_platform_cls_qualname() == "test.CudaPlatform"
