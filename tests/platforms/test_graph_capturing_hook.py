# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Platform ``is_graph_capturing()`` overrides and the MAGI-2 capture check that uses them."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import vllm_omni.diffusion.models.magi2.magi_compile_boundaries as boundaries

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Platform:
    def __init__(self, device_type: str, capturing: bool) -> None:
        self.device_type = device_type
        self.capturing = capturing

    def is_graph_capturing(self) -> bool:
        return self.capturing


@pytest.mark.parametrize("device_type", ["cuda", "musa", "xpu", "npu"])
def test_magi2_capture_check_follows_platform_hook(monkeypatch: pytest.MonkeyPatch, device_type: str) -> None:
    platform = _Platform(device_type, capturing=True)
    monkeypatch.setattr(boundaries, "current_omni_platform", platform)

    # torch.device() rejects backends that are not loaded (musa, npu), so pass a stand-in.
    device = SimpleNamespace(type=device_type)
    assert boundaries._is_accelerator_stream_capturing(device) is True
    platform.capturing = False
    assert boundaries._is_accelerator_stream_capturing(device) is False


def test_magi2_capture_check_ignores_other_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(boundaries, "current_omni_platform", _Platform("xpu", capturing=True))

    assert boundaries._is_accelerator_stream_capturing(torch.device("cpu")) is False


def _import_musa_platform(monkeypatch: pytest.MonkeyPatch):
    fake_vllm_musa = ModuleType("vllm_musa")
    fake_vllm_musa_platform = ModuleType("vllm_musa.platform")
    setattr(fake_vllm_musa_platform, "MUSAPlatformBase", type("MUSAPlatformBase", (), {}))
    monkeypatch.setitem(sys.modules, "vllm_musa", fake_vllm_musa)
    monkeypatch.setitem(sys.modules, "vllm_musa.platform", fake_vllm_musa_platform)
    monkeypatch.delitem(sys.modules, "vllm_omni.platforms.musa.platform", raising=False)
    return importlib.import_module("vllm_omni.platforms.musa.platform").MUSAOmniPlatform


@pytest.mark.parametrize("capturing", [True, False])
def test_musa_platform_reports_torch_musa_capture_state(monkeypatch: pytest.MonkeyPatch, capturing: bool) -> None:
    platform = _import_musa_platform(monkeypatch)
    monkeypatch.setattr(torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: capturing), raising=False)

    assert platform.is_graph_capturing() is capturing


def test_musa_platform_without_capture_query_is_not_capturing(monkeypatch: pytest.MonkeyPatch) -> None:
    platform = _import_musa_platform(monkeypatch)
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)

    assert platform.is_graph_capturing() is False
