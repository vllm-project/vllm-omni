# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Platform ``is_graph_capturing()`` overrides and the MAGI-2 capture check that uses them."""

import importlib
import sys
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest
import torch

import vllm_omni.diffusion.graph as graph_mod
import vllm_omni.diffusion.models.magi2.magi_compile_boundaries as boundaries
import vllm_omni.platforms as platforms_pkg

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_MISSING = object()
_MUSA_MODULES = ("vllm_musa", "vllm_musa.platform", "vllm_omni.platforms.musa", "vllm_omni.platforms.musa.platform")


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

    device = SimpleNamespace(type=device_type)
    assert boundaries._is_accelerator_stream_capturing(device) is True
    platform.capturing = False
    assert boundaries._is_accelerator_stream_capturing(device) is False


def test_magi2_capture_check_ignores_other_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(boundaries, "current_omni_platform", _Platform("xpu", capturing=True))

    assert boundaries._is_accelerator_stream_capturing(torch.device("cpu")) is False


def _import_state() -> tuple[dict[str, object], object]:
    return {name: sys.modules.get(name, _MISSING) for name in _MUSA_MODULES}, vars(platforms_pkg).get("musa", _MISSING)


@pytest.fixture
def musa_platform():
    saved_modules, saved_attr = _import_state()
    fake_platform = ModuleType("vllm_musa.platform")
    setattr(fake_platform, "MUSAPlatformBase", type("MUSAPlatformBase", (), {}))
    for name in _MUSA_MODULES[2:]:
        sys.modules.pop(name, None)
    sys.modules["vllm_musa"] = ModuleType("vllm_musa")
    sys.modules["vllm_musa.platform"] = fake_platform
    try:
        yield importlib.import_module("vllm_omni.platforms.musa.platform").MUSAOmniPlatform
    finally:
        for name, module in saved_modules.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = cast(ModuleType, module)
        if saved_attr is _MISSING:
            vars(platforms_pkg).pop("musa", None)
        else:
            platforms_pkg.musa = saved_attr
    assert _import_state() == (saved_modules, saved_attr)


@pytest.mark.parametrize("capturing", [True, False])
def test_musa_platform_reports_torch_musa_capture_state(
    monkeypatch: pytest.MonkeyPatch, musa_platform, capturing: bool
) -> None:
    monkeypatch.setattr(torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: capturing), raising=False)

    assert musa_platform.is_graph_capturing() is capturing


def test_musa_platform_without_capture_query_is_not_capturing(monkeypatch: pytest.MonkeyPatch, musa_platform) -> None:
    monkeypatch.setattr(torch, "musa", SimpleNamespace(), raising=False)

    assert musa_platform.is_graph_capturing() is False


@pytest.mark.parametrize("capturing", [True, False])
def test_musa_capture_state_gates_graph_cache_release(
    monkeypatch: pytest.MonkeyPatch, musa_platform, capturing: bool
) -> None:
    emptied = []
    monkeypatch.setattr(torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: capturing), raising=False)
    monkeypatch.setattr(musa_platform, "empty_cache", classmethod(lambda cls: emptied.append(True)), raising=False)
    monkeypatch.setattr(graph_mod, "current_omni_platform", musa_platform)

    with graph_mod._cache_emptied_first():
        pass

    assert emptied == ([] if capturing else [True])
