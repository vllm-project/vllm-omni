# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise MonoKernel class resolution with a small audio decoder."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_omni.monokernel import selector
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class AudioDecoder:
    def __init__(self, *, channels: int):
        self.channels = channels


class FastDecoder(AudioDecoder):
    pass


def _resolve(config):
    return selector.resolve_monokernel_cls(config, native_cls=AudioDecoder, model_package="models.audio")


def test_disabled_skips_plan_discovery(monkeypatch):
    load = Mock()
    monkeypatch.setattr(selector, "import_module", load)
    config = SimpleNamespace(monokernel=False, additional_config={})
    assert _resolve(config) is AudioDecoder
    config.additional_config = {"monokernel_plan": "fast"}
    with pytest.raises(ValueError, match="requires --monokernel"):
        _resolve(config)
    load.assert_not_called()


@pytest.mark.parametrize("name", [None, "auto", "fast", "other"])
def test_only_selected_decoder_loader_runs(monkeypatch, name):
    fast = Mock(return_value=FastDecoder)
    other = Mock(return_value=AudioDecoder)
    load = Mock(return_value=SimpleNamespace(DEFAULT_PLAN="fast", PLANS={"fast": fast, "other": other}))
    monkeypatch.setattr(selector, "import_module", load)
    monkeypatch.setattr(current_omni_platform, "get_platform_name", lambda: "npu")
    config = SimpleNamespace(monokernel=True, additional_config={} if name is None else {"monokernel_plan": name})
    decoder_cls = _resolve(config)
    assert decoder_cls is (AudioDecoder if name == "other" else FastDecoder)
    assert decoder_cls(channels=2).channels == 2
    selected, unused = (other, fast) if name == "other" else (fast, other)
    selected.assert_called_once_with()
    unused.assert_not_called()
    load.assert_called_once_with("models.audio.npu.monokernel")


def test_unknown_plan_does_not_load_default(monkeypatch):
    fast = Mock()
    registry = SimpleNamespace(DEFAULT_PLAN="fast", PLANS={"fast": fast})
    monkeypatch.setattr(selector, "import_module", lambda module: registry)
    with pytest.raises(ValueError, match="Unsupported monokernel_plan"):
        _resolve(SimpleNamespace(monokernel=True, additional_config={"monokernel_plan": "unknown"}))
    fast.assert_not_called()


def test_missing_backend_dependency_is_not_a_missing_registry(monkeypatch):
    load = Mock(side_effect=ModuleNotFoundError("missing runtime", name="backend_runtime"))
    monkeypatch.setattr(selector, "import_module", load)
    with pytest.raises(ModuleNotFoundError, match="missing runtime"):
        _resolve(SimpleNamespace(monokernel=True))
