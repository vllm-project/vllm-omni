# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Load-time placement: offload-aware host residency and the fit guard."""

import types

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.offloader import placement
from vllm_omni.diffusion.offloader.placement import (
    ComponentFitError,
    check_component_fit,
    component_weight_bytes,
    place_component,
)

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

GIB = 1 << 30


def _config(**attrs):
    """Minimal stand-in for OmniDiffusionConfig accepted by resolve_offload."""
    base = {
        "diffusion_offload_config": None,
        "enable_cpu_offload": False,
        "enable_layerwise_offload": False,
        "enable_distributed_layerwise_offload": False,
        "enable_submodule_offload": False,
        "dlo_use_allgather": True,
        "pin_cpu_memory": True,
        "dlo_resident_layers": 0,
    }
    base.update(attrs)
    return types.SimpleNamespace(**base)


class TinyEncoder(nn.Module):
    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        self.proj = nn.Parameter(torch.zeros(1024, dtype=dtype))
        self.register_buffer("scale", torch.zeros(512, dtype=dtype))


def test_component_weight_bytes_counts_parameters_and_buffers():
    module = TinyEncoder()
    # 1024 + 512 elements at 2 bytes each.
    assert component_weight_bytes(module) == (1024 + 512) * 2


def test_check_component_fit_raises_with_actionable_config():
    with pytest.raises(ComponentFitError) as excinfo:
        check_component_fit("text_encoder", 11 * GIB, 7 * GIB, 8 * GIB, torch.device("cuda:0"), "org/model")
    message = str(excinfo.value)
    assert "text_encoder" in message
    assert "org/model" in message
    assert '{"mode":"layer","components":["text_encoder"]}' in message
    assert '{"mode":"module","components":["text_encoder"]}' in message
    err = excinfo.value
    assert (err.needed_bytes, err.free_bytes, err.total_bytes) == (11 * GIB, 7 * GIB, 8 * GIB)


def test_check_component_fit_warns_when_tight(caplog):
    with caplog.at_level("WARNING"):
        check_component_fit("dit", int(6.8 * GIB), int(7.0 * GIB), 8 * GIB, torch.device("cuda:0"))
    assert "Tight fit for dit" in caplog.text


def test_check_component_fit_accepts_roomy_component():
    check_component_fit("dit", 2 * GIB, 7 * GIB, 8 * GIB, torch.device("cuda:0"))


def test_place_component_keeps_offloaded_component_on_host(monkeypatch):
    config = _config(diffusion_offload_config={"mode": "layer", "components": ["text_encoder"]})

    def _must_not_query(*_args, **_kwargs):
        raise AssertionError("offloaded components must not query device memory")

    monkeypatch.setattr(placement.current_omni_platform, "get_device_memory", _must_not_query)
    module = TinyEncoder()
    placed = place_component(module, "text_encoder", config, "meta", model="org/model")
    assert placed is module
    assert placed.proj.device.type == "cpu"


def test_legacy_layerwise_alias_does_not_select_text_encoder(monkeypatch):
    # The alias maps to DEFAULT_OFFLOAD_COMPONENTS={"dit"}; the encoder is then
    # guarded like any other component.
    config = _config(enable_layerwise_offload=True)
    monkeypatch.setattr(placement.current_omni_platform, "get_device_memory", lambda _d: (1 << 10, 8 * GIB))
    with pytest.raises(ComponentFitError):
        place_component(TinyEncoder(), "text_encoder", config, "meta", model="org/model")


def test_place_component_moves_when_it_fits(monkeypatch):
    config = _config()
    monkeypatch.setattr(placement.current_omni_platform, "get_device_memory", lambda _d: (7 * GIB, 8 * GIB))
    placed = place_component(TinyEncoder(), "text_encoder", config, "meta", model="org/model")
    assert placed.proj.device.type == "meta"


def test_place_component_raises_before_moving_when_it_does_not_fit(monkeypatch):
    config = _config()
    monkeypatch.setattr(placement.current_omni_platform, "get_device_memory", lambda _d: (1 << 10, 8 * GIB))
    module = TinyEncoder()
    with pytest.raises(ComponentFitError):
        place_component(module, "text_encoder", config, "meta", model="org/model")
    assert module.proj.device.type == "cpu"


def test_place_component_skip_env_bypasses_guard(monkeypatch):
    config = _config()
    monkeypatch.setenv(placement.SKIP_FIT_CHECK_ENV, "1")

    def _must_not_query(*_args, **_kwargs):
        raise AssertionError("skip env must bypass the memory query")

    monkeypatch.setattr(placement.current_omni_platform, "get_device_memory", _must_not_query)
    placed = place_component(TinyEncoder(), "text_encoder", config, "meta", model="org/model")
    assert placed.proj.device.type == "meta"


def test_place_component_cpu_target_skips_guard(monkeypatch):
    config = _config()

    def _must_not_query(*_args, **_kwargs):
        raise AssertionError("cpu placement must not query device memory")

    monkeypatch.setattr(placement.current_omni_platform, "get_device_memory", _must_not_query)
    placed = place_component(TinyEncoder(), "text_encoder", config, "cpu", model="org/model")
    assert placed.proj.device.type == "cpu"
