# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Basic module policy survives public configuration and stage projection."""

import pytest

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.errors import ConfigError
from vllm_omni.diffusion.weight_management.startup import execution_offload_facts

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def clean_prompt_cache_environment(monkeypatch):
    monkeypatch.delenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE", raising=False)
    monkeypatch.delenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE", raising=False)


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("preset", [None, "none", "module"])
def test_basic_config_preserves_choice_and_offload_facts(projected, preset, tmp_path):
    from vllm_omni.config.omni_config import _DiffusionConfigProjection

    factory = _DiffusionConfigProjection.from_kwargs if projected else OmniDiffusionConfig
    config = factory(model=str(tmp_path), weight_backend="unified", diffusion_offload=preset)
    assert config.diffusion_offload == preset
    facts = execution_offload_facts(config)
    assert facts.whole_component_offload is (preset == "module")
    assert not facts.weight_collectives and not facts.text_encoder_allgather
    assert not config.enable_cpu_offload and not config.enable_layerwise_offload


@pytest.mark.parametrize("preset", ["unknown", True])
def test_unavailable_presets_fail_before_model_construction(preset, tmp_path):
    with pytest.raises(ConfigError):
        OmniDiffusionConfig(model=str(tmp_path), weight_backend="unified", diffusion_offload=preset)
