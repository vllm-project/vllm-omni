# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.config.omni_config import _DiffusionConfigProjection
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.errors import ConfigError

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def clean_prompt_cache_environment(monkeypatch):
    monkeypatch.delenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE", raising=False)
    monkeypatch.delenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE", raising=False)


@pytest.mark.parametrize("factory", [OmniDiffusionConfig, _DiffusionConfigProjection.from_kwargs])
@pytest.mark.parametrize(
    "setting,value",
    [
        ("diffusion_offload", "module"),
        ("diffusion_offload", "layerwise"),
        ("diffusion_offload", "distributed-layerwise"),
        ("diffusion_offload_policy", {"components": {"dit": {"mode": "module"}}}),
        ("host_registration_limit_gib", 1.0),
    ],
)
def test_new_controls_require_unified(factory, setting, value):
    with pytest.raises(ConfigError, match=f"{setting} requires --weight-backend unified"):
        factory(**{setting: value})


@pytest.mark.parametrize("factory", [OmniDiffusionConfig, _DiffusionConfigProjection.from_kwargs])
def test_empty_policy_rejected_at_both_config_boundaries(factory):
    with pytest.raises(ConfigError, match="requires a non-empty 'components' mapping"):
        factory(weight_backend="unified", diffusion_offload_policy={})


@pytest.mark.parametrize("factory", [OmniDiffusionConfig, _DiffusionConfigProjection.from_kwargs])
def test_same_source_exclusion_is_not_hidden_by_stack_rejection(factory):
    with pytest.raises(ConfigError, match="mutually exclusive within one config source"):
        factory(diffusion_offload="none", diffusion_offload_policy={"components": {"dit": {"mode": "module"}}})


@pytest.mark.parametrize("pin", [True, False])
def test_legacy_pinning_and_structured_config_keep_existing_precedence(pin):
    config = OmniDiffusionConfig(
        diffusion_offload="none",
        diffusion_offload_config={"mode": "module", "components": ["dit"], "pin_memory": False},
        pin_cpu_memory=pin,
    )
    assert config.weight_backend == "legacy"
    assert config.enable_cpu_offload
    assert config.pin_cpu_memory is False
    assert config.host_registration_limit_gib == 0
    assert config.max_lora_rank is None


@pytest.mark.parametrize("factory", [OmniDiffusionConfig, _DiffusionConfigProjection.from_kwargs])
@pytest.mark.parametrize("limit", [-1, float("inf"), float("nan"), True, False])
def test_registration_limit_rejects_invalid_values(factory, limit):
    with pytest.raises((ConfigError, ValueError), match="host_registration_limit_gib"):
        factory(host_registration_limit_gib=limit)
