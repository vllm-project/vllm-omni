# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.errors import ConfigError

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_invalid_environment_reports_p31(monkeypatch):
    monkeypatch.setenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE", "perhaps")
    with pytest.raises(ConfigError, match="is not a boolean"):
        OmniDiffusionConfig(weight_backend="unified")


@pytest.mark.parametrize(
    "value,expected",
    [("1", True), ("true", True), ("on", True), ("0", False), ("false", False), ("no", False), ("off", False)],
)
def test_boolean_environment_spellings(monkeypatch, value, expected):
    monkeypatch.setenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE", value)
    assert OmniDiffusionConfig(weight_backend="unified").enable_prompt_embed_cache is expected


@pytest.mark.parametrize("value", ["", "0", "-1", "1.5", "invalid"])
def test_invalid_size_reports_p31(monkeypatch, value):
    monkeypatch.setenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE", value)
    with pytest.raises(ConfigError, match="must be a positive integer"):
        OmniDiffusionConfig(weight_backend="unified")


def test_legacy_retains_invalid_environment_handling(monkeypatch):
    from vllm_omni.diffusion.cache.prompt_embed_cache import resolve_prompt_embed_cache_config

    monkeypatch.setenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE", "invalid")
    monkeypatch.setenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE", "invalid")
    config = OmniDiffusionConfig(enable_prompt_embed_cache=True, prompt_embed_cache_size=19)
    assert resolve_prompt_embed_cache_config(
        enable=config.enable_prompt_embed_cache, max_size=config.prompt_embed_cache_size
    ) == (True, 19)


@pytest.mark.parametrize("pin", [True, False])
def test_unified_runner_and_execution_use_folded_fields(monkeypatch, pin):
    from tests.diffusion.weight_management.fakes import FakeMemoryPools, FakeRuntimeFactory
    from tests.diffusion.weight_management.test_worker_dispatch import _make_runner
    from vllm_omni.diffusion.weight_management.startup import execution_offload_facts
    from vllm_omni.diffusion.worker import diffusion_model_runner as module

    monkeypatch.setenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE", " YES ")
    monkeypatch.setenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE", "13")
    config = OmniDiffusionConfig(
        weight_backend="unified", diffusion_offload="module", enable_prompt_embed_cache=False, pin_cpu_memory=pin
    )
    assert config.enable_prompt_embed_cache and config.prompt_embed_cache_size == 13
    monkeypatch.setenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE", "false")
    monkeypatch.setenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE", "99")
    runner = _make_runner(config)
    from tests.diffusion.weight_management.fakes import install_runtime

    factory = FakeRuntimeFactory()
    install_runtime(monkeypatch, factory)
    monkeypatch.setattr(module.current_omni_platform, "init_diffusion_model_runner_runtime", lambda **kw: None)
    monkeypatch.setattr(module.current_omni_platform, "supports_torch_inductor", lambda: False)
    seen = []
    monkeypatch.setattr(runner, "_install_runtime_services", lambda enable, size: seen.append((enable, size)))
    monkeypatch.setattr(
        module, "resolve_prompt_embed_cache_config", lambda **kw: pytest.fail("worker read environment")
    )
    try:
        runner.load_model(memory_pools=FakeMemoryPools())
        assert seen == [(True, 13)]
        assert factory.offloader is not None
        policy = factory.offloader.ctx.policy
        assert policy.host.pin_cpu_memory is pin
        assert policy.host.registration_limit_bytes == 0
        assert {selector.key for selector in policy.selectors} == {"dit", "image_encoder", "text_encoder"}
        assert execution_offload_facts(config).whole_component_offload
    finally:
        runner.close_weight_runtime()
