# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.errors import ConfigError

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_custom_policy_with_registration_limit_constructs():
    config = OmniDiffusionConfig(
        weight_backend="unified",
        diffusion_offload_policy={"components": {"dit": {"mode": "layer"}}},
        host_registration_limit_gib="0.5",
    )
    from vllm_omni.diffusion.weight_management.policy import cached_policy

    assert cached_policy(config).host.registration_limit_bytes == 536870912


def test_full_compilation_rejects_unified_offload():
    with pytest.raises(ConfigError, match="incompatible with diffusion offload"):
        OmniDiffusionConfig(weight_backend="unified", diffusion_offload="module", diffusion_compile_granularity="full")


@pytest.mark.parametrize(
    "options,what,fix",
    [
        (
            {"enable_cpu_offload": True, "diffusion_offload": "layerwise"},
            "conflicts with --diffusion-offload",
            "remove the legacy",
        ),
        (
            {"dlo_host_registration_limit_gib": 1},
            "--dlo-host-registration-limit-gib is not used",
            "--diffusion-host-registration-limit-gib 1",
        ),
        (
            {
                "pin_cpu_memory": False,
                "diffusion_offload_config": {"mode": "module", "components": ["dit"], "pin_memory": True},
            },
            "pin_memory=true conflicts",
            "remove pin_memory",
        ),
        ({"host_weight_runtime_mode": "required"}, "Host Weight Runtime options", "remove --host-weight-runtime-mode"),
        ({"host_weight_runtime_root": ""}, "Host Weight Runtime options", "remove --host-weight-runtime-mode"),
        (
            {"cache_config": {"minimax_h3_adaln_offload": True}},
            "minimax_h3_adaln_offload=true is replaced",
            '"units": "adaln"',
        ),
        ({"host_registration_limit_gib": True}, "must be a finite number >= 0", None),
        ({"host_registration_limit_gib": "nan"}, "must be a finite number >= 0", None),
        ({"host_registration_limit_gib": 1e-10, "diffusion_offload": "module"}, "at least one byte", None),
        ({"host_registration_limit_gib": 1}, "requires an offload policy and pin_cpu_memory=true", None),
        (
            {"host_registration_limit_gib": 1, "pin_cpu_memory": False, "diffusion_offload": "module"},
            "requires an offload policy and pin_cpu_memory=true",
            None,
        ),
        (
            {"enable_cpu_offload": True, "diffusion_offload_config": {"mode": "layer", "components": ["dit"]}},
            "cannot be combined with legacy enable_*_offload flags",
            None,
        ),
        (
            {"diffusion_offload_config": {"mode": "layer", "components": ["dit"]}, "dlo_use_allgather": False},
            "cannot be combined with legacy DLO option(s): dlo_use_allgather",
            None,
        ),
        (
            {"enable_distributed_layerwise_offload": True, "dlo_resident_layers": 2},
            "requires the DiT DLO transfer to be rank-local",
            None,
        ),
    ],
)
def test_parsing_diagnostics(options, what, fix):
    with pytest.raises(ConfigError) as error:
        OmniDiffusionConfig(weight_backend="unified", stage_id=7, **options)
    assert what in error.value.what
    if fix is not None:
        assert fix in error.value.fix
    assert error.value.stage_id == 7
    assert error.value.rank is None and error.value.world_size is None


@pytest.mark.parametrize("factory_name", ["terminal", "projection"])
@pytest.mark.parametrize("options", [{"dlo_host_registration_limit_gib": 1}, {"host_weight_runtime_mode": "required"}])
def test_migration_guidance_precedes_old_host_validation(factory_name, options):
    from vllm_omni.config.omni_config import _DiffusionConfigProjection

    factory = OmniDiffusionConfig if factory_name == "terminal" else _DiffusionConfigProjection.from_kwargs
    with pytest.raises(ConfigError) as error:
        factory(weight_backend="unified", **options)
    assert "not used" in error.value.what


@pytest.mark.parametrize("backend", [None, "legacy", "unified"])
@pytest.mark.parametrize(
    "value,legacy_error,message",
    [
        (
            {"mode": "module", "components": "dit"},
            TypeError,
            "diffusion_offload_config.components must be a non-empty list of component names",
        ),
        (["dit"], TypeError, "diffusion_offload_config must be a mapping, got list"),
        (
            {"mode": "module", "components": ["dit"], "pin_memory": "yes"},
            TypeError,
            "diffusion_offload_config.pin_memory must be a bool",
        ),
        ({"mode": "module", "components": []}, ValueError, "offload components must not be empty"),
    ],
)
def test_projection_legacy_schema_error_contract(backend, value, legacy_error, message):
    from vllm_omni.config.omni_config import _DiffusionConfigProjection

    expected = ConfigError if backend == "unified" else legacy_error
    with pytest.raises(expected) as error:
        _DiffusionConfigProjection.from_kwargs(weight_backend=backend, diffusion_offload_config=value, stage_id=7)
    assert type(error.value) is expected
    if backend == "unified":
        assert error.value.what == message
        assert error.value.stage_id == 7
        assert error.value.rank is None and error.value.world_size is None
    else:
        assert str(error.value) == message


@pytest.mark.parametrize("backend", ["tea_cache", "sea_cache", "cache_dit", "mag_cache", "step_cache"])
@pytest.mark.parametrize("dimension", ["data_parallel_size", "cfg_parallel_size", "ulysses_degree"])
def test_allgather_cache_checks_use_resolved_topology(backend, dimension):
    options = dict(
        weight_backend="unified",
        diffusion_offload="distributed-layerwise",
        cache_backend=backend,
        parallel_config={dimension: 2},
        num_gpus=2,
    )
    if dimension == "ulysses_degree" and backend in {"tea_cache", "sea_cache"}:
        assert OmniDiffusionConfig(**options).parallel_config.sequence_parallel_size == 2
    else:
        with pytest.raises(ConfigError) as error:
            OmniDiffusionConfig(**options)
        assert "weight_transfer='allgather'" in error.value.what
        assert error.value.fix.startswith(
            "set --cache-backend none" if dimension != "ulysses_degree" else "use weight_transfer"
        )


@pytest.mark.parametrize("enable_cache", [False, True])
def test_prompt_cache_role_allgather_check(enable_cache):
    options = dict(
        weight_backend="unified",
        enable_prompt_embed_cache=enable_cache,
        diffusion_offload_policy={"components": {"text_encoder": {"mode": "layer", "weight_transfer": "allgather"}}},
        parallel_config={"data_parallel_size": 2},
        num_gpus=2,
    )
    if enable_cache:
        with pytest.raises(ConfigError, match="rank-local cache hits would skip different encoder collectives"):
            OmniDiffusionConfig(**options)
    else:
        assert OmniDiffusionConfig(**options).parallel_config.data_parallel_size == 2


@pytest.mark.parametrize("quant", ["fp8", {"method": "fp8"}])
def test_pre_sharded_rejects_explicit_quantization(quant):
    with pytest.raises(ConfigError, match="does not support quantization \\(fp8\\)"):
        OmniDiffusionConfig(
            weight_backend="unified", hsdp_weight_load_strategy="pre_sharded", quantization_config=quant
        )


def test_pre_sharded_rejects_startup_lora():
    with pytest.raises(ConfigError, match="does not support LoRA \\(lora_path\\)"):
        OmniDiffusionConfig(weight_backend="unified", hsdp_weight_load_strategy="pre_sharded", lora_path="adapter")


def test_late_enrichment_rechecks_auto_quantization(tmp_path):
    import json

    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "MiniMaxH3Pipeline"}))
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text(json.dumps({"quantization_config": {"method": "fp8"}}))
    config = OmniDiffusionConfig(model=str(tmp_path), weight_backend="unified", hsdp_weight_load_strategy="pre_sharded")
    assert config.quantization_config is None
    with pytest.raises(ConfigError, match="does not support quantization \\(fp8\\)"):
        config.enrich_config()


@pytest.mark.parametrize("pin", [True, False])
def test_old_false_pinning_applies_to_new_equal_policy(pin, caplog):
    from vllm_omni.diffusion.weight_management.policy import startup_policy

    config = OmniDiffusionConfig(
        weight_backend="unified",
        pin_cpu_memory=pin,
        diffusion_offload_policy={"components": {"dit": {"mode": "module"}}},
        diffusion_offload_config={"mode": "module", "components": ["dit"], "pin_memory": False},
    )
    resolved = startup_policy(config, log=True)
    assert resolved.host.pin_cpu_memory is False
    assert resolved.origin.kind == "custom"
    assert caplog.text.count("duplicate the offload policy") == 1


@pytest.mark.parametrize("document", [None, {"components": {"dit": None}}])
def test_full_compilation_accepts_no_policy(document):
    config = OmniDiffusionConfig(
        weight_backend="unified", diffusion_offload_policy=document, diffusion_compile_granularity="full"
    )
    assert config.diffusion_compile_granularity == "full"
