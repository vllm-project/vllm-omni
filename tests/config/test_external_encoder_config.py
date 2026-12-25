# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for first-class YAML external_encoder (E-PD) deployment configuration."""

from __future__ import annotations

import pytest
import yaml
from transformers import Qwen3OmniMoeConfig

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.external_encoder import (
    ExternalEncoderConfig,
    merge_external_encoder_dicts,
    parse_external_encoder_config,
)
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, resolve_pipeline_config
from vllm_omni.config.stage_config import (
    _apply_platform_overrides,
    load_deploy_config,
    merge_pipeline_deploy,
)
from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _pipeline_for(pipeline_key: str):
    if pipeline_key == "qwen3_omni_moe":
        pipeline = resolve_pipeline_config("qwen3_omni_moe", Qwen3OmniMoeConfig(enable_audio_output=True))
        assert pipeline is not None
        return pipeline
    return OMNI_PIPELINES[pipeline_key]


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("bad", "mapping or null"),
        ({"unknown": 1}, "Unsupported external_encoder"),
        ({"enabled": "true"}, "enabled must be a boolean"),
        ({"enabled": True, "config": "bad"}, "config must be an object"),
        ({"enabled": False, "config": {"gpu_memory_utilization": 2.0}}, "gpu_memory_utilization"),
        ({"enabled": True, "endpoints": []}, "distinct absolute"),
        ({"enabled": True, "endpoints": ["relative.sock"]}, "distinct absolute"),
        ({"enabled": True, "endpoints": ["/tmp/e.sock", "/tmp/e.sock"]}, "distinct absolute"),
        ({"enabled": True, "config": {}, "endpoints": ["/tmp/e.sock"]}, "both config and endpoints"),
        ({"enabled": False, "config": {}, "endpoints": ["/tmp/e.sock"]}, "both config and endpoints"),
        ({"enabled": True, "prefetch": "yes"}, "prefetch must be a boolean"),
        ({"enabled": True, "prefetch_batch_tokens": 0}, "prefetch_batch_tokens"),
        ({"enabled": True, "prefetch_batch_tokens": True}, "prefetch_batch_tokens"),
        ({"enabled": True, "rpc_timeout_s": 0}, "rpc_timeout_s"),
        ({"enabled": True, "rpc_timeout_s": float("nan")}, "rpc_timeout_s"),
        ({"enabled": True, "defer_seconds": -0.1}, "defer_seconds"),
    ],
)
def test_external_encoder_config_validation_rejects_invalid_values(raw, match) -> None:
    with pytest.raises(ValueError, match=match):
        parse_external_encoder_config(raw)


def test_merge_external_encoder_dicts_switches_modes_and_merges_config() -> None:
    base = {
        "enabled": False,
        "config": {"max_num_seqs": 1, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.15},
        "rpc_timeout_s": 10.0,
    }
    assert merge_external_encoder_dicts(base, {"enabled": True}) == {
        **base,
        "enabled": True,
    }
    assert merge_external_encoder_dicts(base, {"enabled": True, "config": {"gpu_memory_utilization": 0.25}}) == {
        "enabled": True,
        "config": {"max_num_seqs": 1, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.25},
        "rpc_timeout_s": 10.0,
    }
    assert merge_external_encoder_dicts(base, {"enabled": True, "config": {}}) == {
        "enabled": True,
        "config": {},
        "rpc_timeout_s": 10.0,
    }
    switched = merge_external_encoder_dicts(base, {"enabled": True, "endpoints": ["/tmp/e.sock"]})
    assert switched == {"enabled": True, "endpoints": ["/tmp/e.sock"], "rpc_timeout_s": 10.0}
    assert merge_external_encoder_dicts(switched, {"config": {"max_num_seqs": 2}}) == {
        "enabled": True,
        "config": {"max_num_seqs": 2},
        "rpc_timeout_s": 10.0,
    }
    assert merge_external_encoder_dicts(base, None) is None


@pytest.mark.parametrize(
    ("deploy_name", "pipeline_key", "expected_config", "expected_extra"),
    [
        (
            "minicpmo_4_5.yaml",
            "minicpmo_4_5",
            {"max_num_seqs": 1, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.15},
            {"duplex_encoder_rpc_timeout_s": 10.0},
        ),
        (
            "qwen3_omni_moe.yaml",
            "qwen3_omni_moe",
            {"gpu_memory_utilization": 0.08},
            {
                "duplex_encoder_prefetch": True,
                "duplex_encoder_prefetch_batch_tokens": 3584,
                "duplex_encoder_defer_seconds": 0.08,
                "duplex_encoder_rpc_timeout_s": 10.0,
            },
        ),
        (
            "qwen3_omni_duplex.yaml",
            "qwen3_omni_moe",
            {"gpu_memory_utilization": 0.08},
            {
                "duplex_encoder_prefetch": True,
                "duplex_encoder_prefetch_batch_tokens": 3584,
                "duplex_encoder_defer_seconds": 0.08,
                "duplex_encoder_rpc_timeout_s": 10.0,
            },
        ),
    ],
)
def test_packaged_yamls_disable_external_encoder_by_default_and_toggle_via_overlay(
    tmp_path, monkeypatch, deploy_name, pipeline_key, expected_config, expected_extra
) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    base_path = get_deploy_config_path(deploy_name)
    deploy = load_deploy_config(base_path)
    stage0 = next(s for s in deploy.stages if s.stage_id == 0)
    assert isinstance(stage0.external_encoder, ExternalEncoderConfig)
    assert stage0.external_encoder.enabled is False
    assert stage0.external_encoder.config == expected_config

    pipeline = _pipeline_for(pipeline_key)
    default_typed = VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=str(base_path))
    default_additional = default_typed.stage_by_id(0).runtime_config.additional_config or {}
    for key in (
        "duplex_encoder_config",
        "duplex_encoder_endpoints",
        "duplex_encoder_rpc_timeout_s",
        "duplex_encoder_prefetch",
        "duplex_encoder_prefetch_batch_tokens",
        "duplex_encoder_defer_seconds",
    ):
        assert key not in default_additional

    # Flipping enabled: true in a child YAML activates the preset config.
    overlay = tmp_path / f"enable_{deploy_name}"
    overlay.write_text(
        yaml.safe_dump(
            {
                "base_config": str(base_path),
                "stages": [{"stage_id": 0, "external_encoder": {"enabled": True}}],
            }
        ),
        encoding="utf-8",
    )
    enabled_typed = VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=str(overlay))
    enabled_legacy = merge_pipeline_deploy(pipeline, load_deploy_config(overlay))
    typed_additional = enabled_typed.stage_by_id(0).runtime_config.additional_config or {}
    legacy_additional = enabled_legacy[0].yaml_engine_args.get("additional_config") or {}
    assert typed_additional == legacy_additional
    assert typed_additional["duplex_encoder_config"] == expected_config
    for key, value in expected_extra.items():
        assert typed_additional[key] == value
    assert "duplex_encoder_endpoints" not in typed_additional

    # Enabling via platforms.cuda.stages overlay also preserves preset defaults.
    plat_overlay = tmp_path / f"plat_enable_{deploy_name}"
    plat_overlay.write_text(
        yaml.safe_dump(
            {
                "base_config": str(base_path),
                "platforms": {"cuda": {"stages": [{"stage_id": 0, "external_encoder": {"enabled": True}}]}},
            }
        ),
        encoding="utf-8",
    )
    plat_typed = VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=str(plat_overlay))
    assert plat_typed.stage_by_id(0).runtime_config.additional_config == typed_additional


def test_external_encoder_stage_overrides_parity_between_typed_and_legacy(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    pipeline = _pipeline_for("qwen3_omni_moe")
    base_path = get_deploy_config_path("qwen3_omni_duplex.yaml")

    # 1. Enable managed preset via CLI stage override.
    cli_managed = {"stage_0_external_encoder": {"enabled": True, "rpc_timeout_s": 25.0}}
    typed = VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=str(base_path), cli_overrides=cli_managed)
    legacy_stages = merge_pipeline_deploy(pipeline, load_deploy_config(base_path))
    legacy_stages[0].runtime_overrides = {"external_encoder": {"enabled": True, "rpc_timeout_s": 25.0}}
    legacy_cfg = legacy_stages[0].to_omegaconf()

    expected = {
        "duplex_encoder_config": {"gpu_memory_utilization": 0.08},
        "duplex_encoder_prefetch": True,
        "duplex_encoder_prefetch_batch_tokens": 3584,
        "duplex_encoder_defer_seconds": 0.08,
        "duplex_encoder_rpc_timeout_s": 25.0,
    }
    assert typed.stage_by_id(0).runtime_config.additional_config == expected
    assert dict(legacy_cfg.engine_args.additional_config) == expected
    assert "external_encoder" not in build_engine_args_dict_from_omni_stage_config(
        typed.stage_by_id(0), "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    )
    assert "external_encoder" not in dict(legacy_cfg.engine_args)

    # 2. Switch to external endpoints via CLI stage override (auto-clears inherited config).
    cli_endpoints = {
        "stage_0_external_encoder": {
            "enabled": True,
            "endpoints": ["/tmp/qwen3-e/0.sock"],
            "prefetch": False,
        }
    }
    typed_ep = VllmOmniConfig.from_pipeline_config(
        pipeline, deploy_config_path=str(base_path), cli_overrides=cli_endpoints
    )
    legacy_stages_ep = merge_pipeline_deploy(pipeline, load_deploy_config(base_path))
    legacy_stages_ep[0].runtime_overrides = {
        "external_encoder": {"enabled": True, "endpoints": ["/tmp/qwen3-e/0.sock"], "prefetch": False}
    }
    legacy_ep_cfg = legacy_stages_ep[0].to_omegaconf()

    expected_ep = {
        "duplex_encoder_endpoints": ["/tmp/qwen3-e/0.sock"],
        "duplex_encoder_prefetch": False,
        "duplex_encoder_prefetch_batch_tokens": 3584,
        "duplex_encoder_defer_seconds": 0.08,
        "duplex_encoder_rpc_timeout_s": 10.0,
    }
    assert typed_ep.stage_by_id(0).runtime_config.additional_config == expected_ep
    assert dict(legacy_ep_cfg.engine_args.additional_config) == expected_ep

    # 3. Disable an enabled YAML via CLI external_encoder.enabled=false and via legacy null.
    enabled_yaml = tmp_path / "enabled_qwen3.yaml"
    enabled_yaml.write_text(
        yaml.safe_dump(
            {
                "base_config": str(base_path),
                "stages": [{"stage_id": 0, "external_encoder": {"enabled": True}}],
            }
        ),
        encoding="utf-8",
    )
    disabled_typed = VllmOmniConfig.from_pipeline_config(
        pipeline,
        deploy_config_path=str(enabled_yaml),
        cli_overrides={"stage_0_external_encoder": {"enabled": False}},
    )
    disabled_legacy = merge_pipeline_deploy(pipeline, load_deploy_config(enabled_yaml))
    disabled_legacy[0].runtime_overrides = {"external_encoder": {"enabled": False}}
    disabled_legacy_cfg = disabled_legacy[0].to_omegaconf()
    assert disabled_typed.stage_by_id(0).runtime_config.additional_config is None
    assert "additional_config" not in dict(disabled_legacy_cfg.engine_args)

    # Legacy opt-out via duplex_encoder_config: null on an enabled YAML.
    legacy_null_typed = VllmOmniConfig.from_pipeline_config(
        pipeline,
        deploy_config_path=str(enabled_yaml),
        cli_overrides={"stage_0_additional_config": {"duplex_encoder_config": None}},
    )
    legacy_null_stages = merge_pipeline_deploy(pipeline, load_deploy_config(enabled_yaml))
    legacy_null_stages[0].runtime_overrides = {"additional_config": {"duplex_encoder_config": None}}
    legacy_null_cfg = legacy_null_stages[0].to_omegaconf()
    assert legacy_null_typed.stage_by_id(0).runtime_config.additional_config["duplex_encoder_config"] is None
    assert dict(legacy_null_cfg.engine_args.additional_config)["duplex_encoder_config"] is None

    # Legacy endpoints override on an enabled managed YAML must not emit conflicting config.
    legacy_ep_typed = VllmOmniConfig.from_pipeline_config(
        pipeline,
        deploy_config_path=str(enabled_yaml),
        cli_overrides={"stage_0_additional_config": {"duplex_encoder_endpoints": ["/tmp/e.sock"]}},
    )
    legacy_ep_stages = merge_pipeline_deploy(pipeline, load_deploy_config(enabled_yaml))
    legacy_ep_stages[0].runtime_overrides = {"additional_config": {"duplex_encoder_endpoints": ["/tmp/e.sock"]}}
    legacy_ep_only = dict(legacy_ep_stages[0].to_omegaconf().engine_args.additional_config)
    assert legacy_ep_typed.stage_by_id(0).runtime_config.additional_config == legacy_ep_only
    assert legacy_ep_only["duplex_encoder_endpoints"] == ["/tmp/e.sock"]
    assert "duplex_encoder_config" not in legacy_ep_only


def test_minicpmo_yaml_toggle_for_all_three_epd_switches(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    base_path = get_deploy_config_path("minicpmo_4_5.yaml")
    overlay = tmp_path / "minicpmo_epd_on.yaml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "base_config": str(base_path),
                "stages": [
                    {
                        "stage_id": 0,
                        "external_encoder": {"enabled": True},
                        "additional_config": {
                            "minicpmo_duplex_early_cpu_preprocessing": True,
                            "minicpmo_duplex_split_prefill_decode": True,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    config = VllmOmniConfig.from_pipeline_config(OMNI_PIPELINES["minicpmo_4_5"], deploy_config_path=str(overlay))
    settings = config.stage_by_id(0).runtime_config.additional_config
    assert settings == {
        "ar_default_generation_min_batch_size": 4,
        "generation_max_wait_ms": 8,
        "generation_always_wait_target_batch": True,
        "minicpmo_duplex_early_cpu_preprocessing": True,
        "minicpmo_duplex_split_prefill_decode": True,
        "duplex_encoder_config": {"max_num_seqs": 1, "max_num_batched_tokens": 16384, "gpu_memory_utilization": 0.15},
        "duplex_encoder_rpc_timeout_s": 10.0,
    }


def test_external_encoder_enabled_rejected_on_diffusion_stage(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    pipeline = OMNI_PIPELINES["bagel"]
    diff_stage_id = next(s.stage_id for s in pipeline.stages if s.execution_type.value == "diffusion")
    deploy_yaml = tmp_path / "bad_diffusion.yaml"
    deploy_yaml.write_text(
        yaml.safe_dump({"stages": [{"stage_id": diff_stage_id, "external_encoder": {"enabled": True}}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="only supported on LLM stages"):
        VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=str(deploy_yaml))
    with pytest.raises(ValueError, match="only supported on LLM stages"):
        merge_pipeline_deploy(pipeline, load_deploy_config(deploy_yaml))


def test_platform_null_clears_inherited_external_encoder(tmp_path) -> None:
    base_path = get_deploy_config_path("minicpmo_4_5.yaml")
    overlay = tmp_path / "clear_ext.yaml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "base_config": str(base_path),
                "platforms": {"cuda": {"stages": [{"stage_id": 0, "external_encoder": None}]}},
            }
        ),
        encoding="utf-8",
    )
    resolved = _apply_platform_overrides(load_deploy_config(overlay), platform="cuda")
    stage0 = next(s for s in resolved.stages if s.stage_id == 0)
    assert stage0.external_encoder is None
