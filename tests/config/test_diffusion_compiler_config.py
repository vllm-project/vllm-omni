# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from vllm_omni.config.stage_config import (
    StageConfig,
    StageType,
    _apply_platform_overrides,
    load_deploy_config,
)
from vllm_omni.diffusion.compile import parse_diffusion_compile_config, resolve_diffusion_additional_config
from vllm_omni.entrypoints.utils import parse_stage_overrides

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _nested_config(*, backend: str, aot: bool = False, enabled: bool = False) -> dict[str, Any]:
    return {
        "diffusion": {
            "compilation": {"backend": backend, "aot": aot},
            "offload": {"enabled": enabled, "resident_ratio": 0.2},
        }
    }


def test_deploy_yaml_base_config_and_platform_overlay_reach_typed_adapter(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        "stages:\n"
        "  - stage_id: 0\n"
        "    engine_extras:\n"
        "      additional_config:\n"
        "        diffusion:\n"
        "          compilation:\n"
        "            backend: torch\n"
        "            aot: false\n"
        "          offload:\n"
        "            enabled: false\n"
        "            resident_ratio: 0.2\n"
        "platforms:\n"
        "  cuda:\n"
        "    stages:\n"
        "      - stage_id: 0\n"
        "        engine_extras:\n"
        "          additional_config:\n"
        "            diffusion:\n"
        "              compilation:\n"
        "                backend: magi\n",
        encoding="utf-8",
    )
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(
        f"base_config: {base.name}\n"
        "stages:\n"
        "  - stage_id: 0\n"
        "    engine_extras:\n"
        "      additional_config:\n"
        "        diffusion:\n"
        "          offload:\n"
        "            enabled: true\n",
        encoding="utf-8",
    )

    deploy = _apply_platform_overrides(load_deploy_config(overlay), platform="cuda")
    additional_config = deploy.stages[0].engine_extras["additional_config"]
    parsed = parse_diffusion_compile_config(additional_config)

    assert parsed.compilation is not None
    assert parsed.compilation.backend == "magi"
    assert parsed.compilation.aot is False
    assert parsed.offload is not None
    assert parsed.offload.enabled is True
    assert parsed.offload.resident_ratio == 0.2


def test_stage_overrides_have_cli_precedence_for_nested_compiler_config() -> None:
    stage = StageConfig(
        stage_id=0,
        model_stage="diffusion",
        stage_type=StageType.DIFFUSION,
        final_output=True,
        yaml_engine_args={"additional_config": _nested_config(backend="torch")},
    )
    stage.runtime_overrides = parse_stage_overrides(
        '{"0": {"additional_config": {"diffusion": {"compilation": {"backend": "magi", "aot": true}}}}}'
    )["0"]

    resolved = stage.to_omegaconf()
    parsed = parse_diffusion_compile_config(resolved["engine_args"]["additional_config"])

    assert parsed.compilation is not None
    assert parsed.compilation.backend == "magi"
    assert parsed.compilation.aot is True
    assert parsed.offload is not None
    assert parsed.offload.enabled is False


def test_shared_stage_boundary_preserves_model_specific_diffusion_extensions() -> None:
    stage = StageConfig(
        stage_id=0,
        model_stage="diffusion",
        stage_type=StageType.DIFFUSION,
        final_output=True,
        yaml_engine_args={"additional_config": {"diffusion": {"model_specific": {"backend": "magi"}}}},
    )

    resolved = stage.to_omegaconf()

    assert resolved.engine_args.additional_config.diffusion.model_specific.backend == "magi"


def test_compiler_parser_remains_strict_by_default() -> None:
    with pytest.raises(ValueError, match="additional_config.diffusion.unexpected_option"):
        parse_diffusion_compile_config({"diffusion": {"unexpected_option": {"backend": "magi"}}})


def test_resolve_diffusion_additional_config_accepts_stage_engine_extras() -> None:
    nested = _nested_config(backend="magi", aot=True)
    source = {"stage": {"engine_extras": {"additional_config": nested}}}

    assert resolve_diffusion_additional_config(source) == nested


def test_resolve_diffusion_additional_config_prefers_projected_runtime_value() -> None:
    projected = _nested_config(backend="torch")
    stale_stage = _nested_config(backend="magi")
    source = {
        "additional_config": projected,
        "stage": {"engine_extras": {"additional_config": stale_stage}},
    }

    assert resolve_diffusion_additional_config(source) == projected
