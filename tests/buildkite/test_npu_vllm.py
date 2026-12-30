# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import runpy
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "docker/check_npu_vllm.py"
check_planner = runpy.run_path(str(SCRIPT))["check_planner"]


@pytest.mark.parametrize("name", ["get_kv_cache_configs", "plan_kv_cache"])
def test_npu_planner_matches_checkout(tmp_path: Path, name: str):
    omni = tmp_path / "initialization.py"
    omni.write_text(f"from vllm.v1.core.kv_cache_planning import {name} as plan")
    planner = tmp_path / "kv_cache_planning.py"
    planner.write_text(f"def {name}(): pass")
    check_planner(omni, planner, "0.36.0+empty", "0.36.0")
    check_planner(omni, planner, "0.35.0+empty", "0.35")
    with pytest.raises(SystemExit, match="expected vLLM"):
        check_planner(omni, planner, "0.36.0rc0+empty", "0.36.0")
    with pytest.raises(SystemExit, match="expected vLLM"):
        check_planner(omni, planner, "0.36.0rc1+empty", "0.36.0")


def test_npu_rejects_old_planner_even_without_version_override(tmp_path: Path):
    omni = tmp_path / "initialization.py"
    omni.write_text("from vllm.v1.core.kv_cache_planning import plan_kv_cache")
    planner = tmp_path / "kv_cache_planning.py"
    planner.write_text("def get_kv_cache_configs(): pass")
    with pytest.raises(SystemExit, match="lacks plan_kv_cache"):
        check_planner(omni, planner, "0.35.0+empty", "")


@pytest.mark.parametrize("dockerfile", ["Dockerfile.npu", "Dockerfile.npu.ci"])
def test_npu_base_matches_expected_vllm_version(dockerfile: str):
    lines = (ROOT / "docker" / dockerfile).read_text().splitlines()
    assert "ARG VLLM_ASCEND_VERSION=v0.36.0" in lines
    assert "ARG NPU_EXPECTED_VLLM_VERSION=0.36.0" in lines


def test_ci_dockerfiles_share_minicpmo_5_5_staging_script():
    stage_script = (ROOT / "docker/stage_minicpmo_5_5.sh").read_text()
    cuda = (ROOT / "docker/Dockerfile.ci").read_text()
    npu = (ROOT / "docker/Dockerfile.npu.ci").read_text()
    assert "commit=d3e0270018e5f77054b3de951855007238176cd9" in stage_script
    assert "sha256=ed3a937bbba99e42fc6986a6b85e544be125be0d88d8aa256d9f4a41f6beb41f" in stage_script
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c" in stage_script
    assert "git apply --include='vllm/model_executor/models/minicpm*.py'" in stage_script
    assert "trap 'rm -rf \"$workdir\"' EXIT" in stage_script
    for text in (cuda, npu):
        assert "COPY docker/stage_minicpmo_5_5.sh docker/" in text
        assert "bash docker/stage_minicpmo_5_5.sh /opt/minicpmo-5-5" in text
    assert "minicpmo-utils==2.0.2" in cuda
    npu_commands = "\n".join(line for line in npu.splitlines() if not line.lstrip().startswith("#"))
    assert "minicpmo-utils" not in npu_commands
    build_ci = (ROOT / ".buildkite/cuda/scripts/build-ci-image.sh").read_text()
    assert "docker/stage_minicpmo_5_5.sh" in build_ci
