# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import runpy
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SCRIPT = Path(__file__).resolve().parents[2] / "docker/check_npu_vllm.py"
check_planner = runpy.run_path(str(SCRIPT))["check_planner"]


@pytest.mark.parametrize("name", ["get_kv_cache_configs", "plan_kv_cache"])
def test_npu_planner_matches_checkout(tmp_path: Path, name: str):
    omni = tmp_path / "initialization.py"
    omni.write_text(f"from vllm.v1.core.kv_cache_planning import {name} as plan")
    planner = tmp_path / "kv_cache_planning.py"
    planner.write_text(f"def {name}(): pass")
    check_planner(omni, planner, "0.36.0rc1+empty", "0.36.0rc1")
    check_planner(omni, planner, "0.35.0+empty", "0.35")
    with pytest.raises(SystemExit, match="expected vLLM"):
        check_planner(omni, planner, "0.36.0rc0+empty", "0.36.0rc1")


def test_npu_rejects_old_planner_even_without_version_override(tmp_path: Path):
    omni = tmp_path / "initialization.py"
    omni.write_text("from vllm.v1.core.kv_cache_planning import plan_kv_cache")
    planner = tmp_path / "kv_cache_planning.py"
    planner.write_text("def get_kv_cache_configs(): pass")
    with pytest.raises(SystemExit, match="lacks plan_kv_cache"):
        check_planner(omni, planner, "0.35.0+empty", "")
