# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import re
import runpy
from importlib.machinery import ModuleSpec
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "docker/check_npu_vllm.py"
INSTALL_SCRIPT = ROOT / "docker/install_npu_vllm.sh"
check_planner = runpy.run_path(str(SCRIPT))["check_planner"]


def _extract_ascend_patch_script() -> str:
    match = re.search(r"python3 - <<'PY'\n(.*?)\nPY", INSTALL_SCRIPT.read_text(), re.DOTALL)
    assert match is not None, f"Missing inline Ascend patch in {INSTALL_SCRIPT}"
    return match.group(1)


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


def test_npu_installer_and_dockerfiles_expect_v0_36_0():
    installer = INSTALL_SCRIPT.read_text()
    assert "VLLM_VERSION_OVERRIDE=0.36.0 " in installer
    for dockerfile in ("docker/Dockerfile.npu", "docker/Dockerfile.npu.ci"):
        assert "ARG NPU_EXPECTED_VLLM_VERSION=0.36.0\n" in (ROOT / dockerfile).read_text()


@pytest.mark.parametrize(
    "initial_guard",
    [
        'if vllm_version_is("0.36.0rc0"):',
        'if vllm_version_is("0.36.0rc0") or vllm_version_is("0.36.0rc1"):',
        'if vllm_version_is("0.36.0rc0") or vllm_version_is("0.36.0rc1") or vllm_version_is("0.36.0"):',
    ],
)
def test_npu_ascend_version_guard_patch_is_idempotent(monkeypatch, tmp_path: Path, initial_guard: str):
    ascend = tmp_path / "vllm_ascend"
    modules = (
        "core/kv_cache_compat.py",
        "patch/platform/patch_kv_cache_owner_map.py",
        "ops/rotary_embedding.py",
    )
    for rel in modules:
        path = ascend / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{initial_guard}\n    pass\n")

    spec = ModuleSpec("vllm_ascend", loader=None, origin=str(ascend / "__init__.py"))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: spec if name == "vllm_ascend" else None)

    patch_code = _extract_ascend_patch_script()
    expected = 'if vllm_version_is("0.36.0rc0") or vllm_version_is("0.36.0rc1") or vllm_version_is("0.36.0"):'
    for _ in range(2):
        exec(patch_code, {})
        for rel in modules:
            assert (ascend / rel).read_text() == f"{expected}\n    pass\n"


def test_npu_ascend_version_guard_patch_rejects_unexpected_guard(monkeypatch, tmp_path: Path):
    ascend = tmp_path / "vllm_ascend"
    path = ascend / "core/kv_cache_compat.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('if vllm_version_is("0.35.0"):\n    pass\n')

    spec = ModuleSpec("vllm_ascend", loader=None, origin=str(ascend / "__init__.py"))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: spec if name == "vllm_ascend" else None)

    with pytest.raises(SystemExit, match="Unexpected Ascend version guard"):
        exec(_extract_ascend_patch_script(), {})
