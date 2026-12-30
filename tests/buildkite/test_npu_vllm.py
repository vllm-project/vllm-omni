# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import hashlib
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


def test_minicpmo_5_5_backport_script_verifies_checksums_and_noop(tmp_path: Path, monkeypatch):
    backport = runpy.run_path(str(ROOT / "docker/backport_minicpmo_5_5.py"))["backport_minicpmo_5_5"]
    vllm_root = tmp_path / "vllm"
    models = vllm_root / "model_executor" / "models"
    models.mkdir(parents=True)
    norm_dir = vllm_root / "model_executor" / "layers" / "fusion"
    norm_dir.mkdir(parents=True)
    (norm_dir / "mm_input_norm.py").write_text("def build_mm_input_norm(cfg, layout='pcl'):\n    return None\n")
    mm_dir = vllm_root / "multimodal"
    mm_dir.mkdir(parents=True)
    (mm_dir / "inputs.py").write_text(
        "class MultiModalFieldConfig:\n    @staticmethod\n    def batched(modality, *, keep_on_cpu=False):\n        pass\n"
    )

    payloads = {
        "minicpmo.py": b"class MiniCPMO:\n    pass\n",
        "minicpmo5_5.py": (
            b"class MiniCPMO5_5:\n    pass\n"
            b"class MiniCPMO5_5ProcessingInfo:\n    pass\n"
            b"class MiniCPMO5_5MultiModalProcessor:\n    pass\n"
        ),
        "minicpmv4_6.py": b"class MiniCPMV4_6:\n    pass\n",
        "minicpmv4_7.py": b"class MiniCPMV4_7:\n    pass\n",
    }
    monkeypatch.setitem(
        backport.__globals__,
        "PINNED_FILES",
        {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()},
    )
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        backport(vllm_root, fetch=lambda _url: b"corrupted")
    assert not (models / "minicpmo5_5.py").exists()

    fetched: list[str] = []

    def fake_fetch(url: str) -> bytes:
        fetched.append(url)
        return payloads[url.rsplit("/", 1)[-1]]

    assert backport(vllm_root, fetch=fake_fetch) is True
    assert len(fetched) == len(payloads)
    assert (models / "minicpmo5_5.py").read_bytes() == payloads["minicpmo5_5.py"]

    assert backport(vllm_root, fetch=lambda _url: (_ for _ in ()).throw(AssertionError("should not fetch"))) is False

    (norm_dir / "mm_input_norm.py").write_text("def other():\n    pass\n")
    with pytest.raises(SystemExit, match="build_mm_input_norm"):
        backport(vllm_root, fetch=fake_fetch)
