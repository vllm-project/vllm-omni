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
def test_npu_planner_matches_checkout(tmp_path: Path, name: str) -> None:
    omni = tmp_path / "initialization.py"
    omni.write_text(f"from vllm.v1.core.kv_cache_planning import {name} as plan")
    planner = tmp_path / "kv_cache_planning.py"
    planner.write_text(f"def {name}(): pass")
    check_planner(omni, planner, "0.36.0rc1.dev902+empty", "0.36.0rc1.dev902")
    check_planner(omni, planner, "0.36.0+empty", "0.36.0")
    check_planner(omni, planner, "0.35.0+empty", "0.35")
    with pytest.raises(SystemExit, match="expected vLLM"):
        check_planner(omni, planner, "0.36.0+empty", "0.36.0rc1.dev902")
    with pytest.raises(SystemExit, match="expected vLLM"):
        check_planner(omni, planner, "0.36.0rc0+empty", "0.36.0rc1.dev902")
    with pytest.raises(SystemExit, match="expected vLLM"):
        check_planner(omni, planner, "0.36.0rc1+empty", "0.36.0rc1.dev902")


def test_npu_rejects_old_planner_even_without_version_override(tmp_path: Path) -> None:
    omni = tmp_path / "initialization.py"
    omni.write_text("from vllm.v1.core.kv_cache_planning import plan_kv_cache")
    planner = tmp_path / "kv_cache_planning.py"
    planner.write_text("def get_kv_cache_configs(): pass")
    with pytest.raises(SystemExit, match="lacks plan_kv_cache"):
        check_planner(omni, planner, "0.35.0+empty", "")


def test_npu_installer_and_dockerfiles_expect_v0_37_dev() -> None:
    installer = INSTALL_SCRIPT.read_text()
    assert "commit=f7096899436ed16da368e23166aa175aab414acc\n" in installer
    assert "sha256=3def81515c8a1edbc693fc45801c425cd13fd7ad879a270feecd5806ea957af7\n" in installer
    assert "VLLM_VERSION_OVERRIDE=0.36.0rc1.dev902 " in installer
    for dockerfile in ("docker/Dockerfile.npu", "docker/Dockerfile.npu.ci"):
        content = (ROOT / dockerfile).read_text()
        assert "ARG VLLM_ASCEND_VERSION=v0.36.0\n" in content
        assert "ARG NPU_EXPECTED_VLLM_VERSION=0.36.0rc1.dev902\n" in content


_OLD_EC_SOURCE = (
    "from vllm.distributed.ec_transfer.ec_connector.example_connector import ECExampleConnector\n"
    "def _patched():\n"
    "    from vllm.distributed.ec_transfer.ec_connector.example_connector import ECExampleConnectorMetadata\n"
)
_NEW_EC_SOURCE = (
    "from vllm.distributed.ec_transfer.ec_connector.example.connector import ECExampleConnector\n"
    "def _patched():\n"
    "    from vllm.distributed.ec_transfer.ec_connector.example.connector import ECExampleConnectorMetadata\n"
)
_OLD_MR_SOURCE = (
    "def initialize_kv_cache(self, kv_cache_config):\n"
    "    if not is_profiling:\n"
    "        if self.vllm_config.aux_output_config.enabled:\n"
    "            if self.aux_output_connector is None:\n"
    "                self.aux_output_connector = upstream.get_aux_output_connector(  # type: ignore[call-arg]\n"
    "                    self.model, self.vllm_config\n"
    "                )\n"
    "            self.aux_output_connector.initialize_output_storage(kv_cache_config)\n"
)
_NEW_MR_SOURCE = (
    "def initialize_kv_cache(self, kv_cache_config):\n"
    "    if not is_profiling:\n"
    "        if (connector := upstream.attach_aux_output_connector(self)) is not None:\n"
    "            connector.initialize_output_storage(kv_cache_config)\n"
)


@pytest.mark.parametrize(
    ("initial_ec", "initial_mr"),
    [
        (_OLD_EC_SOURCE, _OLD_MR_SOURCE),
        (_NEW_EC_SOURCE, _NEW_MR_SOURCE),
    ],
)
def test_npu_ascend_compat_patch_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    initial_ec: str,
    initial_mr: str,
) -> None:
    ascend = tmp_path / "vllm_ascend"
    ec_path = ascend / "patch/platform/patch_example_connector.py"
    mr_path = ascend / "patch/worker/patch_model_runner.py"
    ec_path.parent.mkdir(parents=True, exist_ok=True)
    mr_path.parent.mkdir(parents=True, exist_ok=True)
    ec_path.write_text(initial_ec)
    mr_path.write_text(initial_mr)

    spec = ModuleSpec("vllm_ascend", loader=None, origin=str(ascend / "__init__.py"))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: spec if name == "vllm_ascend" else None)

    patch_code = _extract_ascend_patch_script()
    for _ in range(2):
        exec(patch_code, {})
        assert ec_path.read_text() == _NEW_EC_SOURCE
        assert mr_path.read_text() == _NEW_MR_SOURCE


def test_npu_ascend_compat_patch_rejects_unexpected_ec_import(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ascend = tmp_path / "vllm_ascend"
    ec_path = ascend / "patch/platform/patch_example_connector.py"
    mr_path = ascend / "patch/worker/patch_model_runner.py"
    ec_path.parent.mkdir(parents=True, exist_ok=True)
    mr_path.parent.mkdir(parents=True, exist_ok=True)
    ec_path.write_text("from vllm.other import Something\n")
    mr_path.write_text(_NEW_MR_SOURCE)

    spec = ModuleSpec("vllm_ascend", loader=None, origin=str(ascend / "__init__.py"))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: spec if name == "vllm_ascend" else None)

    with pytest.raises(SystemExit, match="Unexpected Ascend EC example connector import"):
        exec(_extract_ascend_patch_script(), {})


def test_npu_ascend_compat_patch_rejects_unexpected_aux_hook(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ascend = tmp_path / "vllm_ascend"
    ec_path = ascend / "patch/platform/patch_example_connector.py"
    mr_path = ascend / "patch/worker/patch_model_runner.py"
    ec_path.parent.mkdir(parents=True, exist_ok=True)
    mr_path.parent.mkdir(parents=True, exist_ok=True)
    ec_path.write_text(_NEW_EC_SOURCE)
    mr_path.write_text("def initialize_kv_cache(self, kv_cache_config):\n    pass\n")

    spec = ModuleSpec("vllm_ascend", loader=None, origin=str(ascend / "__init__.py"))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: spec if name == "vllm_ascend" else None)

    with pytest.raises(SystemExit, match="Unexpected Ascend aux output connector hook"):
        exec(_extract_ascend_patch_script(), {})
