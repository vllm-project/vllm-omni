# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hardware-free checks for the ``sail`` build target in setup.py."""

import importlib.util
import shutil
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SETUP_PY = Path(__file__).resolve().parents[3] / "setup.py"


@pytest.fixture
def setup_module(monkeypatch):
    pytest.importorskip("setuptools_scm")
    for name in ("VLLM_OMNI_TARGET_DEVICE", "VLLM_OMNI_VERSION_OVERRIDE", "READTHEDOCS"):
        monkeypatch.delenv(name, raising=False)
    # get_vllm_omni_version() exports the computed version. Record the original
    # value (set or unset) so teardown restores it, then start without one.
    monkeypatch.setenv("SETUPTOOLS_SCM_PRETEND_VERSION", "")
    monkeypatch.delenv("SETUPTOOLS_SCM_PRETEND_VERSION")
    spec = importlib.util.spec_from_file_location("_vllm_omni_setup", SETUP_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The ``__main__`` guard keeps setup() from running on import.
    spec.loader.exec_module(module)
    return module


def _which(found: bool):
    return lambda name: "/usr/bin/ppu-smi" if found and name == "ppu-smi" else None


def test_ppu_smi_selects_sail_before_cuda(monkeypatch, setup_module):
    monkeypatch.setattr(shutil, "which", _which(found=True))
    assert setup_module.detect_target_device() == "sail"


def test_without_ppu_smi_sail_is_not_selected(monkeypatch, setup_module):
    monkeypatch.setattr(shutil, "which", _which(found=False))
    assert setup_module.detect_target_device() != "sail"


def test_env_override_selects_sail(monkeypatch, setup_module):
    monkeypatch.setattr(shutil, "which", _which(found=False))
    monkeypatch.setenv("VLLM_OMNI_TARGET_DEVICE", "SAIL")
    assert setup_module.detect_target_device() == "sail"


@pytest.mark.parametrize(
    ("scm_version", "expected"),
    [("0.35.0", "0.35.0+sail"), ("0.35.1.dev3+gabc1234", "0.35.1.dev3+gabc1234.sail")],
)
def test_sail_version_suffix(monkeypatch, setup_module, scm_version, expected):
    written = []

    def fake_get_version(write_to=None):
        if write_to is not None:
            # Do not touch vllm_omni/_version.py from a unit test.
            written.append(write_to)
        return scm_version

    monkeypatch.setenv("VLLM_OMNI_TARGET_DEVICE", "sail")
    monkeypatch.setattr(setup_module, "get_version", fake_get_version)

    assert setup_module.get_vllm_omni_version() == expected
    assert written == ["vllm_omni/_version.py"]


def test_sail_requirements_parse(monkeypatch, setup_module):
    monkeypatch.setenv("VLLM_OMNI_TARGET_DEVICE", "sail")
    requirements = setup_module.get_install_requires()
    common = setup_module.load_requirements(SETUP_PY.parent / "requirements" / "common.txt")

    assert common
    assert set(common) <= set(requirements)
    assert "onnxruntime>=1.23.2" in requirements
