# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check that H100 extras leave the installed candidate intact."""

import runpy
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".buildkite/cuda/scripts/install_sparse_extras.py"


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    package = tmp_path / "vllm_omni"
    package.mkdir()
    (package / "__init__.py").write_text("candidate")
    info = tmp_path / "vllm_omni-0.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: vllm-omni\nVersion: 0.0.0\n")
    (info / "RECORD").write_text("vllm_omni/__init__.py,,\nvllm_omni-0.0.0.dist-info/METADATA,,\n")
    monkeypatch.setattr(metadata, "distribution", lambda name: metadata.Distribution.at(info))
    monkeypatch.setattr(metadata, "version", {"torch": "1", "triton": "2", "vllm": "3"}.__getitem__)
    return package


@pytest.mark.parametrize("extras", ["fa4", "fa4,cudnn-bsa"])
def test_rechecks_dependencies_after_install(candidate, monkeypatch, extras):
    def run(cmd, *, check, input=None, text=False):
        assert check
        if cmd[0] == "uv":
            assert cmd[-1] == f"vllm-omni[{extras}]==0.0.0"
            assert text and input.splitlines() == ["torch==1", "triton==2", "vllm==3"]
            (candidate / "__pycache__").mkdir()
            (candidate / "__pycache__/generated.pyc").touch()
            return
        assert cmd == [sys.executable, str(ROOT / "tools/prepare_ci_telemetry.py"), "--check-runtime"]
        assert (candidate / "__pycache__/generated.pyc").exists()
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        runpy.run_path(str(SCRIPT))["install_extras"](extras)


@pytest.mark.parametrize("change", ["overwrite", "add", "remove", "metadata"])
def test_rejects_changed_candidate(candidate, monkeypatch, change):
    def run(cmd, *, check, input, text):
        assert cmd[0] == "uv"
        if change == "overwrite":
            (candidate / "__init__.py").write_text("different")
        elif change == "add":
            (candidate / "unexpected.py").touch()
        elif change == "remove":
            (candidate / "__init__.py").unlink()
        else:
            (candidate.parent / "vllm_omni-0.0.0.dist-info/METADATA").write_text("Version: 0.0.0\n")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises((RuntimeError, FileNotFoundError), match="vllm_omni"):
        runpy.run_path(str(SCRIPT))["install_extras"]("fa4")
