# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sophon-Realtime runtime files that are not Python must ship in the wheel.

pyproject sets include-package-data = false, so every such file needs an explicit package-data pattern; the
build_wheel workflow's installed-wheel check (tools/check_wheel_package_data.py) must also cover the directory.
"""

import fnmatch
from pathlib import Path

import pytest
import tomllib

ROOT = Path(__file__).resolve().parents[4]
PKG = ROOT / "vllm_omni"
SOPHON = PKG / "model_executor/models/sophon_realtime"

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _runtime_files() -> list[str]:
    return sorted(
        p.relative_to(PKG).as_posix()
        for p in SOPHON.rglob("*")
        if p.is_file() and p.suffix not in (".py", ".pyc") and "__pycache__" not in p.parts
    )


def test_warmup_clip_is_bundled_next_to_turn_check():
    from vllm_omni.model_executor.models.sophon_realtime.duplex import turn_check

    assert Path(turn_check.WARMUP_CLIP).is_file()
    assert "model_executor/models/sophon_realtime/duplex/warmup.wav" in _runtime_files()


def test_every_sophon_runtime_file_is_declared_package_data():
    patterns = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["vllm_omni"]
    files = _runtime_files()
    assert files, "expected at least the realtime warm-up clip"
    missing = [f for f in files if not any(fnmatch.fnmatch(f, p) for p in patterns)]
    assert not missing, f"not in [tool.setuptools.package-data]: {missing}"


def test_installed_wheel_check_covers_sophon_runtime_files():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "check_wheel_package_data", ROOT / "tools/check_wheel_package_data.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    expected = {p.as_posix() for p in mod.runtime_data_files(ROOT)}
    for f in _runtime_files():
        assert f"vllm_omni/{f}" in expected, f"{f} is not covered by tools/check_wheel_package_data.py"


def test_missing_warmup_clip_is_logged_not_silent(monkeypatch):
    from vllm_omni.model_executor.models.sophon_realtime.duplex import turn_check

    class _Checker(turn_check.LoopbackTurnChecker):
        def __init__(self):  # no server
            self.base_url = "http://127.0.0.1:1"

        def wait_ready(self):
            return True

        def __call__(self, *a, **k):
            return None

    called, warnings = [], []
    monkeypatch.setattr(turn_check, "WARMUP_CLIP", "/nonexistent/warmup.wav")

    def warm_realtime(*a, **k):
        called.append(1)
        return True

    monkeypatch.setattr(turn_check, "_warm_realtime", warm_realtime)
    monkeypatch.setattr(turn_check.logger, "warning", lambda msg, *a, **k: warnings.append(msg % a))
    turn_check._warm(_Checker())
    assert not called
    assert any("warm-up clip not found" in w for w in warnings)
