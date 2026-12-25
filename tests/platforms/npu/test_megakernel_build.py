# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the optional source build without a device, CANN or CATLASS."""

import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from setuptools import Distribution

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[3]
BUILD = "VLLM_OMNI_BUILD_MEGAKERNELS"
TARGET = "qwen_image_21:bf16"
BF16 = Path("vllm_omni/diffusion/models/qwen_image_21/npu/megakernel/bf16")


@pytest.fixture
def build(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_OMNI_TARGET_DEVICE", "npu")
    monkeypatch.delenv(BUILD, raising=False)
    monkeypatch.delenv("CATLASS_ROOT", raising=False)
    (tmp_path / "tools").mkdir()
    shutil.copy2(ROOT / "tools/build_megakernel.py", tmp_path / "tools")
    shutil.copy2(ROOT / "setup.py", tmp_path)
    return runpy.run_path(str(tmp_path / "setup.py"))


def test_default_install_never_requires_catlass(build, monkeypatch):
    assert build["megakernel_extensions"]() == []
    monkeypatch.setenv("CATLASS_ROOT", "/unused")
    monkeypatch.setenv(BUILD, "  ")
    assert build["megakernel_extensions"]() == []


@pytest.mark.parametrize("target", ["all", "qwen_image_21:int8", "unknown:bf16", f"{TARGET},typo"])
def test_invalid_target_is_rejected_before_compilation(build, monkeypatch, target):
    monkeypatch.setenv(BUILD, target)
    with pytest.raises(ValueError, match="Unknown MegaKernel"):
        build["megakernel_extensions"]()


def test_wrong_platform(build, monkeypatch):
    monkeypatch.setenv(BUILD, TARGET)
    monkeypatch.setenv("VLLM_OMNI_TARGET_DEVICE", "cpu")
    with pytest.raises(ValueError, match="VLLM_OMNI_TARGET_DEVICE=npu"):
        build["megakernel_extensions"]()


def test_build_only_requested_block(build, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(BUILD, f"{TARGET}, {TARGET}")
    extensions = build["megakernel_extensions"]()
    (ext,) = extensions
    cmd = build["BuildMegaKernels"](Distribution({"ext_modules": extensions}))
    cmd.ensure_finalized()
    cmd.build_lib = str(tmp_path / "wheel")

    with pytest.raises(ValueError, match="CATLASS_ROOT"):
        cmd.build_extension(ext)

    root = tmp_path / "CATLASS checkout"
    header = root / "include/catlass/catlass.hpp"
    header.parent.mkdir(parents=True)
    header.touch()
    monkeypatch.setenv("CATLASS_ROOT", str(root))
    monkeypatch.delenv("CMAKE_GENERATOR", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/ninja")
    calls = []

    def cmake(args):
        calls.append(args)
        if args[1] == "--build":
            Path(args[2]).mkdir(parents=True, exist_ok=True)
            (Path(args[2]) / "libqwen21_block.so").write_bytes(b"fixture")

    monkeypatch.setattr(subprocess, "check_call", cmake)
    cmd.build_extension(ext)
    configure, compile_cmd = calls
    assert configure[:4] == ["cmake", "-S", str(tmp_path / BF16), "-B"]
    assert configure[4:7] == [str(tmp_path / "build/megakernel/qwen21_block"), "-G", "Ninja"]
    assert f"-DCATLASS_ROOT={root.resolve()}" in configure
    assert compile_cmd == ["cmake", "--build", configure[4], "--target", "qwen21_block"]
    assert (Path(cmd.build_lib) / BF16 / "libqwen21_block.so").read_bytes() == b"fixture"
    (Path(configure[4]) / "CMakeCache.txt").touch()
    script = str(tmp_path / "tools/build_megakernel.py")
    monkeypatch.setattr(sys, "argv", [script, TARGET])
    runpy.run_path(script, run_name="__main__")
    installed = tmp_path / BF16 / "libqwen21_block.so"
    assert installed.read_bytes() == b"fixture"
    assert calls[2][:5] == configure[:5]
    assert "-G" not in calls[2]
    assert calls[3] == compile_cmd
    with pytest.raises(SystemExit, match="2"):
        monkeypatch.setattr(sys, "argv", [script, "all"])
        runpy.run_path(script, run_name="__main__")
    assert len(calls) == 4
