# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the optional source build without a device, CANN or CATLASS."""

import runpy
import subprocess
from pathlib import Path

import pytest
from setuptools import Distribution

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[3]
BUILD = "VLLM_OMNI_BUILD_MEGAKERNELS"
TARGET = "qwen_image_21:bf16"
BF16 = Path("vllm_omni/diffusion/models/qwen_image_21/npu/megakernel/bf16")


@pytest.fixture
def build(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_TARGET_DEVICE", "npu")
    monkeypatch.delenv(BUILD, raising=False)
    monkeypatch.delenv("CATLASS_ROOT", raising=False)
    return runpy.run_path(str(ROOT / "setup.py"))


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
    calls = []

    def cmake(args):
        calls.append(args)
        if args[1] == "--build":
            (Path(args[2]) / "libqwen21_block.so").write_bytes(b"fixture")

    monkeypatch.setattr(subprocess, "check_call", cmake)
    cmd.build_extension(ext)
    configure, compile_cmd = calls
    assert configure[:4] == ["cmake", "-S", str(ROOT / BF16), "-B"]
    assert f"-DCATLASS_ROOT={root.resolve()}" in configure
    assert compile_cmd == ["cmake", "--build", configure[4], "--target", "qwen21_block"]
    assert (Path(cmd.build_lib) / BF16 / "libqwen21_block.so").read_bytes() == b"fixture"
