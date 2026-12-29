# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the optional source build without a device, CANN or CATLASS."""

import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from setuptools import Distribution

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[3]
BUILD = "VLLM_OMNI_BUILD_MONOKERNELS"
ARCH = "VLLM_OMNI_MONOKERNEL_ARCH"
REGISTRY = Path("vllm_omni/platforms/npu/monokernel/arch/registry.py")
TARGET = "qwen_image_21:bf16"
BF16 = Path("vllm_omni/diffusion/models/qwen_image_21/npu/monokernel/bf16")


@pytest.fixture
def build(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_OMNI_TARGET_DEVICE", "npu")
    monkeypatch.delenv(BUILD, raising=False)
    monkeypatch.delenv(ARCH, raising=False)
    monkeypatch.delenv("CATLASS_ROOT", raising=False)
    (tmp_path / "tools").mkdir()
    shutil.copy2(ROOT / "tools/build_monokernel.py", tmp_path / "tools")
    (tmp_path / REGISTRY.parent).mkdir(parents=True)
    shutil.copy2(ROOT / REGISTRY, tmp_path / REGISTRY)
    shutil.copy2(ROOT / "setup.py", tmp_path)
    return runpy.run_path(str(tmp_path / "setup.py"))


def test_default_install_never_requires_catlass(build, monkeypatch):
    monkeypatch.setenv(ARCH, "3510")
    assert build["monokernel_extensions"]() == []
    monkeypatch.setenv("CATLASS_ROOT", "/unused")
    monkeypatch.setenv(BUILD, "  ")
    assert build["monokernel_extensions"]() == []


@pytest.mark.parametrize("target", ["all", "qwen_image_21:int8", "unknown:bf16", f"{TARGET},typo"])
def test_invalid_target_is_rejected_before_compilation(build, monkeypatch, target):
    monkeypatch.setenv(BUILD, target)
    with pytest.raises(ValueError, match="Unknown MonoKernel"):
        build["monokernel_extensions"]()


def test_wrong_platform(build, monkeypatch):
    monkeypatch.setenv(BUILD, TARGET)
    monkeypatch.setenv("VLLM_OMNI_TARGET_DEVICE", "cpu")
    with pytest.raises(ValueError, match="VLLM_OMNI_TARGET_DEVICE=npu"):
        build["monokernel_extensions"]()


def test_build_only_requested_block(build, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(ARCH, "2201")
    monkeypatch.setenv(BUILD, f"{TARGET}, {TARGET}")
    extensions = build["monokernel_extensions"]()
    (ext,) = extensions
    cmd = build["BuildMonoKernels"](Distribution({"ext_modules": extensions}))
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
    cmd.inplace = True
    cmd.run()
    configure, compile_cmd = calls
    assert configure[:4] == ["cmake", "-S", str(tmp_path / BF16), "-B"]
    assert configure[4:7] == [str(tmp_path / "build/monokernel/qwen21_block/2201"), "-G", "Ninja"]
    assert "-DCATLASS_ARCH=2201" in configure
    assert f"-DCATLASS_ROOT={root.resolve()}" in configure
    assert compile_cmd == ["cmake", "--build", configure[4], "--target", "qwen21_block"]
    assert (Path(cmd.build_lib) / BF16 / "2201/libqwen21_block.so").read_bytes() == b"fixture"
    installed = tmp_path / BF16 / "2201/libqwen21_block.so"
    assert installed.read_bytes() == b"fixture"
    installed.unlink()
    (Path(configure[4]) / "CMakeCache.txt").touch()
    script = str(tmp_path / "tools/build_monokernel.py")
    monkeypatch.setenv(ARCH, "3510")
    monkeypatch.setattr(sys, "argv", [script, TARGET, "--arch", "2201"])
    runpy.run_path(script, run_name="__main__")
    assert installed.read_bytes() == b"fixture"
    assert calls[2][:5] == configure[:5]
    assert "-G" not in calls[2]
    assert calls[3] == compile_cmd
    with pytest.raises(SystemExit, match="2"):
        monkeypatch.setattr(sys, "argv", [script, "all"])
        runpy.run_path(script, run_name="__main__")
    assert len(calls) == 4


def test_build_arch_detection_and_explicit_override(build, monkeypatch):
    npu = SimpleNamespace(current_device=lambda: 1, get_device_name=lambda i: ("Ascend950DT", "Ascend910B2")[i])
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=npu))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setenv(BUILD, TARGET)
    (ext,) = build["monokernel_extensions"]()
    assert ext.name.endswith(".bf16.2201.libqwen21_block")
    npu.current_device = lambda: 0
    with pytest.raises(ValueError, match="Ascend950DT.*3510"):
        build["monokernel_extensions"]()
    monkeypatch.setenv(ARCH, "2201")
    assert build["monokernel_extensions"]()[0].name == ext.name


@pytest.mark.parametrize("arch", ["3510", "9999", "../2201"])
def test_unimplemented_arch_fails_before_cmake(build, monkeypatch, arch):
    monkeypatch.setenv(BUILD, TARGET)
    monkeypatch.setenv(ARCH, arch)
    with pytest.raises(ValueError, match="Unsupported CATLASS"):
        build["monokernel_extensions"]()
