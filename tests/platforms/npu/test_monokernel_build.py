# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the optional source build without a device, CANN or CATLASS."""

import os
import runpy
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from setuptools import Distribution

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[3]
BUILD = "VLLM_OMNI_BUILD_MONOKERNELS"
ARCH = "VLLM_OMNI_MONOKERNEL_ARCH"
REGISTRY = Path("vllm_omni/platforms/npu/monokernel/arch/registry.py")
BUILDER = REGISTRY.parents[1] / "build.py"
PREPARE = REGISTRY.parents[2] / "third_party/prepare.py"
TARGET = "qwen_image_21:bf16"
BF16 = Path("vllm_omni/diffusion/models/qwen_image_21/npu/monokernel/catlass/bf16")


@pytest.fixture
def build(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_OMNI_TARGET_DEVICE", "npu")
    monkeypatch.delenv(BUILD, raising=False)
    monkeypatch.delenv(ARCH, raising=False)
    monkeypatch.delenv("CATLASS_ROOT", raising=False)
    monkeypatch.setenv("VLLM_OMNI_MONOKERNEL_CACHE", str(tmp_path / "cache"))
    for name in (REGISTRY, BUILDER, PREPARE, Path("tools/build_monokernel.py"), Path("setup.py")):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, tmp_path / name)
    (tmp_path / BF16).mkdir(parents=True)
    (tmp_path / BF16 / "block.cpp").touch()
    return runpy.run_path(str(tmp_path / "setup.py"))


def test_default_install_never_compiles(build, monkeypatch):
    monkeypatch.setenv(ARCH, "3510")
    assert build["monokernel_extensions"]() == []
    monkeypatch.setenv("CATLASS_ROOT", "/unused")
    monkeypatch.setenv(BUILD, "  ")
    assert build["monokernel_extensions"]() == []


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "CATLASS checkout"
    sources = runpy.run_path(str(ROOT / PREPARE))
    for name in (*sources["FILES"], "include/catlass/catlass.hpp", "include/local.txt", "unrelated.cpp"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(name)
    return root


def test_release_tag_and_editable_staging(build, checkout, tmp_path, monkeypatch):
    sources = runpy.run_path(str(tmp_path / PREPARE))
    commands = []

    def git(args):
        commands.append(args)
        if args[1] == "clone":
            shutil.copytree(checkout, args[-1])

    monkeypatch.setattr(subprocess, "check_call", git)
    cmd = build["BuildNPUSources"](Distribution())
    cmd.editable_mode = True
    cmd.ensure_finalized()
    cmd.run()
    cmd.run()
    clone, verify = commands
    assert clone[clone.index("--branch") + 1] == sources["CATLASS_TAG"]
    assert f"refs/tags/{sources['CATLASS_TAG']}" in verify
    bundled = tmp_path / PREPARE.parent / "catlass"
    for name in (*sources["FILES"], "include/catlass/catlass.hpp"):
        assert (bundled / name).read_text() == name
    assert not (bundled / "include/local.txt").exists()
    assert not (bundled / "unrelated.cpp").exists()


def test_offline_packaging_requires_notices(build, checkout, tmp_path, monkeypatch):
    monkeypatch.setenv("CATLASS_ROOT", str(checkout))
    (checkout / "LICENSE").unlink()
    cmd = build["BuildNPUSources"](Distribution())
    cmd.ensure_finalized()
    cmd.build_lib = str(tmp_path / "wheel")
    with pytest.raises(ValueError, match="LICENSE"):
        cmd.run()
    assert not cmd.catlass_root.exists()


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


def test_build_only_requested_block(build, monkeypatch, tmp_path, checkout):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(ARCH, "2201")
    monkeypatch.setenv(BUILD, f"{TARGET}, {TARGET}")
    extensions = build["monokernel_extensions"]()
    (ext,) = extensions
    dist = Distribution({"ext_modules": extensions, "cmdclass": {"build_npu_sources": build["BuildNPUSources"]}})
    cmd = build["BuildMonoKernels"](dist)
    cmd.ensure_finalized()
    cmd.build_lib = str(tmp_path / "wheel")

    monkeypatch.setenv("CATLASS_ROOT", str(checkout))
    monkeypatch.delenv("CMAKE_GENERATOR", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/ninja")
    calls = []

    def cmake(args):
        calls.append(args)
        if args[1] == "--build":
            Path(args[2]).mkdir(parents=True, exist_ok=True)
            (Path(args[2]) / "libqwen21_block.so").write_bytes(b"fixture")

    monkeypatch.setattr(subprocess, "check_call", cmake)
    cmd.run()
    configure, compile_cmd = calls
    assert configure[:4] == ["cmake", "-S", str(tmp_path / BF16), "-B"]
    cache = Path(configure[4]).parent
    assert cache.parent == tmp_path / "cache/qwen_image_21/catlass/bf16/2201"
    assert configure[5:7] == ["-G", "Ninja"]
    assert "-DCATLASS_ARCH=2201" in configure
    assert f"-DCATLASS_ROOT={checkout.resolve()}" in configure
    assert compile_cmd == ["cmake", "--build", configure[4], "--target", "qwen21_block"]
    assert (Path(cmd.build_lib) / BF16 / "2201/libqwen21_block.so").read_bytes() == b"fixture"
    assert not (tmp_path / BF16 / "2201/libqwen21_block.so").exists()
    (Path(configure[4]) / "CMakeCache.txt").touch()
    script = str(tmp_path / "tools/build_monokernel.py")
    monkeypatch.setenv(ARCH, "3510")
    monkeypatch.setattr(sys, "argv", [script, TARGET, "--arch", "2201"])
    runpy.run_path(script, run_name="__main__")
    assert (cache / "libqwen21_block.so").read_bytes() == b"fixture"
    assert len(calls) == 2
    (tmp_path / BF16 / "block.cpp").write_text("int value;")
    runpy.run_path(script, run_name="__main__")
    assert calls[2][:5] == configure[:5]
    assert "-G" not in calls[2]
    assert calls[3] == compile_cmd
    with pytest.raises(SystemExit, match="2"):
        monkeypatch.setattr(sys, "argv", [script, "all"])
        runpy.run_path(script, run_name="__main__")
    assert len(calls) == 4


def test_prebuilt_wheel_needs_no_sources_or_compiler(build, tmp_path):
    (tmp_path / "tools/build_monokernel.py").unlink()
    packaged = tmp_path / BF16 / "2201/libqwen21_block.so"
    packaged.parent.mkdir()
    packaged.touch()
    assert build["_monokernel_builder"]()["ensure_library"](TARGET, "2201") == packaged
    assert not (tmp_path / "cache").exists()


def test_lazy_build_retries_and_shares_cache(build, tmp_path, monkeypatch, checkout):
    resolve = build["_monokernel_builder"]()["ensure_library"]
    with pytest.raises(ValueError, match="CATLASS_ROOT"):
        resolve(TARGET, "2201")
    checkout.rename(tmp_path / PREPARE.parent / "catlass")
    calls = []

    def cmake(args):
        calls.append(args)
        if args[1] == "--build":
            if len(calls) == 2:
                raise subprocess.CalledProcessError(1, args)
            Path(args[2]).mkdir(exist_ok=True)
            (Path(args[2]) / "libqwen21_block.so").write_bytes(b"fixture")

    monkeypatch.setattr(subprocess, "check_call", cmake)
    with pytest.raises(RuntimeError, match="CATLASS build failed"):
        resolve(TARGET, "2201")
    assert not list((tmp_path / "cache").rglob("*.so"))
    with ThreadPoolExecutor(max_workers=4) as workers:
        binaries = list(workers.map(lambda _: resolve(TARGET, "2201"), range(4)))
    assert len(set(binaries)) == 1
    assert binaries[0].read_bytes() == b"fixture"
    (tmp_path / BF16 / "binding.py").touch()
    assert resolve(TARGET, "2201") == binaries[0]
    assert len(calls) == 4
    stamp = binaries[0].parent / "sources.sha256"
    previous = stamp.read_text()
    assert f"-DOMNI_MONOKERNEL_SOURCE_ID={previous}" in calls[2]
    header = tmp_path / PREPARE.parent / "catlass/include/catlass/catlass.hpp"
    before = header.stat()
    header.write_text("int value;")
    os.utime(header, ns=(before.st_atime_ns, before.st_mtime_ns))
    resolve(TARGET, "2201")
    assert len(calls) == 6
    assert stamp.read_text() != previous
    assert f"-DOMNI_MONOKERNEL_SOURCE_ID={stamp.read_text()}" in calls[4]
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path / "other-cann"))
    assert resolve(TARGET, "2201") != binaries[0]
    assert len(calls) == 8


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
