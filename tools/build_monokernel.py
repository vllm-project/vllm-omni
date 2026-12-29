# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build one CATLASS target for an editable vLLM-Omni checkout."""

import argparse
import filecmp
import os
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "qwen_image_21:bf16": "vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.bf16.{arch}.libqwen21_block",
}


def resolve_arch(arch: str | None = None) -> str:
    # setup.py runs before vllm_omni can be imported in an isolated build.
    registry = runpy.run_path(str(ROOT / "vllm_omni/platforms/npu/monokernel/arch/registry.py"))
    target = arch or os.getenv("VLLM_OMNI_MONOKERNEL_ARCH")
    return registry["require_arch"](target) if target else registry["detect_arch"]()


def build_monokernel(extension: str, output: Path | None = None) -> None:
    root = os.getenv("CATLASS_ROOT")
    if not root or not (Path(root) / "include/catlass/catlass.hpp").is_file():
        raise ValueError("Set CATLASS_ROOT to a CATLASS source checkout before building MonoKernels")
    package, arch, lib = extension.rsplit(".", 2)
    source = ROOT.joinpath(*package.split("."))
    target = lib.removeprefix("lib")
    build = ROOT / "build" / "monokernel" / target / arch
    configure = ["cmake", "-S", str(source), "-B", str(build)]
    if not (build / "CMakeCache.txt").exists() and not os.getenv("CMAKE_GENERATOR") and shutil.which("ninja"):
        configure.extend(["-G", "Ninja"])
    subprocess.check_call(
        [*configure, f"-DCATLASS_ROOT={Path(root).resolve()}", f"-DCATLASS_ARCH={arch}", "-DCMAKE_BUILD_TYPE=Release"]
    )
    subprocess.check_call(["cmake", "--build", str(build), "--target", target])
    binary = build / f"{lib}.so"
    if output is None:
        output = source / arch / binary.name
    if output.is_file() and filecmp.cmp(binary, output, shallow=False):
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        staged = shutil.copy2(binary, Path(staging) / binary.name)
        os.replace(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("--arch", help="CATLASS target for offline builds (default: detect the current NPU)")
    args = parser.parse_args()
    try:
        build_monokernel(TARGETS[args.target].format(arch=resolve_arch(args.arch)))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
