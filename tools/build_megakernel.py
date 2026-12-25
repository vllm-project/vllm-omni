# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build one CATLASS target for an editable vLLM-Omni checkout."""

import argparse
import filecmp
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "qwen_image_21:bf16": "vllm_omni.diffusion.models.qwen_image_21.npu.megakernel.bf16.libqwen21_block",
}


def build_megakernel(extension: str, output: Path | None = None) -> None:
    root = os.getenv("CATLASS_ROOT")
    if not root or not (Path(root) / "include/catlass/catlass.hpp").is_file():
        raise ValueError("Set CATLASS_ROOT to a CATLASS source checkout before building MegaKernels")
    package, lib = extension.rsplit(".", 1)
    source = ROOT.joinpath(*package.split("."))
    target = lib.removeprefix("lib")
    build = ROOT / "build" / "megakernel" / target
    configure = ["cmake", "-S", str(source), "-B", str(build)]
    if not (build / "CMakeCache.txt").exists() and not os.getenv("CMAKE_GENERATOR") and shutil.which("ninja"):
        configure.extend(["-G", "Ninja"])
    subprocess.check_call([*configure, f"-DCATLASS_ROOT={Path(root).resolve()}", "-DCMAKE_BUILD_TYPE=Release"])
    subprocess.check_call(["cmake", "--build", str(build), "--target", target])
    binary = build / f"{lib}.so"
    if output is None:
        output = source / binary.name
    if output.is_file() and filecmp.cmp(binary, output, shallow=False):
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        staged = shutil.copy2(binary, Path(staging) / binary.name)
        os.replace(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS)
    args = parser.parse_args()
    try:
        build_megakernel(TARGETS[args.target])
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
