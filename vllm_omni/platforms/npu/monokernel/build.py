# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build one CATLASS MonoKernel from local sources, including an installed wheel."""

import argparse
import hashlib
import os
import platform
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

from filelock import FileLock

# setup.py also runs this module in isolation, before torch or vLLM is installed.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BUNDLED = HERE.parent / "third_party/catlass"
TARGETS = {
    "qwen_image_21:bf16": "vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.bf16.{arch}.libqwen21_block",
}


def resolve_arch(arch: str | None = None) -> str:
    registry = runpy.run_path(str(HERE / "arch/registry.py"))
    target = arch or os.getenv("VLLM_OMNI_MONOKERNEL_ARCH")
    return registry["require_arch"](target) if target else registry["detect_arch"]()


def _cache_dir(source: Path, arch: str, catlass: Path) -> Path:
    base = Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "vllm-omni/monokernel"
    base = Path(os.getenv("VLLM_OMNI_MONOKERNEL_CACHE", base)).expanduser()
    # CMake caches absolute paths. Keep checkouts and CANN toolchains separate.
    cann = Path(os.environ["ASCEND_HOME_PATH"]).resolve() if os.getenv("ASCEND_HOME_PATH") else None
    identity = (source, catlass, platform.machine(), cann, os.getenv("CMAKE_GENERATOR"))
    digest = hashlib.sha256(repr(identity).encode()).hexdigest()[:16]
    return base.resolve() / source.parents[2].name / "catlass" / source.name / arch / digest


def _fingerprint(source: Path, catlass: Path) -> str:
    """Skip even CMake on a cache hit. Python and request geometry are not build inputs."""
    digest = hashlib.sha256()
    for directory in (
        source,
        HERE / "include",
        HERE / "arch",
        HERE / "cmake",
        catlass / "include",
    ):
        for path in sorted(directory.rglob("*")):
            if path.suffix in (".cpp", ".h", ".hpp", ".cmake") or path.name == "CMakeLists.txt":
                digest.update(str(path).encode())
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _publish(binary: Path, output: Path) -> None:
    # Never relink a shared object mapped by running workers.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        os.replace(shutil.copy2(binary, tmp), output)


def _compile(source: Path, build: Path, catlass: Path, arch: str, target: str) -> None:
    configure = ["cmake", "-S", str(source), "-B", str(build)]
    if not (build / "CMakeCache.txt").exists() and not os.getenv("CMAKE_GENERATOR") and shutil.which("ninja"):
        configure.extend(["-G", "Ninja"])
    try:
        subprocess.check_call(
            [*configure, f"-DCATLASS_ROOT={catlass}", f"-DCATLASS_ARCH={arch}", "-DCMAKE_BUILD_TYPE=Release"]
        )
        subprocess.check_call(["cmake", "--build", str(build), "--target", target])
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"CATLASS build failed for {target} on {arch}: {exc}") from exc


def build_monokernel(extension: str, output: Path | None = None, *, catlass_root: Path | None = None) -> Path:
    package, arch, lib = extension.rsplit(".", 2)
    source = ROOT.joinpath(*package.split("."))
    catlass = Path(os.getenv("CATLASS_ROOT") or catlass_root or BUNDLED).expanduser().resolve()
    if not (catlass / "include/catlass/catlass.hpp").is_file():
        raise ValueError(f"No CATLASS sources at {catlass}. Install the NPU wheel or set CATLASS_ROOT.")
    cache = _cache_dir(source, arch, catlass)
    cache.mkdir(parents=True, exist_ok=True)
    build = cache / "build"
    binary = cache / f"{lib}.so"
    stamp = cache / "sources.sha256"
    with FileLock(str(cache / "build.lock")):
        fingerprint = _fingerprint(source, catlass)
        if not (binary.is_file() and stamp.is_file() and stamp.read_text() == fingerprint):
            stamp.unlink(missing_ok=True)
            _compile(source, build, catlass, arch, lib.removeprefix("lib"))
            _publish(build / binary.name, binary)
            stamp.write_text(fingerprint)
        if output is not None:
            _publish(binary, output)
    return binary


def ensure_library(target: str, arch: str) -> Path:
    """Prefer a precompiled wheel. Editable installs always check for native edits."""
    extension = TARGETS[target].format(arch=resolve_arch(arch))
    packaged = ROOT.joinpath(*extension.split(".")).with_suffix(".so")
    if packaged.is_file() and not (ROOT / "tools/build_monokernel.py").is_file() and not os.getenv("CATLASS_ROOT"):
        return packaged
    return build_monokernel(extension)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("--arch", help="CATLASS target for offline builds (default: detect the current NPU)")
    args = parser.parse_args()
    try:
        print(ensure_library(args.target, resolve_arch(args.arch)))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
