# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Setup script for vLLM-Omni with hardware-dependent installation.

This setup.py implements platform-aware dependency routing so users can run
`pip install vllm-omni` and automatically receive the correct platform-specific
dependencies (CUDA/ROCm/CPU/XPU/NPU/MUSA/SAIL) without requiring extras like `[cuda]`.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

# Each entry points at one leaf CMake project. Shared device functions are
# instantiated by the block that uses them. No standalone ops are built here.
_MEGAKERNELS = {
    "qwen_image_21:bf16": "vllm_omni.diffusion.models.qwen_image_21.npu.megakernel.bf16.libqwen21_block",
}


def megakernel_extensions() -> list[Extension]:
    requested = os.getenv("VLLM_OMNI_BUILD_MEGAKERNELS", "").strip()
    if not requested:
        return []
    targets = dict.fromkeys(item.strip() for item in requested.split(","))
    for name in targets:
        if name not in _MEGAKERNELS:
            raise ValueError(f"Unknown MegaKernel {name!r}. Available targets: {', '.join(_MEGAKERNELS)}")
    if detect_target_device() != "npu":
        raise ValueError("CATLASS MegaKernels require VLLM_OMNI_TARGET_DEVICE=npu")
    return [Extension(_MEGAKERNELS[name], sources=[]) for name in targets]


class BuildMegaKernels(build_ext):
    """Use build_ext for platform wheel tags and editable installs of ctypes libraries."""

    def get_ext_filename(self, fullname: str) -> str:
        return os.path.join(*fullname.split(".")) + ".so"

    def build_extension(self, ext: Extension) -> None:
        root = os.getenv("CATLASS_ROOT")
        if not root or not (Path(root) / "include/catlass/catlass.hpp").is_file():
            raise ValueError("Set CATLASS_ROOT to a CATLASS source checkout before building MegaKernels")
        package, lib = ext.name.rsplit(".", 1)
        source = Path(__file__).resolve().parent.joinpath(*package.split("."))
        output = Path(self.get_ext_fullpath(ext.name)).resolve()
        with tempfile.TemporaryDirectory(prefix="omni-catlass-") as build:
            subprocess.check_call(
                [
                    "cmake",
                    "-S",
                    str(source),
                    "-B",
                    build,
                    f"-DCATLASS_ROOT={Path(root).resolve()}",
                    "-DCMAKE_BUILD_TYPE=Release",
                ]
            )
            subprocess.check_call(["cmake", "--build", build, "--target", lib.removeprefix("lib")])
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(build) / output.name, output)


def uninstall_onnxruntime() -> None:
    """
    Uninstall onnxruntime package if it exists.

    This is necessary for ROCm environments where onnxruntime may conflict
    with ROCm-specific dependencies.
    """
    try:
        from importlib.metadata import PackageNotFoundError, metadata

        try:
            metadata("onnxruntime")
            print("Found onnxruntime installed, uninstalling for ROCm compatibility...")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print("Successfully uninstalled onnxruntime")
        except PackageNotFoundError:
            print("onnxruntime not installed, skipping uninstall")
    except Exception as e:
        print(f"Warning: Failed to uninstall onnxruntime: {e}")


def detect_target_device() -> str:
    """
    Detect the target device for installation following RFC priority rules.

    Priority order:
    1. VLLM_OMNI_TARGET_DEVICE environment variable (highest priority)
    2. SAIL PPU (``ppu-smi`` on PATH), then torch backend detection (cuda, rocm, npu, xpu, musa)
    3. CPU fallback (default)

    Returns:
        str: Device name ('cuda', 'rocm', 'npu', 'xpu', 'musa', 'cpu', or 'sail')
    """
    # Priority 1: Explicit override via environment variable
    target_device = os.environ.get("VLLM_OMNI_TARGET_DEVICE")
    if target_device:
        valid_devices = ["cuda", "rocm", "npu", "xpu", "musa", "cpu", "sail"]
        if target_device.lower() in valid_devices:
            print(f"Using target device from VLLM_OMNI_TARGET_DEVICE: {target_device.lower()}")
            return target_device.lower()
        else:
            print(f"Warning: Invalid VLLM_OMNI_TARGET_DEVICE '{target_device}', falling back to auto-detection")

    # Priority 1.5: ReadTheDocs builds use CPU requirements (no GPU, 1 GB RAM cap).
    # Avoids pulling ~2 GB of CUDA libs that push the mkdocs build into swap.
    if os.environ.get("READTHEDOCS"):
        print("Detected READTHEDOCS=1; using cpu requirements for docs build")
        return "cpu"

    # Priority 2a: SAIL PPU. Its PyTorch is CUDA-compatible (torch.version.cuda
    # is set), so detect the SDK before the CUDA check below.
    if shutil.which("ppu-smi") is not None:
        print("Detected SAIL PPU from ppu-smi on PATH")
        return "sail"

    # Priority 2b: Torch backend detection
    # This is a code path for when user is using
    # --no-build-isolation flag
    try:
        import torch

        # Check for CUDA
        if torch.version.cuda is not None:
            print("Detected CUDA backend from torch")
            return "cuda"

        # Check for ROCm (AMD)
        if torch.version.hip is not None:
            print("Detected ROCm backend from torch")
            uninstall_onnxruntime()
            return "rocm"

        # Check for NPU (Ascend)
        if hasattr(torch, "npu"):
            try:
                if torch.npu.is_available():
                    print("Detected NPU backend from torch")
                    return "npu"
            except Exception:
                pass

        # Check for XPU (Intel)
        if hasattr(torch, "xpu"):
            try:
                if torch.xpu.is_available():
                    print("Detected XPU backend from torch")
                    return "xpu"
            except Exception:
                pass

        # Check for MUSA (Moore Threads)
        if hasattr(torch, "musa"):
            try:
                if torch.musa.is_available():
                    print("Detected MUSA backend from torch")
                    return "musa"
            except Exception:
                pass

        print("No GPU backend detected in torch, defaulting to CPU")
        return "cpu"

    except ImportError:
        print("PyTorch not found, defaulting to CUDA installation")
        return "cuda"


def get_vllm_omni_version() -> str:
    """
    Get the vLLM-Omni version with device-specific suffix.

    Version format: {base_version}+{device}
    Examples:
        - 0.14.0+cuda (release version with CUDA)
        - 0.14.1.dev23+g1a2b3c4.rocm (dev version with ROCm)
        - 0.15.0+npu (release version with NPU)

    Environment variables:
        VLLM_OMNI_VERSION_OVERRIDE: Override version completely
        VLLM_OMNI_TARGET_DEVICE: Override device detection

    Returns:
        Version string with device suffix
    """
    from setuptools_scm import get_version

    # Allow complete version override via environment variable
    if env_version := os.getenv("VLLM_OMNI_VERSION_OVERRIDE"):
        print(f"Overriding vLLM-Omni version with {env_version} from VLLM_OMNI_VERSION_OVERRIDE")
        os.environ["SETUPTOOLS_SCM_PRETEND_VERSION"] = env_version
        # Get version without device suffix for override case
        version = get_version(write_to="vllm_omni/_version.py")
    else:
        # Generate version from git tags via setuptools_scm (without writing yet)
        try:
            version = get_version()
        except Exception as e:
            print(f"Warning: Failed to get version from git, using fallback: {e}")
            version = "dev"

        # Determine separator: '+' for normal versions, '.' for dev versions with '+'
        sep = "+" if "+" not in version else "."

        # Append device-specific suffix
        device = detect_target_device()

        if device not in ("cuda", "rocm", "npu", "xpu", "musa", "cpu", "sail"):
            raise RuntimeError(f"Unknown target device: {device}")
        # CUDA has no suffix, following vLLM. When building a wheel from an
        # sdist (`python -m build`), the version comes from PKG-INFO and
        # already carries the suffix; don't append it a second time.
        if device != "cuda" and version.partition("+")[2].split(".")[-1] != device:
            version += f"{sep}{device}"

    # Tell setuptools_scm to use this version
    # This will be picked up by write_to and written to _version.py
    os.environ["SETUPTOOLS_SCM_PRETEND_VERSION"] = version
    get_version(write_to="vllm_omni/_version.py")  # Write the correct version
    print(f"Generated version: {version}")
    return version


def load_requirements(file_path: Path) -> list[str]:
    """
    Load requirements from a file, supporting -r directive for recursive loading.

    Args:
        file_path: Path to the requirements file

    Returns:
        List of requirement strings
    """
    requirements = []

    if not file_path.exists():
        print(f"Warning: Requirements file not found: {file_path}")
        return requirements

    with open(file_path) as f:
        for line in f:
            line = line.strip()

            # Skip empty lines and comments
            if not line or line.startswith("#"):
                continue

            # Handle -r directive for recursive loading
            if line.startswith("-r "):
                nested_file = line[3:].strip()
                nested_path = file_path.parent / nested_file
                requirements.extend(load_requirements(nested_path))
            else:
                requirements.append(line)

    return requirements


def get_install_requires() -> list[str]:
    """
    Get the list of dependencies based on detected platform.

    Returns:
        List of requirement strings for the detected platform
    """
    device = detect_target_device()
    requirements_dir = Path(__file__).parent / "requirements"
    requirements_file = requirements_dir / f"{device}.txt"

    print(f"Loading requirements from: {requirements_file}")
    requirements = load_requirements(requirements_file)

    if not requirements:
        print(f"Warning: No requirements loaded for device '{device}'")
    else:
        print(f"Loaded {len(requirements)} requirements for {device}")

    return requirements


if __name__ == "__main__":
    # Get platform-specific dependencies
    install_requires = get_install_requires()
    extensions = megakernel_extensions()

    # Setup configuration
    setup(
        version=get_vllm_omni_version(),
        install_requires=install_requires,
        ext_modules=extensions,
        cmdclass={"build_ext": BuildMegaKernels} if extensions else {},
    )
