# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""JIT build, ABI-keyed cache loading, and capability guards for Vidu S3 SM90 INT8 GEMM."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

import torch
from filelock import FileLock
from vllm.logger import init_logger

logger = init_logger(__name__)

_SM90_MODULE: Any = None


def _is_nvidia_cuda(device: torch.device) -> bool:
    return device.type == "cuda" and torch.version.cuda is not None and getattr(torch.version, "hip", None) is None


def sm90_int8_supported(device: torch.device) -> bool:
    """Return True when the device is an NVIDIA SM90 CUDA GPU."""
    return _is_nvidia_cuda(device) and torch.cuda.get_device_capability(device) == (9, 0)


def fp8_linear_supported(device: torch.device) -> bool:
    """Return True on NVIDIA SM89+ CUDA GPUs and on ROCm gfx942 (MI300 series, e4m3fnuz)."""
    if _is_nvidia_cuda(device):
        return torch.cuda.get_device_capability(device) >= (8, 9)
    from vllm_omni.platforms import current_omni_platform

    return (
        device.type == "cuda"
        and current_omni_platform.is_rocm()
        and current_omni_platform.get_device_capability(device.index or 0) == (9, 4)
    )


def _find_cutlass_include() -> tuple[str | None, str]:
    try:
        import flashinfer

        candidate = Path(flashinfer.__file__).resolve().parent / "data" / "cutlass" / "include"
        if candidate.is_dir():
            return str(candidate), f"flashinfer-{getattr(flashinfer, '__version__', 'unknown')}"
    except ImportError:
        pass
    for env_var in ("CUTLASS_PATH", "CUTLASS_DIR"):
        base = os.environ.get(env_var)
        if base:
            candidate = Path(base) / "include"
            if candidate.is_dir():
                return str(candidate), f"{env_var}:{candidate}"
    return None, "none"


def _ensure_cuda_home() -> bool:
    if shutil.which("nvcc"):
        return True
    cuda_home = os.environ.get("CUDA_HOME")
    candidates = (cuda_home,) if cuda_home else ()
    for candidate in (
        *candidates,
        "/usr/local/cuda-13.0",
        "/usr/local/cuda-13",
        "/usr/local/cuda",
        "/usr/local/cuda-12.8",
    ):
        if (Path(candidate) / "bin" / "nvcc").is_file():
            os.environ.setdefault("CUDA_HOME", candidate)
            return True
    return False


def _default_cache_root() -> Path:
    from vllm import envs as vllm_envs

    return Path(vllm_envs.VLLM_CACHE_ROOT) / "vidu_s3_sm90_ext"


def _is_trusted_path(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return False
    if st.st_uid != os.geteuid():
        return False
    if st.st_mode & 0o022:
        return False
    return True


def _prepare_trusted_dir(path: Path) -> bool:
    if path.exists() or path.is_symlink():
        return path.is_dir() and _is_trusted_path(path)
    try:
        path.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.chmod(path, 0o700)
    except OSError:
        return False
    return path.is_dir() and _is_trusted_path(path)


def _cache_tag(src: Path, cutlass_include: str, cutlass_version: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(src.read_bytes())
    hasher.update(b"\0")
    hasher.update(cutlass_include.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(cutlass_version.encode("utf-8"))
    digest = hasher.hexdigest()[:12]
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    torch_tag = torch.__version__.replace("+", "_")
    cuda_tag = str(torch.version.cuda or "nocuda").replace(".", "_")
    return f"{digest}_{py_tag}_{torch_tag}_cu{cuda_tag}"


def _import_so(so_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("vidu_s3_int8_sm90_ext", str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_sm90_module() -> Any:
    """Build or load the ABI-keyed SM90 TMA+WGMMA INT8 GEMM extension under a file lock."""
    global _SM90_MODULE
    if _SM90_MODULE is not None:
        return _SM90_MODULE or None
    cutlass_include, cutlass_version = _find_cutlass_include()
    if cutlass_include is None:
        logger.debug("Vidu S3 SM90 INT8 GEMM skipped: CUTLASS headers not found")
        _SM90_MODULE = False
        return None
    if not _ensure_cuda_home():
        logger.debug("Vidu S3 SM90 INT8 GEMM skipped: nvcc not found")
        _SM90_MODULE = False
        return None
    src = Path(__file__).resolve().parent / "int8_sm90.cu"
    cache_root = _default_cache_root()
    if not _prepare_trusted_dir(cache_root):
        logger.warning(
            "Vidu S3 SM90 cache directory %s has untrusted ownership or permissions; falling back to Triton",
            cache_root,
        )
        _SM90_MODULE = False
        return None
    build_dir = cache_root / _cache_tag(src, cutlass_include, cutlass_version)
    if not _prepare_trusted_dir(build_dir):
        logger.warning(
            "Vidu S3 SM90 build directory %s has untrusted ownership or permissions; falling back to Triton",
            build_dir,
        )
        _SM90_MODULE = False
        return None
    so_path = build_dir / "vidu_s3_int8_sm90_ext.so"
    lock_path = build_dir / ".build.lock"
    with FileLock(str(lock_path)):
        if so_path.exists() or so_path.is_symlink():
            if not _is_trusted_path(so_path) or not stat.S_ISREG(os.lstat(so_path).st_mode):
                logger.warning(
                    "Cached Vidu S3 SM90 extension %s has untrusted ownership or permissions; falling back to Triton",
                    so_path,
                )
                _SM90_MODULE = False
                return None
            try:
                _SM90_MODULE = _import_so(so_path)
                logger.info("Loaded cached Vidu S3 SM90 TMA+WGMMA INT8 GEMM extension from %s", so_path)
                return _SM90_MODULE
            except Exception as exc:
                logger.warning("Cached Vidu S3 SM90 extension failed to import; rebuilding: %s", exc)
        try:
            from torch.utils.cpp_extension import load

            _SM90_MODULE = load(
                name="vidu_s3_int8_sm90_ext",
                sources=[str(src)],
                extra_include_paths=[cutlass_include],
                extra_cuda_cflags=[
                    "-O3",
                    "-DNDEBUG",
                    "--expt-relaxed-constexpr",
                    "-gencode",
                    "arch=compute_90a,code=sm_90a",
                ],
                extra_ldflags=["-lcuda"],
                build_directory=str(build_dir),
                verbose=False,
            )
            if so_path.is_file() and not so_path.is_symlink():
                os.chmod(so_path, 0o700)
            logger.info("Loaded Vidu S3 SM90 TMA+WGMMA INT8 GEMM extension from %s", build_dir)
        except Exception as exc:
            logger.warning("Failed to build Vidu S3 SM90 INT8 GEMM extension; falling back to Triton: %s", exc)
            _SM90_MODULE = False
    return _SM90_MODULE or None


def prepare_sm90_module(device: torch.device) -> Any:
    """Compile or load the SM90 INT8 extension during model load or warmup, returning None if unavailable."""
    if not sm90_int8_supported(device):
        return None
    return _load_sm90_module()


def get_sm90_module(device: torch.device) -> Any:
    """Return the already-loaded SM90 INT8 extension on an NVIDIA SM90 GPU without triggering a build."""
    if not sm90_int8_supported(device):
        return None
    return _SM90_MODULE or None


def transposed_weight_scale(weight_scale: torch.Tensor) -> torch.Tensor:
    """Return a cached contiguous ``[groups, N]`` transpose of ``weight_scale``, keyed by pointer and version."""
    version = -1 if weight_scale.is_inference() else weight_scale._version
    key = (weight_scale.data_ptr(), version)
    cached = getattr(weight_scale, "_vidu_s3_sm90_scale_t", None)
    if cached is None or cached[0] != key:
        cached = (key, weight_scale.t().contiguous())
        setattr(weight_scale, "_vidu_s3_sm90_scale_t", cached)
    return cached[1]
