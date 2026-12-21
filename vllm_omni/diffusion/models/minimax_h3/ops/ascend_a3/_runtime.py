# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend A3 (dav-2201 / Ascend 910C) capability detection and C-ABI loader."""

from __future__ import annotations

import ctypes
import os
import threading
from pathlib import Path

import torch

_PACKAGE_DIR = Path(__file__).resolve().parent
_LIB_DIR_ENV = "VLLM_OMNI_MINIMAX_H3_A3_LIB_DIR"
_A3_NAME_TOKENS = ("910_93", "910c", "ascend a3", "dav-2201")

_LOCK = threading.Lock()
_LOADED_LIBS: dict[tuple[str, str], ctypes.CDLL] = {}

LIB_ATTN = "libminimax_h3_a3_attn.so"
LIB_FC1 = "libminimax_h3_a3_fc1.so"
LIB_MC2 = "libminimax_h3_a3_mc2.so"
LIB_VAE = "libminimax_h3_a3_vae.so"
ALL_LIBS = (LIB_ATTN, LIB_FC1, LIB_MC2, LIB_VAE)


def ascend_a3_lib_dir() -> Path:
    """Return ``VLLM_OMNI_MINIMAX_H3_A3_LIB_DIR`` if set, else the package directory."""
    override = os.environ.get(_LIB_DIR_ENV, "").strip()
    return Path(override) if override else _PACKAGE_DIR


def resolve_library_path(lib_name: str) -> Path:
    """Resolve the full path to a compiled C-ABI shared library."""
    return ascend_a3_lib_dir() / lib_name


def is_library_built(lib_name: str) -> bool:
    """Return True if the requested C-ABI shared library exists on disk."""
    return resolve_library_path(lib_name).is_file()


def _ensure_torch_npu():
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None:
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            return None
        npu_mod = getattr(torch, "npu", None)
    return npu_mod


def is_ascend_a3_device(device: torch.device | str | None = None) -> bool:
    """Return True strictly on Ascend A3 (910_93 / 910C / dav-2201) NPUs."""
    npu_mod = _ensure_torch_npu()
    if npu_mod is None or not getattr(npu_mod, "is_available", lambda: False)():
        return False

    dev = torch.device("npu", int(npu_mod.current_device())) if device is None else torch.device(device)
    if dev.type != "npu":
        return False

    idx = dev.index if dev.index is not None else int(npu_mod.current_device())
    try:
        name = str(npu_mod.get_device_name(idx)).lower()
    except Exception:
        return False
    if not name or "950" in name or "910b" in name:
        return False
    return any(tok in name for tok in _A3_NAME_TOKENS)


def is_ascend_a3_supported(
    device: torch.device | str | None = None,
    *,
    lib_name: str | None = None,
) -> bool:
    """Return True if ``device`` is an Ascend A3 NPU and required library is built."""
    if not is_ascend_a3_device(device):
        return False
    if lib_name is not None:
        return is_library_built(lib_name)
    return all(is_library_built(name) for name in ALL_LIBS)


def load_library(lib_name: str) -> ctypes.CDLL:
    """Lazily dlopen a compiled pure C-ABI Ascend A3 kernel library."""
    path = resolve_library_path(lib_name)
    key = (lib_name, str(path))
    cached = _LOADED_LIBS.get(key)
    if cached is not None:
        return cached
    with _LOCK:
        cached = _LOADED_LIBS.get(key)
        if cached is not None:
            return cached
        if not path.is_file():
            build_sh = _PACKAGE_DIR / "build.sh"
            raise FileNotFoundError(
                f"Ascend A3 kernel library not found: {path}. "
                f"Build from source with: bash {build_sh} --output-dir {path.parent}"
            )
        lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
        _LOADED_LIBS[key] = lib
        return lib


def current_npu_stream_ptr(device: torch.device) -> int:
    """Return the raw ``aclrtStream`` pointer for the current stream on ``device``."""
    stream = torch.npu.current_stream(device)
    if hasattr(stream, "npu_stream"):
        return int(stream.npu_stream)
    return int(stream.cuda_stream)


__all__ = [
    "ALL_LIBS",
    "LIB_ATTN",
    "LIB_FC1",
    "LIB_MC2",
    "LIB_VAE",
    "ascend_a3_lib_dir",
    "current_npu_stream_ptr",
    "is_ascend_a3_device",
    "is_ascend_a3_supported",
    "is_library_built",
    "load_library",
    "resolve_library_path",
]
