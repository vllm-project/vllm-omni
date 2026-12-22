# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compile and launch helpers for Zonos3-Small Hopper SM90 CuTe-DSL MoE kernels."""

from __future__ import annotations

import functools

_CUTEDSL_AVAILABLE: bool | None = None
OPTIONS = "--enable-tvm-ffi --gpu-arch sm_90a"


def is_cutedsl_sm90_available() -> bool:
    """Return True when ``cutlass.cute`` is installed and the current CUDA device is SM90."""
    global _CUTEDSL_AVAILABLE
    if _CUTEDSL_AVAILABLE is not None:
        return _CUTEDSL_AVAILABLE
    try:
        import cutlass.cute  # noqa: F401
        from vllm.platforms import current_platform

        _CUTEDSL_AVAILABLE = bool(current_platform.is_cuda() and current_platform.is_device_capability(90))
    except Exception:
        _CUTEDSL_AVAILABLE = False
    return _CUTEDSL_AVAILABLE


def kernel_cache(fn):
    """In-process LRU cache for compiled CuTe-DSL kernels."""
    return functools.lru_cache(maxsize=None)(fn)


def compile(kernel, *args, options: str = OPTIONS):
    """Compile a CuTe-DSL kernel for SM90 with TVM-FFI enabled."""
    import cutlass.cute as cute

    return cute.compile(kernel, *args, options=options)


def fake(dtype, shape: tuple[int | None, ...], div: int = 1, leading_dim: int | None = -1):
    """Build a row-major CuTe fake tensor; ``None`` dims become symbolic."""
    import cutlass.cute as cute

    ndim = len(shape)
    lead = (ndim + leading_dim) if (leading_dim is not None and leading_dim < 0) else leading_dim
    sym_shape = tuple(
        cute.sym_int(divisibility=div if i == lead else 1) if s is None else s for i, s in enumerate(shape)
    )
    stride_order = tuple(range(ndim - 1, -1, -1))
    assumed_align = max(1, (div * dtype.width) // 8)
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        sym_shape,
        stride_order=stride_order,
        assumed_align=assumed_align,
    )


def fake_stream():
    """Return the TVM-FFI environment stream (tracks torch's current stream for CUDA graphs)."""
    import cutlass.cute as cute

    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
