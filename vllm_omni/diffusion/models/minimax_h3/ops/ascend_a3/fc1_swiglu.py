# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Transposed 224x144 Dual-256KiB Bank-Clean Split-W4 FC1-SwiGLU for Ascend A3.

Computes ``silu(x @ w_gate.T + b_gate) * (x @ w_up.T + b_up)`` in pure 16-bit dense
(BF16/FP16) with FP32 Cube accumulation and overflow-safe FP32 SwiGLU epilogue.
"""

from __future__ import annotations

import ctypes
import threading

import torch
import torch.nn.functional as F

from ._runtime import (
    LIB_FC1,
    current_npu_stream_ptr,
    is_ascend_a3_supported,
    load_library,
)

_WORKSPACE_FLOATS = 20 * 2 * 128 * 256
_STATE_LOCK = threading.Lock()
_CONFIGURED_LIBS: set[int] = set()
_WORKSPACE_CACHE: dict[tuple[int, int], torch.Tensor] = {}


_PARAM_DTYPE_CODES = {torch.float16: 0, torch.float32: 1, torch.bfloat16: 2}
_B16_DTYPE_CODES = {torch.float16: 0, torch.bfloat16: 1}


def _param_dtype_code(dt: torch.dtype) -> int:
    if dt not in _PARAM_DTYPE_CODES:
        raise TypeError(f"Unsupported parameter dtype: {dt}")
    return _PARAM_DTYPE_CODES[dt]


def _b16_dtype_code(dt: torch.dtype) -> int:
    if dt not in _B16_DTYPE_CODES:
        raise TypeError(f"Expected torch.float16 or torch.bfloat16, got {dt}")
    return _B16_DTYPE_CODES[dt]


def _select_tn_w(n_half: int, tn_w: int | None = None) -> int:
    if tn_w is not None:
        if tn_w not in (224, 256):
            raise ValueError(f"Unsupported tn_w={tn_w} (expected 224 or 256)")
        if n_half % (tn_w // 2) != 0:
            raise ValueError(f"n_half={n_half} is not divisible by {tn_w // 2}")
        return int(tn_w)
    if n_half % 112 == 0:
        return 224
    if n_half % 128 == 0:
        return 256
    raise ValueError(f"n_half={n_half} must be divisible by 112 or 128")


def _get_fc1_lib() -> ctypes.CDLL:
    lib = load_library(LIB_FC1)
    lib_id = id(lib)
    if lib_id not in _CONFIGURED_LIBS:
        with _STATE_LOCK:
            if lib_id not in _CONFIGURED_LIBS:
                vp, i32 = ctypes.c_void_p, ctypes.c_int32
                lib.minimax_h3_a3_pack_fc1_weight_launch.argtypes = [vp, vp, vp, i32, i32, i32, vp]
                lib.minimax_h3_a3_pack_fc1_weight_launch.restype = ctypes.c_int
                lib.minimax_h3_a3_fc1_swiglu_launch.argtypes = [vp] * 5 + [i32] * 9 + [vp]
                lib.minimax_h3_a3_fc1_swiglu_launch.restype = ctypes.c_int
                _CONFIGURED_LIBS.add(lib_id)
    return lib


def get_fc1_workspace(device: torch.device, stream: int | None = None) -> torch.Tensor:
    """Return cached 5 MiB FP32 L2-hot ring workspace scoped to ``(device, stream)``."""
    idx = device.index if device.index is not None else int(torch.npu.current_device())
    stream_key = int(current_npu_stream_ptr(device)) if stream is None else int(stream)
    key = (idx, stream_key)
    ws = _WORKSPACE_CACHE.get(key)
    if ws is not None and ws.numel() >= _WORKSPACE_FLOATS:
        return ws
    with _STATE_LOCK:
        ws = _WORKSPACE_CACHE.get(key)
        if ws is None or ws.numel() < _WORKSPACE_FLOATS:
            ws = torch.empty((_WORKSPACE_FLOATS,), dtype=torch.float32, device=device)
            _WORKSPACE_CACHE[key] = ws
        return ws


def fc1_swiglu_a3_supported(
    x: torch.Tensor,
    w_gate_or_paired: torch.Tensor,
    w_up: torch.Tensor | None = None,
) -> bool:
    """Return True if the Ascend A3 Dual-Bank FC1-SwiGLU kernel supports the given tensors."""
    if not is_ascend_a3_supported(x.device, lib_name=LIB_FC1):
        return False
    if x.ndim != 2 or not x.is_contiguous() or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    k_dim = int(x.shape[1])
    if k_dim <= 0 or (k_dim % 16) != 0:
        return False
    if w_gate_or_paired.device != x.device or w_gate_or_paired.dtype != x.dtype or not w_gate_or_paired.is_contiguous():
        return False
    if w_up is not None:
        if (
            w_up.device != x.device
            or w_up.dtype != x.dtype
            or not w_up.is_contiguous()
            or w_gate_or_paired.ndim != 2
            or w_up.shape != w_gate_or_paired.shape
            or int(w_gate_or_paired.shape[1]) != k_dim
        ):
            return False
        n_half = int(w_gate_or_paired.shape[0])
        return (n_half % 112 == 0) or (n_half % 128 == 0)
    return (
        w_gate_or_paired.ndim == 5
        and int(w_gate_or_paired.shape[1]) == k_dim // 16
        and int(w_gate_or_paired.shape[2]) in (14, 16)
        and int(w_gate_or_paired.shape[3]) == 16
        and int(w_gate_or_paired.shape[4]) == 16
    )


def pack_weight_fc1_paired(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    *,
    tn_w: int | None = None,
) -> torch.Tensor:
    """Pack ``(w_gate[N_half, K], w_up[N_half, K])`` into native L0A ZZ layout.

    On Ascend A3 with ``libminimax_h3_a3_fc1.so`` available, executes the 40-AIV
    CCE packer. On CPU or when uncompiled, computes the identical layout in PyTorch.
    """
    if not (w_gate.is_contiguous() and w_up.is_contiguous()):
        raise ValueError("w_gate and w_up must be contiguous")
    if w_gate.dtype not in (torch.float16, torch.bfloat16) or w_gate.dtype != w_up.dtype:
        raise ValueError("w_gate and w_up must have identical float16 or bfloat16 dtype")
    if w_gate.ndim != 2 or w_gate.shape != w_up.shape:
        raise ValueError(f"Expected matching 2D shapes, got {tuple(w_gate.shape)} and {tuple(w_up.shape)}")
    n_half, k_dim = int(w_gate.shape[0]), int(w_gate.shape[1])
    if (k_dim % 16) != 0:
        raise ValueError(f"Expected K % 16 == 0, got K={k_dim}")
    tn = _select_tn_w(n_half, tn_w)
    half_n = tn // 2
    n_tiles = n_half // half_n

    if is_ascend_a3_supported(w_gate.device, lib_name=LIB_FC1):
        lib = _get_fc1_lib()
        out = torch.empty((n_tiles, k_dim // 16, tn // 16, 16, 16), dtype=w_gate.dtype, device=w_gate.device)
        stream = current_npu_stream_ptr(w_gate.device)
        rc = lib.minimax_h3_a3_pack_fc1_weight_launch(
            w_gate.data_ptr(),
            w_up.data_ptr(),
            out.data_ptr(),
            n_half,
            k_dim,
            tn,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"minimax_h3_a3_pack_fc1_weight_launch failed with rc={rc}")
        return out

    w_inter = torch.cat([w_gate.view(n_tiles, half_n, k_dim), w_up.view(n_tiles, half_n, k_dim)], dim=1)
    k_blocks = k_dim // 16
    n_blocks = tn // 16
    out_chunks: list[torch.Tensor] = []
    for k0 in range(0, k_blocks, 4):
        k_sub = min(4, k_blocks - k0)
        sl = w_inter[:, :, k0 * 16 : (k0 + k_sub) * 16].view(n_tiles, n_blocks, 16, k_sub, 16)
        out_chunks.append(sl.permute(0, 1, 3, 2, 4).reshape(n_tiles, -1))
    return torch.cat(out_chunks, dim=1).reshape(n_tiles, k_blocks, n_blocks, 16, 16).contiguous()


def pack_bias_fc1_paired(
    b_gate: torch.Tensor,
    b_up: torch.Tensor,
    *,
    tn_w: int | None = None,
) -> torch.Tensor:
    """Interleave ``half_n``-column chunks of ``(b_gate, b_up)`` into ``[2 * N_half]``."""
    if b_gate.ndim != 1 or b_gate.shape != b_up.shape:
        raise ValueError(f"Expected matching 1D bias vectors, got {tuple(b_gate.shape)} and {tuple(b_up.shape)}")
    n_half = int(b_gate.shape[0])
    tn = _select_tn_w(n_half, tn_w)
    half_n = tn // 2
    n_tiles = n_half // half_n
    return torch.cat([b_gate.view(n_tiles, half_n), b_up.view(n_tiles, half_n)], dim=1).reshape(-1).contiguous()


def fc1_swiglu_reference(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    *,
    b_gate: torch.Tensor | None = None,
    b_up: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact FP32-accumulated PyTorch reference for FC1-SwiGLU."""
    gate = torch.matmul(x.float(), w_gate.float().t())
    up = torch.matmul(x.float(), w_up.float().t())
    if b_gate is not None:
        gate = gate + b_gate.float()
    if b_up is not None:
        up = up + b_up.float()
    target_dtype = x.dtype if out_dtype is None else out_dtype
    res = (F.silu(gate) * up).to(target_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def fc1_swiglu_a3(
    x: torch.Tensor,
    w_paired: torch.Tensor,
    *,
    bias_paired: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    workspace: torch.Tensor | None = None,
    num_bands: int = 1,
    swizzle_m: int = 8,
) -> torch.Tensor:
    """20-AIC / 40-AIV fused Ascend A3 FC1 GEMM + SwiGLU consuming packed weights.

    Raises ``RuntimeError`` when unsupported (gate with ``fc1_swiglu_a3_supported()``
    to fall back to ``fc1_swiglu_reference()``). Default scratch is cached per
    ``(device_index, stream_ptr)`` unless a caller-owned ``workspace`` is passed.
    """
    if not fc1_swiglu_a3_supported(x, w_paired):
        raise RuntimeError(
            "fc1_swiglu_a3 requires Ascend A3 with compiled libminimax_h3_a3_fc1.so and packed L0A ZZ weights"
        )
    m_dim, k_dim = int(x.shape[0]), int(x.shape[1])
    blocks_n = int(w_paired.shape[2])
    tn_w = 224 if blocks_n == 14 else 256
    n_half = int(w_paired.shape[0]) * (tn_w // 2)

    b_ptr = 0
    bias_code = 0
    if bias_paired is not None:
        if not bias_paired.is_contiguous() or bias_paired.numel() != 2 * n_half:
            raise ValueError(f"Expected contiguous bias_paired with {2 * n_half} elements")
        b_ptr = bias_paired.data_ptr()
        bias_code = _param_dtype_code(bias_paired.dtype)

    target_out_dtype = x.dtype if out_dtype is None else out_dtype
    if out is None:
        out = torch.empty((m_dim, n_half), dtype=target_out_dtype, device=x.device)
    elif not out.is_contiguous() or tuple(out.shape) != (m_dim, n_half) or out.device != x.device:
        raise ValueError(f"Invalid out tensor shape {tuple(out.shape)}, expected {(m_dim, n_half)}")

    in_code = _b16_dtype_code(x.dtype)
    out_code = _b16_dtype_code(out.dtype)
    stream = current_npu_stream_ptr(x.device)
    if workspace is None:
        workspace = get_fc1_workspace(x.device, stream=stream)
    elif not workspace.is_contiguous() or workspace.device != x.device or workspace.nbytes < _WORKSPACE_FLOATS * 4:
        raise ValueError(f"workspace must be contiguous on {x.device} with at least {_WORKSPACE_FLOATS * 4} bytes")

    lib = _get_fc1_lib()
    rc = lib.minimax_h3_a3_fc1_swiglu_launch(
        x.data_ptr(),
        w_paired.data_ptr(),
        b_ptr,
        out.data_ptr(),
        workspace.data_ptr(),
        m_dim,
        k_dim,
        n_half,
        int(num_bands),
        int(swizzle_m),
        in_code,
        out_code,
        bias_code,
        tn_w,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"minimax_h3_a3_fc1_swiglu_launch failed with rc={rc}")
    return out


__all__ = [
    "fc1_swiglu_a3",
    "fc1_swiglu_a3_supported",
    "fc1_swiglu_reference",
    "get_fc1_workspace",
    "pack_bias_fc1_paired",
    "pack_weight_fc1_paired",
]
