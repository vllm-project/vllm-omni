# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Wide FlashAttention (20-AIC / 40-AIV) pure Ascend C/CCE operator for MiniMax-H3 on Ascend A3.

Supports three pure 16-bit dense modes with FP32 accumulation (zero quantization, zero sparsity):
  - ``FP16``:            Q/K/V/O in ``torch.float16``
  - ``BF16_QK+FP16_PV``: Q/K in ``torch.bfloat16``, V in ``torch.float16``, O in ``float16``/``bfloat16``
  - ``BF16_ALL``:        Q/K/V in ``torch.bfloat16``, O in ``bfloat16``/``float16``

Uses a Static-88% + Guided Dynamic-Tail 12% work-stealing schedule across the 20 AICs to
eliminate Period-5 tail skew on long 4K diffusion sequences (e.g., ``S=16512``).
"""

from __future__ import annotations

import ctypes
import math
import threading

import torch

from ._runtime import (
    LIB_ATTN,
    current_npu_stream_ptr,
    is_ascend_a3_supported,
    load_library,
)

_STATE_LOCK = threading.Lock()
_CONFIGURED_LIBS: set[int] = set()
_WS_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}
_KV_NZ_CACHE: dict[tuple[int, int], torch.Tensor] = {}

_LAYOUT_IDS = {"BNSD": 0, "BSND": 1, "HND_NZ": 2}
_VALID_QKV_DTYPES = {
    (torch.float16, torch.float16),
    (torch.bfloat16, torch.float16),
    (torch.bfloat16, torch.bfloat16),
}
_MODE_MAP = {
    (torch.float16, torch.float16, torch.float16): 0,
    (torch.bfloat16, torch.float16, torch.float16): 1,
    (torch.bfloat16, torch.float16, torch.bfloat16): 2,
    (torch.bfloat16, torch.bfloat16, torch.bfloat16): 3,
    (torch.bfloat16, torch.bfloat16, torch.float16): 4,
}


def _get_attn_lib() -> ctypes.CDLL:
    lib = load_library(LIB_ATTN)
    lib_id = id(lib)
    if lib_id not in _CONFIGURED_LIBS:
        with _STATE_LOCK:
            if lib_id not in _CONFIGURED_LIBS:
                vp, i32, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
                lib.minimax_h3_a3_attn_workspace_bytes.argtypes = [i32]
                lib.minimax_h3_a3_attn_workspace_bytes.restype = ctypes.c_uint64
                lib.minimax_h3_a3_attn_kv_nz_bytes.argtypes = [i32, i32, i32]
                lib.minimax_h3_a3_attn_kv_nz_bytes.restype = ctypes.c_uint64
                lib.minimax_h3_a3_flash_attn_launch.argtypes = [vp] * 6 + [i32] * 4 + [f32] + [i32] * 3 + [vp]
                lib.minimax_h3_a3_flash_attn_launch.restype = ctypes.c_int
                lib.minimax_h3_a3_flash_attn_launch_nz.argtypes = [vp] * 5 + [i32] * 4 + [f32] + [i32] * 4 + [vp]
                lib.minimax_h3_a3_flash_attn_launch_nz.restype = ctypes.c_int
                _CONFIGURED_LIBS.add(lib_id)
    return lib


def _get_workspace(
    device: torch.device,
    num_aics: int,
    lib: ctypes.CDLL,
    stream: int | None = None,
) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else int(torch.npu.current_device())
    stream_key = int(current_npu_stream_ptr(device)) if stream is None else int(stream)
    key = (dev_idx, stream_key, num_aics)
    ws = _WS_CACHE.get(key)
    if ws is not None:
        return ws
    with _STATE_LOCK:
        ws = _WS_CACHE.get(key)
        if ws is None:
            req_bytes = int(lib.minimax_h3_a3_attn_workspace_bytes(num_aics))
            ws = torch.zeros((req_bytes,), dtype=torch.uint8, device=device)
            _WS_CACHE[key] = ws
        return ws


def _get_kv_nz_workspace(
    device: torch.device,
    batch: int,
    heads: int,
    used_seqlen: int,
    lib: ctypes.CDLL,
    stream: int | None = None,
) -> torch.Tensor | None:
    req_bytes = int(lib.minimax_h3_a3_attn_kv_nz_bytes(batch, heads, used_seqlen))
    if req_bytes == 0:
        return None
    dev_idx = device.index if device.index is not None else int(torch.npu.current_device())
    stream_key = int(current_npu_stream_ptr(device)) if stream is None else int(stream)
    key = (dev_idx, stream_key)
    buf = _KV_NZ_CACHE.get(key)
    if buf is not None and buf.numel() >= req_bytes:
        return buf
    with _STATE_LOCK:
        buf = _KV_NZ_CACHE.get(key)
        if buf is None or buf.numel() < req_bytes:
            buf = torch.empty((req_bytes,), dtype=torch.uint8, device=device)
            _KV_NZ_CACHE[key] = buf
        return buf


def _parse_layout(layout: str) -> int:
    layout_id = _LAYOUT_IDS.get(layout.upper())
    if layout_id is None:
        raise ValueError(f"Unsupported layout '{layout}' (expected 'BNSD', 'BSND', or 'HND_NZ')")
    return layout_id


def _resolve_out_dtype(
    q_dtype: torch.dtype,
    v_dtype: torch.dtype,
    out: torch.Tensor | None,
    forced_mode: int,
) -> torch.dtype:
    if out is not None:
        return out.dtype
    if forced_mode in (2, 3) or (forced_mode < 0 and q_dtype == torch.bfloat16 and v_dtype == torch.bfloat16):
        return torch.bfloat16
    return torch.float16


def _resolve_mode(q_dtype: torch.dtype, v_dtype: torch.dtype, out_dtype: torch.dtype) -> int:
    mode = _MODE_MAP.get((q_dtype, v_dtype, out_dtype))
    if mode is None:
        raise ValueError(f"Unsupported q/v/out dtypes ({q_dtype}, {v_dtype}, {out_dtype})")
    return mode


def flash_attn_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    layout: str = "BNSD",
) -> bool:
    """Return True if the Ascend A3 Wide FlashAttention CCE kernel can execute ``(q, k, v)``."""
    if not is_ascend_a3_supported(q.device, lib_name=LIB_ATTN):
        return False
    if q.device != k.device or q.device != v.device:
        return False
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        return False
    if q.dtype != k.dtype or (q.dtype, v.dtype) not in _VALID_QKV_DTYPES:
        return False
    layout_id = _LAYOUT_IDS.get(layout.upper())
    if layout_id is None:
        return False
    if layout_id == 2:
        return q.ndim == 4 and int(q.shape[-1]) == 128
    return q.ndim == 4 and q.shape == k.shape == v.shape and int(q.shape[-1]) == 128


def flash_attn_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    used_seqlen: int = -1,
    scale: float = 0.0,
    layout: str = "BNSD",
    out_bsnd: bool = False,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Conservative FP32-accumulated PyTorch reference matching the A3 kernel contract."""
    layout_id = _parse_layout(layout)
    if layout_id == 2:
        raise ValueError("Reference fallback expects 'BNSD' or 'BSND' layout")
    if layout_id == 1:
        q_b = q.transpose(1, 2)
        k_b = k.transpose(1, 2)
        v_b = v.transpose(1, 2)
    else:
        q_b, k_b, v_b = q, k, v

    batch, heads, seq_len, head_dim = q_b.shape
    eff_used = seq_len if used_seqlen < 0 else int(used_seqlen)
    if eff_used < 0 or eff_used > seq_len:
        raise ValueError(f"used_seqlen={eff_used} out of range [0, {seq_len}]")
    eff_scale = (1.0 / math.sqrt(float(head_dim))) if scale == 0.0 else float(scale)

    target_dtype = out_dtype if out_dtype is not None else _resolve_out_dtype(q.dtype, v.dtype, out, -1)
    res_bnsd = torch.zeros((batch, heads, seq_len, head_dim), dtype=torch.float32, device=q.device)
    if eff_used > 0:
        qf = q_b[:, :, :eff_used, :].float()
        kf = k_b[:, :, :eff_used, :].float()
        vf = v_b[:, :, :eff_used, :].float()
        q_chunk = 512
        for start in range(0, eff_used, q_chunk):
            end = min(start + q_chunk, eff_used)
            scores = torch.matmul(qf[:, :, start:end, :], kf.transpose(-2, -1)) * eff_scale
            probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
            res_bnsd[:, :, start:end, :] = torch.matmul(probs, vf)

    emit_bsnd = (layout_id == 1) or (layout_id == 0 and out_bsnd)
    result = res_bnsd.transpose(1, 2).contiguous() if emit_bsnd else res_bnsd
    result = result.to(target_dtype)
    if out is not None:
        out.copy_(result)
        return out
    return result


def _launch_cce(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    used_seqlen: int,
    scale: float,
    layout: str,
    num_aics: int,
    out: torch.Tensor | None,
    forced_mode: int,
    high_prec_s: bool = False,
    out_bsnd: bool = False,
) -> torch.Tensor:
    layout_id = _parse_layout(layout)
    launch_layout_id = 3 if (out_bsnd and layout_id == 0) else layout_id
    if layout_id != 2:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("q, k, v must be 4D tensors")
        if q.shape != k.shape or q.shape != v.shape:
            raise ValueError("q, k, v must have identical shapes")
    elif q.ndim != 4:
        raise ValueError("q must be a 4D BNSD tensor for layout='HND_NZ'")

    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("q, k, v must be contiguous")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, v must be on the same NPU device")

    batch = int(q.shape[0])
    heads = int(q.shape[1] if layout_id != 1 else q.shape[2])
    seq_len = int(q.shape[2] if layout_id != 1 else q.shape[1])
    head_dim = int(q.shape[3])
    if head_dim != 128:
        raise ValueError(f"Only head_dim=128 is supported, got {head_dim}")

    eff_used = seq_len if used_seqlen < 0 else int(used_seqlen)
    if eff_used < 0 or eff_used > seq_len:
        raise ValueError(f"used_seqlen={eff_used} out of range [0, {seq_len}]")
    eff_scale = (1.0 / math.sqrt(float(head_dim))) if scale == 0.0 else float(scale)

    if q.dtype != k.dtype or (q.dtype, v.dtype) not in _VALID_QKV_DTYPES:
        raise ValueError(f"Unsupported q/k/v dtypes ({q.dtype}, {k.dtype}, {v.dtype})")

    expected_shape = (
        (batch, seq_len, heads, head_dim) if launch_layout_id in (1, 3) else (batch, heads, seq_len, head_dim)
    )
    if out is None:
        out_dtype = _resolve_out_dtype(q.dtype, v.dtype, None, forced_mode)
        out = torch.empty(expected_shape, dtype=out_dtype, device=q.device)
    elif not out.is_contiguous() or tuple(out.shape) != expected_shape or out.device != q.device:
        raise ValueError(f"out must be contiguous with shape {expected_shape} on {q.device}, got {tuple(out.shape)}")

    mode = _resolve_mode(q.dtype, v.dtype, out.dtype)
    if forced_mode >= 0 and mode != forced_mode:
        raise ValueError(f"Tensor dtypes (mode={mode}) do not match forced mode={forced_mode}")

    aics = int(num_aics) if num_aics > 0 else 20
    lib = _get_attn_lib()
    stream = current_npu_stream_ptr(q.device)
    ws = _get_workspace(q.device, aics, lib, stream=stream)
    kv_nz_ws = None if layout_id == 2 else _get_kv_nz_workspace(q.device, batch, heads, eff_used, lib, stream=stream)
    kv_nz_ptr = 0 if kv_nz_ws is None else kv_nz_ws.data_ptr()

    launch_mode = mode | (0x10 if high_prec_s else 0)
    rc = lib.minimax_h3_a3_flash_attn_launch(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        out.data_ptr(),
        ws.data_ptr(),
        kv_nz_ptr,
        batch,
        heads,
        seq_len,
        eff_used,
        eff_scale,
        launch_mode,
        launch_layout_id,
        aics,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"minimax_h3_a3_flash_attn_launch failed with rc={rc}")
    return out


def flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    used_seqlen: int = -1,
    scale: float = 0.0,
    layout: str = "BNSD",
    num_aics: int = 20,
    out: torch.Tensor | None = None,
    high_prec_s: bool = False,
    out_bsnd: bool = False,
    fallback: bool = True,
) -> torch.Tensor:
    """Auto-dispatched dense Wide FlashAttention forward (``head_dim=128``).

    When ``fallback=True`` (default) and either the device is not Ascend A3 or
    the native library has not been compiled, transparently executes the exact
    FP32-accumulated PyTorch reference implementation.
    """
    if not flash_attn_supported(q, k, v, layout=layout):
        if not fallback:
            raise RuntimeError("Ascend A3 Wide FlashAttention kernel is unavailable for the given inputs")
        return flash_attn_reference(
            q,
            k,
            v,
            used_seqlen=used_seqlen,
            scale=scale,
            layout=layout,
            out_bsnd=out_bsnd,
            out=out,
        )
    return _launch_cce(q, k, v, used_seqlen, scale, layout, num_aics, out, -1, high_prec_s, out_bsnd)


def flash_attn_bf16_qk_fp16_pv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    used_seqlen: int = -1,
    scale: float = 0.0,
    layout: str = "BNSD",
    num_aics: int = 20,
    out: torch.Tensor | None = None,
    high_prec_s: bool = False,
    out_bsnd: bool = False,
    fallback: bool = True,
) -> torch.Tensor:
    """BF16_QK + FP16_PV Wide FlashAttention forward."""
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.float16:
        raise ValueError("flash_attn_bf16_qk_fp16_pv requires bfloat16 q/k and float16 v")
    return flash_attn_forward(
        q,
        k,
        v,
        used_seqlen=used_seqlen,
        scale=scale,
        layout=layout,
        num_aics=num_aics,
        out=out,
        high_prec_s=high_prec_s,
        out_bsnd=out_bsnd,
        fallback=fallback,
    )


def flash_attn_bf16_all(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    used_seqlen: int = -1,
    scale: float = 0.0,
    layout: str = "BNSD",
    num_aics: int = 20,
    out: torch.Tensor | None = None,
    high_prec_s: bool = False,
    out_bsnd: bool = False,
    fallback: bool = True,
) -> torch.Tensor:
    """Full BF16 Wide FlashAttention (BF16 Q/K/V, FP32 accumulation)."""
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("flash_attn_bf16_all requires bfloat16 q, k, and v")
    return flash_attn_forward(
        q,
        k,
        v,
        used_seqlen=used_seqlen,
        scale=scale,
        layout=layout,
        num_aics=num_aics,
        out=out,
        high_prec_s=high_prec_s,
        out_bsnd=out_bsnd,
        fallback=fallback,
    )


def pack_bnsd_to_hnd_nz(
    x: torch.Tensor,
    *,
    used_seqlen: int = -1,
    scale: float = 1.0,
) -> torch.Tensor:
    """Pack BNSD ``[B, H, S, 128]`` into Ascend A3 ``HND_NZ`` ``[B*H, tiles, 8, 128, 16]``."""
    batch, heads, seq_len, head_dim = x.shape
    if head_dim != 128:
        raise ValueError(f"Expected head_dim=128, got {head_dim}")
    eff_used = seq_len if used_seqlen < 0 else int(used_seqlen)
    num_tiles = (eff_used + 127) // 128
    pad_s = num_tiles * 128
    x_f = x[:, :, :eff_used, :]
    if scale != 1.0:
        x_f = (x_f.float() * float(scale)).to(x.dtype)
    if pad_s > eff_used:
        pad = torch.zeros((batch, heads, pad_s - eff_used, head_dim), dtype=x.dtype, device=x.device)
        x_f = torch.cat([x_f, pad], dim=2)
    return x_f.reshape(batch * heads, num_tiles, 128, 8, 16).permute(0, 1, 3, 2, 4).contiguous()


def flash_attn_nz_to_bsnd(
    q_nz: torch.Tensor,
    k_nz: torch.Tensor,
    v_nz: torch.Tensor,
    batch: int,
    heads: int,
    seq_len: int,
    *,
    used_seqlen: int = -1,
    scale: float = 1.0,
    out: torch.Tensor | None = None,
    q_is_nz: bool = True,
    out_bsnd: bool = True,
    out_dtype: torch.dtype | None = None,
    num_aics: int = 20,
    high_prec_s: bool = False,
) -> torch.Tensor:
    """Zero-PackQKV Wide FlashAttention consuming pre-packed ``HND_NZ`` inputs.

    Raises ``RuntimeError`` when unsupported; scratch is cached per ``(device, stream)``.
    """
    if not is_ascend_a3_supported(q_nz.device, lib_name=LIB_ATTN):
        raise RuntimeError("flash_attn_nz_to_bsnd requires Ascend A3 with compiled libminimax_h3_a3_attn.so")
    if not (q_nz.is_contiguous() and k_nz.is_contiguous() and v_nz.is_contiguous()):
        raise ValueError("q_nz, k_nz, v_nz must be contiguous")
    if q_nz.device != k_nz.device or q_nz.device != v_nz.device:
        raise ValueError("q_nz, k_nz, v_nz must be on the same NPU device")
    if q_nz.dtype != k_nz.dtype or (q_nz.dtype, v_nz.dtype) not in _VALID_QKV_DTYPES:
        raise ValueError(f"Unsupported q_nz/k_nz/v_nz dtypes ({q_nz.dtype}, {k_nz.dtype}, {v_nz.dtype})")

    eff_used = seq_len if used_seqlen < 0 else int(used_seqlen)
    if eff_used < 0 or eff_used > seq_len:
        raise ValueError(f"used_seqlen={eff_used} out of range [0, {seq_len}]")

    out_shape = (int(batch), int(seq_len), int(heads), 128) if out_bsnd else (int(batch), int(heads), int(seq_len), 128)
    if out is None:
        dt = out_dtype if out_dtype is not None else (torch.bfloat16 if q_nz.dtype == torch.bfloat16 else torch.float16)
        out = torch.empty(out_shape, dtype=dt, device=q_nz.device)
    elif not out.is_contiguous() or tuple(out.shape) != out_shape or out.device != q_nz.device:
        raise ValueError(f"out must be contiguous with shape {out_shape}, got {tuple(out.shape)}")

    mode = _resolve_mode(q_nz.dtype, v_nz.dtype, out.dtype)

    aics = int(num_aics) if num_aics > 0 else 20
    lib = _get_attn_lib()
    stream = current_npu_stream_ptr(q_nz.device)
    ws = _get_workspace(q_nz.device, aics, lib, stream=stream)
    launch_mode = mode | (0x10 if high_prec_s else 0)
    rc = lib.minimax_h3_a3_flash_attn_launch_nz(
        q_nz.data_ptr(),
        k_nz.data_ptr(),
        v_nz.data_ptr(),
        out.data_ptr(),
        ws.data_ptr(),
        int(batch),
        int(heads),
        int(seq_len),
        eff_used,
        float(scale),
        launch_mode,
        1 if q_is_nz else 0,
        1 if out_bsnd else 0,
        aics,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"minimax_h3_a3_flash_attn_launch_nz failed with rc={rc}")
    return out


__all__ = [
    "flash_attn_bf16_all",
    "flash_attn_bf16_qk_fp16_pv",
    "flash_attn_forward",
    "flash_attn_nz_to_bsnd",
    "flash_attn_reference",
    "flash_attn_supported",
    "pack_bnsd_to_hnd_nz",
]
