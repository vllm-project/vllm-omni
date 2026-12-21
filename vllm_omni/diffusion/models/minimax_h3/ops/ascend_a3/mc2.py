# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Cross-Process SIO IPC MC2 (OutProj, FC2, P2P Reduce + Residual/Norm/AdaLN) for Ascend A3.

Pure 16-bit BF16 dense GEMM with FP32 accumulation, hardware peer-first SIO dual-push
AllReduce (zero HCCL dependency), and fused FP32 Residual + RMSNorm/LayerNorm + AdaLN.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import signal
import threading
import weakref

import torch

from ._runtime import (
    LIB_MC2,
    current_npu_stream_ptr,
    is_ascend_a3_supported,
    load_library,
)

MODE_RMSNORM_ADALN = 0
MODE_LAYERNORM_ADALN = 1
MODE_PURE_AR_RES = 2


class _Mc2EpilogueParams(ctypes.Structure):
    _fields_ = [
        ("residual_ptr", ctypes.c_uint64),
        ("bias_ptr", ctypes.c_uint64),
        ("gate_ptr", ctypes.c_uint64),
        ("gamma_ptr", ctypes.c_uint64),
        ("scale_ptr", ctypes.c_uint64),
        ("shift_ptr", ctypes.c_uint64),
        ("out_hidden_ptr", ctypes.c_uint64),
        ("out_mod_ptr", ctypes.c_uint64),
        ("gate_stride", ctypes.c_int64),
        ("scale_stride", ctypes.c_int64),
        ("shift_stride", ctypes.c_int64),
        ("eps", ctypes.c_float),
        ("mode", ctypes.c_int32),
        ("n_text", ctypes.c_int64),
    ]


class _Mc2CtxInfo(ctypes.Structure):
    _fields_ = [
        ("is_closed", ctypes.c_int32),
        ("is_sio", ctypes.c_int32),
        ("rank", ctypes.c_int32),
        ("world_size", ctypes.c_int32),
        ("local_device", ctypes.c_int32),
        ("peer_device", ctypes.c_int32),
        ("local_phy_id", ctypes.c_int32),
        ("peer_phy_id", ctypes.c_int32),
    ]


_STATE_LOCK = threading.Lock()
_CONFIGURED_LIBS: set[int] = set()
_ACTIVE_CONTEXTS: weakref.WeakSet[SioIpcContext] = weakref.WeakSet()
_CLEANUP_REGISTERED = False


def _get_mc2_lib() -> ctypes.CDLL:
    lib = load_library(LIB_MC2)
    lib_id = id(lib)
    if lib_id not in _CONFIGURED_LIBS:
        with _STATE_LOCK:
            if lib_id not in _CONFIGURED_LIBS:
                vp, i32, i64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64
                ep_p = ctypes.POINTER(_Mc2EpilogueParams)

                lib.minimax_h3_a3_mc2_last_error.argtypes = []
                lib.minimax_h3_a3_mc2_last_error.restype = ctypes.c_char_p
                lib.minimax_h3_a3_mc2_ctx_create.argtypes = [i32] * 4 + [ctypes.c_char_p, i64, ctypes.c_double]
                lib.minimax_h3_a3_mc2_ctx_create.restype = vp
                lib.minimax_h3_a3_mc2_ctx_close.argtypes = [vp, i32]
                lib.minimax_h3_a3_mc2_ctx_close.restype = None
                lib.minimax_h3_a3_mc2_ctx_destroy.argtypes = [vp]
                lib.minimax_h3_a3_mc2_ctx_destroy.restype = None
                lib.minimax_h3_a3_mc2_ctx_get_info.argtypes = [vp, ctypes.POINTER(_Mc2CtxInfo)]
                lib.minimax_h3_a3_mc2_ctx_get_info.restype = i32

                gemm_args = [vp] * 3 + [i64] * 3 + [ep_p, i32, i32, i32, vp]
                lib.minimax_h3_a3_outproj_mc2_tp2.argtypes = gemm_args
                lib.minimax_h3_a3_outproj_mc2_tp2.restype = i32
                lib.minimax_h3_a3_fc2_mc2_tp2.argtypes = gemm_args
                lib.minimax_h3_a3_fc2_mc2_tp2.restype = i32

                lib.minimax_h3_a3_p2p_reduce_add_rms_tp2.argtypes = [vp, vp, i64, i64, ep_p, i32, vp]
                lib.minimax_h3_a3_p2p_reduce_add_rms_tp2.restype = i32
                _CONFIGURED_LIBS.add(lib_id)
    return lib


def _last_err(lib: ctypes.CDLL) -> str:
    msg = lib.minimax_h3_a3_mc2_last_error()
    return msg.decode("utf-8", errors="replace") if msg else "unknown error"


def _cleanup_all_contexts() -> None:
    for ctx in list(_ACTIVE_CONTEXTS):
        try:
            ctx.close(sync_device=False)
        except Exception:
            pass


def _register_cleanup_hooks() -> None:
    global _CLEANUP_REGISTERED
    if _CLEANUP_REGISTERED:
        return
    _CLEANUP_REGISTERED = True
    atexit.register(_cleanup_all_contexts)


def mc2_a3_supported(device: torch.device | str | None = None) -> bool:
    """Return True if Ascend A3 MC2 SIO IPC kernels are available on ``device``."""
    return is_ascend_a3_supported(device, lib_name=LIB_MC2)


class SioIpcContext:
    """Cross-process Ascend A3 SIO P2P IPC context for dual-die TP=2.

    Raises ``RuntimeError`` when ``mc2_a3_supported()`` is False; callers must
    check ``mc2_a3_supported()`` to select a fallback communication path.
    """

    def __init__(
        self,
        rank: int,
        world_size: int = 2,
        local_device: int | None = None,
        peer_device: int | None = None,
        session_id: str = "default",
        ipc_buf_mb: int = 384,
        timeout_sec: float = 30.0,
    ) -> None:
        if world_size != 2 or rank not in (0, 1):
            raise ValueError(
                f"SioIpcContext requires world_size==2 and rank in {{0,1}}, got rank={rank}, world_size={world_size}"
            )
        if local_device is None:
            local_device = int(torch.npu.current_device())
        if peer_device is None:
            peer_device = 1 - local_device
        if not mc2_a3_supported(torch.device("npu", local_device)):
            raise RuntimeError("SioIpcContext requires Ascend A3 with compiled libminimax_h3_a3_mc2.so")

        self._lib = _get_mc2_lib()
        self._handle = self._lib.minimax_h3_a3_mc2_ctx_create(
            int(rank),
            int(world_size),
            int(local_device),
            int(peer_device),
            str(session_id).encode("utf-8"),
            int(ipc_buf_mb),
            float(timeout_sec),
        )
        if not self._handle:
            raise RuntimeError(f"SioIpcContext init failed: {_last_err(self._lib)}")
        _register_cleanup_hooks()
        _ACTIVE_CONTEXTS.add(self)

    def _info(self) -> _Mc2CtxInfo:
        info = _Mc2CtxInfo()
        if self._handle:
            self._lib.minimax_h3_a3_mc2_ctx_get_info(self._handle, ctypes.byref(info))
        else:
            info.is_closed = 1
        return info

    def close(self, *, sync_device: bool = False) -> None:
        if getattr(self, "_handle", None):
            self._lib.minimax_h3_a3_mc2_ctx_close(self._handle, 1 if sync_device else 0)

    def __enter__(self) -> SioIpcContext:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close(sync_device=False)

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._handle = None
            try:
                self._lib.minimax_h3_a3_mc2_ctx_destroy(handle)
            except Exception:
                pass

    @property
    def is_closed(self) -> bool:
        return bool(self._info().is_closed)

    @property
    def is_sio(self) -> bool:
        return bool(self._info().is_sio)

    @property
    def rank(self) -> int:
        return int(self._info().rank)

    @property
    def world_size(self) -> int:
        return int(self._info().world_size)

    @property
    def local_device(self) -> int:
        return int(self._info().local_device)

    @property
    def peer_device(self) -> int:
        return int(self._info().peer_device)

    @property
    def local_phy_id(self) -> int:
        return int(self._info().local_phy_id)

    @property
    def peer_phy_id(self) -> int:
        return int(self._info().peer_phy_id)


def install_sigterm_handler() -> None:
    """Install a SIGTERM handler that releases SIO IPC handles cleanly."""
    prev_handler = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum, frame):
        _cleanup_all_contexts()
        if callable(prev_handler) and prev_handler not in (signal.SIG_DFL, signal.SIG_IGN):
            prev_handler(signum, frame)
        else:
            os._exit(128 + signum)

    signal.signal(signal.SIGTERM, _on_sigterm)


def pack_mc2_weight_nz(weight: torch.Tensor) -> torch.Tensor:
    """Losslessly pack a 2D ``[N, K]`` BF16 weight into native ``FRACTAL_NZ`` panels.

    Output shape is ``[N // 256, K // 16, 16, 16, 16]`` (identical byte footprint).
    """
    if weight.dtype != torch.bfloat16 or weight.ndim != 2:
        raise ValueError(f"pack_mc2_weight_nz requires 2D bfloat16 [N, K], got {weight.dtype} {tuple(weight.shape)}")
    n_dim, k_dim = int(weight.size(0)), int(weight.size(1))
    if (n_dim % 256) != 0 or (k_dim % 256) != 0:
        raise ValueError(f"pack_mc2_weight_nz requires N and K divisible by 256, got ({n_dim}, {k_dim})")
    return weight.contiguous().view(n_dim // 256, 16, 16, k_dim // 16, 16).permute(0, 3, 1, 2, 4).contiguous()


def _expand_2seg_param(param: torch.Tensor | None, m_dim: int, n_dim: int, n_text: int) -> torch.Tensor | None:
    if param is None:
        return None
    if n_text > 0 and param.ndim == 2 and tuple(param.shape) == (2, n_dim):
        out = torch.empty((m_dim, n_dim), dtype=param.dtype, device=param.device)
        out[:n_text] = param[0]
        out[n_text:] = param[1]
        return out
    return param


def mc2_epilogue_reference(
    y_rank0: torch.Tensor,
    y_rank1: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    gamma: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    eps: float = 1e-6,
    mode: int = MODE_RMSNORM_ADALN,
    n_text: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-accumulated PyTorch reference for the fused MC2 TP=2 epilogue."""
    m_dim, n_dim = int(y_rank0.shape[0]), int(y_rank0.shape[1])
    gate_exp = _expand_2seg_param(gate, m_dim, n_dim, n_text)
    scale_exp = _expand_2seg_param(scale, m_dim, n_dim, n_text)
    shift_exp = _expand_2seg_param(shift, m_dim, n_dim, n_text)

    h = y_rank0.float() + y_rank1.float()
    if bias is not None:
        h = h + bias.float()
    if gate_exp is not None:
        h = h * gate_exp.float()
    if residual is not None:
        h = h + residual.float()
    out_hidden = h.to(torch.bfloat16)
    if mode == MODE_PURE_AR_RES:
        return out_hidden

    if mode == MODE_RMSNORM_ADALN:
        normed = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    elif mode == MODE_LAYERNORM_ADALN:
        centered = h - h.mean(dim=-1, keepdim=True)
        normed = centered * torch.rsqrt(centered.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    else:
        raise ValueError(f"Unsupported MC2 epilogue mode={mode}")

    if gamma is not None:
        normed = normed * gamma.float()
    if scale_exp is not None:
        normed = normed * (1.0 + scale_exp.float())
    if shift_exp is not None:
        normed = normed + shift_exp.float()
    return out_hidden, normed.to(torch.bfloat16)


def _check_opt_bf16(t: torch.Tensor | None, name: str) -> int:
    if t is None:
        return 0
    if t.dtype != torch.bfloat16 or not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous bfloat16")
    return t.data_ptr()


def _mod_stride(t: torch.Tensor | None, m_dim: int, n_dim: int, name: str, n_text: int = 0) -> int:
    if t is None:
        return 0
    numel = t.numel()
    if numel == n_dim:
        return 0
    if n_text > 0 and numel == 2 * n_dim:
        return -1
    if numel == m_dim * n_dim:
        return n_dim
    raise ValueError(f"{name} numel={numel} invalid for M={m_dim}, N={n_dim}, n_text={n_text}")


def _make_ep(
    m_dim: int,
    n_dim: int,
    residual: torch.Tensor | None,
    bias: torch.Tensor | None,
    gate: torch.Tensor | None,
    gamma: torch.Tensor | None,
    scale: torch.Tensor | None,
    shift: torch.Tensor | None,
    out_hidden: torch.Tensor,
    out_mod: torch.Tensor | None,
    eps: float,
    mode: int,
    n_text: int = 0,
) -> _Mc2EpilogueParams:
    if mode not in (MODE_RMSNORM_ADALN, MODE_LAYERNORM_ADALN, MODE_PURE_AR_RES):
        raise ValueError(f"mode must be 0, 1, or 2, got {mode}")
    if n_text < 0 or n_text > m_dim:
        raise ValueError(f"n_text={n_text} out of range [0, {m_dim}]")
    if residual is not None and residual.numel() != m_dim * n_dim:
        raise ValueError(f"residual numel mismatch: {residual.numel()} vs {m_dim * n_dim}")
    if bias is not None and bias.numel() != n_dim:
        raise ValueError(f"bias numel mismatch: {bias.numel()} vs {n_dim}")
    if gamma is not None and gamma.numel() != n_dim:
        raise ValueError(f"gamma numel mismatch: {gamma.numel()} vs {n_dim}")
    return _Mc2EpilogueParams(
        residual_ptr=_check_opt_bf16(residual, "residual"),
        bias_ptr=_check_opt_bf16(bias, "bias"),
        gate_ptr=_check_opt_bf16(gate, "gate"),
        gamma_ptr=_check_opt_bf16(gamma, "gamma"),
        scale_ptr=_check_opt_bf16(scale, "scale"),
        shift_ptr=_check_opt_bf16(shift, "shift"),
        out_hidden_ptr=out_hidden.data_ptr(),
        out_mod_ptr=out_mod.data_ptr() if (mode != MODE_PURE_AR_RES and out_mod is not None) else 0,
        gate_stride=_mod_stride(gate, m_dim, n_dim, "gate", n_text),
        scale_stride=_mod_stride(scale, m_dim, n_dim, "scale", n_text),
        shift_stride=_mod_stride(shift, m_dim, n_dim, "shift", n_text),
        eps=float(eps),
        mode=int(mode),
        n_text=int(n_text),
    )


def _run_gemm_mc2(
    symbol: str,
    ctx: SioIpcContext,
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None,
    bias: torch.Tensor | None,
    gate: torch.Tensor | None,
    gamma: torch.Tensor | None,
    scale: torch.Tensor | None,
    shift: torch.Tensor | None,
    eps: float,
    mode: int,
    out_hidden: torch.Tensor | None,
    out_mod: torch.Tensor | None,
    num_aic: int,
    group_m: int,
    w_is_nz: bool,
    n_text: int,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("x and weight must be bfloat16")
    if not x.is_contiguous() or not weight.is_contiguous() or x.ndim != 2:
        raise ValueError("x must be contiguous 2D [M, K] and weight must be contiguous")

    m_dim, k_dim = int(x.size(0)), int(x.size(1))
    if w_is_nz:
        if weight.ndim == 5 and tuple(weight.shape[2:]) == (16, 16, 16):
            n_dim = int(weight.size(0)) * 256
            if int(weight.size(1)) * 16 != k_dim:
                raise ValueError(f"Packed NZ weight K mismatch vs x.size(1)={k_dim}")
        elif weight.ndim == 2 and int(weight.size(1)) == k_dim:
            n_dim = int(weight.size(0))
        else:
            raise ValueError(f"Invalid packed NZ weight shape {tuple(weight.shape)}")
    else:
        if weight.ndim != 2 or int(weight.size(1)) != k_dim:
            raise ValueError(f"Expected weight [N, {k_dim}], got {tuple(weight.shape)}")
        n_dim = int(weight.size(0))

    if out_hidden is None:
        out_hidden = torch.empty((m_dim, n_dim), dtype=torch.bfloat16, device=x.device)
    if mode != MODE_PURE_AR_RES and out_mod is None:
        out_mod = torch.empty((m_dim, n_dim), dtype=torch.bfloat16, device=x.device)

    ep = _make_ep(m_dim, n_dim, residual, bias, gate, gamma, scale, shift, out_hidden, out_mod, eps, mode, n_text)
    stream = current_npu_stream_ptr(x.device)
    fn = getattr(ctx._lib, symbol)
    rc = fn(
        ctx._handle,
        x.data_ptr(),
        weight.data_ptr(),
        m_dim,
        k_dim,
        n_dim,
        ctypes.byref(ep),
        int(num_aic),
        int(group_m),
        1 if w_is_nz else 0,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"{symbol} failed (rc={rc}): {_last_err(ctx._lib)}")
    return out_hidden if mode == MODE_PURE_AR_RES else (out_hidden, out_mod)


def outproj_mc2_tp2(
    ctx: SioIpcContext,
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    gamma: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    eps: float = 1e-6,
    mode: int = MODE_RMSNORM_ADALN,
    out_hidden: torch.Tensor | None = None,
    out_mod: torch.Tensor | None = None,
    num_aic: int = 20,
    group_m: int = 6,
    w_is_nz: bool = False,
    n_text: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused TP=2 OutProj GEMM + SIO P2P AllReduce + Residual + Norm + AdaLN."""
    return _run_gemm_mc2(
        "minimax_h3_a3_outproj_mc2_tp2",
        ctx,
        x,
        weight,
        residual,
        bias,
        gate,
        gamma,
        scale,
        shift,
        eps,
        mode,
        out_hidden,
        out_mod,
        num_aic,
        group_m,
        w_is_nz,
        n_text,
    )


def fc2_mc2_tp2(
    ctx: SioIpcContext,
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    gamma: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    eps: float = 1e-6,
    mode: int = MODE_RMSNORM_ADALN,
    out_hidden: torch.Tensor | None = None,
    out_mod: torch.Tensor | None = None,
    num_aic: int = 20,
    group_m: int = 3,
    w_is_nz: bool = True,
    n_text: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused TP=2 FC2 GEMM (Zero-Idle 2-Way 64+64) + SIO P2P AllReduce + Residual + Norm + AdaLN."""
    return _run_gemm_mc2(
        "minimax_h3_a3_fc2_mc2_tp2",
        ctx,
        x,
        weight,
        residual,
        bias,
        gate,
        gamma,
        scale,
        shift,
        eps,
        mode,
        out_hidden,
        out_mod,
        num_aic,
        group_m,
        w_is_nz,
        n_text,
    )


def p2p_reduce_add_rms_tp2(
    ctx: SioIpcContext,
    local_x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    gamma: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    eps: float = 1e-6,
    mode: int = MODE_RMSNORM_ADALN,
    out_hidden: torch.Tensor | None = None,
    out_norm: torch.Tensor | None = None,
    num_aiv: int = 40,
    n_text: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Pure 40-AIV zero-HCCL cross-process SIO P2P Reduce + Residual + RMSNorm/AdaLN."""
    if local_x.dtype != torch.bfloat16 or not local_x.is_contiguous() or local_x.ndim < 2:
        raise ValueError("local_x must be contiguous bfloat16 with ndim >= 2")
    d_dim = int(local_x.size(-1))
    m_dim = int(local_x.numel() // d_dim)

    if out_hidden is None:
        out_hidden = torch.empty_like(local_x)
    if mode != MODE_PURE_AR_RES and out_norm is None:
        out_norm = torch.empty_like(local_x)

    ep = _make_ep(m_dim, d_dim, residual, bias, gate, gamma, scale, shift, out_hidden, out_norm, eps, mode, n_text)
    stream = current_npu_stream_ptr(local_x.device)
    rc = ctx._lib.minimax_h3_a3_p2p_reduce_add_rms_tp2(
        ctx._handle,
        local_x.data_ptr(),
        m_dim,
        d_dim,
        ctypes.byref(ep),
        int(num_aiv),
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"minimax_h3_a3_p2p_reduce_add_rms_tp2 failed (rc={rc}): {_last_err(ctx._lib)}")
    return out_hidden if mode == MODE_PURE_AR_RES else (out_hidden, out_norm)


__all__ = [
    "MODE_LAYERNORM_ADALN",
    "MODE_PURE_AR_RES",
    "MODE_RMSNORM_ADALN",
    "SioIpcContext",
    "fc2_mc2_tp2",
    "install_sigterm_handler",
    "mc2_a3_supported",
    "mc2_epilogue_reference",
    "outproj_mc2_tp2",
    "p2p_reduce_add_rms_tp2",
    "pack_mc2_weight_nz",
]
