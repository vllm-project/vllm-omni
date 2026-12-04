# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tile-first AITER grouped BF16 attention for MiniMax-H3 on eight gfx950 GPUs."""

import ctypes
import ctypes.util
import hashlib
import os
import struct
from functools import lru_cache
from importlib import resources
from threading import Lock

import torch

from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl

SHAPE = (1, 37760, 7, 128)
CUTS = (37746, 37747, 37748, 37749, 37750, 37751, 37753, 37755, 37757)
# https://github.com/ROCm/aiter/blob/50bfa78d/hsa/gfx950/fmha_v3_fwd/fwd_hd128_bf16_group.co
_STOCK_SHA = "c64e27c2a14a22eac8d841dc16ea67d29a7bedfd674e4cfc81a67c5c892294c1"
_SCHEDULED_SHA = "c04afb7b5e38f0933fad59b797df3d3ea6cdbb85663938442e974b390b011880"
_Plan = tuple[ctypes.CDLL, ctypes.c_void_p, ctypes.c_void_p]
_PLANS: dict[tuple[int, torch.device], _Plan | None] = {}
_LOAD_LOCK = Lock()


def _with_tile_first_grid(original: bytes) -> bytes | None:
    """Swap head/tile workgroup IDs in the uniquely hashed released kernel.

    The hash identifies the symbol, ISA, free s40 temporary and kernarg ABI.
    Its three prologue self-moves precede every use of s2/s3/s4.
    """
    if hashlib.sha256(original).hexdigest() != _STOCK_SHA:
        return None

    def s_mov_b32(dst: int, src: int) -> bytes:
        return struct.pack("<I", 0xBE800000 | dst << 16 | src)

    previous = s_mov_b32(2, 2) + s_mov_b32(3, 3) + s_mov_b32(4, 4)
    moved = s_mov_b32(40, 2) + s_mov_b32(2, 4) + s_mov_b32(4, 40)
    scheduled = original.replace(previous, moved, 1)
    return scheduled if hashlib.sha256(scheduled).hexdigest() == _SCHEDULED_SHA else None


@lru_cache(maxsize=1)
def _code_object() -> bytes | None:
    """Read the wheel catalog, declining source installs without that resource."""
    try:
        image = resources.files("aiter_meta").joinpath("hsa/gfx950/fmha_v3_fwd/fwd_hd128_bf16_group.co")
        return _with_tile_first_grid(image.read_bytes())
    except (ImportError, OSError):
        return None


class _Slot(ctypes.Union):
    """One 16-byte argument slot in AITER fmha_fwd_v3_args."""

    _fields_ = [
        ("pointer", ctypes.c_void_p),
        ("u32", ctypes.c_uint32),
        ("f32", ctypes.c_float),
        ("pad", ctypes.c_byte * 16),
    ]


class _Args(ctypes.Structure):
    _fields_ = [
        (name, _Slot)
        for name in (
            "o q k v lse scale seq_len seq_stride tile_stride head_stride batch_stride gqa "
            "k_seq_stride k_head_stride k_batch_stride options emit_lse kv_seq_len qk_dim v_dim heads "
            "v_seq_stride v_head_stride v_batch_stride o_seq_stride o_head_stride o_batch_stride "
            "q_bounds k_bounds lse_head_stride padded_q_bounds padded_k_bounds "
            "q_descale k_descale v_descale q_descale_bs q_descale_hs k_descale_bs "
            "k_descale_hs v_descale_bs v_descale_hs"
        ).split()
    ]


@lru_cache(maxsize=1)
def _layout_args() -> _Args:
    """Build grouped-attention arguments without masking or dropout."""
    args = _Args()
    args.scale.f32 = 128**-0.5
    args.seq_len.u32 = args.kv_seq_len.u32 = SHAPE[1]
    args.heads.u32 = SHAPE[2]
    args.qk_dim.u32 = args.v_dim.u32 = SHAPE[3]
    args.seq_stride.u32 = args.k_seq_stride.u32 = args.v_seq_stride.u32 = 7 * 128 * 2
    args.head_stride.u32 = args.k_head_stride.u32 = args.v_head_stride.u32 = 128 * 2
    args.tile_stride.u32 = 256 * (7 * 128 * 2)
    args.o_seq_stride.u32, args.o_head_stride.u32 = 7 * 128 * 2, 128 * 2
    args.gqa.u32 = 1
    args.options.u32 = 5
    return args


@lru_cache(maxsize=1)
def _hip() -> ctypes.CDLL | None:
    ptr = ctypes.c_void_p
    u = ctypes.c_uint
    try:
        lib = ctypes.CDLL(ctypes.util.find_library("amdhip64") or "libamdhip64.so")
        lib.hipModuleLoadData.argtypes = [ctypes.POINTER(ptr), ptr]
        lib.hipModuleGetFunction.argtypes = [ctypes.POINTER(ptr), ptr, ctypes.c_char_p]
        lib.hipModuleUnload.argtypes = [ptr]
        lib.hipModuleLaunchKernel.argtypes = [ptr, u, u, u, u, u, u, u, ptr, ptr, ctypes.POINTER(ptr)]
    except (OSError, AttributeError):
        return None
    return lib


def _load() -> _Plan | None:
    """Load a module retained by the device plan cache through graph replays."""
    image = _code_object()
    lib = _hip()
    if image is None or lib is None:
        return None
    mod = ctypes.c_void_p()
    fn = ctypes.c_void_p()
    if lib.hipModuleLoadData(ctypes.byref(mod), image):
        return None
    if lib.hipModuleGetFunction(ctypes.byref(fn), mod, b"_ZN5aiter25fmha_fwd_hd128_bf16_groupE"):
        lib.hipModuleUnload(mod)
        return None
    return lib, mod, fn


def try_grouped_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bounds: torch.Tensor, cut: int
) -> torch.Tensor | None:
    """Use the packed caller's original device bounds, in either segment order."""
    if torch.version.hip is None or q.device.type != "cuda" or torch.compiler.is_compiling():
        return None
    if (
        type(cut) is not int
        or cut not in CUTS
        or torch.is_grad_enabled()
        or torch.are_deterministic_algorithms_enabled()
    ):
        return None
    if any(
        t.layout != torch.strided
        or t.shape != SHAPE
        or t.dtype != torch.bfloat16
        or t.device != q.device
        or not t.is_contiguous()
        or t.is_neg()
        or t.is_conj()
        or t.requires_grad
        or t.data_ptr() % 16
        for t in (q, k, v)
    ):
        return None
    if (
        bounds.device != q.device
        or bounds.layout != torch.strided
        or bounds.dtype != torch.int32
        or bounds.shape != (3,)
        or not bounds.is_contiguous()
        or bounds.is_neg()
        or bounds.data_ptr() % 4
    ):
        return None
    with torch.accelerator.device_index(q.device.index):
        device_module = torch.get_device_module(q.device)
        device_key = os.getpid(), q.device
        if device_key not in _PLANS:
            if device_module.is_current_stream_capturing():
                return None
            with _LOAD_LOCK:
                if device_key not in _PLANS:
                    arch = device_module.get_device_properties(q.device).gcnArchName.split(":")[0]
                    _PLANS[device_key] = _load() if arch == "gfx950" else None
        plan = _PLANS[device_key]
        if plan is None:
            return None
        lib, _, fn = plan
        stream = device_module.current_stream(q.device)
        out = torch.empty_like(q)
        args = _Args.from_buffer_copy(_layout_args())
        args.o.pointer = out.data_ptr()
        args.q.pointer, args.k.pointer, args.v.pointer = q.data_ptr(), k.data_ptr(), v.data_ptr()
        args.q_bounds.pointer = args.padded_q_bounds.pointer = bounds.data_ptr()
        args.k_bounds.pointer = args.padded_k_bounds.pointer = bounds.data_ptr()
        size = ctypes.c_size_t(ctypes.sizeof(args))
        extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(args), 2, ctypes.addressof(size), 3)
        rc = lib.hipModuleLaunchKernel(fn, 148, 2, 7, 512, 1, 1, 0, stream.cuda_stream, None, extra)
        if rc:
            raise RuntimeError(f"Launching MiniMax-H3 perm210 attention failed with HIP status {rc}")
        for t in (q, k, v, bounds):
            t.record_stream(stream)
        return out


class MiniMaxH3TileFirstFlashImpl(FlashAttentionImpl):
    def _forward_varlen_packed(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> torch.Tensor:
        if (
            self._kernel_variant == "aiter"
            and not (self.causal or self.is_cross_attn or self.fa_deterministic)
            and self.softmax_scale == 128**-0.5
            and cu_seqlens_q is cu_seqlens_k
            and type(max_seqlen_q) is int
            and type(max_seqlen_k) is int
            and max_seqlen_q == max_seqlen_k
        ):
            result = try_grouped_attention(query, key, value, cu_seqlens_q, max_seqlen_q)
            if result is not None:
                return result
        return super()._forward_varlen_packed(
            query,
            key,
            value,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
        )
