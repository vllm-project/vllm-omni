# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in source-built gfx950 attention for MiniMax-H3's SP8 packed layout."""

import ctypes
import ctypes.util
import os
import threading
from pathlib import Path
from typing import Protocol

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion import envs
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl

logger = init_logger(__name__)

_SHAPE = (1, 37_760, 7, 128)
_STRIDES = (896, 128, 1)
_CUTS = frozenset((37_746, 37_747, 37_748, 37_749, 37_750, 37_751, 37_753, 37_755, 37_757))
_SCALE = 128**-0.5
_SYMBOL = b"_ZN5aiter25fmha_fwd_hd128_bf16_groupE"
_MODULES: dict[tuple[int, int], "_Module | None"] = {}
_LOAD_LOCK = threading.Lock()


class _DeviceProperties(Protocol):
    gcnArchName: str  # noqa: N815


class _DeviceModule(Protocol):
    def is_current_stream_capturing(self) -> bool: ...

    def get_device_properties(self, device: torch.device) -> _DeviceProperties: ...


class _Slot(ctypes.Union):
    pointer: int | None
    integer: int
    scalar: float
    _fields_ = [
        ("pointer", ctypes.c_void_p),
        ("integer", ctypes.c_uint32),
        ("scalar", ctypes.c_float),
        ("padding", ctypes.c_byte * 16),
    ]


class _Args(ctypes.Structure):
    out: _Slot
    q: _Slot
    k: _Slot
    v: _Slot
    lse: _Slot
    scale: _Slot
    seq_len: _Slot
    seq_stride: _Slot
    tile_stride: _Slot
    head_stride: _Slot
    batch_stride: _Slot
    gqa: _Slot
    k_seq_stride: _Slot
    k_head_stride: _Slot
    k_batch_stride: _Slot
    options: _Slot
    emit_lse: _Slot
    kv_seq_len: _Slot
    qk_dim: _Slot
    v_dim: _Slot
    heads: _Slot
    v_seq_stride: _Slot
    v_head_stride: _Slot
    v_batch_stride: _Slot
    out_seq_stride: _Slot
    out_head_stride: _Slot
    out_batch_stride: _Slot
    q_bounds: _Slot
    k_bounds: _Slot
    lse_head_stride: _Slot
    padded_q_bounds: _Slot
    padded_k_bounds: _Slot
    _fields_ = [
        (name, _Slot)
        for name in (
            "out q k v lse scale seq_len seq_stride tile_stride head_stride batch_stride gqa "
            "k_seq_stride k_head_stride k_batch_stride options emit_lse kv_seq_len qk_dim v_dim heads "
            "v_seq_stride v_head_stride v_batch_stride out_seq_stride out_head_stride out_batch_stride "
            "q_bounds k_bounds lse_head_stride padded_q_bounds padded_k_bounds"
        ).split()
    ]


def _arguments() -> _Args:
    if ctypes.sizeof(_Args) != 512 or _Args.padded_k_bounds.offset != 496:
        raise RuntimeError("Unsupported SP8 attention kernel argument ABI")
    args = _Args()
    args.scale.scalar = _SCALE
    args.seq_len.integer = args.kv_seq_len.integer = 37_760
    args.seq_stride.integer = args.k_seq_stride.integer = args.v_seq_stride.integer = 896 * 2
    args.out_seq_stride.integer = 896 * 2
    args.tile_stride.integer = 256 * 896 * 2
    args.head_stride.integer = args.k_head_stride.integer = args.v_head_stride.integer = 128 * 2
    args.out_head_stride.integer = 128 * 2
    args.gqa.integer = 1
    args.options.integer = 5
    args.qk_dim.integer = args.v_dim.integer = 128
    args.heads.integer = 7
    return args


class _Module:
    def __init__(self, path: Path) -> None:
        self.api = ctypes.CDLL(ctypes.util.find_library("amdhip64") or "libamdhip64.so")
        pointer = ctypes.c_void_p
        self.api.hipModuleLoad.argtypes = [ctypes.POINTER(pointer), ctypes.c_char_p]
        self.api.hipModuleGetFunction.argtypes = [ctypes.POINTER(pointer), pointer, ctypes.c_char_p]
        self.api.hipModuleUnload.argtypes = [pointer]
        self.api.hipGetErrorString.argtypes = [ctypes.c_int]
        self.api.hipGetErrorString.restype = ctypes.c_char_p
        self.api.hipModuleLaunchKernel.argtypes = [
            pointer,
            *([ctypes.c_uint] * 7),
            pointer,
            pointer,
            ctypes.POINTER(pointer),
        ]
        self.handle, self.kernel = pointer(), pointer()
        self._check(self.api.hipModuleLoad(ctypes.byref(self.handle), os.fsencode(path)), "load")
        error = self.api.hipModuleGetFunction(ctypes.byref(self.kernel), self.handle, _SYMBOL)
        if error:
            self.api.hipModuleUnload(self.handle)
            self._check(error, "resolve entry point")
        self.template = _arguments()

    def _check(self, error: int, operation: str) -> None:
        if error:
            message = self.api.hipGetErrorString(error).decode()
            raise RuntimeError(f"SP8 attention failed to {operation}: {message} ({error})")

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, bounds: torch.Tensor
    ) -> torch.Tensor:
        stream = torch.get_device_module(query.device).current_stream(query.device)
        output = torch.empty(_SHAPE, dtype=query.dtype, device=query.device)
        args = _Args.from_buffer_copy(self.template)
        args.q.pointer, args.k.pointer, args.v.pointer = query.data_ptr(), key.data_ptr(), value.data_ptr()
        args.out.pointer = output.data_ptr()
        address = bounds.data_ptr()
        args.q_bounds.pointer = args.k_bounds.pointer = address
        args.padded_q_bounds.pointer = args.padded_k_bounds.pointer = address
        size = ctypes.c_size_t(ctypes.sizeof(args))
        pointer = ctypes.c_void_p
        extra = (pointer * 5)(1, ctypes.addressof(args), 2, ctypes.addressof(size), 3)
        self._check(
            self.api.hipModuleLaunchKernel(self.kernel, 148, 2, 7, 512, 1, 1, 0, stream.cuda_stream, None, extra),
            "launch",
        )
        for tensor in (query, key, value, bounds, output):
            tensor.record_stream(stream)
        return output


def _matching_bounds(metadata: AttentionMetadata | None, device: torch.device) -> torch.Tensor | None:
    if metadata is None or metadata.attn_mask is not None or metadata.full_attn_spans is not None:
        return None
    if metadata.query_ranges is not None or any(
        tensor is not None for tensor in (metadata.joint_query, metadata.joint_key, metadata.joint_value)
    ):
        return None
    extra = metadata.extra
    if extra.get("kv_cache_dtype") not in (None, "float", "auto"):
        return None
    if "minimax_h3_reference_kv_post_parallel" in extra:
        return None
    padding = metadata.packed_padding
    if not isinstance(padding, PackedPaddingMetadata):
        return None
    cut = padding.q_length
    if type(cut) is not int or cut not in _CUTS or type(padding.kv_length) is not int or padding.kv_length != cut:
        return None
    if any(type(extra.get(name)) is not int or extra[name] != cut for name in ("max_seqlen_q", "max_seqlen_k")):
        return None
    bounds = extra.get("cu_seqlens_q")
    key_bounds = extra.get("cu_seqlens_k")
    if not isinstance(bounds, torch.Tensor) or not isinstance(key_bounds, torch.Tensor):
        return None
    tensors = (bounds, key_bounds, padding.cu_seqlens_q, padding.cu_seqlens_k)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        return None
    if any(
        tensor.dtype != torch.int32
        or tensor.device != device
        or tensor.stride() != (1,)
        or tensor.is_neg()
        or tensor.is_conj()
        for tensor in tensors
    ):
        return None
    if bounds.shape != (3,) or key_bounds.shape != (3,):
        return None
    if padding.cu_seqlens_q.shape != (2,) or padding.cu_seqlens_k.shape != (2,):
        return None
    if bounds.data_ptr() % 4 or any(tensor.data_ptr() != bounds.data_ptr() for tensor in tensors[1:]):
        return None
    return bounds


def _module(device: torch.device, backend: _DeviceModule) -> _Module | None:
    if device.index is None:
        return None
    key = (os.getpid(), device.index)
    if key in _MODULES:
        return _MODULES[key]
    if backend.is_current_stream_capturing():
        return None
    with _LOAD_LOCK:
        if key not in _MODULES:
            from ..rocm_kernels.build import default_output, validate_code_object

            try:
                if backend.get_device_properties(device).gcnArchName.split(":")[0] != "gfx950":
                    _MODULES[key] = None
                    return None
                path = default_output()
                validate_code_object(path)
                _MODULES[key] = _Module(path)
            except (OSError, ValueError, RuntimeError) as error:
                logger.warning_once("Optional MiniMax-H3 SP8 attention is unavailable: %s; using AITER", error)
                _MODULES[key] = None
    return _MODULES[key]


class MiniMaxH3SP8FlashAttentionImpl(FlashAttentionImpl):
    """Keep public AITER for every input outside the qualified inference path."""

    def forward_hip(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if (
            not envs.VLLM_OMNI_H3_SP8_FAST_ATTENTION
            or self._kernel_variant != "aiter"
            or self.causal
            or self.is_cross_attn
            or self.fa_deterministic
            or self.softmax_scale != _SCALE
            or not torch.version.hip
            or query.device.type != "cuda"
            or torch.compiler.is_compiling()
            or torch.is_grad_enabled()
        ):
            return super().forward_hip(query, key, value, attn_metadata)
        if any(
            tensor.shape != _SHAPE
            or tensor.dtype != torch.bfloat16
            or tensor.device != query.device
            or tensor.layout != torch.strided
            or tensor.stride()[1:] != _STRIDES
            or tensor.requires_grad
            or tensor.is_neg()
            or tensor.is_conj()
            or tensor.data_ptr() % 16
            for tensor in (query, key, value)
        ):
            return super().forward_hip(query, key, value, attn_metadata)
        bounds = _matching_bounds(attn_metadata, query.device)
        if bounds is None:
            return super().forward_hip(query, key, value, attn_metadata)
        backend = torch.get_device_module(query.device)
        with torch.accelerator.device_index(query.device.index):
            module = _module(query.device, backend)
            if module is None:
                return super().forward_hip(query, key, value, attn_metadata)
            return module.forward(query, key, value, bounds)
