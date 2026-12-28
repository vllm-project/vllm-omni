# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""XPU execution for the shared block selection through auto-round-lib ARK.

The shared selector stays authoritative: this adapter converts its compact
``BlockSelection`` into the kernel's gap-encoded lookup table on device and runs
the native-precision ``block_sparse_sdpa`` kernel. It performs no top-k itself.
"""

from __future__ import annotations

import functools
import math
from importlib.metadata import PackageNotFoundError, version

import torch
from packaging.version import InvalidVersion, Version

from vllm_omni.diffusion.attention.backends.abstract import BlockSparseAdapter
from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.attention.capabilities import CompilationMode
from vllm_omni.diffusion.attention.ops.ark_block_sparse import (
    _load_ark_block_sparse,
    supports_ark_q256_multirow,
    supports_ark_sparse,
)
from vllm_omni.platforms import current_omni_platform

_MISSING_ARK = (
    "The XPU shared block-sparse adapter requires auto-round-lib >= 0.17.0 with "
    "auto_round_kernel.sparse_attention.block_sparse_sdpa. "
    "Install it with `pip install 'auto-round-lib>=0.17.0'`."
)
_SUPPORTED_HEAD_SIZES = (64, 128)
_MIN_ARK_VERSION = "0.17.0"
_NATIVE_Q256_BLOCK = (256, 64)
_Q64_BLOCK = (64, 64)


def supports_ark_block_sparse() -> bool:
    """Whether auto-round-lib is installed, without importing its XPU extension."""
    return supports_ark_sparse()


@functools.cache
def _load_ark_kernel():
    try:
        return _load_ark_block_sparse()
    except ImportError as exc:
        raise ImportError(_MISSING_ARK) from exc


@functools.cache
def _dependency_version() -> str:
    try:
        return version("auto-round-lib")
    except PackageNotFoundError:
        return "unknown"


def _require_supported_version() -> None:
    value = _dependency_version()
    if value == "unknown":
        return
    try:
        supported = Version(value) >= Version(_MIN_ARK_VERSION)
    except InvalidVersion as exc:
        raise ImportError(_MISSING_ARK) from exc
    if not supported:
        raise ImportError(_MISSING_ARK)


def _q_tile_override(head_size: int, block_q: int) -> int:
    if block_q == 256:
        return 256
    if head_size == 128 and supports_ark_q256_multirow():
        return 256
    return 0


def selection_to_lut(indices: torch.Tensor, counts: torch.Tensor, key_blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a compact selection as ARK's gap LUT and per-row valid counts.

    ``indices`` rows are sorted, unique KV-block IDs; only the first ``counts``
    entries are active. Because the active prefix is already ordered, the ID
    gaps are the deltas between consecutive entries. The result is a dense
    ``[B, Hq, Qblocks, Kblocks]`` int32 LUT whose first ``counts`` entries hold
    those deltas and whose remaining entries are zero.
    """
    if indices.ndim != 4 or counts.shape != indices.shape[:3]:
        raise ValueError("BlockSelection indices must be [B, H, Qblocks, capacity] with matching counts")
    if indices.dtype != torch.int32 or counts.dtype != torch.int32:
        raise ValueError("BlockSelection indices and counts must be int32")
    capacity = indices.shape[-1]
    if capacity < 1 or capacity > key_blocks:
        raise ValueError(f"BlockSelection capacity {capacity} must be positive and at most the {key_blocks} KV blocks")
    active = torch.arange(capacity, device=indices.device).unsqueeze(0) < counts.reshape(-1, 1)
    active = active.view(*counts.shape, capacity)
    earlier = torch.cat((torch.zeros_like(indices[..., :1]), indices[..., :-1]), dim=-1)
    gaps = torch.where(active, indices - earlier, torch.zeros_like(indices))
    lut = indices.new_zeros((*indices.shape[:3], key_blocks))
    lut[..., :capacity] = gaps
    return lut.contiguous(), counts.contiguous()


if not hasattr(torch.ops.vllm_omni, "xpu_block_sparse_selected_attention"):

    @torch.library.custom_op("vllm_omni::xpu_block_sparse_selected_attention", mutates_args=())
    def _xpu_block_sparse_selected_attention_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        indices: torch.Tensor,
        counts: torch.Tensor,
        scale: float,
        block_q: int,
        block_kv: int,
    ) -> torch.Tensor:
        kernel = _load_ark_kernel()
        expected_rows = (query.shape[0], query.shape[2], (query.shape[1] + block_q - 1) // block_q)
        if indices.shape[:3] != expected_rows or counts.shape != expected_rows:
            raise ValueError(
                f"BlockSelection rows must be {expected_rows}; got indices {tuple(indices.shape)} "
                f"and counts {tuple(counts.shape)}"
            )
        lut, valid_block_num = selection_to_lut(indices, counts, math.ceil(key.shape[1] / block_kv))
        return kernel(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            lut,
            valid_block_num,
            is_causal=False,
            scale=scale,
            q_tile_override=_q_tile_override(query.shape[-1], block_q),
            sparse_q_block_tokens=block_q,
            sparse_k_block_tokens=block_kv,
            tensor_layout="NHD",
        )

    @_xpu_block_sparse_selected_attention_op.register_fake
    def _xpu_block_sparse_selected_attention_fake(query, key, value, indices, counts, scale, block_q, block_kv):
        del key, indices, counts, scale, block_q, block_kv
        return query.new_empty((*query.shape[:-1], value.shape[-1]))


_xpu_block_sparse_selected_attention_op = torch.ops.vllm_omni.xpu_block_sparse_selected_attention


class XPUBlockSparseSDPAAdapter(BlockSparseAdapter):
    """Native-precision ARK sparse SDPA over a shared ``BlockSelection``."""

    provider = "TORCH_SDPA"
    kernel_variant = "ark_block_sparse_sdpa"
    compilation_mode = CompilationMode.CUSTOM_OP
    supported_platforms = ("xpu",)

    @staticmethod
    def validate_selection(implementation: str, head_size: int) -> None:
        if not current_omni_platform.is_xpu():
            raise ValueError(
                f"The ARK shared-block adapter requires XPU; current platform is {current_omni_platform.device_name}"
            )
        if not supports_ark_block_sparse():
            raise ImportError(_MISSING_ARK)
        _load_ark_kernel()
        _require_supported_version()
        if implementation != "auto":
            raise ValueError(
                "The ARK block-sparse SDPA kernel has no kernel-ID selection interface; use implementation='auto'"
            )
        if head_size > 0 and head_size not in _SUPPORTED_HEAD_SIZES:
            raise ValueError(f"ARK block-sparse SDPA supports head_dim {_SUPPORTED_HEAD_SIZES}; got {head_size}")

    def prepare(
        self,
        implementation: str,
        head_size: int,
        num_heads: int,
        num_kv_heads: int,
        device: torch.device,
        block_size: tuple[int, int],
    ) -> None:
        self.validate_selection(implementation, head_size)
        if device.type != "xpu":
            raise ValueError(f"ARK block-sparse SDPA requires XPU tensors; got device type {device.type!r}")
        block_q, block_kv = block_size
        if (block_q, block_kv) not in (_Q64_BLOCK, _NATIVE_Q256_BLOCK):
            raise ValueError(
                "ARK block-sparse SDPA requires block_size (64, 64) or the native (256, 64) mode; "
                f"got {list(block_size)}"
            )
        if block_q == 256 and head_size != 128:
            raise ValueError("Native 256Q x 64K ARK execution requires head_dim=128")
        _load_ark_kernel()
        self.dependency_version = _dependency_version()
        self.head_size = head_size
        self.block_size = block_size

    def validate_inputs(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
        if query.dtype not in (torch.float16, torch.bfloat16) or key.dtype != query.dtype or value.dtype != query.dtype:
            raise ValueError("ARK block-sparse SDPA requires matching FP16 or BF16 Q/K/V")

    def execute(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        selection: BlockSelection,
        scale: float,
        block_size: tuple[int, int],
    ) -> torch.Tensor:
        if block_size != self.block_size:
            raise ValueError(
                f"ARK block-sparse SDPA was prepared for {list(self.block_size)} but got {list(block_size)}"
            )
        self.validate_inputs(query, key, value)
        block_q, block_kv = block_size
        return _xpu_block_sparse_selected_attention_op(
            query,
            key,
            value,
            selection.indices,
            selection.counts,
            float(scale),
            block_q,
            block_kv,
        )
