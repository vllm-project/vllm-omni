# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Batched streaming Whisper encoder and CUDA graphs for MiniCPM-o duplex sessions."""

from __future__ import annotations

import functools
import itertools
import math
import threading
import weakref
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn
from transformers.cache_utils import DynamicCache, DynamicLayer, EncoderDecoderCache
from vllm import envs
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms.interface import pause_gc_during_capture
from vllm_omni.utils.device_copy import DeviceStager, PinnedHostBuffer, index_to_device

try:
    from vllm.vllm_flash_attn import flash_attn_varlen_func as _vllm_flash_attn_varlen_func
    from vllm.vllm_flash_attn import is_fa_version_supported as _fa_supported
except (ImportError, OSError):
    _vllm_flash_attn_varlen_func = None
    _fa_supported = None

if TYPE_CHECKING:
    from torch.cuda import CUDAGraph


_PAGED_FLASH_BLOCK_SIZE = 256
_PAGED_FLASH_HEAD_DIMS = frozenset((32, 64, 96, 128, 160, 192, 224, 256))


logger = init_logger(__name__)


if HAS_TRITON:
    # The per-row metadata pointers are slices of one int64 tensor, so their
    # 16-byte alignment changes with the batch size. Specializing on it compiles
    # a new variant on the first multi-session batch, after warmup.
    @triton.jit(do_not_specialize_on_alignment=["src_ptrs_ptr", "src_caps_ptr", "pasts_ptr", "pads_ptr"])
    def _fused_kv_gather_kernel(
        cache_ptr,
        src_ptrs_ptr,
        src_caps_ptr,
        pasts_ptr,
        pads_ptr,
        stride_cl,
        stride_ckv,
        stride_cb,
        stride_ct,
        num_planes: tl.constexpr,
        d_dim: tl.constexpr,
        block_d: tl.constexpr,
        is_bf16: tl.constexpr,
    ):
        pid0 = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64)
        pid_d = tl.program_id(2).to(tl.int64)
        b = pid0 // num_planes
        rem = pid0 % num_planes
        l_idx = rem // 2
        kv = rem % 2

        past = tl.load(pasts_ptr + b)
        if t >= past:
            return
        pad = tl.load(pads_ptr + b)
        cap = tl.load(src_caps_ptr + b)
        ptr_dtype = tl.bfloat16 if is_bf16 else tl.float32
        s_base = tl.load(src_ptrs_ptr + b).to(tl.pointer_type(ptr_dtype))

        offs_d = pid_d * block_d + tl.arange(0, block_d)
        mask = offs_d < d_dim

        src_off = (rem * cap + t) * d_dim + offs_d
        dst_off = l_idx * stride_cl + kv * stride_ckv + b * stride_cb + (pad + t) * stride_ct + offs_d
        val = tl.load(s_base + src_off, mask=mask)
        tl.store(cache_ptr + dst_off, val, mask=mask)

    # Same for the commit metadata pointers. cache_len also changes its value
    # modulo 16 with the cache bucket, which compiled another variant.
    @triton.jit(
        do_not_specialize=["cache_len"],
        do_not_specialize_on_alignment=["dst_ptrs_ptr", "dst_caps_ptr", "pasts_ptr"],
    )
    def _fused_kv_commit_kernel(
        cache_ptr,
        dst_ptrs_ptr,
        dst_caps_ptr,
        pasts_ptr,
        cache_len,
        stride_cl,
        stride_ckv,
        stride_cb,
        stride_ct,
        num_planes: tl.constexpr,
        d_dim: tl.constexpr,
        block_d: tl.constexpr,
        is_bf16: tl.constexpr,
    ):
        pid0 = tl.program_id(0).to(tl.int64)
        u = tl.program_id(1).to(tl.int64)
        pid_d = tl.program_id(2).to(tl.int64)
        b = pid0 // num_planes
        rem = pid0 % num_planes
        l_idx = rem // 2
        kv = rem % 2

        past = tl.load(pasts_ptr + b)
        cap = tl.load(dst_caps_ptr + b)
        ptr_dtype = tl.bfloat16 if is_bf16 else tl.float32
        d_base = tl.load(dst_ptrs_ptr + b).to(tl.pointer_type(ptr_dtype))

        offs_d = pid_d * block_d + tl.arange(0, block_d)
        mask = offs_d < d_dim

        start = tl.cast(cache_len, tl.int64)
        src_off = l_idx * stride_cl + kv * stride_ckv + b * stride_cb + (start + u) * stride_ct + offs_d
        dst_off = (rem * cap + past + u) * d_dim + offs_d
        val = tl.load(cache_ptr + src_off, mask=mask)
        tl.store(d_base + dst_off, val, mask=mask)


def _is_power_of_two_scale(scale: float) -> bool:
    """Check the scale's form. BF16 underflow and dot-product overflow still need verification."""
    return scale > 0.0 and math.isfinite(scale) and math.frexp(scale)[0] == 0.5


if HAS_TRITON:

    @triton.jit
    def _fused_qkv_split_cache_kernel(
        qkv_ptr,
        q_out_ptr,
        k_dst_ptr,
        v_dst_ptr,
        stride_kb,
        stride_kt,
        unit_len: tl.constexpr,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        embed_dim: tl.constexpr,
        block_hd: tl.constexpr,
        q_scale: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = bt // unit_len
        t = bt % unit_len
        offs_hd = tl.arange(0, block_hd)
        m = offs_hd < head_dim
        d_off = h * head_dim + offs_hd
        qkv_base = bt * (3 * embed_dim)
        q_val = tl.load(qkv_ptr + qkv_base + d_off, mask=m)
        k_val = tl.load(qkv_ptr + qkv_base + embed_dim + d_off, mask=m)
        v_val = tl.load(qkv_ptr + qkv_base + 2 * embed_dim + d_off, mask=m)
        q_off = ((b * num_heads + h) * unit_len + t) * head_dim + offs_hd
        if q_scale != 1.0:
            q_val = (q_val.to(tl.float32) * q_scale).to(tl.bfloat16)
        tl.store(q_out_ptr + q_off, q_val, mask=m)
        kv_off = b * stride_kb + t * stride_kt + d_off
        tl.store(k_dst_ptr + kv_off, k_val, mask=m)
        tl.store(v_dst_ptr + kv_off, v_val, mask=m)

    @triton.jit
    def _fused_qkv_scatter_paged_pool_kernel(
        qkv_ptr,
        q_out_ptr,
        k_pool_ptr,
        v_pool_ptr,
        slot_ids_ptr,
        pasts_ptr,
        slot_stride,
        pos_stride,
        unit_len: tl.constexpr,
        d_dim: tl.constexpr,
        block_d: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        b = bt // unit_len
        t = bt % unit_len
        offs = tl.arange(0, block_d).to(tl.int64)
        mask = offs < d_dim
        qkv_base = bt * (3 * d_dim)
        qv = tl.load(qkv_ptr + qkv_base + offs, mask=mask)
        kv = tl.load(qkv_ptr + qkv_base + d_dim + offs, mask=mask)
        vv = tl.load(qkv_ptr + qkv_base + 2 * d_dim + offs, mask=mask)
        tl.store(q_out_ptr + bt * d_dim + offs, qv, mask=mask)
        slot = tl.load(slot_ids_ptr + b).to(tl.int64)
        past = tl.load(pasts_ptr + b).to(tl.int64)
        if slot >= 0 and past >= 0:
            dst = slot * slot_stride + (past + t) * pos_stride + offs
            tl.store(k_pool_ptr + dst, kv, mask=mask)
            tl.store(v_pool_ptr + dst, vv, mask=mask)

    @triton.jit
    def _fused_whisper_add_ln_kernel(
        res_ptr,
        add_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        n_rows,
        d_dim: tl.constexpr,
        block_d: tl.constexpr,
        eps: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        offs = tl.arange(0, block_d).to(tl.int64)
        mask = offs < d_dim
        base = row * d_dim + offs
        r = tl.load(res_ptr + base, mask=mask, other=0.0)
        a = tl.load(add_ptr + base, mask=mask, other=0.0)
        h = (r.to(tl.float32) + a.to(tl.float32)).to(r.dtype)
        tl.store(res_ptr + base, h, mask=mask)
        hf = h.to(tl.float32)
        mean = tl.sum(hf, axis=0) / d_dim
        diff = tl.where(mask, hf - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / d_dim
        inv = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + base, (diff * inv * w + b).to(r.dtype), mask=mask)


def _kv_triton_block_d(embed_dim: int) -> tuple[int, int]:
    """Choose vectorized block_d (power of 2) and warp count for Whisper KV copies."""
    if embed_dim <= 256:
        block_d = max(16, 1 << (embed_dim - 1).bit_length())
        return block_d, 4
    if embed_dim <= 2048:
        block_d = 1 << (embed_dim - 1).bit_length()
        return block_d, 8
    return 1024, 8


#: Growth step of a session buffer, in encoder positions (a 1 s unit is 50):
#: at most five reallocations per 1500-position cycle, ~12 MiB average slack.
DEFAULT_KV_PAGE_POSITIONS = 250

_SUPPORTED_ATTENTION = ("sdpa", "eager")
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float32)


def _release_paged_slot_cb(
    pool_ref: weakref.ReferenceType[StreamingAudioGraphEncoder],
    slot: int,
    token: int,
) -> None:
    pool = pool_ref()
    if pool is not None:
        pool._release_paged_slot(slot, token)


@dataclass(eq=False, slots=True, weakref_slot=True)
class StreamingAudioKVCache:
    """One session's streaming-encoder self-attention cache, written in place.

    Layout ``[layers, 2 (key/value), capacity, embed_dim]``: token-major, so appending a unit is one contiguous
    copy per layer and attention reads a strided ``[1, heads, length, head_dim]`` view without materializing it.
    Capacity grows in ``page_positions`` steps up to ``max_positions``.
    When bound to a ``StreamingAudioGraphEncoder`` paged slot pool, history lives directly in the pool until
    detached (e.g. for eager fallback, ``B == 1``, or LRU eviction).
    """

    num_layers: int
    embed_dim: int
    num_heads: int
    max_positions: int
    page_positions: int = DEFAULT_KV_PAGE_POSITIONS
    length: int = field(default=0, init=False)
    _buffer: torch.Tensor | None = field(default=None, init=False, repr=False)
    _pool: StreamingAudioGraphEncoder | None = field(default=None, init=False, repr=False)
    _in_use: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _pool_slot: int | None = field(default=None, init=False, repr=False)
    _pool_token: int = field(default=0, init=False, repr=False)
    _pool_finalizer: weakref.finalize | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if min(self.num_layers, self.embed_dim, self.num_heads, self.max_positions, self.page_positions) <= 0:
            raise ValueError("streaming audio KV cache dimensions must be positive")

    @classmethod
    def for_encoder(cls, encoder: nn.Module, page_positions: int) -> StreamingAudioKVCache:
        config, positions = encoder.config, int(encoder.embed_positions.weight.shape[0])
        return cls(
            len(encoder.layers), int(config.d_model), int(config.encoder_attention_heads), positions, page_positions
        )

    def _is_pooled_in(self, pool: StreamingAudioGraphEncoder) -> bool:
        return (
            self._pool is pool
            and self._pool_slot is not None
            and pool._owns_paged_slot(self._pool_slot, self._pool_token, self)
        )

    def _bind_pool_slot(self, pool: StreamingAudioGraphEncoder, slot: int, token: int) -> None:
        self._pool_finalizer = weakref.finalize(self, _release_paged_slot_cb, weakref.ref(pool), slot, token)
        self._pool = pool
        self._pool_slot = slot
        self._pool_token = token
        self._buffer = None

    def _unbind_pool_slot(self) -> None:
        if self._pool_finalizer is not None:
            self._pool_finalizer()
        self._pool_finalizer = None
        self._pool = None
        self._pool_slot = None
        self._pool_token = 0

    def detach_from_pool(self) -> None:
        """Materialize committed KV before giving the slot back to its owner."""
        pool = self._pool
        if pool is not None:
            with pool._guard_replay():
                self._detach_locked(pool)

    def _allocate(self, positions: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        pages = math.ceil(positions / self.page_positions) * self.page_positions
        capacity = max(positions, min(self.max_positions, pages))
        return torch.empty((self.num_layers, 2, capacity, self.embed_dim), dtype=dtype, device=device)

    def _detach_locked(self, pool: StreamingAudioGraphEncoder, positions: int = 0) -> None:
        if not self._is_pooled_in(pool):
            raise RuntimeError("Streaming audio KV slot ownership changed during detach")
        assert self._pool_slot is not None
        length = self.length
        required = max(length, positions)
        if required:
            buf = self._allocate(required, pool.dtype, pool.device)
            k_hist, v_hist = pool._paged_slot_kv_views(self._pool_slot, length)
            buf[:, 0, :length].copy_(k_hist)
            buf[:, 1, :length].copy_(v_hist)
            self._buffer = buf
        self._unbind_pool_slot()

    def release(self) -> None:
        """Retire storage cleanly, waiting for any in-flight encode on this cache."""
        self._in_use.acquire()
        try:
            pool = self._pool
            # encode() releases _in_use before recording its final replay event.
            # Wait for that guard too; a nonblocking acquisition races teardown.
            with pool._replay_lock if pool is not None else nullcontext():
                self._unbind_pool_slot()
                self._buffer = None
                self.length = 0
        finally:
            self._in_use.release()

    @property
    def capacity(self) -> int:
        if self._pool is not None:
            return self._pool._paged_slot_cap
        return 0 if self._buffer is None else int(self._buffer.shape[2])

    def reserve(self, positions: int, *, dtype: torch.dtype, device: torch.device) -> None:
        """Make room for private writes, keeping the committed prefix."""
        pool = self._pool
        if pool is not None:
            with pool._guard_replay():
                self._detach_locked(pool, positions)
        if self._buffer is not None and self._buffer.dtype == dtype and self._buffer.device == device:
            if positions <= self.capacity:
                return
        buffer = self._allocate(max(self.length, positions), dtype, device)
        if self._buffer is not None and self.length:
            if self._buffer.is_cuda:
                self._buffer.record_stream(torch.accelerator.current_stream(self._buffer.device))
            buffer[:, :, : self.length].copy_(self._buffer[:, :, : self.length])
        self._buffer = buffer

    def history(self, length: int) -> torch.Tensor:
        """Return only committed rows, shaped [layers, 2, length, embed_dim]."""
        if not 0 <= length <= self.length:
            raise ValueError(f"Requested {length} positions from {self.length} committed audio KV positions")
        pool = self._pool
        if pool is not None:
            with pool._guard_replay():
                if not self._is_pooled_in(pool) or length > self.length:
                    raise RuntimeError("Streaming audio KV slot ownership changed during history read")
                assert self._pool_slot is not None
                return torch.stack(pool._paged_slot_kv_views(self._pool_slot, length), dim=1)
        if self._buffer is None:
            if length:
                raise RuntimeError("Missing committed streaming audio KV storage")
            return torch.empty((self.num_layers, 2, 0, self.embed_dim))
        return self._buffer[:, :, :length]

    def _prepare_write(self, end: int) -> None:
        pool = self._pool
        if pool is not None:
            self.reserve(end, dtype=pool.dtype, device=pool.device)
        if self._buffer is None or end > self.capacity:
            raise ValueError("Reserve streaming audio KV capacity before writing")

    def commit(self, offset: int, new_kv: torch.Tensor) -> None:
        """Write ``[layers, 2, positions, embed_dim]`` rows at ``offset``; the caller advances ``length``."""
        positions = int(new_kv.shape[2])
        if not 0 <= offset <= self.length:
            raise ValueError("Invalid streaming audio KV commit offset")
        self._prepare_write(offset + positions)
        assert self._buffer is not None
        self._buffer[:, :, offset : offset + positions].copy_(new_kv)

    def layer_views(self, start: int, end: int) -> tuple[tuple[torch.Tensor, ...], ...]:
        """Per layer, ``(key_rows, value_rows, key_heads, value_heads)``: the ``[end - start, embed_dim]``
        write targets and the ``[1, heads, end, head_dim]`` attention inputs over ``[0, end)``."""
        if not 0 <= start <= min(end, self.length):
            raise ValueError("Invalid streaming audio KV layer range")
        self._prepare_write(end)
        assert self._buffer is not None
        head_dim = self.embed_dim // self.num_heads
        heads = (
            self._buffer[:, :, :end]
            .view(self.num_layers, 2, end, self.num_heads, head_dim)
            .transpose(2, 3)
            .unsqueeze(2)
        )
        rows = self._buffer[:, :, start:end]
        return rows[:, 0].unbind(0), rows[:, 1].unbind(0), heads[:, 0].unbind(0), heads[:, 1].unbind(0)

    def to_legacy_cache(self):
        """The committed history as the ``EncoderDecoderCache`` the per-session path grows."""
        self_attention = DynamicCache()
        if self.length:
            length = self.length
            heads = self.history(length).view(self.num_layers, 2, length, self.num_heads, -1).transpose(2, 3)
            for layer in range(self.num_layers):
                keys, values = heads[layer].unbind(0)
                self_attention.update(keys.unsqueeze(0).contiguous(), values.unsqueeze(0).contiguous(), layer)
        return EncoderDecoderCache(self_attention, DynamicCache())


@dataclass(frozen=True, slots=True)
class StreamingAudioChunk:
    """One session's ready unit: log-mel frames plus the state it continues."""

    #: ``[n_mels, frames]`` or ``[1, n_mels, frames]`` log-mel features, host or device.
    features: torch.Tensor
    #: Packed or native session cache; ``None`` starts a new history.
    cache: StreamingAudioKVCache | EncoderDecoderCache | None
    prefix_extra_frames: int = 0
    suffix_extra_frames: int = 0
    use_extra_context: bool = True
    #: ``audio_feature_lens`` of the unit when it differs from ``features.shape[-1]``.
    feature_length: int | None = None


@dataclass(slots=True)
class _Row:
    index: int
    frames: int
    start: int
    length: int
    pooled_length: int
    cache: StreamingAudioKVCache | EncoderDecoderCache
    past: int = 0
    offset: int = 0

    @property
    def total(self) -> int:
        return self.past + self.length


def _extra_context_trim(frames: int) -> int:
    return (int(frames) + 1) // 2 if frames > 0 else 0


def streaming_batch_unsupported_reason(encoder: nn.Module) -> str | None:
    """Why ``encoder`` cannot take the batched path, or ``None`` when it can."""
    if encoder.training:
        return "training mode (dropout / layerdrop)"
    weight = getattr(getattr(encoder, "conv1", None), "weight", None)
    if weight is None or weight.dtype not in _SUPPORTED_DTYPES:
        # float16 needs the per-session inf/nan clamp, which is per tensor.
        return f"unsupported encoder dtype {getattr(weight, 'dtype', None)}"
    layers = getattr(encoder, "layers", None)
    if not layers:
        return "encoder has no layers"
    for layer in layers:
        attention = getattr(layer, "self_attn", None)
        if attention is None or not all(
            hasattr(attention, name) for name in ("q_proj", "k_proj", "v_proj", "out_proj", "scaling")
        ):
            return "encoder layers are not Whisper self-attention layers"
    implementation = getattr(encoder.config, "_attn_implementation", None) or "eager"
    if implementation not in _SUPPORTED_ATTENTION:
        return f"attention implementation {implementation!r} is not batched"
    return None


def _attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
    implementation: str,
    *,
    scale: float = 1.0,
):
    """Whisper self-attention as the per-session path calls it; ``query`` carries ``scaling`` when ``scale==1.0``."""
    if implementation == "sdpa":
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=0.0, scale=scale
        )
    weights = torch.matmul(query, key.transpose(2, 3)) + mask
    return torch.matmul(torch.nn.functional.softmax(weights, dim=-1), value)


def _attend_native_cache(
    row: _Row,
    layer_index: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Use the same contiguous heads, boolean mask and KV layout as Ascend Whisper SDPA."""
    assert isinstance(row.cache, EncoderDecoderCache)
    key, value = row.cache.self_attention_cache.update(key, value, layer_index)
    return _attend(query, key, value, mask, "sdpa")


def _stack_features(rows: list[_Row], features: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Zero-padded ``[B, mels, max_frames]`` on ``device`` with one host-to-device copy."""
    max_frames = max(row.frames for row in rows)
    on_host = all(feature.device.type == "cpu" for feature in features)
    pin = on_host and device.type == "cuda"
    batch = torch.zeros(
        (len(rows), int(features[0].shape[0]), max_frames),
        dtype=features[0].dtype,
        device="cpu" if on_host else device,
        pin_memory=pin,
    )
    for slot, (row, feature) in enumerate(zip(rows, features, strict=True)):
        batch[slot, :, : row.frames].copy_(feature)
    # Pinned staging keeps the host from waiting on queued GPU work; the
    # caching host allocator holds the buffer until the copy completes.
    return batch.to(device, non_blocking=pin)


def _position_rows(encoder: nn.Module, rows: list[_Row]) -> torch.Tensor:
    """Learned positions ``past .. past + n`` per row; past the table, repeat its last row."""
    table = encoder.embed_positions.weight
    capacity = int(table.shape[0])
    pieces: list[torch.Tensor] = []
    for row in rows:
        end = row.past + row.length
        if end <= capacity:
            pieces.append(table[row.past : end])
        else:
            pieces.append(table[row.past :])
            pieces.append(table[-1:].expand(end - max(row.past, capacity), -1))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces)


@torch.inference_mode()
def encode_streaming_audio_batch(
    encoder: nn.Module,
    projection: nn.Module,
    pooler: nn.Module,
    chunks: Sequence[StreamingAudioChunk],
    *,
    pool_step: int,
    page_positions: int = DEFAULT_KV_PAGE_POSITIONS,
    native_cache: bool = False,
) -> tuple[list[torch.Tensor | None], list[StreamingAudioKVCache | EncoderDecoderCache | None]]:
    """Encode one streaming unit per session, optionally retaining Ascend's native session caches.

    The native path returns a new cache so the original session can retry after a failed batch.
    """
    implementation = getattr(encoder.config, "_attn_implementation", None) or "eager"
    weight = encoder.conv1.weight
    dtype, device = weight.dtype, weight.device
    max_positions = int(encoder.embed_positions.weight.shape[0])
    embed_dim, num_heads = int(encoder.config.d_model), int(encoder.config.encoder_attention_heads)

    outputs: list[torch.Tensor | None] = [None] * len(chunks)
    caches = [chunk.cache for chunk in chunks]
    rows: list[_Row] = []
    features: list[torch.Tensor] = []
    for index, chunk in enumerate(chunks):
        feature = chunk.features
        if feature.ndim == 3:
            if feature.shape[0] != 1:
                raise ValueError("a streaming chunk carries exactly one audio")
            feature = feature[0]
        frames = int(feature.shape[-1])
        conv_length = (frames - 1) // 2 + 1
        prefix = _extra_context_trim(chunk.prefix_extra_frames) if chunk.use_extra_context else 0
        suffix = _extra_context_trim(chunk.suffix_extra_frames) if chunk.use_extra_context else 0
        length = conv_length - prefix - suffix
        if frames <= 0 or length <= 0:
            continue
        feature_length = frames if chunk.feature_length is None else int(chunk.feature_length)
        pooled_length = ((feature_length - 1) // 2 + 1 - pool_step) // pool_step + 1
        cache = chunk.cache
        if native_cache:
            assert cache is None or isinstance(cache, EncoderDecoderCache)
            past = 0 if cache is None else int(cache.self_attention_cache.get_seq_length())
            if past + length >= max_positions:
                past = 0
            updated = EncoderDecoderCache(DynamicCache(), DynamicCache())
            if cache is not None and past:
                for layer in cache.self_attention_cache.layers:
                    if type(layer) is not DynamicLayer:
                        raise NotImplementedError("native audio batching requires dynamic Whisper KV layers")
                    updated.self_attention_cache.layers.append(copy(layer))
            row = _Row(index, frames, prefix, length, pooled_length, updated, past)
        else:
            assert cache is None or isinstance(cache, StreamingAudioKVCache)
            if cache is None or cache.length + length >= max_positions:
                cache = StreamingAudioKVCache.for_encoder(encoder, page_positions)
            row = _Row(index, frames, prefix, length, pooled_length, cache, past=cache.length)
        rows.append(row)
        features.append(feature)
    if not rows:
        return outputs, caches

    offset = 0
    for row in rows:
        row.offset = offset
        offset += row.length

    # CNN front end on the zero-padded batch, transformer layers on the packed rows.
    mel = _stack_features(rows, features, device).to(dtype=dtype)
    hidden = nn.functional.gelu(encoder.conv1(mel))
    max_frames = int(mel.shape[-1])
    for slot, row in enumerate(rows):
        if row.frames < max_frames:
            # conv2 must see zeros past each row's end, as its own padding would in the per-session call.
            hidden[slot, :, row.frames :].zero_()
    hidden = nn.functional.gelu(encoder.conv2(hidden)).permute(0, 2, 1)
    pieces = [hidden[slot, row.start : row.start + row.length] for slot, row in enumerate(rows)]
    hidden = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    hidden = hidden + _position_rows(encoder, rows)

    # Every per-row view is built once here, not per layer: at batch sizes
    # that matter the host cost of view ops, not the GPU, bounds this loop.
    views = []
    for row in rows:
        if isinstance(row.cache, StreamingAudioKVCache):
            row.cache.reserve(row.total, dtype=dtype, device=device)
            views.append(row.cache.layer_views(row.past, row.total))
    lengths = [row.length for row in rows]
    total_rows = sum(lengths)
    head_dim = embed_dim // num_heads
    uniform_zero_past = (
        not native_cache and len(rows) >= 2 and all(row.past == 0 and row.length == rows[0].length for row in rows)
    )
    uniform_mask = (
        torch.zeros((1, 1, rows[0].length, rows[0].length), dtype=dtype, device=device) if uniform_zero_past else None
    )
    if native_cache:
        # Transformers converts the all-zero additive mask to bool on Ascend before calling SDPA.
        masks = [torch.ones((1, 1, row.length, row.total), dtype=torch.bool, device=device) for row in rows]
    elif uniform_zero_past:
        masks = []
    else:
        masks = [torch.zeros((1, 1, row.length, row.total), dtype=dtype, device=device) for row in rows]
    for layer_index, layer in enumerate(encoder.layers):
        attention = layer.self_attn
        residual = hidden
        normed = layer.self_attn_layer_norm(hidden)
        query = attention.q_proj(normed) * attention.scaling
        key, value = attention.k_proj(normed), attention.v_proj(normed)
        if native_cache:
            queries = query.view(1, total_rows, num_heads, head_dim).transpose(1, 2).split(lengths, dim=2)
            keys = key.view(1, total_rows, num_heads, head_dim).transpose(1, 2).split(lengths, dim=2)
            values = value.view(1, total_rows, num_heads, head_dim).transpose(1, 2).split(lengths, dim=2)
            attended = [
                _attend_native_cache(row, layer_index, q.contiguous(), k.contiguous(), v.contiguous(), mask)
                for row, q, k, v, mask in zip(rows, queries, keys, values, masks, strict=True)
            ]
            attended_rows = (attended[0] if len(attended) == 1 else torch.cat(attended, dim=2)).transpose(1, 2)
        elif uniform_zero_past:
            assert uniform_mask is not None
            destinations = [view[0][layer_index] for view in views] + [view[1][layer_index] for view in views]
            torch._foreach_copy_(destinations, [*key.split(lengths), *value.split(lengths)])
            batch_n = len(rows)
            row_len = rows[0].length
            q_bat = query.view(batch_n, row_len, num_heads, head_dim).transpose(1, 2)
            k_bat = key.view(batch_n, row_len, num_heads, head_dim).transpose(1, 2)
            v_bat = value.view(batch_n, row_len, num_heads, head_dim).transpose(1, 2)
            attended_rows = _attend(q_bat, k_bat, v_bat, uniform_mask, implementation).transpose(1, 2)
        else:
            queries = query.view(1, total_rows, num_heads, head_dim).transpose(1, 2).split(lengths, dim=2)
            destinations = [view[0][layer_index] for view in views] + [view[1][layer_index] for view in views]
            torch._foreach_copy_(destinations, [*key.split(lengths), *value.split(lengths)])
            attended = [
                _attend(row_query, view[2][layer_index], view[3][layer_index], mask, implementation)
                for row_query, view, mask in zip(queries, views, masks, strict=True)
            ]
            # [1, heads, rows, head_dim] per row -> packed [rows, embed_dim].
            attended_rows = (attended[0] if len(attended) == 1 else torch.cat(attended, dim=2)).transpose(1, 2)
        hidden = residual + attention.out_proj(attended_rows.reshape(total_rows, embed_dim))
        residual = hidden
        hidden = layer.activation_fn(layer.fc1(layer.final_layer_norm(hidden)))
        hidden = residual + layer.fc2(hidden)
    hidden = encoder.layer_norm(hidden)
    embeds = projection(hidden)
    if all(row.length % pool_step == 0 for row in rows):
        pooled = pooler(embeds.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)
        for row in rows:
            start = row.offset // pool_step
            count = min(row.length // pool_step, row.pooled_length)
            outputs[row.index] = pooled[start : start + count]
    else:
        for row in rows:
            segment = embeds[row.offset : row.offset + row.length].transpose(0, 1).unsqueeze(0)
            pooled = pooler(segment).squeeze(0).transpose(0, 1)
            outputs[row.index] = pooled[: row.pooled_length]

    for row in rows:
        if isinstance(row.cache, StreamingAudioKVCache):
            row.cache.length = row.total
        caches[row.index] = row.cache
    return outputs, caches


_NEG_INF = float("-inf")

# stage0.py builds every unit but a session's first with these trims.
STEADY_PREFIX_EXTRA_FRAMES = 2
STEADY_SUFFIX_EXTRA_FRAMES = 2

DEFAULT_GRAPH_BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
# Shared storage scales with the largest bucket only. Small buckets (50, 100, 150)
# reuse the same static buffer with zero extra VRAM and cut early-chunk Whisper SDPA
# FLOPs up to 3x; 900 stays under ~3 GiB at batch 32 on MiniCPM-o 4.5 (bf16).
DEFAULT_GRAPH_CACHE_BUCKETS: tuple[int, ...] = (50, 100, 150, 250, 500, 750, 900)


def batch_sizes_for_sessions(max_sessions: int) -> tuple[int, ...]:
    """Session-sized graph buckets bounded by the default capture capacity."""
    top = min(max(1, int(max_sessions)), max(DEFAULT_GRAPH_BATCH_SIZES))
    sizes = [1 << i for i in range(top.bit_length()) if (1 << i) < top]
    return normalize_buckets([*sizes, top])


def select_bucket(value: int, buckets: Sequence[int]) -> int | None:
    return min((bucket for bucket in buckets if value <= bucket), default=None)


def normalize_buckets(values: Sequence[int]) -> tuple[int, ...]:
    return tuple(sorted({int(v) for v in values if int(v) > 0}))


def steady_unit_length(unit_frames: int) -> int:
    conv_length = (int(unit_frames) - 1) // 2 + 1
    trim = _extra_context_trim(STEADY_PREFIX_EXTRA_FRAMES) + _extra_context_trim(STEADY_SUFFIX_EXTRA_FRAMES)
    return conv_length - trim


def row_is_steady(chunk: StreamingAudioChunk, *, expected_frames: int) -> bool:
    frames = int(chunk.features.shape[-1])
    return (
        chunk.cache is not None
        and chunk.use_extra_context
        and (int(chunk.prefix_extra_frames), int(chunk.suffix_extra_frames))
        == (STEADY_PREFIX_EXTRA_FRAMES, STEADY_SUFFIX_EXTRA_FRAMES)
        and frames == expected_frames
        and (chunk.feature_length is None or int(chunk.feature_length) == frames)
    )


def row_is_chunk0(chunk: StreamingAudioChunk, *, expected_frames: int) -> bool:
    frames = int(chunk.features.shape[-1])
    return (
        chunk.cache is None
        and chunk.use_extra_context
        and int(chunk.prefix_extra_frames) == 0
        and int(chunk.suffix_extra_frames) == STEADY_SUFFIX_EXTRA_FRAMES
        and frames == expected_frames
        and (chunk.feature_length is None or int(chunk.feature_length) == frames)
    )


@dataclass(slots=True)
class _Group:
    index: int
    cache_in: StreamingAudioKVCache
    cache_out: StreamingAudioKVCache
    past: int


class _QKVReloadTracker(nn.Module):
    """Receive vLLM's post-load hook even for loaders writing via param.data."""

    generation: int = 0

    def process_weights_after_loading(self) -> None:
        self.generation += 1


@dataclass(slots=True)
class _FusedQKV:
    """Pre-packed QKV weights refreshed lazily on parameter version change.

    Inference tensors without version counters use in-graph packing. External
    writes via ``.data`` need vLLM finalization or an explicit version increment.
    """

    weights: tuple[torch.Tensor, ...]
    biases: tuple[torch.Tensor, ...] | None
    w_packed: torch.Tensor | None = None
    b_packed: torch.Tensor | None = None
    versions: tuple[int, ...] = ()

    @classmethod
    def from_projections(cls, weights: tuple[torch.Tensor, ...], biases: tuple[torch.Tensor, ...] | None) -> _FusedQKV:
        tracked = weights if biases is None else (*weights, *biases)
        if any(t.is_inference() for t in tracked):
            return cls(weights=weights, biases=biases)
        with torch.inference_mode(False), torch.no_grad():
            w_packed = torch.cat(weights).contiguous()
            b_packed = torch.cat(biases).contiguous() if biases is not None else None
        versions = tuple(int(t._version) for t in tracked)
        return cls(weights=weights, biases=biases, w_packed=w_packed, b_packed=b_packed, versions=versions)

    def sync_if_stale(self) -> None:
        if self.w_packed is None:
            return
        tracked = self.weights if self.biases is None else (*self.weights, *self.biases)
        cur = tuple(int(t._version) for t in tracked)
        if cur == self.versions:
            return
        with torch.inference_mode(False), torch.no_grad():
            torch.cat(self.weights, out=self.w_packed)
            if self.biases is not None and self.b_packed is not None:
                torch.cat(self.biases, out=self.b_packed)
        self.versions = cur

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.w_packed is not None:
            return nn.functional.linear(hidden, self.w_packed, self.b_packed)
        bias = torch.cat(self.biases) if self.biases is not None else None
        return nn.functional.linear(hidden, torch.cat(self.weights), bias)


class StreamingAudioGraphEncoder:
    """Pre-captured CUDA graphs of the streaming encoder's steady unit shape."""

    def __init__(
        self,
        encoder: nn.Module,
        projection: nn.Module,
        pooler: nn.Module,
        *,
        unit_frames: int,
        pool_step: int,
        batch_sizes: Sequence[int] | None = None,
        cache_buckets: Sequence[int] | None = None,
        page_positions: int = DEFAULT_KV_PAGE_POSITIONS,
        pinned_h2d: bool = False,
        isolated_pool: bool = False,
        cache_silent_start: bool = False,
        capture_chunk0: bool = False,
        use_paged_flash_pool: bool = True,
    ) -> None:
        weight, config = encoder.conv1.weight, encoder.config
        if weight.device.type != "cuda":
            raise ValueError("StreamingAudioGraphEncoder requires a CUDA encoder")
        self.encoder, self.projection, self.pooler = encoder, projection, pooler
        self.device, self.dtype = weight.device, weight.dtype
        self._cache_silent_start = cache_silent_start
        self._silent_start: tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Event] | None = None
        self.isolated_pool = isolated_pool
        self._replay_lock = threading.Lock()
        self._replay_done = torch.Event(device=self.device) if isolated_pool else None
        self._qkv_reload: _QKVReloadTracker | None = None
        self._qkv_generation = 0
        self.pool_step, self.page_positions, self.pinned_h2d = int(pool_step), int(page_positions), bool(pinned_h2d)
        if self.page_positions <= 0:
            raise ValueError("streaming audio KV page_positions must be positive")
        self.embed_dim, self.num_heads = int(config.d_model), int(config.encoder_attention_heads)
        self.max_positions = int(encoder.embed_positions.weight.shape[0])
        self.implementation = getattr(config, "_attn_implementation", None) or "eager"
        self.unit_frames = int(unit_frames)
        self.unit_length = steady_unit_length(self.unit_frames)
        nominal_pooled = ((self.unit_frames - 1) // 2 + 1 - self.pool_step) // self.pool_step + 1
        self.pooled_length = min(nominal_pooled, self.unit_length // self.pool_step)
        if self.unit_length <= 0 or self.pooled_length <= 0:
            raise ValueError(f"unit_frames={unit_frames} pool_step={pool_step} leaves no steady unit output")
        if self.unit_length > self.max_positions:
            raise ValueError(
                f"streaming audio unit needs {self.unit_length} positions, encoder has {self.max_positions}"
            )
        self.batch_sizes = normalize_buckets(batch_sizes or DEFAULT_GRAPH_BATCH_SIZES)
        self.cache_buckets = normalize_buckets(cache_buckets or DEFAULT_GRAPH_CACHE_BUCKETS)
        if not self.batch_sizes or not self.cache_buckets:
            raise ValueError("StreamingAudioGraphEncoder needs at least one batch size and one cache bucket")
        self.max_batch, self.max_cache_bucket = max(self.batch_sizes), max(self.cache_buckets)
        self._capture_chunk0 = bool(capture_chunk0)
        self.chunk0_frames = self.unit_frames - STEADY_PREFIX_EXTRA_FRAMES
        chunk0_conv_len = (self.chunk0_frames - 1) // 2 + 1 if self.chunk0_frames > 0 else 0
        chunk0_unit_len = chunk0_conv_len - _extra_context_trim(STEADY_SUFFIX_EXTRA_FRAMES)
        self._chunk0_eligible = self._capture_chunk0 and self.chunk0_frames > 0 and chunk0_unit_len == self.unit_length
        self.chunk0_pooled_length = (
            min(
                (chunk0_conv_len - self.pool_step) // self.pool_step + 1,
                self.unit_length // self.pool_step,
            )
            if self._chunk0_eligible
            else 0
        )
        # (batch, cache length) -> (graph, pooled output); every graph reads prefix views of one storage.
        self._graphs: dict[tuple[int, int], tuple[CUDAGraph, torch.Tensor]] = {}
        # batch -> (graph, pooled output) for Chunk-0 (past=0, frames=unit_frames-2).
        self._chunk0_graphs: dict[int, tuple[CUDAGraph, torch.Tensor]] = {}
        # Paged FlashAttention persistent slot pool for batched (B >= 2) streaming.
        self._paged_flash_pool_requested = bool(use_paged_flash_pool)
        self._use_paged_flash_pool = False
        self._paged_graphs: dict[int, tuple[CUDAGraph, torch.Tensor]] = {}
        self._paged_chunk0_graphs: dict[int, tuple[CUDAGraph, torch.Tensor]] = {}
        self._paged_slot_cap = self.max_cache_bucket + self.unit_length
        self._paged_nblk_per_slot = math.ceil(self._paged_slot_cap / _PAGED_FLASH_BLOCK_SIZE)
        self._paged_dummy_slot = self.max_batch
        self._paged_k_pool: torch.Tensor | None = None
        self._paged_v_pool: torch.Tensor | None = None
        self._paged_q_buf: torch.Tensor | None = None
        self._paged_meta_gpu: torch.Tensor | None = None
        self._paged_meta_stager: DeviceStager | None = None
        self._paged_meta_scratch_np: np.ndarray | None = None
        self._paged_slot_block_table_np: np.ndarray | None = None
        self._paged_cu_q: dict[int, torch.Tensor] = {}
        self._slot_lock = threading.RLock()
        self._slot_owners: list[tuple[int, weakref.ReferenceType[StreamingAudioKVCache]] | None] = [
            None
        ] * self.max_batch
        self._slot_lru: list[int] = [0] * self.max_batch
        self._slot_tick = 0
        self._slot_token_seq = 0
        self._fused_qkv: list[_FusedQKV | None] = []
        self._use_triton_kv = HAS_TRITON and torch.version.cuda is not None and self.dtype in _SUPPORTED_DTYPES
        self._use_triton_qkv_split = False
        self._triton_qkv_prescale = 1.0
        self._session_page_positions = min(self.max_positions, self.page_positions)
        if self.max_cache_bucket >= 900 and self.page_positions == DEFAULT_KV_PAGE_POSITIONS:
            self._session_page_positions = min(self.max_positions, 1000)

    def _plain_projection(self, proj: nn.Module) -> bool:
        """Only bypass unmodified dense Linear modules with ordinary parameters."""
        return (
            type(proj) is nn.Linear
            and "forward" not in vars(proj)
            and not proj._forward_hooks
            and not proj._forward_pre_hooks
            and type(proj.weight) is nn.Parameter
            and proj.weight.shape == (self.embed_dim, self.embed_dim)
            and proj.weight.device == self.device
            and proj.weight.dtype == self.dtype
            and proj.weight.is_contiguous()
            and (
                proj.bias is None
                or (
                    type(proj.bias) is nn.Parameter
                    and proj.bias.shape == (self.embed_dim,)
                    and proj.bias.device == self.device
                    and proj.bias.dtype == self.dtype
                    and proj.bias.is_contiguous()
                )
            )
        )

    @torch.inference_mode()
    def _build_fused_qkv(self) -> list[_FusedQKV | None]:
        """Probe the actual capture geometries. Wider FP32 GEMMs can change reduction order."""
        if self.device.type != "cuda" or torch.version.cuda is None or self.dtype != torch.bfloat16:
            return []
        probe = torch.randn(
            self.max_batch,
            self.unit_length,
            self.embed_dim,
            generator=torch.Generator(device=self.device).manual_seed(0),
            device=self.device,
            dtype=self.dtype,
        )
        fused: list[_FusedQKV | None] = []
        for layer in self.encoder.layers:
            attn = layer.self_attn
            projections = attn.q_proj, attn.k_proj, attn.v_proj
            if not all(self._plain_projection(p) for p in projections):
                fused.append(None)
                continue
            weights = tuple(p.weight.detach() for p in projections)
            biases = None
            if any(p.bias is not None for p in projections):
                with torch.inference_mode(False):
                    biases = tuple(
                        p.bias.detach() if p.bias is not None else p.weight.new_zeros(self.embed_dim)
                        for p in projections
                    )
            candidate = _FusedQKV.from_projections(weights, biases)
            matches = []
            for batch in self.batch_sizes:
                x = probe[:batch]
                reference = torch.cat([p(x) for p in projections], dim=-1)
                matches.append((candidate.project(x) == reference).all())
            fused.append(candidate if torch.stack(matches).all().item() else None)
        return fused

    def _sync_fused_qkv(self) -> None:
        for entry in self._fused_qkv:
            if entry is not None:
                entry.sync_if_stale()

    def _triton_qkv_split_into_cache(
        self,
        qkv: torch.Tensor,
        k_dst: torch.Tensor,
        v_dst: torch.Tensor,
        batch: int,
        head_dim: int,
    ) -> torch.Tensor:
        q = torch.empty((batch, self.num_heads, self.unit_length, head_dim), dtype=self.dtype, device=self.device)
        _fused_qkv_split_cache_kernel[(batch * self.unit_length, self.num_heads)](
            qkv,
            q,
            k_dst,
            v_dst,
            k_dst.stride(0),
            k_dst.stride(1),
            unit_len=self.unit_length,
            num_heads=self.num_heads,
            head_dim=head_dim,
            embed_dim=self.embed_dim,
            block_hd=triton.next_power_of_2(head_dim),
            q_scale=self._triton_qkv_prescale,
            num_warps=2 if head_dim <= 64 else 4,
        )
        return q

    def _project_qkv_into_cache(
        self,
        layer_index: int,
        attention: nn.Module,
        normed: torch.Tensor,
        k_dst: torch.Tensor,
        v_dst: torch.Tensor,
        batch: int,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Write KV and return Q heads, current K/V rows and SDPA scale. Keep chunk-0 fallback strides."""
        fused_entry = self._fused_qkv[layer_index] if self._fused_qkv else None
        if (
            self._use_triton_qkv_split
            and fused_entry is not None
            and _is_power_of_two_scale(scale := float(attention.scaling))
            and self._triton_qkv_prescale in (1.0, scale)
            and self.num_heads * head_dim == self.embed_dim
            and k_dst.shape == v_dst.shape == (batch, self.unit_length, self.embed_dim)
            and k_dst.device == v_dst.device == self.device
            and k_dst.dtype == v_dst.dtype == self.dtype
            and not (k_dst.is_neg() or v_dst.is_neg())
            and k_dst.stride() == v_dst.stride()
            and k_dst.stride(-1) == 1
            and k_dst.stride(1) >= self.embed_dim
            and k_dst.stride(0) >= self.unit_length * k_dst.stride(1)
        ):
            qkv = fused_entry.project(normed)
            if (
                qkv.is_contiguous()
                and not qkv.is_neg()
                and qkv.shape == (batch, self.unit_length, 3 * self.embed_dim)
                and qkv.device == self.device
                and qkv.dtype == self.dtype
            ):
                q = self._triton_qkv_split_into_cache(qkv, k_dst, v_dst, batch, head_dim)
                return q, k_dst, v_dst, scale if self._triton_qkv_prescale == 1.0 else 1.0
        query, key, value = self._project_qkv(layer_index, attention, normed)
        k_dst.copy_(key)
        v_dst.copy_(value)
        return query.view(batch, self.unit_length, self.num_heads, head_dim).transpose(1, 2), key, value, 1.0

    def _project_qkv(
        self, layer_index: int, attention: nn.Module, normed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply Whisper's scaling after rounding the projected query."""
        fused = self._fused_qkv[layer_index] if self._fused_qkv else None
        if fused is not None:
            query, key, value = fused.project(normed).split(self.embed_dim, dim=-1)
        else:
            query, key, value = attention.q_proj(normed), attention.k_proj(normed), attention.v_proj(normed)
        return query * attention.scaling, key, value

    def _verify_triton_qkv_split(self, scale: float, hd: int) -> bool:
        """Compare the split and SDPA against the original layouts for every capture geometry."""
        check_batches = tuple(b for b in self.batch_sizes if b <= self._cache.shape[2])
        if not check_batches:
            return False
        t = self.unit_length
        probe = torch.randn(
            (self.max_batch, t, 3 * self.embed_dim),
            generator=torch.Generator(device=self.device).manual_seed(0),
            dtype=self.dtype,
            device=self.device,
        )
        # A power-of-two scale can still round a subnormal Q or prevent QK overflow.
        if scale < 1.0:
            q, k, v = probe[0].view(t, 3, self.num_heads, hd).unbind(1)
            q[:, 0] = torch.finfo(self.dtype).tiny * 1.03125
            k[:, 0] = v[:, 0] = 0
            k[0, 0] = 2.0**123
            v[0, 0] = 1
            if self.num_heads > 1:
                q[:, 1] = 2.0**120
                k[:, 1] = v[:, 1] = 0
                k[0, 1] = 256.0 / hd
                v[0, 1] = 1

        def heads(x: torch.Tensor) -> torch.Tensor:
            return x.unflatten(-1, (self.num_heads, hd)).transpose(1, 2)

        sdpa_scale = scale if self._triton_qkv_prescale == 1.0 else 1.0
        lengths = (0, *self.cache_buckets) if self._chunk0_eligible else self.cache_buckets
        for batch, past in itertools.product(check_batches, lengths):
            _, cache, mask, _ = self._views(batch, past)
            k_all, v_all = cache[0].unbind(0)
            k_dst, v_dst = k_all[:, past:], v_all[:, past:]
            q_ref, k_ref, v_ref = probe[:batch].split(self.embed_dim, dim=-1)
            q_out = self._triton_qkv_split_into_cache(probe[:batch], k_dst, v_dst, batch, hd)
            if not (torch.equal(k_dst, k_ref) and torch.equal(v_dst, v_ref)):
                return False
            if not torch.equal(q_out, heads(q_ref * self._triton_qkv_prescale)):
                return False
            if past:
                mask[..., :past].fill_(_NEG_INF)
                k_ref, v_ref = k_all, v_all
            ref = _attend(heads(q_ref * scale), heads(k_ref), heads(v_ref), mask, "sdpa")
            got = _attend(q_out, heads(k_all), heads(v_all), mask, "sdpa", scale=sdpa_scale)
            if not torch.equal(got, ref):
                return False
            k_dst.zero_()
            v_dst.zero_()
            mask.zero_()
        return True

    def _warmup_triton_kv(self) -> None:
        """Compile on a private session before entering any CUDA graph pool."""
        self._use_triton_qkv_split = False
        self._triton_qkv_prescale = 1.0
        if not self._use_triton_kv:
            return
        if not self._valid_kv_view(self._cache, 1, self.max_cache_bucket, commit=True):
            self._use_triton_kv = False
            return
        dummy = StreamingAudioKVCache.for_encoder(self.encoder, self.unit_length)
        dummy.reserve(self.unit_length, dtype=self.dtype, device=self.device)
        try:
            if not self._triton_commit_kv(self._cache, [dummy], [0], self.max_cache_bucket):
                self._use_triton_kv = False
                return
            dummy.length = self.unit_length
            row = _Group(0, dummy, dummy, min(self.unit_length, self.max_cache_bucket))
            self._use_triton_kv = self._triton_gather_kv(self._cache, [row], self.max_cache_bucket)
        except Exception:
            logger.warning("Whisper Triton KV warmup failed, using torch copies", exc_info=True)
            self._use_triton_kv = False

        if (
            not self._use_triton_kv
            or self.implementation != "sdpa"
            or self.dtype != torch.bfloat16
            or not any(e is not None for e in self._fused_qkv)
        ):
            return
        hd = self.embed_dim // self.num_heads
        scale = float(self.encoder.layers[0].self_attn.scaling)
        if (
            not _is_power_of_two_scale(scale)
            or not 0 < hd <= 256
            or hd * self.num_heads != self.embed_dim
            or any(float(layer.self_attn.scaling) != scale for layer in self.encoder.layers)
        ):
            return
        for prescale in (1.0, scale) if scale != 1.0 else (1.0,):
            self._triton_qkv_prescale = prescale
            try:
                if self._verify_triton_qkv_split(scale, hd):
                    self._use_triton_qkv_split = True
                    break
            except Exception:
                logger.warning("Whisper QKV split warmup failed, using torch projections", exc_info=True)
                break
            finally:
                self._cache[0].zero_()
                self._mask.zero_()

    def _valid_kv_view(self, cache: torch.Tensor, n: int, cache_len: int, *, commit: bool) -> bool:
        """Accept non-overlapping prefixes of the graph storage within CUDA launch limits."""
        if (
            not self._use_triton_kv
            or self.device.type != "cuda"
            or cache.device != self.device
            or cache.dtype != self.dtype
            or self.dtype not in _SUPPORTED_DTYPES
            or cache.layout != torch.strided
            or cache.ndim != 5
            or cache.is_neg()
            or not 0 <= cache_len <= self.max_cache_bucket
            or not 0 < self.unit_length <= 65535
            or not 0 < self.embed_dim <= 65535 * 1024
            or self.device.index != torch.accelerator.current_device_index()
        ):
            return False
        layers, planes, batch, total, width = cache.shape
        sl, sk, sb, st, sd = cache.stride()
        return (
            layers == len(self.encoder.layers)
            and layers > 0
            and planes == 2
            and n <= batch
            and n * layers * 2 < 2**31
            and total >= cache_len + (self.unit_length if commit else 0)
            and width == self.embed_dim
            and sd == 1
            and st >= width
            and sb >= total * st
            and sk >= batch * sb
            and sl >= 2 * sk
        )

    def _valid_kv_buffer(self, buf: torch.Tensor, length: int) -> bool:
        """The pointer kernels assume a dense [layers, 2, capacity, width] session."""
        return (
            buf.device == self.device
            and buf.dtype == self.dtype
            and buf.layout == torch.strided
            and buf.is_contiguous()
            and not buf.is_neg()
            and buf.ndim == 4
            and buf.shape[0] == len(self.encoder.layers)
            and buf.shape[1] == 2
            and buf.shape[2] >= length
            and buf.shape[3] == self.embed_dim
        )

    def _triton_gather_kv(self, cache: torch.Tensor, group: list[_Group], cache_len: int) -> bool:
        """Right-align session histories in the graph cache, or decline before launch."""
        n = len(group)
        if not self._valid_kv_view(cache, n, cache_len, commit=False):
            return False
        ptrs: list[int] = []
        caps: list[int] = []
        pasts: list[int] = []
        bufs: list[torch.Tensor] = []
        for row in group:
            if not 0 <= row.past <= min(cache_len, 65535):
                return False
            pasts.append(row.past)
            if not row.past:
                ptrs.append(0)
                caps.append(0)
                continue
            if row.cache_in is None or row.past > row.cache_in.length:
                return False
            buf = row.cache_in._buffer
            if buf is None or not self._valid_kv_buffer(buf, row.past):
                return False
            bufs.append(buf)
            ptrs.append(buf.data_ptr())
            caps.append(buf.shape[2])
        if not bufs:
            return True
        stream = torch.cuda.current_stream(self.device)
        cache.record_stream(stream)
        for buf in bufs:
            buf.record_stream(stream)
        pads = [cache_len - past for past in pasts]
        meta = index_to_device(ptrs + caps + pasts + pads, self.device, dtype=torch.int64)
        num_planes = len(self.encoder.layers) * 2
        block_d, num_warps = _kv_triton_block_d(self.embed_dim)
        num_d = (self.embed_dim + block_d - 1) // block_d
        _fused_kv_gather_kernel[(n * num_planes, max(pasts), num_d)](
            cache,
            meta[:n],
            meta[n : 2 * n],
            meta[2 * n : 3 * n],
            meta[3 * n :],
            *cache.stride()[:4],
            num_planes=num_planes,
            d_dim=self.embed_dim,
            block_d=block_d,
            is_bf16=(self.dtype == torch.bfloat16),
            num_warps=num_warps,
        )
        return True

    def _triton_commit_kv(
        self,
        cache: torch.Tensor,
        caches_out: Sequence[StreamingAudioKVCache],
        pasts: Sequence[int],
        cache_len: int,
    ) -> bool:
        """Append a graph unit to each distinct session, or decline before launch."""
        n = len(caches_out)
        if len(pasts) != n or not self._valid_kv_view(cache, n, cache_len, commit=True):
            return False
        if n == 0:
            return True
        ptrs: list[int] = []
        caps: list[int] = []
        bufs: list[torch.Tensor] = []
        for c_out, past in zip(caches_out, pasts, strict=True):
            buf = c_out._buffer
            if not 0 <= past <= cache_len or buf is None or not self._valid_kv_buffer(buf, past + self.unit_length):
                return False
            bufs.append(buf)
            ptrs.append(buf.data_ptr())
            caps.append(buf.shape[2])
        if len(set(ptrs)) != n:
            return False
        stream = torch.cuda.current_stream(self.device)
        cache.record_stream(stream)
        for buf in bufs:
            buf.record_stream(stream)
        meta = index_to_device(ptrs + caps + list(pasts), self.device, dtype=torch.int64)
        num_planes = len(self.encoder.layers) * 2
        block_d, num_warps = _kv_triton_block_d(self.embed_dim)
        num_d = (self.embed_dim + block_d - 1) // block_d
        _fused_kv_commit_kernel[(n * num_planes, self.unit_length, num_d)](
            cache,
            meta[:n],
            meta[n : 2 * n],
            meta[2 * n :],
            cache_len,
            *cache.stride()[:4],
            num_planes=num_planes,
            d_dim=self.embed_dim,
            block_d=block_d,
            is_bf16=(self.dtype == torch.bfloat16),
            num_warps=num_warps,
        )
        return True

    def _views(self, batch: int, cache_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        total = cache_len + self.unit_length
        return (
            self._mel[:batch],
            self._cache[:, :, :batch, :total, :],
            self._mask[:batch, :, :, :total],
            self._position_ids[:batch],
        )

    def _is_plain_whisper_ln(self, mod: object) -> bool:
        return (
            type(mod) is nn.LayerNorm
            and mod.elementwise_affine
            and mod.normalized_shape == (self.embed_dim,)
            and isinstance(mod.eps, (float, int))
            and math.isfinite(mod.eps)
            and mod.eps > 0
            and all(type(t) is nn.Parameter and t.shape == (self.embed_dim,) for t in (mod.weight, mod.bias))
        )

    def _paged_flash_eligible(self) -> bool:
        if (
            not self._paged_flash_pool_requested
            or not self._use_triton_kv
            or _vllm_flash_attn_varlen_func is None
            or _fa_supported is None
            or self.device.type != "cuda"
            or torch.version.cuda is None
            or self.device.index != torch.accelerator.current_device_index()
            or self.dtype != torch.bfloat16
            or self.implementation != "sdpa"
            or self.max_batch < 2
            or not 0 < self.embed_dim <= 2048
            or self.num_heads <= 0
            or not 0 < self.unit_length <= self._paged_slot_cap
            or self.max_batch * self.unit_length >= 2**31
            or (self.max_batch + 1) * self._paged_nblk_per_slot >= 2**31
            or envs.VLLM_BATCH_INVARIANT
            or not _fa_supported(2)
        ):
            return False
        from transformers.activations import GELUActivation
        from transformers.models.whisper.modeling_whisper import WhisperAttention

        from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
            MiniCPMWhisperEncoder,
            MiniCPMWhisperEncoderLayer,
        )

        encoder = self.encoder
        head_dim, remainder = divmod(self.embed_dim, self.num_heads)
        if (
            remainder
            or head_dim not in _PAGED_FLASH_HEAD_DIMS
            or type(encoder) is not MiniCPMWhisperEncoder
            or not encoder.layers
            or type(encoder.layers) is not nn.ModuleList
            or type(encoder.conv1) is not nn.Conv1d
            or type(encoder.conv2) is not nn.Conv1d
            or type(encoder.embed_positions) is not nn.Embedding
            or encoder.embed_positions.weight.shape != (self.max_positions, self.embed_dim)
            or not self._is_plain_whisper_ln(encoder.layer_norm)
            or nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks
        ):
            return False
        for mod in encoder.modules():
            if isinstance(mod, _QKVReloadTracker):
                continue
            if (
                mod.training
                or "forward" in vars(mod)
                or mod._compiled_call_impl is not None
                or mod._forward_hooks
                or mod._forward_pre_hooks
                or mod._backward_hooks
                or mod._backward_pre_hooks
                or nn.utils.parametrize.is_parametrized(mod)
            ):
                return False
        for param in encoder.parameters():
            if (
                type(param) is not nn.Parameter
                or param.device != self.device
                or param.dtype != self.dtype
                or not param.is_contiguous()
                or param.is_neg()
            ):
                return False
        for layer in encoder.layers:
            attn = getattr(layer, "self_attn", None)
            if (
                type(layer) is not MiniCPMWhisperEncoderLayer
                or type(attn) is not WhisperAttention
                or attn.num_heads != self.num_heads
                or attn.head_dim != head_dim
                or attn.scaling != head_dim**-0.5
                or not all(
                    self._plain_projection(getattr(attn, name, None))
                    for name in ("q_proj", "k_proj", "v_proj", "out_proj")
                )
                or type(getattr(layer, "activation_fn", None)) is not GELUActivation
                or type(getattr(layer, "fc1", None)) is not nn.Linear
                or type(getattr(layer, "fc2", None)) is not nn.Linear
                or layer.fc1.in_features != self.embed_dim
                or layer.fc1.out_features != layer.fc2.in_features
                or layer.fc2.out_features != self.embed_dim
                or not self._is_plain_whisper_ln(getattr(layer, "self_attn_layer_norm", None))
                or not self._is_plain_whisper_ln(getattr(layer, "final_layer_norm", None))
            ):
                return False
        return True

    def _owns_paged_slot(self, slot: int, token: int, owner: StreamingAudioKVCache) -> bool:
        with self._slot_lock:
            entry = self._slot_owners[slot] if 0 <= slot < len(self._slot_owners) else None
            return entry is not None and entry[0] == token and entry[1]() is owner

    def _release_paged_slot(self, slot: int, token: int) -> None:
        with self._slot_lock:
            if 0 <= slot < len(self._slot_owners):
                entry = self._slot_owners[slot]
                if entry is not None and entry[0] == token:
                    self._slot_owners[slot] = None

    def _detach_all_paged_slots(self) -> None:
        owners: list[StreamingAudioKVCache] = []
        with self._slot_lock:
            for idx, entry in enumerate(self._slot_owners):
                if entry is not None:
                    owner = entry[1]()
                    if owner is not None:
                        owners.append(owner)
                    else:
                        self._slot_owners[idx] = None
        for owner in owners:
            owner._detach_locked(self)

    def _paged_slot_kv_views(self, slot: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= slot < self.max_batch or not 0 <= length <= self._paged_slot_cap:
            raise ValueError("Invalid paged audio KV slot or length")
        assert self._paged_k_pool is not None and self._paged_v_pool is not None
        num_layers = self._paged_k_pool.shape[0]
        stride_pos = self._paged_nblk_per_slot * _PAGED_FLASH_BLOCK_SIZE
        s0 = slot * self._paged_nblk_per_slot
        s1 = s0 + self._paged_nblk_per_slot
        k_view = self._paged_k_pool[:, s0:s1].view(num_layers, stride_pos, self.embed_dim)[:, :length, :]
        v_view = self._paged_v_pool[:, s0:s1].view(num_layers, stride_pos, self.embed_dim)[:, :length, :]
        stream = torch.accelerator.current_stream(self.device)
        k_view.record_stream(stream)
        v_view.record_stream(stream)
        return k_view, v_view

    def _acquire_paged_slot(self, session: StreamingAudioKVCache, protected: set[int]) -> int:
        if session._pool is not None:
            raise RuntimeError("Streaming audio KV cache already owns a slot")
        with self._slot_lock:
            slot = next((i for i, entry in enumerate(self._slot_owners) if entry is None), None)
            if slot is None:
                candidates = (i for i in range(self.max_batch) if i not in protected)
                slot = min(candidates, key=self._slot_lru.__getitem__, default=None)
                if slot is None:
                    raise RuntimeError("No free paged audio KV slot available for batch")
                entry = self._slot_owners[slot]
                victim = entry[1]() if entry is not None else None
                if victim is not None:
                    victim._detach_locked(self)
            if session.length:
                hist = session.history(session.length)
                if hist.is_cuda:
                    hist.record_stream(torch.accelerator.current_stream(hist.device))
                k_view, v_view = self._paged_slot_kv_views(slot, session.length)
                k_view.copy_(hist[:, 0])
                v_view.copy_(hist[:, 1])
            self._slot_token_seq += 1
            self._slot_tick += 1
            token = self._slot_token_seq
            session._bind_pool_slot(self, slot, token)
            self._slot_owners[slot] = (token, weakref.ref(session))
            self._slot_lru[slot] = self._slot_tick
            return slot

    def _touch_paged_slots(self, slots: Sequence[int]) -> None:
        with self._slot_lock:
            self._slot_tick += 1
            tick = self._slot_tick
            for slot in slots:
                self._slot_lru[slot] = tick

    def _paged_meta_views(self, batch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._paged_meta_gpu is not None
        mb = self.max_batch
        nblk = self._paged_nblk_per_slot
        slot_ids = self._paged_meta_gpu[:mb][:batch]
        pasts = self._paged_meta_gpu[mb : 2 * mb][:batch]
        seqused_k = self._paged_meta_gpu[2 * mb : 3 * mb][:batch]
        block_table = self._paged_meta_gpu[3 * mb : 3 * mb + mb * nblk].view(mb, nblk)[:batch]
        return slot_ids, pasts, seqused_k, block_table

    def _stage_paged_meta(self, batch: int, slots: Sequence[int], pasts: Sequence[int]) -> None:
        assert (
            self._paged_meta_gpu is not None
            and self._paged_meta_stager is not None
            and self._paged_meta_scratch_np is not None
            and self._paged_slot_block_table_np is not None
        )
        mb = self.max_batch
        nblk = self._paged_nblk_per_slot
        total_ints = 3 * mb + mb * nblk
        dummy = self._paged_dummy_slot
        n = len(slots)
        arr = self._paged_meta_scratch_np
        slot_h = arr[:mb]
        past_h = arr[mb : 2 * mb]
        seq_h = arr[2 * mb : 3 * mb]
        bt_h = arr[3 * mb : total_ints].reshape(mb, nblk)
        if n:
            if n > batch or len(set(slots)) != n or min(slots) < 0 or max(slots) >= mb:
                raise ValueError("Invalid or duplicate paged audio KV slot")
            if len(pasts) != n or min(pasts) < 0 or max(pasts) + self.unit_length > self._paged_slot_cap:
                raise ValueError("Invalid paged audio KV lengths")
            slot_h[:n] = slots
            past_h[:n] = pasts
            np.add(past_h[:n], self.unit_length, out=seq_h[:n])
        if n < batch:
            slot_h[n:batch] = dummy
            past_h[n:batch] = -1  # Padding reads the zero dummy slot but never scatters into it.
            seq_h[n:batch] = self.unit_length
        bt_h[:batch] = self._paged_slot_block_table_np[slot_h[:batch]]
        src = self._paged_meta_stager(arr, self.device)
        self._paged_meta_gpu.copy_(src, non_blocking=True)

    def _fused_whisper_add_ln(self, res: torch.Tensor, add: torch.Tensor, ln: nn.LayerNorm, out: torch.Tensor) -> None:
        d = self.embed_dim
        if res.shape[-1] != d or any(
            t.shape != res.shape or t.dtype != self.dtype or t.device != self.device or not t.is_contiguous()
            for t in (res, add, out)
        ):
            raise ValueError("Invalid Whisper fused residual or layer norm layout")
        n_rows = res.numel() // d
        _fused_whisper_add_ln_kernel[(n_rows,)](
            res,
            add,
            ln.weight,
            ln.bias,
            out,
            n_rows,
            d_dim=d,
            block_d=triton.next_power_of_2(d),
            eps=float(ln.eps),
            num_warps=4 if d <= 1024 else 8,
        )

    def _forward_paged(self, mel: torch.Tensor, position_ids: torch.Tensor, *, is_chunk0: bool) -> torch.Tensor:
        assert self._paged_k_pool is not None and self._paged_v_pool is not None and self._paged_q_buf is not None
        assert _vllm_flash_attn_varlen_func is not None
        encoder = self.encoder
        batch = int(mel.shape[0])
        block_d = triton.next_power_of_2(self.embed_dim)
        slot_stride = self._paged_nblk_per_slot * _PAGED_FLASH_BLOCK_SIZE * self.embed_dim
        pos_stride = self.embed_dim
        slot_ids, pasts, seqused_k, block_table = self._paged_meta_views(batch)
        cu_q = self._paged_cu_q[batch]
        q_buf = self._paged_q_buf[: batch * self.unit_length]

        hidden = nn.functional.gelu(encoder.conv1(mel))
        hidden = nn.functional.gelu(encoder.conv2(hidden)).permute(0, 2, 1)
        if is_chunk0:
            hidden = hidden[:, : self.unit_length, :].contiguous()
        else:
            prefix = _extra_context_trim(STEADY_PREFIX_EXTRA_FRAMES)
            hidden = hidden[:, prefix : prefix + self.unit_length, :].contiguous()
        res = (hidden + encoder.embed_positions(position_ids)).contiguous()
        norm_buf = encoder.layers[0].self_attn_layer_norm(res).contiguous()
        num_layers = len(encoder.layers)

        with torch.accelerator.device_index(self.device.index):
            for layer_index, layer in enumerate(encoder.layers):
                attention = layer.self_attn
                fused_entry = self._fused_qkv[layer_index] if self._fused_qkv else None
                if fused_entry is not None:
                    qkv = fused_entry.project(norm_buf)
                else:
                    qkv = torch.cat(
                        (attention.q_proj(norm_buf), attention.k_proj(norm_buf), attention.v_proj(norm_buf)),
                        dim=-1,
                    )
                if (
                    qkv.shape != (batch, self.unit_length, 3 * self.embed_dim)
                    or qkv.dtype != self.dtype
                    or qkv.device != self.device
                ):
                    raise ValueError("Invalid Whisper paged QKV layout")
                qkv = qkv.contiguous()
                k_pool_l = self._paged_k_pool[layer_index]
                v_pool_l = self._paged_v_pool[layer_index]
                _fused_qkv_scatter_paged_pool_kernel[(batch * self.unit_length,)](
                    qkv,
                    q_buf,
                    k_pool_l,
                    v_pool_l,
                    slot_ids,
                    pasts,
                    slot_stride,
                    pos_stride,
                    unit_len=self.unit_length,
                    d_dim=self.embed_dim,
                    block_d=block_d,
                    num_warps=4 if self.embed_dim <= 1024 else 8,
                )
                out = _vllm_flash_attn_varlen_func(
                    q_buf,
                    k_pool_l,
                    v_pool_l,
                    max_seqlen_q=self.unit_length,
                    cu_seqlens_q=cu_q,
                    max_seqlen_k=self._paged_slot_cap,
                    seqused_k=seqused_k,
                    block_table=block_table,
                    softmax_scale=float(attention.scaling),
                    causal=False,
                    fa_version=2,
                ).view(batch, self.unit_length, self.embed_dim)
                attn_out = attention.out_proj(out)
                if not attn_out.is_contiguous():
                    attn_out = attn_out.contiguous()
                self._fused_whisper_add_ln(res, attn_out, layer.final_layer_norm, norm_buf)
                mlp_out = layer.fc2(layer.activation_fn(layer.fc1(norm_buf)))
                if not mlp_out.is_contiguous():
                    mlp_out = mlp_out.contiguous()
                next_ln = (
                    encoder.layers[layer_index + 1].self_attn_layer_norm
                    if layer_index + 1 < num_layers
                    else encoder.layer_norm
                )
                self._fused_whisper_add_ln(res, mlp_out, next_ln, norm_buf)

        embeds = self.projection(norm_buf)
        return self.pooler(embeds.transpose(1, 2)).transpose(1, 2)

    def capture(self) -> None:
        """Capture while idle. Replacing parameter storage requires a fresh capture.

        Complete weight updates between submissions and order the replay stream
        after the writer. The replay lock only orders users of this graph.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("cannot capture the streaming audio encoder graph mid-capture")
        with self._exclusive_submission():
            try:
                try:
                    self._capture()
                except RuntimeError as exc:
                    if not self._use_paged_flash_pool or isinstance(exc, torch.OutOfMemoryError):
                        raise
                    # The paged pool passed _paged_flash_eligible() but failed to run, for example when this
                    # driver cannot load the FA2 kernels. Keep the SDPA graphs instead of leaving the encoder eager.
                    logger.warning(
                        "Paged FlashAttention Whisper KV pool failed during capture; capturing the non-paged graphs",
                        exc_info=True,
                    )
                    self._paged_flash_pool_requested = False
                    self._capture()
            finally:
                if self._replay_done is not None and self.device.type == "cuda":
                    torch.accelerator.current_stream(self.device).record_event(self._replay_done)

    def _capture(self) -> None:
        from vllm.platforms import current_platform

        if not self.encoder.layers:
            raise ValueError("streaming audio encoder needs at least one layer")
        if self._graphs or self._chunk0_graphs or self._paged_graphs or self._paged_chunk0_graphs:
            if self._replay_done is not None:
                self._replay_done.synchronize()
            self._detach_all_paged_slots()
            torch.accelerator.current_stream(self.device).synchronize()
            self._graphs.clear()
            self._chunk0_graphs.clear()
            self._paged_graphs.clear()
            self._paged_chunk0_graphs.clear()
        self.clear_silent_start()
        batch, total = self.max_batch, self.max_cache_bucket + self.unit_length
        self._paged_slot_cap = total
        self._paged_nblk_per_slot = math.ceil(total / _PAGED_FLASH_BLOCK_SIZE)
        self._paged_dummy_slot = self.max_batch
        self._use_paged_flash_pool = self._paged_flash_eligible()
        sdpa_batch_sizes = (
            tuple(b for b in self.batch_sizes if b == 1) if self._use_paged_flash_pool else self.batch_sizes
        )
        paged_batch_sizes = tuple(b for b in self.batch_sizes if b >= 2) if self._use_paged_flash_pool else ()
        cache_batch = max(sdpa_batch_sizes, default=1)
        zeros = functools.partial(torch.zeros, dtype=self.dtype, device=self.device)
        self._mel = zeros((batch, int(self.encoder.config.num_mel_bins), self.unit_frames))
        self._mel_pinned = PinnedHostBuffer(slots=16)
        self._mel_pinned.prewarm(self._mel.numel(), self.dtype, self.device, count=4)
        self._mel_f32_gpu = (
            torch.empty_like(self._mel, dtype=torch.float32)
            if self.dtype == torch.bfloat16 and self.device.type == "cuda" and torch.version.cuda is not None
            else None
        )
        self._mel_pinned_f32 = PinnedHostBuffer(slots=16) if self._mel_f32_gpu is not None else None
        if self._mel_pinned_f32 is not None:
            self._mel_pinned_f32.prewarm(self._mel.numel(), torch.float32, self.device, count=4)
        self._mel_pinned_chunk0 = PinnedHostBuffer(slots=16) if self._chunk0_eligible else None
        if self._mel_pinned_chunk0 is not None:
            chunk0_elems = batch * int(self.encoder.config.num_mel_bins) * self.chunk0_frames
            self._mel_pinned_chunk0.prewarm(chunk0_elems, self.dtype, self.device, count=4)
        self._cache = zeros((len(self.encoder.layers), 2, cache_batch, total, self.embed_dim))
        self._mask = zeros((cache_batch, 1, self.unit_length, total))
        self._position_ids = torch.zeros((batch, self.unit_length), dtype=torch.long, device=self.device)
        self._positions = torch.arange(self.max_positions, device=self.device)
        self._mask_cols = torch.arange(total, device=self.device)
        if self._use_paged_flash_pool:
            head_dim = self.embed_dim // self.num_heads
            num_blocks = (self.max_batch + 1) * self._paged_nblk_per_slot
            self._paged_k_pool = zeros(
                (len(self.encoder.layers), num_blocks, _PAGED_FLASH_BLOCK_SIZE, self.num_heads, head_dim)
            )
            self._paged_v_pool = zeros(
                (len(self.encoder.layers), num_blocks, _PAGED_FLASH_BLOCK_SIZE, self.num_heads, head_dim)
            )
            self._paged_q_buf = torch.empty(
                (batch * self.unit_length, self.num_heads, head_dim), dtype=self.dtype, device=self.device
            )
            total_meta = 3 * self.max_batch + self.max_batch * self._paged_nblk_per_slot
            self._paged_meta_gpu = torch.zeros((total_meta,), dtype=torch.int32, device=self.device)
            self._paged_meta_stager = DeviceStager(dtype=torch.int32, slots=16, group=4, capacity=total_meta)
            self._paged_meta_scratch_np = np.zeros((total_meta,), dtype=np.int32)
            if self.device.type == "cuda":
                with torch.inference_mode(False):
                    for _ in range(4):
                        _ = self._paged_meta_stager(self._paged_meta_scratch_np, self.device)
                torch.accelerator.current_stream(self.device).synchronize()
            self._paged_slot_block_table_np = np.arange(
                (self.max_batch + 1) * self._paged_nblk_per_slot, dtype=np.int32
            ).reshape(self.max_batch + 1, self._paged_nblk_per_slot)
            self._paged_cu_q = {
                bsz: torch.arange(
                    0,
                    (bsz + 1) * self.unit_length,
                    self.unit_length,
                    dtype=torch.int32,
                    device=self.device,
                )
                for bsz in paged_batch_sizes
            }
            if self._replay_done is None:
                self._replay_done = torch.Event(device=self.device)
        else:
            self._paged_k_pool = None
            self._paged_v_pool = None
            self._paged_q_buf = None
            self._paged_meta_gpu = None
            self._paged_meta_stager = None
            self._paged_meta_scratch_np = None
            self._paged_slot_block_table_np = None
            self._paged_cu_q = {}
        self._fused_qkv = self._build_fused_qkv()
        if any(entry is not None and entry.w_packed is not None for entry in self._fused_qkv):
            if not hasattr(self.encoder, "_whisper_qkv_reload"):
                self.encoder.add_module("_whisper_qkv_reload", _QKVReloadTracker())
            self._qkv_reload = self.encoder._whisper_qkv_reload
            self._qkv_generation = self._qkv_reload.generation
            if self._replay_done is None:
                self._replay_done = torch.Event(device=self.device)
        self._warmup_triton_kv()
        # Overlapping Whisper and SigLIP replays must not alias graph intermediates.
        pool = None if self.isolated_pool else current_platform.get_global_graph_pool()
        current_stream = torch.cuda.current_stream(self.device)
        for key in itertools.product(sdpa_batch_sizes, self.cache_buckets):
            views = self._views(*key)
            warmup_stream = torch.cuda.Stream(device=self.device)
            warmup_stream.wait_stream(current_stream)
            with torch.cuda.stream(warmup_stream), torch.inference_mode():
                for _ in range(3):
                    self._forward(*views, key[1])
            current_stream.wait_stream(warmup_stream)
            graph = torch.cuda.CUDAGraph()
            with pause_gc_during_capture(), torch.inference_mode(), torch.cuda.graph(graph, pool=pool):
                self._graphs[key] = (graph, self._forward(*views, key[1]))
            if self.isolated_pool and pool is None:
                pool = graph.pool()
        if self._chunk0_eligible:
            for bsz in sdpa_batch_sizes:
                mel0 = self._mel[:bsz, :, : self.chunk0_frames]
                cache0 = self._cache[:, :, :bsz, : self.unit_length, :]
                mask0 = self._mask[:bsz, :, :, : self.unit_length]
                pos0 = self._position_ids[:bsz]
                mask0.fill_(0.0)
                pos0.copy_(self._positions[: self.unit_length].unsqueeze(0))
                warmup_stream = torch.cuda.Stream(device=self.device)
                warmup_stream.wait_stream(current_stream)
                with torch.cuda.stream(warmup_stream), torch.inference_mode():
                    for _ in range(3):
                        self._forward_chunk0(mel0, cache0, mask0, pos0)
                current_stream.wait_stream(warmup_stream)
                graph0 = torch.cuda.CUDAGraph()
                with pause_gc_during_capture(), torch.inference_mode(), torch.cuda.graph(graph0, pool=pool):
                    self._chunk0_graphs[bsz] = (graph0, self._forward_chunk0(mel0, cache0, mask0, pos0))
                if self.isolated_pool and pool is None:
                    pool = graph0.pool()
        if self._use_paged_flash_pool:
            for bsz in paged_batch_sizes:
                # Warmup and capture route all rows to dummy_slot so live slots stay untouched.
                self._stage_paged_meta(bsz, (), ())
                mel_p = self._mel[:bsz]
                pos_p = self._position_ids[:bsz]
                pos_p.copy_(self._positions[: self.unit_length].unsqueeze(0))
                warmup_stream = torch.cuda.Stream(device=self.device)
                warmup_stream.wait_stream(current_stream)
                with torch.cuda.stream(warmup_stream), torch.inference_mode():
                    for _ in range(3):
                        self._forward_paged(mel_p, pos_p, is_chunk0=False)
                current_stream.wait_stream(warmup_stream)
                graph_p = torch.cuda.CUDAGraph()
                with pause_gc_during_capture(), torch.inference_mode(), torch.cuda.graph(graph_p, pool=pool):
                    self._paged_graphs[bsz] = (graph_p, self._forward_paged(mel_p, pos_p, is_chunk0=False))
                if self.isolated_pool and pool is None:
                    pool = graph_p.pool()
                if self._chunk0_eligible:
                    mel0_p = self._mel[:bsz, :, : self.chunk0_frames]
                    warmup_stream = torch.cuda.Stream(device=self.device)
                    warmup_stream.wait_stream(current_stream)
                    with torch.cuda.stream(warmup_stream), torch.inference_mode():
                        for _ in range(3):
                            self._forward_paged(mel0_p, pos_p, is_chunk0=True)
                    current_stream.wait_stream(warmup_stream)
                    graph0_p = torch.cuda.CUDAGraph()
                    with pause_gc_during_capture(), torch.inference_mode(), torch.cuda.graph(graph0_p, pool=pool):
                        self._paged_chunk0_graphs[bsz] = (
                            graph0_p,
                            self._forward_paged(mel0_p, pos_p, is_chunk0=True),
                        )
                    if self.isolated_pool and pool is None:
                        pool = graph0_p.pool()

    def _forward(
        self,
        mel: torch.Tensor,
        cache: torch.Tensor,
        mask: torch.Tensor,
        position_ids: torch.Tensor,
        cache_len: int,
    ) -> torch.Tensor:
        encoder = self.encoder
        batch = mel.shape[0]
        hidden = nn.functional.gelu(encoder.conv1(mel))
        hidden = nn.functional.gelu(encoder.conv2(hidden)).permute(0, 2, 1)
        prefix = _extra_context_trim(STEADY_PREFIX_EXTRA_FRAMES)
        hidden = hidden[:, prefix : prefix + self.unit_length, :]
        hidden = hidden + encoder.embed_positions(position_ids)
        head_dim = self.embed_dim // self.num_heads
        for layer_index, layer in enumerate(encoder.layers):
            attention = layer.self_attn
            residual = hidden
            normed = layer.self_attn_layer_norm(hidden)
            k_dst = cache[layer_index, 0, :, cache_len : cache_len + self.unit_length, :]
            v_dst = cache[layer_index, 1, :, cache_len : cache_len + self.unit_length, :]
            q, _, _, sdpa_scale = self._project_qkv_into_cache(
                layer_index, attention, normed, k_dst, v_dst, batch, head_dim
            )
            k_all = cache[layer_index, 0].view(batch, -1, self.num_heads, head_dim).transpose(1, 2)
            v_all = cache[layer_index, 1].view(batch, -1, self.num_heads, head_dim).transpose(1, 2)
            attended = _attend(q, k_all, v_all, mask, self.implementation, scale=sdpa_scale)
            attended = attended.transpose(1, 2).reshape(batch, self.unit_length, self.embed_dim)
            hidden = residual + attention.out_proj(attended)
            residual = hidden
            hidden = layer.activation_fn(layer.fc1(layer.final_layer_norm(hidden)))
            hidden = residual + layer.fc2(hidden)
        hidden = encoder.layer_norm(hidden)
        embeds = self.projection(hidden)
        return self.pooler(embeds.transpose(1, 2)).transpose(1, 2)

    def _forward_chunk0(
        self,
        mel: torch.Tensor,
        cache: torch.Tensor,
        mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        encoder = self.encoder
        batch = mel.shape[0]
        hidden = nn.functional.gelu(encoder.conv1(mel))
        hidden = nn.functional.gelu(encoder.conv2(hidden)).permute(0, 2, 1)
        hidden = hidden[:, : self.unit_length, :]
        hidden = hidden + encoder.embed_positions(position_ids)
        head_dim = self.embed_dim // self.num_heads
        for layer_index, layer in enumerate(encoder.layers):
            attention = layer.self_attn
            residual = hidden
            normed = layer.self_attn_layer_norm(hidden)
            k_dst = cache[layer_index, 0]
            v_dst = cache[layer_index, 1]
            q, key, value, sdpa_scale = self._project_qkv_into_cache(
                layer_index, attention, normed, k_dst, v_dst, batch, head_dim
            )
            k_all = key.view(batch, self.unit_length, self.num_heads, head_dim).transpose(1, 2)
            v_all = value.view(batch, self.unit_length, self.num_heads, head_dim).transpose(1, 2)
            attended = _attend(q, k_all, v_all, mask, self.implementation, scale=sdpa_scale)
            attended = attended.transpose(1, 2).reshape(batch, self.unit_length, self.embed_dim)
            hidden = residual + attention.out_proj(attended)
            residual = hidden
            hidden = layer.activation_fn(layer.fc1(layer.final_layer_norm(hidden)))
            hidden = residual + layer.fc2(hidden)
        hidden = encoder.layer_norm(hidden)
        embeds = self.projection(hidden)
        return self.pooler(embeds.transpose(1, 2)).transpose(1, 2)

    def clear_silent_start(self) -> None:
        self._silent_start = None

    def _is_silent_start(self, chunks: Sequence[StreamingAudioChunk]) -> bool:
        # Restrict reuse to one exact BF16 batch geometry. A different
        # number of rows can select different linear kernels and rounding.
        return (
            self._cache_silent_start
            and len(chunks) == min(2, self.max_batch)
            and all(
                c.cache is None
                and c.use_extra_context
                and c.prefix_extra_frames == 0
                and c.suffix_extra_frames == 2
                and c.feature_length == self.unit_frames - 2
                and c.features.device.type == "cpu"
                and c.features.dtype == torch.float32
                and c.features.shape == (1, self.encoder.config.num_mel_bins, self.unit_frames - 2)
                and bool((c.features == -1.5).all())
                for c in chunks
            )
        )

    def _copy_silent_start(self) -> tuple[list[torch.Tensor | None], list[StreamingAudioKVCache | None]]:
        assert self._silent_start is not None
        saved, ready = self._silent_start
        stream = torch.accelerator.current_stream(self.device)
        stream.wait_event(ready)
        outputs: list[torch.Tensor | None] = []
        caches: list[StreamingAudioKVCache | None] = []
        for embed, kv in saved:
            cache = StreamingAudioKVCache.for_encoder(self.encoder, self.page_positions)
            length = int(kv.shape[2])
            cache.reserve(max(length, self._session_page_positions), dtype=self.dtype, device=self.device)
            cache.commit(0, kv)
            cache.length = length
            outputs.append(embed.clone())
            caches.append(cache)
            embed.record_stream(stream)
            kv.record_stream(stream)
        return outputs, caches

    def encode(
        self,
        chunks: Sequence[StreamingAudioChunk],
    ) -> tuple[list[torch.Tensor | None], list[StreamingAudioKVCache | None]]:
        with self._guard_replay():
            locked: list[StreamingAudioKVCache] = []
            try:
                for chunk in chunks:
                    cache = chunk.cache
                    if not isinstance(cache, StreamingAudioKVCache):
                        continue
                    if not cache._in_use.acquire(blocking=False):
                        raise ValueError("Each streaming audio cache must belong to one row in one submission")
                    locked.append(cache)
                for cache in locked:
                    if (cache.num_layers, cache.num_heads, cache.embed_dim) != (
                        len(self.encoder.layers),
                        self.num_heads,
                        self.embed_dim,
                    ):
                        raise ValueError("Incompatible streaming audio KV cache dimensions")
                    if not 0 <= cache.length <= cache.capacity:
                        raise ValueError("Invalid committed streaming audio KV length")
                    if cache._pool is not None and cache._pool is not self:
                        cache.detach_from_pool()
                return self._encode(chunks)
            finally:
                for cache in locked:
                    cache._in_use.release()

    def _encode(
        self, chunks: Sequence[StreamingAudioChunk]
    ) -> tuple[list[torch.Tensor | None], list[StreamingAudioKVCache | None]]:
        outputs: list[torch.Tensor | None] = [None] * len(chunks)
        caches: list[StreamingAudioKVCache | None] = [chunk.cache for chunk in chunks]
        has_chunk0_graphs = bool(self._chunk0_graphs or self._paged_chunk0_graphs)
        if self._qkv_reload is not None and self._qkv_generation != self._qkv_reload.generation:
            self.clear_silent_start()
            for entry in self._fused_qkv:
                if entry is not None:
                    entry.versions = ()
            self._qkv_generation = self._qkv_reload.generation
        if self._is_silent_start(chunks):
            if self._silent_start is not None:
                return self._copy_silent_start()
            eager_outputs, eager_caches = encode_streaming_audio_batch(
                self.encoder,
                self.projection,
                self.pooler,
                chunks,
                pool_step=self.pool_step,
                page_positions=self.page_positions,
            )
            saved = [
                (x.clone(), cache.history(cache.length).clone())
                for x, cache in zip(eager_outputs, eager_caches, strict=True)
                if x is not None and isinstance(cache, StreamingAudioKVCache)
            ]
            if len(saved) == len(chunks):
                ready = torch.Event(device=self.device)
                ready.record()
                self._silent_start = saved, ready
            return eager_outputs, eager_caches

        steady: list[_Group] = []
        chunk0: list[int] = []
        eager: list[int] = []
        for index, chunk in enumerate(chunks):
            cache_in = chunk.cache
            if has_chunk0_graphs and row_is_chunk0(chunk, expected_frames=self.chunk0_frames):
                chunk0.append(index)
                continue
            reset = cache_in is not None and cache_in.length + self.unit_length >= self.max_positions
            past = 0 if reset or cache_in is None else cache_in.length
            if not row_is_steady(chunk, expected_frames=self.unit_frames) or past > self.max_cache_bucket:
                eager.append(index)
                continue
            if reset and cache_in is not None and cache_in._is_pooled_in(self):
                cache_in.length = 0
                cache_out = cache_in
            else:
                cache_out = StreamingAudioKVCache.for_encoder(self.encoder, self.page_positions) if reset else cache_in
            steady.append(_Group(index, cache_in, cache_out, past))
        for start in range(0, len(chunk0), self.max_batch):
            self._replay_chunk0(chunk0[start : start + self.max_batch], chunks, outputs, caches)
        for start in range(0, len(steady), self.max_batch):
            self._replay(steady[start : start + self.max_batch], chunks, outputs, caches)
        if eager:
            for i in eager:
                cache = caches[i]
                if cache is not None and cache._pool is self:
                    cache._detach_locked(self)
            eager_outputs, eager_caches = encode_streaming_audio_batch(
                self.encoder,
                self.projection,
                self.pooler,
                [chunks[i] for i in eager],
                pool_step=self.pool_step,
                page_positions=self.page_positions,
            )
            for index, output, cache in zip(eager, eager_outputs, eager_caches, strict=True):
                outputs[index], caches[index] = output, cache
        return outputs, caches

    @contextmanager
    def _exclusive_submission(self) -> Iterator[None]:
        if not self._replay_lock.acquire(blocking=False):
            raise RuntimeError("Concurrent submissions to one streaming audio CUDA graph are unsupported")
        try:
            yield
        finally:
            self._replay_lock.release()

    @contextmanager
    def _guard_replay(self) -> Iterator[None]:
        # Order the shared buffers and DeviceStager group fences across owner and side streams.
        with self._exclusive_submission():
            if self._replay_done is not None:
                torch.accelerator.current_stream(self.device).wait_event(self._replay_done)
            try:
                yield
            finally:
                if self._replay_done is not None:
                    torch.accelerator.current_stream(self.device).record_event(self._replay_done)

    def _stage_mel(self, mel_dst: torch.Tensor, features: Sequence[torch.Tensor]) -> None:
        n = len(features)
        if n == 0:
            return
        if n > mel_dst.shape[0]:
            raise ValueError("more streaming audio chunks than graph rows")
        dst = mel_dst[:n]
        srcs = []
        for feature in features:
            if feature.ndim == 3 and feature.shape[0] == 1:
                feature = feature[0]
            if feature.shape != dst.shape[1:]:
                raise ValueError("expected one mel matrix per streaming audio chunk with the graph frame count")
            srcs.append(feature)
        if all(s.device.type == "cpu" for s in srcs):
            staging = getattr(self, "_mel_f32_gpu", None)
            cast = staging is not None and all(s.dtype == torch.float32 for s in srcs)
            pinned = self._mel_pinned_f32 if cast else self._mel_pinned
            if dst.shape[-1] == self.chunk0_frames and self._mel_pinned_chunk0 is not None:
                pinned = self._mel_pinned_chunk0
            if pinned is not None:
                target = staging.view(-1)[: dst.numel()].view_as(dst) if cast else dst
                with pinned.stage(dst.shape, target.dtype, self.device, min_elements=self._mel.numel()) as host:
                    for slot, src in enumerate(srcs):
                        host[slot].copy_(src)
                    target.copy_(host, non_blocking=True)
                if cast:
                    dst.copy_(target)
                return
        if all(s.device == self.device and s.dtype == self.dtype for s in srcs):
            if n == 1:
                dst[0].copy_(srcs[0])
                return
            from vllm_omni.model_executor.models.minicpmo_4_5.duplex.incremental_fbank import (
                _try_stack_contiguous_views,
            )

            stacked_src = _try_stack_contiguous_views(srcs)
            if stacked_src is not None:
                if stacked_src.untyped_storage().data_ptr() == dst.untyped_storage().data_ptr():
                    stacked_src = stacked_src.clone()
                dst.copy_(stacked_src)
                return
            torch._foreach_copy_([mel_dst[slot] for slot in range(n)], srcs)
            return
        for slot, src in enumerate(srcs):
            mel_dst[slot].copy_(src.to(device=self.device, dtype=self.dtype))

    @torch.inference_mode()
    def _replay_chunk0(
        self,
        indices: list[int],
        chunks: Sequence[StreamingAudioChunk],
        outputs: list[torch.Tensor | None],
        caches: list[StreamingAudioKVCache | None],
    ) -> None:
        n = len(indices)
        batch = select_bucket(n, self.batch_sizes)
        assert batch is not None
        if batch >= 2 and self._use_paged_flash_pool and batch in self._paged_chunk0_graphs:
            mel0 = self._mel[:batch, :, : self.chunk0_frames]
            pos0 = self._position_ids[:batch]
            pos0.copy_(self._positions[: self.unit_length].unsqueeze(0))
            self._stage_mel(mel0, [chunks[idx].features for idx in indices])
            new_caches = [StreamingAudioKVCache.for_encoder(self.encoder, self.page_positions) for _ in range(n)]
            protected: set[int] = set()
            slots: list[int] = []
            for session in new_caches:
                slot = self._acquire_paged_slot(session, protected)
                protected.add(slot)
                slots.append(slot)
            self._stage_paged_meta(batch, slots, [0] * n)
            self._sync_fused_qkv()
            graph0, pooled0 = self._paged_chunk0_graphs[batch]
            graph0.replay()
            cloned = pooled0[:n, : self.chunk0_pooled_length].clone()
            for row_idx, idx in enumerate(indices):
                new_caches[row_idx].length = self.unit_length
                outputs[idx] = cloned[row_idx]
                caches[idx] = new_caches[row_idx]
            return
        mel0 = self._mel[:batch, :, : self.chunk0_frames]
        cache0 = self._cache[:, :, :batch, : self.unit_length, :]
        mask0 = self._mask[:batch, :, :, : self.unit_length]
        pos0 = self._position_ids[:batch]
        mask0.fill_(0.0)
        pos0.copy_(self._positions[: self.unit_length].unsqueeze(0))
        self._stage_mel(mel0, [chunks[idx].features for idx in indices])
        self._sync_fused_qkv()
        graph0, pooled0 = self._chunk0_graphs[batch]
        graph0.replay()
        cloned = pooled0[:n, : self.chunk0_pooled_length].clone()
        new_caches = [StreamingAudioKVCache.for_encoder(self.encoder, self.page_positions) for _ in range(n)]
        self._commit_kv(cache0, new_caches, [0] * n, 0)
        for slot, idx in enumerate(indices):
            outputs[idx] = cloned[slot]
            caches[idx] = new_caches[slot]

    def _commit_kv(
        self, cache: torch.Tensor, sessions: list[StreamingAudioKVCache], pasts: list[int], cache_len: int
    ) -> None:
        """Publish session lengths only after the whole batch has been submitted."""
        for session, past in zip(sessions, pasts, strict=True):
            length = past + self.unit_length
            if not session.capacity:
                length = max(length, self._session_page_positions)
            session.reserve(length, dtype=self.dtype, device=self.device)
        if not self._triton_commit_kv(cache, sessions, pasts, cache_len):
            dsts: list[torch.Tensor] = []
            srcs: list[torch.Tensor] = []
            for slot, (session, past) in enumerate(zip(sessions, pasts, strict=True)):
                assert session._buffer is not None
                dsts.append(session._buffer[:, :, past : past + self.unit_length])
                srcs.append(cache[:, :, slot, cache_len : cache_len + self.unit_length, :])
            if dsts:
                torch._foreach_copy_(dsts, srcs)
        for session, past in zip(sessions, pasts, strict=True):
            session.length = past + self.unit_length

    @torch.inference_mode()
    def _replay_paged(
        self,
        group: list[_Group],
        batch: int,
        chunks: Sequence[StreamingAudioChunk],
        outputs: list[torch.Tensor | None],
        caches: list[StreamingAudioKVCache | None],
    ) -> None:
        n = len(group)
        for row in group:
            if not 0 <= row.past <= row.cache_in.length or row.past + self.unit_length > self._paged_slot_cap:
                raise ValueError("Invalid paged audio KV prefix or slot capacity")
            if row.past != row.cache_out.length:
                raise ValueError("Paged audio replay must append at the committed length")
        mel = self._mel[:batch]
        position_ids = self._position_ids[:batch]
        if n < batch:
            position_ids[n:].copy_(self._positions[: self.unit_length])
        self._stage_mel(mel, [chunks[row.index].features for row in group])
        first_past = group[0].past
        if all(row.past == first_past for row in group):
            position_ids[:n].copy_(self._positions[first_past : first_past + self.unit_length].unsqueeze(0))
        else:
            pasts_dev = index_to_device([row.past for row in group], self.device)
            position_ids[:n].copy_(pasts_dev[:, None] + self._positions[: self.unit_length].unsqueeze(0))

        protected = {row.cache_out._pool_slot for row in group if row.cache_out._pool_slot is not None}
        slots: list[int] = []
        pasts: list[int] = []
        for row in group:
            slot = row.cache_out._pool_slot
            if slot is None:
                slot = self._acquire_paged_slot(row.cache_out, protected)
                protected.add(slot)
            elif not row.cache_out._is_pooled_in(self):
                raise RuntimeError("Invalid streaming audio KV slot ownership")
            slots.append(slot)
            pasts.append(row.past)

        self._touch_paged_slots(slots)
        self._stage_paged_meta(batch, slots, pasts)
        self._sync_fused_qkv()
        graph, pooled = self._paged_graphs[batch]
        graph.replay()
        cloned = pooled[:n, : self.pooled_length].clone()
        for row_idx, row in enumerate(group):
            row.cache_out.length = row.past + self.unit_length
            outputs[row.index] = cloned[row_idx]
            caches[row.index] = row.cache_out

    @torch.inference_mode()
    def _replay(
        self,
        group: list[_Group],
        chunks: Sequence[StreamingAudioChunk],
        outputs: list[torch.Tensor | None],
        caches: list[StreamingAudioKVCache | None],
    ) -> None:
        n = len(group)
        batch = select_bucket(n, self.batch_sizes)
        assert batch is not None
        if batch >= 2 and self._use_paged_flash_pool and batch in self._paged_graphs:
            self._replay_paged(group, batch, chunks, outputs, caches)
            return
        for row in group:
            if row.cache_out._pool_slot is not None:
                row.cache_out._detach_locked(self, row.past + self.unit_length)
        cache_len = select_bucket(max((row.past for row in group), default=0), self.cache_buckets)
        assert cache_len is not None
        mel, cache, mask, position_ids = self._views(batch, cache_len)
        mask.fill_(0.0)
        if n < batch:
            mask[n:, :, :, :cache_len].fill_(_NEG_INF)
            position_ids[n:].copy_(self._positions[: self.unit_length])
        self._stage_mel(mel, [chunks[row.index].features for row in group])
        first_past = group[0].past
        if all(row.past == first_past for row in group):
            pad = cache_len - first_past
            if pad:
                mask[:n, :, :, :pad].fill_(_NEG_INF)
            position_ids[:n].copy_(self._positions[first_past : first_past + self.unit_length].unsqueeze(0))
        else:
            packed = index_to_device(
                [cache_len - row.past for row in group] + [row.past for row in group],
                self.device,
            )
            pads, pasts = packed[:n], packed[n:]
            mask_cols = getattr(self, "_mask_cols", None)
            needed_cols = cache_len + self.unit_length
            if mask_cols is None or mask_cols.numel() < needed_cols:
                mask_cols = torch.arange(
                    max(self.max_cache_bucket + self.unit_length, needed_cols),
                    device=self.device,
                )
                self._mask_cols = mask_cols
            mask[:n, :, :, :cache_len].masked_fill_(mask_cols[:cache_len] < pads[:, None, None, None], _NEG_INF)
            position_ids[:n].copy_(pasts[:, None] + self._positions[: self.unit_length].unsqueeze(0))
        if not self._triton_gather_kv(cache, group, cache_len):
            gather_dsts: list[torch.Tensor] = []
            gather_srcs: list[torch.Tensor] = []
            for slot, row in enumerate(group):
                if row.past:
                    pad = cache_len - row.past
                    gather_dsts.append(cache[:, :, slot, pad:cache_len, :])
                    gather_srcs.append(row.cache_in.history(row.past))
            if gather_dsts:
                torch._foreach_copy_(gather_dsts, gather_srcs)
        self._sync_fused_qkv()
        graph, pooled = self._graphs[(batch, cache_len)]
        graph.replay()
        cloned = pooled[:n, : self.pooled_length].clone()
        self._commit_kv(cache, [row.cache_out for row in group], [row.past for row in group], cache_len)
        for slot, row in enumerate(group):
            outputs[row.index] = cloned[slot]
            caches[row.index] = row.cache_out
