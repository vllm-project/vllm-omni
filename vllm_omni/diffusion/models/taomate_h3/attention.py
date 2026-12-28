# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming attention for TaoMate-H3.

Outside a streaming context the layer is the upstream ``MiniMaxH3Attention``
(packed varlen attention through the shared ``Attention`` layer, including its
Ulysses strategy); that path serves the audio teacher and the token refiner.

Inside a streaming context (installed by the pipeline around every student
forward) the layer implements TaoMate's causal conditioning for the live
document of the current chunk:

* condition (text) rows attend to the text rows only;
* media (audio + video) rows attend to ``[text K/V | persistent clean AV K/V | current chunk K/V]``;
* alignment-padding rows produce zeros;
* with ``condition_staged`` the document holds media rows only and the text
  K/V were written into the staged condition rows before the forward;
* in clean-commit mode the layer additionally stages its post-all-to-all
  K/V rows of the current chunk into the engine-owned segmented KV pool.

Sequence parallelism is pure Ulysses: the layer performs the sequence-to-head
all-to-all itself (as LingBot-World does) so that the persistent cache holds
full-sequence rows for this rank's head shard, and gathers back before the
output projection. Attention runs as dense FlashAttention-3 (``fa3_fwd_interface``
or ``flash_attn_interface``) on CUDA. On Ascend, BF16 and FP16 rows go through the
shared ``Attention`` layer as one unpadded packed document, so the platform-selected
backend owns the kernel. SDPA covers the remaining devices and dtypes.

``StreamContext.use_fa3`` opts one forward into vLLM's bundled varlen
FlashAttention-3 (explicit ``fa_version=3``) for CUDA BF16 rows on SM90; each
dense call then runs as one unpadded document with separate query and key/value
lengths. Wherever that kernel is not available the default path above runs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from inspect import signature
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, VideoTokenLayout
from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.distributed.comm import SeqAllToAll4D, all_to_all_5D
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3Attention
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ARDiffusionSegmentedKVState
from vllm_omni.platforms import current_omni_platform

from .qkv_pack import exchange_packed_output, exchange_packed_qkv, try_pack_qkv

if TYPE_CHECKING:
    from vllm_omni.diffusion.models.minimax_h3.npu.sp_input_exchange import InputExchange
    from vllm_omni.diffusion.models.minimax_h3.reference_isolation import MiniMaxH3ReferenceIsolation
    from vllm_omni.diffusion.models.minimax_h3.reference_kv_cache import MiniMaxH3ReferenceKVTier2State

logger = init_logger(__name__)


class StreamMode(str, Enum):
    NOISY = "noisy"
    CLEAN_COMMIT = "clean_commit"


@dataclass
class StreamContext:
    """Full-sequence metadata of the live chunk document, shared by all layers."""

    cache: ARDiffusionSegmentedKVState
    mode: StreamMode
    # Global (full packed sequence) row indices, on the compute device.
    condition_rows: torch.Tensor
    media_rows: torch.Tensor
    seq_len: int
    # ``(start, length)`` when the rows are one contiguous range (the pinned
    # phase layout: text rows, then audio and video rows); slices then replace
    # the gathers.
    condition_span: tuple[int, int] | None = None
    media_span: tuple[int, int] | None = None
    # The document holds media rows only: the condition K/V of every layer
    # already sit in the cache's staged condition rows (``condition_views``).
    condition_staged: bool = False
    # Called with the layer index before a staged-condition layer reads its
    # condition rows, e.g. to wait for an asynchronous host-to-device restore.
    before_condition_read: Callable[[int], None] | None = None
    pack_qkv: bool = False
    # Opt in to vLLM's bundled varlen FlashAttention-3 for the dense streaming
    # calls (CUDA BF16 on SM90 only; every other case keeps the default path).
    use_fa3: bool = False
    direct_fa3_output: bool = False
    direct_output_exchange: bool = False


_STREAM_CONTEXT: ContextVar[StreamContext | None] = ContextVar("taomate_h3_stream_context", default=None)


@contextmanager
def stream_context(context: StreamContext) -> Iterator[StreamContext]:
    if _STREAM_CONTEXT.get() is not None:
        raise RuntimeError("TaoMate-H3 streaming attention context is nested")
    token = _STREAM_CONTEXT.set(context)
    try:
        yield context
    finally:
        _STREAM_CONTEXT.reset(token)


def _ulysses_state() -> tuple[int, int, torch.distributed.ProcessGroup | None]:
    try:
        from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

        coordinator = get_sp_group()
    except (AssertionError, ImportError, RuntimeError):
        return 1, 0, None
    return int(coordinator.ulysses_world_size), int(coordinator.ulysses_rank), coordinator.ulysses_group


def _resolve_flash_attention():
    try:
        from vllm_omni.diffusion.attention.backends.utils.fa import flash_attn_func

        return flash_attn_func
    except Exception:  # noqa: BLE001 - fall back to SDPA below
        return None


def _build_platform_attention(*, num_heads: int, head_dim: int, softmax_scale: float, prefix: str) -> Attention:
    return Attention(
        num_heads=num_heads,
        num_kv_heads=num_heads,
        head_size=head_dim,
        softmax_scale=softmax_scale,
        causal=False,
        qkv_layout="BSND",
        role="taomate_h3.stream",
        role_category="self",
        skip_sequence_parallel=True,
        disable_kv_quant=True,
        prefix=prefix,
    )


@lru_cache(maxsize=16)
def _document_bounds(rows: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([0, rows], dtype=torch.int32, device=device)


@lru_cache(maxsize=16)
def _stream_fa3(device: torch.device, dtype: torch.dtype) -> Callable[..., torch.Tensor] | None:
    """vLLM's bundled varlen dispatcher when FA3 can serve ``dtype`` rows on ``device``.

    Resolved (and, when unavailable, logged) once per device and dtype; only
    reached for forwards that set ``StreamContext.use_fa3``.
    """
    if device.type != "cuda" or dtype != torch.bfloat16:
        return None
    from vllm_omni.diffusion.attention.backends.utils import fa

    major, minor = torch.cuda.get_device_capability(device)
    if major != 9:
        logger.warning(
            "TaoMate-H3 streaming FA3 was requested, but %s is SM%d%d, not SM90; using the default attention path",
            device,
            major,
            minor,
        )
        return None
    try:
        fa.resolve_vllm_flash_attn_version(3)
    except (ImportError, RuntimeError) as error:
        logger.warning(
            "TaoMate-H3 streaming FA3 was requested, but vLLM's bundled FlashAttention-3 is unavailable on %s "
            "(%s); using the default attention path",
            device,
            error,
        )
        return None
    varlen_func = fa._vllm_flash_attn_varlen()
    if varlen_func is None:
        logger.warning(
            "TaoMate-H3 streaming FA3 was requested, but vLLM's varlen FlashAttention dispatcher is missing; "
            "using the default attention path"
        )
        return None
    logger.info("TaoMate-H3 streaming attention uses vLLM's bundled varlen FlashAttention-3 on %s", device)
    return varlen_func


@torch.compiler.disable
def _log_pack_qkv_path(staged: bool, packed: bool, world_size: int) -> None:
    """Record which Q/K/V exchange an opt-in forward used; one line per distinct outcome.

    Called from layer 0 only. The arguments are low-cardinality on purpose:
    ``info_once`` deduplicates on the message and its arguments.
    """
    logger.info_once(
        "TaoMate-H3 qkv-pack path, %s forward, Ulysses %d: %s",
        "staged-condition (media-only)" if staged else "full-document",
        world_size,
        "direct packed exchange" if packed else "fallback to the stacked all-to-all",
    )


@lru_cache(maxsize=16)
def _fa3_supports_output_buffer(fa3_varlen_func: Callable[..., torch.Tensor]) -> bool:
    try:
        return "out" in signature(fa3_varlen_func).parameters
    except (TypeError, ValueError):
        return False


@torch.compiler.disable
def _log_output_exchange_path(staged: bool, direct: bool, world_size: int) -> None:
    logger.info_once(
        "TaoMate-H3 output exchange path, %s forward, Ulysses %d: %s",
        "staged-condition (media-only)" if staged else "full-document",
        world_size,
        "direct sequence-order exchange" if direct else "legacy reverse all-to-all",
    )


def _platform_dense_attention(
    attention: Callable[..., torch.Tensor],
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    """Run ``[rows, heads, head_dim]`` tensors as one unpadded packed document."""
    query_rows, kv_rows = query.shape[0], key.shape[0]
    metadata = AttentionMetadata(
        extra={
            "cu_seqlens_q": _document_bounds(query_rows, query.device),
            "cu_seqlens_k": _document_bounds(kv_rows, key.device),
            "max_seqlen_q": query_rows,
            "max_seqlen_k": kv_rows,
            "npu_attn_varlen": True,
        }
    )
    return attention(
        query.contiguous().unsqueeze(0),
        key.contiguous().unsqueeze(0),
        value.contiguous().unsqueeze(0),
        metadata,
    ).squeeze(0)


def _dense_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    flash_attn_func,
    platform_attention: Attention | None = None,
    fa3_varlen_func: Callable[..., torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Non-causal dense attention over ``[rows, heads, head_dim]`` tensors.

    ``fa3_varlen_func`` is the result of ``_stream_fa3`` for these rows; it has
    already been checked against their device and dtype.
    """
    if platform_attention is not None and query.device.type == "npu" and query.dtype in (torch.bfloat16, torch.float16):
        return _platform_dense_attention(platform_attention, query, key, value)
    if fa3_varlen_func is not None:
        # One unpadded document. The rows are passed as they are: the kernel
        # wrapper only copies tensors whose last dimension is strided.
        query_rows, kv_rows = query.shape[0], key.shape[0]
        return fa3_varlen_func(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=_document_bounds(query_rows, query.device),
            cu_seqlens_k=_document_bounds(kv_rows, key.device),
            max_seqlen_q=query_rows,
            max_seqlen_k=kv_rows,
            softmax_scale=scale,
            causal=False,
            fa_version=3,
            **({"out": out} if out is not None else {}),
        )
    if flash_attn_func is not None and query.is_cuda and query.dtype in (torch.bfloat16, torch.float16):
        output = flash_attn_func(
            query.unsqueeze(0),
            key.unsqueeze(0),
            value.unsqueeze(0),
            softmax_scale=scale,
            causal=False,
        )
        if isinstance(output, tuple):
            output = output[0]
        return output.squeeze(0)
    out = torch.nn.functional.scaled_dot_product_attention(
        query.transpose(0, 1).unsqueeze(0),
        key.transpose(0, 1).unsqueeze(0),
        value.transpose(0, 1).unsqueeze(0),
        scale=scale,
    )
    return out.squeeze(0).transpose(0, 1).contiguous()


class TaoMateH3StreamingAttention(MiniMaxH3Attention):
    """``MiniMaxH3Attention`` with TaoMate's persistent-KV streaming path."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Assigned by the DiT model; ``None`` keeps the layer on the base path
        # (token refiner blocks are never streamed).
        self.layer_name: str | None = None
        self.layer_index: int | None = None
        self.ulysses_world_size, self.ulysses_rank, self.ulysses_group = _ulysses_state()
        if self.num_heads % self.ulysses_world_size:
            raise ValueError(
                "TaoMate-H3 local attention heads must be divisible by the Ulysses degree: "
                f"heads={self.num_heads}, ulysses={self.ulysses_world_size}"
            )
        self.num_sp_heads = self.num_heads // self.ulysses_world_size
        self._flash_attn_func = _resolve_flash_attention()
        self.platform_attention = (
            _build_platform_attention(
                num_heads=self.num_sp_heads,
                head_dim=self.head_dim,
                softmax_scale=self.softmax_scale,
                prefix=f"{self._prefix}.stream",
            )
            if current_omni_platform.is_npu()
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope_table: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int | None = None,
        num_requests: int = 1,
        sp_seq_lens: list[int] | None = None,
        video_layout: VideoTokenLayout | None = None,
        vsa_prefix_segments: tuple[int, ...] = (),
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None = None,
        reference_kv_layer_index: int | None = None,
        reference_kv_compact: bool = False,
        reference_isolation: MiniMaxH3ReferenceIsolation | None = None,
        vdn_window: VDNLayout | None = None,
        attention_layout: int | None = None,
        input_exchange: InputExchange | None = None,
    ) -> torch.Tensor:
        context = _STREAM_CONTEXT.get()
        if context is None or self.layer_name is None:
            return super().forward(
                x,
                rope_table=rope_table,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                packed_total=packed_total,
                num_requests=num_requests,
                sp_seq_lens=sp_seq_lens,
                video_layout=video_layout,
                vsa_prefix_segments=vsa_prefix_segments,
                reference_kv_state=reference_kv_state,
                reference_kv_layer_index=reference_kv_layer_index,
                reference_kv_compact=reference_kv_compact,
                reference_isolation=reference_isolation,
                vdn_window=vdn_window,
                attention_layout=attention_layout,
                input_exchange=input_exchange,
            )
        if input_exchange is not None:
            raise ValueError("TaoMate-H3 streaming attention does not support input exchange")
        if attention_layout is not None:
            raise ValueError("TaoMate-H3 streaming attention does not support attention strategies")
        if reference_isolation is not None:
            raise ValueError("TaoMate-H3 streaming attention does not support reference isolation")
        if reference_kv_state is not None or reference_kv_layer_index is not None or reference_kv_compact:
            raise ValueError("TaoMate-H3 streaming attention does not support reference KV reuse")
        if vdn_window is not None:
            raise ValueError("TaoMate-H3 streaming attention does not support VDN windows")
        if num_requests != 1:
            raise ValueError("TaoMate-H3 streaming attention serves one live document per forward")
        if rope_table is None:
            raise ValueError("TaoMate-H3 streaming attention requires the phase RoPE table")
        total = x.shape[0]
        q, k, v, _, _ = self._project_qkv(x, rope_table)
        if self.ulysses_world_size > 1:
            # One fused sequence->head all-to-all for q/k/v:
            # (1, S/N, 3, H, D) -> (1, S, 3, H/N, D).
            packed = None
            if context.pack_qkv:
                packed = try_pack_qkv(q, k, v, self.ulysses_world_size)
                if self.layer_index == 0:
                    _log_pack_qkv_path(context.condition_staged, packed is not None, self.ulysses_world_size)
            if packed is None:
                stacked = all_to_all_5D(
                    torch.stack((q, k, v), dim=1).unsqueeze(0),
                    scatter_idx=3,
                    gather_idx=1,
                    group=self.ulysses_group,
                )
            else:
                stacked = exchange_packed_qkv(packed, self.ulysses_group)
            q, k, v = stacked[0].unbind(1)
        out = self._streaming_attention(q, k, v, context)
        if self.ulysses_world_size > 1:
            # This wire choice is independent of rank-local FA3 availability
            # and QKV packing. R1 agrees its flags at pipeline setup.
            direct_exchange = (
                context.direct_output_exchange
                and context.condition_staged
                and self.ulysses_world_size in (2, 4)
                and context.seq_len == total * self.ulysses_world_size
                and self.num_heads == self.total_num_heads
                and self.num_heads % self.ulysses_world_size == 0
                and x.dtype == torch.bfloat16
                and x.device.type == "cuda"
                and current_omni_platform.is_cuda()
            )
            if context.direct_output_exchange and self.layer_index == 0:
                _log_output_exchange_path(context.condition_staged, direct_exchange, self.ulysses_world_size)
            if direct_exchange:
                out = exchange_packed_output(out, self.ulysses_world_size, self.ulysses_group)
            else:
                out = SeqAllToAll4D.apply(self.ulysses_group, out.unsqueeze(0), 1, 2, False)[0]
        out = out.reshape(total, self.num_heads * self.head_dim)
        out, _ = self.out_proj(out)
        return out

    @torch.compiler.disable
    def _streaming_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        context: StreamContext,
    ) -> torch.Tensor:
        """Attention of the full live document with this rank's head shard."""
        seq_len = int(q.shape[0])
        if seq_len != context.seq_len:
            raise RuntimeError(
                f"{self.layer_name}: streaming attention saw {seq_len} rows, the phase document has {context.seq_len}"
            )
        scale = float(self.softmax_scale)
        assert self.layer_index is not None
        fa3_varlen_func = _stream_fa3(q.device, q.dtype) if context.use_fa3 else None
        if context.condition_staged:
            return self._staged_condition_attention(q, k, v, context, scale, fa3_varlen_func)
        condition_rows = context.condition_rows
        media_rows = context.media_rows
        c_span, m_span = context.condition_span, context.media_span
        if c_span is not None:
            q_condition = q[c_span[0] : c_span[0] + c_span[1]]
            k_condition = k[c_span[0] : c_span[0] + c_span[1]]
            v_condition = v[c_span[0] : c_span[0] + c_span[1]]
        else:
            q_condition = q.index_select(0, condition_rows)
            k_condition = k.index_select(0, condition_rows)
            v_condition = v.index_select(0, condition_rows)
        condition_out = _dense_attention(
            q_condition,
            k_condition,
            v_condition,
            scale=scale,
            flash_attn_func=self._flash_attn_func,
            platform_attention=self.platform_attention,
            fa3_varlen_func=fa3_varlen_func,
        )
        if m_span is not None:
            q_media = q[m_span[0] : m_span[0] + m_span[1]]
            k_media = k[m_span[0] : m_span[0] + m_span[1]]
            v_media = v[m_span[0] : m_span[0] + m_span[1]]
        else:
            q_media = q.index_select(0, media_rows)
            k_media = k.index_select(0, media_rows)
            v_media = v.index_select(0, media_rows)
        # One contiguous [history | media | condition] view per layer: the live
        # rows are copied into the cache's scratch rows; no per-layer
        # concatenation of the history.
        keys, values = context.cache.assemble(self.layer_index, k_condition, v_condition, k_media, v_media)
        media_out = _dense_attention(
            q_media,
            keys,
            values,
            scale=scale,
            flash_attn_func=self._flash_attn_func,
            platform_attention=self.platform_attention,
            fa3_varlen_func=fa3_varlen_func,
        )
        out = torch.zeros_like(q)
        if c_span is not None:
            out[c_span[0] : c_span[0] + c_span[1]] = condition_out
        else:
            out.index_copy_(0, condition_rows, condition_out)
        if m_span is not None:
            out[m_span[0] : m_span[0] + m_span[1]] = media_out
        else:
            out.index_copy_(0, media_rows, media_out)
        if context.mode is StreamMode.CLEAN_COMMIT:
            # The clean media rows already sit right after the history.
            context.cache.stage(self.layer_index)
        return out

    def _staged_condition_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        context: StreamContext,
        scale: float,
        fa3_varlen_func: Callable[..., torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Media rows over ``[history | media | staged condition]``; the document has no condition rows."""
        assert self.layer_index is not None
        media_rows = context.media_rows
        m_span = context.media_span
        if m_span is not None:
            q_media = q[m_span[0] : m_span[0] + m_span[1]]
            k_media = k[m_span[0] : m_span[0] + m_span[1]]
            v_media = v[m_span[0] : m_span[0] + m_span[1]]
        else:
            q_media = q.index_select(0, media_rows)
            k_media = k.index_select(0, media_rows)
            v_media = v.index_select(0, media_rows)
        if context.before_condition_read is not None:
            context.before_condition_read(self.layer_index)
        keys, values = context.cache.assemble(self.layer_index, None, None, k_media, v_media)
        media_count = q_media.shape[0]
        prefix_layout = m_span is not None and m_span[0] == 0
        output = q.new_empty(q.shape) if context.direct_fa3_output and prefix_layout else None
        destination = None
        if output is not None and fa3_varlen_func is not None and _fa3_supports_output_buffer(fa3_varlen_func):
            destination = output[:media_count]
        if context.direct_fa3_output and self.layer_index == 0:
            logger.info_once(
                "TaoMate-H3 staged attention output path: %s",
                "FA3 direct output" if destination is not None else "copy attention output",
            )
        media_out = _dense_attention(
            q_media,
            keys,
            values,
            scale=scale,
            flash_attn_func=self._flash_attn_func,
            platform_attention=self.platform_attention,
            fa3_varlen_func=fa3_varlen_func,
            out=destination,
        )
        if output is not None:
            if destination is None:
                output[:media_count].copy_(media_out)
            if media_count < output.shape[0]:
                output[media_count:].zero_()
        else:
            # Alignment-padding rows stay zero.
            output = torch.zeros_like(q)
            if m_span is not None:
                output[m_span[0] : m_span[0] + m_span[1]] = media_out
            else:
                output.index_copy_(0, media_rows, media_out)
        if context.mode is StreamMode.CLEAN_COMMIT:
            context.cache.stage(self.layer_index)
        return output


__all__ = [
    "StreamContext",
    "StreamMode",
    "TaoMateH3StreamingAttention",
    "stream_context",
]
