# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax H3 packed-token audio/video DiT for vLLM-Omni.

vLLM tensor parallel linears and the unified attention layer provide TP and
Ulysses/Ring sequence parallel execution without changing the checkpoint
layout.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from cache_dit import ForwardPattern
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_omni.diffusion.attention.backends.abstract import (
    VideoTokenLayout,
    VideoTokenSpan,
)
from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout
from vllm_omni.diffusion.attention.contracts import DEFAULT_ATTENTION_EXECUTION, StrategyModelSupport
from vllm_omni.diffusion.attention.strategy import AttentionOperation, finalize_attention_strategy
from vllm_omni.diffusion.cache.cachedit import CacheDiTAdapterConfig
from vllm_omni.diffusion.cache.exact_projection_cache import tensor_digest
from vllm_omni.diffusion.cancellation import check_request_cancellation
from vllm_omni.diffusion.distributed.sp_plan import (
    SequenceParallelInput,
    SequenceParallelOutput,
)
from vllm_omni.diffusion.kv_offload_config import REFERENCE_ISOLATION_STATE
from vllm_omni.diffusion.layers.indexed_modulation import indexed_scale_shift_
from vllm_omni.diffusion.models.host_weight_contract import FinalLayoutModelContract
from vllm_omni.diffusion.offloader.config import DIT_COMPONENT, OffloadStrategy, resolve_offload
from vllm_omni.platforms import current_omni_platform

from .adaln_cache import MiniMaxH3RuntimeAdalnCache, projection_names
from .controlnet import MiniMaxH3ControlNet
from .fasth3 import _resolve_native_target
from .minimax_h3_blocks import (
    _BF16_DTYPE,
    _FP32_DTYPE,
    MINIMAX_H3_ADALN_MODALITY_NUM,
    MiniMaxH3AdalnProj,
    MiniMaxH3Attention,
    MiniMaxH3DiTArchConfig,
    MiniMaxH3DiTBlock,
    MiniMaxH3MLP,
    _norm,
    _ring_sequence_parallel_is_active,
)
from .reference_isolation import reference_isolation_enabled
from .vdnh3 import VDNConfig

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
    )

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3.reference_kv_cache import MiniMaxH3ReferenceKVTier2State

    from .startup_lora import MiniMaxH3StartupLoRA

logger = init_logger(__name__)

_FINAL_LAYER_FP32_CHUNK_MIN_ROWS = 4096
_FINAL_LAYER_FP32_NUM_CHUNKS = 4
_LOCAL_PATCH_PROJ_CHUNK_ROWS = 16384


@dataclass(slots=True, eq=False)
class MiniMaxH3RefinedText:
    """Full refined text rows owned by one image denoise invocation."""

    rows: torch.Tensor | None = field(default=None, init=False)


@dataclass(frozen=True, slots=True, eq=False)
class MiniMaxH3AdalnStep:
    """One step's immutable timestep embedding and its exact cache digest."""

    embedding: torch.Tensor
    digest: str


# Packed multi-request forwards require the attention backend to actually
# consume cu_seqlens as a block-diagonal plan (not a padding-mask rebuild that
# spans the full packed row). The pipeline gates on this capability before
# packing, and ``_run_packed_attention`` re-checks it per forward; a name-only
# gate would let FLASH_ATTN's NPU/XPU code paths through even though those
# variants would silently attend across request boundaries.


def _supports_reference_kv_compaction(blocks: nn.ModuleList) -> bool:
    """Whether every attention path can restore cached reference K/V."""
    from vllm_omni.diffusion.attention.layer import StrategyAttention
    from vllm_omni.diffusion.models.minimax_h3.reference_kv_cache_dit import iter_minimax_h3_blocks

    for block in iter_minimax_h3_blocks(blocks):
        attention_layer = block.attn.attention
        if isinstance(attention_layer, StrategyAttention) or _ring_sequence_parallel_is_active(attention_layer):
            return False
        # Only no-SP and pure Ulysses consume compacted reference K/V. The
        # AllGather variants would gather target K/V without the cached rows.
        if attention_layer._get_active_parallel_strategy().name not in {"none", "ulysses"}:
            return False
        backends = [getattr(attention_layer, "attn_backend", None)]
        # A scheduled step runs its profile's backend on the same compacted Q and cached K/V.
        backends += [record.backend_cls for record in getattr(attention_layer, "_schedule_candidates", {}).values()]
        if any(backend is None or backend.get_name() == "FASTVIDEO_VSA" for backend in backends):
            return False
    return True


def _compact_reference_video_layout(
    layout: VideoTokenLayout,
    reference_positions: torch.Tensor,
    used_length: int,
) -> VideoTokenLayout | None:
    """Map the surviving video frames to the target-only query layout."""
    positions = reference_positions.detach().cpu().tolist()
    spans = layout.video_spans
    if not spans:
        if layout.prefix_len is None or layout.latent_grid is None:
            return None
        spans = (VideoTokenSpan(start=layout.prefix_len, latent_grid=layout.latent_grid, role="target"),)
    targets = []
    for span in spans:
        if span.role != "target":
            continue
        frames, height, width = span.latent_grid
        frame_rows = height * width
        surviving_frames = []
        for frame in range(frames):
            start = span.start + frame * frame_rows
            removed = bisect_left(positions, start + frame_rows) - bisect_left(positions, start)
            if removed == 0:
                surviving_frames.append(frame)
            elif removed != frame_rows:
                return None
        if not surviving_frames or surviving_frames != list(range(surviving_frames[0], surviving_frames[-1] + 1)):
            return None
        start = span.start + surviving_frames[0] * frame_rows
        compact_start = start - bisect_left(positions, start)
        grid = (len(surviving_frames), height, width)
        if compact_start < 0 or compact_start + math.prod(grid) > used_length:
            return None
        targets.append(VideoTokenSpan(start=compact_start, latent_grid=grid, role="target"))
    if len(targets) != 1:
        return None
    return VideoTokenLayout(used_len=used_length, video_spans=tuple(targets))


def _assert_finite_for_dtype(tensor: torch.Tensor, target_dtype: torch.dtype, name: str) -> None:
    if not tensor.is_floating_point():
        return
    cast = target_dtype if target_dtype.is_floating_point and tensor.dtype != target_dtype else None
    for chunk in tensor.split(4096, dim=0) if tensor.ndim >= 2 else (tensor,):
        if not torch.isfinite(chunk if cast is None else chunk.to(dtype=cast)).all():
            raise ValueError(f"{name}: offline weight is non-finite in {target_dtype}")


def _reference_kv_video_layout(
    original: VideoTokenLayout,
    reference_positions: torch.Tensor,
    compact: VideoTokenLayout | None,
) -> VideoTokenLayout | None:
    """Keep complete reference-video spans in the cached K/V prefix.

    Q has only target rows. Complete image spans retain their sparse geometry
    after moving to the cached prefix.
    """
    if compact is None:
        return None
    positions = reference_positions.detach().cpu().tolist()
    reference_rows = len(positions)
    spans = []
    for span in original.video_spans:
        if span.role != "reference":
            continue
        length = math.prod(span.latent_grid)
        first = bisect_left(positions, span.start)
        last = bisect_left(positions, span.start + length)
        if last - first == length:
            spans.append(VideoTokenSpan(start=first, latent_grid=span.latent_grid, role="reference"))
    spans.extend(
        VideoTokenSpan(start=span.start + reference_rows, latent_grid=span.latent_grid, role=span.role)
        for span in compact.video_spans
    )
    images = []
    for span in original.image_spans:
        first = bisect_left(positions, span.start)
        end = span.start + span.length
        removed = bisect_left(positions, end) - first
        if removed == span.length:
            images.append(replace(span, start=first))
        elif removed == 0:
            images.append(replace(span, start=reference_rows + span.start - first))
        else:
            raise ValueError("reference KV must cover either all or none of an image span")
    return VideoTokenLayout(
        used_len=compact.used_len + reference_rows,
        video_spans=tuple(sorted(spans, key=lambda span: span.start)),
        image_spans=tuple(sorted(images, key=lambda span: span.start)),
    )


def _align_compact_positions(
    active_positions: torch.Tensor,
    *,
    seq_len: int,
    used_len: int,
    local_len: int,
) -> torch.Tensor:
    """Drop only surplus trailing padding, never a real compact token.

    The reference mask covers valid visual rows only; its sorted complement
    therefore ends with the original padding [used_len, seq_len). Preserve
    original positions for embedding, RoPE, and output scatter. The denoise
    branch reserves padding before step 0 when the original tail is too short.
    """
    if local_len == seq_len:
        return active_positions
    if local_len <= 0 or seq_len % local_len:
        raise ValueError(f"original SP layout must evenly shard {seq_len} rows, got {local_len}")
    if not 0 < used_len <= seq_len:
        raise ValueError(f"invalid packed used length {used_len} for {seq_len} rows")
    sp_size = seq_len // local_len
    trim = int(active_positions.numel()) % sp_size
    if trim > seq_len - used_len:
        raise ValueError("reference-KV SP alignment needs padding reserved before the first denoise step")
    return active_positions[:-trim] if trim else active_positions


def _local_compact_positions(
    active_positions: torch.Tensor,
    *,
    seq_len: int,
    local_start: int,
    local_len: int,
) -> torch.Tensor | None:
    """Select this SP rank's equal shard from the compact global row order."""
    if local_len == seq_len:
        return active_positions
    if local_len <= 0 or seq_len % local_len:
        raise ValueError(f"original SP layout must evenly shard {seq_len} rows, got {local_len}")
    world_size = seq_len // local_len
    if local_start % local_len or not 0 <= local_start < seq_len:
        raise ValueError(f"invalid original SP span start={local_start}, length={local_len}")
    compact_total = int(active_positions.numel())
    if compact_total % world_size:
        return None
    compact_local_len = compact_total // world_size
    rank = local_start // local_len
    return active_positions.narrow(0, rank * compact_local_len, compact_local_len)


_ARCH_DEFAULTS = MiniMaxH3DiTArchConfig()

MINIMAX_H3_FP32_PARAM_NAMES = frozenset(
    {
        "video_patch_proj.weight",
        "video_patch_proj.bias",
        "audio_patch_proj.weight",
        "audio_patch_proj.bias",
        "time_embedder.proj_in.weight",
        "time_embedder.proj_in.bias",
        "time_embedder.proj_out.weight",
        "time_embedder.proj_out.bias",
        "final_layer.video_out.weight",
        "final_layer.video_out.bias",
        "final_layer.audio_out.weight",
        "final_layer.audio_out.bias",
    }
)
MINIMAX_H3_FP32_BUFFER_NAMES = frozenset(
    {"rope.inv_freq", "final_layer.video_out.coefficients", "final_layer.audio_out.coefficients"}
)
_LOCAL_SP_PREPARE_HOOK = "sp_input---local_sp_prepare"


def _required_kwarg(kwargs: dict[str, Any], key: str) -> Any:
    if key not in kwargs or kwargs[key] is None:
        raise ValueError(f"MiniMaxH3DiTModel.forward requires kwarg {key!r}")
    return kwargs[key]


# The exhaustive keyword contract of MiniMaxH3DiTModel.forward. Anything not
# listed here is rejected with a TypeError before any tensor work starts.
_FORWARD_SUPPORTED_KWARGS = frozenset(
    {
        "x",
        "audio_x",
        "img_position_ids",
        "unique_timesteps",
        "inverse_indices",
        "update_mask",
        "update_audio_mask",
        "token_tags",
        "skip_mask_out_condition",
        "prompt_embeds",
        "img_pos_info",
        "audio_pos_info",
        "text_pos_info",
        "img_pos_for_infer_output_info",
        "packed_seq_params",
        "refiner_packed_seq_params",
        "video_token_layout",
        "rope_table",
        "control_rows",
        "control_context_scale",
        "reference_kv_state",
        REFERENCE_ISOLATION_STATE,
    }
)


def _reorder_grouped_qkv_to_qkv(
    weight: torch.Tensor,
    *,
    num_query_groups: int,
    heads_per_group: int,
    head_dim: int,
) -> torch.Tensor:
    per_group = (heads_per_group + 2) * head_dim
    expected_out = num_query_groups * per_group
    if weight.shape[0] != expected_out:
        raise ValueError(
            "qkv weight has incompatible output dim for grouped checkpoint layout: "
            f"got {tuple(weight.shape)}, expected first dim {expected_out}."
        )

    rest_shape = weight.shape[1:]
    grouped = weight.reshape(num_query_groups, per_group, *rest_shape)
    q, k, v = torch.split(
        grouped,
        [heads_per_group * head_dim, head_dim, head_dim],
        dim=1,
    )
    return torch.cat(
        [
            q.reshape(num_query_groups * heads_per_group * head_dim, *rest_shape),
            k.reshape(num_query_groups * head_dim, *rest_shape),
            v.reshape(num_query_groups * head_dim, *rest_shape),
        ],
        dim=0,
    )


def _sequence_parallel_local_span(
    seq_len: int,
    *,
    hooks_applied: bool,
) -> tuple[int, int]:
    """Return the packed-row span owned by this sequence-parallel rank."""
    from vllm_omni.diffusion.forward_context import (
        get_ulysses_mode,
        is_forward_context_available,
    )

    if not hooks_applied or not is_forward_context_available():
        return 0, seq_len
    if get_ulysses_mode(default="strict") != "strict":
        return 0, seq_len

    try:
        from vllm_omni.diffusion.distributed.parallel_state import (
            get_allgather_parallel_world_size,
            get_ring_parallel_world_size,
            get_sequence_parallel_rank,
            get_sequence_parallel_world_size,
            get_ulysses_parallel_world_size,
        )

        world_size = int(get_sequence_parallel_world_size())
        rank = int(get_sequence_parallel_rank())
        ulysses_world_size = int(get_ulysses_parallel_world_size())
        ring_world_size = int(get_ring_parallel_world_size())
        allgather_world_size = int(get_allgather_parallel_world_size())
    except AssertionError:
        return 0, seq_len

    if world_size <= 1 or ulysses_world_size != world_size:
        return 0, seq_len
    if ring_world_size != 1 or allgather_world_size != 1:
        return 0, seq_len
    if seq_len < world_size or seq_len % world_size:
        return 0, seq_len

    chunk_size = seq_len // world_size
    start = rank * chunk_size
    return start, chunk_size


class MiniMaxH3Rope(nn.Module):
    """3D rope over (t, h, w); rotates 96 of 128 head dims (rotary_percent 0.75).

    Frequency layout concatenates temporal, height, and width embeddings twice,
    with 16 frequencies per axis (inv_freq = base^-(arange(0,32,2)/32)).
    """

    def __init__(self, inv_freq_len: int) -> None:
        super().__init__()
        self.register_buffer(
            "inv_freq",
            torch.empty(inv_freq_len, dtype=_FP32_DTYPE),
            persistent=True,
        )

    def forward(self, img_position_ids: torch.Tensor) -> torch.Tensor:
        """img_position_ids: [1, S, 3] (t, h, w) -> freqs [S, rot_dim=96]."""
        if img_position_ids.dim() != 3 or img_position_ids.shape[0] != 1:
            raise ValueError(f"img_position_ids must be [1, S, 3], got {list(img_position_ids.shape)}")
        pos = img_position_ids[0].to(_FP32_DTYPE)  # [S, 3]
        # Model CPU offload keeps the DiT (and this buffer) on the host until
        # its forward hook runs; the rope table is built before that forward.
        inv_freq = self.inv_freq.to(pos.device)
        per_axis = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)  # [S, 3, 16]
        t_f, h_f, w_f = per_axis.unbind(dim=1)  # each [S, 16]
        half = torch.cat((t_f, h_f, w_f), dim=-1)  # [S, 48]
        return torch.cat((half, half), dim=-1)  # [S, 96]


def _build_rope_table(freqs: torch.Tensor) -> torch.Tensor:
    """Materialize H3's packed ``[cos(freqs[:48]), sin(freqs[:48])]`` table."""
    half = freqs.shape[-1] // 2
    return torch.cat(
        (torch.cos(freqs[..., :half]), torch.sin(freqs[..., :half])),
        dim=-1,
    ).to(_BF16_DTYPE)


class MiniMaxH3TimeEmbedder(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        self.frequency_embedding_size = arch.timestep_input_dim
        self.proj_in = ColumnParallelLinear(
            arch.timestep_input_dim,
            arch.time_embed_hidden_size,
            bias=True,
            gather_output=True,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix=f"{prefix}.proj_in",
        )
        self.proj_out = RowParallelLinear(
            arch.time_embed_hidden_size,
            arch.time_embed_dim,
            bias=True,
            input_is_parallel=False,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix=f"{prefix}.proj_out",
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: [M] -> [M, time_embed_dim] fp32.

        The sinusoidal embedding stays fp32 throughout and concatenates cosine
        values before sine values.
        """
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=_FP32_DTYPE, device=t.device) / half)
        args = t.to(_FP32_DTYPE)[:, None] * freqs[None]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        hidden, _ = self.proj_in(t_freq)
        hidden = nn.functional.silu(hidden)
        out, _ = self.proj_out(hidden)
        return out


def _sdpa_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Segment-wise SDPA equivalent of the non-causal varlen FA call.

    Mirrors the generic attention layer's semantics: FA is the fast path,
    SDPA is the correctness fallback when the platform resolves another
    backend. Segments are delimited by ``cu_seqlens`` exactly like the
    varlen kernel, so attention never crosses packed-document boundaries.
    """
    out = torch.empty_like(q)
    bounds = cu_seqlens.tolist()
    for start, stop in zip(bounds[:-1], bounds[1:]):
        if stop == start:
            continue
        seg_q = q[start:stop].transpose(0, 1).unsqueeze(0)
        seg_k = k[start:stop].transpose(0, 1).unsqueeze(0)
        seg_v = v[start:stop].transpose(0, 1).unsqueeze(0)
        seg_out = torch.nn.functional.scaled_dot_product_attention(
            seg_q,
            seg_k,
            seg_v,
            scale=softmax_scale,
        )
        out[start:stop] = seg_out.squeeze(0).transpose(0, 1)
    return out


class MiniMaxH3TokenRefinerBlock(nn.Module):
    """Standard pre-norm transformer block without AdaLN or RoPE."""

    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        operation: AttentionOperation | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.norm2 = _norm(arch.hidden_size, eps=arch.norm_eps)
        # Text refinement runs on replicated rows before ``sp_prepare``.
        # Applying Ulysses here would all-to-all an unsharded sequence while
        # retaining the original packed ``cu_seqlens`` metadata.
        self.attn = MiniMaxH3Attention(
            arch,
            quant_config,
            prefix=f"{prefix}.attn",
            operation=operation,
            role="minimax_h3.token_refiner",
            role_category="self",
            skip_sequence_parallel=True,
        )
        self.mlp = MiniMaxH3MLP(
            arch,
            quant_config,
            prefix=f"{prefix}.mlp",
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        num_requests: int = 1,
        attention_layout: int | None = None,
    ) -> torch.Tensor:
        attn_out = self.attn(
            self.norm1(x),
            rope_table=None,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            num_requests=num_requests,
            attention_layout=attention_layout,
        )
        x = self._add_residual(x, attn_out)
        mlp_out = self.mlp(self.norm2(x))
        return self._add_residual(x, mlp_out)

    @staticmethod
    def _add_residual(x: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        if torch.compiler.is_compiling() and x.dtype == update.dtype == torch.bfloat16:
            # Preserve the projection's BF16 rounding before Inductor fuses mm and add.
            return (x.float() + update.float()).to(x.dtype)
        return x + update


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        attention_component: str = "transformer",
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                MiniMaxH3TokenRefinerBlock(
                    arch,
                    quant_config,
                    prefix=f"{prefix}.blocks.{i}",
                    operation=AttentionOperation(
                        f"refiner.{i}", i, "minimax_h3.token_refiner", "self", component=attention_component
                    ),
                )
                for i in range(arch.token_refiner_num_layers)
            ]
        )
        self.final_norm = _norm(arch.hidden_size, eps=arch.final_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        num_requests: int = 1,
        attention_layout: int | None = None,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        for block in self.blocks:
            x = block(
                x,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                num_requests=num_requests,
                **({"attention_layout": attention_layout} if attention_layout is not None else {}),
            )
        return self.final_norm(x)


class MiniMaxH3FinalLayer(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        adaln_cache: MiniMaxH3RuntimeAdalnCache | None = None,
    ) -> None:
        super().__init__()
        video_patch_dim = arch.latents_dim * arch.patch_size[0] * arch.patch_size[1] * arch.patch_size[2]
        self.norm = _norm(arch.hidden_size, eps=arch.final_norm_eps)
        self.adaln_proj = MiniMaxH3AdalnProj(
            arch,
            arch.final_adaln_out_features,
            quant_config,
            expand_ratio=2,
            modality_num=1,
            prefix=f"{prefix}.adaln_proj",
            adaln_cache=adaln_cache,
        )
        self.pdd_steps = arch.pdd_steps
        if arch.pdd_steps is not None:
            from .pdd import PDD_STEPS, MiniMaxH3PDDOutput

            if type(arch.pdd_steps) is not int or arch.pdd_steps != PDD_STEPS:
                raise ValueError("FastH3 Omni requires pdd_steps=32")
            self.video_out = MiniMaxH3PDDOutput(arch.hidden_size, video_patch_dim, shift=12.0)
            self.audio_out = MiniMaxH3PDDOutput(arch.hidden_size, arch.audio_latents_dim, shift=3.0)
        else:
            self.video_out = ColumnParallelLinear(
                arch.hidden_size,
                video_patch_dim,
                bias=True,
                gather_output=True,
                params_dtype=_FP32_DTYPE,
                quant_config=None,
                prefix=f"{prefix}.video_out",
            )
            # An audio-free checkpoint has no audio head; forward returns
            # zero-width audio rows.
            self.audio_out = (
                ColumnParallelLinear(
                    arch.hidden_size,
                    arch.audio_latents_dim,
                    bias=True,
                    gather_output=True,
                    params_dtype=_FP32_DTYPE,
                    quant_config=None,
                    prefix=f"{prefix}.audio_out",
                )
                if arch.audio_enabled
                else None
            )
        # Fused per-step output heads of a PDD release (load_fused_pdd_heads);
        # None on every ordinary run.
        self.fused_pdd_heads: dict[str, torch.Tensor] | None = None

    def load_fused_pdd_heads(self, path: str) -> int:
        """Swap the output heads for a per-step stack (Parallel Decoding Distillation).

        PDD replicates the final linear layer once per time interval; because
        H3's Euler step is linear in the predicted velocity, the heads of one
        denoise step fuse offline into a single head. The file holds
        ``video_out.{weight,bias}`` (plus ``audio_out.*`` for audio models),
        one row per step. Returns the step count.
        """
        from safetensors import safe_open

        with safe_open(path, "pt", device="cpu") as handle:
            heads = {key: handle.get_tensor(key) for key in handle.keys()}
        steps = self.check_fused_pdd_heads(heads)
        device = self.video_out.weight.device
        if device.type == "meta":
            device = torch.device("cpu")
        self.fused_pdd_heads = {key: value.to(device=device, dtype=_FP32_DTYPE) for key, value in heads.items()}
        return steps

    def check_fused_pdd_heads(self, heads: Mapping[str, torch.Tensor]) -> int:
        """Hold a per-step head stack to this layer's projections; returns its step count.

        Run when the heads are loaded, so a stack fused for another width or
        without one of the heads is refused there rather than in the first
        denoise step that projects with it.
        """
        if self.pdd_steps is not None:
            raise ValueError("fused PDD heads cannot replace the FastH3 pdd_steps heads")
        names = ("video_out",) if self.audio_out is None else ("video_out", "audio_out")
        expected = {f"{name}.{suffix}" for name in names for suffix in ("weight", "bias")}
        if set(heads) != expected:
            raise ValueError(f"MiniMax-H3 PDD heads must hold exactly {sorted(expected)}, got {sorted(heads)}")
        steps = int(heads["video_out.weight"].shape[0])
        for name in names:
            projection = getattr(self, name)
            for suffix, shape in (
                ("weight", (steps, projection.output_size, projection.input_size)),
                ("bias", (steps, projection.output_size)),
            ):
                key = f"{name}.{suffix}"
                if steps == 0 or tuple(heads[key].shape) != shape:
                    raise ValueError(f"MiniMax-H3 PDD {key} must have shape {shape}, got {tuple(heads[key].shape)}")
        return steps

    def set_fused_pdd_heads(self, heads: Mapping[str, torch.Tensor] | None) -> None:
        """Project the next forwards with ``heads`` (one row per step), or with the released heads for ``None``.

        A request-scoped PDD adapter owns its heads, so the pipeline binds them
        per request instead of loading them once as a PDD release does.
        """
        if heads is None:
            self.fused_pdd_heads = None
            return
        if self.pdd_steps is not None:
            raise ValueError("fused PDD heads cannot replace the FastH3 pdd_steps heads")
        device = self.video_out.weight.device
        if device.type == "meta":
            device = torch.device("cpu")
        self.fused_pdd_heads = {key: value.to(device=device, dtype=_FP32_DTYPE) for key, value in heads.items()}

    def _fused_pdd_project(self, h: torch.Tensor, name: str, step: int | None) -> torch.Tensor:
        heads = self.fused_pdd_heads
        stack = heads[f"{name}.weight"]
        if step is None or not 0 <= step < stack.shape[0]:
            raise ValueError(f"MiniMax-H3 PDD has {stack.shape[0]} fused heads; got pdd_step={step!r}")
        weight = stack[step].to(device=h.device, dtype=h.dtype)
        bias = heads[f"{name}.bias"][step].to(device=h.device, dtype=h.dtype)
        return F.linear(h, weight, bias)

    def forward(
        self,
        x: torch.Tensor,
        *,
        t_emb: torch.Tensor,
        inverse_indices: torch.Tensor,
        pdd_step: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [T, H] -> (video_logits [T, 96] fp32, audio_logits [T, 32] fp32).

        Apply single-modality shift/scale AdaLN to the final normalized
        activations, cast to fp32, then apply both output heads to all rows.
        """
        shift, scale = self.adaln_proj(t_emb)
        h = self.norm(x)
        h = indexed_scale_shift_(h, shift, scale, inverse_indices)
        # Preserve full precision through both final output projections.
        if self.pdd_steps is not None:
            h = h.to(_FP32_DTYPE)
            return self.video_out(h, pdd_step), self.audio_out(h, pdd_step)
        t_rows = int(h.shape[0])
        if (
            t_rows >= _FINAL_LAYER_FP32_CHUNK_MIN_ROWS
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            return self._forward_chunked_fp32(h, pdd_step)
        h = h.to(_FP32_DTYPE)
        if self.fused_pdd_heads is not None:
            video = self._fused_pdd_project(h, "video_out", pdd_step)
        else:
            video, _ = self.video_out(h)
        if self.audio_out is None:
            return video, h.new_empty((h.shape[0], 0))
        if self.fused_pdd_heads is not None:
            return video, self._fused_pdd_project(h, "audio_out", pdd_step)
        audio, _ = self.audio_out(h)
        return video, audio

    def _forward_chunked_fp32(
        self,
        h: torch.Tensor,
        pdd_step: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cast and project ``h`` in contiguous FP32 row chunks."""
        t_rows = int(h.shape[0])
        if self.fused_pdd_heads is not None:
            v_stack = self.fused_pdd_heads["video_out.weight"]
            if pdd_step is None or not 0 <= pdd_step < v_stack.shape[0]:
                raise ValueError(f"MiniMax-H3 PDD has {v_stack.shape[0]} fused heads; got pdd_step={pdd_step!r}")
            v_w = v_stack[pdd_step].to(device=h.device, dtype=_FP32_DTYPE)
            v_b = self.fused_pdd_heads["video_out.bias"][pdd_step].to(device=h.device, dtype=_FP32_DTYPE)
            video_dim = int(v_w.shape[0])
            a_w = a_b = None
            audio_dim = 0
            if self.audio_out is not None:
                a_stack = self.fused_pdd_heads["audio_out.weight"]
                if not 0 <= pdd_step < a_stack.shape[0]:
                    raise ValueError(f"MiniMax-H3 PDD has {a_stack.shape[0]} fused heads; got pdd_step={pdd_step!r}")
                a_w = a_stack[pdd_step].to(device=h.device, dtype=_FP32_DTYPE)
                a_b = self.fused_pdd_heads["audio_out.bias"][pdd_step].to(device=h.device, dtype=_FP32_DTYPE)
                audio_dim = int(a_w.shape[0])
        else:
            v_w = v_b = a_w = a_b = None
            video_dim = int(self.video_out.output_size)
            audio_dim = int(self.audio_out.output_size) if self.audio_out is not None else 0
        video = torch.empty((t_rows, video_dim), device=h.device, dtype=_FP32_DTYPE)
        audio = torch.empty((t_rows, audio_dim), device=h.device, dtype=_FP32_DTYPE)
        chunk_rows = (t_rows + _FINAL_LAYER_FP32_NUM_CHUNKS - 1) // _FINAL_LAYER_FP32_NUM_CHUNKS
        for off in range(0, t_rows, chunk_rows):
            end = min(off + chunk_rows, t_rows)
            h_chunk = h[off:end].to(_FP32_DTYPE)
            if v_w is not None:
                video[off:end].copy_(F.linear(h_chunk, v_w, v_b))
            else:
                video[off:end].copy_(self.video_out(h_chunk)[0])
            if self.audio_out is not None:
                if a_w is not None:
                    audio[off:end].copy_(F.linear(h_chunk, a_w, a_b))
                else:
                    audio[off:end].copy_(self.audio_out(h_chunk)[0])
            del h_chunk
        return video, audio


class MiniMaxH3SPPrepare(nn.Module):
    """Explicit boundary for sharding packed rows and their metadata together."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_table: torch.Tensor,
        combined_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return hidden_states, rope_table, combined_indices


class MiniMaxH3SPGather(nn.Module):
    """Explicit boundary for restoring packed rows after the block stack."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states


class MiniMaxH3DiTModel(nn.Module):
    # Loading is tensor-complete: constructor state plus final-layout
    # parameters and persistent buffers is sufficient to reconstruct a ready
    # inference model. The model-specific validator below checks the preserved
    # FP32 portion after a lease-backed restore commits.
    host_weight_restore_contract = FinalLayoutModelContract(
        implementation_id="minimax-h3-dit",
        version="1",
    )

    _cache_dit_adapter_config = CacheDiTAdapterConfig(
        block_forward_patterns={"blocks": ForwardPattern.Pattern_3},
        # H3 is CFG-distilled and performs one transformer forward per step.
        has_separate_cfg=False,
        check_forward_pattern=False,
    )
    _attention_strategy_inductor_options = {"emulate_precision_casts": True}
    _repeated_blocks = ["MiniMaxH3DiTBlock"]
    _layerwise_offload_blocks_attrs = ["blocks"]
    # Set by enable_vdn for a VDN-H3 checkpoint.
    vdn_config: VDNConfig | None = None

    @property
    def inductor_compile_options(self) -> dict[str, bool]:
        """Keep eager BF16 rounding in compiled blocks on ROCm.

        Without it, the compiled ROCm output drifts from the official reference
        that eager execution matches.
        """
        return {"emulate_precision_casts": True} if current_omni_platform.is_rocm() else {}

    @staticmethod
    def _is_transformer_block(name: str, module: nn.Module) -> bool:
        del module
        parts = name.split(".")
        return len(parts) == 2 and parts[0] == "blocks" and parts[1].isdigit()

    def _is_sharded_block(self, name: str, module: nn.Module) -> bool:
        """Shard only the leading blocks selected by ``hsdp_shard_layers``."""
        if not self._is_transformer_block(name, module):
            return False
        return int(name.split(".")[1]) < self._shard_layer_limit

    @staticmethod
    def _check_shard_layers(shard_layers: int, num_blocks: int) -> None:
        """Reject a layer count this checkpoint cannot honour.

        The value range and the ``use_hsdp`` requirement are validated on the
        parallel config, which every diffusion model builds.
        """
        if shard_layers > num_blocks:
            raise ValueError(f"hsdp_shard_layers={shard_layers} exceeds the {num_blocks} DiT blocks in this checkpoint")

    def _apply_partial_hsdp(self, shard_layers: int) -> None:
        """Shard the leading blocks and keep the rest resident.

        ``shard_layers`` equal to the block count leaves no resident tail, which is
        plain full sharding with the layout still recorded for the loader's check.
        """
        self._shard_layer_limit = shard_layers
        self._hsdp_shard_conditions = [self._is_sharded_block]
        self._hsdp_ignored_modules = [
            *type(self)._hsdp_ignored_modules,
            *(f"blocks.{i}" for i in range(shard_layers, len(self.blocks))),
        ]

    _hsdp_shard_conditions = [_is_transformer_block]
    _hsdp_ignored_modules = [
        "video_patch_proj",
        "audio_patch_proj",
        "time_embedder",
        "final_layer",
    ]
    _sp_plan = {
        "sp_prepare": {
            0: SequenceParallelInput(
                split_dim=0,
                expected_dims=2,
                split_output=True,
            ),
            1: SequenceParallelInput(
                split_dim=0,
                expected_dims=2,
                split_output=True,
            ),
            2: SequenceParallelInput(
                split_dim=0,
                expected_dims=1,
                split_output=True,
            ),
        },
        "local_sp_prepare": {
            2: SequenceParallelInput(
                split_dim=0,
                expected_dims=1,
                split_output=True,
            ),
        },
        "sp_gather": SequenceParallelOutput(gather_dim=0, expected_dims=2),
    }
    # The checkpoint already stores qkv and the MLP gate/up as single tensors
    # (see the reordering in load_weights), so there are no unfused names for
    # quantization or LoRA to map onto. Address the fused layers directly, e.g.
    # ignored_layers=["blocks.0.attn.qkv_proj"].
    packed_modules_mapping = {}
    # Turbo LoRA checkpoints publish separate Q/K/V adapters. This declaration
    # lets the legacy diffusion LoRA manager bind them to the packed QKV layer;
    # it does not change the fused base-checkpoint loading path above.
    stacked_params_mapping = (
        (".attn.qkv_proj", ".attn.to_q", "q"),
        (".attn.qkv_proj", ".attn.to_k", "k"),
        (".attn.qkv_proj", ".attn.to_v", "v"),
    )

    def _validate_tp_config(self, *, arch: MiniMaxH3DiTArchConfig, tp_size: int) -> None:
        if tp_size < 1:
            raise ValueError(f"tensor_parallel_size must be positive, got {tp_size}")
        if arch.num_attention_heads % tp_size:
            raise ValueError(
                "num_attention_heads must be divisible by tensor_parallel_size: "
                f"{arch.num_attention_heads} % {tp_size} != 0"
            )
        if arch.ffn_hidden_size % tp_size:
            raise ValueError(
                f"ffn_hidden_size must be divisible by tensor_parallel_size: {arch.ffn_hidden_size} % {tp_size} != 0"
            )
        if arch.num_attention_heads <= 0:
            raise ValueError("num_attention_heads must be positive.")
        if arch.hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")
        if arch.attention_head_dim <= 0:
            raise ValueError("attention_head_dim must be positive.")
        if arch.ffn_hidden_size <= 0:
            raise ValueError("ffn_hidden_size must be positive.")

    attention_strategy_support = StrategyModelSupport(ulysses=True)
    attention_execution = DEFAULT_ATTENTION_EXECUTION

    def __init__(
        self,
        od_config: OmniDiffusionConfig,
        quant_config: QuantizationConfig | None = None,
        *,
        diffusers_weights: bool | None = None,
        attention_cls: type[MiniMaxH3Attention] = MiniMaxH3Attention,
        attention_component: str = "transformer",
    ) -> None:
        super().__init__()
        tf_config = od_config.tf_model_config
        config_mapping = tf_config.to_dict() if hasattr(tf_config, "to_dict") else dict(tf_config)
        # The native MiniMax-H3 Hub snapshot advertises the Diffusers
        # transformer class in its root config, while its FL2VA/Ref2VA
        # components still contain native weights.  The pipeline has already
        # resolved the actual source format, so let it override the
        # class-name heuristic.  Keep the heuristic for standalone callers.
        self._diffusers_weights = (
            config_mapping.get("_class_name") == "MiniMaxH3Transformer3DModel"
            if diffusers_weights is None
            else diffusers_weights
        )
        from .checkpoint_quantization import FastH3NVFP4Config

        self._serialized_weight_map = quant_config.weight_map if isinstance(quant_config, FastH3NVFP4Config) else {}
        from .qat import is_serialized_mxfp4

        self._serialized_mxfp4 = is_serialized_mxfp4(quant_config)
        self._strict_offline_loading = False
        self._rope_theta = float(config_mapping.get("rope_theta", 10000.0))
        arch = MiniMaxH3DiTArchConfig.from_mapping(config_mapping)
        self.arch = arch
        cache_config = getattr(od_config, "cache_config", {})
        enabled = (
            cache_config.get("minimax_h3_adaln_cache", True)
            if isinstance(cache_config, Mapping)
            else getattr(cache_config, "minimax_h3_adaln_cache", True)
        )
        if type(enabled) is not bool:
            raise ValueError("minimax_h3_adaln_cache must be a boolean")
        cache_mb = (
            cache_config.get("minimax_h3_adaln_cache_mb", 256)
            if isinstance(cache_config, Mapping)
            else getattr(cache_config, "minimax_h3_adaln_cache_mb", 256)
        )
        if type(cache_mb) is not int or cache_mb < 0:
            raise ValueError("minimax_h3_adaln_cache_mb must be a nonnegative integer")
        cache_active = enabled and cache_mb > 0
        offload = resolve_offload(od_config)
        file_backed = (getattr(od_config, "additional_config", None) or {}).get("minimax_h3_file_backed_offload")
        conflicting_offload = (
            file_backed is True
            or (offload.strategy is not OffloadStrategy.NONE and offload.offloads(DIT_COMPONENT))
            or getattr(od_config.parallel_config, "use_hsdp", False)
        )
        # Default to host staging for the NPU image pipeline and SM120 CUDA.
        # Other pipelines/platforms keep resident weights unless opted in.
        # Use the worker's current device, not logical device zero.
        default_offload_adaln = (
            cache_active
            and quant_config is None
            and not conflicting_offload
            and (
                (
                    current_omni_platform.is_cuda()
                    and current_omni_platform.get_device_capability(torch.accelerator.current_device_index()) == (12, 0)
                )
                or (
                    current_omni_platform.is_npu()
                    and getattr(od_config, "model_class_name", None) == "MiniMaxH3ImagePipeline"
                )
            )
        )
        additional_cfg = getattr(od_config, "additional_config", None) or {}
        online_adaln = additional_cfg.get("minimax_h3_adaln_online", False)
        if type(online_adaln) is not bool:
            raise ValueError("minimax_h3_adaln_online must be a boolean")
        _unset = object()
        raw_offload_adaln = (
            cache_config.get("minimax_h3_adaln_offload", _unset)
            if isinstance(cache_config, Mapping)
            else getattr(cache_config, "minimax_h3_adaln_offload", _unset)
        )
        if raw_offload_adaln is not _unset and type(raw_offload_adaln) is not bool:
            raise ValueError("minimax_h3_adaln_offload must be a boolean")
        if online_adaln:
            if raw_offload_adaln is True:
                raise ValueError("minimax_h3_adaln_online cannot be combined with minimax_h3_adaln_offload=True")
            if quant_config is not None:
                raise ValueError("MiniMax H3 online AdaLN requires unquantized BF16 weights")
            if self._diffusers_weights or arch.audio_enabled:
                raise ValueError("MiniMax H3 online AdaLN requires native audio-free H3-Image weights")
            if not cache_active:
                raise ValueError("MiniMax H3 online AdaLN requires minimax_h3_adaln_cache=True with positive cache_mb")
            offload_adaln = False
            logger.info("MiniMax H3 online AdaLN enabled: projection weights omitted and streamed from checkpoint")
        else:
            offload_adaln = default_offload_adaln if raw_offload_adaln is _unset else raw_offload_adaln
        if offload_adaln:
            if not (current_omni_platform.is_cuda() or current_omni_platform.is_npu()):
                raise ValueError("MiniMax H3 AdaLN offload requires CUDA or NPU")
            if quant_config is not None:
                raise ValueError("MiniMax H3 AdaLN offload requires unquantized BF16 weights")
            parallel = od_config.parallel_config
            hwr_mode = getattr(od_config, "host_weight_runtime_mode", "disabled")
            compatible_dlo = (
                current_omni_platform.is_cuda()
                and getattr(od_config, "model_class_name", None) == "MiniMaxH3ImagePipeline"
                and not self._diffusers_weights
                and not arch.audio_enabled
                and cache_active
                and offload.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE
                and offload.offloads(DIT_COMPONENT)
                and not offload.any_allgather
                and not getattr(parallel, "use_hsdp", False)
                and get_tensor_model_parallel_world_size() in (1, 2)
                and getattr(parallel, "sequence_parallel_size", 1) == 1
                and getattr(parallel, "data_parallel_size", 1) == 1
                and hwr_mode == "disabled"
            )
            if conflicting_offload and not compatible_dlo:
                raise ValueError(
                    "MiniMax H3 AdaLN offload cannot be combined with DiT offload "
                    "or HSDP outside native H3-Image CUDA TP1/TP2 rank-local DLO "
                    "with exact caching "
                    "and host_weight_runtime_mode='disabled'"
                )
            logger.info("MiniMax H3 AdaLN weights remain on CPU; projections stage on cache misses only")
        self.adaln_cache = MiniMaxH3RuntimeAdalnCache(
            max_bytes=cache_mb * 1024**2 if enabled else 0,
            offload_weights=offload_adaln,
            online_checkpoint=online_adaln,
        )
        self.od_config = od_config
        self._use_input_exchange = False
        if current_omni_platform.is_npu() and quant_config is not None and not conflicting_offload:
            from .npu.sp_input_exchange import supports_input_exchange

            self._use_input_exchange = supports_input_exchange(od_config, quant_config.get_name())
        if reference_isolation_enabled(od_config) or getattr(od_config, "kv_offload_config", None) is not None:
            from vllm_omni.diffusion.models.minimax_h3.reference_kv_cache_dit import MiniMaxH3CachedAdapter

            self._cache_dit_adapter_config = replace(
                self._cache_dit_adapter_config,
                cached_adapter_cls=MiniMaxH3CachedAdapter,
            )
        self.parallel_config = od_config.parallel_config
        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.latents_dim
        self._validate_tp_config(
            arch=arch,
            tp_size=get_tensor_model_parallel_world_size(),
        )
        local_heads = arch.num_attention_heads // get_tensor_model_parallel_world_size()
        ulysses_degree = int(self.parallel_config.ulysses_degree)
        if local_heads % ulysses_degree:
            raise ValueError(
                "MiniMax H3 local attention heads must be divisible by "
                "ulysses_degree: "
                f"({arch.num_attention_heads} / "
                f"{get_tensor_model_parallel_world_size()}) % "
                f"{ulysses_degree} != 0"
            )

        self.video_patch_proj = ColumnParallelLinear(
            arch.latents_dim * arch.patch_size[0] * arch.patch_size[1] * arch.patch_size[2],
            arch.hidden_size,
            bias=True,
            gather_output=True,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix="video_patch_proj",
        )
        self.audio_patch_proj = (
            ColumnParallelLinear(
                arch.audio_latents_dim,
                arch.hidden_size,
                bias=True,
                gather_output=True,
                params_dtype=_FP32_DTYPE,
                quant_config=None,
                prefix="audio_patch_proj",
            )
            if arch.audio_enabled
            else None
        )
        self.condition_proj = ColumnParallelLinear(
            arch.text_dim,
            arch.hidden_size,
            bias=True,
            gather_output=True,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix="condition_proj",
        )
        self.time_embedder = MiniMaxH3TimeEmbedder(
            arch,
            prefix="time_embedder",
        )
        self.rope = MiniMaxH3Rope(arch.rope_inv_freq_len)
        self.token_refiner = MiniMaxH3TokenRefiner(
            arch,
            quant_config,
            prefix="token_refiner",
            attention_component=attention_component,
        )
        self.blocks = nn.ModuleList(
            [
                MiniMaxH3DiTBlock(
                    arch,
                    quant_config,
                    prefix=f"blocks.{i}",
                    layer_index=i,
                    adaln_cache=self.adaln_cache,
                    attention_cls=attention_cls,
                    operation=AttentionOperation(
                        f"dit.{i}", i, "minimax_h3.dit", "self", component=attention_component
                    ),
                )
                for i in range(arch.num_layers)
            ]
        )
        self.controlnet = None
        if getattr(od_config, "controlnet_model_path", None):
            self.controlnet = MiniMaxH3ControlNet(arch)
        self.sp_prepare = MiniMaxH3SPPrepare()
        self.local_sp_prepare = MiniMaxH3SPPrepare()
        self.sp_gather = MiniMaxH3SPGather()
        self.vsa_gates_enabled = False
        parallel_config = od_config.parallel_config
        shard_layers = parallel_config.hsdp_shard_layers
        self._check_shard_layers(shard_layers, len(self.blocks))
        if parallel_config.use_hsdp and 0 < shard_layers <= len(self.blocks):
            self._apply_partial_hsdp(shard_layers)
            logger.info(
                "MiniMax-H3 partial HSDP: sharding the first %d of %d blocks, keeping %d resident",
                shard_layers,
                len(self.blocks),
                len(self.blocks) - shard_layers,
            )
        self.final_layer = MiniMaxH3FinalLayer(
            arch,
            quant_config,
            prefix="final_layer",
            adaln_cache=self.adaln_cache,
        )
        finalize_attention_strategy(self)
        self._mark_missing_params_required()

    def enable_vsa_gates(
        self,
        *,
        sparsity: float | None = None,
        tile_size: int = 64,
        ref_policy: str | None = None,
        ref_keep_rate: float | None = None,
    ) -> None:
        """Give every DiT block's attention a VSA compression gate.

        A FastH3 VSA artifact assigns these projections rather than adding to
        them, so they have to exist before the weight stream reaches them. The
        token refiner is left alone: the artifact carries gates for the 50 DiT
        blocks only.
        """
        if self.vsa_gates_enabled:
            return
        for block in self.blocks:
            block.attn.enable_vsa_gate()
            block.attn.vsa_sparsity = sparsity
            block.attn.vsa_tile_size = tile_size
            block.attn.vsa_ref_policy = ref_policy
            block.attn.vsa_ref_keep_rate = ref_keep_rate
            if sparsity is not None:
                for parameter in block.attn.to_gate_compress.parameters():
                    parameter.missing_param_init = "error"
        self.vsa_gates_enabled = True

    def prefill_adaln_projections(self, timestep_groups: Iterable[torch.Tensor]) -> tuple[MiniMaxH3AdalnStep, ...]:
        """Fill missing projections and prepare exact cache inputs for an image request."""
        if (
            self.training
            or not self.adaln_cache.max_bytes
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or self.adaln_cache._has_forward_hooks(self.time_embedder)
        ):
            return ()

        step_embeddings = [self.time_embedder(timesteps) for timesteps in timestep_groups]
        if not step_embeddings:
            return ()
        host_values = torch.cat([embedding.flatten() for embedding in step_embeddings]).cpu()
        host_embeddings = host_values.split([embedding.numel() for embedding in step_embeddings])
        steps = tuple(
            MiniMaxH3AdalnStep(embedding, tensor_digest(host.reshape(embedding.shape)))
            for embedding, host in zip(step_embeddings, host_embeddings, strict=True)
        )
        embeddings = {step.digest: step.embedding for step in steps}
        if self.adaln_cache.online_checkpoint:
            self.adaln_cache.prefill_online_plans(embeddings)
            return steps
        for layer in (*self.blocks, self.final_layer):
            check_request_cancellation()
            layer.adaln_proj.prefill_projections(embeddings)
        return steps

    def independently_managed_offload_paths(self) -> frozenset[str]:
        """Declare CPU projections that retain their own staging under DLO."""
        offload = resolve_offload(self.od_config)
        if not (
            self.adaln_cache.offload_weights
            and offload.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE
            and offload.offloads(DIT_COMPONENT)
        ):
            return frozenset()
        return frozenset(
            name
            for name, module in self.named_modules()
            if isinstance(module, MiniMaxH3AdalnProj) and module._offload_weights
        )

    def enable_vdn(self, config: VDNConfig) -> None:
        """Convert every DiT block to VDN-H3 hybrid attention before loading.

        The token refiner attends over text only and stays dense.
        """
        for block in self.blocks:
            block.attn.enable_vdn(config)
        self.vdn_config = config
        self._mark_missing_params_required()

    def vdn_parameter_names(self) -> set[str]:
        """VDN parameters the checkpoint supplies; quantization fills its scales after loading."""
        return {name for name, _ in self.named_parameters() if ".attn.vdn." in name and not name.endswith("_scale")}

    def _vdn_window(self, layout: VideoTokenLayout | None, *, text_len: int, num_requests: int) -> VDNLayout:
        if num_requests != 1 or layout is None or layout.used_len is None:
            raise ValueError("VDN-H3 attention needs one packed request with its video layout per forward")
        target = next(span for span in reversed(layout.video_spans) if span.role == "target")
        return self.vdn_config.window(
            used=layout.used_len, text_len=text_len, video_start=target.start, grid=target.latent_grid
        )

    def _mark_missing_params_required(self) -> None:
        for _, param in self.named_parameters():
            param.missing_param_init = "zeros" if getattr(param, "is_checkpoint_optional", False) else "error"

    def _rope_local_span(self, seq_len: int) -> tuple[int, int]:
        """Return the sequence-parallel rows owned by this DiT rank."""
        local_sp_registry = getattr(self.local_sp_prepare, "_hook_registry", None)
        hooks_applied = local_sp_registry is not None
        if local_sp_registry is not None:
            local_sp_hook = local_sp_registry.get_hook(_LOCAL_SP_PREPARE_HOOK)
            hooks_applied = local_sp_hook is not None
        return _sequence_parallel_local_span(
            seq_len,
            hooks_applied=hooks_applied,
        )

    def prepare_rope_table(
        self,
        img_position_ids: torch.Tensor,
        *,
        seq_len: int,
    ) -> torch.Tensor:
        """Build the static local RoPE table once for one denoise branch.

        A MiniMax-H3 denoise branch reuses its packed position IDs at every
        scheduler step. The returned table is local to the current sequence-
        parallel rank, and therefore must be built by the model that will
        consume it rather than cached globally across requests or ranks.
        """
        local_start, local_len = self._rope_local_span(seq_len)
        rope_position_ids = img_position_ids.narrow(1, local_start, local_len)
        return _build_rope_table(self.rope(rope_position_ids).to(img_position_ids.device))

    def _validate_prepared_rope_table(
        self,
        rope_table: torch.Tensor,
        *,
        local_len: int,
        device: torch.device,
    ) -> None:
        expected_width = 6 * self.arch.rope_inv_freq_len
        if rope_table.dim() != 2 or tuple(rope_table.shape) != (local_len, expected_width):
            raise ValueError(
                "rope_table must be [local_seq_len, rotary_dim] for the current "
                f"sequence-parallel rank, got {list(rope_table.shape)}; expected "
                f"[{local_len}, {expected_width}]."
            )
        if rope_table.device != device:
            raise ValueError(f"rope_table device {rope_table.device} must match x device {device}.")
        if rope_table.dtype != _BF16_DTYPE:
            raise ValueError(f"rope_table must be {_BF16_DTYPE}, got {rope_table.dtype}.")

    def _invalidate_local_patch_proj_cache(self) -> None:
        self._vp_local_sig: tuple[Any, ...] | None = None
        self._vp_local_shards: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None

    def _project_video_patch_local(self, x_rows: torch.Tensor) -> torch.Tensor | None:
        """Replicate small FP32 ``video_patch_proj`` shards locally under TP > 1."""
        from torch.nn.modules import module as module_hooks
        from vllm.distributed import get_tp_group

        proj = self.video_patch_proj
        tp_world = get_tensor_model_parallel_world_size()
        if (
            tp_world <= 1
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or proj.bias is None
            or not getattr(proj, "gather_output", True)
        ):
            return None

        device = x_rows.device
        weight = proj.weight
        bias = proj.bias
        sig: tuple[Any, ...] | None = None
        local_eligible = (
            weight.device == device
            and bias.device == device
            and weight.shape[0] * tp_world == self.hidden_size
            and not getattr(proj, "lora_a_stacked", None)
            and not proj._forward_pre_hooks
            and not proj._forward_hooks
            and not module_hooks._global_forward_pre_hooks
            and not module_hooks._global_forward_hooks
        )
        if local_eligible:
            try:
                sig = (
                    device,
                    tp_world,
                    weight.data_ptr(),
                    weight._version,
                    bias.data_ptr(),
                    bias._version,
                )
            except RuntimeError:
                local_eligible = False

        shards = getattr(self, "_vp_local_shards", None)
        local_warm = local_eligible and shards is not None and getattr(self, "_vp_local_sig", None) == sig

        tp_group = get_tp_group()
        vote = torch.tensor([int(local_eligible), int(local_warm)], dtype=torch.int32, device=device)
        torch.distributed.all_reduce(vote, group=tp_group.device_group)
        if int(vote[0].item()) != tp_world:
            return None

        if int(vote[1].item()) != tp_world:
            w_sh = weight.detach().to(device=device, dtype=_FP32_DTYPE).contiguous()
            b_sh = bias.detach().to(device=device, dtype=_FP32_DTYPE).contiguous()
            w_list = [torch.empty_like(w_sh) for _ in range(tp_world)]
            b_list = [torch.empty_like(b_sh) for _ in range(tp_world)]
            torch.distributed.all_gather(w_list, w_sh, group=tp_group.device_group)
            torch.distributed.all_gather(b_list, b_sh, group=tp_group.device_group)
            shards = tuple((w.contiguous(), b.contiguous()) for w, b in zip(w_list, b_list))
            self._vp_local_shards = shards
            self._vp_local_sig = sig

        n_img = int(x_rows.shape[0])
        shard_h = self.hidden_size // tp_world
        video_embed = torch.empty((n_img, self.hidden_size), device=device, dtype=_BF16_DTYPE)
        for off in range(0, n_img, _LOCAL_PATCH_PROJ_CHUNK_ROWS):
            end = min(off + _LOCAL_PATCH_PROJ_CHUNK_ROWS, n_img)
            xr = x_rows[off:end]
            for idx, (w_i, b_i) in enumerate(shards):
                col = idx * shard_h
                video_embed[off:end, col : col + shard_h].copy_(F.linear(xr, w_i, b_i).to(_BF16_DTYPE))
        return video_embed

    def _apply(self, fn, recurse=True):
        # Derived outputs must not keep the old device alive after offload/move.
        if getattr(self, "adaln_cache", None) is not None:
            self.adaln_cache.clear()
        self._invalidate_local_patch_proj_cache()
        return super()._apply(fn, recurse=recurse)

    def post_load_weights(self) -> None:
        for name, param in self.named_parameters():
            if name in MINIMAX_H3_FP32_PARAM_NAMES and param.dtype != _FP32_DTYPE:
                raise ValueError(f"{name} must stay fp32 after load, got {param.dtype}.")
        for name, buffer in self.named_buffers():
            if name in MINIMAX_H3_FP32_BUFFER_NAMES and buffer.dtype != _FP32_DTYPE:
                raise ValueError(f"{name} must stay fp32 after load, got {buffer.dtype}.")

    def validate_restored_host_weights(self) -> None:
        """Validate mixed-precision invariants after lease-backed restore."""
        self.post_load_weights()

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        *,
        startup_lora: MiniMaxH3StartupLoRA | None = None,
    ) -> set[str]:
        """Load native or Diffusers H3 weights with the existing TP-aware loaders."""
        adaln_cache = getattr(self, "adaln_cache", None)
        if adaln_cache is not None:
            adaln_cache.clear()
        self._invalidate_local_patch_proj_cache()
        params = dict(self.named_parameters())
        params.update(dict(self.named_buffers()))
        loaded: set[str] = set()
        diffusers_weights = getattr(self, "_diffusers_weights", False)
        qkv_parts: dict[str, set[str]] = {}
        source_names: set[str] = set()
        skipped_adaln = (
            projection_names(self.arch.num_layers)
            if adaln_cache is not None and adaln_cache.online_checkpoint
            else frozenset()
        )
        strict_offline = getattr(self, "_strict_offline_loading", False)
        for name, loaded_weight in weights:
            if startup_lora is not None and name.endswith(
                (".weight_scale", ".weight_scale_inv", ".input_scale", ".qweight", ".wscales", ".wcscales", ".proj_up")
            ):
                raise ValueError("startup-merge requires original floating checkpoint weights")
            source_name = name
            layout = "plain"
            if ".attn.sla_module." in name:
                if name not in params:
                    raise ValueError(f"SLA weight has no model parameter (enable SLA_ATTN): {name}")
                if name in loaded:
                    raise ValueError(f"duplicate MiniMax-H3 SLA weight: {name}")
                default_weight_loader(params[name], loaded_weight)
                loaded.add(name)
                continue
            if diffusers_weights or strict_offline:
                if name in source_names:
                    raise ValueError(f"duplicate {'Diffusers' if diffusers_weights else 'offline'} H3 weight: {name}")
                source_names.add(name)
            if diffusers_weights:
                serialized_target = self._serialized_weight_map.get(name)
                if serialized_target is not None:
                    if startup_lora is not None:
                        raise ValueError("startup-merge does not support serialized quantized checkpoints")
                    param = params[serialized_target]
                    param.weight_loader(param, loaded_weight)
                    loaded.add(serialized_target)
                    continue
                module, _, kind = name.rpartition(".")
                target = _resolve_native_target(module)
                if target is None or kind not in {"weight", "bias", "weight_scale"}:
                    raise ValueError(f"unsupported Diffusers H3 weight: {name}")
                name, layout = f"{target[0]}.{kind}", target[1]
            param = params.get(name)
            if param is None:
                if diffusers_weights:
                    raise ValueError(f"Diffusers H3 weight has no model parameter: {name}")
                if name in skipped_adaln:
                    continue
                if strict_offline:
                    raise ValueError(f"H3 checkpoint weight has no model parameter: {name}")
                logger.warning("Skipping MiniMax H3 weight not present in model: %s", name)
                continue
            if name.endswith(".weight_scale"):
                if loaded_weight.ndim == 1 and param.ndim == 2 and param.shape[-1] == 1:
                    loaded_weight = loaded_weight.unsqueeze(-1)
                elif loaded_weight.ndim == 2 and loaded_weight.shape[-1] == 1 and param.ndim == 1:
                    loaded_weight = loaded_weight.squeeze(-1)
            if strict_offline:
                if param.dtype == torch.int8 and loaded_weight.dtype != torch.int8:
                    raise ValueError(
                        f"{source_name}: offline integer requires int8 checkpoint weights, got {loaded_weight.dtype}"
                    )
                if loaded_weight.dtype == torch.int8 and param.dtype != torch.int8:
                    raise ValueError(
                        f"{source_name}: quantized weights target an unquantized layer; check ignored_layers"
                    )
                if name.endswith(".weight_scale") and (
                    not torch.isfinite(loaded_weight).all() or torch.any(loaded_weight <= 0)
                ):
                    raise ValueError(f"{source_name}: offline weight scale must be finite and positive")
                _assert_finite_for_dtype(loaded_weight, param.dtype, source_name)
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            if startup_lora is not None:
                module_name, _, parameter_name = name.rpartition(".")
                module = self.get_submodule(module_name)
                current_parameter = getattr(module, parameter_name)
                load_device = getattr(module, "_load_device", current_parameter.device)
                weight_loader = partial(startup_lora.load_weight, name, weight_loader, device=load_device)

            if layout in {"q", "k", "v"}:
                # vLLM can load each projection directly into its packed QKV
                # parameter, including TP slicing and online quantization.
                weight_loader(param, loaded_weight, layout)
                qkv_parts.setdefault(name, set()).add(layout)
            elif name.endswith(
                (".attn.qkv_proj.weight", ".attn.qkv_proj.weight_scale", ".attn.qkv_proj.weight_dual_scale")
            ):
                # The native checkpoint groups Q/K/V per head for both the
                # weight and its scale. Transform both before entering vLLM's
                # loader so each scale stays aligned with its weight rows.
                if name.endswith(".weight_scale") and loaded_weight.numel() == 1:
                    weight_loader(param, loaded_weight)
                else:
                    loaded_weight = _reorder_grouped_qkv_to_qkv(
                        loaded_weight,
                        num_query_groups=self.arch.num_attention_heads,
                        heads_per_group=1,
                        head_dim=self.arch.attention_head_dim,
                    )
                    weight_loader(param, loaded_weight)
            elif name.endswith(
                (
                    ".attn.qkv_proj.qweight",
                    ".attn.qkv_proj.proj_up",
                    ".attn.qkv_proj.wcscales",
                )
            ):
                # Serialized quantization checkpoints keep the same grouped
                # Q/K/V row order as the BF16 checkpoint. Reorder every tensor
                # with an output dimension before the QKV loader shards it.
                loaded_weight = _reorder_grouped_qkv_to_qkv(
                    loaded_weight,
                    num_query_groups=self.arch.num_attention_heads,
                    heads_per_group=1,
                    head_dim=self.arch.attention_head_dim,
                )
                weight_loader(param, loaded_weight)
            elif name.endswith(".attn.qkv_proj.wscales"):
                # E8M0 scales are stored [K // block, N], so reorder their N
                # axis through the same grouped-QKV permutation.
                loaded_weight = _reorder_grouped_qkv_to_qkv(
                    loaded_weight.T,
                    num_query_groups=self.arch.num_attention_heads,
                    heads_per_group=1,
                    head_dim=self.arch.attention_head_dim,
                ).T.contiguous()
                weight_loader(param, loaded_weight)
            elif name.endswith((".mlp.fc1.weight", ".mlp.fc1.weight_scale", ".mlp.fc1.weight_dual_scale")):
                if name.endswith(".weight_scale") and loaded_weight.numel() == 1:
                    weight_loader(param, loaded_weight)
                else:
                    if loaded_weight.shape[0] % 2:
                        raise ValueError(
                            "MiniMax H3 fc1 checkpoint rows must split evenly into "
                            f"gate/up matrices, got {tuple(loaded_weight.shape)}"
                        )
                    first, second = loaded_weight.chunk(2, dim=0)
                    gate, up = (second, first) if layout == "swap_halves" else (first, second)
                    weight_loader(param, gate, 0)
                    weight_loader(param, up, 1)
            else:
                weight_loader(param, loaded_weight)
            loaded.add(name)
        if getattr(self, "_serialized_mxfp4", False):
            required_mx = {
                name for name, param in self.named_parameters() if not getattr(param, "is_checkpoint_optional", False)
            }
            if missing_mx := required_mx - loaded:
                raise ValueError(f"MiniMax-H3 MXFP4 checkpoint is missing weights: {sorted(missing_mx)}")
        if diffusers_weights:
            for name, parts in qkv_parts.items():
                if parts != {"q", "k", "v"}:
                    raise ValueError(f"incomplete Diffusers H3 QKV group {name}: {sorted(parts)}")
            # Diffusers reconstructs RoPE from config instead of storing this
            # native checkpoint buffer. Compute on CPU for identical values.
            freq_dim = self.arch.rope_inv_freq_len
            rope = 1.0 / (
                self._rope_theta
                ** (torch.arange(0, 2 * freq_dim, 2, dtype=torch.float32, device="cpu") / (2 * freq_dim))
            )
            default_weight_loader(params["rope.inv_freq"], rope)
            loaded.add("rope.inv_freq")
        required_sla = {
            name
            for name, param in params.items()
            if ".attn.sla_module." in name and getattr(param, "is_checkpoint_required", False)
        }
        if missing_sla := required_sla - loaded:
            raise ValueError(f"MiniMax-H3 SLA checkpoint is missing projection weights: {sorted(missing_sla)}")
        for name, param in params.items():
            if ".attn.sla_module." in name and name not in loaded and getattr(param, "is_checkpoint_optional", False):
                nn.init.zeros_(param)
        if strict_offline:
            required = {name for name, param in params.items() if not getattr(param, "is_checkpoint_optional", False)}
            if missing := required - loaded:
                raise ValueError(f"offline H3 checkpoint is incomplete: {sorted(missing)[:8]}")
        return loaded

    @staticmethod
    def _pos_ids(pos_info: Any, key: str) -> torch.Tensor:
        if isinstance(pos_info, dict):
            ids = pos_info.get("position_ids")
        else:
            ids = getattr(pos_info, "position_ids", None)
        if ids is None:
            raise ValueError(f"{key}.position_ids is required")
        return ids.view(-1).to(torch.long)

    @staticmethod
    def _psp_field(psp: Any, key: str, field: str) -> Any:
        if isinstance(psp, dict):
            value = psp.get(field)
        else:
            value = getattr(psp, field, None)
        if value is None:
            raise ValueError(f"{key}.{field} is required")
        return value

    @staticmethod
    def _psp_optional(psp: Any, field: str, default: Any) -> Any:
        value = psp.get(field) if isinstance(psp, dict) else getattr(psp, field, None)
        return default if value is None else value

    def _embed_row_indices(
        self,
        *,
        img_pos: torch.Tensor,
        audio_pos: torch.Tensor,
        text_pos: torch.Tensor,
        seq_len: int,
        local_span: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Select this rank's rows; derived models may reuse a prepared selection."""
        local_start, local_len = local_span
        if local_len == seq_len:
            return img_pos, audio_pos, img_pos, audio_pos, text_pos, None
        local_end = local_start + local_len
        img_mask = (img_pos >= local_start) & (img_pos < local_end)
        audio_mask = (audio_pos >= local_start) & (audio_pos < local_end)
        text_mask = (text_pos >= local_start) & (text_pos < local_end)
        img_global_pos = img_pos[img_mask]
        audio_global_pos = audio_pos[audio_mask]
        return (
            img_global_pos,
            audio_global_pos,
            img_global_pos - local_start,
            audio_global_pos - local_start,
            text_pos[text_mask] - local_start,
            torch.nonzero(text_mask, as_tuple=False).view(-1),
        )

    @torch.compiler.disable
    def _adaln_cache_key(self, unique_timesteps: torch.Tensor, t_emb: torch.Tensor) -> Any | None:
        """Name the step's timestep values instead of hashing its embedding.

        The key must change whenever ``t_emb`` would: it carries the exact
        timestep values and the time-embedder weight signature. A precomputed
        AdaLN sidecar indexes its payload by the embedding digest, so the host
        key stays off while one is attached. A forward hook, or LoRA state on a
        child module that the top-level signature does not see, can change
        ``t_emb`` without changing the timesteps or the weights, so the key
        stays off in both cases.
        """
        cache = self.adaln_cache
        if not getattr(cache, "max_bytes", 0):
            return None
        host_key = getattr(unique_timesteps, "_h3_host_key", None)
        if host_key is None or getattr(cache, "sidecar", None) is not None:
            return None
        if cache._has_forward_hooks(self.time_embedder):
            return None
        if any(isinstance(submodule, BaseLayerWithLoRA) for submodule in self.time_embedder.modules()):
            return None
        try:
            signature = cache._signature(self.time_embedder)
        except RuntimeError:
            return None
        return (host_key, t_emb.dtype, tuple(t_emb.shape), signature)

    def _embed(
        self,
        *,
        x: torch.Tensor,
        audio_x: torch.Tensor,
        text_embeddings_selected: torch.Tensor,
        unique_timesteps: torch.Tensor,
        img_pos: torch.Tensor,
        audio_pos: torch.Tensor,
        text_pos: torch.Tensor,
        refiner_cu_seqlens: torch.Tensor,
        refiner_max_seqlen: int,
        seq_len: int,
        device: torch.device,
        endpoint_timesteps: torch.Tensor | None = None,
        local_span: tuple[int, int],
        num_requests: int = 1,
        global_positions: torch.Tensor | None = None,
        refined_text: MiniMaxH3RefinedText | None = None,
        attention_layout: int | None = None,
        timestep_embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build this rank's packed multimodal embedding rows.

        Returns (decoder_input [S_local, H] bf16, t_emb [M, t_dim] fp32).

        ``num_requests`` defaults to a single packed request so callers that
        pre-date the continuous-batching change (e.g. TeaCache's extractor
        contract) do not silently miss the kwarg. ``forward()`` reads the real
        value from ``packed_seq_params["num_requests"]``.
        """
        local_len = local_span[1]
        if global_positions is not None:
            if global_positions.ndim != 1:
                raise ValueError("global_positions must be a 1-D tensor")
            local_len = int(global_positions.numel())
            position_to_local = torch.full((seq_len,), -1, dtype=torch.long, device=device)
            position_to_local.index_copy_(
                0,
                global_positions,
                torch.arange(local_len, device=device, dtype=torch.long),
            )
            img_mapped = position_to_local.index_select(0, img_pos)
            audio_mapped = position_to_local.index_select(0, audio_pos)
            text_mapped = position_to_local.index_select(0, text_pos)
            img_mask = img_mapped >= 0
            audio_mask = audio_mapped >= 0
            text_mask = text_mapped >= 0
            img_global_pos = img_pos[img_mask]
            audio_global_pos = audio_pos[audio_mask]
            img_local_pos = img_mapped[img_mask]
            audio_local_pos = audio_mapped[audio_mask]
            text_local_pos = text_mapped[text_mask]
            text_local_indices = torch.nonzero(text_mask, as_tuple=False).view(-1)
        else:
            img_global_pos, audio_global_pos, img_local_pos, audio_local_pos, text_local_pos, text_local_indices = (
                self._embed_row_indices(
                    img_pos=img_pos, audio_pos=audio_pos, text_pos=text_pos, seq_len=seq_len, local_span=local_span
                )
            )

        # Latent embedders stay fp32 in and out; their outputs are cast to the
        # bf16 sequence dtype only during indexed scattering.
        x_rows = x.view(-1, x.shape[-1]).index_select(0, img_global_pos).to(_FP32_DTYPE)
        video_embed = self._project_video_patch_local(x_rows)
        if video_embed is None:
            video_embed, _ = self.video_patch_proj(x_rows)
        audio_rows = audio_x.view(-1, audio_x.shape[-1])
        audio_rows = audio_rows.index_select(0, audio_global_pos).to(_FP32_DTYPE)
        if self.audio_patch_proj is None:
            if audio_rows.shape[0]:
                raise ValueError(
                    "this MiniMax H3 checkpoint is audio-free (audio_enabled: false) "
                    f"but the request packs {audio_rows.shape[0]} audio rows"
                )
            audio_embed = audio_rows.new_empty((0, self.hidden_size))
        else:
            audio_embed, _ = self.audio_patch_proj(audio_rows)

        text_embed = None if refined_text is None or attention_layout is not None else refined_text.rows
        if text_embed is None and text_embeddings_selected.shape[0] == 0:
            # A document without text rows: its condition K/V come from a cache.
            text_embed = torch.empty((0, self.hidden_size), device=device, dtype=_BF16_DTYPE)
        elif text_embed is None:
            text_rows = text_embeddings_selected.to(device=device, dtype=_BF16_DTYPE)
            text_embed, _ = self.condition_proj(text_rows)
            text_embed = self.token_refiner(
                text_embed,
                cu_seqlens=refiner_cu_seqlens,
                max_seqlen=refiner_max_seqlen,
                num_requests=num_requests,
                **({"attention_layout": attention_layout} if attention_layout is not None else {}),
            )
            if refined_text is not None and attention_layout is None:
                refined_text.rows = text_embed
        if text_local_indices is not None:
            text_embed = text_embed.index_select(0, text_local_indices)

        # Keep the unsharded allocation tied to a tensor shape. A separately
        # carried symbolic local_len can lose its binding when Inductor resumes
        # compilation around layerwise offload hooks.
        embedding_rows = local_len if local_len != seq_len else x.shape[1]
        embeddings = torch.zeros(
            (embedding_rows, self.hidden_size),
            device=device,
            dtype=_BF16_DTYPE,
        )
        embeddings.index_copy_(
            0,
            text_local_pos,
            text_embed.to(_BF16_DTYPE)[: text_local_pos.shape[0]],
        )
        embeddings.index_copy_(
            0,
            img_local_pos,
            video_embed.to(_BF16_DTYPE)[: img_local_pos.shape[0]],
        )
        embeddings.index_copy_(
            0,
            audio_local_pos,
            audio_embed.to(_BF16_DTYPE)[: audio_local_pos.shape[0]],
        )

        t_emb = self.time_embedder(unique_timesteps) if timestep_embedding is None else timestep_embedding
        if hasattr(self, "hyperflow_endpoint"):
            if endpoint_timesteps is None or endpoint_timesteps.shape != unique_timesteps.shape:
                raise ValueError("HyperFlow needs one endpoint for each unique timestep")
            endpoint = self.hyperflow_endpoint(endpoint_timesteps.to(device))
            t_emb = t_emb + self.hyperflow_gate * (endpoint - t_emb)
        return embeddings, t_emb

    def create_reference_kv_state(
        self,
        *,
        global_reference_rows: int,
        device: torch.device,
    ) -> MiniMaxH3ReferenceKVTier2State | None:
        from vllm_omni.diffusion.kv_offload_config import parse_reference_kv_config

        if reference_isolation_enabled(self.od_config):
            if getattr(self, "vdn_config", None) is not None:
                raise ValueError("--kv-isolate does not support VDN-H3")
            if global_reference_rows > 0 and not _supports_reference_kv_compaction(self.blocks):
                raise ValueError("--kv-isolate requires no SP or pure Ulysses attention")
            from .reference_isolation_cache import create_isolated_reference_cache
            from .reference_kv_cache_dit import iter_minimax_h3_blocks

            return create_isolated_reference_cache(
                num_layers=sum(1 for _ in iter_minimax_h3_blocks(self.blocks)),
                global_reference_rows=global_reference_rows,
                device=device,
            )
        config = parse_reference_kv_config(getattr(self.od_config, "kv_offload_config", None))
        if config is None:
            return None
        if getattr(self, "vdn_config", None) is not None:
            raise ValueError("MiniMax H3 reference-KV offload does not support VDN-H3 hybrid attention")
        if global_reference_rows > 0 and not _supports_reference_kv_compaction(self.blocks):
            raise ValueError(
                "MiniMax H3 reference-KV reuse requires no SP or pure Ulysses attention, and FASTVIDEO_VSA "
                "in neither the base attention nor any attention schedule profile"
            )
        from vllm_omni.diffusion.models.minimax_h3.reference_kv_cache import MiniMaxH3ReferenceKVTier2State
        from vllm_omni.diffusion.models.minimax_h3.reference_kv_cache_dit import iter_minimax_h3_blocks

        return MiniMaxH3ReferenceKVTier2State.from_config(
            config=config,
            num_layers=sum(1 for _ in iter_minimax_h3_blocks(self.blocks)),
            global_reference_rows=global_reference_rows,
            device=device,
        )

    def forward(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        runner = getattr(self, "_attention_strategy_runner", None)
        if runner is not None:
            return runner(**kwargs)
        return self.forward_with_attention_layout(**kwargs)

    def forward_with_attention_layout(
        self,
        *,
        attention_layout: int | None = None,
        pdd_step: int | None = None,
        endpoint_timesteps: torch.Tensor | None = None,
        refined_text: MiniMaxH3RefinedText | None = None,
        adaln_step: MiniMaxH3AdalnStep | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Packed inference forward.

        Keyword names follow the checkpoint's serving contract.
        Returns `(video_logits, audio_logits)` from rows selected by
        `img_pos_for_infer_output_info` and `audio_pos_info`, with condition
        rows zeroed by update masks.
        """
        if attention_layout is not None and not self.attention_execution.strategy_enabled:
            raise ValueError("A fixed attention layout requires a startup strategy")
        # Strict keyword contract: refuse any kwarg forward does not consume.
        unexpected = sorted(set(kwargs) - _FORWARD_SUPPORTED_KWARGS)
        if unexpected:
            raise TypeError(
                "MiniMaxH3DiTModel.forward received unexpected kwargs: "
                f"{unexpected}; supported kwargs: "
                f"{sorted(_FORWARD_SUPPORTED_KWARGS)}"
            )

        x = _required_kwarg(kwargs, "x")
        audio_x = _required_kwarg(kwargs, "audio_x")
        img_position_ids = _required_kwarg(kwargs, "img_position_ids")
        unique_timesteps = _required_kwarg(kwargs, "unique_timesteps")
        inverse_indices = _required_kwarg(kwargs, "inverse_indices").view(-1).to(torch.long)
        update_mask = _required_kwarg(kwargs, "update_mask")
        token_tags = _required_kwarg(kwargs, "token_tags").view(-1).to(torch.long)
        skip_mask_out_condition = bool(kwargs.get("skip_mask_out_condition", False))
        text_selected = _required_kwarg(kwargs, "prompt_embeds")
        control_rows = kwargs.get("control_rows")
        if control_rows is not None:
            adaln_step = None

        img_pos = self._pos_ids(_required_kwarg(kwargs, "img_pos_info"), "img_pos_info")
        audio_pos = self._pos_ids(_required_kwarg(kwargs, "audio_pos_info"), "audio_pos_info")
        text_pos = self._pos_ids(
            _required_kwarg(kwargs, "text_pos_info"),
            "text_pos_info",
        )
        infer_out_pos = self._pos_ids(
            _required_kwarg(kwargs, "img_pos_for_infer_output_info"),
            "img_pos_for_infer_output_info",
        )

        psp = _required_kwarg(kwargs, "packed_seq_params")
        cu_seqlens = self._psp_field(psp, "packed_seq_params", "cu_seqlens_q").to(torch.int32)
        max_seqlen = int(self._psp_field(psp, "packed_seq_params", "max_seqlen_q"))
        # How many requests share this packed sequence. Carried as a host int so
        # attention never reads cu_seqlens scalars off the device; a producer
        # that omits it is packing a single request.
        num_requests = int(self._psp_optional(psp, "num_requests", 1))
        vsa_prefix_segments = tuple(int(length) for length in self._psp_optional(psp, "vsa_prefix_segments", ()))
        refiner_psp = _required_kwarg(kwargs, "refiner_packed_seq_params")
        refiner_cu = self._psp_field(refiner_psp, "refiner_packed_seq_params", "cu_seqlens_q").to(torch.int32)
        refiner_max = int(self._psp_field(refiner_psp, "refiner_packed_seq_params", "max_seqlen_q"))
        video_layout = kwargs.get("video_token_layout")
        reference_kv_state = kwargs.get("reference_kv_state")
        reference_isolation = kwargs.get(REFERENCE_ISOLATION_STATE)
        if reference_isolation is None and reference_isolation_enabled(getattr(self, "od_config", None)):
            raise ValueError("--kv-isolate requires full-loop inference; step execution is unsupported")
        if reference_isolation is not None:
            if self.vdn_config is not None:
                raise ValueError("--kv-isolate does not support VDN-H3")
            if kwargs.get("control_rows") is not None:
                raise ValueError("--kv-isolate does not support ControlNet")
        vdn_window = None
        if self.vdn_config is not None:
            # Text rows lead the packed document.
            vdn_window = self._vdn_window(video_layout, text_len=int(text_pos.shape[0]), num_requests=num_requests)

        if x.dim() != 3 or x.shape[0] != 1:
            raise ValueError(f"x must be [1, S, C], got {list(x.shape)}")
        seq_len = int(x.shape[1])
        if token_tags.shape[0] != seq_len:
            raise ValueError(f"token_tags must cover the full packed sequence ({seq_len}), got {token_tags.shape[0]}.")
        if inverse_indices.shape[0] != seq_len:
            raise ValueError(f"inverse_indices must be [{seq_len}], got {list(inverse_indices.shape)}")
        device = x.device
        if reference_isolation is not None:
            reference_isolation.validate_presentation(
                sequence_rows=seq_len,
                used_rows=max_seqlen,
                num_requests=num_requests,
            )
            if not reference_isolation.geometry_ready:
                dynamic_layout = (
                    _compact_reference_video_layout(
                        video_layout,
                        reference_isolation.reference_positions,
                        max_seqlen - reference_isolation.reference_rows,
                    )
                    if video_layout is not None
                    else None
                )
                kv_layout = (
                    _reference_kv_video_layout(video_layout, reference_isolation.reference_positions, dynamic_layout)
                    if video_layout is not None
                    else None
                )
                reference_isolation.set_video_geometry(dynamic_layout, kv_layout)
        single_device_strategy = self.attention_execution.single_device_strategy
        local_span = (0, seq_len) if single_device_strategy else self._rope_local_span(seq_len)
        local_start, local_len = local_span
        compact_reference = False
        active_positions: torch.Tensor | None = None
        compact_local_positions: torch.Tensor | None = None
        if reference_kv_state is not None:
            if reference_kv_state.should_skip_reference_projection:
                if num_requests != 1 or not _supports_reference_kv_compaction(self.blocks):
                    raise ValueError("MiniMax H3 reference-KV reuse requires one request and no SP or pure Ulysses")
                compact_reference = True
            if compact_reference:
                reference_rows = reference_kv_state.global_reference_rows
                if max_seqlen <= reference_rows:
                    raise ValueError(f"reference rows {reference_rows} consume max sequence {max_seqlen}")
                active_positions = reference_kv_state.global_non_reference_positions
                if active_positions.numel() != seq_len - reference_rows:
                    raise RuntimeError(
                        "cached global target row count changed: "
                        f"{active_positions.numel()} != "
                        f"{seq_len - reference_rows}"
                    )
                active_positions = _align_compact_positions(
                    active_positions,
                    seq_len=seq_len,
                    used_len=max_seqlen,
                    local_len=local_len,
                )
                compact_local_positions = _local_compact_positions(
                    active_positions,
                    seq_len=seq_len,
                    local_start=local_start,
                    local_len=local_len,
                )
                if compact_local_positions is None:
                    raise ValueError("MiniMax H3 reference-KV target rows cannot form an equal SP shard")
                trimmed_padding = seq_len - reference_rows - int(active_positions.numel())
                if (
                    local_start == 0
                    and trimmed_padding
                    and not getattr(reference_kv_state, "_sp_alignment_logged", False)
                ):
                    logger.info(
                        "MiniMax H3 reference-KV SP alignment: original=%d used=%d reference=%d "
                        "compact=%d sp=%d dropped_padding=%d",
                        seq_len,
                        max_seqlen,
                        reference_rows,
                        int(active_positions.numel()),
                        seq_len // local_len,
                        trimmed_padding,
                    )
                    reference_kv_state._sp_alignment_logged = True

        rope_table = kwargs.get("rope_table")
        if compact_reference and local_len != seq_len:
            assert compact_local_positions is not None
            rope_table = reference_kv_state.compact_rope_table
            if rope_table is None:
                compact_rope_ids = img_position_ids.to(device).index_select(1, compact_local_positions)
                rope_table = _build_rope_table(self.rope(compact_rope_ids).to(device))
                rope_table = reference_kv_state.cache_compact_rope_table(rope_table)
            self._validate_prepared_rope_table(
                rope_table,
                local_len=compact_local_positions.numel(),
                device=device,
            )
        elif rope_table is None:
            if current_omni_platform.is_npu():
                rope_table = self.prepare_rope_table(
                    img_position_ids,
                    seq_len=seq_len,
                )
            else:
                # Keep CUDA/CPU numerically and structurally identical to the
                # main-branch reference path used by the H100 accuracy suite.
                rope_position_ids = img_position_ids.narrow(1, local_start, local_len)
                rope_table = _build_rope_table(self.rope(rope_position_ids).to(device))
        else:
            self._validate_prepared_rope_table(
                rope_table,
                local_len=local_len,
                device=device,
            )

        decoder_input, t_emb = self._embed(
            x=x,
            audio_x=audio_x,
            text_embeddings_selected=text_selected,
            unique_timesteps=unique_timesteps.view(-1).to(device),
            endpoint_timesteps=endpoint_timesteps,
            img_pos=img_pos.to(device),
            audio_pos=audio_pos.to(device),
            text_pos=text_pos.to(device),
            refiner_cu_seqlens=refiner_cu.to(device),
            refiner_max_seqlen=refiner_max,
            attention_layout=attention_layout,
            num_requests=num_requests,
            seq_len=seq_len,
            device=device,
            local_span=local_span,
            global_positions=(compact_local_positions if compact_reference and local_len != seq_len else None),
            refined_text=refined_text,
            timestep_embedding=adaln_step.embedding if adaln_step is not None else None,
        )

        combined_indices = (inverse_indices * MINIMAX_H3_ADALN_MODALITY_NUM + token_tags.clamp(min=0)).to(device)
        inverse_indices = inverse_indices.to(device)

        hidden = decoder_input
        cu_seqlens = cu_seqlens.to(device)
        block_rope = rope_table
        block_combined = combined_indices
        block_packed_total = seq_len
        block_max_seqlen = max_seqlen

        reference_mask: torch.Tensor | None = None
        if reference_kv_state is not None and not compact_reference:
            reference_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
            condition_rows = ~update_mask.view(-1).to(device=device, dtype=torch.bool)
            reference_mask.index_fill_(0, infer_out_pos.to(device)[condition_rows], True)
            reference_kv_state.set_global_reference_mask(reference_mask)

        if compact_reference:
            assert active_positions is not None
            reference_rows = reference_kv_state.global_reference_rows
            block_packed_total = int(active_positions.numel())
            block_max_seqlen = max_seqlen - reference_rows
            cu_seqlens = cu_seqlens.clone()
            cu_seqlens[1] = block_max_seqlen
            cu_seqlens[-1] = block_packed_total
            if local_len == seq_len:
                hidden = hidden.index_select(0, active_positions)
                block_rope = block_rope.index_select(0, active_positions)
                block_combined = block_combined.index_select(0, active_positions)
                if not single_device_strategy:
                    hidden, block_rope, block_combined = self.sp_prepare(hidden, block_rope, block_combined)
            else:
                # Embeddings and RoPE already contain this rank's equal
                # compact shard. Metadata starts global so its SP hook selects
                # exactly the same compact rows.
                block_combined = block_combined.index_select(0, active_positions)
                hidden, block_rope, block_combined = self.local_sp_prepare(hidden, block_rope, block_combined)
        else:
            if local_len == seq_len:
                if not single_device_strategy:
                    hidden, block_rope, block_combined = self.sp_prepare(hidden, block_rope, block_combined)
            else:
                hidden, block_rope, block_combined = self.local_sp_prepare(hidden, block_rope, block_combined)
            if reference_kv_state is not None:
                reference_kv_state.set_local_sequence_rows(hidden.shape[0])

        block_video_layout = video_layout
        if compact_reference:
            block_video_layout = None
            if video_layout is not None:
                if not hasattr(reference_kv_state, "_compact_video_layout"):
                    positions = reference_kv_state.global_reference_positions
                    permutation = video_layout.rf_permutation
                    if permutation:
                        physical = positions.tolist()
                        positions = torch.tensor(sorted(permutation[row] for row in physical), dtype=torch.long)
                    compact_layout = _compact_reference_video_layout(video_layout, positions, block_max_seqlen)
                    reference_kv_state._reference_kv_video_layout = _reference_kv_video_layout(
                        video_layout, positions, compact_layout
                    )
                    if compact_layout is not None and permutation:
                        compact_layout = replace(compact_layout, pre_rearranged=True, rf_permutation=permutation)
                    reference_kv_state._compact_video_layout = compact_layout
                block_video_layout = reference_kv_state._compact_video_layout

        control_scale = float(kwargs.get("control_context_scale", 1.0))
        if not math.isfinite(control_scale) or control_scale < 0:
            raise ValueError("control_context_scale must be finite and nonnegative")
        hints = {}
        if control_rows is not None and control_scale != 0:
            if self.controlnet is None:
                raise ValueError("Control request requires --controlnet-model-path")
            if local_len != seq_len or hidden.shape[0] != seq_len or num_requests != 1:
                raise ValueError("H3 control supports a single request without sequence parallelism")
            # VideoX-Fun's control forward rounds the shared timestep embedding
            # to the packed-stream dtype before AdaLN's SiLU. Both branches and
            # the final head consume the same embedding. Keep the baseline FP32
            # path unchanged when control is absent or has zero strength.
            t_emb = t_emb.to(hidden.dtype)
            # Control rows describe the target canvas only. Clean condition rows (Ref2VA
            # references, guides) keep their hidden state and, like audio, get no hint.
            control_video_pos = img_pos.to(device)
            hint_free_pos = audio_pos.to(device)
            target_rows = update_mask.view(-1).to(device=device, dtype=torch.bool)
            if not bool(target_rows.all()):
                hint_free_pos = torch.cat((hint_free_pos, control_video_pos[~target_rows]))
                control_video_pos = control_video_pos[target_rows]
            hints = self.controlnet(
                hidden,
                control_rows,
                control_video_pos,
                hint_free_pos,
                t_emb=t_emb,
                combined_indices=block_combined,
                rope_table=block_rope,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                packed_total=seq_len,
                num_requests=num_requests,
            )
        if getattr(self, "adaln_cache", None) is not None and self.adaln_cache.max_bytes > 0:
            key = adaln_step.digest if adaln_step is not None else self._adaln_cache_key(unique_timesteps, t_emb)
            self.adaln_cache.prepare(t_emb, key=key)

        last_block = len(self.blocks) - 1
        exchange = None
        if getattr(self, "_use_input_exchange", False):
            from vllm.distributed.parallel_state import get_tp_group

            from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

            from .npu.sp_input_exchange import InputExchange

            exchange = InputExchange.for_request(
                block_rope,
                packed_total=block_packed_total,
                num_requests=num_requests,
                has_reference=reference_kv_state is not None or reference_isolation is not None,
                has_control=control_rows is not None,
                has_vdn=vdn_window is not None,
            )
            exchange = InputExchange.agree(
                exchange, self.blocks, hidden, get_sp_group().ulysses_group, get_tp_group().device_group
            )
        handover = {}
        for block_index, block in enumerate(self.blocks):
            defer_gate = block_index < last_block and block_index not in hints
            hidden = block(
                hidden,
                t_emb=t_emb,
                combined_indices=block_combined,
                rope_table=block_rope,
                cu_seqlens=cu_seqlens,
                max_seqlen=block_max_seqlen,
                packed_total=block_packed_total,
                num_requests=num_requests,
                video_layout=block_video_layout,
                vsa_prefix_segments=(() if compact_reference else vsa_prefix_segments),
                reference_kv_state=reference_kv_state,
                reference_kv_compact=compact_reference,
                reference_isolation=reference_isolation,
                vdn_window=vdn_window,
                **handover,
                **({"input_exchange": exchange} if exchange is not None else {}),
                **({"defer_gate": True} if defer_gate else {}),
                **({"attention_layout": attention_layout} if attention_layout is not None else {}),
            )
            handover = {}
            if defer_gate:
                hidden, pending_gate = hidden
                handover = {"pending_gate": pending_gate}
            if block_index in hints:
                hidden = hidden + hints.pop(block_index) * control_scale
        if local_len == seq_len:
            if not single_device_strategy:
                hidden = self.sp_gather(hidden)
            final_inverse_indices = (
                inverse_indices.index_select(0, active_positions) if active_positions is not None else inverse_indices
            )
            video_logits, audio_logits = self.final_layer(
                hidden,
                t_emb=t_emb,
                inverse_indices=final_inverse_indices,
                pdd_step=pdd_step,
            )
            if active_positions is not None:
                compact_video = video_logits
                compact_audio = audio_logits
                video_logits = compact_video.new_zeros((seq_len, compact_video.shape[-1]))
                audio_logits = compact_audio.new_zeros((seq_len, compact_audio.shape[-1]))
                video_logits.index_copy_(0, active_positions, compact_video)
                audio_logits.index_copy_(0, active_positions, compact_audio)
        elif compact_reference:
            assert active_positions is not None
            assert compact_local_positions is not None
            local_inverse_indices = inverse_indices.index_select(0, compact_local_positions)
            video_logits, audio_logits = self.final_layer(
                hidden,
                t_emb=t_emb,
                inverse_indices=local_inverse_indices,
                pdd_step=pdd_step,
            )
            compact_logits = torch.cat((video_logits, audio_logits), dim=-1)
            compact_logits = self.sp_gather(compact_logits)
            video_width = self.arch.latents_dim * math.prod(self.arch.patch_size)
            compact_video = compact_logits[..., :video_width]
            compact_audio = compact_logits[..., video_width:]
            video_logits = compact_video.new_zeros((seq_len, compact_video.shape[-1]))
            audio_logits = compact_audio.new_zeros((seq_len, compact_audio.shape[-1]))
            video_logits.index_copy_(0, active_positions, compact_video)
            audio_logits.index_copy_(0, active_positions, compact_audio)
        else:
            local_inverse_indices = inverse_indices.narrow(
                0,
                local_start,
                local_len,
            )
            video_logits, audio_logits = self.final_layer(
                hidden,
                t_emb=t_emb,
                inverse_indices=local_inverse_indices,
                pdd_step=pdd_step,
            )
            compact_logits = torch.cat((video_logits, audio_logits), dim=-1)
            compact_logits = self.sp_gather(compact_logits)
            video_width = self.arch.latents_dim * math.prod(self.arch.patch_size)
            video_logits = compact_logits[..., :video_width]
            audio_logits = compact_logits[..., video_width:]

        # Select target and condition rows at inference-output positions, then
        # zero the condition rows.
        video_logits = video_logits.index_select(0, infer_out_pos.to(device))
        audio_logits = audio_logits.index_select(0, audio_pos.to(device))
        if not skip_mask_out_condition:
            update_mask = update_mask.view(-1).to(device)
            if update_mask.shape[0] != video_logits.shape[0]:
                raise ValueError(f"update_mask length mismatch: {update_mask.shape[0]} != {video_logits.shape[0]}")
            video_logits = video_logits * update_mask.unsqueeze(-1)
            # Audio has no condition rows in the supported tasks, so its
            # derived update mask is all ones. Honor an explicit mask when
            # provided.
            update_audio_mask = kwargs.get("update_audio_mask")
            if update_audio_mask is not None:
                audio_logits = audio_logits * update_audio_mask.view(-1).unsqueeze(-1)
        return video_logits, audio_logits


EntryClass = MiniMaxH3DiTModel

__all__ = [
    "MINIMAX_H3_FP32_BUFFER_NAMES",
    "MINIMAX_H3_FP32_PARAM_NAMES",
    "MiniMaxH3DiTModel",
    "_reorder_grouped_qkv_to_qkv",
]
