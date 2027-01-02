# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from huggingface/diffusers@9904951e (models/transformers/transformer_kandinsky_s2v.py).
"""Kandinsky S2V 1.0 speech-to-video transformer.

Module and parameter names match the checkpoints, so a Diffusers
``transformer/diffusion_pytorch_model.safetensors`` loads with no remapping.

Inference is batch size 1 and the tensors carry no batch axis inside the model:
the visual stream is one packed sequence ``[memory | ref | visual]``, and the
speech cross-attention is frame-aligned (each latent frame attends only to its
own speech tokens). Tensor parallelism splits the attention heads and the FFN of
every block; Ulysses sequence parallelism shards the packed visual sequence,
while the text and speech towers and the conditioning stay replicated.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_gather
from vllm.model_executor.layers.linear import ColumnParallelLinear

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelInput, SequenceParallelOutput
from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available

_MIN_DURATION = 2
_FP32_MODULE_NAMES = frozenset(
    {
        "time_embeddings",
        "modulation",
        "text_modulation",
        "visual_modulation",
        "norm",
        "self_attention_norm",
        "cross_attention_norm",
        "cross_attention_norm_v2a",
        "feed_forward_norm",
        "query_norm",
        "key_norm",
    }
)


def _sequence_parallel_rank() -> int:
    """This rank's index in the sequence-parallel group; 0 when the parallel groups are not initialized."""
    from vllm_omni.diffusion.distributed import parallel_state

    if not parallel_state.model_parallel_is_initialized():
        return 0
    return parallel_state.get_sequence_parallel_rank()


def get_freqs(dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoid frequencies, built on the CPU as Diffusers builds them: a GPU ``exp`` can differ in the last bit."""
    return torch.exp(-math.log(max_period) * torch.arange(start=0, end=dim, dtype=torch.float32, device="cpu") / dim)


def apply_rotary(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """RoPE apply in fp32 (the tables are fp32), cast back to ``x.dtype``."""
    x_ = x.reshape(*x.shape[:-1], -1, 1, 2).float()
    return (rope.float() * x_).sum(dim=-1).reshape(*x.shape).to(dtype=x.dtype)


def audio_group_lengths(num_audio_tokens: int, duration: int) -> list[int]:
    """The first latent frame gets one speech token; the remaining frames split the rest evenly.

    Every frame needs at least one token: an empty group would leave a fully masked
    attention row, for which SDPA returns NaN.
    """
    if duration < _MIN_DURATION:
        raise ValueError(f"duration must be >= {_MIN_DURATION} to split the speech tokens, got {duration}")
    if num_audio_tokens < duration:
        raise ValueError(
            f"{num_audio_tokens} speech tokens cannot cover {duration} latent frames: every frame needs at least one"
        )
    rest = num_audio_tokens - 1
    bounds = [rest * i // (duration - 1) for i in range(duration)]
    return [1] + [end - start for start, end in zip(bounds[:-1], bounds[1:], strict=True)]


def audio_group_index(num_audio_tokens: int, duration: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather index ``(duration, max_len)`` of each latent frame's speech tokens, and a mask of the real ones.

    The group bounds of ``audio_group_lengths`` are computed on the device. The last
    group is the longest, so the padded index of every other group stays in range.
    """
    max_len = max(audio_group_lengths(num_audio_tokens=num_audio_tokens, duration=duration))
    ends = 1 + (num_audio_tokens - 1) * torch.arange(duration, device=device) // (duration - 1)
    starts = F.pad(ends[:-1], (1, 0))
    positions = torch.arange(max_len, device=device)
    mask = positions < (ends - starts)[:, None]
    index = starts[:, None] + positions
    return index, mask


def _on_device(table: torch.Tensor, device: torch.device) -> torch.Tensor:
    """``table`` on ``device``, moved only when it is elsewhere."""
    return table if table.device == device else table.to(device)


class KandinskyS2VTimeEmbeddings(nn.Module):
    """Sinusoidal time embedding, computed in fp32 all the way into the AdaLN modulation.

    The frequency table is a plain attribute rather than a buffer, so ``.to(dtype)``
    never casts it down.
    """

    def __init__(self, model_dim: int, time_dim: int, max_period: float = 10000.0):
        super().__init__()
        if model_dim % 2 != 0:
            raise ValueError(f"model_dim must be even, got {model_dim}")
        self.freqs = get_freqs(dim=model_dim // 2, max_period=max_period)
        self.in_layer = nn.Linear(model_dim, time_dim, bias=True)
        self.activation = nn.SiLU()
        self.out_layer = nn.Linear(time_dim, time_dim, bias=True)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """``(B,)`` timesteps -> ``(B, time_dim)`` embedding."""
        self.freqs = _on_device(table=self.freqs, device=time.device)
        args = torch.outer(time.to(torch.float32), self.freqs)
        time_embed = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.out_layer(self.activation(self.in_layer(time_embed)))


class KandinskyS2VGeneralEmbeddings(nn.Module):
    """Linear projection plus LayerNorm; used for the text, the pooled text and the speech."""

    def __init__(self, dim: int, model_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(dim, model_dim, bias=True)
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=True)

    def forward(self, embed: torch.Tensor) -> torch.Tensor:
        """``(..., dim)`` -> ``(..., model_dim)``; the norm runs in fp32."""
        embed = self.in_layer(embed)
        return self.norm(embed.float()).type_as(embed)


class KandinskyS2VVisualEmbeddings(nn.Module):
    """Patch projection for ``[T, H, W, C]`` latents."""

    def __init__(self, visual_dim: int, model_dim: int, patch_size: tuple[int, int, int]):
        super().__init__()
        self.patch_size = patch_size
        self.in_layer = nn.Linear(math.prod(patch_size) * visual_dim, model_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(T, H, W, C)`` latent -> ``(T/p0, H/p1, W/p2, model_dim)`` patch embeddings."""
        duration, height, width, channels = x.shape
        p_t, p_h, p_w = self.patch_size
        x = (
            x.view(duration // p_t, p_t, height // p_h, p_h, width // p_w, p_w, channels)
            .permute(0, 2, 4, 1, 3, 5, 6)
            .flatten(3, 6)
        )
        return self.in_layer(x)


class KandinskyS2VModulation(nn.Module):
    """AdaLN modulation projection, replicated on every rank."""

    def __init__(self, time_dim: int, model_dim: int, num_params: int):
        super().__init__()
        self.activation = nn.SiLU()
        self.out_layer = nn.Linear(time_dim, num_params * model_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, time_dim)`` -> ``(B, num_params * model_dim)``, in the layer's (fp32) dtype."""
        return self.out_layer(self.activation(x.to(self.out_layer.weight.dtype)))


class _ConditioningLinear(ColumnParallelLinear):
    """Match the dense GEMM shape for short text and speech sequences.

    Changing the output width can change BF16 accumulation order even for
    independent columns. Keep weights sharded at rest and materialize one
    projection at a time. Attention still consumes only this rank's heads.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return super().forward(x)
        weight = tensor_model_parallel_all_gather(self.weight, dim=0)
        bias = tensor_model_parallel_all_gather(self.bias, dim=0) if self.bias is not None else None
        out = F.linear(x, weight, bias)
        if self.gather_output:
            return out
        return out.chunk(self.tp_size, dim=-1)[self.tp_rank].contiguous()


def _project_shards(layer: ColumnParallelLinear, x: torch.Tensor) -> torch.Tensor:
    """Gather input channels so each output dot product rounds only once in BF16."""
    if layer.tp_size > 1:
        x = tensor_model_parallel_all_gather(x.contiguous(), dim=-1)
    return layer(x)


class KandinskyS2VFeedForward(nn.Module):
    """Tensor-parallel FFN with both projections sharded by output channel."""

    def __init__(self, dim: int, ff_dim: int, prefix: str = "", *, conditioning: bool = False):
        super().__init__()
        linear = _ConditioningLinear if conditioning else ColumnParallelLinear
        self.in_layer = linear(
            dim, ff_dim, bias=False, gather_output=False, return_bias=False, prefix=f"{prefix}.in_layer"
        )
        self.activation = nn.GELU()
        self.out_layer = linear(
            ff_dim, dim, bias=False, gather_output=True, return_bias=False, prefix=f"{prefix}.out_layer"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _project_shards(self.out_layer, self.activation(self.in_layer(x)))


class _FrameAlignedPlan:
    """Where this rank's noisy tokens sit on the ``(frame, token)`` grid.

    Without sequence parallelism the local noisy rows are the whole grid and the
    mapping is a reshape. Under Ulysses a rank holds a contiguous slice of the
    packed sequence, which may start and end mid-frame; its rows are scattered
    into the frames they touch, and the padding rows of the grid are dropped.
    """

    def __init__(
        self,
        *,
        local_start: int,
        local_end: int,
        num_clean_tokens: int,
        duration: int,
        tokens_per_frame: int,
        kv_index: torch.Tensor,
        kv_mask: torch.Tensor,
    ):
        noisy_start = num_clean_tokens
        noisy_end = num_clean_tokens + duration * tokens_per_frame
        start = max(local_start, noisy_start)
        end = min(local_end, noisy_end)
        self.row_start = max(start - local_start, 0)
        self.row_end = max(end - local_start, self.row_start)
        self.num_rows = self.row_end - self.row_start
        self.tokens_per_frame = tokens_per_frame
        self.scatter_index: torch.Tensor | None = None
        if self.num_rows == 0:
            return
        first_frame = (start - noisy_start) // tokens_per_frame
        last_frame = (end - 1 - noisy_start) // tokens_per_frame
        self.num_frames = last_frame - first_frame + 1
        self.kv_index = kv_index[first_frame : last_frame + 1]
        self.kv_mask = kv_mask[first_frame : last_frame + 1]
        offset = start - noisy_start - first_frame * tokens_per_frame
        if offset != 0 or self.num_rows != self.num_frames * tokens_per_frame:
            self.scatter_index = torch.arange(offset, offset + self.num_rows, device=kv_index.device)

    def to_grid(self, rows: torch.Tensor) -> torch.Tensor:
        """This rank's noisy rows ``(num_rows, ...)`` -> ``(frames, tokens_per_frame, ...)``, zero-filled."""
        if self.scatter_index is not None:
            grid = rows.new_zeros(self.num_frames * self.tokens_per_frame, *rows.shape[1:])
            rows = grid.index_copy(0, self.scatter_index, rows)
        return rows.reshape(self.num_frames, self.tokens_per_frame, *rows.shape[1:])

    def from_grid(self, grid: torch.Tensor) -> torch.Tensor:
        """Inverse of ``to_grid``: back to this rank's ``(num_rows, ...)`` rows."""
        rows = grid.flatten(0, 1)
        if self.scatter_index is not None:
            rows = rows.index_select(0, self.scatter_index)
        return rows


class KandinskyS2VAttention(nn.Module):
    """Attention with head-local QK RMSNorm.

    Tensor parallelism splits whole heads: Q/K/V and output projections
    shard their output channels. Only visual self-attention uses Ulysses.
    Text and speech inputs stay replicated across sequence-parallel ranks.
    The frame-aligned speech cross-attention has its own entry point.
    """

    def __init__(self, num_channels: int, head_dim: int, *, role: str, sequence_parallel: bool, prefix: str = ""):
        super().__init__()
        if num_channels % head_dim != 0:
            raise ValueError(f"num_channels={num_channels} is not divisible by head_dim={head_dim}")
        self.head_dim = head_dim
        self.num_heads = num_channels // head_dim // get_tensor_model_parallel_world_size()
        conditioning = role in ("kandinsky_s2v.text_self", "kandinsky_s2v.audio_self")
        query_linear = _ConditioningLinear if conditioning else ColumnParallelLinear
        kv_linear = ColumnParallelLinear if sequence_parallel else _ConditioningLinear
        for name, linear in (("to_query", query_linear), ("to_key", kv_linear), ("to_value", kv_linear)):
            self.add_module(
                name,
                linear(
                    num_channels,
                    num_channels,
                    bias=True,
                    gather_output=False,
                    return_bias=False,
                    prefix=f"{prefix}.{name}",
                ),
            )
        self.query_norm = nn.RMSNorm(head_dim)
        self.key_norm = nn.RMSNorm(head_dim)
        self.out_layer = query_linear(
            num_channels,
            num_channels,
            bias=True,
            gather_output=True,
            return_bias=False,
            prefix=f"{prefix}.out_layer",
        )
        self.attn = Attention(
            num_heads=self.num_heads,
            head_size=head_dim,
            causal=False,
            softmax_scale=1.0 / math.sqrt(head_dim),
            num_kv_heads=self.num_heads,
            prefix=prefix,
            role=role,
            role_category="self" if sequence_parallel or "self" in role else "cross",
            skip_sequence_parallel=not sequence_parallel,
        )

    def _project(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        rotary_emb: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Q from ``hidden_states``, K/V from ``encoder_hidden_states`` (self-attention when ``None``),
        each ``(..., heads, head_dim)`` after the QK RMSNorm and, when given, the rotary embedding."""
        cond = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        query = self.to_query(hidden_states).reshape(*hidden_states.shape[:-1], self.num_heads, self.head_dim)
        key = self.to_key(cond).reshape(*cond.shape[:-1], self.num_heads, self.head_dim)
        value = self.to_value(cond).reshape(*cond.shape[:-1], self.num_heads, self.head_dim)
        query = self.query_norm(query.float()).type_as(query)
        key = self.key_norm(key.float()).type_as(key)
        if rotary_emb is not None:
            query = apply_rotary(query, rotary_emb)
            key = apply_rotary(key, rotary_emb)
        return query, key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        rotary_emb: torch.Tensor | None = None,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        """Attention over the sequence dimension; ``attn_metadata`` carries the SP padding mask."""
        query, key, value = self._project(hidden_states, encoder_hidden_states, rotary_emb)
        out = self.attn(query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0), attn_metadata)[0]
        return _project_shards(self.out_layer, out.flatten(-2, -1))

    def forward_frame_aligned(
        self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, plan: _FrameAlignedPlan
    ) -> torch.Tensor:
        """Block-diagonal attention: each latent frame attends to its own speech tokens.

        The frames are equal in size, so the queries are laid out on a
        ``(frames, tokens_per_frame)`` grid; the speech groups are not, so they are
        gathered into a padded axis and masked. This is the masked SDPA call that
        Diffusers' native dispatch makes; the K/V are a handful of tokens per frame,
        so no attention backend is involved.
        """
        query, key, value = self._project(hidden_states, encoder_hidden_states, None)
        query = plan.to_grid(query)
        key = key[plan.kv_index]
        value = value[plan.kv_index]
        out = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=plan.kv_mask[:, None, None, :],
        ).transpose(1, 2)
        return _project_shards(self.out_layer, plan.from_grid(out).flatten(-2, -1))


class KandinskyS2VOutLayer(nn.Module):
    """Final AdaLN-modulated projection from tokens back to latent patches."""

    def __init__(self, model_dim: int, time_dim: int, visual_dim: int, patch_size: tuple[int, int, int]):
        super().__init__()
        self.patch_size = patch_size
        self.modulation = KandinskyS2VModulation(time_dim=time_dim, model_dim=model_dim, num_params=2)
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.out_layer = nn.Linear(model_dim, math.prod(patch_size) * visual_dim, bias=True)

    def forward(self, visual_embed: torch.Tensor, time_embed: torch.Tensor) -> torch.Tensor:
        """``(T, H, W, model_dim)`` -> ``(T*p0, H*p1, W*p2, visual_dim)``."""
        shift, scale = (p.float()[:, None, None] for p in torch.chunk(self.modulation(time_embed), 2, dim=-1))
        visual_embed = (self.norm(visual_embed.float()) * (scale + 1.0) + shift).type_as(visual_embed)
        x = self.out_layer(visual_embed)
        duration, height, width, _ = x.shape
        return (
            x.view(duration, height, width, -1, *self.patch_size)
            .permute(0, 4, 1, 5, 2, 6, 3)
            .flatten(0, 1)
            .flatten(1, 2)
            .flatten(2, 3)
        )


class KandinskyS2VRoPE1D(nn.Module):
    """1-D RoPE for the text and speech tokens; the table is a plain attribute, so it stays fp32."""

    def __init__(self, dim: int, max_pos: int = 1024, max_period: float = 10000.0):
        super().__init__()
        freq = get_freqs(dim=dim // 2, max_period=max_period)
        self.args = torch.outer(torch.arange(max_pos, dtype=freq.dtype, device="cpu"), freq)

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        """``(S,)`` positions -> ``(S, 1, dim/2, 2, 2)`` rotation matrices."""
        self.args = _on_device(table=self.args, device=pos.device)
        args = self.args[pos]
        rope = torch.stack([torch.cos(args), -torch.sin(args), torch.sin(args), torch.cos(args)], dim=-1)
        return rope.view(*rope.shape[:-1], 2, 2).unsqueeze(-4)


class KandinskyS2VRoPE3D(nn.Module):
    """3-D RoPE; the temporal axis spans negative positions for the memory frames.

    The tables are plain attributes, so they stay fp32.
    """

    def __init__(
        self,
        axes_dims: tuple[int, int, int],
        max_pos: tuple[int, int, int] = (128, 128, 128),
        max_period: float = 10000.0,
    ):
        super().__init__()
        self.offset_t = max_pos[0]
        self.args = []
        for i, (axes_dim, ax_max_pos) in enumerate(zip(axes_dims, max_pos, strict=True)):
            freq = get_freqs(dim=axes_dim // 2, max_period=max_period)
            start = -ax_max_pos if i == 0 else 0
            pos = torch.arange(start, ax_max_pos, dtype=freq.dtype, device="cpu")
            self.args.append(torch.outer(pos, freq))

    def forward(
        self,
        shape: tuple[int, int, int],
        pos: list[torch.Tensor],
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> torch.Tensor:
        """Rotation matrices ``(T, H, W, 1, head_dim/2, 2, 2)`` for a ``(T, H, W)`` grid at the given
        per-axis positions; ``scale_factor`` divides each axis' angles."""
        duration, height, width = shape
        self.args = [_on_device(table=args, device=pos[0].device) for args in self.args]
        args_0, args_1, args_2 = self.args
        args_t = args_0[pos[0] + self.offset_t] / scale_factor[0]
        args_h = args_1[pos[1]] / scale_factor[1]
        args_w = args_2[pos[2]] / scale_factor[2]
        args = torch.cat(
            [
                args_t.view(duration, 1, 1, -1).repeat(1, height, width, 1),
                args_h.view(1, height, 1, -1).repeat(duration, 1, width, 1),
                args_w.view(1, 1, width, -1).repeat(duration, height, 1, 1),
            ],
            dim=-1,
        )
        rope = torch.stack([torch.cos(args), -torch.sin(args), torch.sin(args), torch.cos(args)], dim=-1)
        return rope.view(*rope.shape[:-1], 2, 2).unsqueeze(-4)


def _modulate(norm: nn.Module, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, idx: torch.Tensor):
    """AdaLN in fp32: ``norm(x) * (1 + scale) + shift``, with row ``idx[i]`` of the modulation for token ``i``."""
    return (norm(x.float()) * (scale.float().index_select(0, idx) + 1.0) + shift.float().index_select(0, idx)).type_as(
        x
    )


def _gated_residual(x: torch.Tensor, gate: torch.Tensor, out: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``x + gate * out`` in fp32, with row ``idx[i]`` of the gate for token ``i``."""
    return (x.float() + gate.float().index_select(0, idx) * out.float()).type_as(x)


class KandinskyS2VTransformerTextEncoderBlock(nn.Module):
    """Time-modulated pre-norm block of the text tower."""

    def __init__(self, model_dim: int, time_dim: int, ff_dim: int, head_dim: int, prefix: str = ""):
        super().__init__()
        self.text_modulation = KandinskyS2VModulation(time_dim=time_dim, model_dim=model_dim, num_params=6)
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = KandinskyS2VAttention(
            model_dim,
            head_dim,
            role="kandinsky_s2v.text_self",
            sequence_parallel=False,
            prefix=f"{prefix}.self_attention",
        )
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = KandinskyS2VFeedForward(
            model_dim, ff_dim, prefix=f"{prefix}.feed_forward", conditioning=True
        )

    def forward(self, x: torch.Tensor, time_embed: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        """Every text token takes modulation row 0, the noisy chunk's time."""
        idx = torch.zeros(x.shape[0], dtype=torch.int32, device=x.device)
        self_attn_params, ff_params = torch.chunk(self.text_modulation(time_embed), 2, dim=-1)
        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        out = self.self_attention(_modulate(self.self_attention_norm, x, shift, scale, idx), rotary_emb=rope)
        x = _gated_residual(x, gate, out, idx)
        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        out = self.feed_forward(_modulate(self.feed_forward_norm, x, shift, scale, idx))
        return _gated_residual(x, gate, out, idx)


class KandinskyS2VTransformerAudioEncoderBlock(nn.Module):
    """Plain pre-norm transformer block; the speech tower is not time-modulated."""

    def __init__(self, model_dim: int, ff_dim: int, head_dim: int, prefix: str = ""):
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=True)
        self.self_attention = KandinskyS2VAttention(
            model_dim,
            head_dim,
            role="kandinsky_s2v.audio_self",
            sequence_parallel=False,
            prefix=f"{prefix}.self_attention",
        )
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=True)
        self.feed_forward = KandinskyS2VFeedForward(
            model_dim, ff_dim, prefix=f"{prefix}.feed_forward", conditioning=True
        )

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        """Self-attention and FFN with ungated residuals."""
        x = x + self.self_attention(self.self_attention_norm(x.float()).type_as(x), rotary_emb=rope)
        return x + self.feed_forward(self.feed_forward_norm(x.float()).type_as(x))


class KandinskyS2VTransformerDecoderBlock(nn.Module):
    """Visual block; ``enable_audio`` adds the frame-aligned speech adapter."""

    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        ff_dim: int,
        head_dim: int,
        enable_audio: bool = False,
        prefix: str = "",
    ):
        super().__init__()
        self.visual_modulation = KandinskyS2VModulation(time_dim=time_dim, model_dim=model_dim, num_params=9)
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = KandinskyS2VAttention(
            model_dim,
            head_dim,
            role="kandinsky_s2v.visual_self",
            sequence_parallel=True,
            prefix=f"{prefix}.self_attention",
        )
        self.cross_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.cross_attention = KandinskyS2VAttention(
            model_dim,
            head_dim,
            role="kandinsky_s2v.text_cross",
            sequence_parallel=False,
            prefix=f"{prefix}.cross_attention",
        )
        self.enable_audio = enable_audio
        if enable_audio:
            self.cross_attention_norm_v2a = nn.LayerNorm(model_dim, elementwise_affine=True)
            self.cross_attention_v2a = KandinskyS2VAttention(
                model_dim,
                head_dim,
                role="kandinsky_s2v.audio_cross",
                sequence_parallel=False,
                prefix=f"{prefix}.cross_attention_v2a",
            )
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = KandinskyS2VFeedForward(model_dim, ff_dim, prefix=f"{prefix}.feed_forward")

    def forward(
        self,
        visual_embed: torch.Tensor,
        text_embed: torch.Tensor,
        audio_embed: torch.Tensor,
        time_embed: torch.Tensor,
        rope: torch.Tensor,
        time_embed_idx: torch.Tensor,
        audio_plan: _FrameAlignedPlan,
        attn_metadata: AttentionMetadata | None,
    ) -> torch.Tensor:
        """Self-attention over this rank's visual tokens, cross-attention to the text, the speech
        adapter on the noisy rows in ``audio_plan``, then the FFN; ``time_embed_idx`` picks each
        token's modulation row (0 clean, 1 noisy)."""
        idx = time_embed_idx
        self_attn_params, cross_attn_params, ff_params = torch.chunk(self.visual_modulation(time_embed), 3, dim=-1)

        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        out = self.self_attention(
            _modulate(self.self_attention_norm, visual_embed, shift, scale, idx),
            rotary_emb=rope,
            attn_metadata=attn_metadata,
        )
        visual_embed = _gated_residual(visual_embed, gate, out, idx)

        shift, scale, gate = torch.chunk(cross_attn_params, 3, dim=-1)
        out = self.cross_attention(
            _modulate(self.cross_attention_norm, visual_embed, shift, scale, idx),
            encoder_hidden_states=text_embed,
        )
        visual_embed = _gated_residual(visual_embed, gate, out, idx)

        if self.enable_audio and audio_plan.num_rows > 0:
            start, end = audio_plan.row_start, audio_plan.row_end
            noisy = visual_embed[start:end]
            out = self.cross_attention_v2a.forward_frame_aligned(
                self.cross_attention_norm_v2a(noisy.float()).type_as(noisy), audio_embed, audio_plan
            )
            visual_embed = torch.cat([visual_embed[:start], noisy + out, visual_embed[end:]], dim=0)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        out = self.feed_forward(_modulate(self.feed_forward_norm, visual_embed, shift, scale, idx))
        return _gated_residual(visual_embed, gate, out, idx)


class _SequenceShard(nn.Module):
    """Identity whose outputs the ``_sp_plan`` hooks shard (in) or gather (out)."""

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Returns its inputs unchanged."""
        return tensors[0] if len(tensors) == 1 else tensors


class KandinskyS2VTransformer3DModel(nn.Module):
    """Kandinsky S2V 1.0 transformer.

    The visual stream is one packed sequence ``[memory | ref | visual]``: FramePack
    memory from the previous chunk at 4x / 2x / 1x temporal downsampling (negative
    temporal RoPE positions), the reference frame, and the noisy latent.
    ``memory`` and ``ref`` are clean, so they are modulated with ``t = 0``; the
    modulation holds both rows and an index selects one per token. Speech conditions
    only the noisy tail, frame by frame, through an ungated residual.

    Under Ulysses, the packed visual tokens, their RoPE and their modulation index
    are sharded along the sequence and tail-padded to a multiple of the SP size; the
    padding is masked out of the visual self-attention.

    The checkpoint stores the time embedding and every normalisation in fp32, and the
    AdaLN modulation runs in fp32 (Diffusers' ``_keep_in_fp32_modules``). The loader
    casts each tensor to the dtype of the parameter it fills, so those modules are
    built in fp32.

    The distilled checkpoints widen the output head ``n_grid`` times
    (``out_visual_dim = in_visual_dim * n_grid``); the PiFlow scheduler splits it.
    """

    _repeated_blocks = [
        "KandinskyS2VTransformerTextEncoderBlock",
        "KandinskyS2VTransformerAudioEncoderBlock",
        "KandinskyS2VTransformerDecoderBlock",
    ]
    _layerwise_offload_blocks_attrs = ["visual_transformer_blocks"]
    _sp_plan = {
        "_sp_visual_shard": {
            0: SequenceParallelInput(split_dim=0, expected_dims=2, split_output=True, auto_pad=True),
            1: SequenceParallelInput(split_dim=0, expected_dims=5, split_output=True, auto_pad=True),
            2: SequenceParallelInput(split_dim=0, expected_dims=1, split_output=True, auto_pad=True),
        },
        "_sp_visual_gather": SequenceParallelOutput(gather_dim=0, expected_dims=2),
    }

    def __init__(
        self,
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        in_text_dim: int = 3584,
        in_text_dim2: int = 768,
        in_audio_dim: int = 3584,
        time_dim: int = 512,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        frame_buckets: tuple[int, int, int] = (2, 4, 24),
        enable_framepack: bool = True,
        index_rope_ref_image: int = 40,
        patch_proj1x_coef: tuple[int, int, int] = (1, 1, 1),
        patch_proj2x_coef: tuple[int, int, int] = (2, 2, 2),
        patch_proj4x_coef: tuple[int, int, int] = (4, 4, 4),
        model_dim: int = 1792,
        ff_dim: int = 7168,
        num_text_blocks: int = 2,
        num_audio_blocks: int = 2,
        num_visual_blocks: int = 32,
        axes_dims: tuple[int, int, int] = (16, 24, 24),
        audio_inject_layers: Iterable[int] = (),
        text_rope_max_pos: int = 4096,
    ):
        """Build the transformer from the checkpoint's ``transformer/config.json`` fields.

        Args:
            in_visual_dim: latent channels.
            out_visual_dim: output channels; ``in_visual_dim * n_grid`` in the distilled checkpoints.
            in_text_dim: width of the Thinker hidden states that condition on the prompt.
            in_text_dim2: width of the pooled CLIP text embedding.
            in_audio_dim: width of the Thinker audio-tower features.
            time_dim: width of the time embedding and of the modulation input.
            patch_size: ``(t, h, w)`` patch of the noisy latent and the reference frame; ``t`` must be 1.
            frame_buckets: latent frames of FramePack memory at 1x, 2x and 4x downsampling.
            enable_framepack: use all three memory levels; otherwise only the 1x level.
            index_rope_ref_image: temporal RoPE position of the reference frame.
            patch_proj1x_coef: patch multiplier of the 1x memory level.
            patch_proj2x_coef: patch multiplier of the 2x memory level.
            patch_proj4x_coef: patch multiplier of the 4x memory level.
            model_dim: hidden width; ``model_dim / sum(axes_dims)`` attention heads.
            ff_dim: feed-forward hidden width.
            num_text_blocks: text encoder blocks.
            num_audio_blocks: speech encoder blocks.
            num_visual_blocks: visual (decoder) blocks.
            axes_dims: RoPE dimensions per ``(t, h, w)`` axis; their sum is the head dimension.
            audio_inject_layers: indices of the visual blocks with speech cross-attention.
            text_rope_max_pos: number of precomputed text RoPE positions.

        Raises:
            ValueError: if the temporal patch is not 1, ``model_dim`` is not a multiple of the
                head dimension, or the attention heads or ``ff_dim`` do not divide by the TP size.
        """
        super().__init__()
        patch_size = tuple(patch_size)
        if patch_size[0] != 1:
            raise ValueError(f"the temporal patch size must be 1, got {patch_size[0]}")
        head_dim = sum(axes_dims)
        if model_dim % head_dim != 0:
            raise ValueError(f"model_dim ({model_dim}) must be divisible by head_dim ({head_dim})")
        self.num_heads = model_dim // head_dim
        tp_size = get_tensor_model_parallel_world_size()
        for name, value in (("attention heads", self.num_heads), ("ff_dim", ff_dim)):
            if value % tp_size:
                raise ValueError(f"Kandinsky S2V {name} ({value}) must be divisible by the TP size ({tp_size}).")

        self.in_visual_dim = in_visual_dim
        self.out_visual_dim = out_visual_dim
        self.patch_size = patch_size
        self.frame_buckets = tuple(frame_buckets)
        self.enable_framepack = enable_framepack
        self.index_rope_ref_image = index_rope_ref_image
        self.memory_coefs = (tuple(patch_proj1x_coef), tuple(patch_proj2x_coef), tuple(patch_proj4x_coef))
        self.model_dim = model_dim
        self.text_rope_max_pos = text_rope_max_pos

        self.time_embeddings = KandinskyS2VTimeEmbeddings(model_dim, time_dim)
        self.text_embeddings = KandinskyS2VGeneralEmbeddings(in_text_dim, model_dim)
        self.pooled_text_embeddings = KandinskyS2VGeneralEmbeddings(in_text_dim2, time_dim)
        self.audio_embeddings = KandinskyS2VGeneralEmbeddings(in_audio_dim, model_dim)
        self.visual_embeddings = KandinskyS2VVisualEmbeddings(in_visual_dim, model_dim, patch_size)
        for name, coef in zip(
            ("visual_embeddings_proj1x", "visual_embeddings_proj2x", "visual_embeddings_proj4x"),
            self.memory_coefs,
            strict=True,
        ):
            memory_patch = tuple(p * c for p, c in zip(patch_size, coef, strict=True))
            self.add_module(name, KandinskyS2VVisualEmbeddings(in_visual_dim, model_dim, memory_patch))
        self.mask_embeddings = nn.Embedding(3, model_dim)

        self.text_rope_embeddings = KandinskyS2VRoPE1D(head_dim, max_pos=text_rope_max_pos)
        self.audio_rope_embeddings = KandinskyS2VRoPE1D(head_dim)
        self.visual_rope_embeddings = KandinskyS2VRoPE3D(tuple(axes_dims))

        self.text_transformer_blocks = nn.ModuleList(
            KandinskyS2VTransformerTextEncoderBlock(
                model_dim, time_dim, ff_dim, head_dim, prefix=f"text_transformer_blocks.{i}"
            )
            for i in range(num_text_blocks)
        )
        self.audio_transformer_blocks = nn.ModuleList(
            KandinskyS2VTransformerAudioEncoderBlock(
                model_dim, ff_dim, head_dim, prefix=f"audio_transformer_blocks.{i}"
            )
            for i in range(num_audio_blocks)
        )
        audio_inject_layers = set(audio_inject_layers)
        self.visual_transformer_blocks = nn.ModuleList(
            KandinskyS2VTransformerDecoderBlock(
                model_dim,
                time_dim,
                ff_dim,
                head_dim,
                enable_audio=i in audio_inject_layers,
                prefix=f"visual_transformer_blocks.{i}",
            )
            for i in range(num_visual_blocks)
        )
        self.out_layer = KandinskyS2VOutLayer(model_dim, time_dim, out_visual_dim, patch_size)
        self._sp_visual_shard = _SequenceShard()
        self._sp_visual_gather = _SequenceShard()

        for name, module in self.named_modules():
            if name.rsplit(".", 1)[-1] in _FP32_MODULE_NAMES:
                module.to(torch.float32)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        *,
        audio_hidden_states: torch.Tensor,
        reference_hidden_states: torch.Tensor,
        memory_hidden_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        pooled_projections: torch.Tensor,
        visual_rope_pos: list[torch.Tensor],
        reference_rope_pos: list[torch.Tensor],
        memory_rope_pos: tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        text_rope_pos: torch.Tensor,
        audio_rope_pos: torch.Tensor,
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> torch.Tensor:
        """Denoise one chunk. No batch axis anywhere.

        Args:
            hidden_states: noisy latent, ``(T, H, W, C)``.
            encoder_hidden_states: text embeddings, ``(S_text, in_text_dim)``.
            timestep: current timestep, ``(1,)``.
            audio_hidden_states: speech features of this chunk, ``(S_audio, in_audio_dim)``.
            reference_hidden_states: reference frame latent, ``(1, H, W, C)``.
            memory_hidden_states: FramePack memory at 4x / 2x / 1x, each ``(T_i, H_i, W_i, C)``.
            pooled_projections: pooled CLIP text embedding, ``(1, in_text_dim2)``.
            visual_rope_pos: temporal, height and width positions of the noisy chunk.
            reference_rope_pos: the same for the reference frame (its fixed temporal index).
            memory_rope_pos: the same for each memory buffer, in ``memory_hidden_states`` order.
            text_rope_pos: positions of the text tokens, ``(S_text,)``.
            audio_rope_pos: latent frame index of each speech token, ``(S_audio,)``.
            scale_factor: temporal, height and width RoPE scale of the visual stream.

        Returns:
            the widened prediction, ``(T, H, W, out_visual_dim)``.
        """
        device = hidden_states.device
        pooled = self.pooled_text_embeddings(pooled_projections)
        time_embed = self.time_embeddings(timestep) + pooled
        time_embed_clean = self.time_embeddings(torch.zeros_like(timestep)) + pooled
        time_embed_full = torch.stack((time_embed_clean, time_embed), dim=1).flatten(0, 1)

        text_embed = self.text_embeddings(encoder_hidden_states)
        text_rope = self.text_rope_embeddings(text_rope_pos)
        for block in self.text_transformer_blocks:
            text_embed = block(text_embed, time_embed, text_rope)

        audio_embed = self.audio_embeddings(audio_hidden_states)
        audio_rope = self.audio_rope_embeddings(audio_rope_pos)
        for block in self.audio_transformer_blocks:
            audio_embed = block(audio_embed, audio_rope)

        visual_embed, visual_rope, time_embed_idx, visual_shape, num_clean_tokens = self._embed_visual_sequence(
            hidden_states=hidden_states,
            reference_hidden_states=reference_hidden_states,
            memory_hidden_states=memory_hidden_states,
            visual_rope_pos=visual_rope_pos,
            reference_rope_pos=reference_rope_pos,
            memory_rope_pos=memory_rope_pos,
            scale_factor=scale_factor,
        )
        num_tokens = visual_embed.shape[0]
        visual_embed, visual_rope, time_embed_idx = self._sp_visual_shard(visual_embed, visual_rope, time_embed_idx)
        attn_metadata = self._padding_metadata(device)
        audio_plan = self._audio_plan(
            local_len=visual_embed.shape[0],
            num_tokens=num_tokens,
            num_clean_tokens=num_clean_tokens,
            visual_shape=visual_shape,
            num_audio_tokens=audio_embed.shape[0],
            device=device,
        )
        for block in self.visual_transformer_blocks:
            visual_embed = block(
                visual_embed,
                text_embed,
                audio_embed,
                time_embed_full,
                visual_rope,
                time_embed_idx,
                audio_plan,
                attn_metadata,
            )
        visual_embed = self._sp_visual_gather(visual_embed)

        num_visual_tokens = visual_shape.numel()
        visual_embed = visual_embed[num_tokens - num_visual_tokens : num_tokens].reshape(*visual_shape, self.model_dim)
        return self.out_layer(visual_embed, time_embed)

    def _embed_latent(
        self,
        embeddings: KandinskyS2VVisualEmbeddings,
        latent: torch.Tensor,
        rope_pos: list[torch.Tensor],
        scale_factor: tuple[float, float, float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Size]:
        """Patch-embedded tokens and their RoPE, flattened, and the patch grid."""
        embed = embeddings(latent)
        grid = embed.shape[:-1]
        rope = self.visual_rope_embeddings(grid, rope_pos, scale_factor)
        return embed.flatten(0, 2), rope.flatten(0, 2), grid

    def _embed_visual_sequence(
        self,
        hidden_states: torch.Tensor,
        reference_hidden_states: torch.Tensor,
        memory_hidden_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        visual_rope_pos: list[torch.Tensor],
        reference_rope_pos: list[torch.Tensor],
        memory_rope_pos: tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        scale_factor: tuple[float, float, float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Size, int]:
        """The packed ``[memory | ref | visual]`` tokens, their RoPE, the time-modulation
        index of each (0 clean, 1 noisy), the noisy chunk's patch grid and the number
        of clean tokens."""
        visual_embed, visual_rope, visual_shape = self._embed_latent(
            self.visual_embeddings, hidden_states, visual_rope_pos, scale_factor
        )
        ref_embed, ref_rope, _ = self._embed_latent(
            self.visual_embeddings, reference_hidden_states, reference_rope_pos, scale_factor
        )
        parts = list(
            zip(
                (self.visual_embeddings_proj4x, self.visual_embeddings_proj2x, self.visual_embeddings_proj1x),
                memory_hidden_states,
                memory_rope_pos,
                strict=True,
            )
        )
        if not self.enable_framepack:
            parts = parts[-1:]
        memory = [self._embed_latent(embeddings, latent, pos, scale_factor) for embeddings, latent, pos in parts]
        memory_embed = torch.cat([embed for embed, _, _ in memory], dim=0)
        memory_rope = torch.cat([rope for _, rope, _ in memory], dim=0)

        visual_embed = visual_embed + self.mask_embeddings.weight[0]
        ref_embed = ref_embed + self.mask_embeddings.weight[1]
        memory_embed = memory_embed + self.mask_embeddings.weight[2]

        num_clean_tokens = memory_embed.shape[0] + ref_embed.shape[0]
        device = visual_embed.device
        time_embed_idx = torch.cat(
            [
                torch.zeros(num_clean_tokens, dtype=torch.int32, device=device),
                torch.ones(visual_embed.shape[0], dtype=torch.int32, device=device),
            ]
        )
        return (
            torch.cat([memory_embed, ref_embed, visual_embed], dim=0),
            torch.cat([memory_rope, ref_rope, visual_rope], dim=0),
            time_embed_idx,
            visual_shape,
            num_clean_tokens,
        )

    @staticmethod
    def _padding_metadata(device: torch.device) -> AttentionMetadata | None:
        """Mask the tail padding the SP shard added out of the visual self-attention.

        Ulysses attends over the whole gathered sequence, so the key mask spans
        all of it, padding included."""
        if not is_forward_context_available():
            return None
        ctx = get_forward_context()
        if ctx.sp_original_seq_len is None or ctx.sp_padding_size <= 0:
            return None
        padded_len = ctx.sp_original_seq_len + ctx.sp_padding_size
        mask = (torch.arange(padded_len, device=device) < ctx.sp_original_seq_len).unsqueeze(0)
        return AttentionMetadata(attn_mask=mask)

    @staticmethod
    def _audio_plan(
        *,
        local_len: int,
        num_tokens: int,
        num_clean_tokens: int,
        visual_shape: torch.Size,
        num_audio_tokens: int,
        device: torch.device,
    ) -> _FrameAlignedPlan:
        """The frame-aligned speech plan for this rank's slice of ``local_len`` packed tokens."""
        duration, height, width = visual_shape
        audio_index, audio_mask = audio_group_index(num_audio_tokens, duration, device)
        rank = _sequence_parallel_rank()
        local_start = rank * local_len
        return _FrameAlignedPlan(
            local_start=local_start,
            local_end=min(local_start + local_len, num_tokens),
            num_clean_tokens=num_clean_tokens,
            duration=duration,
            tokens_per_frame=height * width,
            kv_index=audio_index,
            kv_mask=audio_mask,
        )


__all__ = ["KandinskyS2VTransformer3DModel"]
