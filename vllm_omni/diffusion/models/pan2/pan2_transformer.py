# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PAN 2 video generation transformer, ported from diffusers ``PAN2Transformer3DModel``."""

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from cache_dit import ForwardPattern
from diffusers.models.embeddings import TimestepEmbedding, Timesteps, get_1d_rotary_pos_embed
from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.cache.cachedit import CacheDiTAdapterConfig
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.hsdp_utils import is_transformer_block_module
from vllm_omni.diffusion.distributed.parallel_state import get_sequence_parallel_world_size
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelInput, SequenceParallelOutput
from vllm_omni.diffusion.distributed.sp_sharding import sp_shard_with_padding
from vllm_omni.diffusion.forward_context import get_forward_context
from vllm_omni.diffusion.layers.activation import SiluAndMul
from vllm_omni.diffusion.layers.adalayernorm import AdaLayerNormContinuous, AdaLayerNormZero
from vllm_omni.diffusion.layers.fused_qk_norm_rope import (
    _fused_cuda_supported,
    fused_qk_norm_rope,
    fused_qk_norm_rope_min_tokens,
)
from vllm_omni.diffusion.layers.rope import RotaryEmbedding
from vllm_omni.diffusion.models.flux.flux_transformer import FeedForward
from vllm_omni.diffusion.models.minimax_h3.pdd import PDD_STEPS, MiniMaxH3PDDOutput
from vllm_omni.diffusion.models.pan2.vsa2_attention import PAN2_VSA2_LAYOUT, PAN2VSA2Impl, PAN2VSA2Layout

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.models.pan2.fastpan2 import FastPAN2Contract


# Fuse the video Q/K RMSNorm + RoPE only when a call covers at least this many tokens; below it the host launch
# overhead dominates. Override with VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS (0 = always fuse).
_FUSED_MIN_TOKENS = 2048

PAN2_JOINT_ATTENTION_ROLE = "pan2.joint"


class PAN2RotaryPosEmbed(nn.Module):
    """3-axis ``(t, h, w)`` rotary embedding over the video tokens, returned as half-dim cos/sin."""

    def __init__(
        self, patch_size: int, patch_size_t: int, rope_dim: list[int], theta: float = 256.0, temporal_scale: float = 1.0
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.patch_size_t = patch_size_t
        self.rope_dim = rope_dim
        self.theta = theta
        self.temporal_scale = temporal_scale

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, num_frames, height, width = hidden_states.shape
        rope_sizes = [num_frames // self.patch_size_t, height // self.patch_size, width // self.patch_size]

        axes_grids = [torch.arange(0, size, device=hidden_states.device, dtype=torch.float32) for size in rope_sizes]
        grid = torch.stack(torch.meshgrid(*axes_grids, indexing="ij"), dim=0)
        # Only the frame positions are rescaled, to the frame rate the rotary embedding was trained at.
        grid[0] = grid[0] * self.temporal_scale

        freqs = []
        for i in range(3):
            # use_real=False returns the complex half-dim frequencies expected by RotaryEmbedding.
            freqs_cis = get_1d_rotary_pos_embed(self.rope_dim[i], grid[i].reshape(-1), self.theta, use_real=False)
            freqs.append((freqs_cis.real, freqs_cis.imag))

        freqs_cos = torch.cat([f[0] for f in freqs], dim=1).float()
        freqs_sin = torch.cat([f[1] for f in freqs], dim=1).float()
        return freqs_cos, freqs_sin


class PAN2RefinerAttention(nn.Module):
    """Self-attention of the text token refiner. The text is replicated across sequence-parallel ranks."""

    def __init__(self, dim: int, heads: int, dim_head: int, eps: float, prefix: str = "") -> None:
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, heads * dim_head, bias=False)
        self.to_k = nn.Linear(dim, heads * dim_head, bias=False)
        self.to_v = nn.Linear(dim, heads * dim_head, bias=False)
        self.norm_q = RMSNorm(dim_head, eps=eps)
        self.norm_k = RMSNorm(dim_head, eps=eps)
        self.to_out = nn.Linear(heads * dim_head, dim, bias=False)
        self.attn = Attention(
            num_heads=heads,
            head_size=dim_head,
            softmax_scale=1.0 / (dim_head**0.5),
            causal=False,
            num_kv_heads=heads,
            role="pan2.text_refiner",
            role_category="self",
            skip_sequence_parallel=True,
            prefix=prefix,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        query = self.to_q(hidden_states).unflatten(-1, (self.heads, -1))
        key = self.to_k(hidden_states).unflatten(-1, (self.heads, -1))
        value = self.to_v(hidden_states).unflatten(-1, (self.heads, -1))

        query = self.norm_q(query).to(value.dtype)
        key = self.norm_k(key).to(value.dtype)

        hidden_states = self.attn(query, key, value, None)
        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)
        return self.to_out(hidden_states)


class PAN2RefinerMLP(nn.Module):
    """SwiGLU MLP of the token refiner."""

    def __init__(self, dim: int, inner_dim: int) -> None:
        super().__init__()
        # Chunk the fused fc1 output as [gate, up], then compute silu(gate) * up.
        self.fc1 = MergedColumnParallelLinear(dim, [inner_dim, inner_dim], bias=False, gather_output=False)
        self.act_fn = SiluAndMul()
        self.fc2 = RowParallelLinear(inner_dim, dim, bias=False, input_is_parallel=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states, _ = self.fc1(hidden_states)
        hidden_states, _ = self.fc2(self.act_fn(hidden_states))
        return hidden_states


class PAN2TokenRefinerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: float,
        eps: float,
        prefix: str = "",
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim, eps=eps)
        self.attn = PAN2RefinerAttention(
            dim, num_attention_heads, attention_head_dim, eps, prefix=f"{prefix}.attn" if prefix else "attn"
        )
        self.norm2 = RMSNorm(dim, eps=eps)
        self.ff = PAN2RefinerMLP(dim, int(dim * mlp_ratio))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        hidden_states = hidden_states + self.ff(self.norm2(hidden_states))
        return hidden_states


class PAN2Attention(nn.Module):
    """Joint attention over ``[video; text]`` with per-stream, tensor-parallel projections.

    RoPE is applied to the video stream only, before it is joined with the text stream. With ``vsa2`` (a sparse
    FastPAN2 student) the attention is VSA2 on the ``FASTVIDEO_VSA`` backend, gated by a learned ``to_gate_compress``.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        eps: float,
        quant_config: "QuantizationConfig | None" = None,
        prefix: str = "",
        vsa2: bool = False,
    ):
        super().__init__()
        self.head_dim = dim_head

        self.to_qkv = QKVParallelLinear(
            hidden_size=dim,
            head_size=dim_head,
            total_num_heads=heads,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.to_qkv",
        )
        self.norm_q = RMSNorm(dim_head, eps=eps)
        self.norm_k = RMSNorm(dim_head, eps=eps)
        self.to_out = RowParallelLinear(
            heads * dim_head,
            dim,
            bias=True,
            input_is_parallel=True,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_out",
        )

        self.add_kv_proj = QKVParallelLinear(
            hidden_size=dim,
            head_size=dim_head,
            total_num_heads=heads,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.add_kv_proj",
        )
        self.norm_added_q = RMSNorm(dim_head, eps=eps)
        self.norm_added_k = RMSNorm(dim_head, eps=eps)
        self.to_add_out = RowParallelLinear(
            heads * dim_head,
            dim,
            bias=True,
            input_is_parallel=True,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_add_out",
        )

        self.to_gate_compress: ColumnParallelLinear | None = None
        if vsa2:
            self.to_gate_compress = ColumnParallelLinear(
                dim,
                heads * dim_head,
                bias=False,
                gather_output=False,
                return_bias=False,
                prefix=f"{prefix}.to_gate_compress",
            )

        self.rope = RotaryEmbedding(is_neox_style=False)
        self.attn = Attention(
            num_heads=self.to_qkv.num_heads,
            head_size=dim_head,
            softmax_scale=1.0 / (dim_head**0.5),
            causal=False,
            num_kv_heads=self.to_qkv.num_kv_heads,
            role=PAN2_JOINT_ATTENTION_ROLE,
            role_category="self",
            impl_overrides={"FASTVIDEO_VSA": PAN2VSA2Impl} if vsa2 else None,
            prefix=prefix,
        )

    def _project(
        self, projection: QKVParallelLinear, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv, _ = projection(hidden_states.contiguous())
        q_size = projection.num_heads * self.head_dim
        kv_size = projection.num_kv_heads * self.head_dim
        query, key, value = qkv.split([q_size, kv_size, kv_size], dim=-1)
        return (
            query.unflatten(-1, (projection.num_heads, -1)),
            key.unflatten(-1, (projection.num_kv_heads, -1)),
            value.unflatten(-1, (projection.num_kv_heads, -1)),
        )

    def _video_qk_norm_rope(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-head Q/K RMSNorm + RoPE of the video stream, in one kernel when a packed RoPE table is present."""
        cos, sin, rope_table = image_rotary_emb
        head_dim = query.shape[-1]
        if rope_table is not None and _fused_cuda_supported(query, key, head_dim, head_dim, interleaved=True):
            batch_size, seq_len, num_heads, _ = query.shape
            num_kv_heads = key.shape[2]
            rope_table = rope_table.unsqueeze(0).expand(batch_size, -1, -1).reshape(batch_size * seq_len, -1)
            query, key = fused_qk_norm_rope(
                query.reshape(batch_size * seq_len, num_heads, head_dim),
                key.reshape(batch_size * seq_len, num_kv_heads, head_dim),
                self.norm_q.weight,
                self.norm_k.weight,
                rope_table,
                self.norm_q.variance_epsilon,
                interleaved=True,
            )
            return (
                query.view(batch_size, seq_len, num_heads, head_dim),
                key.view(batch_size, seq_len, num_kv_heads, head_dim),
            )

        query = self.norm_q(query).to(query.dtype)
        key = self.norm_k(key).to(key.dtype)
        query = self.rope(query, cos.to(query.dtype), sin.to(query.dtype))
        key = self.rope(key, cos.to(key.dtype), sin.to(key.dtype))
        return query, key

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        hidden_states_mask: torch.Tensor | None = None,
        vsa2_layout: PAN2VSA2Layout | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Joint attention of the video and text streams; ``vsa2_layout`` is required by, and only by, VSA2."""
        vsa2_extra = {}
        if self.to_gate_compress is not None:
            if vsa2_layout is None:
                raise ValueError("A sparse FastPAN2 attention needs its PAN2VSA2Layout")
            gate_compress = self.to_gate_compress(hidden_states).unflatten(-1, (self.to_qkv.num_heads, -1))
            vsa2_extra = {"gate_compress": gate_compress, PAN2_VSA2_LAYOUT: vsa2_layout}

        query, key, value = self._project(self.to_qkv, hidden_states)
        query, key = self._video_qk_norm_rope(query, key, image_rotary_emb)

        encoder_query, encoder_key, encoder_value = self._project(self.add_kv_proj, encoder_hidden_states)
        encoder_query = self.norm_added_q(encoder_query).to(encoder_value.dtype)
        encoder_key = self.norm_added_k(encoder_key).to(encoder_value.dtype)

        if get_forward_context().sp_active:
            # Under Ulysses SP the text tokens are replicated on every rank; they travel as joint tensors so they
            # are head-sliced rather than all-to-all'd with the sharded video tokens.
            attn_metadata = AttentionMetadata(
                joint_query=encoder_query,
                joint_key=encoder_key,
                joint_value=encoder_value,
                joint_strategy="rear",
                extra=vsa2_extra,
            )
            if hidden_states_mask is not None:
                attn_metadata.attn_mask = hidden_states_mask
            hidden_states = self.attn(query, key, value, attn_metadata)
        else:
            query = torch.cat([query, encoder_query], dim=1)
            key = torch.cat([key, encoder_key], dim=1)
            value = torch.cat([value, encoder_value], dim=1)
            hidden_states = self.attn(query, key, value, AttentionMetadata(extra=vsa2_extra) if vsa2_extra else None)

        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)
        hidden_states, encoder_hidden_states = hidden_states.split_with_sizes(
            [hidden_states.shape[1] - encoder_hidden_states.shape[1], encoder_hidden_states.shape[1]], dim=1
        )
        return self.to_out(hidden_states), self.to_add_out(encoder_hidden_states)


class PAN2TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: float,
        context_mlp_ratio: float,
        eps: float = 1e-6,
        quant_config: "QuantizationConfig | None" = None,
        prefix: str = "",
        vsa2: bool = False,
    ):
        super().__init__()
        # The modulation runs in float32 and is not quantized.
        self.norm1 = AdaLayerNormZero(dim, quant_config=None, prefix=f"{prefix}.norm1")
        self.norm1.linear.float()
        self.norm1_context = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.scale_shift_table_context = nn.Parameter(torch.zeros(6 * dim, dtype=torch.float32))

        self.attn = PAN2Attention(
            dim,
            num_attention_heads,
            attention_head_dim,
            eps,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            vsa2=vsa2,
        )

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.ff = FeedForward(dim, inner_dim=int(dim * mlp_ratio), quant_config=quant_config, prefix=f"{prefix}.ff")
        self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.ff_context = FeedForward(
            dim, inner_dim=int(dim * context_mlp_ratio), quant_config=quant_config, prefix=f"{prefix}.ff_context"
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        hidden_states_mask: torch.Tensor | None = None,
        vsa2_layout: PAN2VSA2Layout | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One dual-stream block; ``vsa2_layout`` describes the joint sequence to a VSA2 attention."""
        # The norms, their shift/scale and the gated residuals run in float32, like the modulation.
        norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(hidden_states.float(), emb=temb)
        norm_hidden_states = norm_hidden_states.type_as(hidden_states)
        (
            context_shift_msa,
            context_scale_msa,
            context_gate_msa,
            context_shift_mlp,
            context_scale_mlp,
            context_gate_mlp,
        ) = self.scale_shift_table_context.chunk(6, dim=-1)
        norm_encoder_hidden_states = (
            self.norm1_context(encoder_hidden_states.float()) * (1 + context_scale_msa) + context_shift_msa
        ).type_as(encoder_hidden_states)

        attn_output, context_attn_output = self.attn(
            norm_hidden_states, norm_encoder_hidden_states, image_rotary_emb, hidden_states_mask, vsa2_layout
        )
        hidden_states = (hidden_states.float() + attn_output * gate_msa.unsqueeze(1)).type_as(hidden_states)
        encoder_hidden_states = (encoder_hidden_states.float() + context_attn_output * context_gate_msa).type_as(
            encoder_hidden_states
        )

        norm_hidden_states = (
            self.norm2(hidden_states.float()) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        ).type_as(hidden_states)
        norm_encoder_hidden_states = (
            self.norm2_context(encoder_hidden_states.float()) * (1 + context_scale_mlp) + context_shift_mlp
        ).type_as(encoder_hidden_states)

        ff_output = self.ff(norm_hidden_states)
        context_ff_output = self.ff_context(norm_encoder_hidden_states)
        hidden_states = (hidden_states.float() + ff_output * gate_mlp.unsqueeze(1)).type_as(hidden_states)
        encoder_hidden_states = (encoder_hidden_states.float() + context_ff_output * context_gate_mlp).type_as(
            encoder_hidden_states
        )
        return hidden_states, encoder_hidden_states


class PAN2Transformer3DModel(nn.Module):
    """PAN 2 video generation transformer with tensor-parallel joint-attention blocks.

    The video input stacks the noisy latents, the conditioning latents and a one-channel conditioning mask along
    channels, so the same model serves text-to-video and image-to-video.

    A FastPAN2 student (``pdd_steps`` in its config and a ``fastpan2`` contract from its ``fastvideo_inference.json``)
    widens ``proj_out`` to one head per fine-grid interval, fused per forward by ``pdd_step``, and attends with VSA2.
    """

    # The pipeline switches has_separate_cfg off when CFG parallelism runs one CFG branch per rank.
    _cache_dit_adapter_config = CacheDiTAdapterConfig(
        block_forward_patterns={"transformer_blocks": ForwardPattern.Pattern_0},
        has_separate_cfg=True,
    )
    _repeated_blocks = ["PAN2TransformerBlock"]
    _layerwise_offload_blocks_attrs = ["transformer_blocks"]
    packed_modules_mapping = {
        "to_qkv": ["to_q", "to_k", "to_v"],
        "add_kv_proj": ["add_q_proj", "add_k_proj", "add_v_proj"],
    }
    _hsdp_shard_conditions = [is_transformer_block_module]
    # Keep the float32 modulation in float32 under HSDP instead of all-gathering it in the bf16 param dtype.
    _hsdp_preserve_parameter_dtypes = True
    _sp_plan = {
        "rope": {
            0: SequenceParallelInput(split_dim=0, expected_dims=2, split_output=True, auto_pad=True),
            1: SequenceParallelInput(split_dim=0, expected_dims=2, split_output=True, auto_pad=True),
        },
        "proj_out": SequenceParallelOutput(gather_dim=1, expected_dims=3),
    }

    def __init__(
        self,
        od_config: OmniDiffusionConfig,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        in_channels: int = 97,
        out_channels: int = 48,
        num_attention_heads: int = 32,
        attention_head_dim: int = 128,
        num_layers: int = 44,
        num_refiner_layers: int = 4,
        mlp_ratio: float = 8.0,
        context_mlp_ratio: float = 4.0,
        refiner_mlp_ratio: float = 4.0,
        text_embed_dim: int = 4096,
        rope_axes_dim: tuple[int, int, int] = (16, 56, 56),
        rope_theta: float = 256.0,
        rope_temporal_scale: float = 16 / 24,
        quant_config: "QuantizationConfig | None" = None,
        pdd_steps: int | None = None,
        fastpan2: "FastPAN2Contract | None" = None,
    ):
        super().__init__()
        if (pdd_steps is None) != (fastpan2 is None):
            raise ValueError("A PAN 2 PDD transformer (pdd_steps) and a FastPAN2 contract go together")
        if pdd_steps is not None and pdd_steps != PDD_STEPS:
            raise ValueError(f"FastPAN2 supports pdd_steps={PDD_STEPS}, got {pdd_steps!r}")
        self.pdd_steps = pdd_steps
        self.fastpan2 = fastpan2
        self.patch_size = tuple(patch_size)
        inner_dim = num_attention_heads * attention_head_dim

        self.x_embedder = nn.Conv3d(in_channels, inner_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.rope = PAN2RotaryPosEmbed(
            self.patch_size[1], self.patch_size[0], list(rope_axes_dim), rope_theta, rope_temporal_scale
        )

        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=inner_dim).float()

        self.context_embedder = nn.Sequential(RMSNorm(text_embed_dim, eps=1e-5), nn.Linear(text_embed_dim, inner_dim))
        self.context_refiner = nn.ModuleList(
            [
                PAN2TokenRefinerBlock(
                    inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    refiner_mlp_ratio,
                    eps=1e-5,
                    prefix=f"context_refiner.{i}",
                )
                for i in range(num_refiner_layers)
            ]
        )
        self.context_type_embedding = nn.Parameter(torch.zeros(inner_dim))

        self.transformer_blocks = nn.ModuleList(
            [
                PAN2TransformerBlock(
                    inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    mlp_ratio,
                    context_mlp_ratio,
                    quant_config=quant_config,
                    prefix=f"transformer_blocks.{i}",
                    vsa2=fastpan2 is not None,
                )
                for i in range(num_layers)
            ]
        )

        self.norm_out = AdaLayerNormContinuous(inner_dim, inner_dim, elementwise_affine=False, eps=1e-6)
        self.norm_out.linear.float()
        patch_out_channels = self.patch_size[0] * self.patch_size[1] * self.patch_size[2] * out_channels
        self.proj_out: nn.Linear | MiniMaxH3PDDOutput
        if fastpan2 is None:
            self.proj_out = nn.Linear(inner_dim, patch_out_channels)
        else:
            self.proj_out = MiniMaxH3PDDOutput(
                inner_dim, patch_out_channels, shift=fastpan2.shift, params_dtype=getattr(od_config, "dtype", None)
            )

    @staticmethod
    def _sp_padding_mask(batch_size: int, device: torch.device) -> torch.Tensor | None:
        """Mask for the video padding sequence parallelism adds.

        Always built, regardless of ``mask_sp_padding``: unmasked padding tokens would join every joint attention
        and drift from the single-GPU output (e.g. 704x1248 at ``--usp 4`` always pads 2 tokens).
        """
        ctx = get_forward_context()
        if ctx.sp_original_seq_len is None or ctx.sp_padding_size == 0:
            return None
        hidden_states_mask = torch.ones(
            batch_size, ctx.sp_original_seq_len + ctx.sp_padding_size, dtype=torch.bool, device=device
        )
        hidden_states_mask[:, ctx.sp_original_seq_len :] = False
        return hidden_states_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        pdd_step: int | None = None,
        pdd_partition: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Predict the velocity of one step; a FastPAN2 student fuses the heads of block ``pdd_step`` of
        ``pdd_partition`` (default: the trained partition)."""
        if (pdd_step is None) != (self.pdd_steps is None):
            raise ValueError("pdd_step is required by, and only by, a FastPAN2 PDD transformer")
        batch_size, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        image_rotary_emb = self.rope(hidden_states)

        hidden_states = self.x_embedder(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2).contiguous()

        hidden_states_mask = None
        if get_sequence_parallel_world_size() > 1:
            hidden_states, pad_size = sp_shard_with_padding(hidden_states, dim=1)
            if pad_size > 0:
                ctx = get_forward_context()
                if ctx.sp_original_seq_len is None:
                    ctx.sp_padding_size = pad_size
                    ctx.sp_original_seq_len = hidden_states.shape[1] * get_sequence_parallel_world_size() - pad_size
                hidden_states_mask = self._sp_padding_mask(batch_size, hidden_states.device)

        # The fused video Q/K norm + RoPE reads cos | sin packed into one table; build it once for all blocks.
        cos, sin = image_rotary_emb
        rope_table = None
        if batch_size * cos.shape[0] >= fused_qk_norm_rope_min_tokens(_FUSED_MIN_TOKENS):
            rope_table = torch.cat((cos, sin), dim=-1)
        image_rotary_emb = (cos, sin, rope_table)

        timesteps_proj = self.time_proj(timestep).to(self.time_embedder.linear_1.weight.dtype)
        temb = self.time_embedder(timesteps_proj)

        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        for block in self.context_refiner:
            encoder_hidden_states = block(encoder_hidden_states)
        encoder_hidden_states = encoder_hidden_states + self.context_type_embedding

        vsa2_layout = None
        if self.fastpan2 is not None:
            vsa2_layout = PAN2VSA2Layout(
                video_grid=(post_patch_num_frames, post_patch_height, post_patch_width),
                text_len=encoder_hidden_states.shape[1],
                sparsity=self.fastpan2.sparsity,
                first_time_tile=self.fastpan2.first_time_tile,
            )

        for block in self.transformer_blocks:
            hidden_states, encoder_hidden_states = block(
                hidden_states, encoder_hidden_states, temb, image_rotary_emb, hidden_states_mask, vsa2_layout
            )

        hidden_states = self.norm_out(hidden_states.type_as(temb), temb).type_as(hidden_states)
        if pdd_step is None:
            hidden_states = self.proj_out(hidden_states)
        else:
            hidden_states = self.proj_out(hidden_states, pdd_step, pdd_partition)

        hidden_states = hidden_states.reshape(
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width, -1, p_t, p_h, p_w
        )
        hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7)
        return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".to_qkv", ".to_q", "q"),
            (".to_qkv", ".to_k", "k"),
            (".to_qkv", ".to_v", "v"),
            (".add_kv_proj", ".add_q_proj", "q"),
            (".add_kv_proj", ".add_k_proj", "k"),
            (".add_kv_proj", ".add_v_proj", "v"),
        ]
        params_dict = dict(self.named_parameters())

        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            # The checkpoint keeps the diffusers ``to_out.0`` name of the attention output projections.
            name = name.replace(".to_out.0.", ".to_out.")
            if name.startswith("context_refiner."):
                # The checkpoint keeps the diffusers FeedForward names for the refiner MLP.
                name = name.replace(".ff.net.0.proj.", ".ff.fc1.").replace(".ff.net.2.", ".ff.fc2.")
                if name.endswith(".ff.fc1.weight"):
                    # diffusers' SwiGLU stores ``[value; gate]``; SiluAndMul reads ``[gate; value]``. Loading each
                    # half as its own shard also keeps the gate and value of a tensor-parallel rank together.
                    param = params_dict[name]
                    value, gate = loaded_weight.chunk(2, dim=0)
                    param.weight_loader(param, gate, 0)
                    param.weight_loader(param, value, 1)
                    loaded_params.add(name)
                    continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                fused_name = name.replace(weight_name, param_name)
                # The token refiner keeps separate, non-parallel q/k/v projections.
                if fused_name not in params_dict:
                    continue
                param = params_dict[fused_name]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(fused_name)
                break
            else:
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)
        return loaded_params
