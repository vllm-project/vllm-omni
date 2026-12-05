# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native Kandinsky ImageSR 2.0 transformer built from Kandinsky 6 layers.

The published checkpoint is a Kandinsky 5 visual DiT whose zero-text conditioning is baked into per-timestep
tables: ``time_embed_table`` replaces the time embedding, each block's ``xattn_bias_table`` replaces its
cross-attention output and ``visual_modulation_table`` (or, in the first revision, a ``visual_modulation`` layer)
gives the AdaLN parameters. Each block follows ``KandinskyImageSRBakedBlock`` of the reference package operation by
operation; q/k RMSNorm runs in float32 as the reference does.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_omni.diffusion.models.kandinsky6.kandinsky6_transformer import (
    Kandinsky6Attention,
    Kandinsky6FeedForward,
    Kandinsky6Modulation,
    Kandinsky6OutLayer,
    Kandinsky6VisualEmbeddings,
    RoPE3D,
    apply_gate_sum,
    apply_scale_shift_norm,
)

TRANSFORMER_CLASS_NAME = "KandinskyImageSRBakedTransformer3DModel"
ATTENTION_ROLE = "kandinsky_image_sr.visual_self"


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


class Fp32RMSNorm(nn.RMSNorm):
    """RMSNorm evaluated in float32 and cast back to the input dtype (the reference's ``query_norm(q.float())``)."""

    def forward(self, x: Tensor) -> Tensor:
        weight = None if self.weight is None else self.weight.float()
        return F.rms_norm(x.float(), self.normalized_shape, weight, self.eps).to(x.dtype)


class KandinskyImageSRBlock(nn.Module):
    """Visual self-attention and FFN block with baked zero-text cross-attention and modulation."""

    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        ff_dim: int,
        head_dim: int,
        num_timesteps: int,
        baked_visual_modulation: bool,
        *,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if baked_visual_modulation:
            self.visual_modulation = None
            table = torch.zeros(num_timesteps, 6 * model_dim, dtype=torch.get_default_dtype())
            self.register_buffer("visual_modulation_table", table)
        else:
            self.visual_modulation = Kandinsky6Modulation(
                time_dim, model_dim, 9, quant_config=quant_config, prefix=_join(prefix, "visual_modulation")
            )
            self.register_buffer("visual_modulation_table", None)
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = Kandinsky6Attention(
            model_dim,
            head_dim,
            visual=True,
            role=ATTENTION_ROLE,
            role_category="self",
            quant_config=quant_config,
            prefix=_join(prefix, "self_attention"),
        )
        self.self_attention.query_norm = Fp32RMSNorm(head_dim)
        self.self_attention.key_norm = Fp32RMSNorm(head_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = Kandinsky6FeedForward(
            model_dim, ff_dim, quant_config=quant_config, prefix=_join(prefix, "feed_forward")
        )
        self.register_buffer("xattn_bias_table", torch.zeros(num_timesteps, model_dim, dtype=torch.float32))

    def forward(self, x: Tensor, time_embed: Tensor, rope: Tensor, timestep_index: Tensor) -> Tensor:
        """Run one block on ``x`` of shape ``(B, N, D)`` for the baked timestep ``timestep_index`` of shape (1,)."""
        if self.visual_modulation_table is not None:
            modulation = self.visual_modulation_table.index_select(0, timestep_index)
            attention_params, feed_forward_params = modulation.chunk(2, dim=-1)
        else:
            attention_params, _, feed_forward_params = self.visual_modulation(time_embed).chunk(3, dim=-1)
        shift, scale, gate = attention_params.chunk(3, dim=-1)
        attention_in = apply_scale_shift_norm(self.self_attention_norm, x, scale, shift)
        x = apply_gate_sum(x, self.self_attention(attention_in, rotary_emb=rope), gate)
        x = (x.float() + self.xattn_bias_table.index_select(0, timestep_index)).to(x.dtype)
        shift, scale, gate = feed_forward_params.chunk(3, dim=-1)
        feed_forward_in = apply_scale_shift_norm(self.feed_forward_norm, x, scale, shift)
        return apply_gate_sum(x, self.feed_forward(feed_forward_in), gate)


class KandinskyImageSRTransformer3DModel(nn.Module):
    """Kandinsky ImageSR DiT for one-step flow super-resolution of fixed-size latent tiles.

    ``forward`` takes latents ``(B, h, w, C)`` with ``h == w == baked_latent_size`` and returns the flow velocity in
    the same layout; every tile in the batch uses the same baked timestep. The RoPE frequency tables are built on the
    CPU, as the reference builds them, and then moved to the model device: ``torch.exp`` on CUDA differs from the CPU
    result in the last bits, and over 50 blocks that grows into a visible difference on real tiles.
    """

    _repeated_blocks = ["KandinskyImageSRBlock"]

    def __init__(
        self,
        *,
        baked_timesteps: Sequence[float],
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        time_dim: int = 512,
        patch_size: Sequence[int] = (1, 2, 2),
        model_dim: int = 2560,
        ff_dim: int = 10240,
        num_visual_blocks: int = 50,
        axes_dims: Sequence[int] = (32, 48, 48),
        baked_latent_size: int = 128,
        baked_visual_modulation: bool = True,
        scale_factor: Sequence[float] = (1.0, 1.0, 1.0),
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        timesteps = tuple(float(value) for value in baked_timesteps)
        if not timesteps:
            raise ValueError("baked_timesteps must not be empty")
        head_dim = sum(axes_dims)
        if model_dim % head_dim:
            raise ValueError(f"model_dim {model_dim} must be a multiple of sum(axes_dims) = {head_dim}")
        if int(patch_size[0]) != 1:
            raise ValueError(f"tiles are single frames; patch_size must start with 1, got {tuple(patch_size)}")
        self.baked_timesteps = timesteps
        self.baked_latent_size = int(baked_latent_size)
        self.scale_factor = tuple(float(value) for value in scale_factor)
        patch = tuple(int(value) for value in patch_size)
        self.visual_embeddings = Kandinsky6VisualEmbeddings(
            in_visual_dim, model_dim, patch, quant_config=quant_config, prefix=_join(prefix, "visual_embeddings")
        )
        with torch.device("cpu"):
            rope = RoPE3D(tuple(int(value) for value in axes_dims))
        self.visual_rope_embeddings = rope.to(torch.get_default_device())
        self.visual_transformer_blocks = nn.ModuleList(
            [
                KandinskyImageSRBlock(
                    model_dim,
                    time_dim,
                    ff_dim,
                    head_dim,
                    len(timesteps),
                    baked_visual_modulation,
                    quant_config=quant_config,
                    prefix=_join(prefix, f"visual_transformer_blocks.{index}"),
                )
                for index in range(num_visual_blocks)
            ]
        )
        self.out_layer = Kandinsky6OutLayer(
            model_dim, time_dim, out_visual_dim, patch, quant_config=quant_config, prefix=_join(prefix, "out_layer")
        )
        self.register_buffer("time_embed_table", torch.zeros(len(timesteps), time_dim, dtype=torch.float32))

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        scale_factor: Sequence[float] = (1.0, 1.0, 1.0),
        quant_config: QuantizationConfig | None = None,
    ) -> "KandinskyImageSRTransformer3DModel":
        """Build the model from ``transformer/config.json``; other transformer classes and options are rejected."""
        class_name = config.get("_class_name")
        if class_name != TRANSFORMER_CLASS_NAME:
            raise ValueError(f"Kandinsky ImageSR needs a {TRANSFORMER_CLASS_NAME} transformer, got {class_name!r}")
        if config.get("visual_cond", False):
            raise ValueError("visual_cond=True is not supported by the baked ImageSR transformer")
        if config.get("attention_type", "regular") != "regular":
            raise ValueError(f"only regular attention is supported, got {config.get('attention_type')!r}")
        return cls(
            baked_timesteps=config.get("baked_timesteps") or (),
            in_visual_dim=config.get("in_visual_dim", 16),
            out_visual_dim=config.get("out_visual_dim", 16),
            time_dim=config.get("time_dim", 512),
            patch_size=config.get("patch_size", (1, 2, 2)),
            model_dim=config.get("model_dim", 2560),
            ff_dim=config.get("ff_dim", 10240),
            num_visual_blocks=config.get("num_visual_blocks", 50),
            axes_dims=config.get("axes_dims", (32, 48, 48)),
            baked_latent_size=config.get("baked_latent_size", 128),
            baked_visual_modulation=bool(config.get("baked_visual_modulation", False)),
            scale_factor=scale_factor,
            quant_config=quant_config,
        )

    def forward(self, latents: Tensor, timestep_index: Tensor) -> Tensor:
        """Predict the velocity for latents ``(B, h, w, C)`` at the baked timestep ``timestep_index`` (shape (1,))."""
        batch, height, width, _ = latents.shape
        size = self.baked_latent_size
        if (height, width) != (size, size):
            raise ValueError(f"the baked transformer expects {size}x{size} latents, got {height}x{width}")
        time_embed = self.time_embed_table.index_select(0, timestep_index)
        x = self.visual_embeddings(latents)
        _, grid_height, grid_width, model_dim = x.shape
        device = x.device
        positions = [
            torch.arange(1, device=device),
            torch.arange(grid_height, device=device),
            torch.arange(grid_width, device=device),
        ]
        rope = self.visual_rope_embeddings((1, grid_height, grid_width), positions, self.scale_factor).flatten(0, 2)
        x = x.flatten(1, 2)
        for block in self.visual_transformer_blocks:
            x = block(x, time_embed, rope, timestep_index)
        return self.out_layer(x.reshape(batch, grid_height, grid_width, model_dim), time_embed)
