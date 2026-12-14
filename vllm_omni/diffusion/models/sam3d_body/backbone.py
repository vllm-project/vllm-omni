# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The SAM 3D Body image encoder: a DINOv3 ViT built from Transformers' Apache-2.0 implementation.

The reference implementation fetches the DINOv3 architecture from
``facebookresearch/dinov3`` with ``torch.hub`` (code under the DINOv3 License).
This module builds the same network from ``transformers.DINOv3ViTModel`` and
maps the checkpoint's ``backbone.encoder.*`` tensors onto it. Two details of
the released checkpoint differ from a stock Transformers model, and both are
reproduced here so the features match the reference bit for bit in bfloat16:

* The checkpoint stores the RoPE periods rounded to bfloat16. The reference
  divides float32 patch coordinates by those stored periods;
  Transformers recomputes exact periods. ``CheckpointRopePositionEmbedding``
  uses the stored ones.
* The reference rotates queries and keys in float32 and casts them back, also
  when the weights are bfloat16. ``Float32RopeAttention`` does the same.

The fused ``qkv`` projection is split into Transformers' three projections.
Its bias is stored together with a mask that zeroes the key bias; the reference
adds ``bias * bias_mask`` on every forward, so the masked bias is what gets
loaded, into a model built with a key bias slot.

``build_backbone`` builds the network, ``backbone_features`` runs it and
``convert_backbone_state_dict`` maps checkpoint names.
``BACKBONE_TENSORS_NOT_IN_CHECKPOINT`` lists the Transformers parameters the
checkpoint does not carry: the mask token, which is only used for masked
pre-training and which the reference leaves at its zero initialization too.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn
from transformers import DINOv3ViTConfig, DINOv3ViTModel
from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTAttention, apply_rotary_pos_emb

NUM_REGISTER_TOKENS = 4
BACKBONE_TENSORS_NOT_IN_CHECKPOINT = ("embeddings.mask_token",)

_DIRECT_NAMES = {
    "cls_token": "embeddings.cls_token",
    "storage_tokens": "embeddings.register_tokens",
    "patch_embed.proj.weight": "embeddings.patch_embeddings.weight",
    "patch_embed.proj.bias": "embeddings.patch_embeddings.bias",
    "rope_embed.periods": "rope_embeddings.periods",
    "norm.weight": "norm.weight",
    "norm.bias": "norm.bias",
}
_BLOCK_NAMES = {
    "norm1.weight": "norm1.weight",
    "norm1.bias": "norm1.bias",
    "norm2.weight": "norm2.weight",
    "norm2.bias": "norm2.bias",
    "attn.proj.weight": "attention.o_proj.weight",
    "attn.proj.bias": "attention.o_proj.bias",
    "ls1.gamma": "layer_scale1.lambda1",
    "ls2.gamma": "layer_scale2.lambda1",
    "mlp.w1.weight": "mlp.gate_proj.weight",
    "mlp.w1.bias": "mlp.gate_proj.bias",
    "mlp.w2.weight": "mlp.up_proj.weight",
    "mlp.w2.bias": "mlp.up_proj.bias",
    "mlp.w3.weight": "mlp.down_proj.weight",
    "mlp.w3.bias": "mlp.down_proj.bias",
}
_QKV = ("q_proj", "k_proj", "v_proj")


class CheckpointRopePositionEmbedding(nn.Module):
    """Axial RoPE angles for the patch grid, from the periods stored in the checkpoint.

    Patch centers are normalized to [-1, 1] and ordered row-major as (y, x).
    """

    def __init__(self, config: DINOv3ViTConfig):
        """Create the ``[head_dim / 4]`` periods buffer, to be loaded from the checkpoint."""
        super().__init__()
        self.patch_size = config.patch_size
        head_dim = config.hidden_size // config.num_attention_heads
        self.register_buffer("periods", torch.ones(head_dim // 4))

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the rotation angles of the patch grid of ``pixel_values``.

        Args:
            pixel_values: ``[B, 3, H, W]`` images; only the size is used.

        Returns:
            Float32 ``(cos, sin)``, each ``[patches, head_dim]``, whatever the
            weight precision is.
        """
        height, width = pixel_values.shape[-2] // self.patch_size, pixel_values.shape[-1] // self.patch_size
        device = pixel_values.device
        coords_h = torch.arange(0.5, height, dtype=torch.float32, device=device) / height
        coords_w = torch.arange(0.5, width, dtype=torch.float32, device=device) / width
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1).flatten(0, 1)
        coords = 2.0 * coords - 1.0
        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]
        angles = angles.flatten(1, 2).tile(2)
        return torch.cos(angles), torch.sin(angles)


class Float32RopeAttention(DINOv3ViTAttention):
    """Transformers' DINOv3 self-attention with the rotation of queries and keys done in float32."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, None]:
        """Attend over the tokens.

        Args:
            hidden_states: ``[B, N, hidden_size]`` tokens.
            attention_mask: Optional attention mask, as in the parent class.
            position_embeddings: ``(cos, sin)`` from the RoPE module; they
                apply to the patch tokens, the last ``cos.shape[0]`` tokens.
            **kwargs: Accepted for the layer's call signature and ignored.

        Returns:
            ``(output, None)``: ``[B, N, hidden_size]`` tokens and no attention
            weights.

        Raises:
            ValueError: ``position_embeddings`` is missing.
        """
        if position_embeddings is None:
            raise ValueError("Float32RopeAttention needs the RoPE (cos, sin) position embeddings")
        batch, tokens, _ = hidden_states.shape

        def heads(states: torch.Tensor) -> torch.Tensor:
            """Reshape ``[B, N, hidden_size]`` to ``[B, heads, N, head_dim]``."""
            return states.view(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)

        query = heads(self.q_proj(hidden_states))
        key = heads(self.k_proj(hidden_states))
        value = heads(self.v_proj(hidden_states))
        cos, sin = position_embeddings
        rotated_query, rotated_key = apply_rotary_pos_emb(query.to(cos.dtype), key.to(cos.dtype), cos, sin)
        output = F.scaled_dot_product_attention(
            rotated_query.to(query.dtype), rotated_key.to(key.dtype), value, attn_mask=attention_mask
        )
        return self.o_proj(output.transpose(1, 2).reshape(batch, tokens, -1)), None


def build_backbone(
    *,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    mlp_dim: int,
    patch_size: int,
    image_size: int,
) -> DINOv3ViTModel:
    """Build a randomly initialized DINOv3 ViT in the layout of the SAM 3D Body backbone.

    The model has gated (SwiGLU) MLPs, four register tokens, a key bias slot,
    ``CheckpointRopePositionEmbedding`` and ``Float32RopeAttention``.

    Args:
        hidden_size: Token width.
        num_layers: Number of transformer layers.
        num_heads: Attention heads per layer.
        mlp_dim: Hidden width of the MLPs.
        patch_size: Patch side in pixels.
        image_size: Nominal input side in pixels.

    Returns:
        The model, in training-free default state (``drop_path_rate`` 0).
    """
    config = DINOv3ViTConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        intermediate_size=mlp_dim,
        use_gated_mlp=True,
        hidden_act="silu",
        num_register_tokens=NUM_REGISTER_TOKENS,
        patch_size=patch_size,
        image_size=image_size,
        layerscale_value=1.0,
        drop_path_rate=0.0,
        key_bias=True,
    )
    model = DINOv3ViTModel(config)
    model.rope_embeddings = CheckpointRopePositionEmbedding(config)
    for layer in model.model.layer:
        layer.attention = Float32RopeAttention(config)
    return model


def backbone_features(backbone: DINOv3ViTModel, pixel_values: torch.Tensor) -> torch.Tensor:
    """Run the backbone and return its patch features.

    Args:
        backbone: A model from ``build_backbone``.
        pixel_values: ``[B, 3, H, W]`` normalized images in the backbone's dtype.

    Returns:
        ``[B, C, H / patch, W / patch]`` features after the final norm, without
        the class and register tokens, in the backbone's precision.
    """
    tokens = backbone(pixel_values=pixel_values).last_hidden_state[:, 1 + NUM_REGISTER_TOKENS :]
    patch = backbone.config.patch_size
    height, width = pixel_values.shape[-2] // patch, pixel_values.shape[-1] // patch
    return tokens.reshape(tokens.shape[0], height, width, -1).permute(0, 3, 1, 2)


def convert_backbone_state_dict(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map the checkpoint's backbone tensors to ``DINOv3ViTModel`` names.

    Args:
        state: The ``backbone.encoder.*`` tensors of the checkpoint with that
            prefix removed. The fused ``qkv`` bias and its mask must both be
            present, which is why the backbone is converted as a whole.

    Returns:
        Tensors keyed by ``DINOv3ViTModel`` state dict names. The fused ``qkv``
        weight and masked bias are split into the query, key and value
        projections.

    Raises:
        ValueError: A name is unknown, or a ``qkv`` bias or bias mask comes
            without its counterpart.
    """
    converted: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        if name in _DIRECT_NAMES:
            converted[_DIRECT_NAMES[name]] = tensor
            continue
        index, _, leaf = name.removeprefix("blocks.").partition(".")
        if not name.startswith("blocks.") or not index.isdigit():
            raise ValueError(f"Unexpected SAM 3D Body backbone weight {name!r}")
        layer = f"model.layer.{index}."
        if leaf in _BLOCK_NAMES:
            converted[layer + _BLOCK_NAMES[leaf]] = tensor
        elif leaf == "attn.qkv.weight":
            for projection, part in zip(_QKV, tensor.chunk(3, dim=0)):
                converted[f"{layer}attention.{projection}.weight"] = part
        elif leaf == "attn.qkv.bias":
            mask = state.get(f"blocks.{index}.attn.qkv.bias_mask")
            if mask is None:
                raise ValueError(f"SAM 3D Body backbone weight {name!r} has no bias_mask")
            for projection, part in zip(_QKV, (tensor * mask.to(tensor.dtype)).chunk(3, dim=0)):
                converted[f"{layer}attention.{projection}.bias"] = part
        elif leaf == "attn.qkv.bias_mask":
            if f"blocks.{index}.attn.qkv.bias" not in state:
                raise ValueError(f"SAM 3D Body backbone weight {name!r} has no bias to mask")
        else:
            raise ValueError(f"Unexpected SAM 3D Body backbone weight {name!r}")
    return converted
