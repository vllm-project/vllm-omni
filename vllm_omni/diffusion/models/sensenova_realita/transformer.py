# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The MiniMax-H3 DiT with ``transformer_realita`` weights, run over the Realita streaming K/V cache.

Every forward embeds one cache entry (a condition, a motion prompt or a chunk), stores its un-rotated K/V
in the cache and attends to the cache prefix followed by itself, with RoPE applied at the plan's positions.
"""

from copy import copy

import torch
import torch.nn.functional as F
from torch import nn

from vllm_omni.diffusion.data import AttentionConfig
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MINIMAX_H3_ADALN_MODALITY_NUM
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
from vllm_omni.diffusion.models.physis.h3.transformer import _reference_mlp, _reference_norm

from .kv_cache import KVCache

DIT_ATTENTION_ROLE = "minimax_h3.dit"


def reject_attention_overrides(attention: AttentionConfig) -> None:
    """Fail on an explicit DiT attention selection other than SDPA.

    The DiT blocks attend over the streaming K/V cache prefix with SDPA, so any other backend selected for
    them would be ignored during generation.
    """
    if attention.strategy is not None:
        raise ValueError("SenseNova-Realita does not support attention strategies")
    spec, source = attention.resolve_with_source(DIT_ATTENTION_ROLE, "self")
    backend = getattr(spec, "backend", None)
    if backend is not None and backend.upper() != "SDPA":
        raise ValueError(
            "SenseNova-Realita runs its DiT attention with SDPA over the streaming K/V cache; "
            f"{source} selects {backend}"
        )


class RealitaTransformer(nn.Module):
    def __init__(self, od_config, transformer_config):
        super().__init__()
        reject_attention_overrides(od_config.diffusion_attention_config)
        local_config = copy(od_config)
        local_config.tf_model_config = transformer_config
        self.backbone = MiniMaxH3DiTModel(local_config, diffusers_weights=True)
        self.hidden_size = int(transformer_config["hidden_size"])

    @property
    def num_blocks(self) -> int:
        return len(self.backbone.blocks)

    def load_weights(self, weights):
        loaded = self.backbone.load_weights(weights)
        missing = set(dict(self.backbone.named_parameters())) - set(loaded)
        if missing:
            raise ValueError(f"Realita checkpoint did not initialize: {sorted(missing)}")
        self.backbone.post_load_weights()
        return loaded

    def _time_embedding(self, timestep):
        """Embed time in BF16 as the released model does; the native embedder computes it in FP32."""
        embedder = self.backbone.time_embedder
        device = timestep.device
        half = embedder.frequency_embedding_size // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(10000.0)) * torch.arange(half, dtype=torch.float32, device=device) / half
        )
        args = timestep.float()[:, None] * freqs[None]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(torch.bfloat16)
        proj_in, proj_out = embedder.proj_in, embedder.proj_out
        hidden = F.silu(F.linear(t_freq, proj_in.weight.to(torch.bfloat16), proj_in.bias.to(torch.bfloat16)))
        return F.linear(hidden, proj_out.weight.to(torch.bfloat16), proj_out.bias.to(torch.bfloat16))

    def _refine_text(self, text):
        model = self.backbone
        text, _ = model.condition_proj(text.to(torch.bfloat16))
        n = text.shape[0]
        lengths = torch.tensor([0, n], device=text.device, dtype=torch.int32)
        for block in model.token_refiner.blocks:
            text = text + block.attn(
                _reference_norm(text, block.norm1), rope_table=None, cu_seqlens=lengths, max_seqlen=n
            )
            text = text + _reference_mlp(_reference_norm(text, block.norm2), block.mlp)
        return _reference_norm(text, model.token_refiner.final_norm)

    @staticmethod
    def _project(layer, rows):
        value, _ = layer(rows.float())
        return value.to(torch.bfloat16)

    def forward(
        self,
        *,
        video: torch.Tensor | None,
        audio: torch.Tensor | None,
        text: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        prefix_position_ids: torch.Tensor,
        kv_cache: KVCache,
        predict: bool,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Returns the video and audio velocities of a chunk when ``predict``; a prefill only fills the cache."""
        model = self.backbone
        device = position_ids.device
        rows = torch.zeros(position_ids.shape[0], self.hidden_size, device=device, dtype=torch.bfloat16)
        if text_indices.numel():
            rows.index_copy_(0, text_indices, self._refine_text(text[0]))
        if video_indices.numel():
            rows.index_copy_(0, video_indices, self._project(model.video_patch_proj, video[0]))
        if audio_indices.numel():
            rows.index_copy_(0, audio_indices, self._project(model.audio_patch_proj, audio[0]))
        key_positions = torch.cat((prefix_position_ids.to(device), position_ids), dim=0)
        rope_own = model.rope(position_ids.to(torch.float64)[None])
        rope_key = model.rope(key_positions.to(torch.float64)[None])
        temb = self._time_embedding(timestep)
        tags = timestep_indices * MINIMAX_H3_ADALN_MODALITY_NUM + token_tags
        hidden = rows
        for index, block in enumerate(model.blocks):
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(temb)
            normalized = _reference_norm(hidden, block.norm1)
            modulated = normalized * (1.0 + scale_msa.index_select(0, tags)) + shift_msa.index_select(0, tags)
            attn = block.attn
            qkv, _ = attn.qkv_proj(modulated)
            q_size, kv_size = attn.num_heads * attn.head_dim, attn.num_kv_heads * attn.head_dim
            q, k, v = qkv.split((q_size, kv_size, kv_size), dim=-1)
            q = attn.q_norm(q.reshape(-1, attn.num_heads, attn.head_dim))
            k = attn.k_norm(k.reshape(-1, attn.num_kv_heads, attn.head_dim))
            v = v.reshape(-1, attn.num_kv_heads, attn.head_dim)
            keys, values, _, _ = kv_cache.get_and_update_kv_cache(k[None], v[None], block_idx=index)
            q = attn._apply_rope(q, rope_own).to(torch.bfloat16)
            keys = attn._apply_rope(keys[0], rope_key).to(torch.bfloat16)
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None], keys.transpose(0, 1)[None], values[0].transpose(0, 1)[None]
            )
            out, _ = attn.out_proj(out[0].transpose(0, 1).flatten(1))
            hidden = hidden + gate_msa.index_select(0, tags) * out
            normalized = _reference_norm(hidden, block.norm2)
            modulated = normalized * (1.0 + scale_mlp.index_select(0, tags)) + shift_mlp.index_select(0, tags)
            hidden = hidden + gate_mlp.index_select(0, tags) * _reference_mlp(modulated, block.mlp)
        if not predict:
            return None
        final = model.final_layer
        shift, scale = final.adaln_proj(temb)
        normalized = _reference_norm(hidden, final.norm)
        normalized = normalized * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
            0, timestep_indices
        )
        video_out, _ = final.video_out(normalized.float())
        audio_out, _ = final.audio_out(normalized.float())
        video_out = video_out.index_select(0, video_indices).to(torch.bfloat16)[None]
        audio_out = audio_out.index_select(0, audio_indices).to(torch.bfloat16)[None]
        return video_out, audio_out
