# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.layer import Attention as DiffusionAttention
from vllm_omni.diffusion.layers.norm import RMSNorm
from vllm_omni.diffusion.layers.rope import RotaryEmbedding
from vllm_omni.platforms import current_omni_platform


def _use_full_dim_rope() -> bool:
    return current_omni_platform.is_npu()


def find_multiple(n: int, k: int) -> int:
    if n % k == 0:
        return n
    return n + k - (n % k)


class AdaptiveLayerNorm(nn.Module):
    r"""Adaptive Layer Normalization"""

    def __init__(self, d_model, norm) -> None:
        super().__init__()
        self.project_layer = nn.Linear(d_model, 2 * d_model)
        self.norm = norm
        self.d_model = d_model
        self.eps = getattr(self.norm, "eps", getattr(self.norm, "variance_epsilon", 1e-5))

    def forward(self, input: Tensor, embedding: Tensor = None) -> Tensor:
        if embedding is None:
            return self.norm(input)
        weight, bias = torch.split(
            self.project_layer(embedding),
            split_size_or_sections=self.d_model,
            dim=-1,
        )
        return weight * self.norm(input) + bias


@dataclass
class ModelArgs:
    block_size: int = 2048
    vocab_size: int = 32000
    n_layer: int = 32
    n_head: int = 32
    dim: int = 4096
    intermediate_size: int = None
    n_local_heads: int = -1
    head_dim: int = 64
    rope_base: float = 10000
    norm_eps: float = 1e-5
    has_cross_attention: bool = False
    context_dim: int = 0
    uvit_skip_connection: bool = False
    time_as_token: bool = False

    def __post_init__(self):
        if self.n_local_heads == -1:
            self.n_local_heads = self.n_head
        if self.intermediate_size is None:
            hidden_dim = 4 * self.dim
            n_hidden = int(2 * hidden_dim / 3)
            self.intermediate_size = find_multiple(n_hidden, 256)


class Transformer(nn.Module):
    def __init__(self, config: ModelArgs) -> None:
        super().__init__()
        self.config = config

        self.layers = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layer))
        self.norm = AdaptiveLayerNorm(config.dim, RMSNorm(config.dim, eps=config.norm_eps))

        self.freqs_cis: Tensor | None = None
        self._freqs_cos_sin_source: Tensor | None = None
        self._freqs_cos: Tensor | None = None
        self._freqs_sin: Tensor | None = None
        self._full_dim_rope: bool = _use_full_dim_rope()
        self.mask_cache: Tensor | None = None
        self.max_batch_size = -1
        self.max_seq_length = -1

    def _get_rope_tables(self) -> tuple[Tensor, Tensor]:
        assert self.freqs_cis is not None, "Caches must be initialized first"
        if self._freqs_cos_sin_source is not self.freqs_cis:
            cos = self.freqs_cis[..., 0]
            sin = self.freqs_cis[..., 1]
            if self._full_dim_rope:
                cos = cos.repeat_interleave(2, dim=-1).unsqueeze(1).contiguous()
                sin = sin.repeat_interleave(2, dim=-1).unsqueeze(1).contiguous()
            else:
                cos = cos.contiguous()
                sin = sin.contiguous()
            self._freqs_cos = cos
            self._freqs_sin = sin
            self._freqs_cos_sin_source = self.freqs_cis
        assert self._freqs_cos is not None and self._freqs_sin is not None
        return self._freqs_cos, self._freqs_sin

    def _slice_rope_cos_sin(self, input_pos: Tensor | None) -> tuple[Tensor, Tensor]:
        assert input_pos is not None, "input_pos must be provided"
        if input_pos.dim() == 0:
            input_pos = input_pos.unsqueeze(0)
        freqs_cos, freqs_sin = self._get_rope_tables()
        cos = freqs_cos[input_pos]
        sin = freqs_sin[input_pos]
        if self._full_dim_rope:
            return cos.unsqueeze(0), sin.unsqueeze(0)
        return cos, sin

    def setup_caches(self, max_batch_size, max_seq_length, use_kv_cache=False):
        if self.max_seq_length >= max_seq_length and self.max_batch_size >= max_batch_size:
            return
        max_seq_length = find_multiple(max_seq_length, 8)
        self.max_seq_length = max_seq_length
        self.max_batch_size = max_batch_size
        dtype = self.norm.project_layer.weight.dtype
        device = self.norm.project_layer.weight.device

        self.freqs_cis = precompute_freqs_cis(
            self.config.block_size, self.config.head_dim, self.config.rope_base, dtype
        ).to(device)
        self._get_rope_tables()
        self.causal_mask = torch.tril(torch.ones(self.max_seq_length, self.max_seq_length, dtype=torch.bool)).to(device)
        self.use_kv_cache = use_kv_cache
        self.uvit_skip_connection = self.config.uvit_skip_connection
        if self.uvit_skip_connection:
            self.layers_emit_skip = [i for i in range(self.config.n_layer) if i < self.config.n_layer // 2]
            self.layers_receive_skip = [i for i in range(self.config.n_layer) if i > self.config.n_layer // 2]
        else:
            self.layers_emit_skip = []
            self.layers_receive_skip = []

    def forward(
        self,
        x: Tensor,
        c: Tensor,
        input_pos: Tensor | None = None,
        mask: Tensor | None = None,
        context: Tensor | None = None,
        context_input_pos: Tensor | None = None,
        cross_attention_mask: Tensor | None = None,
        unpad_data: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        assert self.freqs_cis is not None, "Caches must be initialized first"
        if mask is None:  # in case of non-causal model
            if not self.training and self.use_kv_cache:
                mask = self.causal_mask[None, None, input_pos]
            else:
                mask = self.causal_mask[None, None, input_pos]
                mask = mask[..., input_pos]
        freqs_cis = self._slice_rope_cos_sin(input_pos)
        context_freqs_cis = self._slice_rope_cos_sin(context_input_pos) if context is not None else None
        skip_in_x_list = []
        for i, layer in enumerate(self.layers):
            if self.uvit_skip_connection and i in self.layers_receive_skip:
                skip_in_x = skip_in_x_list.pop(-1)
            else:
                skip_in_x = None
            x = layer(
                x,
                c,
                input_pos,
                freqs_cis,
                mask,
                context,
                context_freqs_cis,
                cross_attention_mask,
                skip_in_x,
                unpad_data=unpad_data,
            )
            if self.uvit_skip_connection and i in self.layers_emit_skip:
                skip_in_x_list.append(x)
        x = self.norm(x, c)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelArgs) -> None:
        super().__init__()
        self.attention = Attention(config)
        self.feed_forward = FeedForward(config)
        self.ffn_norm = AdaptiveLayerNorm(config.dim, RMSNorm(config.dim, eps=config.norm_eps))
        self.attention_norm = AdaptiveLayerNorm(config.dim, RMSNorm(config.dim, eps=config.norm_eps))

        if config.uvit_skip_connection:
            self.skip_in_linear = nn.Linear(config.dim * 2, config.dim)
            self.uvit_skip_connection = True
        else:
            self.uvit_skip_connection = False

        self.time_as_token = config.time_as_token

    def forward(
        self,
        x: Tensor,
        c: Tensor,
        input_pos: Tensor,
        freqs_cis: Tensor | tuple[Tensor, Tensor],
        mask: Tensor,
        context: Tensor | None = None,
        context_freqs_cis: Tensor | tuple[Tensor, Tensor] | None = None,
        cross_attention_mask: Tensor | None = None,
        skip_in_x: Tensor | None = None,
        unpad_data: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        c = None if self.time_as_token else c
        if self.uvit_skip_connection and skip_in_x is not None:
            x = self.skip_in_linear(torch.cat([x, skip_in_x], dim=-1))
        h = x + self.attention(
            self.attention_norm(x, c),
            freqs_cis,
            mask,
            input_pos,
            unpad_data=unpad_data,
        )
        out = h + self.feed_forward(self.ffn_norm(h, c))
        return out


class Attention(nn.Module):
    def __init__(self, config: ModelArgs, is_cross_attention: bool = False):
        super().__init__()
        assert config.dim % config.n_head == 0

        total_head_dim = (config.n_head + 2 * config.n_local_heads) * config.head_dim
        # key, query, value projections for all heads, but in a batch
        if is_cross_attention:
            self.wq = nn.Linear(config.dim, config.n_head * config.head_dim, bias=False)
            self.wkv = nn.Linear(config.context_dim, 2 * config.n_local_heads * config.head_dim, bias=False)
        else:
            self.wqkv = nn.Linear(config.dim, total_head_dim, bias=False)
        self.wo = nn.Linear(config.head_dim * config.n_head, config.dim, bias=False)
        self.kv_cache = None

        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.n_local_heads = config.n_local_heads
        self.dim = config.dim
        self.rotary_emb = RotaryEmbedding(
            is_neox_style=False,
            half_head_dim=not _use_full_dim_rope(),
        )

        # vLLM-Omni diffusion attention backend.
        # Auto-selects FlashAttention / SageAttention / SDPA based on
        # DIFFUSION_ATTENTION_BACKEND env var or platform default.
        self.diff_attn = DiffusionAttention(
            num_heads=config.n_head,
            head_size=config.head_dim,
            softmax_scale=1.0 / math.sqrt(config.head_dim),
            causal=config.time_as_token,
            num_kv_heads=config.n_local_heads,
            role="cross" if is_cross_attention else "self",
        )

    def _apply_rotary(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        if torch.compiler.is_compiling():
            if cos.dim() == 4:
                cos = cos[0, :, 0]
                sin = sin[0, :, 0]
            return self.rotary_emb.forward_native(x, cos, sin)
        return self.rotary_emb(x, cos, sin)

    def forward(
        self,
        x: Tensor,
        freqs_cis: Tensor | tuple[Tensor, Tensor],
        mask: Tensor,
        input_pos: Tensor | None = None,
        context: Tensor | None = None,
        context_freqs_cis: Tensor | tuple[Tensor, Tensor] | None = None,
        unpad_data: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        bsz, seqlen, _ = x.shape

        kv_size = self.n_local_heads * self.head_dim
        if context is None:
            q, k, v = self.wqkv(x).split([kv_size, kv_size, kv_size], dim=-1)
            context_seqlen = seqlen
        else:
            q = self.wq(x)
            k, v = self.wkv(context).split([kv_size, kv_size], dim=-1)
            context_seqlen = context.shape[1]

        q = q.view(bsz, seqlen, self.n_head, self.head_dim)
        k = k.view(bsz, context_seqlen, self.n_local_heads, self.head_dim)
        v = v.view(bsz, context_seqlen, self.n_local_heads, self.head_dim)

        rotary_emb = getattr(self, "rotary_emb", None)
        if rotary_emb is not None and isinstance(freqs_cis, tuple):
            cos_q = freqs_cis[0].to(q.dtype)
            sin_q = freqs_cis[1].to(q.dtype)
            q = self._apply_rotary(q, cos_q, sin_q)
        else:
            cos_q = sin_q = None
            q = apply_rotary_emb(q, freqs_cis)

        k_freqs = freqs_cis if context_freqs_cis is None else context_freqs_cis
        if rotary_emb is not None and isinstance(k_freqs, tuple):
            if context_freqs_cis is None and cos_q is not None and sin_q is not None and k.dtype == q.dtype:
                cos_k, sin_k = cos_q, sin_q
            else:
                cos_k = k_freqs[0].to(k.dtype)
                sin_k = k_freqs[1].to(k.dtype)
            k = self._apply_rotary(k, cos_k, sin_k)
        else:
            k = apply_rotary_emb(k, k_freqs)

        # vLLM-Omni diffusion attention backend.
        # Expects (B, S, H, D) layout — skip the transpose.
        # GQA handled internally via num_kv_heads init param.
        # KV cache is not used by the S2Mel DiT, so skip it here.
        #
        # Mask format: diffusion_transformer.py passes a 4D padding mask
        # (B, 1, T, T). The FlashAttention backend requires 2D (B, T).
        # Squeeze to 2D for universal compatibility.
        #
        # Fast path: when the caller guarantees no padding (x_lens == T,
        # the S2Mel CFM always runs full-length sequences), the mask is
        # all-True and dense attention is mathematically identical. Skip
        # building AttentionMetadata entirely — this avoids the backend's
        # `torch.any(~mask)` D2H sync per ODE step and keeps the forward
        # CUDA-graph capturable.
        full_mask_state = getattr(self, "_assume_full_mask", None)
        packed_varlen = (
            unpad_data is not None
            and context is None
            and q.device.type == "cuda"
            and q.dtype != torch.float32
            and hasattr(getattr(self.diff_attn, "attention", None), "_forward_varlen_packed")
        )
        if packed_varlen:
            indices, cu_seqlens = unpad_data
            packed_q = q.flatten(0, 1).index_select(0, indices).unsqueeze(0)
            packed_k = k.flatten(0, 1).index_select(0, indices).unsqueeze(0)
            packed_v = v.flatten(0, 1).index_select(0, indices).unsqueeze(0)
            packed_metadata = AttentionMetadata(
                extra={
                    "cu_seqlens_q": cu_seqlens,
                    "cu_seqlens_k": cu_seqlens,
                    "max_seqlen_q": seqlen,
                    "max_seqlen_k": seqlen,
                }
            )
            packed_y = self.diff_attn(
                packed_q,
                packed_k,
                packed_v,
                attn_metadata=packed_metadata,
            )
            flat_y = torch.zeros_like(q.flatten(0, 1))
            flat_y.index_copy_(0, indices, packed_y.squeeze(0))
            y = flat_y.view_as(q)
        elif full_mask_state is True:
            attn_metadata = None
        else:
            attn_mask = mask
            if attn_mask is not None and attn_mask.dim() == 4:
                # (B, 1, T, T) → (B, T) — take the first query row;
                # all query positions share the same padding pattern.
                attn_mask = attn_mask[:, 0, 0, :]
            attn_metadata = (
                AttentionMetadata(
                    attn_mask=attn_mask,
                )
                if attn_mask is not None
                else None
            )
        if not packed_varlen:
            y = self.diff_attn(q, k, v, attn_metadata=attn_metadata)
        y = y.flatten(2, 3)

        y = self.wo(y)
        return y


class FeedForward(nn.Module):
    def __init__(self, config: ModelArgs) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.w3 = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def precompute_freqs_cis(seq_len: int, n_elem: int, base: int = 10000, dtype: torch.dtype = torch.bfloat16) -> Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem))
    t = torch.arange(seq_len, device=freqs.device)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    cache = torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1)
    return cache.to(dtype=dtype)


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor) -> Tensor:
    xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
    freqs_cis = freqs_cis.view(1, xshaped.size(1), 1, xshaped.size(3), 2)
    x_out2 = torch.stack(
        [
            xshaped[..., 0] * freqs_cis[..., 0] - xshaped[..., 1] * freqs_cis[..., 1],
            xshaped[..., 1] * freqs_cis[..., 0] + xshaped[..., 0] * freqs_cis[..., 1],
        ],
        -1,
    )

    x_out2 = x_out2.flatten(3)
    return x_out2.type_as(x)
