# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional FP32 math reference for the frozen, unquantized TP1 encoder."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from .encoder import MiniMaxH3Qwen3VLRMSNorm, MiniMaxH3Qwen3VLTextDecoderLayer


def reference_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *, causal: bool = False
) -> torch.Tensor:
    scores = (query @ key.transpose(-1, -2)) * (query.shape[-1] ** -0.5)
    if causal:
        mask = torch.ones((query.shape[-2], key.shape[-2]), device=query.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
    return scores.softmax(-1) @ value


def _rms_norm(x: torch.Tensor, norm: MiniMaxH3Qwen3VLRMSNorm) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm.variance_epsilon) * norm.weight.float()


def reference_decoder_forward(
    layer: MiniMaxH3Qwen3VLTextDecoderLayer,
    x: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Keep residuals, norms, projections, RoPE, attention and SwiGLU in FP32.

    Cast each BF16 weight slice on demand rather than retaining a second FP32
    copy of the approximately 51.5 GB text backbone. This path has no TP
    collectives or quantized operations; the encoder rejects those settings.
    """
    attention = layer.self_attn
    y = _rms_norm(x, layer.input_layernorm)
    q_size = attention.qkv_proj.local_num_heads * attention.head_dim
    kv_size = attention.qkv_proj.local_num_kv_heads * attention.head_dim
    weight = attention.qkv_proj.weight
    shape = (*y.shape[:-1], -1, attention.head_dim)
    query = F.linear(y, weight[:q_size].float()).view(shape)
    key = F.linear(y, weight[q_size : q_size + kv_size].float()).view(shape)
    value = F.linear(y, weight[q_size + kv_size : q_size + 2 * kv_size].float()).view(shape).transpose(1, 2)
    query = _rms_norm(query, attention.q_norm).transpose(1, 2)
    key = _rms_norm(key, attention.k_norm).transpose(1, 2)
    cos, sin = (v.unsqueeze(1) for v in position_embeddings)

    def rotate(tensor: torch.Tensor) -> torch.Tensor:
        first, second = tensor.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    query = query * cos + rotate(query) * sin
    key = key * cos + rotate(key) * sin
    groups = query.shape[1] // key.shape[1]
    if groups != 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    output = reference_attention(query, key, value, causal=True)
    output = output.transpose(1, 2).reshape(*y.shape[:-1], -1).contiguous()
    residual = x + F.linear(output, attention.o_proj.weight.float())
    y = _rms_norm(residual, layer.post_attention_layernorm)
    mlp = layer.mlp
    size = mlp.gate_up_proj.intermediate_size_per_partition
    gate = F.linear(y, mlp.gate_up_proj.weight[:size].float())
    up = F.linear(y, mlp.gate_up_proj.weight[size : 2 * size].float())
    return residual + F.linear(F.silu(gate) * up, mlp.down_proj.weight.float())


@contextmanager
def reference_precision(device: torch.device) -> Iterator[None]:
    """Temporarily disable autocast and reduced FP32 multiplication precision."""
    with ExitStack() as stack:
        if device.type == "cuda":
            stack.callback(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
            torch.set_float32_matmul_precision("highest")
            stack.callback(setattr, torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
            torch.backends.cudnn.allow_tf32 = False
        elif device.type == "npu":
            # torch_npu registers this namespace before an NPU encoder is created.
            accelerator = getattr(torch, "npu")
            for name in ("conv", "matmul"):
                backend = getattr(accelerator, name)
                stack.callback(setattr, backend, "allow_hf32", backend.allow_hf32)
                backend.allow_hf32 = False
        with torch.autocast(device.type, enabled=False):
            yield
