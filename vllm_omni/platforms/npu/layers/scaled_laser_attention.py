# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fuse lossless input preparation while retaining the native LaserAttention op."""

import torch
from vllm.triton_utils import tl, triton

from vllm_omni.platforms.npu.layers.utils import is_910b

_TOKEN_TILE = 32
_VECTOR_CORES = 40


@triton.jit
def _prepare_scaled_qkv(
    query,
    key,
    value,
    out_q,
    out_k,
    out_v,
    q_len: tl.constexpr,
    kv_len: tl.constexpr,
    padded_len: tl.constexpr,
    heads: tl.constexpr,
    head_dim: tl.constexpr,
    token_tile: tl.constexpr,
    vector_cores: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(padded_len, token_tile)
    for block in range(tl.program_id(0), heads * tiles, vector_cores):
        head = block // tiles
        token = (block % tiles) * token_tile + tl.arange(0, token_tile)
        channel = tl.arange(0, head_dim)
        source = (token[:, None] * heads + head) * head_dim + channel[None, :]
        destination = (head * padded_len + token[:, None]) * head_dim + channel[None, :]
        q = tl.load(query + source, token[:, None] < q_len, other=0).to(tl.float32)
        k = tl.load(key + source, token[:, None] < kv_len, other=0).to(tl.float32)
        v = tl.load(value + source, token[:, None] < kv_len, other=0).to(tl.float32)
        q = (q / 256.0).to(tl.bfloat16)
        k = (k / 256.0).to(tl.bfloat16)
        v = (v / 256.0).to(tl.bfloat16).to(tl.float16)
        tl.store(out_q + destination, q, token[:, None] < padded_len)
        tl.store(out_k + destination, k, token[:, None] < padded_len)
        tl.store(out_v + destination, v, token[:, None] < padded_len)


@triton.jit
def _restore_scaled_output(
    source,
    destination,
    q_len: tl.constexpr,
    padded_len: tl.constexpr,
    heads: tl.constexpr,
    head_dim: tl.constexpr,
    needs_conversion: tl.constexpr,
    token_tile: tl.constexpr,
    vector_cores: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(q_len, token_tile)
    for block in range(tl.program_id(0), heads * tiles, vector_cores):
        head = block // tiles
        token = (block % tiles) * token_tile + tl.arange(0, token_tile)
        channel = tl.arange(0, head_dim)
        source_offset = (head * padded_len + token[:, None]) * head_dim + channel[None, :]
        destination_offset = (token[:, None] * heads + head) * head_dim + channel[None, :]
        value = tl.load(source + source_offset, token[:, None] < q_len, other=0)
        if needs_conversion:
            value = value.to(tl.float16).to(tl.bfloat16)
        value = value.to(tl.float32) * 256.0
        tl.store(destination + destination_offset, value, token[:, None] < q_len)


def _rescale_output(output: torch.Tensor, query: torch.Tensor, padded_len: int) -> torch.Tensor:
    from mindiesd.layers.flash_attn.ascend_laser_attention import AscendLaserAttention

    q_len, heads, head_dim = query.shape[1:]
    if output.is_contiguous() and tuple(output.shape) == (1, heads, padded_len, head_dim):
        restored = torch.empty(query.shape, dtype=query.dtype, device=query.device)
        _restore_scaled_output[(_VECTOR_CORES,)](
            output,
            restored,
            q_len,
            padded_len,
            heads,
            head_dim,
            output.dtype != query.dtype,
            _TOKEN_TILE,
            _VECTOR_CORES,
        )
        return restored
    output = AscendLaserAttention.la_postprocess_output(output, query.dtype, q_len, head_dim)
    return output.transpose(1, 2) * 256.0


def try_scaled_laser_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor | None:
    """Return rescaled native BSND attention for scale=256, or decline unsupported inputs.

    This path only fuses division, the BSND-to-BNSD copy, padding and the
    existing V conversion. The output crop, layout and rescale are fused as well. The native attention
    op and its output conversion retain their parameters and rounding behavior.
    """
    tensors = (query, key, value)
    if any(
        x.ndim != 4
        or x.shape[0] != 1
        or x.shape[-1] != 128
        or x.dtype != torch.bfloat16
        or x.device != query.device
        or x.device.type != "npu"
        or not x.is_contiguous()
        or x.requires_grad
        for x in tensors
    ):
        return None
    q_len, heads, head_dim = query.shape[1:]
    kv_len = key.shape[1]
    if key.shape != value.shape or key.shape[2:] != query.shape[2:] or min(q_len, kv_len, heads) <= 0:
        return None
    padded_len = triton.cdiv(q_len, 256) * 256
    if padded_len != triton.cdiv(kv_len, 256) * 256 or padded_len * heads * head_dim >= 2**31:
        return None

    if not is_910b(query.device):
        return None

    from mindiesd.layers._custom_ops import laser_attention
    from mindiesd.layers.flash_attn.attention_forward import get_manual_attention_op_type
    from mindiesd.layers.flash_attn.common import AttentionParam

    params = AttentionParam(1, heads, head_dim, q_len, kv_len, query.dtype, False)
    if get_manual_attention_op_type(params, "ascend_laser_attention") != "ascend_laser_attention":
        return None

    shape = (1, heads, padded_len, head_dim)
    prepared_q = torch.empty(shape, dtype=query.dtype, device=query.device)
    prepared_k = torch.empty_like(prepared_q)
    prepared_v = torch.empty(shape, dtype=torch.float16, device=query.device)
    _prepare_scaled_qkv[(_VECTOR_CORES,)](
        query,
        key,
        value,
        prepared_q,
        prepared_k,
        prepared_v,
        q_len,
        kv_len,
        padded_len,
        heads,
        head_dim,
        _TOKEN_TILE,
        _VECTOR_CORES,
    )
    pre_tokens = padded_len - kv_len if kv_len % 256 else 2**31 - 1
    _, output = laser_attention(
        prepared_q,
        prepared_k,
        prepared_v,
        scale_value=softmax_scale * 256**2,
        head_num=heads,
        input_layout="BNSD",
        keep_prob=1.0,
        pre_tokens=pre_tokens,
        next_tokens=1,
        is_high_precision=True,
    )
    return _rescale_output(output, query, padded_len)
