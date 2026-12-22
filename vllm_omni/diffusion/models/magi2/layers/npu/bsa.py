# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Full-block MindIE-SD attention with MAGI-2 zero-value sinks."""

from functools import lru_cache
from itertools import pairwise

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms.npu import is_a5

_BLOCK = 128


@lru_cache(maxsize=1)
def _full_mask(
    device: torch.device, heads: int, lengths_q: tuple[int, ...], lengths_kv: tuple[int, ...]
) -> torch.Tensor:
    """Reuse the block mask across layers. Padded blocks must stay disabled."""
    rows = [triton.cdiv(n, _BLOCK) for n in lengths_q]
    cols = [triton.cdiv(n, _BLOCK) for n in lengths_kv]
    mask = torch.zeros(len(rows), heads, max(rows), max(cols), dtype=torch.int8, device="cpu")
    for i, (r, c) in enumerate(zip(rows, cols, strict=True)):
        mask[i, :, :r, :c] = 1
    return mask.to(device)


@triton.jit
def _apply_sink(out, lse, sink, result, rows, tiles, heads: tl.constexpr, dim: tl.constexpr, tile_size: tl.constexpr):
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        row = tile * tile_size + tl.arange(0, tile_size)
        valid = row < rows
        offset = row[:, None] * dim + tl.arange(0, dim)[None, :]
        log_z = tl.load(lse + row, mask=valid, other=0.0)
        log_sink = tl.load(sink + row % heads, mask=valid, other=0.0)
        x = tl.load(out + offset, mask=valid[:, None], other=0.0)
        # Sink values are zero, so the numerator is unchanged. Z / (Z + S) = sigmoid(log Z - log S).
        weight = tl.sigmoid(log_z - log_sink)
        tl.store(result + offset, x.to(tl.float32) * weight[:, None], mask=valid[:, None])


def full_block_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ends_q: list[int],
    ends_kv: list[int],
    sink: torch.Tensor | None,
) -> torch.Tensor:
    """Run dense TND attention via BSA, requesting LSE only for sink correction."""
    if not is_a5(q.device) or not HAS_TRITON or "ascend" not in triton.backends.backends:
        raise RuntimeError("MAGI2_NPU_BSA requires Ascend 950 and Triton Ascend")
    from mindiesd.layers import _custom_ops  # noqa: F401 -- registers torch.ops.mindiesd

    tokens, heads, dim = q.shape
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)) or dim not in (64, 128):
        raise ValueError("MAGI2_NPU_BSA requires BF16 Q/K/V and head dimension 64 or 128")
    if k.shape != v.shape or k.shape[-1] != dim or not k.shape[1] or not heads or heads % k.shape[1]:
        raise ValueError("MAGI2_NPU_BSA requires matching K/V and query heads divisible by KV heads")
    # FIA takes cumulative ends, whereas BSA takes individual sequence lengths.
    lengths_q = tuple(b - a for a, b in pairwise([0, *ends_q]))
    lengths_kv = tuple(b - a for a, b in pairwise([0, *ends_kv]))
    if not lengths_q or min(lengths_q + lengths_kv) <= 0 or ends_q[-1] != tokens or ends_kv[-1] != len(k):
        raise ValueError("MAGI2_NPU_BSA requires nonempty sequences covering all packed tokens")
    if sink is not None and q.numel() >= 2**31:
        raise ValueError("MAGI2_NPU_BSA sink correction requires fewer than 2**31 output elements")

    out, lse = torch.ops.mindiesd.block_sparse_attention(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        block_sparse_mask=_full_mask(q.device, heads, lengths_q, lengths_kv),
        block_shape=[_BLOCK, _BLOCK],
        q_input_layout="TND",
        kv_input_layout="TND",
        actual_seq_lengths=lengths_q,
        actual_seq_lengths_kv=lengths_kv,
        num_key_value_heads=k.shape[1],
        scale_value=dim**-0.5,
        softmax_lse_flag=int(sink is not None),
    )
    if sink is None:
        return out

    if lse.shape != (tokens, heads, 1) or not lse.is_contiguous() or not out.is_contiguous():
        raise RuntimeError("Expected contiguous BSA output and TND LSE shaped [tokens, heads, 1]")
    result = torch.empty_like(out)
    rows = tokens * heads
    tile = 64
    tiles = triton.cdiv(rows, tile)
    _apply_sink[(min(tiles, 128),)](out, lse, sink.to(q.device).contiguous(), result, rows, tiles, heads, dim, tile)
    return result
