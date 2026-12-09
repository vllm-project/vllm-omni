# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lossless BF16 transfer for rank-local streamed weights."""

from __future__ import annotations

import sys

import numpy as np
import torch
from vllm.triton_utils import tl, triton

BLOCK = 256
HOST_CHUNK = 512


def _blocks(words: np.ndarray):
    """Yield aligned host chunks and zero-pad only the final partial block."""
    for begin in range(0, len(words), HOST_CHUNK * BLOCK):
        data = words[begin : begin + HOST_CHUNK * BLOCK]
        pad = (-len(data)) % BLOCK
        if pad:
            data = np.pad(data, (0, pad))
        yield data.reshape(-1, BLOCK)


def _exponents(words: np.ndarray):
    exp = (words >> 7).astype(np.uint8)
    exp &= 255
    high = exp.max(axis=1)
    base = np.where(exp == 0, np.uint8(255), exp).min(axis=1)
    mask = (high == 0) | ((high < 255) & (high.astype(np.int16) - base <= 14))
    base[high == 0] = 1
    return exp, base, mask


def pack_bf16(weights: torch.Tensor, *, pin_memory: bool = True) -> torch.Tensor | None:
    if sys.byteorder != "little" or weights.dtype != torch.bfloat16 or weights.device.type != "cpu":
        return None
    assert weights.ndim == 1 and weights.is_contiguous()
    if not weights.numel() or weights.numel() * 2 >= 2**31:
        return None
    words = weights.view(torch.uint16).numpy()
    block_count = (len(words) + BLOCK - 1) // BLOCK
    compressed = sum(int(_exponents(chunk)[2].sum()) for chunk in _blocks(words))
    compressed_size = compressed * BLOCK * 3 // 2
    raw_count = block_count - compressed
    byte_count = 5 * block_count + compressed_size + raw_count * BLOCK * 2
    if byte_count >= weights.numel() * 2:
        return None
    backing = torch.empty(byte_count, dtype=torch.uint8, device="cpu", pin_memory=pin_memory)
    data = backing.numpy()
    offsets = data[: 4 * block_count].view(np.int32)
    bases = data[4 * block_count : 5 * block_count]
    compact = data[5 * block_count : 5 * block_count + compressed_size].reshape(compressed, BLOCK * 3 // 2)
    raw = data[5 * block_count + compressed_size :].reshape(raw_count, BLOCK * 2)

    block_begin = compact_begin = raw_begin = 0
    for chunk in _blocks(words):
        exponents, base, valid = _exponents(chunk)
        count = len(chunk)
        n_compact = int(valid.sum())
        n_raw = count - n_compact

        block_offsets = offsets[block_begin : block_begin + count]
        block_offsets[valid] = np.arange(compact_begin, compact_begin + n_compact, dtype=np.int32) * (BLOCK * 3 // 2)
        block_offsets[~valid] = compressed_size + np.arange(raw_begin, raw_begin + n_raw, dtype=np.int32) * (BLOCK * 2)
        bases[block_begin : block_begin + count] = np.where(valid, base, 0)

        accepted = chunk[valid]
        exponent = exponents[valid]
        codes = np.where(exponent != 0, exponent - base[valid, None] + 1, 0).astype(np.uint8)
        payload = compact[compact_begin : compact_begin + n_compact]
        payload[:, :BLOCK] = ((accepted >> 8) & 128) | (accepted & 127)
        payload[:, BLOCK:] = codes[:, ::2] | (codes[:, 1::2] << 4)
        raw[raw_begin : raw_begin + n_raw] = chunk[~valid].view(np.uint8).reshape(n_raw, BLOCK * 2)
        block_begin += count
        compact_begin += n_compact
        raw_begin += n_raw
    return backing


def restore_bf16(packed: torch.Tensor, count: int) -> torch.Tensor:
    """Rebuild the exact host master when the offload hook is removed."""
    block_count = (count + BLOCK - 1) // BLOCK
    data = packed.numpy()
    offsets = data[: 4 * block_count].view(np.int32)
    bases = data[4 * block_count : 5 * block_count]
    payload = data[5 * block_count :]
    output = torch.empty(block_count * BLOCK, dtype=torch.bfloat16, device="cpu")
    words = output.view(torch.uint16).numpy().reshape(block_count, BLOCK)
    column = np.arange(BLOCK, dtype=np.int32)
    for start in range(0, block_count, HOST_CHUNK):
        end = min(block_count, start + HOST_CHUNK)
        bases_chunk = bases[start:end]
        offsets_chunk = offsets[start:end]
        chunk = words[start:end]
        compressed = bases_chunk != 0

        first = offsets_chunk[compressed, None]
        low = payload[first + column].astype(np.uint16)
        pairs = payload[first + BLOCK + column // 2].astype(np.uint16)
        code = (pairs >> ((column % 2) * 4)) & 15
        exponent = np.where(code, code + bases_chunk[compressed, None] - 1, 0).astype(np.uint16)
        chunk[compressed] = ((low & 128) << 8) | (exponent << 7) | (low & 127)

        raw_bytes = payload[offsets_chunk[~compressed, None] + np.arange(BLOCK * 2, dtype=np.int32)]
        chunk[~compressed] = raw_bytes.view(np.uint16)
    return output[:count]


@triton.jit
def _unpack_bf16(
    packed,
    destination,
    weight_count,
    block_count,
    block_size: tl.constexpr,
    groups_per_program: tl.constexpr,
):
    block_id = tl.program_id(0) * groups_per_program + tl.arange(0, groups_per_program)
    column = tl.arange(0, block_size)
    weight_id = block_id[:, None] * block_size + column[None, :]
    offsets = tl.load(packed.to(tl.pointer_type(tl.int32)) + block_id, block_id < block_count, other=0)
    base = tl.load(packed + block_count * 4 + block_id, block_id < block_count, other=0).to(tl.uint16)
    compact = base[:, None] != 0
    payload = packed + block_count * 5 + offsets[:, None]
    valid = weight_id < weight_count

    low = tl.load(payload + column[None, :], valid & compact, other=0).to(tl.uint16)
    codes = tl.load(payload + block_size + column[None, :] // 2, valid & compact, other=0).to(tl.uint16)
    code = (codes >> ((column[None, :] % 2) * 4)) & 15
    exponent = tl.where(code != 0, code + base[:, None] - 1, 0).to(tl.uint16)
    restored = ((low & 128) << 8) | (exponent << 7) | (low & 127)

    raw_low = tl.load(payload + 2 * column[None, :], valid & ~compact, other=0).to(tl.uint16)
    raw_high = tl.load(payload + 2 * column[None, :] + 1, valid & ~compact, other=0).to(tl.uint16)
    bits = tl.where(compact, restored, raw_low | (raw_high << 8)).to(tl.uint16)
    tl.store(destination + weight_id, bits.to(tl.bfloat16, bitcast=True), valid)


def unpack_bf16(packed: torch.Tensor, destination: torch.Tensor, count: int) -> None:
    blocks = triton.cdiv(count, BLOCK)
    _unpack_bf16[(triton.cdiv(blocks, 4),)](packed, destination, count, blocks, BLOCK, 4)
