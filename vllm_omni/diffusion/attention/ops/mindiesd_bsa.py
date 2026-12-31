# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Validate A5 availability and run mindiesd_block_sparse_attention with explicit 128-token masks."""

from __future__ import annotations

import torch

BLOCK_SIZE = 128
_A5_BF16_INNER_PRECISE = 4


def require_mindiesd_bsa(device: torch.device) -> None:
    """Register the explicit mask operator on demand for the selected A5 device.

    Raise ValueError on unsupported devices or ImportError if MindIE-SD
    cannot load or does not register the required operator.
    """
    from vllm_omni.platforms.npu import is_a5

    if not is_a5(device):
        raise ValueError("MindIE-SD BF16 block-sparse attention requires an Ascend A5 NPU")
    try:
        from mindiesd.layers import _custom_ops  # noqa: F401

        torch.ops.mindiesd.block_sparse_attention
    except (ImportError, AttributeError, OSError) as exc:
        raise ImportError("MindIE-SD with block_sparse_attention is required for NPU BSA.") from exc


def mindiesd_block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_map: torch.Tensor,
    block_sizes: torch.Tensor | None,
    softmax_scale: float,
) -> torch.Tensor:
    """Run rectangular BSA on packed BSHD inputs with a per-head keep mask.

    Return BSHD attention using the supplied scale and binary int8 block map.
    Dropping the singleton batch axis gives TND without transposing K/V.
    Invalid shapes, devices, dtypes, scale or explicit block sizes raise
    ValueError. The BF16 precision mode matches the A5 SLA adapter.
    """
    from .block_sparse import validate_softmax_scale

    validate_softmax_scale(softmax_scale)
    if block_sizes is not None:
        raise ValueError("MindIE-SD BSA requires packed inputs without per-block padding")
    if query.ndim != 4 or key.ndim != 4 or query.size(0) != 1 or min(query.shape) < 1 or key.size(1) < 1:
        raise ValueError("MindIE-SD BSA requires nonempty BSHD inputs with batch size one")
    if key.shape != value.shape or query.shape[0] != key.shape[0] or query.shape[2:] != key.shape[2:]:
        raise ValueError("MindIE-SD BSA requires matching Q/K/V heads and K/V shapes")
    if (
        key.dtype != query.dtype
        or value.dtype != query.dtype
        or any(t.device != query.device for t in (key, value, block_map))
    ):
        raise ValueError("MindIE-SD BSA requires matching Q/K/V dtypes and a common device")
    rows = -(-query.size(1) // BLOCK_SIZE)
    cols = -(-key.size(1) // BLOCK_SIZE)
    if (
        block_map.dtype != torch.int8
        or not block_map.is_contiguous()
        or block_map.shape != (1, query.size(2), rows, cols)
    ):
        raise ValueError("MindIE-SD BSA requires a contiguous int8 [1,H,Qblocks,Kblocks] block map")

    out, _ = torch.ops.mindiesd.block_sparse_attention(
        query=query.squeeze(0).contiguous(),
        key=key.squeeze(0).contiguous(),
        value=value.squeeze(0).contiguous(),
        block_sparse_mask=block_map,
        block_shape=[BLOCK_SIZE, BLOCK_SIZE],
        q_input_layout="TND",
        kv_input_layout="TND",
        num_key_value_heads=query.shape[2],
        scale_value=softmax_scale,
        inner_precise=_A5_BF16_INNER_PRECISE,
        actual_seq_lengths=[query.shape[1]],
        actual_seq_lengths_kv=[key.shape[1]],
        softmax_lse_flag=0,
    )
    return out.unsqueeze(0)
