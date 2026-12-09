# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend NPU packed varlen attention helpers (BNSD FIAS and contiguous TND)."""

from __future__ import annotations

import os
from typing import Literal

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

PackedNpuMode = Literal["off", "contiguous", "bnsd"]

_OFF_VALUES = frozenset({"", "0", "false", "no", "off"})
_BNSD_VALUES = frozenset({"1", "true", "yes", "on", "bnsd"})
_MAX_FIAS_BNSD_SEQLEN = 65535


def parse_packed_fias_mode() -> PackedNpuMode:
    """Resolve ``VLLM_OMNI_NPU_PACKED_FIAS_BNSD`` into ``off``, ``contiguous``, or ``bnsd``.

    Defaults to ``off`` so packed NPU attention preserves the original
    ``mindiesd.attention_forward_varlen`` path unless explicitly opted in.
    """
    raw = os.environ.get("VLLM_OMNI_NPU_PACKED_FIAS_BNSD")
    if raw is None:
        return "off"
    normalized = raw.strip().lower()
    if normalized in _OFF_VALUES:
        return "off"
    if normalized == "contiguous":
        return "contiguous"
    if normalized in _BNSD_VALUES:
        return "bnsd"
    logger.warning_once(
        "Ignoring unrecognized VLLM_OMNI_NPU_PACKED_FIAS_BNSD=%r; expected off, contiguous, or bnsd.",
        raw,
    )
    return "off"


def _forward_prefix_fias_bnsd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    used_q: int,
    used_k: int,
    *,
    softmax_scale: float,
    state_owner: object,
) -> torch.Tensor | None:
    """Run pure-BF16 prefix attention via BNSD ``npu_fused_infer_attention_score``.

    Preserves full BF16 input precision and FP32 softmax accumulation
    (``inner_precise=0``). Padding rows ``[used_q:]`` are strictly zeroed.
    """
    if getattr(state_owner, "_npu_fias_bnsd_unavailable", False):
        return None
    if query.dtype != torch.bfloat16 or key.dtype != query.dtype or value.dtype != query.dtype:
        return None
    if query.shape[2] != key.shape[2] or key.shape[2] != value.shape[2]:
        return None
    if max(used_q, used_k) > _MAX_FIAS_BNSD_SEQLEN:
        return None
    try:
        import torch_npu
    except ImportError:
        state_owner._npu_fias_bnsd_unavailable = True
        return None
    fias = getattr(torch_npu, "npu_fused_infer_attention_score", None)
    if not callable(fias):
        state_owner._npu_fias_bnsd_unavailable = True
        return None
    q_bnsd = query[:, :used_q].transpose(1, 2).contiguous()
    k_bnsd = key[:, :used_k].transpose(1, 2).contiguous()
    v_bnsd = value[:, :used_k].transpose(1, 2).contiguous()
    try:
        res = fias(
            q_bnsd,
            k_bnsd,
            v_bnsd,
            num_heads=query.shape[2],
            input_layout="BNSD",
            scale=float(softmax_scale),
            inner_precise=0,
            sparse_mode=0,
        )
    except torch.OutOfMemoryError:
        raise
    except (AttributeError, TypeError, NotImplementedError) as exc:
        state_owner._npu_fias_bnsd_unavailable = True
        logger.warning_once(
            "Disabling NPU packed BF16 FIAS BNSD fast path (%s); falling back to mindiesd.attention_forward_varlen",
            exc,
        )
        return None
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise
        logger.warning_once(
            "NPU packed BF16 FIAS BNSD failed (%s); falling back to mindiesd.attention_forward_varlen",
            exc,
        )
        return None
    del q_bnsd, k_bnsd, v_bnsd
    valid_out = (res[0] if isinstance(res, tuple) else res).transpose(1, 2)
    del res
    total_q = query.shape[1]
    if used_q == total_q:
        return valid_out.contiguous()
    out = query.new_empty((*query.shape[:-1], valid_out.shape[-1]))
    out[:, :used_q].copy_(valid_out)
    out[:, used_q:].zero_()
    return out


def forward_packed_npu_varlen(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    seq_q: list[int],
    seq_k: list[int],
    *,
    softmax_scale: float,
    state_owner: object,
) -> torch.Tensor:
    """Execute packed NPU varlen attention according to ``VLLM_OMNI_NPU_PACKED_FIAS_BNSD``.

    Modes:
      - ``off`` (default): untouched ``mindiesd.attention_forward_varlen`` TND path.
      - ``contiguous``: ``mindiesd.attention_forward_varlen`` with contiguous Q/K/V slices.
      - ``bnsd`` (or truthy): pure-BF16 BNSD FIAS on valid prefixes with contiguous TND fallback.
    """
    mode = parse_packed_fias_mode()
    if mode == "bnsd":
        fias_out = _forward_prefix_fias_bnsd(
            query,
            key,
            value,
            seq_q[0],
            seq_k[0],
            softmax_scale=softmax_scale,
            state_owner=state_owner,
        )
        if fias_out is not None:
            return fias_out

    from mindiesd import attention_forward_varlen

    q = query.squeeze(0)
    k = key.squeeze(0)
    v = value.squeeze(0)
    if mode != "off":
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
    out = attention_forward_varlen(
        q,
        k,
        v,
        [0, *seq_q],
        [0, *seq_k],
        softmax_scale=softmax_scale,
    )
    return out.unsqueeze(0)
