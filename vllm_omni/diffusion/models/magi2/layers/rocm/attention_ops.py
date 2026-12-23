# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""ROCm AITER varlen attention with FP32 sink correction and a Torch reference fallback."""

from __future__ import annotations

import os
from functools import cache

import torch
from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform

from ..native.attention_ops import correct_out_lse_with_sink, torch_varlen_attention_with_sink

logger = init_logger(__name__)

# Architectures where the AITER kernel was checked against the Torch reference with sinks and graph capture.
_VALIDATED_ARCHS = frozenset({"gfx942"})


@cache
def _device_arch(index: int) -> str:
    return torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]


def _aiter_unsupported(device: torch.device) -> str | None:
    from vllm._aiter_ops import is_aiter_found_and_supported

    if not is_aiter_found_and_supported():
        return "AITER is not installed or does not support this GPU"
    arch = _device_arch(device.index if device.index is not None else torch.accelerator.current_device_index())
    if arch not in _VALIDATED_ARCHS:
        return f"AITER varlen attention is not validated on {arch}"
    return None


def _flash_attn_varlen():
    from aiter import flash_attn_varlen_func

    return flash_attn_varlen_func


def varlen_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softcap: float = -1.0,
    sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Keep sequence bounds on the device so the attention can be captured in a full graph."""

    if (
        current_omni_platform.is_rocm()
        and q.device.type == current_omni_platform.device_type
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[0] > 0
        and k.shape[0] > 0
    ):
        unsupported = _aiter_unsupported(q.device)
        if unsupported is None:
            if max_seqlen_q is None:
                max_seqlen_q = int(torch.diff(cu_seqlens_q).max().item()) if cu_seqlens_q.numel() > 1 else 0
            if max_seqlen_k is None:
                max_seqlen_k = int(torch.diff(cu_seqlens_k).max().item()) if cu_seqlens_k.numel() > 1 else 0
            out, lse = _flash_attn_varlen()(
                q,
                k,
                v,
                cu_seqlens_q=cu_seqlens_q.to(device=q.device, dtype=torch.int32).contiguous(),
                cu_seqlens_k=cu_seqlens_k.to(device=q.device, dtype=torch.int32).contiguous(),
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=q.shape[-1] ** -0.5,
                logits_soft_cap=max(softcap, 0.0),
                deterministic=os.environ.get("MAGI2_DETERMINISTIC", "0") == "1",
                return_lse=True,
            )[:2]
            # Correct the learned sinks in FP32; AITER itself runs in the activation dtype.
            if sink is not None:
                out = out.float()
            return correct_out_lse_with_sink(out, lse, sink)[0].to(q.dtype)
        logger.warning_once("MAGI-2 AITER attention is unavailable; using Torch reference attention: %s", unsupported)
    return torch_varlen_attention_with_sink(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q.cpu(),
        cu_seqlens_k=cu_seqlens_k.cpu(),
        softcap=softcap,
        sink=sink,
    )


__all__ = ["varlen_attention_with_sink"]
