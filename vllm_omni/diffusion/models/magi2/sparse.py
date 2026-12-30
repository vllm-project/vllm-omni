# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in block-local video attention for MAGI-2.

Only the target video-to-video path is sparse. Audio, text and reference
tokens stay global in both directions. No quadratic mask is materialized.
"""

from __future__ import annotations

import torch


def _attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    from .modeling import _attention_block

    out, lse = _attention_block(query, key, value)
    return (out.float() * torch.sigmoid(lse.float().T - sinks.float()).unsqueeze(-1)).to(query.dtype)


def get_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    *,
    window: int = 0,
    video_rows: int = 0,
) -> torch.Tensor | None:
    """Attend neighboring video blocks with a halo of window rows.

    A window covering the entire video takes the dense path. Retain the
    original valid-row prefix even for the trailing, globally attending rows.
    """
    if window == 0:
        return None
    if window < 0 or not 0 < video_rows <= valid <= q.shape[0]:
        raise ValueError("MAGI-2 sparse attention requires the target video prefix and a positive window")
    if window >= video_rows:
        return None
    out = torch.zeros_like(q)
    block = min(window, 8192)
    for first in range(0, video_rows, block):
        last = min(first + block, video_rows)
        left = max(first - window, 0)
        right = min(last + window, video_rows)
        keys, values = k[left:right], v[left:right]
        if valid > video_rows:
            keys = torch.cat((keys, k[video_rows:valid]))
            values = torch.cat((values, v[video_rows:valid]))
        out[first:last] = _attention(q[first:last], keys, values, sinks)
    if valid > video_rows:
        out[video_rows:valid] = _attention(q[video_rows:valid], k[:valid], v[:valid], sinks)
    return out
