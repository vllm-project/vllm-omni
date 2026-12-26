# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compact timestep modulation for Wan TI2V's first-frame conditioning."""

from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

ModulationSpans = tuple[tuple[int, int, int], ...]


def ti2v_indexed_adaln_enabled(config: "OmniDiffusionConfig") -> bool:
    additional = getattr(config, "additional_config", None) or {}
    enabled = additional.get("wan_ti2v_indexed_adaln", False)
    if not isinstance(enabled, bool):
        raise ValueError("wan_ti2v_indexed_adaln must be a boolean")
    return enabled


def ti2v_modulation_spans(frame_tokens: int, total_tokens: int, local_tokens: int, rank: int) -> ModulationSpans:
    """Intersect the two global runs and any SP suffix padding with this shard."""
    start = rank * local_tokens
    boundary = min(local_tokens, max(0, frame_tokens - start))
    valid = min(local_tokens, max(0, total_tokens - start))
    runs = ((0, boundary, 0), (boundary, valid, 1), (valid, local_tokens, 2))
    return tuple(run for run in runs if run[0] < run[1])


def ti2v_table(rows: torch.Tensor, spans: ModulationSpans) -> torch.Tensor:
    """Restore [B, 2, ...] after projection and match the SP hooks' zero padding."""
    table = rows.unflatten(0, (-1, 2))
    if spans[-1][2] == 2:
        table = torch.cat((table, torch.zeros_like(table[:, :1])), dim=1)
    return table


def _is_npu_bf16(x: torch.Tensor) -> bool:
    return x.device.type == "npu" and x.dtype == torch.bfloat16


def ti2v_time_projection(proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Project the two representative rows per sample without changing their order."""
    rows = x.shape[0]
    if _is_npu_bf16(x) and rows < 16:
        padded = x.repeat((16 + rows - 1) // rows, 1)[:16]
        return proj(padded)[:rows]
    return proj(x)


def _expand_runs(table: torch.Tensor, spans: ModulationSpans) -> torch.Tensor:
    parts = [table[:, row : row + 1].expand(-1, end - start, -1) for start, end, row in spans]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def indexed_adaln(
    norm: nn.Module, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, spans: ModulationSpans | None
) -> torch.Tensor:
    """Apply each run's modulation through the existing AdaLayerNorm."""
    if spans is None:
        return norm(x, scale, shift)
    if _is_npu_bf16(x):
        return norm(x, _expand_runs(scale, spans), _expand_runs(shift, spans))
    parts = [norm(x[:, start:end], scale[:, row : row + 1], shift[:, row : row + 1]) for start, end, row in spans]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def indexed_gate(
    residual: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor, spans: ModulationSpans | None
) -> torch.Tensor:
    """Apply the matching gate without materializing a [B, S, D] gate tensor."""
    if spans is None:
        return residual + branch * gate
    parts = [residual[:, start:end] + branch[:, start:end] * gate[:, row : row + 1] for start, end, row in spans]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
