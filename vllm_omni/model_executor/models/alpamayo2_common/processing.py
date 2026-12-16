# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#
# Adapted from NVlabs/alpamayo2 (Apache-2.0), commit 9596749e:
#   src/alpamayo2_super/models/utils.py (fuse_traj_tokens)
#   src/alpamayo2_super/models/delta_tokenizer.py (history encoding)
"""Ego history tokens shared by the Alpamayo 2 trajectory prompts."""

from __future__ import annotations

import torch
from transformers import PretrainedConfig

_HISTORY_XYZ_MIN = (-4.0, -4.0, -10.0)
_HISTORY_XYZ_MAX = (4.0, 4.0, 10.0)


def encode_history_tokens(history_xyz: torch.Tensor, num_bins: int) -> torch.Tensor:
    """Quantize ``(T, 3)`` history waypoints ending at the ego origin into ``3 * (T - 1)`` bins."""
    deltas = history_xyz[1:] - history_xyz[:-1]
    xyz_min = torch.tensor(_HISTORY_XYZ_MIN, dtype=deltas.dtype, device=deltas.device)
    xyz_max = torch.tensor(_HISTORY_XYZ_MAX, dtype=deltas.dtype, device=deltas.device)
    normalized = (deltas - xyz_min) / (xyz_max - xyz_min)
    return (normalized * (num_bins - 1)).round().long().clamp(0, num_bins - 1).flatten()


def fuse_history_tokens(
    prompt_ids: torch.Tensor,
    ego_history_xyz: torch.Tensor,
    config: PretrainedConfig,
) -> torch.Tensor:
    """Replace the prompt's history placeholders with the encoded ``ego_history_xyz``."""
    history_ids = encode_history_tokens(
        torch.as_tensor(ego_history_xyz, dtype=torch.float32),
        int(config.history_vocab_size),
    )
    history_ids = history_ids + int(config.traj_ids["history_id0"])
    placeholders = prompt_ids == int(config.traj_ids["history_pad"])
    if int(placeholders.sum()) != history_ids.numel():
        raise ValueError(
            f"ego_history_xyz encodes {history_ids.numel()} tokens but the prompt has "
            f"{int(placeholders.sum())} history placeholders"
        )
    return prompt_ids.masked_scatter(placeholders, history_ids)
