# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import fcntl
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors.torch import load_file
from vllm.inputs import EmbedsPrompt


def build_replay_prompt(prefix_embeddings: torch.Tensor, generated_token_ids: Sequence[int]) -> EmbedsPrompt:
    """Build a teacher-forced Talker prompt from a saved rollout."""
    if prefix_embeddings.ndim != 2 or prefix_embeddings.numel() == 0 or not prefix_embeddings.is_floating_point():
        raise ValueError("prefix_embeddings must be a non-empty floating-point [P, H] tensor")

    token_ids = list(generated_token_ids)
    if not token_ids or any(type(token_id) is not int or not 0 <= token_id < 6761 for token_id in token_ids):
        raise ValueError("generated_token_ids must contain CosyVoice3 token IDs in [0, 6761)")

    prefix = prefix_embeddings.detach().cpu()
    prefix_len, hidden_size = prefix.shape
    return EmbedsPrompt(
        prompt_token_ids=[0] * prefix_len + token_ids,
        prompt_embeds=torch.cat((prefix, prefix.new_zeros((len(token_ids), hidden_size)))),
        prompt_is_token_ids=[False] * prefix_len + [True] * len(token_ids),
    )


def load_replay_trajectory(path: str | Path) -> dict[str, torch.Tensor]:
    """Read a rollout under the shared lock when its writer uses one."""
    try:
        lock = open(f"{path}.lock", "rb")
    except FileNotFoundError:
        return load_file(str(path))
    with lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        return load_file(str(path))
