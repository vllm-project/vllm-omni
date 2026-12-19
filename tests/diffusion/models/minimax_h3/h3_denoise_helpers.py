# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared test helpers for MiniMax-H3 denoise-loop unit tests."""

import torch

from vllm_omni.diffusion.models.minimax_h3.denoise_loop import MiniMaxH3DenoiseBranch


def make_branch(
    *,
    video_targets: int = 3,
    video_cond: int = 0,
    audio_targets: int = 2,
    audio_cond: int = 0,
    text: int = 2,
    pad: int = 1,
) -> MiniMaxH3DenoiseBranch:
    """Build a minimal CPU ``MiniMaxH3DenoiseBranch`` for unit tests."""
    video = video_targets + video_cond
    audio = audio_targets + audio_cond
    used = text + video + audio
    seq_len = used + pad
    update = torch.tensor([True] * video_targets + [False] * video_cond, dtype=torch.bool)
    audio_update = torch.tensor([True] * audio_targets + [False] * audio_cond, dtype=torch.bool)
    packed = {
        "seq_len": seq_len,
        "text_pos": torch.arange(0, text, dtype=torch.long),
        "img_pos": torch.arange(text, text + video, dtype=torch.long),
        "audio_pos": torch.arange(text + video, used, dtype=torch.long),
        "update_mask": update,
        "audio_update_mask": audio_update,
        "cu_seqlens": torch.tensor([0, used, seq_len], dtype=torch.int32),
        "img_position_ids": torch.zeros(seq_len, 3, dtype=torch.long),
        "latent_grid": torch.tensor([1, 1, max(video, 1)]),
        "video_row_start": text,
    }
    return MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=torch.zeros(text, 4),
        token_tags=torch.zeros(seq_len, dtype=torch.long),
        device=torch.device("cpu"),
    )
