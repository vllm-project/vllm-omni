# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Host-side layout of the Thinker audio encoder."""

import pytest
import torch
from vllm.model_executor.models.vision import AttentionBackendEnum

from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import Qwen3OmniMoeAudioEncoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_chunk_layout_matches_the_three_stride_two_convolutions():
    encoder = Qwen3OmniMoeAudioEncoder.__new__(Qwen3OmniMoeAudioEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.n_window = 50
    encoder.n_window_infer = 400
    encoder.conv2d1 = torch.nn.Conv2d(1, 1, 3, 2, padding=1)
    encoder.attn_backend = AttentionBackendEnum.TORCH_SDPA
    lengths = [100, 1, 9, 237]

    metadata = encoder.prepare_encoder_metadata(lengths)

    chunks = metadata["chunk_lengths"]
    assert chunks == [100, 1, 9, 100, 100, 37]
    frames = []
    for length in chunks:
        mel = torch.zeros(1, 1, length, 1)
        for _ in range(3):
            mel = encoder.conv2d1(mel)
        frames.append(mel.shape[2])
    grid = torch.zeros(len(chunks), max(frames), dtype=torch.bool)
    for row, count in zip(grid, frames, strict=True):
        row[:count] = True
    assert torch.equal(metadata["valid_index"], grid.flatten().nonzero().flatten())
    assert sum(metadata["aftercnn_lens"]) == sum(frames)
