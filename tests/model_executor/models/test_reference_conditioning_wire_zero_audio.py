# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Video-only conditioning remains valid after a stage-wire round trip."""

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence_ref2va_blocks
from vllm_omni.model_executor.models.minimax_h3.conditioning import (
    MiniMaxH3EncoderConditioning,
    MiniMaxH3EncoderMediaConditioning,
    MiniMaxH3TextConditioning,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_video_reference_without_audio_round_trips_into_packed_layout():
    block = {"kind": "video", "ref_audio_t": 0, "latent_t": 4, "latent_h": 4, "latent_w": 4}
    text = MiniMaxH3TextConditioning(torch.ones(2, 5120, dtype=torch.bfloat16), torch.zeros(2, dtype=torch.int64))
    media = MiniMaxH3EncoderMediaConditioning(
        task="ref2va",
        height=64,
        width=64,
        num_frames=17,
        latent_t=4,
        audio_t=4,
        visual_condition=torch.ones(16, 96),
        visual_condition_shapes=((4, 4, 4),),
        ref_blocks=(block,),
    )
    original = MiniMaxH3EncoderConditioning.from_components(text, media)
    decoded = MiniMaxH3EncoderConditioning.from_omni_payload(original.to_omni_payload())
    layout = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=2,
        latent_t=4,
        latent_h=4,
        latent_w=4,
        audio_t=4,
        ref_blocks=decoded.ref_blocks,
    )
    assert decoded.ref_blocks == (block,)
    assert layout
    assert torch.equal(decoded.visual_condition, original.visual_condition)
