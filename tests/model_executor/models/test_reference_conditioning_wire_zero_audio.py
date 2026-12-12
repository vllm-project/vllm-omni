# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence_ref2va_blocks
from vllm_omni.model_executor.models.minimax_h3.conditioning import (
    MiniMaxH3EncoderConditioning,
    MiniMaxH3EncoderMediaConditioning,
    MiniMaxH3TextConditioning,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("kind", ["audio", "video", "video_audio"])
def test_zero_audio_reference_round_trips_into_packed_layout(kind):
    block = {"kind": kind, "ref_audio_t": 0}
    visual_rows = 0
    if kind != "audio":
        block.update(latent_t=4, latent_h=4, latent_w=4)
        visual_rows = 16
    text = MiniMaxH3TextConditioning(torch.ones(2, 5120, dtype=torch.bfloat16), torch.zeros(2, dtype=torch.int64))
    media = MiniMaxH3EncoderMediaConditioning(
        task="ref2va",
        height=64,
        width=64,
        num_frames=17,
        latent_t=4,
        audio_t=4,
        visual_condition=torch.ones(visual_rows, 96) if visual_rows else None,
        visual_condition_shapes=((4, 4, 4),) if visual_rows else (),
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
    torch.testing.assert_close(layout["audio_update_mask"], torch.ones(8, dtype=torch.bool))
    torch.testing.assert_close(layout["update_mask"], torch.tensor([False] * visual_rows + [True] * 16))
    torch.testing.assert_close(decoded.visual_condition, original.visual_condition, rtol=0, atol=0)
