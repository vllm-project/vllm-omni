# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseNova-Realita streaming plan: prompt switching, segment sinks and rolling windows of a three-segment request.

The request is ``27_refa2v`` with its first three segments (end_frame 84, 169, 254): 243 frames of a 768x1344
portrait, which is 14 chunks of 17 frames plus a tail chunk carrying the last 5 frames (2 latent frames).
"""

import pytest
import torch

from vllm_omni.diffusion.models.sensenova_realita.packing import (
    ImageReferenceGeometry,
    audio_latent_num_frames,
    video_latent_num_frames,
)
from vllm_omni.diffusion.models.sensenova_realita.policy import AttentionConfig
from vllm_omni.diffusion.models.sensenova_realita.streaming import (
    GLOBAL_KEY,
    REFERENCE_KEY,
    audio_chunk_key,
    build_streaming_plan,
    chunk_key,
    prompt_key,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

NUM_FRAMES = 243
LATENT_HEIGHT, LATENT_WIDTH = 84, 48
SEGMENT_STARTS = (0, 5, 10)
PROMPT_TOKENS = (92, 95, 93)


def _plan(builder=build_streaming_plan, policy=None, geometry=ImageReferenceGeometry):
    tags = (torch.ones(1504, dtype=torch.long),) + tuple(torch.ones(n, dtype=torch.long) for n in PROMPT_TOKENS)
    return builder(
        text_token_tags=tags,
        references=[geometry(LATENT_HEIGHT, LATENT_WIDTH)],
        num_reference_audio_latents=0,
        num_latent_frames=video_latent_num_frames(NUM_FRAMES),
        latent_height=LATENT_HEIGHT,
        latent_width=LATENT_WIDTH,
        num_audio_latents=audio_latent_num_frames(NUM_FRAMES),
        segment_starts=SEGMENT_STARTS,
        policy=policy or AttentionConfig(),
    )


def test_prompt_switches_at_segment_starts():
    plan = _plan()
    assert plan.num_chunks == 15
    assert [plan.segment_index(c) for c in range(15)] == [0] * 5 + [1] * 5 + [2] * 5


def test_segment_start_reads_only_its_prompt_and_sink():
    plan = _plan()
    fixed = (GLOBAL_KEY, REFERENCE_KEY)
    assert plan.noisy_prefix_keys(0) == fixed + (prompt_key(0),)
    assert plan.noisy_prefix_keys(5) == fixed + (prompt_key(1), chunk_key(4))
    assert plan.noisy_prefix_keys(10) == fixed + (prompt_key(2), chunk_key(9))


def test_window_drops_old_video_but_keeps_audio():
    plan = _plan()
    fixed = (GLOBAL_KEY, REFERENCE_KEY, prompt_key(0))
    assert plan.noisy_prefix_keys(2) == fixed + (chunk_key(0), chunk_key(1))
    assert plan.noisy_prefix_keys(3) == fixed + (chunk_key(0), audio_chunk_key(1), chunk_key(2))


def test_matches_official_plan():
    official_streaming = pytest.importorskip("sensenova_realita.streaming")
    official_config = pytest.importorskip("sensenova_realita.config")
    official_packing = pytest.importorskip("sensenova_realita.packing")
    ours = _plan()
    theirs = _plan(
        official_streaming.build_streaming_plan,
        official_config.AttentionConfig(),
        official_packing.ImageReferenceGeometry,
    )
    for chunk in range(ours.num_chunks):
        assert ours.noisy_prefix_keys(chunk) == theirs.noisy_prefix_keys(chunk)
        assert ours.clean_prefix_keys(chunk) == theirs.clean_prefix_keys(chunk)
        assert torch.equal(ours.chunk_position_ids(chunk, chunk), theirs.chunk_position_ids(chunk, chunk))
        keys = ours.noisy_prefix_keys(chunk)
        assert torch.equal(ours.prefix_position_ids(keys, chunk), theirs.prefix_position_ids(keys, chunk))
    for segment in range(len(SEGMENT_STARTS)):
        assert torch.equal(ours.prompt_layout(segment).position_ids, theirs.prompt_layout(segment).position_ids)
    assert torch.equal(ours.reference_layout().position_ids, theirs.reference_layout().position_ids)
