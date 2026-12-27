# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for Qwen3-Omni interleaved audio-in-video M-RoPE positions."""

from types import SimpleNamespace

import numpy as np
import pytest

from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeThinkerForConditionalGeneration as Thinker,
)
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeThinkerMultiModalProcessor as Processor,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

AUDIO_TOKEN_ID = 10
VIDEO_TOKEN_ID = 20
POSITION_ID_PER_SECONDS = 13


def _make_config() -> SimpleNamespace:
    return SimpleNamespace(
        audio_token_id=AUDIO_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        audio_start_token_id=30,
        audio_end_token_id=31,
        vision_config=SimpleNamespace(spatial_merge_size=2),
        position_id_per_seconds=POSITION_ID_PER_SECONDS,
    )


@pytest.mark.parametrize("seconds", [10.0, 16.0, 20.0, 20.02, 45.5])
@pytest.mark.parametrize("start_idx", [0, 100, 10_000_000])
def test_interleaved_positions_match_prompt_order_for_fractional_intervals(
    seconds: float,
    start_idx: int,
) -> None:
    t, h, w = 16, 6, 10
    second_per_grid = 2 / (32 / seconds)
    audio_len = int(seconds * POSITION_ID_PER_SECONDS)
    config = _make_config()

    tokens = Processor.get_updates_use_audio_in_video(None, config, audio_len, [t, h * 2, w * 2], second_per_grid)
    positions, total_tokens = Thinker._compute_interleaved_positions(
        None,
        start_idx,
        {
            "grid_t": t,
            "grid_h": h,
            "grid_w": w,
            "t_factor": second_per_grid * POSITION_ID_PER_SECONDS,
            "second_per_grid_ts": second_per_grid,
            "position_id_per_seconds": POSITION_ID_PER_SECONDS,
            "placeholder_len": len(tokens),
        },
    )

    inner_tokens = np.array(tokens[1:-1])
    assert total_tokens == len(inner_tokens)
    t_idx, h_idx, w_idx = np.indices((t, h, w)).reshape(3, -1)
    expected = np.empty((3, len(inner_tokens)), dtype=np.int64)
    expected[:, inner_tokens == VIDEO_TOKEN_ID] = (
        np.stack([(t_idx * second_per_grid * POSITION_ID_PER_SECONDS).astype(np.int64), h_idx, w_idx]) + start_idx
    )
    expected[:, inner_tokens == AUDIO_TOKEN_ID] = np.arange(audio_len, dtype=np.int64) + start_idx

    np.testing.assert_array_equal(positions, expected)


def test_interleaved_positions_exact_boundary_tie_and_tails() -> None:
    # Exact integer frame interval (13.0): video at t=13.0 precedes audio 13.
    config = _make_config()
    t, h, w = 3, 1, 1
    second_per_grid = 1.0
    audio_len = 40  # extends beyond last video timestamp (26.0)
    tokens = Processor.get_updates_use_audio_in_video(None, config, audio_len, [t, h * 2, w * 2], second_per_grid)
    positions, total_tokens = Thinker._compute_interleaved_positions(
        None,
        5,
        {
            "grid_t": t,
            "grid_h": h,
            "grid_w": w,
            "t_factor": second_per_grid * POSITION_ID_PER_SECONDS,
            "placeholder_len": len(tokens),
        },
    )
    inner_tokens = np.array(tokens[1:-1])
    assert total_tokens == t * h * w + audio_len
    video_positions = np.flatnonzero(inner_tokens == VIDEO_TOKEN_ID)
    np.testing.assert_array_equal(positions[0, video_positions], np.array([5, 18, 31]))
    np.testing.assert_array_equal(
        positions[0, inner_tokens == AUDIO_TOKEN_ID],
        np.arange(audio_len, dtype=np.int64) + 5,
    )

    # Zero audio tokens: video-only tail.
    vid_only_pos, vid_only_total = Thinker._compute_interleaved_positions(
        None,
        7,
        {
            "grid_t": 2,
            "grid_h": 2,
            "grid_w": 2,
            "t_factor": 16.25,
            "placeholder_len": 2 * 2 * 2 + 2,
        },
    )
    assert vid_only_total == 8
    np.testing.assert_array_equal(vid_only_pos[0], np.array([7, 7, 7, 7, 23, 23, 23, 23], dtype=np.int64))


def test_interleaved_positions_fractional_boundary_places_audio_before_video() -> None:
    # Frame 1 sits at 16.25: audio token 16 must precede frame 1, not follow it.
    positions, total_tokens = Thinker._compute_interleaved_positions(
        None,
        0,
        {
            "grid_t": 2,
            "grid_h": 1,
            "grid_w": 1,
            "t_factor": 16.25,
            "placeholder_len": 2 + 18 + 2,
        },
    )
    assert total_tokens == 20
    # Index 0: video frame 0 (t=0, h=0, w=0); indices 1..17: audio 0..16;
    # index 18: video frame 1 (t=16, h=0, w=0); index 19: audio 17.
    np.testing.assert_array_equal(positions[:, 17], np.array([16, 16, 16]))
    np.testing.assert_array_equal(positions[:, 18], np.array([16, 0, 0]))
    np.testing.assert_array_equal(positions[:, 19], np.array([17, 17, 17]))


def test_interleaved_positions_integer_boundary_float_associativity() -> None:
    """Frame 7 at second_per_grid=2/13, rate=13 gives (7*(2/13))*13 = 14.000000000000002.

    The processor and position builder must share the same multiplication order so
    audio token 14 precedes video frame 7 on both paths instead of disagreeing with
    7 * ((2 / 13) * 13) == 14.0.
    """
    config = _make_config()
    t, h, w = 8, 1, 1
    second_per_grid = 2.0 / 13.0
    audio_len = 18

    tokens = Processor.get_updates_use_audio_in_video(None, config, audio_len, [t, h * 2, w * 2], second_per_grid)
    positions, total_tokens = Thinker._compute_interleaved_positions(
        None,
        0,
        {
            "grid_t": t,
            "grid_h": h,
            "grid_w": w,
            "t_factor": second_per_grid * POSITION_ID_PER_SECONDS,
            "second_per_grid_ts": second_per_grid,
            "position_id_per_seconds": POSITION_ID_PER_SECONDS,
            "placeholder_len": len(tokens),
        },
    )

    inner_tokens = np.array(tokens[1:-1])
    assert total_tokens == len(inner_tokens)
    t_idx, h_idx, w_idx = np.indices((t, h, w)).reshape(3, -1)
    expected = np.empty((3, len(inner_tokens)), dtype=np.int64)
    expected[:, inner_tokens == VIDEO_TOKEN_ID] = np.stack(
        [(t_idx * second_per_grid * POSITION_ID_PER_SECONDS).astype(np.int64), h_idx, w_idx]
    )
    expected[:, inner_tokens == AUDIO_TOKEN_ID] = np.arange(audio_len, dtype=np.int64)

    # Confirm audio token 14 lands immediately before video frame 7.
    assert inner_tokens[21] == AUDIO_TOKEN_ID
    assert inner_tokens[22] == VIDEO_TOKEN_ID
    np.testing.assert_array_equal(positions, expected)
