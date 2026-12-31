# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Local edit semantics for the MAGI-2 joint sampler."""

from __future__ import annotations

import subprocess
import wave
from dataclasses import replace

import numpy as np
import pytest
import torch

from vllm_omni.diffusion.models.magi2.configuration import MAGI2_GENERATION_CONFIG as CFG
from vllm_omni.diffusion.models.magi2.data_proxy import (
    Magi2References,
    Magi2Sequence,
    sinusoidal_embedding_1d,
)
from vllm_omni.diffusion.models.magi2.editing import (
    EditInputs,
    EditRegion,
    LatentEdit,
    RestoreSource,
    StreamEdit,
    audio_mask,
    read_audio,
    read_video,
    video_masks,
)
from vllm_omni.diffusion.models.magi2.references import ffmpeg_exe
from vllm_omni.diffusion.models.magi2.sampler import denoise
from vllm_omni.errors import OmniClientError

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("bad", [[], True, [0, False], float("nan"), float("inf"), [[1], [0, 1]], -0.1, 1.1, "mask"])
def test_reject_bad_masks(bad):
    with pytest.raises(OmniClientError):
        video_masks(bad, (3, 2, 3))
    with pytest.raises(OmniClientError):
        audio_mask(bad, 2)


def test_inputs_and_sources():
    assert EditInputs.parse({}) is None
    with pytest.raises(OmniClientError, match="require"):
        EditInputs.parse({"source_video": "x"})
    with pytest.raises(OmniClientError, match="audio_noise_mask"):
        EditInputs.parse({"source_audio": "x", "video_noise_mask": 1})
    with pytest.raises(OmniClientError, match="source_video"):
        read_video(None, (2, 2, 2))
    with pytest.raises(OmniClientError, match="source_audio"):
        read_audio(EditInputs(None, None, None, 0), 2)
    with pytest.raises(OmniClientError, match="joint stereo"):
        audio_mask([[0, 1], [1, 0]], 2)
    with pytest.raises(OmniClientError, match="flat tokens"):
        video_masks([0, 1], (2, 2, 2))


def test_causal_temporal_mask_and_area_reduction():
    # Singleton frame zero, two groups of four and the host's repeated last frame.
    x = torch.zeros(10, 4, 6)
    x[0, 0, 0] = 1
    x[4, 2:, 2:4] = 0.5
    x[5, :2, 4:] = 1
    x[9, 2:, 4:] = 0.25
    mask, raw = video_masks(x, (3, 2, 3))
    assert torch.equal(raw, x)
    assert mask[0, 0, 0] == 0.25 and mask[1, 1, 1] == 0.5
    assert mask[2, 0, 2] == 1 and mask[2, 1, 2] == 0.25 and mask.count_nonzero() == 4
    assert torch.equal(video_masks(x[:5], (3, 2, 3))[0][-1], mask[1])
    assert video_masks(0, (1, 2, 3))[0].count_nonzero() == 0
    assert video_masks(torch.ones((2, 3)), (1, 2, 3))[0].sum() == 6


def test_exact_grid_and_flat_token_order():
    grid = torch.zeros(3, 2, 3)
    grid[1, 1, 2] = 1
    for x in [grid, grid.flatten()]:
        tokens, frames = video_masks(x, (3, 2, 3))
        assert torch.equal(tokens, grid)
        assert frames.shape == (10, 2, 3)
        assert frames[:, 1, 2].tolist() == [0, 1, 1, 1, 1, 0, 0, 0, 0, 0]


def test_half_rate_mask_includes_every_decoded_frame_and_ignores_excess():
    cfg = replace(CFG, fps=12.5)
    mask = torch.zeros(10, 2, 2)
    mask[8, 0, 1] = 0.5
    mask[9] = 1
    tokens, frames = video_masks(mask, (3, 2, 2), cfg)
    assert torch.equal(frames, mask[:9])
    assert tokens.count_nonzero() == 1 and tokens[2, 0, 1] == 0.5
    assert torch.equal(video_masks(tokens, (3, 2, 2), cfg)[1][5:], tokens[2:].expand(4, 2, 2))
    assert video_masks(1, (1, 2, 2), cfg)[1].shape == (1, 1, 1)


def test_native_token_timestep_and_unmodified_text_and_padding():
    sequence = Magi2Sequence(
        CFG,
        grid=(2, 1, 2),
        audio_len=2,
        text=torch.ones(1, 5120),
        refs=Magi2References(),
        device="cpu",
        world_size=8,
    )
    vt, at = torch.tensor([0.0, 1.0, 0.25, 0.5]), torch.tensor([1.0, 0.0])

    def model(x, text, coords, modality, times, valid):
        torch.testing.assert_close(times[:7], sinusoidal_embedding_1d(64, torch.cat([vt, at, torch.zeros(1)])))
        assert times[7:].count_nonzero() == 0
        return torch.zeros_like(x)

    sequence.forward(model, torch.zeros(48, 2, 1, 2), vt, torch.zeros(2, 64), at)


def test_edit_sampler_blends_input_but_keeps_source_and_full_generation_exact():
    clean = torch.full((1, 1, 1, 3), 2.0)
    x = torch.full_like(clean, 10.0)
    sound = torch.full((3, 1), 8.0)
    mask = torch.tensor([0, 0.301, 1.0])
    v = StreamEdit.create(clean, mask.reshape(1, 1, 1, 3), "cpu")
    a = StreamEdit.create(torch.zeros_like(sound), mask[:, None], "cpu")
    seen = []

    def velocity(video, vt, audio, at):
        seen.append(vt.clone())
        assert video.flatten()[0] == 2 and audio[0] == 0
        assert vt[0] == 0 and at[0] == 0
        if len(seen) == 1:
            assert video.flatten()[1] == 2 + 8 * 78 / 256
            assert vt[1] == 78 / 256 and at[1] == 78 / 256
        return torch.ones_like(video), torch.ones_like(audio)

    for steps in (1, 4):
        seen.clear()
        result, pcm = denoise(
            velocity,
            video=x,
            audio=sound,
            first_frame=None,
            steps=steps,
            video_shift=7,
            audio_shift=3,
            edit=LatentEdit(v, a),
        )
        assert len(seen) == steps and result.flatten()[0] == 2 and pcm[0] == 0
        assert result.flatten()[-1].item() == pytest.approx(9)
        assert pcm[-1].item() == pytest.approx(7)
        if steps == 1:
            assert result.flatten()[1].item() == pytest.approx(2 + 7 * 78 / 256 * 0.301)
    assert x.eq(10).all() and sound.eq(8).all() and clean.eq(2).all()


def test_subtoken_restore_preserves_only_protected_pixels_and_audio_samples():
    source = np.full((6, 4, 4, 3), 75, np.uint8)
    frame_mask = torch.zeros((6, 4, 4))
    frame_mask[2, 1, 1] = 1
    pcm = np.full((1536, 2), 0.25, np.float32)
    kept = RestoreSource(source, frame_mask, pcm, torch.tensor([1, 0]))
    video = np.zeros_like(source)
    audio = np.zeros((2048, 2), np.float32)
    kept.restore(video, audio)
    assert (video == 0).sum() == 3 and video[2, 1, 1, 0] == 0
    assert (audio[:1024] == 0).all() and (audio[1024:1536] == 0.25).all() and (audio[1536:] == 0).all()


def test_inner_feather_keeps_source_and_center_exact_and_tracks_moving_edges():
    for bad in (True, -1, 0.5, "3"):
        with pytest.raises(OmniClientError, match="edit_feather_px"):
            EditInputs.parse({"video_noise_mask": 0}, bad)
    with pytest.raises(OmniClientError, match="requires video_noise_mask"):
        EditInputs.parse({"audio_noise_mask": 0}, 3)
    inputs = EditInputs.parse({"video_noise_mask": 0, "source_video": "unused"}, 3)
    assert inputs.feather_px == 3
    source = np.zeros((4, 1, 6, 3), np.uint8)
    mask = torch.ones(4, 1, 6)
    mask[:2, :, 0] = 0
    mask[2, :, -1] = 0
    video = np.full_like(source, 200)
    RestoreSource(source, mask, feather_px=inputs.feather_px).restore(video, np.zeros((0, 2)))
    assert video[0, 0, :, 0].tolist() == [0, 31, 100, 169, 200, 200]
    np.testing.assert_array_equal(video[0], video[1])
    np.testing.assert_array_equal(video[2], video[0, :, ::-1])
    assert (video[3] == 200).all()


def test_actual_media_io_target_grid_and_raw_audio(tmp_path):
    path = tmp_path / "short.mp4"
    subprocess.run(
        [
            ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=48x32:rate=25:duration=0.16",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            str(path),
        ],
        check=True,
    )
    frames = read_video(path, (2, 2, 2))
    assert frames.shape == (6, 32, 32, 3)
    np.testing.assert_array_equal(frames[-1], frames[3])
    half_rate = read_video(path, (2, 2, 2), replace(CFG, fps=12.5))
    assert half_rate.shape == (5, 32, 32, 3)
    np.testing.assert_array_equal(half_rate[-1], half_rate[1])
    with pytest.raises(OmniClientError, match="no audio"):
        read_audio(EditInputs(path, None, None, 0), 2)
    audio = tmp_path / "raw.wav"
    with wave.open(str(audio), "wb") as out:
        out.setparams((2, 2, 44100, 1600, "NONE", ""))
        out.writeframes(np.full((1600, 2), 8192, "<i2").tobytes())
    y = read_audio(EditInputs(None, audio, None, 0), 2)
    assert y.shape == (1600, 2)
    np.testing.assert_array_equal(y, np.float32(0.25))


@pytest.mark.parametrize(
    "bad",
    [
        None,
        True,
        [0, 0, 32],
        [1.0, 0, 32, 32],
        [False, 0, 32, 32],
        [0, 0, 0, 32],
        [-1, 0, 8, 8],
        [30, 0, 3, 4],
        [0, 16, 16, 17],
    ],
)
def test_edit_region_validation(bad):
    with pytest.raises(OmniClientError, match="edit_region"):
        EditRegion.parse(bad, (32, 32))


def test_crop_uses_native_portrait_grid_and_restores_output_canvas():
    assert EditRegion.parse([16, 16, 300, 400], (896, 512)).model_size == (624, 832)
    region = EditRegion.parse([384, 64, 416, 560], (1280, 720))
    assert region.model_size == (832, 1120)
    assert region.content == (0, 0, 832, 1120)
    source = np.full((2, 720, 1280, 3), 21, np.uint8)
    source[:, 64:624, 384:800] = 60
    pixels = region.encode_pixels(source[:1])
    assert pixels.shape == (1, 1120, 832, 3)
    assert np.all(pixels == 60)
    mask = torch.tensor([[[1, 1], [0, 1]]])
    matte = torch.tensor([[[1, 0], [1, 0.5]], [[0, 1], [1, 1]]])
    original = source.copy()
    restore = RestoreSource(source, mask, region=region, matte=matte)
    result = restore.restore(np.full((2, 1120, 832, 3), 180, np.uint8), np.zeros((0, 2)))
    original[0, 64:344, 384:592] = 180
    original[0, 344:624, 592:800] = 120
    original[1, 64:624, 592:800] = 180
    np.testing.assert_array_equal(result, original)


def test_mask_and_crop_share_padding_on_an_unusual_aspect_ratio():
    region = EditRegion.parse([3, 5, 80, 8], (96, 32))
    video = np.full((1, 32, 96, 3), 15, np.uint8)
    region.view(video[0])[:] = 55
    encoded = region.encode_pixels(video)
    assert np.all(encoded == 55)
    x, y, w, h = region.content
    assert y > 0 and x == 0
    width, height = region.model_size
    mask = region.model_mask(torch.ones(2, height // 16, width // 16))
    assert mask.sum().item() == 2 * (w // 16) * (h // 16)
    assert mask[:, y // 16 : (y + h) // 16].eq(1).all()
    encoded[:] = 0
    encoded[:, y : y + h, x : x + w] = 121
    assert (region.project(encoded[0]) == 121).all()


def test_region_requires_source_and_mask_and_rejects_bad_mattes():
    region = EditRegion.parse([0, 0, 16, 16], (32, 32))
    for data in ({"video_noise_mask": 1}, {"source_video": "file", "audio_noise_mask": 0}):
        with pytest.raises(OmniClientError, match="edit_region"):
            EditInputs.parse(data, region=region)
    for mask in ({"noise": 1}, {"noise": 1, "alpha": None}, {"noise": 1, "alpha": [[0]], "crop": True}):
        with pytest.raises(OmniClientError, match="noise and alpha"):
            EditInputs.parse({"video_noise_mask": mask})
    for alpha in ([1], [[1.2]], [[float("inf")]]):
        inputs = EditInputs.parse({"source_video": "unused", "video_noise_mask": {"noise": 1, "alpha": alpha}})
        with pytest.raises(OmniClientError, match="alpha"):
            RestoreSource().video_condition(inputs, (2, 1, 1), False)
