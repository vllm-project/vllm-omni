# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import io

import av
import numpy as np
import pytest
import torch

from vllm_omni.diffusion.models.regenerate_ic.windowed import (
    WINDOW,
    WindowJoiner,
    copy_soundtrack,
    output_frames,
    window_starts,
)
from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes
from vllm_omni.errors import OmniClientError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("frames", [24, 120, 124, 125, 241, 242, 243, 360, 362])
def test_join_preserves_frame_indices_across_chunk_boundaries(frames):
    starts = window_starts(frames)
    if frames in (360, 362):
        assert starts == ([0, 118, 236] if frames == 360 else [0, 119, 238])
    chunks: list[torch.Tensor] = []
    join = WindowJoiner(frames, starts, chunks.append)
    for index, start in enumerate(starts):
        join.begin(index, start)
        timestamps = torch.arange(start, start + WINDOW, dtype=torch.float32)
        window = torch.stack((timestamps, torch.full_like(timestamps, index)))
        for chunk in window.reshape(1, 2, WINDOW, 1, 1).split(3, dim=2):
            join(chunk)

    timestamps, weights = torch.cat(chunks, dim=2)[0, :, :, 0, 0]
    torch.testing.assert_close(timestamps, torch.arange(frames, dtype=torch.float32))
    assert weights[0] == 0 and weights[-1] == len(starts) - 1
    assert torch.all((weights.diff() >= 0) & (weights.diff() < 0.2))
    if frames in (360, 362):
        overlap = 6 if frames == 360 else 5
        for i, start in enumerate(starts[1:]):
            expected = i + torch.arange(1, overlap + 1) / (overlap + 1)
            torch.testing.assert_close(weights[start : start + overlap], expected)


def test_output_follows_source_unless_trimming_the_pika_grid():
    for default in (None, 1, 124):
        assert output_frames(360, default, None) == 360
        assert output_frames(362, default, None) == 362
        assert output_frames(362, default, 15) == 360
    assert output_frames(362, 360, None) == 360
    for args in [(360, 240, None), (362, 362, 15), (360, None, 16)]:
        with pytest.raises(OmniClientError):
            output_frames(*args)


def _audio_packets(data):
    with av.open(io.BytesIO(data)) as container:
        assert container.streams.audio[0].start_time == 0
        return [(p.pts * p.time_base, bytes(p)) for p in container.demux(audio=0) if p.pts is not None]


def test_copy_soundtrack_preserves_aac_priming_and_silent_inputs(tmp_path):
    frames = np.zeros((24, 16, 16, 3), dtype=np.uint8)
    audio = np.sin(np.arange(32000) * 0.1).astype(np.float32)
    source = tmp_path / "source.mp4"
    source.write_bytes(mux_video_audio_bytes(frames, audio, fps=24, audio_sample_rate=32000))
    refined = mux_video_audio_bytes(255 - frames, fps=24)

    expected = _audio_packets(source.read_bytes())
    assert expected[0][0] < 0
    result = copy_soundtrack(refined, source, 24)
    assert _audio_packets(result) == expected
    with av.open(io.BytesIO(result)) as container:
        assert container.streams.video[0].frames == 24
        assert next(container.decode(video=0)).to_ndarray(format="rgb24").mean() > 245

    source.write_bytes(mux_video_audio_bytes(frames, fps=24))
    assert copy_soundtrack(refined, source, 24) == refined


def test_trimming_pika_alignment_ends_aac_at_exactly_fifteen_seconds(tmp_path):
    frames = np.zeros((362, 16, 16, 3), dtype=np.uint8)
    audio = np.sin(np.arange(round(362 * 32000 / 24)) * 0.1).astype(np.float32)
    source = tmp_path / "aligned.mp4"
    source.write_bytes(mux_video_audio_bytes(frames, audio, fps=24, audio_sample_rate=32000))
    refined = mux_video_audio_bytes(frames[:360], fps=24)

    result = copy_soundtrack(refined, source, 360)
    assert _audio_packets(result) == [(pts, data) for pts, data in _audio_packets(source.read_bytes()) if pts < 15]
    with av.open(io.BytesIO(result)) as container:
        assert container.duration == 15 * av.time_base
        assert all(stream.duration * stream.time_base == 15 for stream in container.streams)


@pytest.mark.parametrize("count", [96, 360, 362])
def test_one_request_one_mp4_with_the_original_track(monkeypatch, tmp_path, count):
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.regenerate_ic import pipeline as ic
    from vllm_omni.diffusion.models.regenerate_ic import windowed
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3.encoder_processing import prepare_encoder_inputs

    source = tmp_path / "draft.mp4"
    rgb = np.broadcast_to((np.arange(count) % 220).astype(np.uint8)[:, None, None, None], (count, 32, 64, 3))
    audio = np.sin(np.arange(round(count * 32000 / 24)) * 0.1).astype(np.float32)
    source.write_bytes(mux_video_audio_bytes(rgb, audio, fps=24, audio_sample_rate=32000))
    with pytest.raises(OmniClientError, match="1344x768"):
        windowed.source_frame_count(source)
    monkeypatch.setattr(windowed, "SOURCE_SIZE", (64, 32))
    monkeypatch.setattr(ic, "resolve_ic_output_size", lambda _: (64, 32))
    pipeline = object.__new__(ic.RegenerateH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.load_vae_decoder = True
    pipeline.od_config = SimpleNamespace()
    pipeline.video_vae = SimpleNamespace(chunk_value_range=(0.0, 1.0))
    pipeline.default_audio_shift = 3.0
    pipeline._regenerate = SimpleNamespace(video_shift=12.0, check_request=lambda _: 3)
    pipeline._release_stage_cache = lambda: None
    pipeline._prepare_refinement_inputs = lambda inputs, *_args, **_kwargs: inputs
    windows = []

    def prepare(raw, sampling, *, refine_source_video):
        assert refine_source_video and sampling.num_frames == WINDOW
        assert "duration" not in sampling.extra_args
        prepared = prepare_encoder_inputs(raw, sampling, task="ref2va", refine_source_video=True)
        assert prepared.condition_labels == [("video", 1)]
        assert not prepared.media.videos and prepared.media.audio_edit is None
        windows.append(prepared.media.video_edit)
        return prepared, None

    def refine(prepared, push):
        for chunk in prepared.media.video_edit.split(7):
            push(chunk.float().permute(3, 0, 1, 2).unsqueeze(0) / 255)

    pipeline._prepare_local_conditioning = prepare
    pipeline._refine_window = refine
    extra = {"output_size": "3840x2160"}
    params = OmniDiffusionSamplingParams(num_frames=124, fps=24, extra_args=extra)
    prompt = {"prompt": "fox", "multi_modal_data": {"source_video": str(source)}}
    batch = DiffusionRequestBatch([OmniDiffusionRequest(prompt=prompt, sampling_params=params, request_id="ic")])
    result = pipeline.forward(batch)
    assert params.num_frames == 124 and params.extra_args == {"output_size": "3840x2160"}
    assert prompt["multi_modal_data"] == {"source_video": str(source)}
    assert result.output.frame_counts == [count]
    if count < WINDOW:
        assert torch.equal(windows[0][count:], windows[0][count - 1].expand_as(windows[0][count:]))
    else:
        overlap = 6 if count == 360 else 5
        assert len(windows) == 3
        for left, right in zip(windows, windows[1:]):
            assert torch.equal(left[-overlap:], right[:overlap])
    assert _audio_packets(result.output.video) == _audio_packets(source.read_bytes())
    with av.open(io.BytesIO(result.output.video)) as container:
        assert container.streams.video[0].frames == count
        assert container.streams.video[0].average_rate == 24


def test_invalid_packet_after_valid_mp4_header_is_a_client_error(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from vllm_omni.diffusion.models.regenerate_ic import windowed

    reader = MagicMock()
    reader.__next__.side_effect = av.InvalidDataError(1094995529, "invalid packet")
    container = MagicMock()
    container.__enter__.return_value.decode.return_value = reader
    monkeypatch.setattr(av, "open", lambda *args, **kwargs: container)
    with pytest.raises(OmniClientError, match="could not decode"):
        next(windowed.source_windows(tmp_path / "clip.mp4", [0], WINDOW))
