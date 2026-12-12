# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.minimax_h3 import encoder_processing, reference_video

pytestmark = [pytest.mark.cpu, pytest.mark.core_model, pytest.mark.diffusion]


@dataclass
class _Sampling:
    extra_args: dict[str, object]


def _descriptor_item(tmp_path, has_sidecar=True):
    media = (
        {"rgb_path": str(tmp_path / "prepared.rgb"), "frame_count": 2}
        if has_sidecar
        else {"prepared_path": str(tmp_path / "prepared.mp4")}
    )
    return {
        "original_path": "source.mp4",
        "input_has_audio": False,
        "width": 2,
        "height": 2,
        "start_time_seconds": 0.0,
        "duration_seconds": 2.0,
        "audio_duration_seconds": 2.0,
        **media,
    }


@pytest.mark.parametrize("has_sidecar", [False, True])
def test_prepared_reference_descriptor_round_trips_exclusive_format(tmp_path, has_sidecar):
    item = _descriptor_item(tmp_path, has_sidecar)
    encoded = reference_video.serialize_prepared_reference_videos([item], str(tmp_path))
    assert reference_video.deserialize_prepared_reference_videos(encoded) == (str(tmp_path), [item])


@pytest.mark.parametrize("has_sidecar,invalid", [(False, "width"), (True, "frame_count"), (True, "mixed")])
def test_prepared_reference_descriptor_rejects_invalid_format(tmp_path, has_sidecar, invalid):
    item = _descriptor_item(tmp_path, has_sidecar)
    if invalid == "mixed":
        item["prepared_path"] = "prepared.mp4"
    else:
        del item[invalid]
    message = "exactly one media path" if invalid == "mixed" else "invalid MiniMax H3"
    with pytest.raises(ValueError, match=message):
        reference_video.serialize_prepared_reference_videos([item], str(tmp_path))
    payload = json.dumps({"artifact_dir": str(tmp_path), "videos": [item]})
    with pytest.raises(ValueError, match="invalid MiniMax H3"):
        reference_video.deserialize_prepared_reference_videos(payload)


def test_prepared_rgb_sidecar_validates_exact_size(tmp_path):
    item = _descriptor_item(tmp_path)
    expected = np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3)
    expected.tofile(item["rgb_path"])
    np.testing.assert_array_equal(reference_video.load_prepared_rgb_frames(item), expected)
    with open(item["rgb_path"], "ab") as output:
        output.write(b"x")
    with pytest.raises(OmniClientError, match="expected 24"):
        reference_video.load_prepared_rgb_frames(item)


@pytest.mark.parametrize("has_sidecar,request_override", [(True, False), (False, True)])
def test_reused_descriptor_selects_frames_independently_of_request_option(
    monkeypatch, tmp_path, has_sidecar, request_override
):
    item = _descriptor_item(tmp_path, has_sidecar)
    rgb = np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3)
    decoded = np.full_like(rgb, 123)
    if has_sidecar:
        rgb.tofile(item["rgb_path"])
    else:
        Path(item["prepared_path"]).touch()
    monkeypatch.setattr(encoder_processing, "load_video_frames", lambda path: decoded)
    monkeypatch.setattr(encoder_processing, "resolve_minimax_h3_shape", lambda *args: (32, 32, 96, 27, 160))
    result = encoder_processing.prepare_encoder_inputs(
        {"prompt": "reference clip", "multi_modal_data": {"video": "source.mp4"}},
        _Sampling({"task": "ref2va", reference_video.MINIMAX_H3_REFERENCE_VIDEO_DECODE_REUSE_KEY: request_override}),
        prepared_reference_videos=[item],
    )
    expected = rgb if has_sidecar else decoded
    np.testing.assert_array_equal(result.media.videos[0].numpy(), expected)
    np.testing.assert_array_equal(result.qwen_videos[0][0], expected[:1])
    assert result.video_timestamps == [[0.0]]


@pytest.mark.parametrize("invalid,message", [("mixed", "exactly one media path"), ("truncated", "expected 24")])
def test_invalid_prepared_descriptor_does_not_fall_back_to_decode(monkeypatch, mocker, tmp_path, invalid, message):
    item = _descriptor_item(tmp_path)
    Path(item["rgb_path"]).write_bytes(b"truncated" if invalid == "truncated" else bytes(24))
    if invalid == "mixed":
        item["prepared_path"] = "prepared.mp4"
    decode = mocker.patch.object(encoder_processing, "load_video_frames")
    monkeypatch.setattr(encoder_processing, "resolve_minimax_h3_shape", lambda *args: (32, 32, 96, 27, 160))
    with pytest.raises(OmniClientError, match=message):
        encoder_processing.prepare_encoder_inputs(
            {"prompt": "reference clip", "multi_modal_data": {"video": "source.mp4"}},
            _Sampling({"task": "ref2va"}),
            prepared_reference_videos=[item],
        )
    decode.assert_not_called()


@pytest.mark.parametrize("value", [None, 0, "true"])
def test_request_reuse_option_rejects_non_booleans(value):
    with pytest.raises(OmniClientError, match="reference_video_decode_reuse must be a boolean"):
        encoder_processing.prepare_encoder_inputs(
            {"prompt": "reference clip", "multi_modal_data": {"video": "not-decoded.mp4"}},
            _Sampling({"task": "ref2va", reference_video.MINIMAX_H3_REFERENCE_VIDEO_DECODE_REUSE_KEY: value}),
        )


def test_request_reuse_option_requires_ref2va():
    with pytest.raises(OmniClientError, match="requires the ref2va task"):
        encoder_processing.prepare_encoder_inputs(
            "text-only scene",
            _Sampling({"task": "t2va", reference_video.MINIMAX_H3_REFERENCE_VIDEO_DECODE_REUSE_KEY: True}),
        )


@pytest.fixture(scope="module")
def reference_clip(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required")
    encoders = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL
    )
    if "libx264rgb" not in encoders.stdout:
        pytest.skip("ffmpeg with the libx264rgb encoder is required")
    source = tmp_path_factory.mktemp("reference-rgb") / "source.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=256x256:rate=24",
            "-frames:v",
            "52",
            "-c:v",
            "libx264rgb",
            "-crf",
            "0",
            str(source),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )
    return source


@pytest.mark.parametrize("request_override,expected_reuse", [(None, False), (False, False), (True, True)])
def test_request_option_reaches_real_rgb_producer(monkeypatch, reference_clip, request_override, expected_reuse):
    monkeypatch.setattr(encoder_processing, "resolve_minimax_h3_shape", lambda *args: (256, 256, 52, 13, 160))
    original_transcode = reference_video._transcode_reference_video
    captures = []

    def record_transcode(*args, **kwargs):
        result = original_transcode(*args, **kwargs)
        reuse = kwargs["rgb_output_path"] is not None
        captures.append(reuse)
        assert (result is None) == reuse
        assert Path(kwargs["workdir"], "prepared.mp4").exists() != reuse
        return result

    monkeypatch.setattr(reference_video, "_transcode_reference_video", record_transcode)
    extra_args: dict[str, object] = {"task": "ref2va"}
    if request_override is not None:
        extra_args[reference_video.MINIMAX_H3_REFERENCE_VIDEO_DECODE_REUSE_KEY] = request_override
    result = encoder_processing.prepare_encoder_inputs(
        {"prompt": "reference clip", "multi_modal_data": {"video": str(reference_clip)}}, _Sampling(extra_args)
    )
    assert captures == [expected_reuse]
    expected = reference_video._decode_video_frames_ffmpeg(str(reference_clip), frame_count=52, width=256, height=256)
    np.testing.assert_array_equal(result.media.videos[0].numpy(), expected)
    np.testing.assert_array_equal(result.qwen_videos[0][0], expected[[0, 12, 24, 36, 48]])
    assert result.video_timestamps == [[0.25, 1.25, 2.0]]


@pytest.mark.parametrize(
    "target_frames,duration,start,pad,expected_count",
    [(6, None, 0.0, False, 6), (0, 0.25, 0.125, False, 6), (60, None, 0.0, True, 60), (0, None, 0.0, False, 52)],
)
def test_transcode_sidecar_matches_prepared_video_pixels(
    tmp_path, reference_clip, target_frames, duration, start, pad, expected_count
):
    prepared_dir, sidecar_dir = tmp_path / "prepared", tmp_path / "sidecar"
    prepared_dir.mkdir()
    sidecar_dir.mkdir()
    options = {
        "target_width": 32,
        "target_height": 32,
        "target_frame_count": target_frames,
        "start_time_seconds": start,
        "duration_seconds": duration,
        "pad_last_frame": pad,
    }
    prepared = reference_video._transcode_reference_video(str(reference_clip), workdir=str(prepared_dir), **options)
    assert prepared is not None
    rgb_path = str(sidecar_dir / "prepared.rgb")
    reference_video._transcode_reference_video(
        str(reference_clip), workdir=str(sidecar_dir), rgb_output_path=rgb_path, **options
    )
    rgb = reference_video.load_prepared_rgb_frames(
        {"rgb_path": rgb_path, "frame_count": expected_count, "width": 32, "height": 32}
    )
    decoded = reference_video._decode_video_frames_ffmpeg(prepared, frame_count=expected_count, width=32, height=32)
    np.testing.assert_array_equal(rgb, decoded)
