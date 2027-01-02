# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for `/v1/realtime/video` WebSocket video output streaming."""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from collections.abc import AsyncGenerator, Callable
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, MagicMock

import anyio
import numpy as np
import pytest
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from PIL import Image
from pytest_mock import MockerFixture
from starlette.testclient import TestClient

from tests.helpers.media import generate_synthetic_image
from vllm_omni.entrypoints.openai import video_api_utils
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest
from vllm_omni.entrypoints.openai.serving_video_output_stream import (
    OmniStreamingVideoOutputHandler,
    _SessionProgress,
)
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
async def test_startup_warmup_drains_generation_and_encoder(mocker, tmp_path):
    released = []
    submitted = []

    async def generate(**kwargs):
        submitted.append(kwargs)
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            finished=True,
        )
        released.append(kwargs["request_id"])

    _, handler, engine = _build_test_app(
        mocker=mocker, streaming_chunks=[(b"video", True)], mock_generate=generate, final_chunk=b"trailer"
    )
    closed = threading.Event()
    factory = engine.streaming_encoder_factory.side_effect

    def make_encoder(**kwargs):
        encoder = factory(**kwargs)
        close = encoder.close

        def finish():
            trailer = close()
            closed.set()
            return trailer

        encoder.close = finish
        return encoder

    engine.streaming_encoder_factory.side_effect = make_encoder
    from vllm_omni.entrypoints.openai.stage_params import build_stage_sampling_params_list

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.build_stage_sampling_params_list",
        side_effect=build_stage_sampling_params_list,
    )
    engine.default_sampling_params_list[0].num_inference_steps = 4
    path = tmp_path / "warmup.json"
    path.write_text(json.dumps({"type": "session.start", "prompt": "warmup", "num_frames": 2, "seed": 42}))

    await handler.warmup(str(path), timeout=1)

    assert len(submitted) == 1
    assert released == [submitted[0]["request_id"]]
    assert closed.is_set()
    params = submitted[0]["sampling_params_list"][0]
    assert params.num_frames == 2
    assert params.seed == 42
    assert params.num_inference_steps == 4
    assert params.streaming_buffer_seconds is None
    engine.abort.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
async def test_startup_warmup_rejects_invalid_deadline(mocker, tmp_path, timeout):
    generate = mocker.MagicMock()
    _, handler, engine = _build_test_app(mocker=mocker, streaming_chunks=[], mock_generate=generate)
    with pytest.raises(ValueError, match="timeout"):
        await handler.warmup(str(tmp_path / "unused.json"), timeout=timeout)
    generate.assert_not_called()
    engine.abort.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["encode", "close", "no_bytes"])
async def test_startup_warmup_encoder_failure_aborts(mocker, tmp_path, failure):
    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"], images=[_fake_video_frames(2)], finished=True
        )

    _, handler, engine = _build_test_app(mocker=mocker, streaming_chunks=[], mock_generate=generate)

    class Encoder:
        def encode(self, *args, **kwargs):
            if failure == "encode":
                raise RuntimeError("encode failed")
            return b"" if failure == "no_bytes" else b"media"

        def close(self):
            if failure == "close":
                raise RuntimeError("close failed")
            return b""

    engine.streaming_encoder_factory.side_effect = lambda **kwargs: Encoder()
    path = tmp_path / "warmup.json"
    path.write_text(json.dumps({"prompt": "warmup", "num_frames": 2}))
    with pytest.raises(RuntimeError):
        await handler.warmup(str(path), timeout=1)
    engine.abort.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["empty", "error", "timeout", "cancel"])
async def test_startup_warmup_failure_aborts_request(mocker, tmp_path, failure):
    entered = asyncio.Event()

    async def generate(**kwargs):
        entered.set()
        if failure in {"timeout", "cancel"}:
            await asyncio.Event().wait()
        if failure == "error":
            raise RuntimeError("generation failed")
        if False:
            yield

    _, handler, engine = _build_test_app(mocker=mocker, streaming_chunks=[], mock_generate=generate)
    path = tmp_path / "warmup.json"
    path.write_text(json.dumps({"prompt": "warmup", "num_frames": 2}))
    task = asyncio.create_task(handler.warmup(str(path), timeout=0.1 if failure == "timeout" else 1))
    if failure == "cancel":
        await asyncio.wait_for(entered.wait(), timeout=1)
        task.cancel()
    expected = {"timeout": asyncio.TimeoutError, "cancel": asyncio.CancelledError}.get(failure, RuntimeError)
    with pytest.raises(expected):
        await task
    engine.abort.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"num_frames": None},
        {"streaming_buffer_seconds": 1},
        {"model": "wrong-model"},
        {"format": "mp4"},
        {"type": "session.stop"},
    ],
)
async def test_startup_warmup_rejects_invalid_requests_before_generation(mocker, tmp_path, overrides):
    generate = mocker.MagicMock()
    _, handler, engine = _build_test_app(mocker=mocker, streaming_chunks=[], mock_generate=generate)
    path = tmp_path / "warmup.json"
    path.write_text(json.dumps({"prompt": "warmup", "num_frames": 2, **overrides}))
    with pytest.raises(ValueError):
        await handler.warmup(str(path), timeout=1)
    generate.assert_not_called()
    engine.abort.assert_not_awaited()


@pytest.mark.parametrize("sample_rate", [32000, np.int32(32000), np.int64(32000)])
def test_extract_audio_preserves_integer_sample_rate(sample_rate):
    audio = np.zeros((1000, 2), dtype=np.float32)
    result = OmniRequestOutput.from_diffusion(
        request_id="audio-rate",
        images=[],
        multimodal_output={"audio": audio, "metadata": {"audio": {"sample_rate": sample_rate}}},
    )
    extracted, rate = OmniStreamingVideoOutputHandler._extract_audio_output(result)
    assert extracted is audio
    assert rate == 32000 and isinstance(rate, int)


@pytest.mark.parametrize("sample_rate", [0, -32000, True, 32000.5, "32000"])
def test_extract_audio_rejects_invalid_sample_rate(sample_rate):
    result = OmniRequestOutput.from_diffusion(
        request_id="audio-rate",
        images=[],
        multimodal_output={
            "audio": np.zeros((1000, 2), dtype=np.float32),
            "metadata": {"audio": {"sample_rate": sample_rate}},
        },
    )
    with pytest.raises(ValueError, match="positive integer"):
        OmniStreamingVideoOutputHandler._extract_audio_output(result)


def test_extract_audio_keeps_missing_rate_unspecified():
    result = OmniRequestOutput.from_diffusion(
        request_id="audio-rate", images=[], multimodal_output={"audio": np.zeros((1000, 2), dtype=np.float32)}
    )
    assert OmniStreamingVideoOutputHandler._extract_audio_output(result)[1] is None


def _fake_video_frames(num_frames: int = 2) -> list[np.ndarray]:
    return [np.full((4, 4, 3), fill_value=i, dtype=np.uint8) for i in range(num_frames)]


def _receive_video_chunk(ws) -> tuple[dict, bytes]:
    metadata = ws.receive_json()
    assert metadata["type"] == "video.chunk_metadata"
    return metadata, ws.receive_bytes()


def _build_test_app(
    *,
    mocker: MockerFixture,
    streaming_chunks: list[tuple[bytes, bool]],
    mock_generate: Callable[..., AsyncGenerator[OmniRequestOutput, None]],
    final_chunk: bytes = b"",
    stall_timeout: float = 5.0,
    stage_configs: list[object] | None = None,
    allowed_local_media_path: str = "",
) -> tuple[FastAPI, OmniStreamingVideoOutputHandler, MagicMock]:
    engine_client = mocker.MagicMock()
    engine_client.abort = mocker.AsyncMock()
    engine_client.submit_interaction_async = mocker.AsyncMock()
    engine_client.default_sampling_params_list = [OmniDiffusionSamplingParams()]
    engine_client.stage_configs = stage_configs or [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
        )
    ]
    engine_client.generate = mock_generate

    class FakeStreamingVideoEncoder:
        encode_calls: list[int] = []

        def encode(self, video, audio=None, *, audio_sample_rate=None):
            assert audio is None
            assert audio_sample_rate is None
            del video
            idx = len(self.encode_calls)
            self.encode_calls.append(idx)
            return streaming_chunks[idx][0]

        def close(self):
            return final_chunk

    def _make_encoder(*, output_format, fps, video_codec_options=None):
        del output_format, fps, video_codec_options
        return FakeStreamingVideoEncoder()

    encoder_factory = mocker.MagicMock(side_effect=_make_encoder)
    engine_client.streaming_encoder_factory = encoder_factory
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.create_streaming_video_encoder",
        encoder_factory,
    )
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.build_stage_sampling_params_list",
        return_value=[OmniDiffusionSamplingParams()],
    )

    handler = OmniStreamingVideoOutputHandler(
        engine_client=engine_client,
        model_name="test-model",
        stage_configs=engine_client.stage_configs,
        stall_timeout=stall_timeout,
        start_timeout=5.0,
        allowed_local_media_path=allowed_local_media_path,
    )
    app = FastAPI()

    @app.websocket("/v1/realtime/video")
    async def ws_endpoint(websocket: WebSocket):
        await handler.handle_session(websocket)

    return app, handler, engine_client


def test_realtime_rejects_image_reference_list_before_decoding(mocker: MockerFixture):
    decode_spy = mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.decode_input_reference",
        new_callable=mocker.AsyncMock,
    )
    app, _, engine = _build_test_app(mocker=mocker, streaming_chunks=[], mock_generate=mocker.MagicMock())
    references = [
        {"image_url": f"data:image/jpeg;base64,{generate_synthetic_image(8, 8)['base64']}"},
        {"image_url": f"data:image/jpeg;base64,{generate_synthetic_image(8, 8)['base64']}"},
    ]

    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "Edit this clip", "image_reference": references})
        start = ws.receive_json()
        assert start["type"] == "video.start"
        error = ws.receive_json()

    assert error["type"] == "error"
    assert "single image reference" in error["message"]
    decode_spy.assert_not_called()
    engine.generate.assert_not_called()


def test_realtime_stop_during_image_preparation_skips_engine_submit(mocker: MockerFixture):
    entered = threading.Event()
    release = asyncio.Event()

    async def slow_decode(*_args, **_kwargs):
        entered.set()
        await release.wait()
        return _fake_video_frames(1)

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.decode_input_reference",
        side_effect=slow_decode,
    )
    app, _, engine = _build_test_app(mocker=mocker, streaming_chunks=[], mock_generate=mocker.MagicMock())
    image_url = f"data:image/jpeg;base64,{generate_synthetic_image(8, 8)['base64']}"

    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "test", "image_reference": {"image_url": image_url}})
        start = ws.receive_json()
        assert start["type"] == "video.start"
        assert entered.wait(timeout=5.0)
        ws.send_json({"type": "session.stop"})
        done = ws.receive_json()

    assert done["type"] == "session.done"
    assert done["stopped"] is True
    assert done["chunks"] == 0
    engine.generate.assert_not_called()


def test_realtime_missing_allowlist_dir_is_checked_on_request_not_init(mocker: MockerFixture, tmp_path: Path):
    missing_root = tmp_path / "not-mounted-yet"
    app, _, engine = _build_test_app(
        mocker=mocker,
        streaming_chunks=[],
        mock_generate=mocker.MagicMock(),
        allowed_local_media_path=str(missing_root),
    )

    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json(
            {"type": "session.start", "prompt": "test", "extra_params": {"image_path": str(missing_root / "a.png")}}
        )
        error = ws.receive_json()

    assert error["type"] == "error"
    assert "--allowed-local-media-path must point to a directory" in error["message"]
    engine.generate.assert_not_called()


@pytest.mark.parametrize("key", ["continue_from", "continue_into"])
def test_realtime_refuses_latent_continuation_before_generation(mocker: MockerFixture, key: str):
    app, _, engine = _build_test_app(mocker=mocker, streaming_chunks=[], mock_generate=mocker.MagicMock())

    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "test", "extra_params": {key: "video_gen_source"}})
        started, error = ws.receive_json(), ws.receive_json()

    assert (started["type"], error["type"]) == ("video.start", "error")
    assert f"{key} is not supported for streaming video sessions; use POST /v1/videos" in error["message"]
    engine.generate.assert_not_called()


def test_realtime_video_start_omits_inline_audio_base64(mocker: MockerFixture):
    captured: dict[str, Any] = {}

    async def generate(**kwargs):
        captured["extra_args"] = dict(kwargs["sampling_params_list"][0].extra_args)
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"], images=[_fake_video_frames(2)], finished=True
        )

    app, _, _ = _build_test_app(mocker=mocker, streaming_chunks=[(b"encoded", True)], mock_generate=generate)
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.build_stage_sampling_params_list",
        side_effect=lambda *args, diffusion_params, **kwargs: [diffusion_params],
    )

    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json(
            {
                "type": "session.start",
                "prompt": "Speak",
                "extra_params": {"audio_base64": "UklGRg==", "backbone_resolution": "512"},
            }
        )
        start = ws.receive_json()
        assert start["type"] == "video.start"
        assert start["config"]["extra_params"] == {"backbone_resolution": "512"}
        assert _receive_video_chunk(ws)[1] == b"encoded"
        assert ws.receive_json()["type"] == "session.done"

    assert captured["extra_args"]["audio_base64"] == "UklGRg=="


@pytest.mark.parametrize(
    ("field", "request_field"),
    [
        ("image_path", "extra_params"),
        ("audio_path", "sampling_params"),
        ("video_path", "extra_params"),
        ("reference_image_paths", "extra_params"),
    ],
)
def test_realtime_local_media_requires_allowlist(mocker, tmp_path, field, request_field):
    media = tmp_path / "media"
    media.touch()
    path_value = [str(media)] if field == "reference_image_paths" else str(media)
    app, _, engine = _build_test_app(mocker=mocker, streaming_chunks=[], mock_generate=mocker.MagicMock())

    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "test", request_field: {field: path_value}})
        error = ws.receive_json()

    assert error["type"] == "error"
    assert "requires --allowed-local-media-path" in error["message"]
    engine.generate.assert_not_called()


@pytest.mark.parametrize("via_symlink", [False, True], ids=["outside-directory", "symlink-outside"])
def test_realtime_local_media_stays_inside_allowlist(mocker, tmp_path, via_symlink):
    allowed = tmp_path / "media"
    allowed.mkdir()
    other_dir = tmp_path / "media-other"
    other_dir.mkdir()
    outside = other_dir / "image.png"
    outside.touch()
    if via_symlink:
        reference = allowed / "image.png"
        reference.symlink_to(outside)
    else:
        reference = outside
    app, _, engine = _build_test_app(
        mocker=mocker,
        streaming_chunks=[],
        mock_generate=mocker.MagicMock(),
        allowed_local_media_path=str(allowed),
    )

    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json(
            {
                "type": "session.start",
                "prompt": "test",
                "extra_params": {"reference_image_paths": [str(reference)]},
            }
        )
        error = ws.receive_json()

    assert error["type"] == "error"
    assert "outside --allowed-local-media-path" in error["message"]
    engine.generate.assert_not_called()


@pytest.mark.asyncio
async def test_realtime_allowlisted_paths_are_resolved(mocker, tmp_path):
    media = tmp_path / "portrait.png"
    media.touch()
    alias = tmp_path / "alias.png"
    alias.symlink_to(media)
    handler = OmniStreamingVideoOutputHandler(engine_client=mocker.MagicMock(), allowed_local_media_path=str(tmp_path))
    websocket = _MockVideoOutputWebSocket(
        [json.dumps({"type": "session.start", "prompt": "test", "extra_params": {"image_path": str(alias)}})]
    )

    start = await handler._receive_start(websocket)

    assert start is not None
    assert start[0].extra_params == {"image_path": str(media.resolve())}


def test_playback_feedback_reaches_engine_and_releases_next_chunk(mocker: MockerFixture):
    feedback = asyncio.Event()
    observed = []

    async def generate(*args, **kwargs):
        observed.append(kwargs["sampling_params_list"][0].streaming_buffer_seconds)
        yield OmniRequestOutput.from_diffusion(
            request_id="video",
            images=[_fake_video_frames(2)],
            final_output_type="image",
            finished=False,
        )
        await feedback.wait()
        yield OmniRequestOutput.from_diffusion(
            request_id="video",
            images=[_fake_video_frames(2)],
            final_output_type="image",
            finished=True,
        )

    app, _handler, engine = _build_test_app(
        mocker=mocker,
        streaming_chunks=[(b"first", False), (b"last", True)],
        mock_generate=generate,
    )

    # Exercise the real stage-parameter propagation instead of this helper's
    # canned default sampling params.
    from vllm_omni.entrypoints.openai.stage_params import build_stage_sampling_params_list

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.build_stage_sampling_params_list",
        side_effect=build_stage_sampling_params_list,
    )

    async def update(request_id, position):
        assert position == 0.25
        feedback.set()

    engine.update_streaming_playback = mocker.AsyncMock(side_effect=update)
    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "video", "streaming_buffer_seconds": 0.75})
        start = ws.receive_json()
        assert start["type"] == "video.start"
        assert _receive_video_chunk(ws)[1] == b"first"
        ws.send_json({"type": "session.playback", "position_seconds": -1})
        assert ws.receive_json()["type"] == "error"
        engine.update_streaming_playback.assert_not_called()
        ws.send_json({"type": "session.playback", "position_seconds": 10**401})
        assert ws.receive_json()["type"] == "error"
        engine.update_streaming_playback.assert_not_called()
        ws.send_json({"type": "session.playback", "position_seconds": 0.25})
        assert _receive_video_chunk(ws)[1] == b"last"
        assert ws.receive_json()["type"] == "session.done"
    assert observed == [0.75]
    engine.update_streaming_playback.assert_awaited_once_with(start["request_id"], 0.25)


def test_paced_session_rejects_multi_stage_topology_at_start(mocker: MockerFixture):
    generate_called = False

    async def generate(*_args, **_kwargs):
        nonlocal generate_called
        generate_called = True
        raise AssertionError("generation must not start for an unsupported topology")
        yield  # pragma: no cover

    app, _handler, engine = _build_test_app(
        mocker=mocker,
        streaming_chunks=[],
        mock_generate=generate,
        stage_configs=[
            SimpleNamespace(stage_type="diffusion", final_output=False, final_output_type="video"),
            SimpleNamespace(stage_type="diffusion", final_output=True, final_output_type="video"),
        ],
    )
    engine.validate_streaming_playback_request = mocker.Mock(
        side_effect=ValueError("playback feedback requires single-stage diffusion")
    )
    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "video", "streaming_buffer_seconds": 0.75})
        error = ws.receive_json()
        assert error["type"] == "error"
        assert "single-stage diffusion" in error["message"]
    assert not generate_called


def test_disconnect_aborts_while_generation_waits_for_playback(mocker: MockerFixture):
    aborted = asyncio.Event()

    async def generate(*args, **kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id="video",
            images=[_fake_video_frames(2)],
            final_output_type="image",
            finished=False,
        )
        await aborted.wait()

    app, _handler, engine = _build_test_app(
        mocker=mocker,
        streaming_chunks=[(b"first", False)],
        mock_generate=generate,
    )

    async def abort(request_id, *, timeout=None):
        aborted.set()

    engine.abort = mocker.AsyncMock(side_effect=abort)
    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime/video") as ws:
            ws.send_json({"type": "session.start", "prompt": "video", "streaming_buffer_seconds": 0.75})
            assert ws.receive_json()["type"] == "video.start"
            assert _receive_video_chunk(ws)[1] == b"first"
    engine.abort.assert_awaited()


class TestStreamingVideoOutputWebSocket:
    """WebSocket protocol tests for streaming generated video output."""

    def test_sampling_params_quality_reaches_h3_pipeline_boundary(
        self,
        mocker: MockerFixture,
    ) -> None:
        async def mock_generate(*_args, **_kwargs):
            if False:
                yield None

        _app, handler, _engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[],
            mock_generate=mock_generate,
        )
        request_data = handler._coerce_request_data(
            {
                "type": "session.start",
                "prompt": "H3 streaming quality",
                "sampling_params": {"quality": "high"},
            }
        )
        request = VideoGenerationRequest(**request_data)

        _prompt, sampling_params, _video_params = asyncio.run(handler._build_prompt_and_sampling_params(request))

        assert sampling_params.quality == "high"

    def test_omitted_quality_preserves_engine_default(self, mocker: MockerFixture) -> None:
        async def mock_generate(*_args, **_kwargs):
            if False:
                yield None

        _app, handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[],
            mock_generate=mock_generate,
        )
        defaults = OmniDiffusionSamplingParams(quality="high", extra_args={"stage_default": "keep"})
        engine_client.default_sampling_params_list = [defaults]
        request_data = handler._coerce_request_data(
            {
                "type": "session.start",
                "prompt": "H3 streaming default quality",
            }
        )
        request = VideoGenerationRequest(**request_data)

        _prompt, sampling_params, _video_params = asyncio.run(handler._build_prompt_and_sampling_params(request))

        assert sampling_params.quality == "high"
        sampling_params.extra_args["stage_default"] = "mutated"
        _prompt, next_params, _video_params = asyncio.run(handler._build_prompt_and_sampling_params(request))
        assert next_params.extra_args["stage_default"] == "keep"
        assert defaults.extra_args == {"stage_default": "keep"}

    def test_streaming_session_emits_video_start_binary_chunks_and_done(self, mocker: MockerFixture):
        """A full session delivers video.start, binary chunks, then session.done."""

        async def mock_generate(*_args, **_kwargs):
            for frames, finished in [
                (_fake_video_frames(2), False),
                (_fake_video_frames(3), True),
            ]:
                yield OmniRequestOutput.from_diffusion(
                    request_id="req-ws",
                    images=[frames],
                    final_output_type="image",
                    finished=finished,
                )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", False), (b"mp4-chunk-1", True)],
            mock_generate=mock_generate,
        )

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "A cat walking in the rain"})

                start = ws.receive_json()
                assert start["type"] == "video.start"
                assert start["format"] == "m4s"
                assert "format" not in start["config"]
                assert "request_id" in start

                metadata, chunk = _receive_video_chunk(ws)
                assert metadata["transport_chunk_index"] == 0
                assert metadata["kind"] == "media"
                assert chunk == b"mp4-chunk-0"
                metadata, chunk = _receive_video_chunk(ws)
                assert metadata["transport_chunk_index"] == 1
                assert chunk == b"mp4-chunk-1"

                done = ws.receive_json()
                assert done["type"] == "session.done"
                assert done["chunks"] == 2
                assert done["stopped"] is False

        engine_client.abort.assert_not_called()
        engine_client.streaming_encoder_factory.assert_called_once()
        assert engine_client.streaming_encoder_factory.call_args.kwargs["output_format"] == "m4s"

    def test_streaming_session_accepts_initial_image_reference(self, mocker: MockerFixture):
        """session.start forwards image_reference as prompt multi_modal_data.image."""
        captured_prompts: list[dict[str, object]] = []

        async def mock_generate(*_args, **kwargs):
            captured_prompts.append(kwargs["prompt"])
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", True)],
            mock_generate=mock_generate,
        )

        synth_image = generate_synthetic_image(4, 4)
        image_url = f"data:image/jpeg;base64,{synth_image['base64']}"

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json(
                    {
                        "type": "session.start",
                        "prompt": "animate this image",
                        "width": 4,
                        "height": 4,
                        "image_reference": {"image_url": image_url},
                    }
                )
                assert ws.receive_json()["type"] == "video.start"
                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-0"
                assert ws.receive_json()["type"] == "session.done"

        prompt = captured_prompts[0]
        image = prompt["multi_modal_data"]["image"]  # type: ignore[index]
        assert image.size == (4, 4)
        engine_client.abort.assert_not_called()

    def test_streaming_session_rejects_unknown_format(self, mocker: MockerFixture):
        async def mock_generate(*_args, **_kwargs):
            if False:
                yield None

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[],
            mock_generate=mock_generate,
        )

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "hello", "format": "webm"})
                err = ws.receive_json()
                assert err["type"] == "error"
                assert "format" in err["message"]

        engine_client.abort.assert_not_called()

    def test_first_message_must_be_session_start(self, mocker: MockerFixture):
        """Control messages sent before session.start are rejected at the handshake.

        This test can practically ensure ``session.interaction`` before ``session.start`` is rejected,
        but the implementation is more generic to also guard against other control messages.
        """

        async def mock_generate(*_args, **_kwargs):
            if False:
                yield None

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[],
            mock_generate=mock_generate,
        )

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.interaction", "interaction": {"event": {"prompt": "too early"}}})
                err = ws.receive_json()
                assert err["type"] == "error"
                assert err["message"] == "Expected session.start, got: session.interaction"

        engine_client.abort.assert_not_called()
        engine_client.submit_interaction_async.assert_not_called()

    def test_zero_stable_frames_deliver_positions_and_control_acknowledgement(self, mocker: MockerFixture):
        async def mock_generate(*_args, **_kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[np.empty((0, 4, 4, 3), dtype=np.uint8)],
                final_output_type="video",
                finished=False,
                multimodal_output={
                    "metadata": {
                        "stream": {
                            "generation_chunk_index": 0,
                            "frame_start": 0,
                            "generated_raw_frames": 4,
                            "generated_frames": 1,
                            "withheld_frames": 1,
                            "completed_event_ids": ["camera-off"],
                        }
                    }
                },
            )
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws", images=[_fake_video_frames(1)], final_output_type="video", finished=True
            )

        app, _handler, engine = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"", False), (b"video", True)],
            mock_generate=mock_generate,
            final_chunk=b"trailer",
        )
        with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
            ws.send_json({"type": "session.start", "prompt": "A forest."})
            assert ws.receive_json()["type"] == "video.start"
            metadata, chunk = _receive_video_chunk(ws)
            assert chunk == b"" and metadata["byte_length"] == metadata["num_frames"] == 0
            assert metadata["generation_chunk_index"] == metadata["frame_start"] == 0
            assert metadata["generated_raw_frames"] == 4
            assert metadata["generated_frames"] == metadata["withheld_frames"] == 1
            assert metadata["completed_event_ids"] == ["camera-off"]
            assert _receive_video_chunk(ws)[1] == b"video"
            assert _receive_video_chunk(ws)[1] == b"trailer"
            assert ws.receive_json()["stopped"] is False
        engine.abort.assert_not_called()

    def test_streaming_session_emits_final_encoder_delta_before_done(self, mocker: MockerFixture):
        """A non-empty encoder close delta is delivered as the final binary chunk."""

        async def mock_generate(*_args, **_kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", True)],
            mock_generate=mock_generate,
            final_chunk=b"mp4-trailer",
        )

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "A cat walking in the rain"})
                assert ws.receive_json()["type"] == "video.start"
                metadata, chunk = _receive_video_chunk(ws)
                assert metadata["kind"] == "media"
                assert chunk == b"mp4-chunk-0"
                metadata, chunk = _receive_video_chunk(ws)
                assert metadata["kind"] == "trailer"
                assert metadata["generation_chunk_index"] is None
                assert chunk == b"mp4-trailer"

                done = ws.receive_json()
                assert done["type"] == "session.done"
                assert done["chunks"] == 2
                assert done["stopped"] is False

        engine_client.abort.assert_not_called()

    def test_generation_error_output_returns_websocket_error(self, mocker: MockerFixture):
        """An erroneous OmniRequestOutput from generate is sent to the client as a WebSocket error."""
        error_message = "diffusion engine exploded"

        async def mock_generate(*_args, **_kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=False,
            )
            yield OmniRequestOutput.from_error("req-ws", error_message)

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", False)],
            mock_generate=mock_generate,
        )

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "hello"})
                assert ws.receive_json()["type"] == "video.start"
                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-0"
                err = ws.receive_json()
                assert err["type"] == "error"
                assert error_message in err["message"]

        engine_client.abort.assert_awaited_once()


class _MockVideoOutputWebSocket:
    """Feeds scripted client messages and records server sends."""

    def __init__(self, messages: list[str]) -> None:
        self._messages: asyncio.Queue[str] = asyncio.Queue()
        for message in messages:
            self._messages.put_nowait(message)
        self.sent: list[dict | bytes] = []

    def enqueue(self, message: str) -> None:
        self._messages.put_nowait(message)

    async def accept(self) -> None:
        return None

    async def receive_text(self) -> str:
        return await self._messages.get()

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)

    @property
    def sent_json(self) -> list[dict]:
        return [m for m in self.sent if isinstance(m, dict)]


def _build_handler_for_async_tests(
    mocker: MockerFixture,
    *,
    mock_generate: Callable[..., AsyncGenerator[OmniRequestOutput, None]],
    streaming_chunks: list[tuple[bytes, bool]] | None = None,
    stall_timeout: float = 5.0,
    streaming_buffer_seconds: float | None = None,
) -> tuple[OmniStreamingVideoOutputHandler, MagicMock, _MockVideoOutputWebSocket]:
    engine_client = mocker.MagicMock()
    engine_client.abort = mocker.AsyncMock()
    engine_client.submit_interaction_async = mocker.AsyncMock()
    engine_client.default_sampling_params_list = [OmniDiffusionSamplingParams()]
    engine_client.stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
        )
    ]
    engine_client.generate = mock_generate

    chunks = streaming_chunks or [(b"mp4-chunk-0", True)]

    class FakeStreamingVideoEncoder:
        def __init__(self) -> None:
            self.encode_calls = 0

        def encode(self, video, audio=None, *, audio_sample_rate=None):
            assert audio is None
            assert audio_sample_rate is None
            del video
            idx = self.encode_calls
            self.encode_calls += 1
            return chunks[idx][0]

        def close(self):
            return b""

    encoder_factory = mocker.MagicMock(side_effect=lambda **_: FakeStreamingVideoEncoder())
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.create_streaming_video_encoder",
        encoder_factory,
    )
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.build_stage_sampling_params_list",
        return_value=[OmniDiffusionSamplingParams()],
    )

    handler = OmniStreamingVideoOutputHandler(
        engine_client=engine_client,
        model_name="test-model",
        stage_configs=engine_client.stage_configs,
        stall_timeout=stall_timeout,
        start_timeout=5.0,
    )
    start_data: dict[str, object] = {"type": "session.start", "prompt": "async test"}
    if streaming_buffer_seconds is not None:
        start_data["streaming_buffer_seconds"] = streaming_buffer_seconds
    start_msg = json.dumps(start_data)
    ws = _MockVideoOutputWebSocket([start_msg])
    return handler, engine_client, ws


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [0, -1])
async def test_nonpositive_video_start_timeout_expires_immediately(mocker, timeout):
    handler = OmniStreamingVideoOutputHandler(mocker.MagicMock(), start_timeout=timeout)
    ws = _MockVideoOutputWebSocket([])
    await asyncio.wait_for(handler.handle_session(ws), 1)
    assert ws.sent_json == [{"type": "error", "message": "Timeout waiting for session.start"}]


class TestStreamingVideoOutputStallTimeout:
    """Stall-timeout and session.ping behavior."""

    def test_long_generation_without_client_messages_succeeds(self, mocker: MockerFixture):
        """Engine progress between yields keeps the session alive without client pings."""

        async def mock_generate(*_args, **_kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=False,
            )
            await asyncio.sleep(0.3)
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", False), (b"mp4-chunk-1", True)],
            mock_generate=mock_generate,
            stall_timeout=0.5,
        )

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "slow generation"})
                assert ws.receive_json()["type"] == "video.start"
                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-0"
                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-1"
                done = ws.receive_json()
                assert done["type"] == "session.done"
                assert done["stopped"] is False

        engine_client.abort.assert_not_called()

    def test_stall_timeout_aborts_when_engine_silent(self, mocker: MockerFixture):
        """No engine output for longer than stall_timeout aborts the request."""

        async def mock_generate(*_args, **_kwargs):
            await asyncio.sleep(1.0)
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", True)],
            mock_generate=mock_generate,
            stall_timeout=0.2,
        )

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "stalled"})
                assert ws.receive_json()["type"] == "video.start"
                err = ws.receive_json()
                assert err["type"] == "error"
                assert "Stall timeout" in err["message"]

        engine_client.abort.assert_called()

    @pytest.mark.asyncio
    async def test_session_ping_returns_pong(self, mocker: MockerFixture):
        """session.ping during generation receives session.pong."""

        async def mock_generate(*_args, **_kwargs):
            await asyncio.sleep(0.5)
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        handler, _engine_client, ws = _build_handler_for_async_tests(
            mocker,
            mock_generate=mock_generate,
            stall_timeout=5.0,
        )

        async def _send_ping_after_delay() -> None:
            await asyncio.sleep(0.05)
            ws.enqueue(json.dumps({"type": "session.ping"}))

        ping_task = asyncio.create_task(_send_ping_after_delay())
        await handler.handle_session(ws)  # type: ignore[arg-type]
        await ping_task

        assert any(m.get("type") == "session.pong" for m in ws.sent_json)

    @pytest.mark.asyncio
    async def test_ping_prevents_stall_during_silent_engine(self, mocker: MockerFixture):
        """Client pings refresh the stall clock while the engine produces no output."""

        release = asyncio.Event()

        async def mock_generate(*_args, **_kwargs):
            await release.wait()
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        handler, engine_client, ws = _build_handler_for_async_tests(
            mocker,
            mock_generate=mock_generate,
            stall_timeout=0.3,
        )

        async def _pinger() -> None:
            while not release.is_set():
                ws.enqueue(json.dumps({"type": "session.ping"}))
                await asyncio.sleep(0.1)

        pinger_task = asyncio.create_task(_pinger())
        session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
        await asyncio.sleep(0.8)
        release.set()
        await session_task
        await pinger_task

        errors = [m for m in ws.sent_json if m.get("type") == "error"]
        assert not any("Stall timeout" in m.get("message", "") for m in errors)
        assert any(m.get("type") == "session.pong" for m in ws.sent_json)
        assert any(m.get("type") == "session.done" for m in ws.sent_json)
        engine_client.abort.assert_not_called()


class TestStreamingVideoOutputPromptUpdate:
    """session.interaction control messages during streaming."""

    def test_prompt_update_accepted_during_streaming(self, mocker: MockerFixture):
        """A valid interaction during generation is forwarded to the engine and acknowledged."""

        async def mock_generate(*_args, **_kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=False,
            )
            await asyncio.sleep(0.3)
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", False), (b"mp4-chunk-1", True)],
            mock_generate=mock_generate,
        )

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "initial scene"})
                start = ws.receive_json()
                assert start["type"] == "video.start"
                request_id = start["request_id"]

                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-0"

                ws.send_json(
                    {
                        "type": "session.interaction",
                        "interaction": {
                            "event_id": "ui-update-42",
                            "event": {"prompt": "new scene"},
                        },
                    }
                )
                queued = ws.receive_json()
                assert queued["type"] == "session.interaction.queued"
                assert queued["request_id"] == request_id
                assert queued["event_id"] == "ui-update-42"

                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-1"
                done = ws.receive_json()
                assert done["type"] == "session.done"
                assert done["stopped"] is False

        engine_client.submit_interaction_async.assert_awaited_once_with(
            request_id,
            interaction={"event_id": "ui-update-42", "event": {"prompt": "new scene"}},
            on_error=ANY,
        )

    def test_prompt_update_rejects_duplicate_event_id(self, mocker: MockerFixture):
        """Any repeated event_id is rejected at the session API boundary."""

        async def mock_generate(*_args, **_kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=False,
            )
            await asyncio.sleep(0.3)
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", False), (b"mp4-chunk-1", True)],
            mock_generate=mock_generate,
        )

        interaction = {
            "type": "session.interaction",
            "interaction": {
                "event_id": "ui-update-42",
                "event": {"prompt": "new scene"},
            },
        }

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "initial scene"})
                request_id = ws.receive_json()["request_id"]
                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-0"

                ws.send_json(interaction)
                queued = ws.receive_json()
                assert queued["type"] == "session.interaction.queued"

                ws.send_json(interaction)
                err = ws.receive_json()
                assert err["type"] == "error"
                assert err["code"] == "event_id_conflict"
                assert err["request_id"] == request_id
                assert err["event_id"] == "ui-update-42"

                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-1"
                assert ws.receive_json()["type"] == "session.done"

        engine_client.submit_interaction_async.assert_awaited_once_with(
            request_id,
            interaction={"event_id": "ui-update-42", "event": {"prompt": "new scene"}},
            on_error=ANY,
        )

    def test_prompt_update_forwards_transition_chunks(self, mocker: MockerFixture):
        """transition_chunks is passed through to the engine client."""

        async def mock_generate(*_args, **_kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=False,
            )
            await asyncio.sleep(0.3)
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", False), (b"mp4-chunk-1", True)],
            mock_generate=mock_generate,
        )

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "initial"})
                request_id = ws.receive_json()["request_id"]
                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-0"

                ws.send_json(
                    {
                        "type": "session.interaction",
                        "interaction": {
                            "event_id": "ui-update-42",
                            "event": {"prompt": "fade to sunset"},
                            "transition_chunks": 5,
                        },
                    }
                )
                assert ws.receive_json()["type"] == "session.interaction.queued"
                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-1"
                assert ws.receive_json()["type"] == "session.done"

        engine_client.submit_interaction_async.assert_awaited_once_with(
            request_id,
            interaction={
                "event_id": "ui-update-42",
                "event": {"prompt": "fade to sunset"},
                "transition_chunks": 5,
            },
            on_error=ANY,
        )

    def test_prompt_update_rejects_empty_prompt(self, mocker: MockerFixture):
        """An empty prompt is rejected before calling the engine."""

        async def mock_generate(*_args, **_kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=False,
            )
            await asyncio.sleep(0.3)
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", False), (b"mp4-chunk-1", True)],
            mock_generate=mock_generate,
        )

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "initial"})
                assert ws.receive_json()["type"] == "video.start"
                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-0"

                ws.send_json({"type": "session.interaction", "interaction": {"event": {"prompt": "   "}}})
                err = ws.receive_json()
                assert err["type"] == "error"
                assert "non-empty event.prompt" in err["message"]

                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-1"
                assert ws.receive_json()["type"] == "session.done"

        engine_client.submit_interaction_async.assert_not_called()

    @pytest.mark.parametrize(
        ("transition_chunks"),
        ["not-an-int", 2.9, True, -1],
    )
    def test_prompt_update_rejects_invalid_transition_chunks(
        self,
        mocker: MockerFixture,
        transition_chunks: object,
    ):
        """Non-integral or negative transition_chunks returns an error."""

        async def mock_generate(*_args, **_kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=False,
            )
            await asyncio.sleep(0.3)
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", False), (b"mp4-chunk-1", True)],
            mock_generate=mock_generate,
        )

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "initial"})
                assert ws.receive_json()["type"] == "video.start"
                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-0"

                ws.send_json(
                    {
                        "type": "session.interaction",
                        "interaction": {
                            "event": {"prompt": "new scene"},
                            "transition_chunks": transition_chunks,
                        },
                    }
                )
                err = ws.receive_json()
                assert err["type"] == "error"

                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-1"
                assert ws.receive_json()["type"] == "session.done"

        engine_client.submit_interaction_async.assert_not_called()

    def test_prompt_update_engine_failure_returns_error(self, mocker: MockerFixture):
        """Engine failures during interaction are surfaced to the client."""

        async def mock_generate(*_args, **_kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=False,
            )
            await asyncio.sleep(0.3)
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", False), (b"mp4-chunk-1", True)],
            mock_generate=mock_generate,
        )
        engine_client.submit_interaction_async.side_effect = RuntimeError("engine unavailable")

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "initial"})
                assert ws.receive_json()["type"] == "video.start"
                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-0"

                ws.send_json(
                    {
                        "type": "session.interaction",
                        "interaction": {
                            "event_id": "ui-update-42",
                            "event": {"prompt": "new scene"},
                        },
                    }
                )
                queued = ws.receive_json()
                assert queued["type"] == "session.interaction.queued"
                err = ws.receive_json()
                assert err["type"] == "error"
                assert "Failed to apply interaction" in err["message"]
                assert err["code"] == "interaction_failed"
                assert err["event_id"] == "ui-update-42"

                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-1"
                assert ws.receive_json()["type"] == "session.done"

        engine_client.submit_interaction_async.assert_awaited_once()

    def test_prompt_update_late_rejection_returns_correlated_error(self, mocker: MockerFixture):
        """A rejection after the queued ack is a correlated error; streaming continues."""

        submissions: list[Any] = []

        async def fake_submit(request_id, *, interaction, on_error=None):
            submissions.append(on_error)

        async def mock_generate(*_args, **_kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=False,
            )
            while not submissions:
                await asyncio.sleep(0.01)
            await submissions[0]("ui-update-42", "Failed interaction for request req-ws: prompt embeds are not ready")
            # The rejected event_id is free again; wait for its resubmission.
            while len(submissions) < 2:
                await asyncio.sleep(0.01)
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", False), (b"mp4-chunk-1", True)],
            mock_generate=mock_generate,
        )
        engine_client.submit_interaction_async.side_effect = fake_submit
        interaction = {
            "type": "session.interaction",
            "interaction": {"event_id": "ui-update-42", "event": {"prompt": "new scene"}},
        }

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "initial"})
                request_id = ws.receive_json()["request_id"]
                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-0"

                ws.send_json(interaction)
                assert ws.receive_json()["type"] == "session.interaction.queued"
                err = ws.receive_json()
                assert err["type"] == "error"
                assert err["code"] == "interaction_failed"
                assert err["request_id"] == request_id
                assert err["event_id"] == "ui-update-42"
                assert "Failed to apply interaction" in err["message"]

                ws.send_json(interaction)
                assert ws.receive_json()["type"] == "session.interaction.queued"

                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-1"
                done = ws.receive_json()
                assert done["type"] == "session.done"
                assert done["chunks"] == 2

        assert engine_client.submit_interaction_async.await_count == 2

    @pytest.mark.asyncio
    async def test_prompt_update_accepted_via_async_handler(self, mocker: MockerFixture):
        """interaction acknowledgement is sent while generation is in progress."""

        release = asyncio.Event()

        async def mock_generate(*_args, **_kwargs):
            await release.wait()
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        handler, engine_client, ws = _build_handler_for_async_tests(
            mocker,
            mock_generate=mock_generate,
        )

        async def _send_interaction_after_delay() -> None:
            await asyncio.sleep(0.05)
            ws.enqueue(
                json.dumps(
                    {
                        "type": "session.interaction",
                        "interaction": {
                            "event_id": "ui-update-42",
                            "event": {"prompt": "mid-stream update"},
                            "transition_chunks": 2,
                        },
                    }
                )
            )

        prompt_task = asyncio.create_task(_send_interaction_after_delay())
        session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
        await asyncio.sleep(0.15)
        release.set()
        await session_task
        await prompt_task

        start = next(m for m in ws.sent_json if m.get("type") == "video.start")
        request_id = start["request_id"]
        assert any(m.get("type") == "session.interaction.queued" for m in ws.sent_json)
        engine_client.submit_interaction_async.assert_awaited_once_with(
            request_id,
            interaction={
                "event_id": "ui-update-42",
                "event": {"prompt": "mid-stream update"},
                "transition_chunks": 2,
            },
            on_error=ANY,
        )

    @pytest.mark.asyncio
    async def test_interaction_ingress_and_ack_do_not_wait_for_delivery(self, mocker: MockerFixture):
        delivery_started = asyncio.Event()
        release_delivery = asyncio.Event()
        generation_release = asyncio.Event()
        delivery_finished = asyncio.Event()
        delivered_ids: list[str] = []

        async def mock_generate(*_args, **_kwargs):
            await generation_release.wait()
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        handler, engine_client, ws = _build_handler_for_async_tests(
            mocker,
            mock_generate=mock_generate,
            streaming_buffer_seconds=0.75,
        )

        engine_client.reserve_streaming_interaction = mocker.AsyncMock(return_value=12.5)
        engine_client.release_streaming_interaction = mocker.AsyncMock()

        async def submit(request_id, *, interaction, track_playback, on_error=None):
            del request_id
            assert track_playback is True
            delivered_ids.append(interaction["event_id"])
            delivery_started.set()
            await release_delivery.wait()
            if interaction["event_id"] == "second":
                delivery_finished.set()

        engine_client.submit_interaction_async = mocker.AsyncMock(side_effect=submit)
        session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
        ws.enqueue(
            json.dumps(
                {"type": "session.interaction", "interaction": {"event_id": "first", "event": {"prompt": "one"}}}
            )
        )
        await asyncio.wait_for(delivery_started.wait(), 1)
        ws.enqueue(
            json.dumps(
                {"type": "session.interaction", "interaction": {"event_id": "second", "event": {"prompt": "two"}}}
            )
        )
        ws.enqueue(json.dumps({"type": "session.ping"}))

        async def wait_for_ingress_responses() -> None:
            while True:
                queued_ids = [m["event_id"] for m in ws.sent_json if m.get("type") == "session.interaction.queued"]
                if queued_ids == ["first", "second"] and any(m.get("type") == "session.pong" for m in ws.sent_json):
                    return
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_for_ingress_responses(), 1)

        queued = [m["event_id"] for m in ws.sent_json if m.get("type") == "session.interaction.queued"]
        assert queued == ["first", "second"]
        assert next(m for m in ws.sent_json if m.get("event_id") == "first")["received_at"] == 12.5
        assert any(m.get("type") == "session.pong" for m in ws.sent_json)
        assert delivered_ids == ["first"]

        release_delivery.set()
        await asyncio.wait_for(delivery_finished.wait(), 1)
        generation_release.set()
        await asyncio.wait_for(session_task, 2)
        assert delivered_ids == ["first", "second"]

    def test_composite_prompt_and_camera_interaction_forwarded(self, mocker: MockerFixture):
        """Prompt + camera multi_modal_data is admitted and forwarded to the engine."""

        async def mock_generate(*_args, **_kwargs):
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=False,
            )
            await asyncio.sleep(0.3)
            yield OmniRequestOutput.from_diffusion(
                request_id="req-ws",
                images=[_fake_video_frames(2)],
                final_output_type="image",
                finished=True,
            )

        app, _handler, engine_client = _build_test_app(
            mocker=mocker,
            streaming_chunks=[(b"mp4-chunk-0", False), (b"mp4-chunk-1", True)],
            mock_generate=mock_generate,
        )

        camera_payload = {
            "mode": "target",
            "data": {"translation": [0.0, 0.0, 1.0]},
        }

        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime/video") as ws:
                ws.send_json({"type": "session.start", "prompt": "initial scene"})
                start = ws.receive_json()
                assert start["type"] == "video.start"
                request_id = start["request_id"]

                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-0"

                ws.send_json(
                    {
                        "type": "session.interaction",
                        "interaction": {
                            "event_id": "combo-1",
                            "event": {
                                "prompt": "new scene",
                                "multi_modal_data": {"camera": camera_payload},
                            },
                            "transition_chunks": 2,
                        },
                    }
                )
                queued = ws.receive_json()
                assert queued["type"] == "session.interaction.queued"
                assert queued["event_id"] == "combo-1"

                assert _receive_video_chunk(ws)[1] == b"mp4-chunk-1"
                assert ws.receive_json()["type"] == "session.done"

        engine_client.submit_interaction_async.assert_awaited_once_with(
            request_id,
            interaction={
                "event_id": "combo-1",
                "event": {
                    "prompt": "new scene",
                    "multi_modal_data": {"camera": camera_payload},
                },
                "transition_chunks": 2,
            },
            on_error=ANY,
        )


class TestStreamingVideoOutputExtraParams:
    """extra_params handling when building streaming generation inputs."""

    @staticmethod
    def _handler() -> OmniStreamingVideoOutputHandler:
        handler = object.__new__(OmniStreamingVideoOutputHandler)
        handler._engine_client = SimpleNamespace(default_sampling_params_list=[])
        return handler

    async def test_preencode_mp4_is_rejected_for_streaming_sessions(self):
        """Worker-side pre-encoding emits one progressive MP4 the fMP4 encoder cannot consume."""
        request = VideoGenerationRequest(prompt="p", extra_params={"preencode_mp4": True})

        with pytest.raises(HTTPException) as excinfo:
            await self._handler()._build_prompt_and_sampling_params(request)

        assert excinfo.value.status_code == HTTPStatus.BAD_REQUEST.value
        assert "preencode_mp4" in excinfo.value.detail

    async def test_other_extra_params_still_reach_the_engine(self):
        request = VideoGenerationRequest(prompt="p", extra_params={"flow_shift": 3.0})

        _, gen_params, _ = await self._handler()._build_prompt_and_sampling_params(request)

        assert gen_params.extra_args["flow_shift"] == 3.0

    async def test_clients_cannot_name_the_latent_cache_key(self):
        request = VideoGenerationRequest(prompt="p", extra_params={"latent_cache_key": "video_gen_victim"})

        _, gen_params, _ = await self._handler()._build_prompt_and_sampling_params(request)

        assert "latent_cache_key" not in gen_params.extra_args


@pytest.mark.asyncio
async def test_blocked_encoder_allows_controls_and_serializes_cancel_cleanup(mocker: MockerFixture):
    """Stop remains responsive and close never races a cancelled encode."""
    encoding = asyncio.Event()
    closed = asyncio.Event()
    aborted = asyncio.Event()
    release_encode = threading.Event()
    operations = []
    threads = []
    loop = asyncio.get_running_loop()

    class BlockingEncoder:
        def encode(self, video, audio=None, *, audio_sample_rate=None):
            operations.append("encode.start")
            threads.append(threading.get_ident())
            loop.call_soon_threadsafe(encoding.set)
            assert release_encode.wait(5), "test did not release encoder"
            operations.append("encode.end")
            return b"media"

        def close(self):
            operations.append("close")
            threads.append(threading.get_ident())
            loop.call_soon_threadsafe(closed.set)
            return b""

    async def generate(*_args, **_kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id="req-ws", images=[_fake_video_frames(2)], final_output_type="image", finished=True
        )

    handler, engine, ws = _build_handler_for_async_tests(mocker, mock_generate=generate)
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.create_streaming_video_encoder",
        return_value=BlockingEncoder(),
    )
    engine.update_streaming_playback = mocker.AsyncMock()
    engine.abort = mocker.AsyncMock(side_effect=lambda *_, **__: aborted.set())
    session = asyncio.create_task(handler.handle_session(ws))
    try:
        await asyncio.wait_for(encoding.wait(), 1)
        ws.enqueue(json.dumps({"type": "session.ping"}))
        ws.enqueue(json.dumps({"type": "session.playback", "position_seconds": 0.25}))
        ws.enqueue(json.dumps({"type": "session.stop"}))
        await asyncio.wait_for(aborted.wait(), 1)
        engine.update_streaming_playback.assert_awaited_once()
        assert not release_encode.is_set()
        session.cancel()
        await asyncio.wait_for(asyncio.gather(session, return_exceptions=True), 1)
        assert operations == ["encode.start"]
    finally:
        session.cancel()
        release_encode.set()
        await asyncio.gather(session, return_exceptions=True)
        await asyncio.wait_for(closed.wait(), 1)
    assert operations == ["encode.start", "encode.end", "close"]
    assert len(set(threads)) == 1
    assert threads[0] != threading.get_ident()


@pytest.mark.asyncio
async def test_cancel_during_encoder_close_preserves_cleanup_and_observes_failure(mocker: MockerFixture):
    closing = asyncio.Event()
    closed = asyncio.Event()
    failure_logged = asyncio.Event()
    release_close = threading.Event()
    close_calls = []
    loop = asyncio.get_running_loop()
    logged = mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.logger.exception",
        side_effect=lambda *_args, **_kwargs: loop.call_soon_threadsafe(failure_logged.set),
    )

    class BlockingCloseEncoder:
        def encode(self, video, audio=None, *, audio_sample_rate=None):
            return b"media"

        def close(self):
            close_calls.append(threading.get_ident())
            loop.call_soon_threadsafe(closing.set)
            try:
                assert release_close.wait(5), "test did not release close"
                raise RuntimeError("close failed")
            finally:
                loop.call_soon_threadsafe(closed.set)

    async def generate(*_args, **_kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id="req-ws", images=[_fake_video_frames(2)], final_output_type="image", finished=True
        )

    handler, _, ws = _build_handler_for_async_tests(mocker, mock_generate=generate)
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.create_streaming_video_encoder",
        return_value=BlockingCloseEncoder(),
    )
    session = asyncio.create_task(handler.handle_session(ws))
    try:
        await asyncio.wait_for(closing.wait(), 1)
        session.cancel()
        await asyncio.wait_for(asyncio.gather(session, return_exceptions=True), 1)
        assert not release_close.is_set()
    finally:
        session.cancel()
        release_close.set()
        await asyncio.gather(session, return_exceptions=True)
        await asyncio.wait_for(closed.wait(), 1)
        await asyncio.wait_for(failure_logged.wait(), 1)
    assert len(close_calls) == 1
    assert close_calls[0] != threading.get_ident()
    logged.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("first_control", ["session.ping", "session.interaction"])
async def test_blocked_media_send_does_not_block_playback_or_stop(mocker: MockerFixture, first_control):
    sending = asyncio.Event()
    release_send = asyncio.Event()
    aborted = asyncio.Event()

    async def generate(*_args, **_kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id="req-ws", images=[_fake_video_frames(2)], final_output_type="image", finished=True
        )

    handler, engine, ws = _build_handler_for_async_tests(mocker, mock_generate=generate)
    engine.update_streaming_playback = mocker.AsyncMock()
    engine.abort = mocker.AsyncMock(side_effect=lambda *_, **__: aborted.set())

    async def send_bytes(data):
        sending.set()
        await release_send.wait()
        ws.sent.append(data)

    mocker.patch.object(ws, "send_bytes", send_bytes)
    tasks_before = asyncio.all_tasks()
    session = asyncio.create_task(handler.handle_session(ws))
    try:
        await asyncio.wait_for(sending.wait(), 1)
        ws.enqueue(
            json.dumps({"type": first_control, "interaction": {"event_id": "first", "event": {"prompt": "one"}}})
        )
        ws.enqueue(json.dumps({"type": "session.playback", "position_seconds": 0.25}))
        ws.enqueue(json.dumps({"type": "session.stop"}))
        await asyncio.wait_for(aborted.wait(), 1)
        engine.update_streaming_playback.assert_awaited_once()
        assert engine.update_streaming_playback.call_args.args[1] == 0.25
        assert not release_send.is_set()
    finally:
        session.cancel()
        await asyncio.gather(session, return_exceptions=True)
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
async def test_disconnect_between_metadata_and_bytes_stops_writes(mocker: MockerFixture):
    metadata_sent = asyncio.Event()
    aborted = asyncio.Event()

    async def generate(*_args, **_kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id="req-ws", images=[_fake_video_frames(2)], final_output_type="image", finished=True
        )

    handler, engine, ws = _build_handler_for_async_tests(mocker, mock_generate=generate)
    receive_start = ws.receive_text
    send = ws.send_json

    async def receive():
        if not ws.sent:
            return await receive_start()
        await metadata_sent.wait()
        raise WebSocketDisconnect(code=1001)

    async def send_json(payload):
        await send(payload)
        if payload["type"] == "video.chunk_metadata":
            metadata_sent.set()
            await aborted.wait()

    mocker.patch.object(ws, "receive_text", receive)
    mocker.patch.object(ws, "send_json", send_json)
    engine.abort = mocker.AsyncMock(side_effect=lambda *_, **__: aborted.set())
    await asyncio.wait_for(handler.handle_session(ws), 2)

    assert [item["type"] if isinstance(item, dict) else item for item in ws.sent] == [
        "video.start",
        "video.chunk_metadata",
    ]
    assert aborted.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "error_reply"),
    [
        (RuntimeError('Cannot call "send" once a close message has been sent.'), False),
        (BrokenPipeError(), False),
        (RuntimeError("unrelated send failure"), True),
    ],
)
async def test_binary_send_failure_only_reports_errors_on_an_open_socket(mocker: MockerFixture, failure, error_reply):
    async def generate(*_args, **_kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id="req-ws", images=[_fake_video_frames(2)], final_output_type="image", finished=True
        )

    handler, engine, ws = _build_handler_for_async_tests(mocker, mock_generate=generate)
    send_bytes = mocker.patch.object(ws, "send_bytes", side_effect=failure)
    await asyncio.wait_for(handler.handle_session(ws), 2)

    send_bytes.assert_awaited_once()
    expected = ["video.start", "video.chunk_metadata"]
    if error_reply:
        expected.append("error")
        assert ws.sent_json[-1]["message"] == str(failure)
    assert [item["type"] for item in ws.sent_json] == expected
    engine.abort.assert_awaited_once()


@pytest.mark.asyncio
async def test_control_ack_outbox_keeps_fifo_and_media_pair(mocker: MockerFixture):
    sending = asyncio.Event()
    release_send = asyncio.Event()
    delivered = asyncio.Event()
    ids = []

    async def generate(*_args, **_kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id="req-ws", images=[_fake_video_frames(2)], final_output_type="image", finished=True
        )

    handler, engine, ws = _build_handler_for_async_tests(mocker, mock_generate=generate)

    async def submit(_request_id, *, interaction, on_error=None):
        ids.append(interaction["event_id"])
        if len(ids) == 2:
            delivered.set()

    engine.submit_interaction_async = mocker.AsyncMock(side_effect=submit)

    async def send_bytes(data):
        sending.set()
        await release_send.wait()
        ws.sent.append(data)

    mocker.patch.object(ws, "send_bytes", send_bytes)
    session = asyncio.create_task(handler.handle_session(ws))
    try:
        await asyncio.wait_for(sending.wait(), 1)
        for event_id in ("first", "second"):
            ws.enqueue(
                json.dumps(
                    {
                        "type": "session.interaction",
                        "interaction": {"event_id": event_id, "event": {"prompt": event_id}},
                    }
                )
            )
        await asyncio.wait_for(delivered.wait(), 1)
        assert not any(item.get("type") == "session.interaction.queued" for item in ws.sent_json)
        release_send.set()
        await asyncio.wait_for(session, 2)
    finally:
        session.cancel()
        await asyncio.gather(session, return_exceptions=True)
    assert [item["event_id"] for item in ws.sent_json if item.get("type") == "session.interaction.queued"] == ids
    metadata_index = next(
        index
        for index, item in enumerate(ws.sent)
        if isinstance(item, dict) and item.get("type") == "video.chunk_metadata"
    )
    assert ws.sent[metadata_index + 1] == b"mp4-chunk-0"
    assert ws.sent_json[-1]["type"] == "session.done"


@pytest.mark.asyncio
async def test_control_ack_outbox_overflow_aborts_before_notification(mocker: MockerFixture):
    sending = asyncio.Event()
    aborted = asyncio.Event()

    async def generate(*_args, **_kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id="req-ws", images=[_fake_video_frames(2)], final_output_type="image", finished=True
        )

    handler, engine, ws = _build_handler_for_async_tests(mocker, mock_generate=generate)
    engine.abort = mocker.AsyncMock(side_effect=lambda *_, **__: aborted.set())

    async def send_bytes(_data):
        sending.set()
        await asyncio.Event().wait()

    mocker.patch.object(ws, "send_bytes", send_bytes)
    tasks_before = asyncio.all_tasks()
    session = asyncio.create_task(handler.handle_session(ws))
    try:
        await asyncio.wait_for(sending.wait(), 1)
        for _ in range(66):
            ws.enqueue(json.dumps({"type": "session.ping"}))
        await asyncio.wait_for(aborted.wait(), 1)
        assert not any(item.get("type") == "error" for item in ws.sent_json)
    finally:
        session.cancel()
        await asyncio.gather(session, return_exceptions=True)
    assert not (asyncio.all_tasks() - tasks_before)


def test_chunk_metadata_preserves_engine_pacing_fields():
    pacing = {"generated_seconds": 1.5, "played_seconds": 0.75, "inflight_seconds": 0.0}
    metadata = OmniStreamingVideoOutputHandler._build_chunk_metadata(
        request_id="req",
        kind="media",
        byte_length=12,
        num_frames=12,
        stream_metadata={"generation_chunk_index": 3, "output_chunk_index": 4, "pacing": pacing},
    )
    assert metadata["output_chunk_index"] == 4
    assert metadata["pacing"] == pacing


def test_chunk_metadata_forwards_model_facts_on_media_chunks_only():
    facts = {"name": "taomate_r1", "chunk_index": 2, "lora_bank": "warm", "clean_commit": False}
    media = OmniStreamingVideoOutputHandler._build_chunk_metadata(
        request_id="req", kind="media", byte_length=8, num_frames=34, stream_metadata={"model": facts}
    )
    assert media["model"] == facts
    trailer = OmniStreamingVideoOutputHandler._build_chunk_metadata(
        request_id="req", kind="trailer", byte_length=8, num_frames=0, stream_metadata={"model": facts}
    )
    assert "model" not in trailer
    plain = OmniStreamingVideoOutputHandler._build_chunk_metadata(
        request_id="req", kind="media", byte_length=8, num_frames=34, stream_metadata={"model": "not-a-dict"}
    )
    assert "model" not in plain


def _image_url(width: int, height: int, color: tuple[int, int, int]) -> str:
    import base64
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class TestStreamingOrderedImageReferences:
    """Ordered image_reference lists reach multi_modal_data.image only for multi-image models."""

    @staticmethod
    def _handler(model_class_name: str | None) -> OmniStreamingVideoOutputHandler:
        handler = object.__new__(OmniStreamingVideoOutputHandler)
        handler._engine_client = SimpleNamespace(
            default_sampling_params_list=[], od_config=SimpleNamespace(model_class_name=model_class_name)
        )
        handler._stage_configs = None
        return handler

    @pytest.mark.parametrize(
        ("overrides", "frames", "seed"),
        [({}, 240, 42), ({"num_frames": 107, "seed": 0}, 107, 0), ({"seconds": "4"}, 96, 42)],
    )
    async def test_r1_deploy_sampling_defaults(self, overrides, frames, seed):
        from vllm_omni.config.stage_config import load_deploy_config
        from vllm_omni.diffusion.request import OmniDiffusionRequest

        deploy = Path(__file__).resolve().parents[3] / "vllm_omni" / "deploy" / "taomate_r1_usp4_realtime.yaml"
        defaults = load_deploy_config(deploy).stages[0].default_sampling_params
        handler = self._handler("TaoMateR1Pipeline")
        handler._engine_client.default_sampling_params_list = [OmniDiffusionSamplingParams(**defaults)]
        request = VideoGenerationRequest(
            prompt="p", image_reference={"image_url": _image_url(4, 4, (0, 0, 0))}, **overrides
        )
        prompt, params, _ = await handler._build_prompt_and_sampling_params(request)
        sampling = OmniDiffusionRequest(prompt=prompt, sampling_params=params, request_id="r1").sampling_params
        assert (sampling.num_frames, sampling.seed) == (frames, seed)

    async def test_r1_missing_image_rejected_before_generation(self, mocker):
        generate = mocker.MagicMock()
        handler, engine, ws = _build_handler_for_async_tests(mocker, mock_generate=generate)
        engine.get_diffusion_od_config.return_value = SimpleNamespace(model_class_name="TaoMateR1Pipeline")

        await handler.handle_session(ws)  # type: ignore[arg-type]

        generate.assert_not_called()
        assert ws.sent_json == [
            {"type": "error", "code": 400, "message": "This model requires between 1 and 9 image references."}
        ]

    async def test_multi_image_model_keeps_reference_order(self):
        request = VideoGenerationRequest(
            prompt="<Picture 1> holds <Picture 2>",
            image_reference=[
                {"image_url": _image_url(6, 4, (255, 0, 0))},
                {"image_url": _image_url(4, 6, (0, 0, 255))},
            ],
        )
        prompt, _, _ = await self._handler("TaoMateR1Pipeline")._build_prompt_and_sampling_params(request)
        images = prompt["multi_modal_data"]["image"]
        assert [image.size for image in images] == [(6, 4), (4, 6)]
        assert images[0].getpixel((0, 0))[:3] == (255, 0, 0)
        assert images[1].getpixel((0, 0))[:3] == (0, 0, 255)

    @pytest.mark.parametrize("modality", ["video", "audio"])
    async def test_r1_rejects_mixed_references(self, modality):
        request = VideoGenerationRequest(
            prompt="p",
            image_reference={"image_url": _image_url(4, 4, (0, 0, 0))},
            **{f"{modality}_reference": {f"{modality}_url": "https://example.com/media"}},
        )
        with pytest.raises(HTTPException) as excinfo:
            await self._handler("TaoMateR1Pipeline")._build_prompt_and_sampling_params(request)
        assert excinfo.value.status_code == HTTPStatus.BAD_REQUEST.value
        assert "only image references" in excinfo.value.detail

    async def test_single_image_model_rejects_a_list(self):
        request = VideoGenerationRequest(prompt="p", image_reference=[{"image_url": _image_url(4, 4, (0, 0, 0))}] * 2)
        with pytest.raises(HTTPException) as excinfo:
            await self._handler("TaoMateH3Pipeline")._build_prompt_and_sampling_params(request)
        assert excinfo.value.status_code == HTTPStatus.BAD_REQUEST.value
        assert "single image reference" in str(excinfo.value.detail)

    async def test_list_longer_than_the_model_limit_is_rejected(self):
        request = VideoGenerationRequest(prompt="p", image_reference=[{"image_url": _image_url(4, 4, (0, 0, 0))}] * 10)
        with pytest.raises(HTTPException) as excinfo:
            await self._handler("TaoMateR1Pipeline")._build_prompt_and_sampling_params(request)
        assert "between 1 and 9" in str(excinfo.value.detail)


@pytest.mark.asyncio
async def test_interaction_event_id_is_bounded_before_queueing(mocker: MockerFixture):
    from vllm_omni.entrypoints.openai.serving_video_output_stream import _SessionProgress

    async def generate(*_args, **_kwargs):
        if False:
            yield

    handler, engine, ws = _build_handler_for_async_tests(mocker, mock_generate=generate)
    responses: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
    await handler._handle_interaction(
        ws,
        {"interaction": {"event_id": "x" * 129, "event": {"prompt": "one"}}},
        request_id="req",
        send_lock=asyncio.Lock(),
        interaction_event_ids=set(),
        interaction_queue=asyncio.Queue(maxsize=64),
        stop_event=asyncio.Event(),
        progress=_SessionProgress(),
        track_playback=True,
        response_queue=responses,
    )
    assert "at most 128" in responses.get_nowait()["message"]
    engine.submit_interaction_async.assert_not_called()


@pytest.mark.asyncio
async def test_stop_after_final_media_cancels_pending_interaction(mocker: MockerFixture):
    delivery_started = asyncio.Event()
    media_sent = asyncio.Event()

    async def generate(*_args, **_kwargs):
        await delivery_started.wait()
        yield OmniRequestOutput.from_diffusion(
            request_id="req-ws", images=[_fake_video_frames(2)], final_output_type="image", finished=True
        )

    handler, engine, ws = _build_handler_for_async_tests(mocker, mock_generate=generate)

    async def submit(*_args, **_kwargs):
        delivery_started.set()
        await asyncio.Event().wait()

    async def send_bytes(data):
        ws.sent.append(data)
        media_sent.set()

    engine.submit_interaction_async = mocker.AsyncMock(side_effect=submit)
    mocker.patch.object(ws, "send_bytes", send_bytes)
    tasks_before = asyncio.all_tasks()
    session = asyncio.create_task(handler.handle_session(ws))
    try:
        ws.enqueue(
            json.dumps(
                {
                    "type": "session.interaction",
                    "interaction": {"event_id": "last", "event": {"prompt": "last update"}},
                }
            )
        )
        await asyncio.wait_for(media_sent.wait(), 1)
        ws.enqueue(json.dumps({"type": "session.stop"}))
        await asyncio.wait_for(session, 1)
    finally:
        session.cancel()
        await asyncio.gather(session, return_exceptions=True)
    engine.abort.assert_awaited()
    assert ws.sent_json[-1]["type"] == "session.done"
    assert ws.sent_json[-1]["stopped"] is True
    # Cancellation response latency is exposed on the stop terminal.
    assert 0 <= ws.sent_json[-1]["stop_latency_s"] < 30
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnected", [False, True])
async def test_session_scope_cancel_during_cleanup_reaps_all_tasks(mocker: MockerFixture, disconnected: bool):
    """A disconnect during cleanup must not strand the other session tasks."""

    async def generate(*_args, **_kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id="req-ws", images=[_fake_video_frames(2)], final_output_type="image", finished=True
        )

        if disconnected:
            raise WebSocketDisconnect()

    handler, engine, ws = _build_handler_for_async_tests(mocker, mock_generate=generate)
    original_control = handler._control_loop
    original_release = handler._release_queued_interactions
    release_completed = False

    async def release_queued_interactions(*args, **kwargs):
        nonlocal release_completed
        # Releasing a queued reservation can yield while waiting for the host RPC.
        await anyio.sleep(0)
        await original_release(*args, **kwargs)
        release_completed = True

    mocker.patch.object(handler, "_release_queued_interactions", release_queued_interactions)
    cleanup_completed = False
    tasks_before = asyncio.all_tasks()
    try:
        with anyio.CancelScope() as scope:

            async def control(*args, **kwargs):
                try:
                    await original_control(*args, **kwargs)
                finally:
                    # Model Starlette cancelling the ASGI scope as the client exits
                    # immediately after receiving session.done.
                    scope.cancel()

            mocker.patch.object(handler, "_control_loop", control)
            await handler.handle_session(ws)
            cleanup_completed = True

    finally:
        remaining = asyncio.all_tasks() - tasks_before
        # Reap leaked tasks on the failing baseline, too.
        for task in remaining:
            task.cancel()
        await asyncio.gather(*remaining, return_exceptions=True)
    assert cleanup_completed
    assert release_completed
    assert not remaining
    if disconnected:
        engine.abort.assert_awaited_once()
    else:
        assert ws.sent_json[-1]["type"] == "session.done"
        engine.abort.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancelled_session_bounds_unresponsive_abort(mocker: MockerFixture):
    async def generate(*_args, **_kwargs):
        raise WebSocketDisconnect()
        yield  # pragma: no cover

    handler, engine, ws = _build_handler_for_async_tests(mocker, mock_generate=generate)
    mocker.patch("vllm_omni.entrypoints.openai.serving_video_output_stream.ABORT_TIMEOUT_S", 0.01)
    abort_exited = asyncio.Event()

    async def abort(request_id, *, timeout=None):
        scope.cancel()
        try:
            await asyncio.Event().wait()
        finally:
            abort_exited.set()

    engine.abort.side_effect = abort
    tasks_before = asyncio.all_tasks()
    scope = anyio.CancelScope()

    async def session():
        with scope:
            await handler.handle_session(ws)

    # Keep the watchdog outside the ASGI scope being cancelled.
    await asyncio.wait_for(session(), timeout=1)
    assert abort_exited.is_set()
    assert not (asyncio.all_tasks() - tasks_before)
    engine.abort.assert_awaited_once_with(ws.sent_json[0]["request_id"], timeout=0.01)


@pytest.mark.asyncio
async def test_video_abort_passes_deadline_to_rpc_waiter(mocker: MockerFixture):
    from functools import partial

    from vllm_omni.engine.omni_engine_base import OmniEngineBase
    from vllm_omni.engine.rpc_result_router import CorrelatedRpcClient
    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.entrypoints.async_omni_base import AsyncOmniBase

    async def generate(*_args, **_kwargs):
        yield  # pragma: no cover

    handler, client, _ws = _build_handler_for_async_tests(mocker, mock_generate=generate)
    mocker.patch("vllm_omni.entrypoints.openai.serving_video_output_stream.ABORT_TIMEOUT_S", 0.1)
    state = mocker.Mock(request_id="internal", external_request_id="external")
    client.request_states = {"internal": state}
    client.abort = partial(AsyncOmni.abort, client)
    client._abort = partial(AsyncOmniBase._abort, client)
    client._pending_submits = {}
    client._settle_pending_submits = partial(AsyncOmniBase._settle_pending_submits, client)
    engine = mocker.Mock(spec=OmniEngineBase)
    engine._shutdown_called = False
    engine.request_queue = mocker.Mock()
    client.engine = engine
    engine.abort_async = partial(OmniEngineBase.abort_async, engine)
    transport = object.__new__(CorrelatedRpcClient)
    transport._request_queue = mocker.Mock()
    transport._router = mocker.Mock()
    waiter = transport._router.register.return_value
    waiter.get.side_effect = queue.Empty
    engine._correlated_rpc_client = transport

    await handler._abort_request("external")

    waiter.get.assert_called_once_with(timeout=0.1)
    transport._router.unregister.assert_called_once()
    message = transport._request_queue.put.call_args.args[0]
    assert message.request_ids == ["internal"]


def _png_data_url(size: tuple[int, int] = (16, 16), *, padding_bytes: int = 0) -> str:
    import base64
    import io

    buf = io.BytesIO()
    if padding_bytes:
        arr = np.random.default_rng(0).integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    else:
        Image.new("RGB", size, (12, 34, 56)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.mark.asyncio
async def test_realtime_reference_timeline_allowlist(mocker: MockerFixture, tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    inside_img = allowed / "hat.png"
    inside_img.touch()
    outside_img = outside_dir / "secret.png"
    outside_img.touch()

    engine = mocker.MagicMock()
    engine.get_diffusion_od_config.return_value = SimpleNamespace(model_class_name="ViduS3Pipeline")
    no_allow = OmniStreamingVideoOutputHandler(engine_client=engine)
    ws_no_allow = _MockVideoOutputWebSocket(
        [
            json.dumps(
                {
                    "type": "session.start",
                    "prompt": "test",
                    "extra_params": {"reference_timeline": [{"start": 0.0, "images": [str(inside_img)]}]},
                }
            )
        ]
    )
    assert await no_allow._receive_start(ws_no_allow) is None
    assert "requires --allowed-local-media-path" in ws_no_allow.sent_json[0]["message"]

    escape_tl = allowed / "escape.json"
    escape_tl.write_text(json.dumps([{"start": 0.0, "images": ["../outside/secret.png"]}]))
    handler = OmniStreamingVideoOutputHandler(engine_client=engine, allowed_local_media_path=str(allowed))
    ws_escape = _MockVideoOutputWebSocket(
        [
            json.dumps(
                {
                    "type": "session.start",
                    "prompt": "test",
                    "extra_params": {"reference_timeline": str(escape_tl)},
                }
            )
        ]
    )
    assert await handler._receive_start(ws_escape) is None
    assert "outside --allowed-local-media-path" in ws_escape.sent_json[0]["message"]

    oversized_tl = allowed / "oversized.json"
    oversized_tl.write_bytes(b" " * (128 * 1024 + 16))
    ws_oversized = _MockVideoOutputWebSocket(
        [
            json.dumps(
                {
                    "type": "session.start",
                    "prompt": "test",
                    "extra_params": {"reference_timeline": str(oversized_tl)},
                }
            )
        ]
    )
    assert await handler._receive_start(ws_oversized) is None
    assert "exceeds" in ws_oversized.sent_json[0]["message"]

    binary_tl = allowed / "binary.bin"
    binary_tl.write_bytes(b"\xff\xfe\x00\x80")
    ws_binary = _MockVideoOutputWebSocket(
        [
            json.dumps(
                {
                    "type": "session.start",
                    "prompt": "test",
                    "extra_params": {"reference_timeline": str(binary_tl)},
                }
            )
        ]
    )
    assert await handler._receive_start(ws_binary) is None
    assert "not valid JSON" in ws_binary.sent_json[0]["message"]

    good_tl = allowed / "good.json"
    good_tl.write_text(json.dumps([{"start": 0.0, "images": ["hat.png"]}, {"start": 1.0, "images": []}]))
    ws_good = _MockVideoOutputWebSocket(
        [
            json.dumps(
                {
                    "type": "session.start",
                    "prompt": "test",
                    "extra_params": {"reference_timeline": str(good_tl)},
                }
            )
        ]
    )
    start = await handler._receive_start(ws_good)
    assert start is not None
    assert start[0].extra_params == {
        "reference_timeline": [
            {"start": 0.0, "images": [str(inside_img.resolve())]},
            {"start": 1.0, "images": []},
        ]
    }


@pytest.mark.asyncio
async def test_realtime_interaction_reference_paths_and_inline_images(mocker: MockerFixture, tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.png"
    outside.touch()
    inside = allowed / "prop.png"
    inside.touch()

    engine = mocker.MagicMock()
    engine.get_diffusion_od_config.return_value = SimpleNamespace(model_class_name="ViduS3Pipeline")
    handler = OmniStreamingVideoOutputHandler(engine_client=engine, allowed_local_media_path=str(allowed))
    ws = _MockVideoOutputWebSocket([])

    async def send_interaction(payload: dict[str, Any], event_id: str):
        responses: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        queue_out: asyncio.Queue[Any] = asyncio.Queue(maxsize=64)
        await handler._handle_interaction(
            ws,
            {"interaction": {"event_id": event_id, "event": {"multi_modal_data": {"reference": payload}}}},
            request_id="req",
            send_lock=asyncio.Lock(),
            interaction_event_ids=set(),
            interaction_queue=queue_out,
            stop_event=asyncio.Event(),
            progress=_SessionProgress(),
            track_playback=False,
            response_queue=responses,
        )
        return responses.get_nowait(), (queue_out.get_nowait() if not queue_out.empty() else None)

    resp, queued = await send_interaction({"reference_image_paths": [str(outside)]}, "evt-out")
    assert resp["type"] == "error"
    assert "outside --allowed-local-media-path" in resp["message"]
    assert queued is None

    resp, queued = await send_interaction({"images": []}, "evt-bad-key")
    assert resp["type"] == "error"
    assert "unsupported keys" in resp["message"]
    assert queued is None

    resp, queued = await send_interaction(
        {"image_references": [{"image_url": "https://example.com/prop.png"}]},
        "evt-remote-url",
    )
    assert resp["type"] == "error"
    assert "data:image/" in resp["message"]
    assert queued is None

    resp, queued = await send_interaction({"reference_image_paths": [str(inside)]}, "evt-path")
    assert resp["type"] == "session.interaction.queued"
    assert queued["event"]["multi_modal_data"]["reference"] == {"reference_image_paths": [str(inside.resolve())]}

    data_url = _png_data_url((16, 16))
    resp, queued = await send_interaction({"image_references": [{"image_url": data_url}]}, "evt-inline")
    assert resp["type"] == "session.interaction.queued"
    decoded = queued["event"]["multi_modal_data"]["reference"]["images"]
    assert len(decoded) == 1 and isinstance(decoded[0], Image.Image) and decoded[0].size == (16, 16)

    no_allow = OmniStreamingVideoOutputHandler(engine_client=engine)
    responses: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
    queue_out: asyncio.Queue[Any] = asyncio.Queue(maxsize=64)
    await no_allow._handle_interaction(
        ws,
        {
            "interaction": {
                "event_id": "evt-clear",
                "event": {"multi_modal_data": {"reference": {"image_references": []}}},
            }
        },
        request_id="req",
        send_lock=asyncio.Lock(),
        interaction_event_ids=set(),
        interaction_queue=queue_out,
        stop_event=asyncio.Event(),
        progress=_SessionProgress(),
        track_playback=False,
        response_queue=responses,
    )
    assert responses.get_nowait()["type"] == "session.interaction.queued"
    assert queue_out.get_nowait()["event"]["multi_modal_data"]["reference"] == {"images": []}


@pytest.mark.asyncio
async def test_unsupported_reference_rejected_before_media_budget_or_decode(mocker, monkeypatch):
    from vllm_omni.diffusion.interaction.registry import STRUCTURED_HANDLER_REGISTRY

    engine = mocker.MagicMock()
    engine.get_diffusion_od_config.return_value = SimpleNamespace(model_class_name="HeliosPipeline")
    handler = OmniStreamingVideoOutputHandler(engine_client=engine)
    decode = mocker.patch("vllm_omni.entrypoints.openai.serving_video_output_stream._decode_base64_image")
    refs = [{"image_url": _png_data_url((320, 320), padding_bytes=1)}]
    mm = {"reference": {"image_references": refs}}
    msg = {"type": "session.interaction", "interaction": {"event_id": "ref", "event": {"multi_modal_data": mm}}}
    raw = json.dumps(msg)
    assert len(raw) > 128 * 1024
    assert not handler._within_control_message_budget(raw, msg)
    with pytest.raises(ValueError, match="does not support reference"):
        await handler._normalize_interaction_multi_modal_data(mm)
    request = VideoGenerationRequest(prompt="hello", extra_params={"reference_image_references": refs})
    with pytest.raises(HTTPException, match="does not support reference"):
        await handler._build_prompt_and_sampling_params(request)
    decode.assert_not_called()

    monkeypatch.setitem(STRUCTURED_HANDLER_REGISTRY["HeliosPipeline"], "reference", SimpleNamespace(max_images=None))
    assert handler._within_control_message_budget(raw, msg)
    inflated_raw = " " * (128 * 1024 + 64) + raw
    assert len(inflated_raw) <= 4 * 1024 * 1024
    assert handler._within_control_message_budget(inflated_raw, msg)
    assert handler._max_reference_interaction_images() is None


@pytest.mark.asyncio
async def test_realtime_control_loop_large_image_reference_vs_prompt_limit(mocker: MockerFixture):
    large_url = _png_data_url((320, 320), padding_bytes=1)
    assert len(large_url) > 128 * 1024

    large_prompt_msg = json.dumps(
        {
            "type": "session.interaction",
            "interaction": {"event_id": "big-prompt", "event": {"prompt": "a" * (128 * 1024 + 64)}},
        }
    )
    large_ref_msg = json.dumps(
        {
            "type": "session.interaction",
            "interaction": {
                "event_id": "big-ref",
                "event": {"multi_modal_data": {"reference": {"image_references": [{"image_url": large_url}]}}},
            },
        }
    )
    stop_msg = json.dumps({"type": "session.stop"})

    engine = mocker.MagicMock()
    engine.get_diffusion_od_config.return_value = SimpleNamespace(model_class_name="ViduS3Pipeline")
    engine.abort = mocker.AsyncMock()
    handler = OmniStreamingVideoOutputHandler(engine_client=engine)
    ws = _MockVideoOutputWebSocket([large_prompt_msg, large_ref_msg, stop_msg])
    responses: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
    interaction_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=64)
    stop_event = asyncio.Event()

    await handler._control_loop(
        ws,
        "req-1",
        stop_event,
        asyncio.Lock(),
        _SessionProgress(),
        set(),
        interaction_queue,
        stop_received_at=[],
        response_queue=responses,
    )

    first_resp = responses.get_nowait()
    assert first_resp["type"] == "error"
    assert first_resp["message"] == "control message too large"
    second_resp = responses.get_nowait()
    assert second_resp["type"] == "session.interaction.queued"
    assert second_resp["event_id"] == "big-ref"
    queued = interaction_queue.get_nowait()
    assert queued["event"]["multi_modal_data"]["reference"]["images"][0].size == (320, 320)


@pytest.mark.asyncio
async def test_realtime_start_reference_image_references_decoded_and_redacted(mocker: MockerFixture):
    engine = mocker.MagicMock()
    engine.get_diffusion_od_config.return_value = SimpleNamespace(model_class_name="ViduS3Pipeline")
    engine.default_sampling_params_list = [OmniDiffusionSamplingParams()]
    handler = OmniStreamingVideoOutputHandler(engine_client=engine)
    data_url = _png_data_url((24, 24))
    req = VideoGenerationRequest(
        prompt="hello",
        extra_params={"reference_image_references": [{"image_url": data_url}], "backbone_resolution": "384"},
    )
    public = handler._public_start_config(req)
    assert "reference_image_references" not in public["extra_params"]
    assert public["extra_params"]["backbone_resolution"] == "384"

    prompt, gen_params, _vp = await handler._build_prompt_and_sampling_params(req)
    assert "reference_image_references" not in gen_params.extra_args
    refs = prompt["multi_modal_data"]["reference_images"]
    assert len(refs) == 1 and isinstance(refs[0], Image.Image) and refs[0].size == (24, 24)


@pytest.mark.asyncio
async def test_realtime_control_loop_parsed_budgets_mixed_and_escaped_keys(mocker: MockerFixture):
    from vllm_omni.entrypoints.openai.errors import InvalidInputReferenceError

    large_url = _png_data_url((320, 320), padding_bytes=1)
    assert len(large_url) > 128 * 1024
    small_url = _png_data_url((16, 16))

    mixed_valid_escaped = json.dumps(
        {
            "type": "session.interaction",
            "interaction": {
                "event_id": "mixed-ok",
                "event": {
                    "prompt": "wear varsity jacket",
                    "multi_modal_data": {"reference": {"image_references": [{"image_url": large_url}]}},
                },
            },
        }
    ).replace('"image_references"', '"image\\u005freferences"')
    assert '"image_references"' not in mixed_valid_escaped

    mixed_oversized_control = json.dumps(
        {
            "type": "session.interaction",
            "interaction": {
                "event_id": "mixed-oversized-prompt",
                "event": {
                    "prompt": "p" * (128 * 1024 + 64),
                    "multi_modal_data": {"reference": {"image_references": [{"image_url": small_url}]}},
                },
            },
        }
    )

    smuggled_prompt_key_text = json.dumps(
        {
            "type": "session.interaction",
            "interaction": {
                "event_id": "smuggled-text",
                "event": {"prompt": '"image_references"' + ("x" * (128 * 1024 + 64))},
            },
        }
    )
    stop_msg = json.dumps({"type": "session.stop"})

    class _OdConfig:
        model_class_name = "ViduS3Pipeline"

    engine = mocker.MagicMock()
    engine.get_diffusion_od_config.return_value = _OdConfig()
    engine.abort = mocker.AsyncMock()
    handler = OmniStreamingVideoOutputHandler(engine_client=engine)
    ws = _MockVideoOutputWebSocket([mixed_valid_escaped, mixed_oversized_control, smuggled_prompt_key_text, stop_msg])
    responses: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
    interaction_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=64)
    stop_event = asyncio.Event()

    await handler._control_loop(
        ws,
        "req-budgets",
        stop_event,
        asyncio.Lock(),
        _SessionProgress(),
        set(),
        interaction_queue,
        stop_received_at=[],
        response_queue=responses,
    )

    resp1 = responses.get_nowait()
    assert resp1["type"] == "session.interaction.queued"
    assert resp1["event_id"] == "mixed-ok"
    queued = interaction_queue.get_nowait()
    assert queued["event"]["prompt"] == "wear varsity jacket"
    assert queued["event"]["multi_modal_data"]["reference"]["images"][0].size == (320, 320)

    resp2 = responses.get_nowait()
    assert resp2["type"] == "error" and resp2["message"] == "control message too large"
    resp3 = responses.get_nowait()
    assert resp3["type"] == "error" and resp3["message"] == "control message too large"

    too_many_refs = [{"image_url": small_url} for _ in range(4)]
    with pytest.raises(InvalidInputReferenceError, match="supports at most 3 images"):
        await handler._normalize_interaction_multi_modal_data({"reference": {"image_references": too_many_refs}})

    with pytest.raises(InvalidInputReferenceError, match="data:image/"):
        await handler._normalize_interaction_multi_modal_data(
            {"reference": {"image_references": [{"image_url": "data:image/png;base64"}]}}
        )

    upper_url = "DATA:IMAGE/PNG;base64," + small_url.split(",", 1)[1]
    upper_norm = await handler._normalize_interaction_multi_modal_data(
        {"reference": {"image_references": [{"image_url": upper_url}]}}
    )
    assert upper_norm["reference"]["images"][0].size == (16, 16)


@pytest.mark.asyncio
async def test_realtime_slow_reference_image_decode_does_not_block_other_session(mocker: MockerFixture):
    import threading

    import vllm_omni.entrypoints.openai.serving_video_output_stream as stream_mod

    decode_started = threading.Event()
    allow_finish = threading.Event()
    real_decode = stream_mod._decode_base64_image

    def slow_decode(data_url: str, *, source: str) -> Image.Image:
        decode_started.set()
        assert allow_finish.wait(timeout=5.0)
        return real_decode(data_url, source=source)

    mocker.patch.object(stream_mod, "_decode_base64_image", side_effect=slow_decode)

    engine = mocker.MagicMock()
    engine.get_diffusion_od_config.return_value = SimpleNamespace(model_class_name="ViduS3Pipeline")
    engine.abort = mocker.AsyncMock()
    handler = OmniStreamingVideoOutputHandler(engine_client=engine)
    data_url = _png_data_url((16, 16))

    responses_1: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
    queue_1: asyncio.Queue[Any] = asyncio.Queue(maxsize=64)
    task_1 = asyncio.create_task(
        handler._handle_interaction(
            _MockVideoOutputWebSocket([]),
            {
                "interaction": {
                    "event_id": "slow-img",
                    "event": {"multi_modal_data": {"reference": {"image_references": [{"image_url": data_url}]}}},
                }
            },
            request_id="req-slow",
            send_lock=asyncio.Lock(),
            interaction_event_ids=set(),
            interaction_queue=queue_1,
            stop_event=asyncio.Event(),
            progress=_SessionProgress(),
            track_playback=False,
            response_queue=responses_1,
        )
    )

    assert await asyncio.to_thread(decode_started.wait, 5.0)
    assert not task_1.done()

    responses_2: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
    ws_2 = _MockVideoOutputWebSocket([json.dumps({"type": "session.ping"}), json.dumps({"type": "session.stop"})])
    await asyncio.wait_for(
        handler._control_loop(
            ws_2,
            "req-fast",
            asyncio.Event(),
            asyncio.Lock(),
            _SessionProgress(),
            set(),
            asyncio.Queue(maxsize=64),
            stop_received_at=[],
            response_queue=responses_2,
        ),
        timeout=2.0,
    )
    assert responses_2.get_nowait() == {"type": "session.pong"}
    assert not task_1.done()

    allow_finish.set()
    await asyncio.wait_for(task_1, timeout=2.0)
    assert responses_1.get_nowait()["type"] == "session.interaction.queued"


def _video_payload(shape: tuple[int, ...], kind: str) -> np.ndarray | torch.Tensor:
    if kind == "numpy":
        return np.zeros(shape, dtype=np.uint8)
    if kind == "torch":
        return torch.zeros(shape, dtype=torch.uint8)
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["numpy", "torch"])
@pytest.mark.parametrize(
    ("shape", "frame_count", "normalized_shape"),
    [
        pytest.param((3, 8, 16, 16), 8, (8, 16, 16, 3), id="channel-first-rgb"),
        pytest.param((4, 6, 12, 10), 6, (6, 12, 10, 4), id="channel-first-rgba"),
        pytest.param((8, 3, 16, 16), 8, (8, 16, 16, 3), id="frames-channel-second"),
        pytest.param((8, 16, 16, 3), 8, (8, 16, 16, 3), id="frames-first"),
        pytest.param((16, 16, 3), 1, (16, 16, 3), id="single-frame-hwc"),
        pytest.param((3, 16, 16), 1, (3, 16, 16), id="single-frame-chw"),
        pytest.param((3, 8, 16, 3), 3, (3, 8, 16, 3), id="ambiguous-3-t-h-3"),
        pytest.param((3, 8, 16, 4), 3, (3, 8, 16, 4), id="ambiguous-3-t-h-4"),
        pytest.param((4, 8, 16, 3), 4, (4, 8, 16, 3), id="ambiguous-4-t-h-3"),
        pytest.param((4, 8, 16, 4), 4, (4, 8, 16, 4), id="ambiguous-4-t-h-4"),
        pytest.param((3, 4, 16, 3), 3, (3, 4, 16, 3), id="ambiguous-3-4-h-3"),
        pytest.param((4, 3, 16, 4), 4, (4, 3, 16, 4), id="ambiguous-4-3-h-4"),
        pytest.param((3, 4, 8, 16), 4, (4, 8, 16, 3), id="leading-channel-over-second"),
        pytest.param((4, 3, 8, 16), 3, (3, 8, 16, 4), id="leading-rgba-over-second"),
    ],
)
def test_num_video_frames_matches_encoded_layout(
    shape: tuple[int, ...],
    frame_count: int,
    normalized_shape: tuple[int, ...],
    kind: str,
) -> None:
    """Streaming metadata must count the frames the encoder actually emits."""
    video = _video_payload(shape, kind)
    if kind == "numpy":
        normalized = video_api_utils._normalize_single_video_array(video)
    else:
        normalized = video_api_utils._normalize_video_tensor(video)
    encoded = video_api_utils._coerce_video_to_uint8_frames(video)

    assert tuple(normalized.shape) == normalized_shape
    assert OmniStreamingVideoOutputHandler._num_video_frames(video) == frame_count
    assert encoded.shape[0] == frame_count

    result = OmniRequestOutput.from_diffusion(
        request_id="frames",
        images=[],
        multimodal_output={"video": video},
        final_output_type="video",
    )
    encoder = SimpleNamespace(encode=lambda *_args, **_kwargs: b"chunk")
    _chunk, metadata = next(OmniStreamingVideoOutputHandler(None)._encode_generation_result(result, "frames", encoder))
    assert metadata["num_frames"] == frame_count
    assert metadata["kind"] == "media"


@pytest.mark.parametrize("kind", ["numpy", "torch"])
@pytest.mark.parametrize("shape", [(0, 16, 3), (3, 0, 16, 16)], ids=["empty-hwc", "empty-cthw"])
def test_empty_video_chunk_with_real_encoder(mocker: MockerFixture, shape: tuple[int, ...], kind: str) -> None:
    async def generate(*_args, **_kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id="empty",
            images=[],
            multimodal_output={"video": _video_payload(shape, kind)},
            final_output_type="video",
            finished=True,
        )

    app, _, engine = _build_test_app(mocker=mocker, streaming_chunks=[], mock_generate=generate)
    engine.streaming_encoder_factory.side_effect = video_api_utils.create_streaming_video_encoder

    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "A forest."})
        assert ws.receive_json()["type"] == "video.start"
        metadata, chunk = _receive_video_chunk(ws)
        assert metadata["kind"] == "media"
        assert metadata["num_frames"] == metadata["byte_length"] == 0
        assert chunk == b""
        assert ws.receive_json()["type"] == "session.done"


def test_leading_audio_without_frames_fails_before_chunk_metadata(mocker: MockerFixture) -> None:
    async def generate(*_args, **_kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id="leading-audio",
            images=[],
            multimodal_output={
                "video": np.empty((3, 0, 16, 16), dtype=np.uint8),
                "audio": np.zeros(2400, dtype=np.float32),
                "metadata": {"audio": {"sample_rate": 24000}},
            },
            final_output_type="video",
            finished=True,
        )

    app, _, engine = _build_test_app(mocker=mocker, streaming_chunks=[], mock_generate=generate)
    engine.streaming_encoder_factory.side_effect = video_api_utils.create_streaming_video_encoder

    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "A forest."})
        assert ws.receive_json()["type"] == "video.start"
        error = ws.receive_json()
        assert error["type"] == "error"
        assert "before the first video frame" in error["message"]


def test_num_video_frames_counts_a_frame_list() -> None:
    frames = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(5)]

    assert OmniStreamingVideoOutputHandler._num_video_frames(frames) == 5
    assert video_api_utils._coerce_video_to_uint8_frames(frames).shape[0] == 5
