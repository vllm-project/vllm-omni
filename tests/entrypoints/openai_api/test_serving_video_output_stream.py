# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for `/v1/realtime/video` WebSocket video output streaming."""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from collections.abc import AsyncGenerator, Callable, Sequence
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, MagicMock

import anyio
import numpy as np
import pytest
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pytest_mock import MockerFixture
from starlette.testclient import TestClient

from tests.helpers.media import generate_synthetic_image
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest
from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler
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
    stage_configs: Sequence[object] | None = None,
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


class _DrainStallingVideoOutputWebSocket(_MockVideoOutputWebSocket):
    """Accepts frames of one type into the transport, then never finishes draining them."""

    def __init__(self, messages: list[str], stalled_type: str) -> None:
        super().__init__(messages)
        self._stalled_type = stalled_type
        self._drained = asyncio.Event()
        self.frame_accepted = asyncio.Event()

    async def send_json(self, data: dict) -> None:
        await super().send_json(data)
        if data.get("type") == self._stalled_type:
            self.frame_accepted.set()
            await self._drained.wait()


class _SingleOutputEngine:
    """Emits one generation output; an unfinished request then stays silent until aborted."""

    def __init__(self, *, finished: bool) -> None:
        self._finished = finished
        self._aborted = asyncio.Event()

    async def generate(
        self,
        *,
        prompt: object,
        request_id: str,
        sampling_params_list: object,
    ) -> AsyncGenerator[OmniRequestOutput, None]:
        del prompt, sampling_params_list
        yield OmniRequestOutput.from_diffusion(
            request_id=request_id,
            images=[_fake_video_frames(2)],
            finished=self._finished,
        )
        if not self._finished:
            await self._aborted.wait()

    async def abort(self, request_id: str, *, timeout: float | None = None) -> None:
        del request_id, timeout
        self._aborted.set()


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


def test_video_stream_perf_disabled_adds_no_perf_fields_or_clock_reads(mocker: MockerFixture):
    import vllm_omni.entrypoints.openai.serving_video_output_stream as stream_mod

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1, "stage_0_gen_ms": 150.0},
            peak_memory_mb=1024.0,
            finished=True,
        )

    app, handler, _engine = _build_test_app(
        mocker=mocker,
        streaming_chunks=[(b"media0", True)],
        mock_generate=generate,
        final_chunk=b"trailer0",
    )
    assert handler._is_video_stream_perf_enabled() is False
    perf_counter_spy = mocker.spy(stream_mod, "_perf_counter")

    with TestClient(app).websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "a cat", "num_frames": 9})
        start_msg = ws.receive_json()
        assert start_msg["type"] == "video.start"
        media_meta, media_bytes = _receive_video_chunk(ws)
        assert media_bytes == b"media0"
        assert "perf" not in media_meta
        trailer_meta, trailer_bytes = _receive_video_chunk(ws)
        assert trailer_bytes == b"trailer0"
        assert trailer_meta["kind"] == "trailer"
        assert "perf" not in trailer_meta
        done_msg = ws.receive_json()
        assert done_msg["type"] == "session.done"
        assert "perf" not in done_msg

    perf_counter_spy.assert_not_called()


def test_video_stream_perf_enabled_emits_deltas_trailer_and_done_summary(mocker: MockerFixture):
    async def generate(**kwargs):
        out0 = OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={
                "LingBot.text_encoder.forward": 0.05,
                "LingBot.diffuse": 0.2,
                "LingBot._streaming_decode_chunk": 0.04,
                "stage_0_gen_ms": 290.0,
                "ar_stage_0": 0.123,
                "bad_nan": float("nan"),
                "bad_bool": True,  # type: ignore[dict-item]
            },
            peak_memory_mb=1234.56789,
            multimodal_output={"metadata": {"ar_diffusion": {"chunk_index": 0}}},
            finished=False,
        )
        out0.chunk_index = 0  # type: ignore[attr-defined]
        yield out0
        out1 = OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={
                "LingBot.text_encoder.forward": 0.05,
                "LingBot.diffuse": 0.45,
                "LingBot._streaming_decode_chunk": 0.09,
                "stage_0_gen_ms": 590.0,
                "ar_stage_0": 0.456,
            },
            peak_memory_mb=1500.25,
            multimodal_output={"metadata": {"ar_diffusion": {"chunk_index": 1}}},
            finished=True,
        )
        yield out1

    stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            engine_args=SimpleNamespace(enable_diffusion_pipeline_profiler=True),
        )
    ]
    app, handler, _engine = _build_test_app(
        mocker=mocker,
        streaming_chunks=[(b"media0", False), (b"media1", True)],
        mock_generate=generate,
        final_chunk=b"trailer",
        stage_configs=stage_configs,
    )
    assert handler._is_video_stream_perf_enabled() is True

    with TestClient(app).websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "a cat", "num_frames": 21})
        assert ws.receive_json()["type"] == "video.start"
        meta0, _ = _receive_video_chunk(ws)
        meta1, _ = _receive_video_chunk(ws)
        trailer_meta, _ = _receive_video_chunk(ws)
        done_msg = ws.receive_json()

    perf0 = meta0["perf"]
    assert perf0["schema_version"] == 1
    assert perf0["generation_chunk_index"] == 0
    assert perf0["stage_durations_inclusive"] is True
    assert perf0["stage_durations_ms"] == {
        "LingBot.text_encoder.forward": 50.0,
        "LingBot.diffuse": 200.0,
        "LingBot._streaming_decode_chunk": 40.0,
    }
    assert "stage_0_gen_ms" not in perf0["stage_durations_ms"]
    assert "ar_stage_0" not in perf0["stage_durations_ms"]
    assert "bad_nan" not in perf0["stage_durations_ms"]
    assert "bad_bool" not in perf0["stage_durations_ms"]
    assert perf0["encode_queue_ms"] >= 0.0
    assert perf0["media_encode_ms"] >= 0.0
    assert perf0["peak_memory_mb"] == 1234.5679
    assert perf0["memory_scope"] == "request_peak_reserved_mib"
    assert perf0["memory_rank"] == 0

    perf1 = meta1["perf"]
    assert perf1["generation_chunk_index"] == 1
    assert perf1["stage_durations_ms"] == {
        "LingBot.text_encoder.forward": 0.0,
        "LingBot.diffuse": 250.0,
        "LingBot._streaming_decode_chunk": 50.0,
    }
    assert "ar_stage_0" not in perf1["stage_durations_ms"]
    assert perf1["peak_memory_mb"] == 1500.25

    tperf = trailer_meta["perf"]
    assert tperf["schema_version"] == 1
    assert tperf["encode_queue_ms"] >= 0.0
    assert tperf["trailer_flush_ms"] >= 0.0

    dperf = done_msg["perf"]
    assert dperf["schema_version"] == 1
    assert dperf["chunks_sent"] == 3
    assert dperf["trailer_flush_ms"] == tperf["trailer_flush_ms"]
    assert dperf["send_wait_ms_truncated"] is False
    assert [entry["transport_chunk_index"] for entry in dperf["send_wait_ms"]] == [0, 1, 2]
    assert dperf["send_wait_ms_summary"]["count"] == 3
    assert dperf["send_wait_ms_summary"]["max"] >= dperf["send_wait_ms_summary"]["mean"] >= 0.0


def test_video_stream_perf_enabled_from_typed_stage0_diffusion_config_out_of_process(mocker: MockerFixture):
    """Out-of-process stage client exposes metadata-only od_config; gate must read stage0.diffusion_config."""
    from vllm_omni.config.omni_config import VllmOmniDiffusionStageConfig
    from vllm_omni.config.stage_config import StageExecutionType, StagePipelineConfig

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.15},
            peak_memory_mb=1024.0,
            finished=True,
        )

    stage0_enabled = VllmOmniDiffusionStageConfig(
        stage_pipeline_config=StagePipelineConfig(
            stage_id=0,
            model_stage="diffusion",
            execution_type=StageExecutionType.DIFFUSION,
            final_output=True,
            final_output_type="video",
        ),
        diffusion_config={"enable_diffusion_pipeline_profiler": True},
    )
    stage0_disabled = VllmOmniDiffusionStageConfig(
        stage_pipeline_config=StagePipelineConfig(
            stage_id=0,
            model_stage="diffusion",
            execution_type=StageExecutionType.DIFFUSION,
            final_output=True,
            final_output_type="video",
        ),
        diffusion_config={"enable_diffusion_pipeline_profiler": False},
    )

    class _OutOfProcessClient:
        def __init__(self, stage_configs: list[Any]) -> None:
            self.stage_configs = stage_configs
            self.default_sampling_params_list = [OmniDiffusionSamplingParams()]
            self.abort = mocker.AsyncMock()
            self.submit_interaction_async = mocker.AsyncMock()
            self.generate = generate

        def get_diffusion_od_config(self) -> Any:
            # Matches OmniEngineBase.get_diffusion_od_config(): metadata-only view without profiler flag.
            return SimpleNamespace(
                model_class_name="LingBotWorldPipeline",
                supports_multimodal_inputs=True,
                max_multimodal_image_inputs=1,
                supports_mixed_reference_inputs=False,
            )

    class _FakeEncoder:
        def encode(self, video, audio=None, *, audio_sample_rate=None):
            del video, audio, audio_sample_rate
            return b"media0"

        def close(self):
            return b"trailer0"

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.create_streaming_video_encoder",
        return_value=_FakeEncoder(),
    )
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.build_stage_sampling_params_list",
        return_value=[OmniDiffusionSamplingParams()],
    )

    disabled_client = _OutOfProcessClient([stage0_disabled])
    disabled_handler = OmniStreamingVideoOutputHandler(
        engine_client=disabled_client,  # type: ignore[arg-type]
        model_name="test-model",
        stage_configs=disabled_client.stage_configs,
    )
    assert disabled_handler._is_video_stream_perf_enabled() is False

    enabled_client = _OutOfProcessClient([stage0_enabled])
    enabled_handler = OmniStreamingVideoOutputHandler(
        engine_client=enabled_client,  # type: ignore[arg-type]
        model_name="test-model",
        stage_configs=enabled_client.stage_configs,
    )
    assert enabled_handler._is_video_stream_perf_enabled() is True

    app = FastAPI()

    @app.websocket("/v1/realtime/video")
    async def ws_endpoint(websocket: WebSocket):
        await enabled_handler.handle_session(websocket)

    with TestClient(app).websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "a cat", "num_frames": 9})
        assert ws.receive_json()["type"] == "video.start"
        media_meta, _ = _receive_video_chunk(ws)
        trailer_meta, _ = _receive_video_chunk(ws)
        done_msg = ws.receive_json()

    assert media_meta["perf"]["stage_durations_ms"] == {"LingBot.diffuse": 150.0}
    assert trailer_meta["perf"]["trailer_flush_ms"] >= 0.0
    assert done_msg["perf"]["chunks_sent"] == 2


def test_video_stream_perf_multi_packet_and_zero_packet_accounting(mocker: MockerFixture):
    from vllm_omni.entrypoints.openai.serving_video_output_stream import _VideoStreamPerfState

    state = _VideoStreamPerfState()
    res0 = OmniRequestOutput.from_diffusion(
        request_id="req",
        images=[],
        stage_durations={"LingBot.diffuse": 0.1},
        peak_memory_mb=500.0,
    )
    res0.chunk_index = 5  # type: ignore[attr-defined]
    # Zero packets emitted for res0 -> keep keyed by its own generation_chunk_index.
    state.attach_media_perf(res0, [], encode_queue_ms=1.0, media_encode_ms=2.0)

    res1 = OmniRequestOutput.from_diffusion(
        request_id="req",
        images=[],
        stage_durations={"LingBot.diffuse": 0.25},
        peak_memory_mb=600.0,
    )
    res1.chunk_index = 6  # type: ignore[attr-defined]
    pkt_a: dict[str, Any] = {"kind": "media"}
    pkt_b: dict[str, Any] = {"kind": "media"}
    state.attach_media_perf(res1, [(b"a", pkt_a), (b"b", pkt_b)], encode_queue_ms=1.5, media_encode_ms=3.0)

    assert pkt_a["perf"]["generation_chunk_index"] == 6
    # Chunk 6 keeps ONLY its own delta (150ms); warmup chunk 5 stays separate in pending_samples.
    assert pkt_a["perf"]["stage_durations_ms"] == {"LingBot.diffuse": 150.0}
    assert pkt_a["perf"]["encode_queue_ms"] == 1.5
    assert pkt_a["perf"]["media_encode_ms"] == 3.0
    assert pkt_a["perf"]["peak_memory_mb"] == 600.0
    assert pkt_a["perf"]["pending_samples"] == [
        {
            "generation_chunk_index": 5,
            "stage_durations_ms": {"LingBot.diffuse": 100.0},
            "stage_durations_inclusive": True,
            "encode_queue_ms": 1.0,
            "media_encode_ms": 2.0,
            "peak_memory_mb": 500.0,
            "memory_scope": "request_peak_reserved_mib",
            "memory_rank": 0,
        }
    ]
    # Second packet of same generation result must NOT double-count stage_durations_ms
    assert pkt_b["perf"] == {
        "schema_version": 1,
        "generation_chunk_index": 6,
        "worker_metrics_emitted": False,
    }

    # Trailing zero-packet results without trailer bytes are preserved in build_done_perf with indices.
    res2 = OmniRequestOutput.from_diffusion(
        request_id="req",
        images=[],
        stage_durations={"LingBot.diffuse": 0.45},
        peak_memory_mb=650.0,
    )
    res2.chunk_index = 7  # type: ignore[attr-defined]
    state.attach_media_perf(res2, [], encode_queue_ms=0.5, media_encode_ms=1.2)
    done_perf = state.build_done_perf(chunks_sent=2)
    assert done_perf["pending_samples"] == [
        {
            "generation_chunk_index": 7,
            "stage_durations_ms": {"LingBot.diffuse": 200.0},
            "stage_durations_inclusive": True,
            "encode_queue_ms": 0.5,
            "media_encode_ms": 1.2,
            "peak_memory_mb": 650.0,
            "memory_scope": "request_peak_reserved_mib",
            "memory_rank": 0,
        }
    ]
    # Flushing via trailer clears pending samples so done_perf does not duplicate them.
    trailer_perf = state.build_trailer_perf()
    assert len(trailer_perf["pending_samples"]) == 1
    assert trailer_perf["pending_samples"][0]["generation_chunk_index"] == 7
    assert "pending_samples" not in state.build_done_perf(chunks_sent=3)


def test_video_stream_perf_truncates_send_wait_entries_at_512():
    from vllm_omni.entrypoints.openai.serving_video_output_stream import _VideoStreamPerfState

    state = _VideoStreamPerfState()
    for i in range(600):
        state.record_send_wait(i, float(i + 1))

    # Server-side sample retention must stay bounded to 512 entries.
    assert len(state.send_wait_retained_ms) == 512
    assert len(state.send_wait_entries) == 512

    done_perf = state.build_done_perf(chunks_sent=600)
    assert done_perf["chunks_sent"] == 600
    assert done_perf["send_wait_ms_truncated"] is True
    assert len(done_perf["send_wait_ms"]) == 512
    assert done_perf["send_wait_ms"][0] == {"transport_chunk_index": 0, "send_wait_ms": 1.0}
    assert done_perf["send_wait_ms"][-1] == {"transport_chunk_index": 511, "send_wait_ms": 512.0}
    summary = done_perf["send_wait_ms_summary"]
    assert summary["count"] == 600
    assert summary["mean"] == pytest.approx(300.5)
    assert summary["max"] == 600.0
    assert summary["truncated"] is True
    assert summary["partial_percentiles"] is True
    assert summary["percentiles_sample_count"] == 512


def test_video_stream_perf_enabled_on_stopped_session_done(mocker: MockerFixture):
    proceed = asyncio.Event()

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            finished=False,
        )
        await proceed.wait()
        raise RuntimeError("aborted after stop")

    stage_configs = [
        {
            "stage_type": "diffusion",
            "final_output": True,
            "final_output_type": "video",
            "engine_args": {"enable_diffusion_pipeline_profiler": True},
        }
    ]
    app, _handler, engine = _build_test_app(
        mocker=mocker,
        streaming_chunks=[(b"media0", False)],
        mock_generate=generate,
        stage_configs=stage_configs,
    )

    async def abort_side_effect(*_args, **_kwargs):
        proceed.set()

    engine.abort.side_effect = abort_side_effect

    with TestClient(app).websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "stop test", "num_frames": 21})
        assert ws.receive_json()["type"] == "video.start"
        meta0, _ = _receive_video_chunk(ws)
        assert "perf" in meta0
        ws.send_json({"type": "session.stop"})
        done_msg = ws.receive_json()

    assert done_msg["type"] == "session.done"
    assert done_msg["stopped"] is True
    assert done_msg["perf"]["chunks_sent"] == 1
    assert done_msg["perf"]["send_wait_ms_summary"]["count"] == 1
    assert isinstance(done_msg["perf"]["trailer_flush_ms"], float)
    assert done_msg["perf"]["trailer_flush_ms"] >= 0.0


@pytest.mark.asyncio
async def test_video_stream_perf_early_stop_break_records_timed_trailer_flush(mocker: MockerFixture):
    """When stop breaks iteration before normal drain, timed encoder close records trailer_flush_ms."""
    chunk0_sent = asyncio.Event()
    proceed_chunk1 = asyncio.Event()

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            finished=False,
        )
        await proceed_chunk1.wait()
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.2},
            finished=True,
        )

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", False), (b"media1", True)],
    )
    handler._stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=True),
        )
    ]

    orig_send_bytes = ws.send_bytes

    async def tracking_send_bytes(data: bytes) -> None:
        await orig_send_bytes(data)
        chunk0_sent.set()

    ws.send_bytes = tracking_send_bytes  # type: ignore[method-assign]

    async def abort_side_effect(*_args, **_kwargs):
        proceed_chunk1.set()

    engine.abort.side_effect = abort_side_effect

    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    await asyncio.wait_for(chunk0_sent.wait(), timeout=2.0)
    ws.enqueue(json.dumps({"type": "session.stop"}))
    await asyncio.wait_for(session_task, timeout=2.0)

    done_msgs = [m for m in ws.sent_json if m.get("type") == "session.done"]
    assert len(done_msgs) == 1
    done_perf = done_msgs[0]["perf"]
    assert done_msgs[0]["stopped"] is True
    assert done_perf["chunks_sent"] == 1
    assert isinstance(done_perf["trailer_flush_ms"], float)
    assert done_perf["trailer_flush_ms"] >= 0.0


@pytest.mark.asyncio
async def test_video_stream_perf_early_stop_close_wait_is_bounded(mocker: MockerFixture):
    """If encoder.close() stalls on early stop, bounded wait avoids hanging session.done."""
    import threading

    import vllm_omni.entrypoints.openai.serving_video_output_stream as stream_mod

    mocker.patch.object(stream_mod, "_PERF_EARLY_CLOSE_WAIT_TIMEOUT", 0.05)
    release_close = threading.Event()
    chunk0_sent = asyncio.Event()
    proceed_chunk1 = asyncio.Event()

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            finished=False,
        )
        await proceed_chunk1.wait()
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.2},
            finished=True,
        )

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", False), (b"media1", True)],
    )
    handler._stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=True),
        )
    ]

    class _SlowCloseEncoder:
        def __init__(self) -> None:
            self.calls = 0

        def encode(self, video, audio=None, *, audio_sample_rate=None):
            del video, audio, audio_sample_rate
            idx = self.calls
            self.calls += 1
            return b"media0" if idx == 0 else b"media1"

        def close(self):
            release_close.wait(timeout=2.0)
            return b""

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video_output_stream.create_streaming_video_encoder",
        return_value=_SlowCloseEncoder(),
    )

    orig_send_bytes = ws.send_bytes

    async def tracking_send_bytes(data: bytes) -> None:
        await orig_send_bytes(data)
        chunk0_sent.set()

    ws.send_bytes = tracking_send_bytes  # type: ignore[method-assign]

    async def abort_side_effect(*_args, **_kwargs):
        proceed_chunk1.set()

    engine.abort.side_effect = abort_side_effect

    try:
        session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
        await asyncio.wait_for(chunk0_sent.wait(), timeout=2.0)
        ws.enqueue(json.dumps({"type": "session.stop"}))
        # Must complete promptly even though encoder.close() is blocked.
        await asyncio.wait_for(session_task, timeout=1.0)
    finally:
        release_close.set()

    done_msgs = [m for m in ws.sent_json if m.get("type") == "session.done"]
    assert len(done_msgs) == 1
    assert done_msgs[0]["stopped"] is True
    assert done_msgs[0]["perf"]["chunks_sent"] == 1
    assert done_msgs[0]["perf"]["trailer_flush_ms"] is None


@pytest.mark.asyncio
async def test_video_stream_perf_preserved_on_paced_send_timeout_error(mocker: MockerFixture):
    """Paced send timeout after earlier sends succeeded must include partial perf on error event."""

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            finished=False,
        )
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.2},
            finished=True,
        )

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", False), (b"media1", True)],
    )
    handler._stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=True),
        )
    ]
    engine.validate_streaming_playback_request = mocker.MagicMock()

    # Replace initial session.start message with paced streaming_pacing idle_timeout_s.
    ws._messages.get_nowait()
    ws.enqueue(
        json.dumps(
            {
                "type": "session.start",
                "prompt": "paced timeout test",
                "streaming_pacing": {"enabled": True, "idle_timeout_s": 0.05},
            }
        )
    )

    orig_send_bytes = ws.send_bytes
    bytes_sent = 0

    async def slow_second_send_bytes(data: bytes) -> None:
        nonlocal bytes_sent
        bytes_sent += 1
        if bytes_sent == 2:
            await asyncio.sleep(1.0)
        await orig_send_bytes(data)

    ws.send_bytes = slow_second_send_bytes  # type: ignore[method-assign]

    await asyncio.wait_for(handler.handle_session(ws), timeout=2.0)  # type: ignore[arg-type]

    error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
    assert len(error_msgs) == 1
    err_perf = error_msgs[0].get("perf")
    assert isinstance(err_perf, dict)
    assert err_perf["schema_version"] == 1
    assert err_perf["chunks_sent"] == 1
    assert err_perf["send_wait_ms_summary"]["count"] == 1
    assert len(err_perf["send_wait_ms"]) == 1
    assert err_perf["send_wait_ms"][0]["transport_chunk_index"] == 0
    assert isinstance(err_perf["trailer_flush_ms"], float)
    assert err_perf["trailer_flush_ms"] >= 0.0


def test_video_stream_perf_typed_stage0_false_skips_get_diffusion_od_config(mocker: MockerFixture):
    """Explicit False on typed stage0.diffusion_config must return immediately without calling get_diffusion_od_config."""
    from vllm_omni.config.omni_config import VllmOmniDiffusionStageConfig
    from vllm_omni.config.stage_config import StageExecutionType, StagePipelineConfig

    stage0_disabled = VllmOmniDiffusionStageConfig(
        stage_pipeline_config=StagePipelineConfig(
            stage_id=0,
            model_stage="diffusion",
            execution_type=StageExecutionType.DIFFUSION,
            final_output=True,
            final_output_type="video",
        ),
        diffusion_config={"enable_diffusion_pipeline_profiler": False},
    )

    engine_client = SimpleNamespace(
        stage_configs=[stage0_disabled],
        get_diffusion_od_config=mocker.MagicMock(
            side_effect=AssertionError(
                "get_diffusion_od_config() must not be called when stage0 flag is explicit False"
            )
        ),
    )
    handler = OmniStreamingVideoOutputHandler(
        engine_client=engine_client,  # type: ignore[arg-type]
        model_name="test-model",
        stage_configs=engine_client.stage_configs,
    )

    assert handler._is_video_stream_perf_enabled() is False
    engine_client.get_diffusion_od_config.assert_not_called()

    # Legacy stage config without the flag still falls back to get_diffusion_od_config().
    legacy_client = SimpleNamespace(
        stage_configs=[SimpleNamespace(stage_type="diffusion", final_output=True, final_output_type="video")],
        get_diffusion_od_config=mocker.MagicMock(return_value=SimpleNamespace(enable_diffusion_pipeline_profiler=True)),
    )
    legacy_handler = OmniStreamingVideoOutputHandler(
        engine_client=legacy_client,  # type: ignore[arg-type]
        model_name="test-model",
        stage_configs=legacy_client.stage_configs,
    )
    assert legacy_handler._is_video_stream_perf_enabled() is True
    legacy_client.get_diffusion_od_config.assert_called_once()


def test_video_stream_perf_preserved_on_generation_stall_after_media_send(mocker: MockerFixture):
    """A generation stall after sending media must include accumulated perf summary in the stall error."""

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            peak_memory_mb=1024.0,
            finished=False,
        )
        await asyncio.sleep(2.0)

    stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=True),
        )
    ]
    app, handler, engine = _build_test_app(
        mocker=mocker,
        streaming_chunks=[(b"media0", False), (b"media1", True)],
        mock_generate=generate,
        stall_timeout=0.15,
        stage_configs=stage_configs,
    )
    assert handler._is_video_stream_perf_enabled() is True

    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime/video") as ws:
            ws.send_json({"type": "session.start", "prompt": "stall after media", "num_frames": 21})
            assert ws.receive_json()["type"] == "video.start"
            meta0, chunk0 = _receive_video_chunk(ws)
            assert chunk0 == b"media0"
            assert "perf" in meta0
            err = ws.receive_json()

    assert err["type"] == "error"
    assert "Stall timeout" in err["message"]
    err_perf = err.get("perf")
    assert isinstance(err_perf, dict)
    assert err_perf["schema_version"] == 1
    assert err_perf["chunks_sent"] == 1
    assert err_perf["send_wait_ms_truncated"] is False
    assert err_perf["send_wait_ms_summary"]["count"] == 1
    assert len(err_perf["send_wait_ms"]) == 1
    assert err_perf["send_wait_ms"][0]["transport_chunk_index"] == 0
    assert err_perf["send_wait_ms"][0]["send_wait_ms"] >= 0.0
    engine.abort.assert_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("resume_mode", ["yield_chunk", "finish", "raise_error"])
async def test_stall_watchdog_publishes_error_before_delayed_abort_when_generation_resumes(
    mocker: MockerFixture,
    resume_mode: str,
):
    """Stall error (with perf) must remain the sole terminal event even if generation resumes during delayed abort."""
    chunk0_sent = asyncio.Event()
    resume_generation = asyncio.Event()
    abort_started = asyncio.Event()
    release_abort = asyncio.Event()

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            peak_memory_mb=1024.0,
            finished=False,
        )
        await resume_generation.wait()
        if resume_mode == "yield_chunk":
            yield OmniRequestOutput.from_diffusion(
                request_id=kwargs["request_id"],
                images=[_fake_video_frames(2)],
                stage_durations={"LingBot.diffuse": 0.25},
                peak_memory_mb=1024.0,
                finished=True,
            )
        elif resume_mode == "raise_error":
            raise RuntimeError("engine resumed with error during abort")

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", False), (b"media1", True)],
        stall_timeout=0.05,
    )
    handler._stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=True),
        )
    ]

    orig_send_bytes = ws.send_bytes

    async def tracking_send_bytes(data: bytes) -> None:
        await orig_send_bytes(data)
        chunk0_sent.set()

    ws.send_bytes = tracking_send_bytes  # type: ignore[method-assign]

    async def delayed_abort(request_id: str, *, timeout: float | None = None) -> None:
        del request_id, timeout
        abort_started.set()
        await release_abort.wait()

    engine.abort = mocker.AsyncMock(side_effect=delayed_abort)
    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(chunk0_sent.wait(), timeout=2.0)
        await asyncio.wait_for(abort_started.wait(), timeout=2.0)

        # Stall error must already be published before abort acknowledgement returns.
        pre_resume_errors = [m for m in ws.sent_json if m.get("type") == "error"]
        assert len(pre_resume_errors) == 1
        assert "Stall timeout" in pre_resume_errors[0]["message"]

        # Resume generation while engine abort acknowledgement is still pending.
        resume_generation.set()
        await asyncio.sleep(0.05)

        assert not any(m.get("type") == "session.done" for m in ws.sent_json)
        assert b"media1" not in ws.sent

        release_abort.set()
        await asyncio.wait_for(session_task, timeout=2.0)
    finally:
        release_abort.set()
        resume_generation.set()
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
    done_msgs = [m for m in ws.sent_json if m.get("type") == "session.done"]
    assert len(error_msgs) == 1
    assert done_msgs == []
    assert ws.sent_json[-1] is error_msgs[0]
    assert "Stall timeout" in error_msgs[0]["message"]
    assert b"media0" in ws.sent
    assert b"media1" not in ws.sent

    err_perf = error_msgs[0].get("perf")
    assert isinstance(err_perf, dict)
    assert err_perf["schema_version"] == 1
    assert err_perf["chunks_sent"] == 1
    assert err_perf["send_wait_ms_truncated"] is False
    assert err_perf["send_wait_ms_summary"]["count"] == 1
    assert len(err_perf["send_wait_ms"]) == 1
    assert err_perf["send_wait_ms"][0]["transport_chunk_index"] == 0
    assert err_perf["send_wait_ms"][0]["send_wait_ms"] >= 0.0
    engine.abort.assert_awaited_once()
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
async def test_stall_watchdog_not_cancelled_while_publishing_error_on_resume(mocker: MockerFixture):
    """Session teardown must wait for an in-flight stall error send instead of cancelling the watchdog."""
    chunk0_sent = asyncio.Event()
    resume_generation = asyncio.Event()
    stall_send_entered = asyncio.Event()
    release_stall_send = asyncio.Event()

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            finished=False,
        )
        await resume_generation.wait()
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.2},
            finished=True,
        )

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", False), (b"media1", True)],
        stall_timeout=0.05,
    )
    handler._stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=True),
        )
    ]

    orig_send_bytes = ws.send_bytes
    orig_send_json = ws.send_json

    async def tracking_send_bytes(data: bytes) -> None:
        await orig_send_bytes(data)
        chunk0_sent.set()

    async def pausing_send_json(data: dict) -> None:
        if data.get("type") == "error" and "Stall timeout" in data.get("message", ""):
            stall_send_entered.set()
            await release_stall_send.wait()
        await orig_send_json(data)

    ws.send_bytes = tracking_send_bytes  # type: ignore[method-assign]
    ws.send_json = pausing_send_json  # type: ignore[method-assign]

    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(chunk0_sent.wait(), timeout=2.0)
        await asyncio.wait_for(stall_send_entered.wait(), timeout=2.0)

        # Resume generation while the stall error send is still in flight.
        resume_generation.set()
        await asyncio.sleep(0.05)

        assert not any(m.get("type") == "session.done" for m in ws.sent_json)
        release_stall_send.set()
        await asyncio.wait_for(session_task, timeout=2.0)
    finally:
        release_stall_send.set()
        resume_generation.set()
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
    assert len(error_msgs) == 1
    assert not any(m.get("type") == "session.done" for m in ws.sent_json)
    assert ws.sent_json[-1] is error_msgs[0]
    assert error_msgs[0]["perf"]["chunks_sent"] == 1
    assert error_msgs[0]["perf"]["send_wait_ms_summary"]["count"] == 1
    assert b"media1" not in ws.sent
    engine.abort.assert_awaited_once()
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
@pytest.mark.parametrize("idle_timeout_s", [None, 3.0])
async def test_stall_watchdog_preserves_error_across_send_lock_backpressure_past_one_second(
    mocker: MockerFixture,
    idle_timeout_s: float | None,
):
    """Recoverable media backpressure holding send_lock past 1s must not drop the stall error or perf."""

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            peak_memory_mb=1024.0,
            finished=True,
        )

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", True)],
        stall_timeout=0.05,
    )
    handler._stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=True),
        )
    ]
    if idle_timeout_s is not None:
        ws._messages = asyncio.Queue()
        ws._messages.put_nowait(
            json.dumps(
                {
                    "type": "session.start",
                    "prompt": "backpressure past 1s",
                    "streaming_pacing": {"enabled": True, "idle_timeout_s": idle_timeout_s},
                }
            )
        )

    orig_send_bytes = ws.send_bytes
    media_send_started = asyncio.Event()
    release_media_send = asyncio.Event()

    async def backpressured_send_bytes(data: bytes) -> None:
        media_send_started.set()
        await release_media_send.wait()
        await orig_send_bytes(data)

    ws.send_bytes = backpressured_send_bytes  # type: ignore[method-assign]

    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(media_send_started.wait(), timeout=2.0)
        # Hold send_lock past both stall_timeout (0.05s) and the 1.0s send deadline.
        await asyncio.sleep(1.15)
        release_media_send.set()
        await asyncio.wait_for(session_task, timeout=3.0)
    finally:
        release_media_send.set()
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
    done_msgs = [m for m in ws.sent_json if m.get("type") == "session.done"]
    assert len(error_msgs) == 1
    assert done_msgs == []
    assert ws.sent_json[-1] is error_msgs[0]
    assert "Stall timeout" in error_msgs[0]["message"]
    assert b"media0" in ws.sent

    err_perf = error_msgs[0].get("perf")
    assert isinstance(err_perf, dict)
    assert err_perf["schema_version"] == 1
    assert err_perf["chunks_sent"] == 1
    assert err_perf["send_wait_ms_truncated"] is False
    assert err_perf["send_wait_ms_summary"]["count"] == 1
    assert len(err_perf["send_wait_ms"]) == 1
    assert err_perf["send_wait_ms"][0]["transport_chunk_index"] == 0
    assert err_perf["send_wait_ms"][0]["send_wait_ms"] >= 1000.0
    assert "cancelled_send_wait_ms" not in err_perf
    engine.abort.assert_awaited_once()
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
async def test_session_teardown_flushes_undelivered_stall_error_with_fresh_perf(mocker: MockerFixture):
    """If the watchdog could not deliver the stall error before teardown, teardown flushes it with fresh perf."""

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            peak_memory_mb=1024.0,
            finished=True,
        )

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", True)],
        stall_timeout=0.05,
    )
    handler._stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=True),
        )
    ]

    orig_send_bytes = ws.send_bytes
    orig_send_stall_error = handler._send_stall_error
    media_send_started = asyncio.Event()
    watchdog_attempt_failed = asyncio.Event()
    release_media_send = asyncio.Event()
    stall_send_attempts = 0

    async def backpressured_send_bytes(data: bytes) -> None:
        media_send_started.set()
        await release_media_send.wait()
        await orig_send_bytes(data)

    async def fail_watchdog_first_attempt(*args, **kwargs) -> bool:
        nonlocal stall_send_attempts
        stall_send_attempts += 1
        if stall_send_attempts == 1:
            watchdog_attempt_failed.set()
            return not kwargs["terminal_sent"].is_set()
        return await orig_send_stall_error(*args, **kwargs)

    ws.send_bytes = backpressured_send_bytes  # type: ignore[method-assign]
    mocker.patch.object(handler, "_send_stall_error", side_effect=fail_watchdog_first_attempt)

    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(media_send_started.wait(), timeout=2.0)
        await asyncio.wait_for(watchdog_attempt_failed.wait(), timeout=2.0)
        release_media_send.set()
        await asyncio.wait_for(session_task, timeout=2.0)
    finally:
        release_media_send.set()
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    assert stall_send_attempts == 2
    error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
    done_msgs = [m for m in ws.sent_json if m.get("type") == "session.done"]
    assert len(error_msgs) == 1
    assert done_msgs == []
    assert ws.sent_json[-1] is error_msgs[0]
    assert "Stall timeout" in error_msgs[0]["message"]
    assert b"media0" in ws.sent

    err_perf = error_msgs[0].get("perf")
    assert isinstance(err_perf, dict)
    assert err_perf["schema_version"] == 1
    assert err_perf["chunks_sent"] == 1
    assert err_perf["send_wait_ms_summary"]["count"] == 1
    assert len(err_perf["send_wait_ms"]) == 1
    assert err_perf["send_wait_ms"][0]["transport_chunk_index"] == 0
    assert isinstance(err_perf["trailer_flush_ms"], float)
    assert err_perf["trailer_flush_ms"] >= 0.0
    engine.abort.assert_awaited_once()
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("terminal_type", "generation_finishes"),
    [("error", False), ("session.done", True)],
    ids=["stall-error", "session-done"],
)
async def test_terminal_frame_stalled_in_drain_is_the_only_terminal_frame(
    mocker: MockerFixture,
    terminal_type: str,
    generation_finishes: bool,
):
    """A terminal frame the transport accepted before stalling in drain must never be followed by another.

    The stall watchdog still aborts the engine request once and the session tears down
    without leaving tasks behind.
    """
    source = _SingleOutputEngine(finished=generation_finishes)
    handler, engine, scripted_ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=source.generate,
        streaming_chunks=[(b"media0", generation_finishes)],
        stall_timeout=0.2,
    )
    engine.abort = mocker.AsyncMock(side_effect=source.abort)
    ws = _DrainStallingVideoOutputWebSocket([scripted_ws._messages.get_nowait()], terminal_type)

    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(ws.frame_accepted.wait(), timeout=2.0)
        await asyncio.wait_for(session_task, timeout=4.0)
    finally:
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    terminal_frames = [m for m in ws.sent_json if m.get("type") in {"error", "session.done"}]
    assert len(terminal_frames) == 1
    assert terminal_frames[0]["type"] == terminal_type
    assert ws.sent[-1] is terminal_frames[0]
    assert b"media0" in ws.sent
    engine.abort.assert_awaited_once()
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
@pytest.mark.parametrize("socket_wedged", [False, True])
async def test_unpaced_blocked_pong_does_not_block_stall_abort_or_teardown(
    mocker: MockerFixture,
    socket_wedged: bool,
):
    """A permanently blocked session.pong in an unpaced session must not block stall abort or teardown."""
    chunk0_sent = asyncio.Event()
    pong_blocked = asyncio.Event()
    abort_called = asyncio.Event()

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            peak_memory_mb=1024.0,
            finished=False,
        )
        await abort_called.wait()

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", False), (b"media1", True)],
        stall_timeout=0.05,
    )
    handler._stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=True),
        )
    ]

    async def abort_and_signal(request_id: str, *, timeout: float | None = None) -> None:
        del request_id, timeout
        abort_called.set()

    engine.abort = mocker.AsyncMock(side_effect=abort_and_signal)

    orig_send_bytes = ws.send_bytes
    orig_send_json = ws.send_json

    async def tracking_send_bytes(data: bytes) -> None:
        await orig_send_bytes(data)
        chunk0_sent.set()

    async def blocking_send_json(data: dict) -> None:
        if data.get("type") == "session.pong":
            pong_blocked.set()
            await asyncio.Future()
        if socket_wedged and pong_blocked.is_set():
            await asyncio.Future()
        await orig_send_json(data)

    ws.send_bytes = tracking_send_bytes  # type: ignore[method-assign]
    ws.send_json = blocking_send_json  # type: ignore[method-assign]

    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(chunk0_sent.wait(), timeout=2.0)
        ws.enqueue(json.dumps({"type": "session.ping"}))
        await asyncio.wait_for(pong_blocked.wait(), timeout=2.0)

        # Engine abort must run promptly even though session.pong permanently holds send_lock.
        await asyncio.wait_for(abort_called.wait(), timeout=1.0)
        # Teardown must cancel the blocked pong writer and finish within bounded time.
        await asyncio.wait_for(session_task, timeout=4.0)
    finally:
        abort_called.set()
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
    done_msgs = [m for m in ws.sent_json if m.get("type") == "session.done"]
    assert done_msgs == []
    assert b"media0" in ws.sent
    assert b"media1" not in ws.sent
    engine.abort.assert_awaited_once()
    assert not (asyncio.all_tasks() - tasks_before)

    if socket_wedged:
        assert error_msgs == []
    else:
        assert len(error_msgs) == 1
        assert ws.sent_json[-1] is error_msgs[0]
        assert "Stall timeout" in error_msgs[0]["message"]
        err_perf = error_msgs[0].get("perf")
        assert isinstance(err_perf, dict)
        assert err_perf["schema_version"] == 1
        assert err_perf["chunks_sent"] == 1
        assert err_perf["send_wait_ms_summary"]["count"] == 1
        assert len(err_perf["send_wait_ms"]) == 1
        assert err_perf["send_wait_ms"][0]["transport_chunk_index"] == 0
        assert isinstance(err_perf["trailer_flush_ms"], float)
        assert err_perf["trailer_flush_ms"] >= 0.0


@pytest.mark.asyncio
async def test_unpaced_blocked_pong_unblocks_waiting_media_send_on_stall(mocker: MockerFixture):
    """If send_chunk waits on send_lock held by a blocked pong, stall still aborts and tears down cleanly."""
    chunk0_sent = asyncio.Event()
    pong_blocked = asyncio.Event()
    abort_called = asyncio.Event()

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            finished=False,
        )
        await pong_blocked.wait()
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.2},
            finished=True,
        )

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", False), (b"media1", True)],
        stall_timeout=0.05,
    )
    handler._stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=True),
        )
    ]

    async def abort_and_signal(request_id: str, *, timeout: float | None = None) -> None:
        del request_id, timeout
        abort_called.set()

    engine.abort = mocker.AsyncMock(side_effect=abort_and_signal)

    orig_send_bytes = ws.send_bytes
    orig_send_json = ws.send_json

    async def tracking_send_bytes(data: bytes) -> None:
        await orig_send_bytes(data)
        chunk0_sent.set()

    async def blocking_send_json(data: dict) -> None:
        if data.get("type") == "session.pong":
            pong_blocked.set()
            await asyncio.Future()
        await orig_send_json(data)

    ws.send_bytes = tracking_send_bytes  # type: ignore[method-assign]
    ws.send_json = blocking_send_json  # type: ignore[method-assign]

    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(chunk0_sent.wait(), timeout=2.0)
        ws.enqueue(json.dumps({"type": "session.ping"}))
        await asyncio.wait_for(pong_blocked.wait(), timeout=2.0)

        await asyncio.wait_for(abort_called.wait(), timeout=1.0)
        await asyncio.wait_for(session_task, timeout=2.0)
    finally:
        pong_blocked.set()
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
    done_msgs = [m for m in ws.sent_json if m.get("type") == "session.done"]
    assert len(error_msgs) == 1
    assert done_msgs == []
    assert ws.sent_json[-1] is error_msgs[0]
    assert "Stall timeout" in error_msgs[0]["message"]
    assert b"media0" in ws.sent
    assert b"media1" not in ws.sent
    assert error_msgs[0]["perf"]["chunks_sent"] == 1
    engine.abort.assert_awaited_once()
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
@pytest.mark.parametrize("socket_wedged", [False, True])
async def test_unpaced_wedged_media_send_aborts_and_tears_down_promptly(
    mocker: MockerFixture,
    socket_wedged: bool,
):
    """A permanently wedged send_bytes() holding send_lock in an unpaced session must abort and tear down promptly."""
    media_send_wedged = asyncio.Event()
    abort_called = asyncio.Event()

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            peak_memory_mb=1024.0,
            finished=False,
        )
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.2},
            peak_memory_mb=1024.0,
            finished=False,
        )
        await abort_called.wait()

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", False), (b"media1", False)],
        stall_timeout=0.05,
    )
    handler._stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=True),
        )
    ]

    async def abort_and_signal(request_id: str, *, timeout: float | None = None) -> None:
        del request_id, timeout
        abort_called.set()

    engine.abort = mocker.AsyncMock(side_effect=abort_and_signal)

    orig_send_bytes = ws.send_bytes
    orig_send_json = ws.send_json

    async def wedging_send_bytes(data: bytes) -> None:
        if data == b"media1":
            media_send_wedged.set()
            await asyncio.Future()
        await orig_send_bytes(data)

    async def maybe_wedging_send_json(data: dict) -> None:
        if socket_wedged and media_send_wedged.is_set():
            await asyncio.Future()
        await orig_send_json(data)

    ws.send_bytes = wedging_send_bytes  # type: ignore[method-assign]
    ws.send_json = maybe_wedging_send_json  # type: ignore[method-assign]

    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(media_send_wedged.wait(), timeout=2.0)
        # Engine abort must run promptly even though send_bytes() permanently holds send_lock.
        await asyncio.wait_for(abort_called.wait(), timeout=1.0)
        # After the post-stall media grace window, send_chunk is cancelled and session tears down cleanly.
        await asyncio.wait_for(session_task, timeout=6.0)
    finally:
        abort_called.set()
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
    done_msgs = [m for m in ws.sent_json if m.get("type") == "session.done"]
    assert done_msgs == []
    assert b"media0" in ws.sent
    assert b"media1" not in ws.sent
    engine.abort.assert_awaited_once()
    assert not (asyncio.all_tasks() - tasks_before)

    if socket_wedged:
        assert error_msgs == []
    else:
        assert len(error_msgs) == 1
        assert ws.sent_json[-1] is error_msgs[0]
        assert "Stall timeout" in error_msgs[0]["message"]
        err_perf = error_msgs[0].get("perf")
        assert isinstance(err_perf, dict)
        assert err_perf["schema_version"] == 1
        assert err_perf["chunks_sent"] == 1
        assert err_perf["send_wait_ms_summary"]["count"] == 1
        assert len(err_perf["send_wait_ms"]) == 1
        assert err_perf["send_wait_ms"][0]["transport_chunk_index"] == 0
        assert err_perf["cancelled_send_wait_ms"] >= 1000.0


@pytest.mark.asyncio
@pytest.mark.parametrize("send_recovers", [True, False], ids=["send-recovers-in-grace", "send-wedged"])
async def test_diagnostics_off_stalled_send_sends_one_terminal_and_aborts_engine_request(
    mocker: MockerFixture,
    send_recovers: bool,
):
    """With diagnostics off, a media send stalled across the stall timeout ends the session exactly once.

    The stall watchdog fires while send_bytes() holds send_lock. The session must send a
    single terminal frame (the stall error, never also a session.done or a second error),
    abort the engine request exactly once with the id it was generated under, close the
    engine stream, and leave no tasks behind, whether the send recovers within the
    post-stall grace window or stays wedged and is cancelled.
    """
    media1_send_started = asyncio.Event()
    release_media1 = asyncio.Event()
    abort_called = asyncio.Event()
    generate_request_ids: list[str] = []
    generator_closed = asyncio.Event()

    async def generate(**kwargs):
        generate_request_ids.append(kwargs["request_id"])
        try:
            for _ in range(2):
                yield OmniRequestOutput.from_diffusion(
                    request_id=kwargs["request_id"],
                    images=[_fake_video_frames(2)],
                    finished=False,
                )
            # No further engine progress: only the stall abort can end this request.
            await abort_called.wait()
        finally:
            generator_closed.set()

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", False), (b"media1", False)],
        stall_timeout=0.05,
    )
    handler._stall_media_send_grace_s = 0.5
    assert handler._is_video_stream_perf_enabled() is False
    import vllm_omni.entrypoints.openai.serving_video_output_stream as stream_mod

    perf_counter_spy = mocker.spy(stream_mod, "_perf_counter")

    async def abort_and_signal(request_id: str, *, timeout: float | None = None) -> None:
        del request_id, timeout
        abort_called.set()

    engine.abort = mocker.AsyncMock(side_effect=abort_and_signal)

    orig_send_bytes = ws.send_bytes

    async def stalling_send_bytes(data: bytes) -> None:
        if data == b"media1":
            media1_send_started.set()
            if send_recovers:
                await release_media1.wait()
            else:
                await asyncio.Future()
        await orig_send_bytes(data)

    ws.send_bytes = stalling_send_bytes  # type: ignore[method-assign]

    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(media1_send_started.wait(), timeout=2.0)
        # The stall watchdog aborts the engine request while the media send holds send_lock.
        await asyncio.wait_for(abort_called.wait(), timeout=1.0)
        assert not any(m.get("type") == "error" for m in ws.sent_json)
        # A recoverable send completes inside the grace window; a wedged one is cancelled after it.
        release_media1.set()
        await asyncio.wait_for(session_task, timeout=4.0)
    finally:
        abort_called.set()
        release_media1.set()
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    terminal_frames = [m for m in ws.sent_json if m.get("type") in {"error", "session.done"}]
    assert len(terminal_frames) == 1
    assert terminal_frames[0]["type"] == "error"
    assert "Stall timeout" in terminal_frames[0]["message"]
    assert ws.sent[-1] is terminal_frames[0]
    # Diagnostics off: no frame carries perf data.
    assert not any("perf" in m for m in ws.sent_json)
    perf_counter_spy.assert_not_called()
    assert b"media0" in ws.sent
    assert (b"media1" in ws.sent) is send_recovers

    assert generate_request_ids and len(set(generate_request_ids)) == 1
    engine.abort.assert_awaited_once()
    assert engine.abort.await_args.args[0] == generate_request_ids[0]
    assert generator_closed.is_set()
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
async def test_pong_send_failure_during_stall_abort_aborts_engine_request_once(mocker: MockerFixture):
    """A session.pong send that fails while the stall abort is in flight must not abort the request again."""
    chunk0_sent = asyncio.Event()
    pong_blocked = asyncio.Event()
    abort_started = asyncio.Event()
    release_abort = asyncio.Event()
    stall_error_sent = asyncio.Event()
    pong_send: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    aborted_request_ids: list[str] = []

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            finished=False,
        )
        await release_abort.wait()

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", False)],
        stall_timeout=0.05,
    )

    async def slow_abort(request_id: str, *, timeout: float | None = None) -> None:
        del timeout
        aborted_request_ids.append(request_id)
        abort_started.set()
        await release_abort.wait()

    engine.abort = mocker.AsyncMock(side_effect=slow_abort)

    orig_send_bytes = ws.send_bytes
    orig_send_json = ws.send_json

    async def tracking_send_bytes(data: bytes) -> None:
        await orig_send_bytes(data)
        chunk0_sent.set()

    async def failing_pong_send_json(data: dict) -> None:
        if data.get("type") == "session.pong":
            pong_blocked.set()
            await pong_send
        await orig_send_json(data)
        if data.get("type") == "error":
            stall_error_sent.set()

    ws.send_bytes = tracking_send_bytes  # type: ignore[method-assign]
    ws.send_json = failing_pong_send_json  # type: ignore[method-assign]

    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(chunk0_sent.wait(), timeout=2.0)
        ws.enqueue(json.dumps({"type": "session.ping"}))
        await asyncio.wait_for(pong_blocked.wait(), timeout=2.0)
        await asyncio.wait_for(abort_started.wait(), timeout=2.0)
        pong_send.set_exception(RuntimeError("pong send failed"))
        await asyncio.wait_for(stall_error_sent.wait(), timeout=2.0)
        release_abort.set()
        await asyncio.wait_for(session_task, timeout=4.0)
    finally:
        release_abort.set()
        if not pong_send.done():
            pong_send.cancel()
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    assert aborted_request_ids == [ws.sent_json[0]["request_id"]]
    engine.abort.assert_awaited_once()
    terminal_frames = [m for m in ws.sent_json if m.get("type") in {"error", "session.done"}]
    assert len(terminal_frames) == 1
    assert "Stall timeout" in terminal_frames[0]["message"]
    assert ws.sent[-1] is terminal_frames[0]
    assert not any(m.get("type") == "session.pong" for m in ws.sent_json)
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
@pytest.mark.parametrize("send_recovers", [False, True], ids=["send-wedged", "send-recovers-in-grace"])
async def test_session_stop_ends_unpaced_session_with_media_send_holding_send_lock(
    mocker: MockerFixture,
    send_recovers: bool,
):
    """session.stop must end an unpaced session whose media send is still holding send_lock.

    The control loop exits on session.stop, so no stall watchdog remains to free a
    blocked send. A wedged send is cancelled after the grace window and a recoverable
    one completes inside it; either way the session sends session.done, aborts the
    engine request exactly once and leaves no tasks behind.
    """
    media_send_started = asyncio.Event()
    release_media = asyncio.Event()
    abort_called = asyncio.Event()

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            finished=True,
        )

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", True)],
        stall_timeout=60.0,
    )
    handler._stall_media_send_grace_s = 2.0 if send_recovers else 0.05

    async def abort_and_signal(request_id: str, *, timeout: float | None = None) -> None:
        del request_id, timeout
        abort_called.set()

    engine.abort = mocker.AsyncMock(side_effect=abort_and_signal)

    orig_send_bytes = ws.send_bytes

    async def blocking_send_bytes(data: bytes) -> None:
        media_send_started.set()
        if send_recovers:
            await release_media.wait()
        else:
            await asyncio.Future()
        await orig_send_bytes(data)

    ws.send_bytes = blocking_send_bytes  # type: ignore[method-assign]

    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(media_send_started.wait(), timeout=2.0)
        ws.enqueue(json.dumps({"type": "session.stop"}))
        await asyncio.wait_for(abort_called.wait(), timeout=2.0)
        release_media.set()
        await asyncio.wait_for(session_task, timeout=2.0)
    finally:
        release_media.set()
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    assert (b"media0" in ws.sent) is send_recovers
    terminal_frames = [m for m in ws.sent_json if m.get("type") in {"error", "session.done"}]
    assert len(terminal_frames) == 1
    assert ws.sent[-1] is terminal_frames[0]
    assert terminal_frames[0]["type"] == "session.done"
    assert terminal_frames[0]["stopped"] is True
    assert terminal_frames[0]["chunks"] == (1 if send_recovers else 0)
    engine.abort.assert_awaited_once()
    assert engine.abort.await_args.args[0] == ws.sent_json[0]["request_id"]
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", [False, True])
async def test_unpaced_wedged_session_done_does_not_hang_teardown(
    mocker: MockerFixture,
    stopped: bool,
):
    """A wedged websocket.send_json() on session.done in an unpaced session must time out cleanly."""
    chunk0_sent = asyncio.Event()
    done_wedged = asyncio.Event()
    stop_aborted = asyncio.Event()

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            finished=not stopped,
        )
        if stopped:
            await stop_aborted.wait()

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", not stopped)],
        stall_timeout=60.0,
    )
    if stopped:
        engine.abort = mocker.AsyncMock(side_effect=lambda *_, **__: stop_aborted.set())

    orig_send_bytes = ws.send_bytes
    orig_send_json = ws.send_json

    async def tracking_send_bytes(data: bytes) -> None:
        await orig_send_bytes(data)
        chunk0_sent.set()

    async def wedging_done_send_json(data: dict) -> None:
        if data.get("type") == "session.done" or done_wedged.is_set():
            done_wedged.set()
            await asyncio.Future()
        await orig_send_json(data)

    ws.send_bytes = tracking_send_bytes  # type: ignore[method-assign]
    ws.send_json = wedging_done_send_json  # type: ignore[method-assign]

    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(chunk0_sent.wait(), timeout=2.0)
        if stopped:
            ws.enqueue(json.dumps({"type": "session.stop"}))
        await asyncio.wait_for(done_wedged.wait(), timeout=2.0)
        await asyncio.wait_for(session_task, timeout=4.0)
    finally:
        stop_aborted.set()
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    assert b"media0" in ws.sent
    assert not any(m.get("type") == "session.done" for m in ws.sent_json)
    if stopped:
        engine.abort.assert_awaited_once()
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
@pytest.mark.parametrize("profiler_enabled", [False, True])
async def test_session_exception_delivers_error_frame_with_message_and_perf(
    mocker: MockerFixture,
    profiler_enabled: bool,
):
    """Unhandled exceptions during generation must deliver an error frame with captured message."""

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            finished=False,
        )
        raise RuntimeError("diffusion backend exploded")

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", False)],
        stall_timeout=60.0,
    )
    handler._stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=profiler_enabled),
        )
    ]

    tasks_before = asyncio.all_tasks()
    await asyncio.wait_for(handler.handle_session(ws), timeout=2.0)  # type: ignore[arg-type]

    error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
    done_msgs = [m for m in ws.sent_json if m.get("type") == "session.done"]
    assert done_msgs == []
    assert b"media0" in ws.sent
    assert len(error_msgs) == 1
    assert error_msgs[0]["message"] == "diffusion backend exploded"
    if profiler_enabled:
        err_perf = error_msgs[0].get("perf")
        assert isinstance(err_perf, dict)
        assert err_perf["schema_version"] == 1
        assert err_perf["chunks_sent"] == 1
        assert err_perf["send_wait_ms_summary"]["count"] == 1
        assert len(err_perf["send_wait_ms"]) == 1
        assert err_perf["send_wait_ms"][0]["transport_chunk_index"] == 0
    else:
        assert "perf" not in error_msgs[0]
    engine.abort.assert_awaited_once()
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["acquire_direct", "hold_context", "stall_aware_supervisor"])
async def test_acquire_send_lock_unless_never_strands_lock_across_cancellation_ticks(mode: str):
    """Cancelling a waiter or supervisor across 0..10 ticks after lock.release() must never strand send_lock."""
    tasks_before = asyncio.all_tasks()

    for ticks in range(0, 11):
        send_lock = asyncio.Lock()
        stop_event = asyncio.Event()
        stall_triggered = asyncio.Event()
        terminal_sent = asyncio.Event()
        await send_lock.acquire()

        async def worker() -> None:
            if mode == "acquire_direct":
                if not await OmniStreamingVideoOutputHandler._acquire_send_lock_unless(
                    send_lock, stop_event, stall_triggered, terminal_sent
                ):
                    return
                try:
                    await asyncio.Future()
                finally:
                    send_lock.release()
            else:
                async with OmniStreamingVideoOutputHandler._hold_send_lock_unless(
                    send_lock, stop_event, stall_triggered, terminal_sent
                ) as acquired:
                    if not acquired:
                        return
                    await asyncio.Future()

        if mode == "stall_aware_supervisor":
            supervisor_task = asyncio.create_task(
                OmniStreamingVideoOutputHandler._await_stall_aware_send(
                    worker(),
                    stall_triggered=stall_triggered,
                    idle_timeout=10.0,
                    post_stall_grace_s=0.0,
                )
            )
        else:
            supervisor_task = asyncio.create_task(worker())

        # Let acquire_task park on send_lock before releasing it.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        send_lock.release()

        for _ in range(ticks):
            await asyncio.sleep(0)
        supervisor_task.cancel()
        await asyncio.gather(supervisor_task, return_exceptions=True)
        await asyncio.sleep(0)

        assert not send_lock.locked(), f"send_lock stranded at mode={mode}, ticks={ticks}"
        await asyncio.wait_for(send_lock.acquire(), timeout=0.1)
        send_lock.release()

    await asyncio.sleep(0)
    assert not (asyncio.all_tasks() - tasks_before)


@pytest.mark.asyncio
@pytest.mark.parametrize("profiler_enabled", [False, True])
async def test_paced_send_chunk_timeout_as_send_lock_frees_delivers_error_frame(
    mocker: MockerFixture,
    profiler_enabled: bool,
):
    """When send_lock frees right as paced idle_timeout expires on send_chunk(), send_lock must not strand."""
    chunk0_sent = asyncio.Event()
    pong_holding_lock = asyncio.Event()
    release_pong = asyncio.Event()
    chunk1_waiting_for_lock = asyncio.Event()

    async def generate(**kwargs):
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.1},
            finished=False,
        )
        await pong_holding_lock.wait()
        yield OmniRequestOutput.from_diffusion(
            request_id=kwargs["request_id"],
            images=[_fake_video_frames(2)],
            stage_durations={"LingBot.diffuse": 0.2},
            finished=True,
        )

    handler, engine, ws = _build_handler_for_async_tests(
        mocker,
        mock_generate=generate,
        streaming_chunks=[(b"media0", False), (b"media1", True)],
        stall_timeout=60.0,
    )
    handler._stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            diffusion_config=SimpleNamespace(enable_diffusion_pipeline_profiler=profiler_enabled),
        )
    ]
    engine.validate_streaming_playback_request = mocker.MagicMock()

    idle_timeout_s = 0.05
    ws._messages.get_nowait()
    ws.enqueue(
        json.dumps(
            {
                "type": "session.start",
                "prompt": "paced lock race test",
                "streaming_pacing": {"enabled": True, "idle_timeout_s": idle_timeout_s},
            }
        )
    )

    # Capture the session's real send_lock without altering asyncio.Lock semantics.
    real_lock_cls = asyncio.Lock
    captured_locks: list[asyncio.Lock] = []

    def capture_lock() -> asyncio.Lock:
        lock = real_lock_cls()
        captured_locks.append(lock)
        return lock

    mocker.patch("vllm_omni.entrypoints.openai.serving_video_output_stream.asyncio.Lock", side_effect=capture_lock)

    # Observe when send_chunk() actually parks waiting on the contended send_lock,
    # without altering _acquire_send_lock_unless behavior.
    orig_acquire_unless = OmniStreamingVideoOutputHandler._acquire_send_lock_unless

    async def spy_acquire_unless(send_lock: asyncio.Lock, *abort_events: asyncio.Event) -> bool:
        if send_lock.locked():
            chunk1_waiting_for_lock.set()
        return await orig_acquire_unless(send_lock, *abort_events)

    mocker.patch.object(
        OmniStreamingVideoOutputHandler,
        "_acquire_send_lock_unless",
        staticmethod(spy_acquire_unless),
    )

    # Keep control_response_loop from timing out session.pong before send_chunk's idle_timeout fires.
    orig_control_response_loop = handler._control_response_loop

    async def control_response_loop_with_headroom(
        websocket,
        response_queue,
        send_lock,
        stop_event,
        request_id,
        timeout=None,
        *,
        terminal_sent=None,
    ) -> None:
        del timeout
        await orig_control_response_loop(
            websocket,
            response_queue,
            send_lock,
            stop_event,
            request_id,
            2.0,
            terminal_sent=terminal_sent,
        )

    handler._control_response_loop = control_response_loop_with_headroom  # type: ignore[method-assign]

    orig_send_bytes = ws.send_bytes
    orig_send_json = ws.send_json

    async def tracking_send_bytes(data: bytes) -> None:
        await orig_send_bytes(data)
        chunk0_sent.set()

    async def racing_send_json(data: dict) -> None:
        if data.get("type") == "session.pong":
            pong_holding_lock.set()
            await release_pong.wait()
            await orig_send_json(data)
            return
        if data.get("type") == "video.chunk_metadata" and data.get("transport_chunk_index") == 1:
            # If send_chunk acquires send_lock just before its idle_timeout expires,
            # keep chunk 1 blocked so send_chunk still terminates via idle_timeout.
            await asyncio.Future()
        await orig_send_json(data)

    ws.send_bytes = tracking_send_bytes  # type: ignore[method-assign]
    ws.send_json = racing_send_json  # type: ignore[method-assign]

    tasks_before = asyncio.all_tasks()
    session_task = asyncio.create_task(handler.handle_session(ws))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(chunk0_sent.wait(), timeout=2.0)
        ws.enqueue(json.dumps({"type": "session.ping"}))
        await asyncio.wait_for(pong_holding_lock.wait(), timeout=2.0)
        await asyncio.wait_for(chunk1_waiting_for_lock.wait(), timeout=2.0)
        # Release send_lock right as send_chunk's idle_timeout expires.
        await asyncio.sleep(idle_timeout_s)
        release_pong.set()
        await asyncio.wait_for(session_task, timeout=2.0)
    finally:
        release_pong.set()
        if not session_task.done():
            session_task.cancel()
        await asyncio.gather(session_task, return_exceptions=True)

    assert chunk1_waiting_for_lock.is_set()
    assert len(captured_locks) == 1
    assert not captured_locks[0].locked()

    error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
    done_msgs = [m for m in ws.sent_json if m.get("type") == "session.done"]
    assert done_msgs == []
    assert b"media0" in ws.sent
    assert b"media1" not in ws.sent
    assert len(error_msgs) == 1
    assert "Timed out sending streaming video frame" in error_msgs[0]["message"]
    if profiler_enabled:
        err_perf = error_msgs[0].get("perf")
        assert isinstance(err_perf, dict)
        assert err_perf["schema_version"] == 1
        assert err_perf["chunks_sent"] == 1
        assert err_perf["send_wait_ms_summary"]["count"] == 1
        assert len(err_perf["send_wait_ms"]) == 1
        assert err_perf["send_wait_ms"][0]["transport_chunk_index"] == 0
        assert isinstance(err_perf["trailer_flush_ms"], float)
        assert err_perf["trailer_flush_ms"] >= 0.0
    else:
        assert "perf" not in error_msgs[0]
    engine.abort.assert_awaited_once()
    assert not (asyncio.all_tasks() - tasks_before)
