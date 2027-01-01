# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Unit tests for OpenAI-compatible video generation endpoints.
"""

import asyncio
import base64
import io
import json
import multiprocessing
import os
import threading
import time
from collections import UserDict
from concurrent.futures import CancelledError as FutureCancelledError
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace

import av
import httpx
import numpy as np
import pytest
import torch
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from pytest_mock import MockerFixture
from vllm import envs

from vllm_omni.diffusion.data import DIFFUSION_REQUEST_LIFECYCLE_KEY, DIFFUSION_REQUEST_STARTED, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor
from vllm_omni.diffusion.models.minimax_h3 import latent_cache as latent_cache_module
from vllm_omni.diffusion.models.minimax_h3.latent_cache import CachedClip, LatentClipCache
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes
from vllm_omni.entrypoints.openai import api_server, stores, video_api_utils
from vllm_omni.entrypoints.openai.api_server import router
from vllm_omni.entrypoints.openai.protocol.videos import (
    StreamingPacingConfig,
    VideoGenerationRequest,
    VideoGenerationStatus,
    VideoParams,
    VideoResponse,
)
from vllm_omni.entrypoints.openai.serving_video import EncodedVideoResult, OmniOpenAIServingVideo, ReferenceImage
from vllm_omni.entrypoints.openai.storage import LocalStorageManager, LocalStorageTTLManager
from vllm_omni.entrypoints.openai.stores import AsyncDictStore, TaskRegistry
from vllm_omni.entrypoints.openai.video.generation import helpers as video_generation_helpers
from vllm_omni.entrypoints.openai.video.generation.helpers import (
    MINIMAX_H3_MAX_REFERENCE_IMAGE_BYTES,
    _read_upload_limited,
    _reference_video_decode_spec,
)
from vllm_omni.errors import GuardrailViolationError
from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionRequestRejectedError
from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class MockVideoResult:
    def __init__(
        self,
        videos,
        audios=None,
        sample_rate=None,
        multimodal_output=None,
        stage_durations=None,
        peak_memory_mb=0.0,
        custom_output=None,
        images: list[Image.Image] | None = None,
    ):
        self.multimodal_output = dict(multimodal_output or {"video": videos})
        if audios is not None:
            self.multimodal_output["audio"] = audios
        if sample_rate is not None:
            self.multimodal_output["audio_sample_rate"] = sample_rate
        self.stage_durations = stage_durations or {}
        self.peak_memory_mb = peak_memory_mb
        self.custom_output = custom_output or {}
        self.images = images


class FakeAsyncOmni:
    def __init__(self):
        self.stage_configs = [
            SimpleNamespace(
                stage_type="diffusion",
                final_output=True,
                final_output_type="video",
            )
        ]
        self.default_sampling_params_list = [OmniDiffusionSamplingParams()]
        self.model_class_name: str | None = "WanPipeline"
        self.captured_prompt = None
        self.captured_reference_video_bytes = None
        self.captured_reference_audio_bytes = None
        self.captured_latent_edit_source_bytes = {}
        self.captured_control_reference_bytes = {}
        self.captured_sampling_params_list = None

    def get_diffusion_od_config(self):
        return SimpleNamespace(
            model_class_name=self.model_class_name,
            controlnet_model_path=getattr(self, "controlnet_model_path", None),
        )

    async def generate(self, prompt, request_id, sampling_params_list):
        self.captured_prompt = prompt
        self.captured_sampling_params_list = sampling_params_list
        for control_type in ("edge", "blur", "depth", "seg", "wsm"):
            control_params = sampling_params_list[0].extra_args.get(control_type)
            if isinstance(control_params, dict) and isinstance(control_params.get("control_path"), str):
                self.captured_control_reference_bytes[control_type] = Path(control_params["control_path"]).read_bytes()
        reference_videos = prompt.get("multi_modal_data", {}).get("video")
        if (
            isinstance(reference_videos, list)
            and reference_videos
            and all(isinstance(item, str) for item in reference_videos)
        ):
            self.captured_reference_video_bytes = [Path(item).read_bytes() for item in reference_videos]
        audio = prompt.get("multi_modal_data", {}).get("audio")
        if isinstance(audio, list) and all(isinstance(item, str) for item in audio):
            self.captured_reference_audio_bytes = [Path(item).read_bytes() for item in audio]
        for field_name in ("source_video", "source_audio"):
            source_path = prompt.get("multi_modal_data", {}).get(field_name)
            if isinstance(source_path, str):
                self.captured_latent_edit_source_bytes[field_name] = Path(source_path).read_bytes()
        num_outputs = sampling_params_list[0].num_outputs_per_prompt
        if sampling_params_list[0].emit_request_lifecycle:
            yield MockVideoResult(
                [],
                custom_output={DIFFUSION_REQUEST_LIFECYCLE_KEY: DIFFUSION_REQUEST_STARTED},
            )
        videos = [object() for _ in range(num_outputs)]
        yield MockVideoResult(videos)

    async def abort(self, request_id, *, timeout=None):
        del request_id, timeout


def test_regular_video_endpoint_rejects_realtime_pacing_parameter() -> None:
    handler = OmniOpenAIServingVideo.for_diffusion(FakeAsyncOmni(), model_name="test-model")
    with pytest.raises(HTTPException, match="only supported by /v1/realtime/video"):
        asyncio.run(
            handler._run_and_extract(
                VideoGenerationRequest(prompt="video", streaming_buffer_seconds=0.75),
                "regular-video",
            )
        )


def test_raw_and_base64_encoders_receive_persistent_converter(mocker: MockerFixture):
    engine = FakeAsyncOmni()
    handler = OmniOpenAIServingVideo.for_diffusion(
        engine,
        model_name="test-model",
    )
    assert handler._video_frame_converter.max_workers == 8
    raw_encoder = mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"encoded-video",
    )
    base64_encoder = mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video.encode_video_base64",
        return_value="encoded-video",
    )

    async def _generate_both_response_types():
        request = VideoGenerationRequest(prompt="test prompt")
        await handler.generate_video_bytes(request, "raw-request")
        await handler.generate_videos(request, "base64-request")

    asyncio.run(_generate_both_response_types())

    assert raw_encoder.call_args.kwargs["frame_converter"] is handler._video_frame_converter
    assert base64_encoder.call_args.kwargs["frame_converter"] is handler._video_frame_converter
    handler.shutdown()


@pytest.mark.parametrize("typed_stage", [False, True], ids=["legacy", "typed"])
def test_remote_diffusion_stage_enables_borrowed_frames_for_both_video_responses(
    mocker: MockerFixture, typed_stage: bool
):
    from vllm_omni.config.config_factory import StageConfigFactory

    options = {
        "model_class_name": "MiniMaxH3Pipeline",
        "video_output_transport": {"enable_borrowed_frames": True},
    }
    stage = (
        StageConfigFactory.create_typed_default_diffusion("test-model", options).stage_configs[0]
        if typed_stage
        else StageConfigFactory.create_default_diffusion(options)[0]
    )
    # Like StageDiffusionClient, this frontend engine exposes metadata but no
    # worker od_config. The effective setting is available in stage_configs.
    engine = FakeAsyncOmni()
    engine.stage_configs = [stage]
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="test-model", stage_configs=engine.stage_configs)
    raw_encoder = mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"encoded-video",
    )
    base64_encoder = mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video.encode_video_base64",
        return_value="encoded-video",
    )
    try:

        async def generate_both():
            request = VideoGenerationRequest(prompt="test prompt")
            await handler.generate_video_bytes(request, "raw-request")
            await handler.generate_videos(request, "base64-request")

        asyncio.run(generate_both())
        assert raw_encoder.call_args.kwargs["enable_borrowed_frames"] is True
        assert base64_encoder.call_args.kwargs["enable_borrowed_frames"] is True
    finally:
        handler.shutdown()


@pytest.mark.parametrize(
    ("model_class_name", "preencode_flag"),
    [("WanPipeline", {"preencode_mp4": True}), ("MiniMaxH3Pipeline", {})],
    ids=["explicit-flag", "model-default"],
)
@pytest.mark.parametrize("batch_frames", [0, -1, True, 1.5, "17", None])
def test_preencode_rejects_invalid_batch_frames_before_generation(batch_frames, model_class_name, preencode_flag):
    engine = FakeAsyncOmni()
    engine.model_class_name = model_class_name
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="test-model")
    request = VideoGenerationRequest(
        prompt="test", extra_params={**preencode_flag, "preencode_batch_frames": batch_frames}
    )
    try:
        with pytest.raises(HTTPException, match="preencode_batch_frames") as exc:
            asyncio.run(handler.generate_video_bytes(request, "invalid-batch"))
        assert exc.value.status_code == 400
        assert engine.captured_prompt is None
    finally:
        handler.shutdown()


def test_preencode_opt_out_skips_batch_frame_validation(mocker: MockerFixture):
    mocker.patch("vllm_omni.entrypoints.openai.serving_video._encode_video_bytes", return_value=b"fake-video")
    engine = FakeAsyncOmni()
    engine.model_class_name = "MiniMaxH3Pipeline"
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="test-model")
    request = VideoGenerationRequest(prompt="test", extra_params={"preencode_mp4": False, "preencode_batch_frames": 0})
    try:
        asyncio.run(handler.generate_video_bytes(request, "opt-out"))
        assert engine.captured_sampling_params_list is not None
        assert engine.captured_sampling_params_list[0].extra_args["preencode_mp4"] is False
    finally:
        handler.shutdown()


def test_preencode_rejects_frame_interpolation_before_generation():
    engine = FakeAsyncOmni()
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="test-model")
    request = VideoGenerationRequest(
        prompt="test", enable_frame_interpolation=True, extra_params={"preencode_mp4": True}
    )
    try:
        with pytest.raises(HTTPException, match="enable_frame_interpolation") as exc:
            asyncio.run(handler.generate_video_bytes(request, "interpolated"))
        assert exc.value.status_code == 400
        assert engine.captured_prompt is None
    finally:
        handler.shutdown()


@pytest.mark.parametrize(
    ("request_fields", "expect_worker_mp4", "expected_fps"),
    [
        ({}, True, 24),
        ({"fps": 24}, True, 24),
        ({"fps": 12}, False, 12),
        ({"fps": 12, "extra_params": {"preencode_mp4": False}}, False, 12),
        ({"extra_params": {"preencode_mp4": False}}, False, 24),
    ],
)
def test_h3_default_preencode_keeps_the_requested_frame_rate(
    mocker: MockerFixture, request_fields, expect_worker_mp4, expected_fps
):
    engine = FakeAsyncOmni()
    engine.model_class_name = "MiniMaxH3Pipeline"
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="test-model")
    frames = np.zeros((6, 24, 32, 3), dtype=np.uint8)
    captured = {}

    async def fake_run_generation(prompt, gen_params, request_id, **kwargs):
        captured["extra_args"] = dict(gen_params.extra_args)
        # Like the H3 worker, a pre-encoded MP4 is always muxed at the model's native 24 fps.
        if gen_params.extra_args.get("preencode_mp4"):
            video = mux_video_audio_bytes(frames, fps=24, video_codec_options={"preset": "ultrafast"})
        else:
            video = frames
        return MockVideoResult([video], multimodal_output={"video": [video], "metadata": {"video": {"fps": 24.0}}})

    mocker.patch.object(handler, "_run_generation", side_effect=fake_run_generation)
    try:
        result = asyncio.run(
            handler.generate_video_bytes(VideoGenerationRequest(prompt="test", **request_fields), "fps")
        )
        assert bool(captured["extra_args"].get("preencode_mp4")) is expect_worker_mp4
        with av.open(io.BytesIO(result.video_bytes)) as container:
            stream_fps = float(container.streams.video[0].average_rate)
        assert stream_fps == expected_fps
        assert result.video_metadata["fps"] == expected_fps
    finally:
        handler.shutdown()


@pytest.mark.parametrize("interpolate", [False, True])
def test_h3_default_preencode_skips_frame_interpolation_requests(mocker: MockerFixture, interpolate):
    mocker.patch("vllm_omni.entrypoints.openai.serving_video._encode_video_bytes", return_value=b"fake-video")
    engine = FakeAsyncOmni()
    engine.model_class_name = "MiniMaxH3Pipeline"
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="test-model")
    request = VideoGenerationRequest(prompt="test", enable_frame_interpolation=interpolate)
    try:
        asyncio.run(handler.generate_video_bytes(request, "interp"))
        assert engine.captured_sampling_params_list is not None
        assert engine.captured_sampling_params_list[0].extra_args.get("preencode_mp4") is (
            None if interpolate else True
        )
    finally:
        handler.shutdown()


@pytest.mark.parametrize("method", ["generate_video_bytes", "generate_videos"])
def test_h3_ffmpeg_backend_skips_default_preencode(mocker: MockerFixture, method):
    encoder = mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video."
        + ("_encode_video_bytes" if method == "generate_video_bytes" else "encode_video_base64"),
        return_value=b"fake-video" if method == "generate_video_bytes" else "fake-video",
    )
    engine = FakeAsyncOmni()
    engine.model_class_name = "MiniMaxH3Pipeline"
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="test-model")
    request = VideoGenerationRequest(prompt="test", extra_params={"video_encoder_backend": "ffmpeg"})
    try:
        asyncio.run(getattr(handler, method)(request, "ffmpeg"))
        assert engine.captured_sampling_params_list is not None
        assert not engine.captured_sampling_params_list[0].extra_args.get("preencode_mp4")
        assert encoder.call_args.kwargs["backend"] == "ffmpeg"
    finally:
        handler.shutdown()


@pytest.mark.parametrize("method", ["generate_video_bytes", "generate_videos"])
@pytest.mark.parametrize(
    ("defaults", "extra_params"),
    [
        ({}, {"preencode_mp4": True, "video_encoder_backend": "ffmpeg"}),
        ({"preencode_mp4": True}, {"video_encoder_backend": "ffmpeg"}),
        ({"preencode_mp4": True, "video_encoder_backend": "ffmpeg"}, {}),
    ],
)
def test_preencode_rejects_ffmpeg_backend_before_generation(method, defaults, extra_params):
    engine = FakeAsyncOmni()
    engine.default_sampling_params_list[0].extra_args.update(defaults)
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="test-model")
    request = VideoGenerationRequest(prompt="test", extra_params=extra_params)
    try:
        with pytest.raises(HTTPException, match="preencode_mp4 cannot be combined") as exc:
            asyncio.run(getattr(handler, method)(request, "conflicting-encoder"))
        assert exc.value.status_code == 400
        assert engine.captured_prompt is None
    finally:
        handler.shutdown()


@pytest.mark.parametrize("method", ["generate_video_bytes", "generate_videos"])
@pytest.mark.parametrize("inherited", [False, True])
def test_rejects_invalid_video_encoder_backend_before_generation(method, inherited):
    engine = FakeAsyncOmni()
    extra_params = {"video_encoder_backend": "bogus"}
    if inherited:
        engine.default_sampling_params_list[0].extra_args.update(extra_params)
        extra_params = {}
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="test-model")
    request = VideoGenerationRequest(prompt="test", extra_params=extra_params)
    try:
        with pytest.raises(HTTPException, match="Unsupported video encoder backend") as exc:
            asyncio.run(getattr(handler, method)(request, "invalid-encoder"))
        assert exc.value.status_code == 400
        assert engine.captured_prompt is None
    finally:
        handler.shutdown()


@pytest.mark.parametrize("method", ["generate_video_bytes", "generate_videos"])
@pytest.mark.parametrize("backend", ["pyav", "ffmpeg"])
def test_video_encoder_backend_uses_merged_defaults(mocker: MockerFixture, method, backend):
    encoder = mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video."
        + ("_encode_video_bytes" if method == "generate_video_bytes" else "encode_video_base64"),
        return_value=b"fake-video" if method == "generate_video_bytes" else "fake-video",
    )
    engine = FakeAsyncOmni()
    engine.default_sampling_params_list[0].extra_args.update(preencode_mp4=True, video_encoder_backend="ffmpeg")
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="test-model")
    # A request may opt out of worker encoding and override the deployment's backend.
    extra_params: dict[str, bool | str] = {"preencode_mp4": False}
    if backend == "pyav":
        extra_params["video_encoder_backend"] = backend
    request = VideoGenerationRequest(prompt="test", extra_params=extra_params)
    try:
        asyncio.run(getattr(handler, method)(request, "inherited-encoder"))
        assert engine.captured_sampling_params_list is not None
        assert engine.captured_sampling_params_list[0].extra_args["preencode_mp4"] is False
        assert encoder.call_args.kwargs["backend"] == backend
    finally:
        handler.shutdown()


def test_preencoded_video_bytes_preserve_metadata(mocker: MockerFixture):
    from vllm_omni.entrypoints.openai.serving_video import VideoGenerationArtifacts

    handler = OmniOpenAIServingVideo.for_diffusion(FakeAsyncOmni(), model_name="test-model")
    # Resolved frame count differs from anything the request asked for, so the
    # metadata has to come from the encoded stream rather than request defaults.
    preencoded = _make_test_video_bytes((32, 24), num_frames=7)
    artifacts = VideoGenerationArtifacts(
        videos=[preencoded],
        audios=[None],
        actions=[None],
        audio_sample_rate=24000,
        output_fps=24.0,
        stage_durations={"decode": 0.5},
        peak_memory_mb=123.0,
        metrics={"generation_time": 1.25},
    )
    mocker.patch.object(handler, "_run_and_extract", return_value=artifacts)
    encoder = mocker.patch("vllm_omni.entrypoints.openai.serving_video._encode_video_bytes")
    try:
        result = asyncio.run(handler.generate_video_bytes(VideoGenerationRequest(prompt="test"), "preencoded"))
        assert result == EncodedVideoResult(
            video_bytes=preencoded,
            stage_durations={"decode": 0.5},
            peak_memory_mb=123.0,
            action=None,
            video_metadata={
                "fps": 24.0,
                "num_frames": 7,
                "duration_s": 7 / 24.0,
                "metrics": {"generation_time": 1.25},
            },
        )
        assert result.lidar_bytes is None
        encoder.assert_not_called()
    finally:
        handler.shutdown()


@pytest.mark.parametrize("frame_counts", [[7], (7,)])
def test_preencoded_worker_frame_counts_avoid_reopening_mp4(mocker: MockerFixture, frame_counts):
    handler = OmniOpenAIServingVideo.for_diffusion(FakeAsyncOmni(), model_name="test-model")
    result = MockVideoResult(
        [b"already-encoded"],
        multimodal_output={
            "video": [b"already-encoded"],
            "metadata": {"video": {"fps": 24.0, "frame_counts": frame_counts}},
        },
    )
    mocker.patch.object(handler, "_run_generation", return_value=result)
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video.count_mp4_frames",
        side_effect=AssertionError("worker frame counts must avoid opening the container"),
    )
    try:
        output = asyncio.run(
            handler.generate_video_bytes(VideoGenerationRequest(prompt="test", num_frames=99), "known-count")
        )
        assert output.video_bytes == b"already-encoded"
        assert output.video_metadata == {"fps": 24.0, "num_frames": 7, "duration_s": 7 / 24.0}
    finally:
        handler.shutdown()


@pytest.mark.parametrize("frame_counts", [None, [], [7, 9], [0], [-1], [True], ["7"], 7])
def test_invalid_worker_frame_counts_fall_back_without_losing_video(mocker: MockerFixture, frame_counts):
    handler = OmniOpenAIServingVideo.for_diffusion(FakeAsyncOmni(), model_name="test-model")
    result = MockVideoResult(
        [b"already-encoded"],
        multimodal_output={
            "video": [b"already-encoded"],
            "metadata": {"video": {"fps": 24.0, "frame_counts": frame_counts}},
        },
    )
    mocker.patch.object(handler, "_run_generation", return_value=result)
    count_frames = mocker.patch("vllm_omni.entrypoints.openai.serving_video.count_mp4_frames", return_value=7)
    try:
        output = asyncio.run(
            handler.generate_video_bytes(VideoGenerationRequest(prompt="test", num_frames=99), "fallback-count")
        )
        assert output.video_bytes == b"already-encoded"
        assert output.video_metadata == {"fps": 24.0, "num_frames": 7, "duration_s": 7 / 24.0}
        count_frames.assert_called_once_with(b"already-encoded")
    finally:
        handler.shutdown()


def test_resolve_diffusion_od_config_falls_back_to_attribute():
    od_config = SimpleNamespace(model_class_name="WanPipeline")
    handler = OmniOpenAIServingVideo.for_diffusion(
        SimpleNamespace(od_config=od_config),
        model_name="test-model",
    )

    assert handler._resolve_diffusion_od_config() is od_config


def test_resolve_diffusion_od_config_prefers_getter_over_attribute():
    attribute_config = SimpleNamespace(model_class_name="WanPipeline")
    getter_config = SimpleNamespace(model_class_name="MiniMaxH3Pipeline")
    handler = OmniOpenAIServingVideo.for_diffusion(
        SimpleNamespace(
            od_config=attribute_config,
            get_diffusion_od_config=lambda: getter_config,
        ),
        model_name="test-model",
    )

    assert handler._resolve_diffusion_od_config() is getter_config


class BlockingVideoHandler:
    supports_mixed_reference_inputs = False
    supports_multiview_reference_inputs = False
    supports_latent_mask_editing = False
    supports_latent_continuation = False
    supported_control_upload_types: frozenset[str] = frozenset()
    is_minimax_h3 = False

    def __init__(self):
        self.model_name = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
        self.stage_configs = None
        self.started = threading.Event()
        self.cancelled = threading.Event()

    def set_stage_configs_if_missing(self, stage_configs):
        if self.stage_configs is None:
            self.stage_configs = stage_configs

    def resolve_video_params(self, request):
        return request.resolve_video_params()

    async def generate_video_bytes(
        self,
        request,
        reference_id,
        *,
        reference_image=None,
        reference_video=None,
        reference_audio=None,
        on_started=None,
        latent_edit_input=None,
    ):
        del request, reference_id, reference_image, reference_video, reference_audio, latent_edit_input
        if on_started is not None:
            await on_started()
        self.started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise

    async def abort_request(self, request_id):
        del request_id


class HangingAbortHandler(BlockingVideoHandler):
    """Engine abort never returns; DELETE must time out and still cancel."""

    async def abort_request(self, request_id):
        del request_id
        await asyncio.sleep(30)


class CompletingDuringAbortHandler(BlockingVideoHandler):
    """Finishes and persists output while DELETE is still awaiting abort."""

    def __init__(self):
        super().__init__()
        self._finish = asyncio.Event()

    async def generate_video_bytes(
        self,
        request,
        reference_id,
        *,
        reference_image=None,
        reference_video=None,
        reference_audio=None,
        on_started=None,
        latent_edit_input=None,
    ):
        del request, reference_image, reference_video, reference_audio, latent_edit_input
        if on_started is not None:
            await on_started()
        self.started.set()
        await self._finish.wait()
        return EncodedVideoResult(video_bytes=b"late-complete", stage_durations={}, peak_memory_mb=0.0)

    async def abort_request(self, request_id):
        self._finish.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            job = await stores.JOB_STORE.get(request_id)
            if job is not None and job.status is VideoGenerationStatus.COMPLETED and job.file_name is not None:
                return
            await asyncio.sleep(0.01)
        raise RuntimeError(f"video job {request_id} did not complete during abort")


class SchedulerQueuedVideoHandler(BlockingVideoHandler):
    """Parks after engine submission but before scheduler admission."""

    def __init__(self):
        super().__init__()
        self.admit = threading.Event()
        self.in_progress = threading.Event()

    async def generate_video_bytes(
        self,
        request,
        reference_id,
        *,
        reference_image=None,
        reference_video=None,
        reference_audio=None,
        on_started=None,
        latent_edit_input=None,
    ):
        del request, reference_id, reference_image, reference_video, reference_audio, latent_edit_input
        self.started.set()
        try:
            while not self.admit.is_set():
                await asyncio.sleep(0.01)
            if on_started is not None:
                await on_started()
            self.in_progress.set()
            await asyncio.Future()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


class AbortTrackingOmni(FakeAsyncOmni):
    def __init__(self):
        super().__init__()
        self.aborted: list[str] = []
        self.entered = threading.Event()

    async def generate(self, prompt, request_id, sampling_params_list):
        del prompt, request_id, sampling_params_list
        self.entered.set()
        yield MockVideoResult(
            [],
            custom_output={DIFFUSION_REQUEST_LIFECYCLE_KEY: DIFFUSION_REQUEST_STARTED},
        )
        await asyncio.Future()

    async def abort(self, request_id, *, timeout=None):
        assert timeout is not None
        self.aborted.append(request_id)


class FakeServerSocket:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def isolated_video_backends(tmp_path, monkeypatch):
    """Use isolated in-memory metadata and local storage for each test."""
    store = AsyncDictStore()
    tasks = TaskRegistry()
    storage = LocalStorageManager(storage_path=str(tmp_path / "storage"))
    monkeypatch.setattr(stores, "JOB_STORE", store)
    monkeypatch.setattr(stores, "JOB_TASKS", tasks)
    monkeypatch.setattr(api_server, "STORAGE_MANAGER", storage)
    monkeypatch.setattr(video_generation_helpers, "STORAGE_MANAGER", storage)
    return store, tasks, storage


@pytest.mark.parametrize("model_class_name", [None, "SeedVR2Pipeline", "auto"])
@pytest.mark.asyncio
async def test_server_worker_keeps_engine_alive_until_http_shutdown(monkeypatch, model_class_name):
    # Resolve imports outside the timed server-lifecycle assertions.
    from vllm_omni.diffusion.models.seedvr2 import long_video  # noqa: F401

    app = FastAPI()
    events: list[str] = []
    serve_started = asyncio.Event()
    http_shutdown = asyncio.Event()
    engine_context_exited = asyncio.Event()
    sock = FakeServerSocket()

    class FakeEngine:
        from vllm_omni.engine.omni_engine_base import OmniEngineBase

        engine = object.__new__(OmniEngineBase)
        engine.tracer_provider = None
        stage_configs = []

        def get_diffusion_od_config(self):
            if model_class_name == "auto":
                return SimpleNamespace(model_class_name="SeedVR2Pipeline")
            return None

        async def get_supported_tasks(self):
            return ("generate",)

    @asynccontextmanager
    async def fake_build_async_omni(*args, **kwargs):
        del args, kwargs
        events.append("engine_enter")
        try:
            yield FakeEngine()
        finally:
            events.append("engine_exit")
            engine_context_exited.set()

    async def fake_serve_http(*args, **kwargs):
        del args, kwargs
        events.append("serve_http")
        serve_started.set()

        async def wait_for_shutdown():
            await http_shutdown.wait()
            events.append("http_shutdown")

        return asyncio.create_task(wait_for_shutdown())

    async def fake_storage_start(*, on_expire):
        assert on_expire == stores.JOB_STORE.remove_many
        events.append("storage_start")

    async def fake_storage_stop():
        events.append("storage_stop")

    @asynccontextmanager
    async def fake_latent_source_sweep(handler):
        events.append("latent_sweep_start")
        yield
        events.append("latent_sweep_stop")

    async def fake_get_vllm_config(engine_client):
        del engine_client
        return None

    async def fake_init_app_state(engine_client, state, args):
        del engine_client, state, args
        events.append("init_app_state")

    monkeypatch.setattr(api_server, "build_async_omni", fake_build_async_omni)
    monkeypatch.setattr(api_server, "build_openai_app", lambda args, supported_tasks: app)
    monkeypatch.setattr(api_server, "serve_http", fake_serve_http)
    monkeypatch.setattr(api_server.STORAGE_MANAGER, "start", fake_storage_start)
    monkeypatch.setattr(api_server.STORAGE_MANAGER, "stop", fake_storage_stop)
    monkeypatch.setattr(api_server, "_latent_source_sweep", fake_latent_source_sweep)
    monkeypatch.setattr(api_server.openai_app_state, "_get_vllm_config", fake_get_vllm_config)
    monkeypatch.setattr(api_server, "omni_init_app_state", fake_init_app_state)
    monkeypatch.setattr(api_server, "get_uvicorn_log_config", lambda args: None)

    args = SimpleNamespace(
        tool_parser_plugin="",
        reasoning_parser_plugin="",
        reasoning_parser=None,
        structured_outputs_config=SimpleNamespace(reasoning_parser=None),
        enable_ssl_refresh=False,
        host="127.0.0.1",
        port=0,
        uvicorn_log_level="info",
        disable_uvicorn_access_log=True,
        ssl_keyfile=None,
        ssl_certfile=None,
        ssl_ca_certs=None,
        ssl_cert_reqs=None,
        ssl_ciphers=None,
        h11_max_incomplete_event_size=None,
        h11_max_header_count=None,
    )

    if model_class_name != "auto" and model_class_name is not None:
        args.model_class_name = model_class_name

    worker_task = asyncio.create_task(api_server.omni_run_server_worker("127.0.0.1:0", sock, args))
    await asyncio.wait_for(serve_started.wait(), timeout=2)

    route_paths = app.openapi()["paths"]
    assert ("/v1/seedvr2/restore-long" in route_paths) == (model_class_name is not None)
    if model_class_name is not None:
        assert app.state.seedvr2_long_port == args.port
    assert not engine_context_exited.is_set()

    http_shutdown.set()
    await asyncio.wait_for(worker_task, timeout=2)

    assert sock.closed
    assert events.index("http_shutdown") < events.index("engine_exit")
    assert events.index("http_shutdown") < events.index("storage_stop") < events.index("engine_exit")
    assert events.index("storage_start") < events.index("latent_sweep_start") < events.index("serve_http")
    assert events.index("http_shutdown") < events.index("latent_sweep_stop") < events.index("storage_stop")


@pytest.fixture
def test_client():
    app = FastAPI()
    app.state.api_server_count = 1
    app.include_router(router)
    app.state.openai_serving_video = OmniOpenAIServingVideo.for_diffusion(
        diffusion_engine=FakeAsyncOmni(),
        model_name="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    )
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
@pytest.mark.parametrize("typed_stage", [False, True], ids=["legacy", "typed"])
@pytest.mark.parametrize("step_execution", [False, True], ids=["offline", "realtime"])
def test_vidu_s3_rejects_http_video_generation(
    endpoint, typed_stage, step_execution, test_client, mocker: MockerFixture
):
    from vllm_omni.config.config_factory import StageConfigFactory

    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "ViduS3Pipeline"
    options = {
        "model_class_name": "ViduS3Pipeline",
        "step_execution": step_execution,
        "streaming_output": step_execution,
    }
    engine.stage_configs = (
        list(StageConfigFactory.create_typed_default_diffusion("test-model", options).stage_configs)
        if typed_stage
        else StageConfigFactory.create_default_diffusion(options)
    )
    mocker.patch("vllm_omni.entrypoints.openai.serving_video._encode_video_bytes", return_value=b"encoded-video")

    response = test_client.post(endpoint, data={"prompt": "A person speaking."})

    assert response.status_code == 400
    assert (
        response.json()["detail"] == "Vidu S3 does not support HTTP /v1/videos; use /v1/realtime/video or offline Omni."
    )
    assert engine.captured_prompt is None


def _make_test_image_bytes(size=(64, 64)) -> bytes:
    image = Image.new("RGB", size, color="blue")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _make_test_image_data_url(size=(64, 64)) -> str:
    image_bytes = _make_test_image_bytes(size)
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def _make_test_video_bytes(size=(32, 24), num_frames=3) -> bytes:
    width, height = size
    frames = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    for idx in range(num_frames):
        frames[idx, :, :, 0] = idx * 40
        frames[idx, :, :, 1] = 128
        frames[idx, :, :, 2] = 255 - idx * 40
    return mux_video_audio_bytes(frames, fps=8, video_codec_options={"preset": "ultrafast", "threads": "0"})


def _mask_file(value) -> tuple[str, bytes, str]:
    payload = value if isinstance(value, str) else json.dumps(value)
    return "mask.json", payload.encode(), "application/json"


def test_mux_video_audio_marks_aac_priming_timestamp():
    frames = np.zeros((2, 16, 16, 3), dtype=np.uint8)
    audio = np.zeros((2, 2048), dtype=np.float32)

    payload = mux_video_audio_bytes(
        frames,
        fps=24,
        audio_waveform=audio,
        audio_sample_rate=32000,
        video_codec_options={"preset": "ultrafast", "threads": "0"},
    )

    with av.open(io.BytesIO(payload)) as container:
        audio_stream = container.streams.audio[0]
        first_packet = next(packet for packet in container.demux(audio_stream) if packet.pts is not None)

    assert first_packet.pts < 0


def _make_test_video_data_url(size=(32, 24), num_frames=3) -> str:
    encoded = base64.b64encode(_make_test_video_bytes(size, num_frames)).decode("utf-8")
    return f"data:video/mp4;base64,{encoded}"


def _cosmos3_stage_configs():
    return [
        SimpleNamespace(
            stage_type="diffusion",
            final_output=True,
            final_output_type="video",
            engine_args=SimpleNamespace(model_class_name="Cosmos3OmniDiffusersPipeline"),
        )
    ]


def _wait_for_status(client: TestClient, video_id: str, status: str, timeout_s: float = 30.0):
    deadline = time.monotonic() + timeout_s
    last_payload = None
    while time.monotonic() < deadline:
        response = client.get(f"/v1/videos/{video_id}")
        last_payload = response.json()
        if last_payload["status"] == status:
            return last_payload
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for status={status}. Last payload: {last_payload}")


def _wait_until(predicate, timeout_s: float = 30.0, interval_s: float = 0.02):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval_s)
    raise AssertionError("Timed out waiting for condition")


def test_async_video_generation_bypasses_base64(test_client, mocker: MockerFixture):
    """Regression test: Ensure async video generation saves raw bytes directly
    without bouncing through base64 encoding."""
    # We mock _encode_video_bytes (the correct path)
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"raw-mp4-bytes",
    )

    # We assert that encode_video_base64 is never called
    mock_base64 = mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video.encode_video_base64",
        side_effect=RuntimeError("Regression: async video path should not base64 encode"),
    )

    response = test_client.post(
        "/v1/videos",
        data={"prompt": "A base64 test."},
    )
    assert response.status_code == 200
    video_id = response.json()["id"]

    # Wait for completion. If it used base64, the RuntimeError would fail the task
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    mock_base64.assert_not_called()


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
def test_lance_custom_video_frames_override_placeholder_images(endpoint, test_client, mocker: MockerFixture):
    """Both video endpoints must encode the generated frames, not the placeholder image."""
    frames = [Image.new("RGB", (16, 16), color=(i, 0, 0)) for i in range(25)]
    placeholder = Image.new("RGB", (16, 16), color="white")
    result = MockVideoResult([], custom_output={"video_frames": frames}, images=[placeholder])

    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "LancePipeline"

    async def _generate(prompt, request_id, sampling_params_list):
        yield result

    engine.generate = _generate
    encoder = mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"encoded-video",
    )

    response = test_client.post(
        endpoint,
        data={"prompt": "A cat walking", "num_frames": "25", "fps": "8"},
    )
    assert response.status_code == 200, response.text
    if endpoint == "/v1/videos":
        _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
    else:
        assert response.content == b"encoded-video"

    encoder.assert_called_once()
    encoded_frames = encoder.call_args.args[0]
    assert encoded_frames is frames
    assert len(encoded_frames) == 25
    assert all(frame is not placeholder for frame in encoded_frames)
    assert encoder.call_args.kwargs["fps"] == 8


def test_custom_video_frames_numpy_array_overrides_placeholder_images():
    frames: np.ndarray = np.zeros((25, 16, 16, 3), dtype=np.uint8)
    result = MockVideoResult([], custom_output={"video_frames": frames}, images=[Image.new("RGB", (16, 16))])
    handler = OmniOpenAIServingVideo.for_diffusion(FakeAsyncOmni(), model_name="test-model")
    try:
        assert handler._extract_video_outputs(result)[0] is frames
    finally:
        handler.shutdown()


def test_empty_custom_video_frames_do_not_fall_back_to_placeholder_images():
    result = MockVideoResult([], custom_output={"video_frames": []}, images=[Image.new("RGB", (16, 16))])
    handler = OmniOpenAIServingVideo.for_diffusion(FakeAsyncOmni(), model_name="test-model")
    try:
        with pytest.raises(HTTPException) as exc_info:
            handler._extract_video_outputs(result)
        assert exc_info.value.status_code == 500
        assert exc_info.value.detail == "No video outputs found in generation result."
    finally:
        handler.shutdown()


def test_async_video_generation_with_audio_bypasses_base64(test_client, mocker: MockerFixture):
    """Regression test: Ensure async video generation passes audio through
    generate_video_bytes without bouncing through base64 encoding."""
    mock_encode = mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"raw-mp4-bytes",
    )

    mock_base64 = mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video.encode_video_base64",
        side_effect=RuntimeError("Regression: async video path should not base64 encode"),
    )

    engine = test_client.app.state.openai_serving_video._engine_client

    async def _generate(prompt, request_id, sampling_params_list):
        engine.captured_prompt = prompt
        engine.captured_sampling_params_list = sampling_params_list
        yield MockVideoResult([object()], audios=[object()], sample_rate=48000)

    engine.generate = _generate

    response = test_client.post(
        "/v1/videos",
        data={"prompt": "A base64 test with audio."},
    )
    assert response.status_code == 200
    video_id = response.json()["id"]

    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    mock_base64.assert_not_called()

    mock_encode.assert_called_once()
    kwargs = mock_encode.call_args.kwargs
    assert "audio" in kwargs
    assert kwargs["audio"] is not None
    assert kwargs["audio_sample_rate"] == 48000


def test_t2v_video_generation_form(test_client, mocker: MockerFixture):
    fps_values = []

    def _fake_encode(video, fps, audio=None, audio_sample_rate=None, **kwargs):
        fps_values.append(fps)
        return b"fake-video"

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        side_effect=_fake_encode,
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A cat runs across the street.",
            "size": "640x360",
            "seconds": "2",
            "fps": "12",
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    engine = test_client.app.state.openai_serving_video._engine_client
    assert engine.captured_prompt["modalities"] == ["video"]
    captured = engine.captured_sampling_params_list[0]
    assert captured.num_outputs_per_prompt == 1
    assert captured.width == 640
    assert captured.height == 360
    assert captured.num_frames == 24
    assert captured.fps == 12
    assert captured.frame_rate == 12.0
    assert fps_values == [12]


def test_i2v_video_generation_form(test_client, mocker: MockerFixture):
    image_bytes = _make_test_image_bytes((48, 32))

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "A bear playing with yarn."},
        files={"input_reference": ("input.png", image_bytes, "image/png")},
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    engine = test_client.app.state.openai_serving_video._engine_client
    prompt = engine.captured_prompt
    assert "multi_modal_data" in prompt
    assert "image" in prompt["multi_modal_data"]
    input_image = prompt["multi_modal_data"]["image"]
    assert isinstance(input_image, Image.Image)
    assert input_image.size == (48, 32)


def test_i2v_video_generation_resizes_input_to_requested_dimensions(test_client, mocker: MockerFixture):
    image_bytes = _make_test_image_bytes((48, 32))

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A bear playing with yarn.",
            "width": "96",
            "height": "64",
        },
        files={"input_reference": ("input.png", image_bytes, "image/png")},
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    engine = test_client.app.state.openai_serving_video._engine_client
    prompt = engine.captured_prompt
    input_image = prompt["multi_modal_data"]["image"]
    assert isinstance(input_image, Image.Image)
    assert input_image.size == (96, 64)


def test_i2v_resize_policy_can_defer_to_pipeline(monkeypatch):
    engine = FakeAsyncOmni()
    engine.get_diffusion_od_config = lambda: SimpleNamespace(  # type: ignore[method-assign]
        model="org/model",
        model_class_name="ExamplePipeline",
        revision="pinned-revision",
    )
    captured: dict[str, str | None] = {}

    def fake_policy(model_class_name, *, model, revision=None):
        captured.update(
            model_class_name=model_class_name,
            model=model,
            revision=revision,
        )
        return True

    monkeypatch.setattr(
        "vllm_omni.entrypoints.openai.serving_video.should_preserve_reference_image_size",
        fake_policy,
    )
    handler = OmniOpenAIServingVideo.for_diffusion(
        diffusion_engine=engine,
        model_name="fallback/model",
    )
    image = Image.new("RGB", (48, 32))

    asyncio.run(
        handler._run_and_extract(
            VideoGenerationRequest(prompt="A bear playing with yarn.", width=96, height=64),
            "pipeline-owned-resize",
            reference_image=ReferenceImage(image),
        )
    )

    assert engine.captured_prompt is not None
    input_image = engine.captured_prompt["multi_modal_data"]["image"]
    assert isinstance(input_image, Image.Image)
    assert input_image.size == (48, 32)
    assert captured == {
        "model_class_name": "ExamplePipeline",
        "model": "org/model",
        "revision": "pinned-revision",
    }


def test_i2v_minimax_h3_preserves_reference_geometry():
    engine = FakeAsyncOmni()
    engine.model_class_name = "MiniMaxH3Pipeline"
    handler = OmniOpenAIServingVideo.for_diffusion(
        diffusion_engine=engine,
        model_name="MiniMaxAI/MiniMax-H3",
    )
    image = Image.new("RGB", (48, 32))

    asyncio.run(
        handler._run_and_extract(
            VideoGenerationRequest(prompt="A bear playing with yarn.", width=96, height=64),
            "minimax-h3-reference-geometry",
            reference_image=ReferenceImage(image),
        )
    )

    assert engine.captured_prompt is not None
    assert engine.captured_sampling_params_list is not None
    input_image = engine.captured_prompt["multi_modal_data"]["image"]
    assert isinstance(input_image, Image.Image)
    assert input_image.size == (48, 32)
    sampling_params = engine.captured_sampling_params_list[0]
    assert (sampling_params.width, sampling_params.height) == (96, 64)


@pytest.mark.parametrize(
    ("model_class_name", "expected_size"),
    [
        ("Cosmos3OmniDiffusersPipeline", (480, 800)),
        ("Cosmos3OmniPipeline", (480, 800)),
        ("Cosmos3NanoSimBimanualPipeline", (320, 192)),
    ],
)
def test_i2v_cosmos3_reference_geometry_reaches_pipeline(model_class_name, expected_size):
    engine = FakeAsyncOmni()
    engine.model_class_name = model_class_name
    handler = OmniOpenAIServingVideo.for_diffusion(
        diffusion_engine=engine,
        model_name="nvidia/Cosmos3-Nano",
    )

    asyncio.run(
        handler._run_and_extract(
            VideoGenerationRequest(prompt="A robot arm picks up a cup.", width=320, height=192),
            "cosmos3-reference-geometry",
            reference_image=ReferenceImage(Image.new("RGB", (480, 800))),
        )
    )

    assert engine.captured_prompt is not None
    input_image = engine.captured_prompt["multi_modal_data"]["image"]
    assert isinstance(input_image, Image.Image)
    assert input_image.size == expected_size


def test_i2v_extra_params_dimensions_preserve_input_image_geometry(test_client, mocker: MockerFixture):
    image_bytes = _make_test_image_bytes((48, 48))
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A bear playing with yarn.",
            "extra_params": json.dumps({"width": 96, "height": 64}),
        },
        files={"input_reference": ("input.png", image_bytes, "image/png")},
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    engine = test_client.app.state.openai_serving_video._engine_client
    input_image = engine.captured_prompt["multi_modal_data"]["image"]
    assert isinstance(input_image, Image.Image)
    assert input_image.size == (48, 48)
    sampling_params = engine.captured_sampling_params_list[0]
    assert sampling_params.extra_args["width"] == 96
    assert sampling_params.extra_args["height"] == 64


@pytest.mark.parametrize(
    ("generation_request", "expected_num_frames", "expected_duration"),
    [
        (
            VideoGenerationRequest(prompt="top-level frames", seconds="5", num_frames=9),
            9,
            5.0,
        ),
        (
            VideoGenerationRequest(prompt="nested frames", video_params=VideoParams(num_frames=9)),
            9,
            None,
        ),
        (
            VideoGenerationRequest(prompt="seconds only", seconds="5"),
            120,
            5.0,
        ),
    ],
)
def test_video_generation_bridges_request_fields(generation_request, expected_num_frames, expected_duration):
    engine = FakeAsyncOmni()
    handler = OmniOpenAIServingVideo.for_diffusion(
        diffusion_engine=engine,
        model_name="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    )

    asyncio.run(handler._run_and_extract(generation_request, "field-bridge"))

    assert engine.captured_sampling_params_list is not None
    sampling = engine.captured_sampling_params_list[0]
    # Top-level ``seconds`` bridges into extra_args["duration"]; num_frames is
    # passed through (or derived as seconds x fps when omitted). No private
    # provenance channel is injected.
    assert "_vllm_request_context" not in sampling.extra_args
    assert sampling.num_frames == expected_num_frames
    if expected_duration is None:
        assert "duration" not in sampling.extra_args
    else:
        assert sampling.extra_args["duration"] == expected_duration


def test_magi2_i2v_preserves_reference_geometry_for_model_preprocessing(test_client, mocker: MockerFixture):
    image_bytes = _make_test_image_bytes((48, 32))
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "Magi2Pipeline"

    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A bear playing with yarn.",
            "width": "96",
            "height": "64",
        },
        files={"input_reference": ("input.png", image_bytes, "image/png")},
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    input_image = engine.captured_prompt["multi_modal_data"]["image"]
    assert isinstance(input_image, Image.Image)
    assert input_image.size == (48, 32)


@pytest.mark.parametrize(
    ("overrides", "frames", "seed"),
    [({}, 240, 42), ({"num_frames": 107, "seed": 0}, 107, 0), ({"seconds": "4"}, 96, 42)],
)
def test_r1_full_request_sampling_defaults(overrides, frames, seed):
    from vllm_omni.config.stage_config import load_deploy_config

    deploy = Path(__file__).resolve().parents[3] / "vllm_omni" / "deploy" / "taomate_r1_usp4_full_request.yaml"
    defaults = load_deploy_config(deploy).stages[0].default_sampling_params
    engine = FakeAsyncOmni()
    engine.model_class_name = "TaoMateR1Pipeline"
    engine.default_sampling_params_list = [OmniDiffusionSamplingParams(**defaults)]
    handler = OmniOpenAIServingVideo.for_diffusion(diffusion_engine=engine, model_name="TaoMate-R1")
    asyncio.run(
        handler._run_and_extract(
            VideoGenerationRequest(prompt="p", **overrides),
            "r1",
            reference_image=ReferenceImage(Image.new("RGB", (48, 32))),
        )
    )
    assert engine.captured_sampling_params_list is not None
    sampling = engine.captured_sampling_params_list[0]
    assert (sampling.num_frames, sampling.seed) == (frames, seed)


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
@pytest.mark.parametrize("kind", ["video", "audio"])
def test_r1_http_rejects_mixed_references_before_decode(endpoint, kind, test_client, mocker):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "TaoMateR1Pipeline"
    helpers = "vllm_omni.entrypoints.openai.video.generation.helpers"
    decode = mocker.patch(f"{helpers}.decode_input_reference")
    audio = mocker.patch(f"{helpers}.decode_audio_url")
    response = test_client.post(
        endpoint,
        data={
            "prompt": "p",
            "image_reference": json.dumps({"image_url": _make_test_image_data_url()}),
            f"{kind}_reference": json.dumps({f"{kind}_url": "https://example.com/media"}),
        },
    )
    assert response.status_code == 400
    assert "only image references" in response.text
    decode.assert_not_called()
    audio.assert_not_called()
    assert engine.captured_prompt is None


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
def test_r1_http_preserves_ordered_images(endpoint, test_client, mocker):
    mocker.patch("vllm_omni.entrypoints.openai.serving_video._encode_video_bytes", return_value=b"fake-video")
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "TaoMateR1Pipeline"
    sizes = [(48, 32), (32, 48)]
    references = [{"image_url": _make_test_image_data_url(size)} for size in sizes]
    response = test_client.post(endpoint, data={"prompt": "p", "image_reference": json.dumps(references)})
    assert response.status_code == 200
    if endpoint == "/v1/videos":
        _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
    assert [image.size for image in engine.captured_prompt["multi_modal_data"]["image"]] == sizes


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
@pytest.mark.parametrize("count", [0, 10])
def test_r1_http_requires_one_to_nine_images(endpoint, count, test_client, mocker):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "TaoMateR1Pipeline"
    decode = mocker.patch("vllm_omni.entrypoints.openai.video.generation.helpers.decode_input_reference")
    data = {"prompt": "p"}
    if count:
        data["image_reference"] = json.dumps([{"image_url": _make_test_image_data_url()}] * count)
    response = test_client.post(endpoint, data=data)
    assert response.status_code == 400
    assert "between 1 and 9" in response.text
    decode.assert_not_called()


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
def test_r1_http_rejects_video_upload_as_image(endpoint, test_client, mocker):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "TaoMateR1Pipeline"
    decode = mocker.patch("vllm_omni.entrypoints.openai.video.generation.helpers.decode_input_reference")
    response = test_client.post(
        endpoint, data={"prompt": "p"}, files={"input_reference": ("clip.mp4", b"video", "video/mp4")}
    )
    assert response.status_code == 400
    assert "not a valid image" in response.text
    decode.assert_not_called()
    assert engine.captured_prompt is None


def test_magi2_serving_applies_native_defaults_and_rejects_explicit_frame_mismatch():
    engine = FakeAsyncOmni()
    engine.model_class_name = "Magi2Pipeline"
    handler = OmniOpenAIServingVideo.for_diffusion(
        diffusion_engine=engine,
        model_name="sand-ai/MAGI-2-preview",
    )

    asyncio.run(handler._run_and_extract(VideoGenerationRequest(prompt="A fox walks through snow"), "defaults"))

    assert engine.captured_sampling_params_list is not None
    sampling = engine.captured_sampling_params_list[0]
    assert (sampling.width, sampling.height) == (896, 512)
    assert sampling.num_frames == 125
    assert sampling.fps == sampling.frame_rate == 12.5
    assert sampling.num_inference_steps == 100
    assert "duration" not in sampling.extra_args

    with pytest.raises(HTTPException, match="10-second clips only"):
        asyncio.run(
            handler._run_and_extract(
                VideoGenerationRequest(prompt="A fox walks through snow", seconds="5"),
                "bad-duration",
            )
        )
    with pytest.raises(HTTPException, match="10-second clips only"):
        asyncio.run(
            handler._run_and_extract(
                VideoGenerationRequest(
                    prompt="A fox walks through snow",
                    extra_params={"duration": 5},
                ),
                "bad-duration-extra",
            )
        )

    with pytest.raises(HTTPException, match="requires 125 frames"):
        asyncio.run(
            handler._run_and_extract(
                VideoGenerationRequest(prompt="A fox walks through snow", num_frames=1),
                "bad-frames",
            )
        )


@pytest.mark.parametrize(
    "fields,size,fps,frames",
    [
        ({}, "1280x720", 25, 250),
        ({"fps": "12.5"}, "1280x720", 12.5, 125),
        ({"size": "720x720"}, "720x720", 25, 250),
        ({"fps": "12.5", "seconds": "3"}, "1280x720", 12.5, 41),
        ({"fps": "12.5", "seconds": "30"}, "1280x720", 12.5, 377),
        ({"extra_params": '{"resolution":"540p","fps":12.5}'}, "896x512", 12.5, 125),
        (
            {"extra_params": '{"resolution":"540p"}', "aspect_ratio": "9:16", "fps": "12.5", "seconds": "8"},
            "512x896",
            12.5,
            101,
        ),
    ],
)
def test_magi2_async_geometry_and_timing(test_client, mocker, fields, size, fps, frames):
    encoder = _mock_encode_video_bytes(mocker)
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "Magi2VideoPipeline"
    response = test_client.post("/v1/videos", data={"prompt": "A forest", **fields})
    assert response.status_code == 200, response.text
    queued = response.json()
    completed = _wait_for_status(test_client, queued["id"], VideoGenerationStatus.COMPLETED.value)
    for metadata in (queued, completed):
        assert metadata["size"] == size
        assert metadata["fps"] == fps
        assert metadata["seconds"] == fields.get("seconds", "10")
        assert metadata["num_frames"] == frames
        assert metadata["duration_s"] == pytest.approx(frames / fps)
    sampling = engine.captured_sampling_params_list[0]
    assert f"{sampling.width}x{sampling.height}" == size
    assert sampling.fps == sampling.frame_rate == encoder.call_args.kwargs["fps"] == fps
    assert sampling.num_frames == frames
    assert sampling.num_inference_steps == 16
    if "seconds" in fields:
        assert sampling.extra_args["duration"] == float(fields["seconds"])


def test_magi2_sync_muxes_native_half_rate_and_audio(test_client):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "Magi2VideoPipeline"

    async def generate(prompt, request_id, sampling_params_list):
        params = sampling_params_list[0]
        assert (params.width, params.height, params.fps, params.frame_rate) == (896, 512, 12.5, 12.5)
        assert params.num_frames == 13
        frames = np.zeros((13, 24, 32, 3), dtype=np.uint8)
        audio = np.zeros((2, round(44100 * params.num_frames / params.fps)), dtype=np.float32)
        yield MockVideoResult([frames], audios=[audio], sample_rate=44100)

    engine.generate = generate
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "A forest", "fps": "12.5", "seconds": "1", "extra_params": '{"resolution":"540p"}'},
    )
    assert response.status_code == 200
    with av.open(io.BytesIO(response.content)) as container:
        video = container.streams.video[0]
        assert float(video.average_rate) == 12.5
        assert video.frames == 13
        assert float(video.duration * video.time_base) == pytest.approx(13 / 12.5)
        assert container.streams.audio[0].codec_context.sample_rate == 44100


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
@pytest.mark.parametrize("stage_override", [False, True])
@pytest.mark.parametrize("paired_url", [False, True])
def test_magi2_multipart_preserves_first_frame_and_paired_audio(
    test_client, mocker, endpoint, stage_override, paired_url
):
    _mock_encode_video_bytes(mocker)
    engine = test_client.app.state.openai_serving_video._engine_client
    if stage_override:
        engine.model_class_name = "Magi2Pipeline"
        test_client.app.state.stage_configs = [
            {**vars(engine.stage_configs[0]), "diffusion_config": {"model_class_name": "Magi2VideoPipeline"}}
        ]
    else:
        engine.model_class_name = "Magi2VideoPipeline"
    sizes = [(32 + i, 32) for i in range(51)]
    groups = [{"image": i} for i in reversed(range(51)) if i != 37]
    groups.append({"video": 0, "audio": 10})
    groups.extend({"audio": i} for i in range(10))
    files = [("input_references", ("ref.png", _make_test_image_bytes(size), "image/png")) for size in sizes]
    files.append(("input_references", ("clip.mp4", b"video", "video/mp4")))
    files.extend(("input_references", ("ref.wav", bytes([i]), "audio/wav")) for i in range(10))
    data = {"prompt": "p", "extra_params": json.dumps({"first_frame": 37, "reference_groups": groups})}
    if paired_url:
        data["audio_reference"] = json.dumps({"audio_url": "data:audio/wav;base64,cGFpcmVk"})
    else:
        files.append(("input_references", ("paired.wav", b"paired", "audio/wav")))

    response = test_client.post(endpoint, data=data, files=files)

    assert response.status_code == 200
    if endpoint == "/v1/videos":
        _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
    media = engine.captured_prompt["multi_modal_data"]
    assert [image.size for image in media["image"]] == sizes
    assert engine.captured_reference_video_bytes == [b"video"]
    assert engine.captured_reference_audio_bytes == [bytes([i]) for i in range(10)] + [b"paired"]
    assert "reference_order" not in media
    extra = engine.captured_sampling_params_list[0].extra_args
    assert extra["first_frame"] == 37
    assert extra["reference_groups"] == groups
    _wait_until(lambda: all(not Path(path).exists() for path in media["video"] + media["audio"]))


@pytest.mark.parametrize(
    ("model_class", "images", "videos", "audios", "error"),
    [
        ("Magi2VideoPipeline", 52, 0, 0, "51 image files"),
        ("Magi2VideoPipeline", 0, 11, 0, "10 video files"),
        ("Magi2VideoPipeline", 0, 0, 11, "10 audio files"),
        ("Magi2VideoPipeline", 0, 1, 12, "11 audio files"),
        ("MiniMaxH3Pipeline", 9, 3, 1, "12 total references"),
        ("MiniMaxH3ModularPipeline", 9, 3, 1, "12 total references"),
        ("WanPipeline", 9, 3, 1, "12 total references"),
    ],
)
def test_mixed_reference_count_checked_before_read(test_client, mocker, model_class, images, videos, audios, error):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = model_class
    if model_class == "WanPipeline":
        config = engine.get_diffusion_od_config()
        config.supports_mixed_reference_inputs = True
        mocker.patch.object(engine, "get_diffusion_od_config", return_value=config)
    read = mocker.spy(video_generation_helpers, "_read_upload_limited")
    files = (
        [("input_references", ("ref.png", b"x", "image/png"))] * images
        + [("input_references", ("clip.mp4", b"x", "video/mp4"))] * videos
        + [("input_references", ("ref.wav", b"x", "audio/wav"))] * audios
    )
    response = test_client.post("/v1/videos", data={"prompt": "p"}, files=files)
    assert response.status_code == 400
    assert error in response.json()["detail"]
    read.assert_not_called()
    assert engine.captured_prompt is None


@pytest.mark.parametrize(("kind", "limit"), [("image", 51), ("video", 10)])
def test_magi2_counts_visual_urls_before_decode(test_client, mocker, kind, limit):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "Magi2VideoPipeline"
    decode = mocker.spy(video_generation_helpers, "decode_input_reference")
    mime = "image/png" if kind == "image" else "video/mp4"
    urls = [{f"{kind}_url": f"data:{mime};base64,eA=="}] * (limit + 1)
    response = test_client.post("/v1/videos", data={"prompt": "p", f"{kind}_reference": json.dumps(urls)})
    assert response.status_code == 400
    assert f"{limit} {kind} files" in response.json()["detail"]
    decode.assert_not_called()
    assert engine.captured_prompt is None


@pytest.mark.parametrize("field", [None, "input_reference", "input_references"])
def test_magi2_counts_audio_urls_with_uploads_before_decode(test_client, mocker, field):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "Magi2VideoPipeline"
    read = mocker.spy(video_generation_helpers, "_read_upload_limited")
    decode = mocker.spy(video_generation_helpers, "decode_audio_url")
    uploads = 10 if field == "input_references" else 0
    files = [("input_references", ("ref.wav", b"x", "audio/wav"))] * uploads
    if field == "input_reference":
        files.append(("input_reference", ("ref.png", _make_test_image_bytes(), "image/png")))
    urls = [{"audio_url": "data:audio/wav;base64,eA=="}] * (11 - uploads)
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "p", "audio_reference": json.dumps(urls)},
        files=files,
    )
    assert response.status_code == 400
    assert "10 audio files" in response.json()["detail"]
    read.assert_not_called()
    decode.assert_not_called()
    assert engine.captured_prompt is None


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
@pytest.mark.parametrize(
    "fields",
    [
        {"fps": "24"},
        {"fps": "25", "extra_params": '{"fps":12.5}'},
        {"size": "1280x720", "extra_params": '{"resolution":"540p"}'},
        {"size": "896x512", "width": "512"},
        {"size": "1280x720", "aspect_ratio": "1:1"},
        {"width": "896"},
        {"aspect_ratio": "16:9", "extra_params": '{"aspect_ratio":"9:16"}'},
        {"fps": "12.5", "seconds": "10", "num_frames": "250"},
    ],
)
def test_magi2_rejects_invalid_or_conflicting_video_fields(test_client, endpoint, fields):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "Magi2VideoPipeline"
    response = test_client.post(endpoint, data={"prompt": "A forest", **fields})
    assert response.status_code == 400, response.text
    assert engine.captured_prompt is None


def test_magi2_stage_only_keeps_reference_size():
    engine = FakeAsyncOmni()
    engine.model_class_name = None
    engine.stage_configs[0].model_arch = "Magi2VideoPipeline"
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="local-model", stage_configs=engine.stage_configs)
    try:
        request = VideoGenerationRequest(prompt="A forest", extra_params={"resolution": "540p"})
        original = Image.new("RGB", (48, 32))
        asyncio.run(handler._run_and_extract(request, "staged", reference_image=ReferenceImage(original)))
        assert engine.captured_prompt is not None
        image = engine.captured_prompt["multi_modal_data"]["image"]
        assert image.size == (48, 32)
        assert engine.captured_sampling_params_list is not None
        sampling = engine.captured_sampling_params_list[0]
        assert (sampling.width, sampling.height) == (896, 512)
    finally:
        handler.shutdown()


def test_magi2_nested_video_fields():
    engine = FakeAsyncOmni()
    engine.model_class_name = "Magi2VideoPipeline"
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="MAGI-2")
    nested = VideoParams(width=832, height=624, fps=12.5)
    try:
        request = VideoGenerationRequest(prompt="A forest", video_params=nested)
        asyncio.run(handler._run_and_extract(request, "nested"))
        assert engine.captured_sampling_params_list is not None
        params = engine.captured_sampling_params_list[0]
        assert (params.width, params.height, params.fps, params.num_frames) == (832, 624, 12.5, 125)
        single = VideoGenerationRequest(
            prompt="A forest", fps=12.5, num_frames=1, extra_params={"duration": None, "seconds": None}
        )
        asyncio.run(handler._run_and_extract(single, "single"))
        assert engine.captured_sampling_params_list is not None
        assert engine.captured_sampling_params_list[0].extra_args["duration"] == 0.08
        conflict = VideoGenerationRequest(prompt="A forest", fps=25, video_params=nested)
        with pytest.raises(HTTPException, match="Conflicting video fps"):
            handler.resolve_video_params(conflict)
    finally:
        handler.shutdown()


@pytest.mark.parametrize(
    "fields,frames",
    [
        ({"num_frames": 97}, 97),
        ({"seconds": "4", "num_frames": 97}, 97),
        ({"extra_params": {"duration": 4}}, 97),
        ({"extra_params": {"duration": 1}, "generate_sound": False}, 25),
        ({"generate_sound": False}, 121),
    ],
)
def test_hy_nomas_model_parameters_reach_model_validation(fields, frames):
    from vllm_omni.diffusion.models.hy_nomas.processing_hy_nomas import normalize_request

    engine = FakeAsyncOmni()
    engine.model_class_name = "HyNomasModularPipeline"
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="tencent/Hy-Nomas-Diffusers")
    asyncio.run(handler._run_and_extract(VideoGenerationRequest(prompt="A forest", **fields), "hy-standard"))
    assert engine.captured_sampling_params_list is not None
    sampling = engine.captured_sampling_params_list[0]
    assert sampling.num_frames == frames
    assert normalize_request(engine.captured_prompt, sampling).num_frames == frames


def test_hy_nomas_rejects_conflicting_frame_count_and_model_duration():
    from vllm_omni.diffusion.models.hy_nomas.processing_hy_nomas import normalize_request
    from vllm_omni.errors import OmniClientError

    engine = FakeAsyncOmni()
    engine.model_class_name = "HyNomasModularPipeline"
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="tencent/Hy-Nomas-Diffusers")
    request = VideoGenerationRequest(prompt="A forest", num_frames=121, extra_params={"duration": 4})
    asyncio.run(handler._run_and_extract(request, "hy-conflicting-duration"))
    assert engine.captured_sampling_params_list is not None
    with pytest.raises(OmniClientError, match="conflicts with duration"):
        normalize_request(engine.captured_prompt, engine.captured_sampling_params_list[0])


@pytest.mark.parametrize(
    "model_name",
    [
        "kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers",
        "kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers",
        "kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers",
    ],
)
def test_kandinsky6_serving_defers_checkpoint_defaults_and_preserves_explicit_values(model_name):
    """The model resolves omitted settings from its checkpoint; explicit values survive serving."""
    engine = FakeAsyncOmni()
    engine.model_class_name = "Kandinsky6TI2VAPipeline"
    handler = OmniOpenAIServingVideo.for_diffusion(
        diffusion_engine=engine,
        model_name=model_name,
    )

    asyncio.run(handler._run_and_extract(VideoGenerationRequest(prompt="A dog runs on a beach"), "defaults"))
    assert engine.captured_sampling_params_list is not None
    sampling = engine.captured_sampling_params_list[0]
    assert (sampling.width, sampling.height) == (None, None)
    # The generic image-model sentinel is resolved to the checkpoint's video
    # length by Kandinsky6TI2VAPipeline._resolve_generation_settings().
    assert sampling.num_frames == 1
    assert sampling.num_inference_steps is None
    assert sampling.fps == 24.0

    asyncio.run(
        handler._run_and_extract(
            VideoGenerationRequest(
                prompt="A dog runs on a beach", width=512, height=320, num_frames=25, num_inference_steps=10
            ),
            "explicit",
        )
    )
    assert engine.captured_sampling_params_list is not None
    sampling = engine.captured_sampling_params_list[-1]
    assert (sampling.width, sampling.height) == (512, 320)
    assert sampling.num_frames == 25
    assert sampling.num_inference_steps == 10


def test_i2v_video_generation_with_image_reference_form(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A fox running through snow.",
            "image_reference": json.dumps({"image_url": _make_test_image_data_url((40, 24))}),
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    engine = test_client.app.state.openai_serving_video._engine_client
    prompt = engine.captured_prompt
    input_image = prompt["multi_modal_data"]["image"]
    assert isinstance(input_image, Image.Image)
    assert input_image.size == (40, 24)


def test_i2v_video_generation_rejects_oversized_image_url(test_client, monkeypatch):
    async_client = httpx.AsyncClient

    def _client_factory(*args, **kwargs):
        return async_client(
            *args,
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    headers={"content-length": "5"},
                    content=b"12345",
                )
            ),
            **kwargs,
        )

    monkeypatch.setattr(video_api_utils, "MAX_IMAGE_INPUT_BYTES", 4)
    monkeypatch.setattr(video_api_utils.httpx, "AsyncClient", _client_factory)

    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "reject oversized reference",
            "image_reference": json.dumps({"image_url": "https://93.184.216.34/large.png"}),
        },
    )

    assert response.status_code == 400
    assert "exceeds" in response.json()["detail"]


def test_i2v_video_generation_follows_allowed_image_redirect(test_client, mocker: MockerFixture, monkeypatch):
    requested_paths = []
    async_client = httpx.AsyncClient

    def _handler(request):
        requested_paths.append(request.url.path)
        if request.url.path == "/redirect.png":
            return httpx.Response(302, headers={"location": "/image.png"})
        return httpx.Response(200, content=_make_test_image_bytes((40, 24)))

    def _client_factory(*args, **kwargs):
        return async_client(*args, transport=httpx.MockTransport(_handler), **kwargs)

    monkeypatch.setattr(envs, "VLLM_MEDIA_URL_ALLOW_REDIRECTS", True)
    monkeypatch.setattr(video_api_utils.httpx, "AsyncClient", _client_factory)
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )

    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A fox running through snow.",
            "image_reference": json.dumps({"image_url": "https://93.184.216.34/redirect.png"}),
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    assert requested_paths == ["/redirect.png", "/image.png"]

    engine = test_client.app.state.openai_serving_video._engine_client
    input_image = engine.captured_prompt["multi_modal_data"]["image"]
    assert isinstance(input_image, Image.Image)
    assert input_image.size == (40, 24)


def test_v2v_video_generation_form(test_client, mocker: MockerFixture):
    video_bytes = _make_test_video_bytes((32, 24), num_frames=3)

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "Continue this motion."},
        files={"input_reference": ("input.mp4", video_bytes, "video/mp4")},
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    engine = test_client.app.state.openai_serving_video._engine_client
    prompt = engine.captured_prompt
    assert "multi_modal_data" in prompt
    assert "video" in prompt["multi_modal_data"]
    input_video = prompt["multi_modal_data"]["video"]
    assert len(input_video) == 3
    assert all(isinstance(frame, Image.Image) for frame in input_video)
    assert input_video[0].size == (32, 24)


def test_r9_typed_video_reference_form(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "Continue this motion.",
            "video_reference": json.dumps({"video_url": _make_test_video_data_url((32, 24), 2)}),
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    engine = test_client.app.state.openai_serving_video._engine_client
    input_video = engine.captured_prompt["multi_modal_data"]["video"]
    assert len(input_video) == 1
    assert all(isinstance(item, str) for item in input_video)
    assert engine.captured_reference_video_bytes is not None
    assert len(engine.captured_reference_video_bytes) == 1
    assert b"ftyp" in engine.captured_reference_video_bytes[0][:32]


def test_r5_mixed_image_video_audio_references_and_fanout(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "Use both references.",
            "image_reference": json.dumps(
                [
                    {"image_url": _make_test_image_data_url((40, 24))},
                    {"image_url": _make_test_image_data_url((40, 24))},
                ]
            ),
            "video_reference": json.dumps(
                {"video_url": _make_test_video_data_url((32, 24), 2)},
            ),
            "audio_reference": json.dumps(
                [{"audio_url": "data:audio/mp3;base64,ZmFrZQ=="}],
            ),
            "extra_params": json.dumps({"task": "ref2va", "frame_indices": [0, -1], "start_time_seconds": 1.5}),
            "num_outputs_per_prompt": "2",
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    engine = test_client.app.state.openai_serving_video._engine_client
    multi_modal_data = engine.captured_prompt["multi_modal_data"]
    assert len(multi_modal_data["image"]) == 2
    assert len(multi_modal_data["video"]) == 1
    assert all(isinstance(item, str) for item in multi_modal_data["video"])
    assert engine.captured_reference_video_bytes is not None
    assert len(engine.captured_reference_video_bytes) == 1
    assert b"ftyp" in engine.captured_reference_video_bytes[0][:32]
    assert isinstance(multi_modal_data["audio"], str)
    assert engine.captured_sampling_params_list[0].num_outputs_per_prompt == 2


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
def test_multi_video_generation_preserves_uploaded_files_until_generation(
    endpoint,
    test_client,
    mocker: MockerFixture,
):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"
    response = test_client.post(
        endpoint,
        data={
            "prompt": "Composite the subject from the first video into the second.",
            "extra_params": json.dumps({"task": "ref2va", "duration": 15.0}),
        },
        files=[
            ("input_references", ("subject.png", _make_test_image_bytes((40, 24)), "image/png")),
            ("input_references", ("subject.mp4", b"subject-video", "video/mp4")),
            ("input_references", ("background.mov", b"background-video", "video/quicktime")),
            ("input_references", ("voice.wav", b"reference-audio", "audio/wav")),
        ],
    )

    assert response.status_code == 200
    if endpoint.endswith("/sync"):
        assert response.content == b"fake-video"
    else:
        video_id = response.json()["id"]
        _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    engine = test_client.app.state.openai_serving_video._engine_client
    input_videos = engine.captured_prompt["multi_modal_data"]["video"]
    assert engine.captured_reference_video_bytes == [b"subject-video", b"background-video"]
    assert len(input_videos) == 2
    assert all(not Path(path).exists() for path in input_videos)
    assert isinstance(engine.captured_prompt["multi_modal_data"]["image"], Image.Image)
    assert isinstance(engine.captured_prompt["multi_modal_data"]["audio"], str)
    assert engine.captured_sampling_params_list[0].extra_args["task"] == "ref2va"
    assert engine.captured_sampling_params_list[0].extra_args["duration"] == 15.0


def _h3_reference_png(red: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(red, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


def _prepare_captured_h3_references(monkeypatch, engine):
    import torch

    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing

    multi_modal_data = engine.captured_prompt["multi_modal_data"]
    video_bytes = dict(zip(multi_modal_data.get("video") or [], engine.captured_reference_video_bytes or []))
    monkeypatch.setattr(
        encoder_processing,
        "prepare_reference_videos",
        lambda videos, **kwargs: [
            {"original_path": path, "prepared_path": path, "input_has_audio": False, "duration_seconds": 5.0}
            for path in videos
        ],
    )
    monkeypatch.setattr(
        encoder_processing,
        "load_video_frames",
        lambda path: np.full((4, 8, 8, 3), video_bytes[path][-1], dtype=np.uint8),
    )
    monkeypatch.setattr(
        encoder_processing,
        "sample_reference_video_frames",
        lambda path, decoded_frames: {"block_timestamps": [0.0], "frames": [decoded_frames[0]]},
    )
    monkeypatch.setattr(encoder_processing, "validate_reference_audio_files", lambda value: None)
    monkeypatch.setattr(
        encoder_processing,
        "_load_audios",
        lambda value: [
            (torch.full((3 * 16_000,), 0.5), 16_000) for _ in ([value] if isinstance(value, str) else value)
        ],
    )
    sampling = OmniDiffusionSamplingParams(height=64, width=64, fps=24, num_frames=107, extra_args={"task": "ref2va"})
    return encoder_processing.prepare_encoder_inputs(
        {"prompt": "p", "multi_modal_data": multi_modal_data}, sampling, task="ref2va"
    )


@pytest.mark.parametrize(
    ("uploads", "labels"),
    [
        (["image-1", "video-1"], [("image", 1), ("video", 1)]),
        (["video-1", "image-1"], [("video", 1), ("image", 1)]),
        (["image-1", "video-1", "image-2", "video-2"], [("image", 1), ("video", 1), ("image", 2), ("video", 2)]),
        (["video-1", "image-1", "video-2", "image-2"], [("video", 1), ("image", 1), ("video", 2), ("image", 2)]),
        (["audio-1", "image-1", "video-1"], [("audio", 1), ("image", 1), ("video", 1)]),
    ],
)
def test_h3_multipart_references_pack_in_upload_order(test_client, mocker: MockerFixture, monkeypatch, uploads, labels):
    mocker.patch("vllm_omni.entrypoints.openai.serving_video._encode_video_bytes", return_value=b"fake-video")
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    files = {
        "image-1": ("one.png", _h3_reference_png(10), "image/png"),
        "image-2": ("two.png", _h3_reference_png(20), "image/png"),
        "video-1": ("one.mp4", b"video-1", "video/mp4"),
        "video-2": ("two.mp4", b"video-2", "video/mp4"),
        "audio-1": ("voice.wav", b"audio-1", "audio/wav"),
    }
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "Use the references.", "extra_params": json.dumps({"task": "ref2va"})},
        files=[("input_references", files[name]) for name in uploads],
    )

    assert response.status_code == 200
    assert engine.captured_prompt["multi_modal_data"]["reference_order"] == [name[:-2] for name in uploads]
    prepared = _prepare_captured_h3_references(monkeypatch, engine)
    assert prepared.condition_labels == labels
    assert [frames[0, 0, 0, 0] for frames, _ in prepared.qwen_videos] == [
        ord(name[-1]) for name in uploads if name.startswith("video")
    ]
    assert [image.getpixel((0, 0))[0] for image in prepared.images] == [
        10 * int(name[-1]) for name in uploads if name.startswith("image")
    ]


@pytest.mark.parametrize(
    ("uploads", "labels"),
    [
        (["image-1", "video-1"], [("image", 1), ("video", 1), ("audio", 1)]),
        (["video-1", "image-1"], [("video", 1), ("image", 1), ("audio", 1)]),
        (["audio-1", "image-1", "video-1"], [("audio", 1), ("image", 1), ("video", 1), ("audio", 2)]),
    ],
)
def test_h3_multipart_references_place_audio_reference_last(
    test_client, mocker: MockerFixture, monkeypatch, uploads, labels
):
    mocker.patch("vllm_omni.entrypoints.openai.serving_video._encode_video_bytes", return_value=b"fake-video")
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    files = {
        "image-1": ("one.png", _h3_reference_png(10), "image/png"),
        "video-1": ("one.mp4", b"video-1", "video/mp4"),
        "audio-1": ("voice.wav", b"audio-1", "audio/wav"),
    }
    response = test_client.post(
        "/v1/videos/sync",
        data={
            "prompt": "Use the references.",
            "audio_reference": json.dumps([{"audio_url": "data:audio/mp3;base64,ZmFrZQ=="}]),
            "extra_params": json.dumps({"task": "ref2va"}),
        },
        files=[("input_references", files[name]) for name in uploads],
    )

    assert response.status_code == 200
    multi_modal_data = engine.captured_prompt["multi_modal_data"]
    assert multi_modal_data["reference_order"] == [name[:-2] for name in uploads] + ["audio"]
    assert _prepare_captured_h3_references(monkeypatch, engine).condition_labels == labels


def test_h3_typed_references_pack_images_videos_then_audio(test_client, mocker: MockerFixture, monkeypatch):
    mocker.patch("vllm_omni.entrypoints.openai.serving_video._encode_video_bytes", return_value=b"fake-video")
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    images = [
        {"image_url": "data:image/png;base64," + base64.b64encode(_h3_reference_png(red)).decode()} for red in (10, 20)
    ]
    response = test_client.post(
        "/v1/videos/sync",
        data={
            "prompt": "Use the references.",
            "image_reference": json.dumps(images),
            "video_reference": json.dumps({"video_url": _make_test_video_data_url((32, 24), 2)}),
            "audio_reference": json.dumps([{"audio_url": "data:audio/mp3;base64,ZmFrZQ=="}]),
            "extra_params": json.dumps({"task": "ref2va"}),
        },
    )

    assert response.status_code == 200
    assert "reference_order" not in engine.captured_prompt["multi_modal_data"]
    prepared = _prepare_captured_h3_references(monkeypatch, engine)
    assert prepared.condition_labels == [("image", 1), ("image", 2), ("video", 1), ("audio", 1)]
    assert [image.getpixel((0, 0))[0] for image in prepared.images] == [10, 20]


def test_mixed_reference_capability_uses_model_metadata_when_config_defaults_false(test_client):
    handler = test_client.app.state.openai_serving_video
    handler._engine_client.model_class_name = None
    handler._engine_client.stage_configs = [
        SimpleNamespace(engine_args={"model_class_name": "MiniMaxH3TextEncoder"}),
        SimpleNamespace(engine_args={"model_class_name": "MiniMaxH3Pipeline"}),
    ]
    handler._stage_configs = handler._engine_client.stage_configs

    assert handler.supports_mixed_reference_inputs


@pytest.mark.parametrize(
    ("stage_factory", "engine_args_factory"),
    [(UserDict, SimpleNamespace), (SimpleNamespace, UserDict)],
)
def test_video_capabilities_follow_late_stage_configuration(stage_factory, engine_args_factory):
    config = SimpleNamespace(model_class_name="WanPipeline", supports_mixed_reference_inputs=False)
    stages = [
        stage_factory(
            model_arch="MiniMaxH3TextEncoder",
            engine_args=engine_args_factory(model_class_name="MiniMaxH3ModularPipeline"),
        ),
        stage_factory(model_arch="Cosmos3OmniPipeline"),
    ]
    handler = OmniOpenAIServingVideo.for_diffusion(SimpleNamespace(od_config=config), model_name="test-model")
    try:
        assert not handler.supports_mixed_reference_inputs
        assert not handler.is_minimax_h3
        assert handler.supported_control_upload_types == frozenset()

        handler.set_stage_configs_if_missing(stages)

        assert handler.supports_mixed_reference_inputs
        assert handler.is_minimax_h3
        assert handler.supported_control_upload_types == frozenset(
            {"canny", "depth", "hed", "mlsd", "pose", "inpaint", "edge", "blur", "seg", "wsm"}
        )

        stages.clear()

        assert not handler.supports_mixed_reference_inputs
        assert not handler.is_minimax_h3
        assert handler.supported_control_upload_types == frozenset()
    finally:
        handler.shutdown()


@pytest.mark.parametrize("has_config", [False, True])
def test_video_capabilities_preserve_missing_config_fallback(has_config):
    handler = OmniOpenAIServingVideo.for_diffusion(
        SimpleNamespace(od_config=SimpleNamespace() if has_config else None),
        model_name="test-model",
        stage_configs=[{"model_arch": "MiniMaxH3Pipeline"}],
    )
    try:
        assert handler.supports_mixed_reference_inputs is has_config
        assert handler.is_minimax_h3
        assert handler.supported_control_upload_types == frozenset({"canny", "depth", "hed", "mlsd", "pose", "inpaint"})
    finally:
        handler.shutdown()


@pytest.mark.parametrize("capability", [False, True])
def test_mixed_reference_capability_preserves_explicit_config_opt_in(capability):
    handler = OmniOpenAIServingVideo.for_diffusion(
        SimpleNamespace(
            od_config=SimpleNamespace(model_class_name="WanPipeline", supports_mixed_reference_inputs=capability)
        ),
        model_name="test-model",
    )
    try:
        assert handler.supports_mixed_reference_inputs is capability
        assert not handler.is_minimax_h3
        assert handler.supported_control_upload_types == frozenset()
    finally:
        handler.shutdown()


def test_typed_stage_drives_video_capability_checks():
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata

    minimax_stage = StageConfigFactory.create_typed_default_diffusion(
        "minimax-h3",
        {"model_class_name": "MiniMaxH3Pipeline"},
    ).stage_configs[0]
    minimax_handler = OmniOpenAIServingVideo.for_diffusion(
        SimpleNamespace(od_config=SimpleNamespace(model_class_name=None)),
        model_name="minimax-h3",
        stage_configs=[minimax_stage],
    )
    assert minimax_handler.supports_mixed_reference_inputs
    assert minimax_handler.supports_latent_mask_editing
    assert get_diffusion_model_metadata("MiniMaxH3ModularPipeline").supports_latent_mask_editing
    assert minimax_handler.supports_timeline_guides
    assert get_diffusion_model_metadata("MiniMaxH3ModularPipeline").supports_timeline_guides

    cosmos_stage = StageConfigFactory.create_typed_default_diffusion(
        "cosmos3",
        {"model_class_name": "Cosmos3OmniDiffusersPipeline"},
    ).stage_configs[0]
    cosmos_handler = OmniOpenAIServingVideo.for_diffusion(
        SimpleNamespace(od_config=SimpleNamespace(model_class_name=None)),
        model_name="cosmos3",
        stage_configs=[cosmos_stage],
    )
    assert cosmos_handler.supported_control_upload_types == frozenset({"edge", "blur", "depth", "seg", "wsm"})
    assert not cosmos_handler.supports_latent_mask_editing
    assert not cosmos_handler.supports_timeline_guides


@pytest.mark.parametrize("model_class", ["MiniMaxH3Pipeline", "Magi2VideoPipeline"])
@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
def test_latent_edit_uploads_reach_generation_and_are_cleaned(
    model_class, endpoint, test_client, mocker: MockerFixture
):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = model_class
    video_mask: object = [[[0.0, 1.0], [0.5, 1.0]]]
    audio_mask = [0.0, 0.25, 1.0]
    data = {"prompt": "Replace only the masked regions."}
    if model_class == "Magi2VideoPipeline":
        video_mask = {"noise": video_mask, "alpha": [[0, 1], [1, 0]]}
        data["extra_params"] = '{"edit_region":[384,64,416,560],"edit_feather_px":4}'

    response = test_client.post(
        endpoint,
        data=data,
        files=[
            ("source_video", ("source.mov", b"source-video", "video/quicktime")),
            ("source_audio", ("source.mp3", b"source-audio", "audio/mpeg")),
            ("video_noise_mask", _mask_file(video_mask)),
            ("audio_noise_mask", _mask_file(audio_mask)),
        ],
    )

    assert response.status_code == 200
    if not endpoint.endswith("/sync"):
        _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)

    multi_modal_data = engine.captured_prompt["multi_modal_data"]
    assert engine.captured_latent_edit_source_bytes == {
        "source_video": b"source-video",
        "source_audio": b"source-audio",
    }
    assert multi_modal_data["video_noise_mask"] == video_mask
    assert multi_modal_data["audio_noise_mask"] == audio_mask
    if model_class == "Magi2VideoPipeline":
        extra = engine.captured_sampling_params_list[0].extra_args
        assert extra["edit_region"] == [384, 64, 416, 560] and extra["edit_feather_px"] == 4
    _wait_until(
        lambda: (
            not Path(multi_modal_data["source_video"]).exists() and not Path(multi_modal_data["source_audio"]).exists()
        )
    )
    assert not Path(multi_modal_data["source_video"]).exists()
    assert not Path(multi_modal_data["source_audio"]).exists()


@pytest.mark.parametrize("path", ["/v1/videos", "/v1/videos/sync"])
@pytest.mark.parametrize(
    "fields, output", [({}, "2560x1440"), ({"seconds": "15", "output_size": "3840x2160"}, "3840x2160")]
)
def test_ic_output_size_keeps_the_source_canvas(test_client, mocker, path, fields, output):
    mocker.patch("vllm_omni.entrypoints.openai.serving_video._encode_video_bytes", return_value=b"fake-video")
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "RegenerateH3Pipeline"
    response = test_client.post(
        path,
        data={"prompt": "fox", "size": "1344x768", **fields},
        files={"source_video": ("source.mp4", b"draft", "video/mp4")},
    )
    assert response.status_code == 200
    if path == "/v1/videos":
        assert response.json()["size"] == output
        _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
    params = engine.captured_sampling_params_list[0]
    assert engine.captured_latent_edit_source_bytes == {"source_video": b"draft"}
    assert (params.width, params.height, params.fps) == (1344, 768, 24)
    assert params.extra_args["output_size"] == output
    if "seconds" in fields:
        assert params.extra_args["duration"] == 15


@pytest.mark.parametrize("fields", [{"output_size": "1000x1000"}, {"extra_params": '{"latent_upscale":2}'}])
def test_ic_rejects_invalid_delivery_size(test_client, fields):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "RegenerateH3Pipeline"
    response = test_client.post("/v1/videos", data={"prompt": "fox", **fields})
    assert response.status_code == 400
    assert "output_size" in response.json()["detail"]


def test_h3_regenerate_forwards_a_maskless_draft(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "A red fox in fresh snow.", "extra_params": json.dumps({"regenerate": True})},
        files=[("source_video", ("draft.mp4", b"draft-video", "video/mp4"))],
    )

    assert response.status_code == 200
    multi_modal_data = engine.captured_prompt["multi_modal_data"]
    assert engine.captured_latent_edit_source_bytes == {"source_video": b"draft-video"}
    assert "video_noise_mask" not in multi_modal_data and "audio_noise_mask" not in multi_modal_data
    # A 2K regenerate is never continued, so its job is not tagged for the latent cache.
    assert "latent_cache_key" not in engine.captured_sampling_params_list[0].extra_args


@pytest.mark.parametrize(
    ("model_class_name", "extra_params", "expected"),
    [
        ("MiniMaxH3Pipeline", None, True),
        ("MiniMaxH3Pipeline", {"preencode_mp4": False}, False),
        (None, None, None),
    ],
)
def test_complete_mp4_requests_preencode_by_model_default(
    test_client, mocker: MockerFixture, model_class_name, extra_params, expected
):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    engine = test_client.app.state.openai_serving_video._engine_client
    if model_class_name is not None:
        engine.model_class_name = model_class_name
    data = {"prompt": "A red fox in fresh snow."}
    if extra_params is not None:
        data["extra_params"] = json.dumps(extra_params)

    response = test_client.post("/v1/videos/sync", data=data)

    assert response.status_code == 200
    assert engine.captured_sampling_params_list[0].extra_args.get("preencode_mp4") is expected


def test_latent_edit_fields_are_rejected_for_models_without_capability(test_client):
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "edit"},
        files=[
            ("source_video", ("source.mp4", b"video", "video/mp4")),
            ("video_noise_mask", _mask_file("1")),
        ],
    )

    assert response.status_code == 400
    assert "not supported" in response.json()["detail"].lower()


@pytest.mark.parametrize(
    ("files", "message"),
    [
        (
            [("source_video", ("source.mp4", b"video", "video/mp4"))],
            "at least one",
        ),
        (
            [
                ("source_audio", ("source.wav", b"audio", "audio/wav")),
                ("video_noise_mask", _mask_file("0")),
            ],
            "source_audio requires an audio_noise_mask",
        ),
    ],
)
def test_h3_latent_edit_cross_field_validation(test_client, files, message):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"

    response = test_client.post("/v1/videos/sync", data={"prompt": "edit"}, files=files)

    assert response.status_code == 400
    assert message in response.json()["detail"]


@pytest.mark.parametrize(
    ("field_name", "filename", "content_type", "message"),
    [
        ("source_video", "source.webm", "video/webm", "MP4 or MOV"),
        ("source_audio", "source.flac", "audio/flac", "WAV or MP3"),
    ],
)
def test_h3_latent_edit_rejects_unsupported_source_formats(
    test_client,
    field_name,
    filename,
    content_type,
    message,
):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"
    mask_name = "video_noise_mask" if field_name == "source_video" else "audio_noise_mask"

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "edit"},
        files=[
            (field_name, (filename, b"source", content_type)),
            (mask_name, _mask_file("0")),
        ],
    )

    assert response.status_code == 400
    assert message in response.json()["detail"]


@pytest.mark.parametrize(
    ("mask", "message"),
    [
        ("[not-json", "Invalid JSON"),
        ("[" * 2000 + "0" + "]" * 2000, "nested too deeply"),
        ("[" * 65 + "0" + "]" * 65, "nested too deeply"),
    ],
)
def test_h3_latent_edit_rejects_malformed_mask_json(test_client, mask, message):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "edit"},
        files=[
            ("source_video", ("source.mp4", b"video", "video/mp4")),
            ("video_noise_mask", _mask_file(mask)),
        ],
    )

    assert response.status_code == 400
    assert message in response.json()["detail"]


def test_h3_latent_edit_rejects_mask_text_form_fields(test_client):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "edit", "video_noise_mask": "0"},
    )

    assert response.status_code == 422


def _guide_files():
    return [
        ("guide_files", ("first.png", _make_test_image_bytes(), "image/png")),
        ("guide_files", ("tail.mp4", b"guide-video", "video/mp4")),
        ("guide_files", ("tone.flac", b"guide-audio", "audio/flac")),
    ]


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
def test_h3_timeline_guides_reach_generation_and_are_cleaned(endpoint, test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    captured_bytes = {}
    generate = engine.generate

    async def capture_guides(prompt, request_id, sampling_params_list):
        for index, guide in enumerate(prompt["multi_modal_data"]["timeline_guides"]):
            for kind in ("video", "audio"):
                if kind in guide:
                    captured_bytes[(index, kind)] = Path(guide[kind]).read_bytes()
        async for output in generate(prompt, request_id, sampling_params_list):
            yield output

    engine.generate = capture_guides
    manifest = [
        {"frame_index": 0, "image": {"upload_index": 0}},
        {"frame_index": -22, "video": {"upload_index": 1}},
        {"frame_index": 36, "image": {"upload_index": 0}, "audio": {"upload_index": 2}},
    ]

    response = test_client.post(
        endpoint,
        data={"prompt": "Follow the guides.", "timeline_guides": json.dumps(manifest)},
        files=_guide_files(),
    )

    assert response.status_code == 200, response.text
    if not endpoint.endswith("/sync"):
        _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
    guides = engine.captured_prompt["multi_modal_data"]["timeline_guides"]
    assert [guide["frame_index"] for guide in guides] == [0, -22, 36]
    assert isinstance(guides[0]["image"], Image.Image) and guides[0]["image"] is guides[2]["image"]
    assert captured_bytes == {(1, "video"): b"guide-video", (2, "audio"): b"guide-audio"}
    assert "timeline_guides" not in engine.captured_sampling_params_list[0].extra_args
    paths = [Path(guides[1]["video"]), Path(guides[2]["audio"])]
    _wait_until(lambda: not any(path.exists() for path in paths))


def test_timeline_guides_are_rejected_for_models_without_capability(test_client):
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "guide", "timeline_guides": json.dumps([{"frame_index": 0, "image": {"upload_index": 0}}])},
        files=_guide_files()[:1],
    )

    assert response.status_code == 400
    assert "not supported" in response.json()["detail"].lower()


@pytest.mark.parametrize(
    ("manifest", "files", "message"),
    [
        (None, [0], "requires a timeline_guides manifest"),
        ("not json", [0], "Invalid timeline_guides"),
        ("[]", [], "must not be empty"),
        ([{"frame_index": "0", "image": {"upload_index": 0}}], [0], "Invalid timeline_guides at 0.frame_index"),
        ([{"frame_index": 0, "image": {"upload_index": 0}, "path": "/etc/passwd"}], [0], "Invalid timeline_guides"),
        ([{"frame_index": 0}], [], "at least one of image, video, or audio"),
        (
            [{"frame_index": 0, "image": {"upload_index": 0}, "video": {"upload_index": 1}}],
            [0, 1],
            "both image and video",
        ),
        ([{"frame_index": 0, "image": {"upload_index": 1}}], [0], "only 1 were uploaded"),
        ([{"frame_index": 0, "image": {"upload_index": 0}}], [0, 1], "are not referenced"),
        (
            [{"frame_index": 0, "image": {"upload_index": 0}}, {"frame_index": 1, "audio": {"upload_index": 0}}],
            [0],
            "both image and audio",
        ),
        ([{"frame_index": 0, "video": {"upload_index": 0}}], [2], "must be an MP4 or MOV file"),
        ([{"frame_index": 0, "audio": {"upload_index": 0}}], [1], "must be a WAV, MP3, or FLAC file"),
        ([{"frame_index": index, "audio": {"upload_index": 0}} for index in range(9)], [2], "at most 8 entries"),
    ],
)
def test_h3_timeline_guide_manifest_validation(test_client, manifest, files, message):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"
    uploads = _guide_files()
    data = {"prompt": "guide"}
    if manifest is not None:
        data["timeline_guides"] = manifest if isinstance(manifest, str) else json.dumps(manifest)

    response = test_client.post("/v1/videos/sync", data=data, files=[uploads[index] for index in files] or None)

    assert response.status_code == 400
    assert message in response.json()["detail"]


def test_h3_timeline_guide_persistence_failure_cleans_prior_uploads(test_client, monkeypatch):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"
    persisted: list[str] = []
    original = video_generation_helpers._persist_uploaded_reference

    async def persist_then_fail(upload, **kwargs):
        if persisted:
            raise HTTPException(status_code=400, detail="second upload rejected")
        path = await original(upload, **kwargs)
        persisted.append(path)
        return path

    monkeypatch.setattr(video_generation_helpers, "_persist_uploaded_reference", persist_then_fail)
    manifest = [{"frame_index": 0, "video": {"upload_index": 0}, "audio": {"upload_index": 1}}]

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "guide", "timeline_guides": json.dumps(manifest)},
        files=_guide_files()[1:],
    )

    assert response.status_code == 400
    assert persisted and not Path(persisted[0]).exists()


@pytest.mark.parametrize("failure", ["registration_error", "cancelled_before_start"])
def test_create_video_cleans_timeline_guides_when_job_never_starts(test_client, monkeypatch, failure):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"
    persisted: list[str] = []
    original_persist = video_generation_helpers._persist_uploaded_reference

    async def recording_persist(upload, **kwargs):
        path = await original_persist(upload, **kwargs)
        persisted.append(path)
        return path

    monkeypatch.setattr(video_generation_helpers, "_persist_uploaded_reference", recording_persist)
    original_upsert = stores.JOB_TASKS.upsert

    async def failing_upsert(video_id, task):
        if failure == "registration_error":
            raise RuntimeError("task registry unavailable")
        # The job coroutine never starts, so its own finally block cannot clean up.
        task.cancel()
        await original_upsert(video_id, task)

    monkeypatch.setattr(stores.JOB_TASKS, "upsert", failing_upsert)
    manifest = [{"frame_index": 0, "video": {"upload_index": 0}, "audio": {"upload_index": 1}}]
    request_kwargs = {
        "data": {"prompt": "guide", "timeline_guides": json.dumps(manifest)},
        "files": _guide_files()[1:],
    }

    if failure == "registration_error":
        with pytest.raises(RuntimeError, match="task registry unavailable"):
            test_client.post("/v1/videos", **request_kwargs)
    else:
        assert test_client.post("/v1/videos", **request_kwargs).status_code == 200

    assert len(persisted) == 2
    _wait_until(lambda: not any(Path(path).exists() for path in persisted))


def test_h3_latent_edit_masks_without_sources_are_forwarded_to_stage0(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "ordinary generation"},
        files=[
            ("video_noise_mask", _mask_file("1")),
            ("audio_noise_mask", _mask_file("[1, 1]")),
        ],
    )

    assert response.status_code == 200
    assert engine.captured_prompt["multi_modal_data"]["video_noise_mask"] == 1
    assert engine.captured_prompt["multi_modal_data"]["audio_noise_mask"] == [1, 1]


def test_h3_latent_edit_rejects_oversized_mask_json(test_client, monkeypatch):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"
    monkeypatch.setattr(video_generation_helpers, "LATENT_EDIT_MASK_FILE_MAX_BYTES", 4)

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "edit"},
        files=[
            ("source_video", ("source.mp4", b"video", "video/mp4")),
            ("video_noise_mask", _mask_file("[0.0]")),
        ],
    )

    assert response.status_code == 400
    assert "JSON exceeds" in response.json()["detail"]


def test_cancelled_latent_edit_persistence_cleans_prior_source(test_client, monkeypatch):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"
    persist = video_generation_helpers._persist_latent_edit_source
    persisted_paths: list[str] = []

    async def persist_then_cancel(upload, *, field_name):
        if field_name == "source_audio":
            raise asyncio.CancelledError
        path = await persist(upload, field_name=field_name)
        persisted_paths.append(path)
        return path

    monkeypatch.setattr(video_generation_helpers, "_persist_latent_edit_source", persist_then_cancel)

    with pytest.raises(FutureCancelledError):
        test_client.post(
            "/v1/videos/sync",
            data={"prompt": "edit"},
            files=[
                ("source_video", ("source.mp4", b"source-video", "video/mp4")),
                ("source_audio", ("source.wav", b"source-audio", "audio/wav")),
                ("video_noise_mask", _mask_file("0")),
                ("audio_noise_mask", _mask_file("0")),
            ],
        )

    assert len(persisted_paths) == 1
    assert not Path(persisted_paths[0]).exists()


@pytest.mark.parametrize("model_class_name", ["Cosmos3OmniDiffusersPipeline", "Cosmos3OmniPipeline"])
def test_control_upload_capability_is_declared_only_by_cosmos3(test_client, model_class_name):
    handler = test_client.app.state.openai_serving_video
    handler._engine_client.model_class_name = model_class_name

    assert handler.supported_control_upload_types == frozenset({"edge", "blur", "depth", "seg", "wsm"})

    handler._engine_client.model_class_name = "WanPipeline"
    assert handler.supported_control_upload_types == frozenset()


def test_decode_video_bytes_can_keep_first_frames():
    from vllm_omni.entrypoints.openai.video_api_utils import _decode_video_bytes

    frames = _decode_video_bytes(
        _make_test_video_bytes((32, 24), num_frames=6),
        source="input_reference",
        max_frames=2,
        keep="first",
    )

    assert len(frames) == 2
    assert frames.fps == pytest.approx(8.0)
    red_means = [np.asarray(frame)[:, :, 0].mean() for frame in frames]
    assert red_means[0] < red_means[1]
    assert red_means[1] < 100


def test_decode_video_bytes_can_keep_last_frames():
    from vllm_omni.entrypoints.openai.video_api_utils import _decode_video_bytes

    frames = _decode_video_bytes(
        _make_test_video_bytes((32, 24), num_frames=6),
        source="input_reference",
        max_frames=2,
        keep="last",
    )

    assert len(frames) == 2
    assert frames.fps == pytest.approx(8.0)
    red_means = [np.asarray(frame)[:, :, 0].mean() for frame in frames]
    assert red_means[0] > 100
    assert red_means[1] > red_means[0]


def test_cosmos3_reference_video_limit_uses_v2v_condition_frames():
    request = VideoGenerationRequest(
        prompt="Continue this motion.",
        num_frames=189,
        extra_params={"condition_frame_indexes_vision": [0, 2]},
    )

    spec = _reference_video_decode_spec(request, _cosmos3_stage_configs())
    assert spec.max_frames == 9
    assert spec.keep == "first"


@pytest.mark.parametrize("typed", [False, True], ids=["legacy", "typed"])
@pytest.mark.parametrize(
    ("num_frames", "extra_params", "expected"),
    [
        (189, {"condition_frame_indexes_vision": [0, 2], "condition_video_keep": "last"}, (9, "last")),
        (189, {"condition_frame_indexes_vision": [0, 2]}, (9, "first")),
        (5, {"condition_frame_indexes_vision": [0, 20]}, (5, "first")),
        (None, {"action_mode": "inverse_dynamics", "action_chunk_size": 16}, (17, "first")),
    ],
)
def test_cosmos3_reference_video_decode_policy_with_runtime_configs(typed, num_frames, extra_params, expected):
    from vllm_omni.config.config_factory import StageConfigFactory

    if typed:
        stages = list(
            StageConfigFactory.create_typed_default_diffusion(
                "cosmos3",
                {"model_class_name": "Cosmos3OmniDiffusersPipeline"},
            ).stage_configs
        )
    else:
        stages = _cosmos3_stage_configs()
    request = VideoGenerationRequest(prompt="Continue this motion.", num_frames=num_frames, extra_params=extra_params)

    spec = _reference_video_decode_spec(request, stages)

    assert (spec.max_frames, spec.keep) == expected


def test_cosmos3_reference_video_limit_preserves_action_frames():
    request = VideoGenerationRequest(
        prompt="Predict the action.",
        num_frames=17,
        extra_params={"action_mode": "inverse_dynamics", "action_chunk_size": 16},
    )

    assert _reference_video_decode_spec(request, _cosmos3_stage_configs()).max_frames == 17


def test_cosmos3_reference_video_limit_caps_condition_frames_to_output_frames():
    request = VideoGenerationRequest(
        prompt="Continue this motion.",
        num_frames=5,
        extra_params={"condition_frame_indexes_vision": [0, 20]},
    )

    assert _reference_video_decode_spec(request, _cosmos3_stage_configs()).max_frames == 5


def test_s2v_video_generation_with_audio_reference_form(test_client, mocker: MockerFixture):
    """Speech-to-video: image + audio_reference (base64 data URL) passes audio path to multi_modal_data."""
    audio_bytes = b"\xff\xfb\x90\x00" * 50
    audio_b64 = base64.b64encode(audio_bytes).decode()
    audio_ref = json.dumps({"audio_url": f"data:audio/mp3;base64,{audio_b64}"})

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A person singing",
            "audio_reference": audio_ref,
            "width": "832",
            "height": "480",
        },
        files={"input_reference": ("face.png", _make_test_image_bytes((64, 64)), "image/png")},
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    engine = test_client.app.state.openai_serving_video._engine_client
    prompt = engine.captured_prompt
    assert "multi_modal_data" in prompt
    assert "image" in prompt["multi_modal_data"]
    assert "audio" in prompt["multi_modal_data"]
    audio_path = prompt["multi_modal_data"]["audio"]
    assert isinstance(audio_path, str)
    assert audio_path.endswith(".mp3")


def test_seconds_defaults_fps_and_frames(test_client, mocker: MockerFixture):
    fps_values = []

    def _fake_encode(video, fps, audio=None, audio_sample_rate=None, **kwargs):
        fps_values.append(fps)
        return b"fake-video"

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        side_effect=_fake_encode,
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A bird flying.",
            "seconds": "3",
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    engine = test_client.app.state.openai_serving_video._engine_client
    captured = engine.captured_sampling_params_list[0]
    assert captured.num_frames == 72
    # fps omitted -> sampling params carry None (the "not provided" signal); the 24
    # default is applied only at output encoding.
    assert captured.fps is None
    assert captured.frame_rate is None
    assert fps_values == [24]


@pytest.mark.parametrize(
    ("fields", "expected_frames", "expected_fps"),
    [({}, 1, 30), ({"fps": "20"}, 40, 20), ({"num_frames": "13"}, 13, 30)],
)
def test_sim_auto_video_duration_and_encoding_fps(
    test_client, mocker: MockerFixture, fields, expected_frames, expected_fps
):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "Cosmos3NanoSimAutoPipeline"
    engine.default_sampling_params_list[0].num_frames = 201
    encoder = mocker.patch("vllm_omni.entrypoints.openai.serving_video._encode_video_bytes", return_value=b"fake-mp4")

    async def generate(prompt, request_id, sampling_params_list):
        sp = sampling_params_list[0]
        assert sp.num_frames == expected_frames
        assert sp.fps == (float(fields["fps"]) if "fps" in fields else None)
        assert sp.extra_args["duration"] == 2.0
        yield MockVideoResult([], multimodal_output={"video": [object()], "fps": expected_fps})

    mocker.patch.object(engine, "generate", side_effect=generate)
    response = test_client.post("/v1/videos/sync", data={"prompt": "Driving.", "seconds": "2", **fields})

    assert response.status_code == 200, response.text
    assert encoder.call_args.kwargs["fps"] == expected_fps


def test_model_reported_fps_wins_when_request_fps_omitted(test_client, mocker: MockerFixture):
    fps_values = []

    def _fake_encode(video, fps, audio=None, audio_sample_rate=None, **kwargs):
        del video, audio, audio_sample_rate, kwargs
        fps_values.append(fps)
        return b"fake-video"

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        side_effect=_fake_encode,
    )

    engine = test_client.app.state.openai_serving_video._engine_client

    async def _generate(prompt, request_id, sampling_params_list):
        engine.captured_prompt = prompt
        engine.captured_sampling_params_list = sampling_params_list
        result = MockVideoResult([object()])
        result.multimodal_output["fps"] = 8
        yield result

    engine.generate = _generate

    response = test_client.post("/v1/videos", data={"prompt": "source fps"})

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    captured = engine.captured_sampling_params_list[0]
    # fps omitted -> None on the sampling params; the model-reported fps (8) wins for output.
    assert captured.fps is None
    assert captured.frame_rate is None
    assert fps_values == [8]


def test_size_param_sets_width_height(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "size test",
            "size": "320x240",
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    engine = test_client.app.state.openai_serving_video._engine_client
    captured = engine.captured_sampling_params_list[0]
    assert captured.width == 320
    assert captured.height == 240


def test_sampling_params_pass_through(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "param pass",
            "num_inference_steps": "30",
            "guidance_scale": "6.5",
            "guidance_scale_2": "8.0",
            "true_cfg_scale": "4.0",
            "boundary_ratio": "0.7",
            "flow_shift": "0.25",
            "generate_sound": "true",
            "sound_duration": "2.5",
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    engine = test_client.app.state.openai_serving_video._engine_client
    captured = engine.captured_sampling_params_list[0]
    assert captured.num_inference_steps == 30
    assert captured.guidance_scale == 6.5
    assert captured.guidance_scale_2 == 8.0
    assert captured.true_cfg_scale == 4.0
    assert captured.boundary_ratio == 0.7
    assert captured.extra_args["flow_shift"] == 0.25
    assert captured.extra_args["generate_sound"] is True
    assert captured.extra_args["sound_duration"] == 2.5


def test_frame_interpolation_params_pass_to_diffusion_sampling_params(test_client, mocker: MockerFixture):
    """Frame interpolation parameters should be forwarded to diffusion worker sampling params."""
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "smooth motion",
            "fps": "8",
            "enable_frame_interpolation": "true",
            "frame_interpolation_exp": "2",
            "frame_interpolation_scale": "0.5",
            "frame_interpolation_model_path": "local-rife",
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    engine = test_client.app.state.openai_serving_video._engine_client
    captured = engine.captured_sampling_params_list[0]
    assert captured.enable_frame_interpolation is True
    assert captured.frame_interpolation_exp == 2
    assert captured.frame_interpolation_scale == 0.5
    assert captured.frame_interpolation_model_path == "local-rife"


def test_default_sampling_params_apply_to_video_requests(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.default_sampling_params_list = [
        OmniDiffusionSamplingParams(
            num_inference_steps=4,
            guidance_scale=7.5,
            quality="high",
            generator_device="cpu",
            enable_frame_interpolation=True,
            frame_interpolation_exp=2,
            frame_interpolation_scale=0.5,
            frame_interpolation_model_path="default-rife",
        )
    ]

    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "default param pass-through",
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    captured = engine.captured_sampling_params_list[0]
    assert captured.num_inference_steps == 4
    assert captured.guidance_scale == 7.5
    assert captured.quality == "high"
    assert captured.generator_device == "cpu"
    assert captured.enable_frame_interpolation is True
    assert captured.frame_interpolation_exp == 2
    assert captured.frame_interpolation_scale == 0.5
    assert captured.frame_interpolation_model_path == "default-rife"


def test_request_params_override_default_video_sampling_params(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.default_sampling_params_list = [
        OmniDiffusionSamplingParams(
            num_inference_steps=4,
            guidance_scale=7.5,
            enable_frame_interpolation=True,
            frame_interpolation_exp=2,
            frame_interpolation_scale=0.5,
            frame_interpolation_model_path="default-rife",
        )
    ]

    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "explicit override",
            "num_inference_steps": "8",
            "enable_frame_interpolation": "false",
            "frame_interpolation_exp": "1",
            "frame_interpolation_scale": "1.0",
            "frame_interpolation_model_path": "custom-rife",
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    captured = engine.captured_sampling_params_list[0]
    assert captured.num_inference_steps == 8
    assert captured.guidance_scale == 7.5
    assert captured.enable_frame_interpolation is False
    assert captured.frame_interpolation_exp == 1
    assert captured.frame_interpolation_scale == 1.0
    assert captured.frame_interpolation_model_path == "custom-rife"


def test_worker_fps_multiplier_is_applied_to_async_encoding(test_client, mocker: MockerFixture):
    fps_values = []
    engine = test_client.app.state.openai_serving_video._engine_client

    async def _generate(prompt, request_id, sampling_params_list):
        engine.captured_prompt = prompt
        engine.captured_sampling_params_list = sampling_params_list
        import numpy as np

        yield MockVideoResult(
            [np.zeros((1, 64, 64, 3), dtype=np.uint8)],
            multimodal_output={
                "video": [np.zeros((1, 64, 64, 3), dtype=np.uint8)],
                "metadata": {"video": {"video_fps_multiplier": 2}},
            },
        )

    engine.generate = _generate

    def _fake_encode(video, fps, **kwargs):
        del video, kwargs
        fps_values.append(fps)
        return b"fake-video"

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        side_effect=_fake_encode,
    )

    response = test_client.post("/v1/videos", data={"prompt": "fps multiplier", "fps": "8"})

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    assert fps_values == [16]


def test_audio_sample_rate_comes_from_model_config(test_client, mocker: MockerFixture):
    audio_sample_rates = []

    def _fake_encode(
        video,
        fps,
        audio=None,
        audio_sample_rate=None,
        video_codec_options=None,
        frame_converter=None,
        backend="pyav",
    ):
        del video, fps, audio, video_codec_options, frame_converter, backend
        audio_sample_rates.append(audio_sample_rate)
        return b"fake-video"

    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            vocoder=SimpleNamespace(
                config=SimpleNamespace(output_sampling_rate=16000),
            ),
        ),
    )

    async def _generate(prompt, request_id, sampling_params_list):
        engine.captured_prompt = prompt
        engine.captured_sampling_params_list = sampling_params_list
        import numpy as np

        yield MockVideoResult([np.zeros((1, 64, 64, 3), dtype=np.uint8)], audios=[object()])

    engine.generate = _generate

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        side_effect=_fake_encode,
    )
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "video with audio"},
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    assert audio_sample_rates == [16000]


def test_video_job_persists_profiler_metadata(test_client, mocker: MockerFixture):
    engine = test_client.app.state.openai_serving_video._engine_client

    async def _generate(prompt, request_id, sampling_params_list):
        engine.captured_prompt = prompt
        engine.captured_sampling_params_list = sampling_params_list
        yield MockVideoResult(
            [object()],
            stage_durations={"diffuse": 2.5, "vae.decode": 0.3},
            peak_memory_mb=4096.5,
        )

    engine.generate = _generate
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )

    response = test_client.post("/v1/videos", data={"prompt": "profile me"})
    assert response.status_code == 200
    video_id = response.json()["id"]
    completed = _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    assert completed["stage_durations"] == {"diffuse": 2.5, "vae.decode": 0.3}
    assert completed["peak_memory_mb"] == 4096.5
    assert completed["action"] is None


def test_video_generation_response_exposes_action_payload(mocker: MockerFixture):
    engine = FakeAsyncOmni()
    handler = OmniOpenAIServingVideo.for_diffusion(
        diffusion_engine=engine,
        model_name="Cosmos3-8B-UVA",
    )

    async def _generate(prompt, request_id, sampling_params_list):
        del prompt, request_id, sampling_params_list
        import numpy as np

        yield MockVideoResult(
            [object()],
            multimodal_output={
                "video": [object()],
                "actions": np.array([[[1.5, 2.5], [3.5, 4.5]]], dtype=np.float32),
                "metadata": {
                    "actions": {
                        "raw_action_dim": 2,
                        "action_mode": "policy",
                        "domain_id": 7,
                    },
                },
            },
        )

    engine.generate = _generate  # type: ignore[method-assign]
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video.encode_video_base64",
        return_value="encoded-video",
    )

    response = asyncio.run(
        handler.generate_videos(
            VideoGenerationRequest(prompt="predict actions"),
            "action-json",
        )
    )

    action = response.data[0].action
    assert action is not None
    assert action.data == [[1.5, 2.5], [3.5, 4.5]]
    assert action.shape == [2, 2]
    assert action.dtype == "float32"
    assert action.raw_action_dim == 2
    assert action.action_mode == "policy"
    assert action.domain_id == 7
    assert response.model_dump(mode="json")["data"][0]["action"]["data"] == [[1.5, 2.5], [3.5, 4.5]]


def test_video_job_persists_action_metadata(test_client, mocker: MockerFixture):
    engine = test_client.app.state.openai_serving_video._engine_client

    async def _generate(prompt, request_id, sampling_params_list):
        import numpy as np

        engine.captured_prompt = prompt
        engine.captured_sampling_params_list = sampling_params_list
        yield MockVideoResult(
            [object()],
            multimodal_output={
                "video": [object()],
                "actions": np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32),
                "metadata": {
                    "actions": {
                        "raw_action_dim": 2,
                        "action_mode": "policy",
                        "domain_id": 7,
                    },
                },
            },
        )

    engine.generate = _generate
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )

    response = test_client.post("/v1/videos", data={"prompt": "profile me"})
    assert response.status_code == 200
    video_id = response.json()["id"]
    completed = _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    expected_action = {
        "data": [[1.0, 2.0], [3.0, 4.0]],
        "shape": [2, 2],
        "dtype": "float32",
        "raw_action_dim": 2,
        "action_mode": "policy",
        "domain_id": 7,
    }
    assert completed["action"] == expected_action

    listed = test_client.get("/v1/videos").json()
    assert listed["data"][0]["action"] == expected_action


def test_action_extraction_accepts_unbatched_action():
    import numpy as np

    result = MockVideoResult(
        [object()],
        multimodal_output={
            "video": [object()],
            "actions": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            "metadata": {
                "actions": {
                    "raw_action_dim": 2,
                    "action_mode": "policy",
                    "domain_id": 7,
                },
            },
        },
    )

    actions = OmniOpenAIServingVideo._extract_action_outputs(result, expected_count=1)

    assert actions and actions[0] is not None
    assert actions[0].data == [[1.0, 2.0], [3.0, 4.0]]
    assert actions[0].shape == [2, 2]


def test_action_extraction_accepts_multimodal_actions_payload():
    import numpy as np

    result = MockVideoResult([object()])
    result.multimodal_output.update(
        {
            "actions": np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32),
            "metadata": {
                "actions": {
                    "raw_action_dim": 2,
                    "action_mode": "policy",
                    "domain_id": 7,
                },
            },
        }
    )

    actions = OmniOpenAIServingVideo._extract_action_outputs(result, expected_count=1)

    assert actions[0] is not None
    assert actions[0].data == [[1.0, 2.0], [3.0, 4.0]]
    assert actions[0].shape == [2, 2]
    assert actions[0].raw_action_dim == 2
    assert actions[0].action_mode == "policy"
    assert actions[0].domain_id == 7


def test_missing_handler_returns_503():
    app = FastAPI()
    app.state.api_server_count = 1
    app.include_router(router)
    app.state.openai_serving_video = None
    client = TestClient(app)

    response = client.post(
        "/v1/videos",
        data={"prompt": "no handler"},
    )
    assert response.status_code == 503
    assert "not initialized" in response.json()["detail"].lower()


def test_missing_prompt_returns_422(test_client):
    response = test_client.post(
        "/v1/videos",
        data={"size": "320x240"},
    )
    assert response.status_code == 422


def test_video_generation_rejects_model_mismatch(test_client):
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "bad model",
            "model": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        },
    )
    assert response.status_code == 400
    assert "model mismatch" in response.json()["detail"].lower()


def test_invalid_size_parse_returns_422(test_client):
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "bad size", "size": "640x"},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["detail"][0]["loc"] == ["body", "size"]
    assert body["detail"][0]["type"] == "string_pattern_mismatch"
    assert body["detail"][0]["input"] == "640x"


def test_rejects_input_reference_and_image_reference_together(test_client):
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "bad refs",
            "image_reference": '{"image_url": "https://example.com/cat.png"}',
        },
        files={"input_reference": ("input.png", _make_test_image_bytes(), "image/png")},
    )
    assert response.status_code == 400
    assert "only one of input_reference, image_reference, or video_reference" in response.json()["detail"].lower()


def test_r10_typed_image_and_video_reference_form(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "use both references",
            "image_reference": json.dumps({"image_url": _make_test_image_data_url((40, 24))}),
            "video_reference": json.dumps({"video_url": _make_test_video_data_url((32, 24), 2)}),
        },
    )
    assert response.status_code == 200
    _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)


def test_generic_video_model_rejects_mixed_image_and_video_references(test_client):
    response = test_client.post(
        "/v1/videos/sync",
        data={
            "prompt": "use both references",
            "image_reference": json.dumps({"image_url": _make_test_image_data_url((40, 24))}),
            "video_reference": json.dumps({"video_url": _make_test_video_data_url((32, 24), 2)}),
        },
    )

    assert response.status_code == 400
    assert "does not support mixed image and video" in response.json()["detail"].lower()


def test_h3_multipart_rejects_bmp_image_reference(test_client, monkeypatch):
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 100)
    image = Image.new("RGB", (64, 64), color="blue")
    image_buffer = io.BytesIO()
    image.save(image_buffer, format="BMP")

    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "reject unsupported image container", "extra_params": '{"task":"ref2va"}'},
        files=[("input_references", ("reference.bmp", image_buffer.getvalue(), "image/bmp"))],
    )

    assert response.status_code == 400
    assert "must use jpg" in response.json()["detail"].lower()


@pytest.mark.parametrize("field", ["input_reference", "input_references"])
def test_h3_multipart_rejects_image_over_pixel_limit(field, test_client, monkeypatch):
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 100)
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "reject oversized image", "extra_params": '{"task":"ref2va"}'},
        files=[(field, ("reference.png", _make_test_image_bytes((20, 20)), "image/png"))],
    )

    assert response.status_code == 400
    assert "VLLM_MAX_IMAGE_PIXELS" in response.json()["detail"]


@pytest.mark.parametrize("field", ["input_reference", "input_references"])
def test_h3_multipart_maps_pillow_pixel_limit_error(field, test_client, monkeypatch):
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 0)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "reject decoder bomb", "extra_params": '{"task":"ref2va"}'},
        files=[(field, ("reference.png", _make_test_image_bytes((20, 20)), "image/png"))],
    )

    assert response.status_code == 400
    assert "decoder pixel limit" in response.json()["detail"]


def _cosmos3_single_view_extra_params() -> dict:
    """WSM transfer manifest for one camera whose control is ``input_references[0]``."""
    return {
        "multiview": {
            "views": [
                {"camera_key": "camera_front_wide_120fov", "prompt": "A car drives.", "control_reference_index": 0}
            ]
        },
        "wsm": {},
    }


def test_cosmos3_multiview_upload_rejects_shared_negative_prompt(test_client):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "Cosmos3MultiviewPipeline"
    extra_params = _cosmos3_single_view_extra_params()

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "Driving.", "negative_prompt": "Blurry.", "extra_params": json.dumps(extra_params)},
        files=[("input_references", ("front.mp4", b"front-control", "video/mp4"))],
    )

    assert response.status_code == 400
    assert "does not support request.negative_prompt" in response.json()["detail"]


def test_sync_rejects_lidar_output_before_generation(test_client, mocker: MockerFixture):
    generate = mocker.patch.object(OmniOpenAIServingVideo, "generate_video_bytes")

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "Driving.", "extra_params": json.dumps({"lidar": {"return_output": True}})},
    )

    assert response.status_code == 400
    assert "requires asynchronous POST /v1/videos" in response.json()["detail"]
    generate.assert_not_called()


@pytest.mark.parametrize("endpoint", ["/v1/videos/sync", "/v1/videos"])
def test_cosmos3_multiview_uploads_resolve_to_request_files_and_clean_up(test_client, mocker: MockerFixture, endpoint):
    handler = test_client.app.state.openai_serving_video
    handler._engine_client.model_class_name = "Cosmos3MultiviewPipeline"
    # Views reference uploads out of order, so paths must be resolved by index, not position.
    extra_params = {
        "multiview": {
            "views": [
                {"camera_key": "camera_front_wide_120fov", "prompt": "A car drives.", "control_reference_index": 1},
                {"camera_key": "camera_cross_right_120fov", "prompt": "A car turns.", "control_reference_index": 0},
            ]
        },
        "wsm": {},
    }
    seen_views: list[dict] = []
    seen_controls: list[bytes] = []
    reference_kwargs: dict = {}

    async def capture_generation(request, _request_id, **kwargs):
        views = request.extra_params["multiview"]["views"]
        seen_views.extend(views)
        # The pipeline reads the uploads during generation, so they must still exist here.
        seen_controls.extend(Path(view["control_path"]).read_bytes() for view in views)
        reference_kwargs.update(kwargs)
        return EncodedVideoResult(video_bytes=b"mp4", stage_durations={}, peak_memory_mb=0.0)

    mocker.patch.object(handler, "generate_video_bytes", side_effect=capture_generation)
    response = test_client.post(
        endpoint,
        data={"prompt": "Driving.", "extra_params": json.dumps(extra_params)},
        files=[
            ("input_references", ("right.mp4", b"right-control", "video/mp4")),
            ("input_references", ("front.mp4", b"front-control", "video/mp4")),
        ],
    )

    assert response.status_code == 200
    if endpoint == "/v1/videos":
        _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
    else:
        assert response.content == b"mp4"
    assert [view["camera_key"] for view in seen_views] == ["camera_front_wide_120fov", "camera_cross_right_120fov"]
    assert all("control_reference_index" not in view for view in seen_views)
    assert seen_controls == [b"front-control", b"right-control"]
    # Multiview uploads reach the pipeline only through the manifest.
    for key in ("reference_image", "reference_video", "reference_audio", "latent_edit_input"):
        assert reference_kwargs[key] is None
    _wait_until(lambda: not any(Path(view["control_path"]).exists() for view in seen_views))


def test_cosmos3_multiview_rejected_manifest_cleans_persisted_uploads(test_client, monkeypatch, mocker: MockerFixture):
    handler = test_client.app.state.openai_serving_video
    handler._engine_client.model_class_name = "Cosmos3MultiviewPipeline"
    generate = mocker.patch.object(handler, "generate_video_bytes")
    persisted: list[str] = []
    original_persist = video_generation_helpers._persist_uploaded_reference

    async def recording_persist(upload, **kwargs):
        path = await original_persist(upload, **kwargs)
        persisted.append(path)
        return path

    monkeypatch.setattr(video_generation_helpers, "_persist_uploaded_reference", recording_persist)
    extra_params = _cosmos3_single_view_extra_params()

    # The manifest is resolved only after every upload is stored, so the unreferenced upload fails late.
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "Driving.", "extra_params": json.dumps(extra_params)},
        files=[
            ("input_references", ("front.mp4", b"front-control", "video/mp4")),
            ("input_references", ("unused.mp4", b"unused-control", "video/mp4")),
        ],
    )

    assert response.status_code == 400
    assert "referenced exactly once" in response.json()["detail"]
    assert len(persisted) == 2
    assert not any(Path(path).exists() for path in persisted)
    generate.assert_not_called()


@pytest.mark.parametrize(
    ("model_class_name", "data", "files", "message"),
    [
        pytest.param(
            "WanPipeline",
            {},
            [],
            "does not support multiview uploaded references",
            id="model-without-multiview",
        ),
        pytest.param(
            "Cosmos3MultiviewPipeline",
            {"control_type": "wsm"},
            [("input_references", ("front.mp4", b"front-control", "video/mp4"))],
            "cannot be combined with generic reference fields",
            id="generic-control-field",
        ),
    ],
)
def test_cosmos3_multiview_upload_guards(test_client, mocker: MockerFixture, model_class_name, data, files, message):
    handler = test_client.app.state.openai_serving_video
    handler._engine_client.model_class_name = model_class_name
    generate = mocker.patch.object(handler, "generate_video_bytes")
    extra_params = _cosmos3_single_view_extra_params()

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "Driving.", "extra_params": json.dumps(extra_params), **data},
        files=files,
    )

    assert response.status_code == 400
    assert message in response.json()["detail"]
    generate.assert_not_called()


_COSMOS3_T2V_VIEW = {"camera_key": "camera_front_wide_120fov", "prompt": "A car drives."}


@pytest.mark.parametrize(
    ("extra_params", "data", "files", "message"),
    [
        pytest.param(
            {"multiview": {"views": [_COSMOS3_T2V_VIEW]}, "resolved_frame_rate": 12},
            {"fps": "24"},
            [],
            "frame rates disagree",
            id="conflicting-fps-without-uploads",
        ),
        pytest.param(
            {**_cosmos3_single_view_extra_params(), "resolved_frame_rate": 12},
            {"fps": "24"},
            [("input_references", ("front.mp4", b"front-control", "video/mp4"))],
            "frame rates disagree",
            id="conflicting-fps-with-uploads",
        ),
        pytest.param(
            {"multiview": {"views": [{"camera_key": "camera_front_wide_120fov"}]}},
            {},
            [],
            "requires one prompt per camera",
            id="missing-caption-without-uploads",
        ),
    ],
)
def test_cosmos3_multiview_admission_rejects_before_generation(
    test_client, mocker: MockerFixture, extra_params, data, files, message
):
    handler = test_client.app.state.openai_serving_video
    handler._engine_client.model_class_name = "Cosmos3MultiviewPipeline"
    generate = mocker.patch.object(handler, "generate_video_bytes")

    response = test_client.post(
        "/v1/videos",
        data={"prompt": "Driving.", "extra_params": json.dumps(extra_params), **data},
        files=files,
    )

    assert response.status_code == 400
    assert message in response.json()["detail"]
    generate.assert_not_called()


@pytest.mark.parametrize(
    ("allowed", "inside", "message"),
    [
        (False, True, "require the server's --allowed-local-media-path"),
        (True, False, "outside --allowed-local-media-path"),
        (True, True, None),
    ],
    ids=["no-allowlist", "outside-allowlist", "inside-allowlist"],
)
def test_cosmos3_multiview_local_paths_require_allowlist(
    test_client, mocker: MockerFixture, tmp_path, allowed, inside, message
):
    handler = test_client.app.state.openai_serving_video
    handler._engine_client.model_class_name = "Cosmos3MultiviewPipeline"
    media = tmp_path / "media"
    media.mkdir()
    if allowed:
        handler.allowed_local_media_path = str(media)
    control_path = str((media if inside else tmp_path) / "front.mp4")
    generate = mocker.patch.object(
        handler,
        "generate_video_bytes",
        return_value=EncodedVideoResult(video_bytes=b"mp4", stage_durations={}, peak_memory_mb=0.0),
    )
    extra_params = {"multiview": {"views": [{**_COSMOS3_T2V_VIEW, "control_path": control_path}]}, "wsm": {}}

    response = test_client.post(
        "/v1/videos/sync", data={"prompt": "Driving.", "extra_params": json.dumps(extra_params)}
    )

    if message is None:
        assert response.status_code == 200
        request = generate.call_args.args[0]
        assert request.extra_params["multiview"]["views"][0]["control_path"] == control_path
    else:
        assert response.status_code == 400
        assert message in response.json()["detail"]
        generate.assert_not_called()


@pytest.mark.asyncio
async def test_h3_upload_limit_checks_declared_size_before_read():
    class OversizedUpload:
        size = MINIMAX_H3_MAX_REFERENCE_IMAGE_BYTES + 1

        async def read(self, _size):
            raise AssertionError("the oversized upload must be rejected before reading")

    with pytest.raises(HTTPException, match="size limit"):
        await _read_upload_limited(
            OversizedUpload(),
            max_bytes=MINIMAX_H3_MAX_REFERENCE_IMAGE_BYTES,
        )


def test_invalid_seconds_returns_422(test_client):
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "bad seconds", "seconds": "abc"},
    )
    assert response.status_code == 422


@pytest.mark.parametrize("flow_shift", ["nan", "inf", "-inf", "0", "-2"])
def test_invalid_flow_shift_returns_422(test_client, flow_shift: str):
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "bad flow shift", "flow_shift": flow_shift},
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "flow_shift"]


@pytest.mark.parametrize("flow_shift", [float("nan"), float("inf"), float("-inf"), 0.0, -2.0])
def test_video_request_rejects_invalid_flow_shift(flow_shift: float):
    with pytest.raises(ValueError, match="flow_shift"):
        VideoGenerationRequest(prompt="test", flow_shift=flow_shift)


def test_negative_prompt_and_seed_pass_through(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "snowy mountain",
            "negative_prompt": "blurry",
            "seed": "123",
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    engine = test_client.app.state.openai_serving_video._engine_client
    captured_prompt = engine.captured_prompt
    captured_params = engine.captured_sampling_params_list[0]
    assert captured_prompt["negative_prompt"] == "blurry"
    assert captured_params.seed == 123


def test_invalid_lora_returns_400(test_client):
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "lora test",
            "lora": '{"name": "bad-lora"}',
        },
    )
    assert response.status_code == 200
    video_id = response.json()["id"]
    failed = _wait_for_status(test_client, video_id, VideoGenerationStatus.FAILED.value)
    assert failed["error"]["code"] == 400
    assert "lora object" in failed["error"]["message"].lower()


def test_failed_generation_awaits_storage_cleanup(test_client, isolated_video_backends, mocker: MockerFixture):
    """Regression (merge seam): when async generation raises, the failure handler
    must ``await _cleanup_video(video_id)`` (single-arg, async) and still record
    FAILED. Upstream carried a sync ``_cleanup_video(video_id, output_path)`` whose
    stale call in the generic handler sat outside the conflict markers; against the
    PR's async storage manager that raised NameError before the FAILED update,
    wedging the job in IN_PROGRESS and orphaning the artifact."""
    _store, _tasks, storage = isolated_video_backends
    delete_spy = mocker.spy(storage, "delete")
    mocker.patch.object(
        OmniOpenAIServingVideo,
        "generate_video_bytes",
        side_effect=RuntimeError("GPU exploded"),
    )

    response = test_client.post("/v1/videos", data={"prompt": "will fail"})
    assert response.status_code == 200
    video_id = response.json()["id"]

    failed = _wait_for_status(test_client, video_id, VideoGenerationStatus.FAILED.value)
    assert failed["error"]["code"] == 500
    assert "GPU exploded" in failed["error"]["message"]
    # The LiDAR sidecar key is removed too, whether or not the job produced one.
    assert [c.args for c in delete_spy.call_args_list] == [(video_id,), (f"{video_id}.lidar.safetensors",)]


def test_failed_async_latent_edit_cleans_source_upload(test_client, mocker: MockerFixture):
    handler = test_client.app.state.openai_serving_video
    handler._engine_client.model_class_name = "MiniMaxH3Pipeline"
    captured_path: list[str] = []

    async def fail_generation(*_args, latent_edit_input=None, **_kwargs):
        assert latent_edit_input is not None
        captured_path.append(latent_edit_input.source_video)
        assert Path(latent_edit_input.source_video).read_bytes() == b"source-video"
        raise RuntimeError("edit failed")

    mocker.patch.object(handler, "generate_video_bytes", side_effect=fail_generation)
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "will fail"},
        files=[
            ("source_video", ("source.mp4", b"source-video", "video/mp4")),
            ("video_noise_mask", _mask_file("0")),
        ],
    )
    assert response.status_code == 200

    _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.FAILED.value)
    assert len(captured_path) == 1
    _wait_until(lambda: not Path(captured_path[0]).exists())


def test_async_guardrail_error_returns_400_on_retrieve(test_client, mocker: MockerFixture):
    mocker.patch.object(
        OmniOpenAIServingVideo,
        "generate_video_bytes",
        side_effect=GuardrailViolationError("Input was blocked by Cosmos3 guardrails."),
    )
    response = test_client.post("/v1/videos", data={"prompt": "blocked prompt"})
    assert response.status_code == 200

    video_id = response.json()["id"]
    failed = _wait_for_status(test_client, video_id, VideoGenerationStatus.FAILED.value)
    assert failed["error"]["code"] == 400
    assert failed["error"]["message"] == "Input was blocked by Cosmos3 guardrails."

    retrieve = test_client.get(f"/v1/videos/{video_id}")
    assert retrieve.status_code == 400
    assert retrieve.json()["error"]["code"] == 400


def test_unsupported_image_reference_file_id_returns_400(test_client):
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "unsupported ref",
            "image_reference": '{"file_id": "file-123"}',
        },
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image_reference: file_id is not supported yet."


def test_unsupported_video_reference_file_id_returns_400(test_client):
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "unsupported ref",
            "video_reference": '{"file_id": "file-123"}',
        },
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid video_reference: file_id is not supported yet."


def test_invalid_uploaded_input_reference_returns_400(test_client):
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "bad upload"},
        files={"input_reference": ("input.png", b"not-an-image", "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid input_reference: provided content is not a valid image or video."


def test_video_request_validation():
    req = VideoGenerationRequest(prompt="test")
    assert req.prompt == "test"
    assert req.quality is None
    assert req.generate_sound is False
    assert req.sound_duration is None
    assert VideoGenerationRequest(prompt="test", fps=12.5).resolve_video_params().fps == 12.5
    paced = VideoGenerationRequest(
        prompt="test",
        streaming_pacing={
            "max_lead_ms": 1500,
            "max_output_bytes": 1024,
            "idle_timeout_s": 5,
        },
    )
    assert isinstance(paced.streaming_pacing, StreamingPacingConfig)
    assert paced.streaming_buffer_seconds == 1.5
    assert paced.streaming_pacing.max_output_bytes == 1024
    assert paced.streaming_pacing.idle_timeout_s == 5
    # The PR 6 scalar alias canonicalizes into the pacing object.
    aliased = VideoGenerationRequest(prompt="test", streaming_buffer_seconds=0.75)
    assert aliased.streaming_pacing is not None and aliased.streaming_pacing.max_lead_ms == 750.0
    assert VideoGenerationRequest(prompt="test", streaming_pacing={"enabled": False}).streaming_buffer_seconds is None
    with pytest.raises(ValueError, match="streaming_pacing or streaming_buffer_seconds"):
        VideoGenerationRequest(prompt="test", streaming_pacing={}, streaming_buffer_seconds=1.0)
    with pytest.raises(ValueError):
        VideoGenerationRequest(prompt="test", fps=float("inf"))
    with pytest.raises(ValueError):
        VideoGenerationRequest(prompt="test", video_params={"fps": float("nan")})
    assert VideoGenerationRequest(prompt="test", generate_sound=True, sound_duration=1.5).generate_sound is True
    with pytest.raises(ValueError):
        VideoGenerationRequest(prompt="test", size="invalid")

    with pytest.raises(ValueError):
        VideoGenerationRequest(prompt="test", seconds="abc")

    with pytest.raises(ValueError):
        VideoGenerationRequest(prompt="test", image_reference={"file_id": "file-1", "image_url": "https://example.com"})
    with pytest.raises(ValueError):
        VideoGenerationRequest(prompt="test", video_reference={"file_id": "file-1", "video_url": "https://example.com"})
    with pytest.raises(ValueError):
        VideoGenerationRequest(prompt="test", frame_interpolation_exp=0)
    with pytest.raises(ValueError):
        VideoGenerationRequest(prompt="test", frame_interpolation_scale=0)
    with pytest.raises(ValueError):
        VideoGenerationRequest(prompt="test", sound_duration=0)
    with pytest.raises(ValueError):
        VideoGenerationRequest(prompt="test", quality="medium")


def test_async_create_accepts_fractional_fps(test_client, mocker: MockerFixture):
    """Queued VideoResponse must accept fractional fps from the request path."""
    _mock_encode_video_bytes(mocker)
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "fractional fps", "fps": "12.5", "num_frames": "5"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["fps"] == 12.5
    assert body["num_frames"] == 5
    video_id = body["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    engine = test_client.app.state.openai_serving_video._engine_client
    assert engine.captured_sampling_params_list[0].fps == 12.5
    assert engine.captured_sampling_params_list[0].frame_rate == 12.5


def test_list_videos_supports_order_after_and_limit(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    ids = []
    for i in range(3):
        create_resp = test_client.post("/v1/videos", data={"prompt": f"video-{i}"})
        assert create_resp.status_code == 200
        video_id = create_resp.json()["id"]
        _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
        ids.append(video_id)

    asyncio.run(stores.JOB_STORE.update_fields(ids[0], {"created_at": 100}))
    asyncio.run(stores.JOB_STORE.update_fields(ids[1], {"created_at": 200}))
    asyncio.run(stores.JOB_STORE.update_fields(ids[2], {"created_at": 300}))

    asc_resp = test_client.get("/v1/videos", params={"order": "asc"})
    assert asc_resp.status_code == 200
    asc_body = asc_resp.json()
    asc_ids = [item["id"] for item in asc_body["data"]]
    assert asc_ids == [ids[0], ids[1], ids[2]]
    assert asc_body["object"] == "list"
    assert asc_body["first_id"] == ids[0]
    assert asc_body["last_id"] == ids[2]
    assert asc_body["has_more"] is False

    desc_resp = test_client.get("/v1/videos", params={"order": "desc", "limit": 2})
    assert desc_resp.status_code == 200
    desc_body = desc_resp.json()
    desc_ids = [item["id"] for item in desc_body["data"]]
    assert desc_ids == [ids[2], ids[1]]
    assert desc_body["object"] == "list"
    assert desc_body["first_id"] == ids[2]
    assert desc_body["last_id"] == ids[1]
    assert desc_body["has_more"] is True

    after_resp = test_client.get("/v1/videos", params={"order": "asc", "after": ids[0]})
    assert after_resp.status_code == 200
    after_body = after_resp.json()
    after_ids = [item["id"] for item in after_body["data"]]
    assert after_ids == [ids[1], ids[2]]
    assert after_body["object"] == "list"
    assert after_body["first_id"] == ids[1]
    assert after_body["last_id"] == ids[2]
    assert after_body["has_more"] is False

    zero_limit_resp = test_client.get("/v1/videos", params={"order": "asc", "limit": 0})
    assert zero_limit_resp.status_code == 200
    zero_limit_body = zero_limit_resp.json()
    assert zero_limit_body["data"] == []
    assert zero_limit_body["object"] == "list"
    assert zero_limit_body["first_id"] is None
    assert zero_limit_body["last_id"] is None
    assert zero_limit_body["has_more"] is True

    zero_limit_after_resp = test_client.get(
        "/v1/videos",
        params={"order": "asc", "after": ids[2], "limit": 0},
    )
    assert zero_limit_after_resp.status_code == 200
    zero_limit_after_body = zero_limit_after_resp.json()
    assert zero_limit_after_body["data"] == []
    assert zero_limit_after_body["object"] == "list"
    assert zero_limit_after_body["first_id"] is None
    assert zero_limit_after_body["last_id"] is None
    assert zero_limit_after_body["has_more"] is False


def test_ttl_expiration_removes_video_from_metadata_and_content_endpoints(
    test_client, isolated_video_backends, monkeypatch, mocker: MockerFixture, tmp_path
):
    store, _, _ = isolated_video_backends
    storage = LocalStorageTTLManager(
        storage_path=str(tmp_path / "ttl-storage"),
        ttl_seconds=60,
        sweep_interval_seconds=3600,
    )
    monkeypatch.setattr(api_server, "STORAGE_MANAGER", storage)
    monkeypatch.setattr(video_generation_helpers, "STORAGE_MANAGER", storage)
    mocker.patch("vllm_omni.entrypoints.openai.serving_video._encode_video_bytes", return_value=b"stored-video")

    async def start_storage():
        await storage.start(on_expire=store.remove_many)
        await asyncio.sleep(0)

    test_client.portal.call(start_storage)
    try:
        completed_ids = []
        for prompt in ("expired video", "retained video"):
            response = test_client.post("/v1/videos", data={"prompt": prompt})
            assert response.status_code == 200
            video_id = response.json()["id"]
            completed = _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
            assert completed["expires_at"] is not None
            assert test_client.get(f"/v1/videos/{video_id}/content").status_code == 200
            completed_ids.append(video_id)
        expired_id, retained_id = completed_ids

        for status in (VideoGenerationStatus.QUEUED, VideoGenerationStatus.FAILED):
            job = VideoResponse(id=status.value, model="test-model", prompt="unrelated job", status=status)
            test_client.portal.call(store.upsert, job.id, job)

        old_mtime = time.time() - 70
        expired_path = storage.get_full_file_path(expired_id)
        os.utime(expired_path, (old_mtime, old_mtime))
        assert test_client.portal.call(storage._sweep_once, time.time() - 60) == 1

        assert not os.path.exists(expired_path)
        listing = test_client.get("/v1/videos")
        assert listing.status_code == 200
        assert {job["id"] for job in listing.json()["data"]} == {retained_id, "queued", "failed"}
        assert test_client.get(f"/v1/videos/{expired_id}").status_code == 404
        assert test_client.get(f"/v1/videos/{expired_id}/content").status_code == 404
        assert test_client.get(f"/v1/videos/{retained_id}").json()["status"] == "completed"
        retained_content = test_client.get(f"/v1/videos/{retained_id}/content")
        assert retained_content.status_code == 200
        assert retained_content.content == b"stored-video"
        assert test_client.portal.call(store.get, "queued").status == VideoGenerationStatus.QUEUED
        assert test_client.portal.call(store.get, "failed").status == VideoGenerationStatus.FAILED
    finally:
        test_client.portal.call(storage.stop)


def test_delete_completed_job_removes_file_and_metadata(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    create_resp = test_client.post("/v1/videos", data={"prompt": "Delete this video"})
    assert create_resp.status_code == 200
    video_id = create_resp.json()["id"]

    final = _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    file_name = final["file_name"]
    assert file_name is not None
    file_path = os.path.join(api_server.STORAGE_MANAGER.storage_path, video_id)
    assert os.path.exists(file_path)

    delete_resp = test_client.delete(f"/v1/videos/{video_id}")
    assert delete_resp.status_code == 200
    assert delete_resp.json()["id"] == video_id
    assert delete_resp.json()["deleted"] is True
    assert delete_resp.json()["object"] == "video.deleted"
    assert not os.path.exists(file_path)


def test_download_completed_job_uses_storage_open_and_download_name(test_client, mocker: MockerFixture):
    video_bytes = b"stored-video-data"
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=video_bytes,
    )
    create_resp = test_client.post("/v1/videos", data={"prompt": "Download this video"})
    assert create_resp.status_code == 200
    video_id = create_resp.json()["id"]

    final = _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    file_name = final["file_name"]
    assert file_name == f"{video_id}.mp4"

    storage_path = os.path.join(api_server.STORAGE_MANAGER.storage_path, video_id)
    assert os.path.exists(storage_path)

    response = test_client.get(f"/v1/videos/{video_id}/content")
    assert response.status_code == 200
    assert response.content == video_bytes
    assert response.headers["content-type"] == "video/mp4"
    assert file_name in response.headers["content-disposition"]


def test_download_variant_serves_lidar_sidecar_and_delete_removes_it(
    test_client, isolated_video_backends, mocker: MockerFixture
):
    _store, _tasks, storage = isolated_video_backends
    lidar_metadata = {
        "shape": [3, 2, 128, 1800],
        "fps": 10.0,
        "num_frames": 2,
        "channels": ["range", "intensity", "validity"],
        "units": ["metres", "unit", "binary"],
        "apply_validity_mask": True,
        "validity_threshold": 0.5,
        "range_projection": {"min_range_m": 0.0, "max_range_m": 80.0},
    }
    mocker.patch.object(
        OmniOpenAIServingVideo,
        "generate_video_bytes",
        return_value=EncodedVideoResult(
            video_bytes=b"mp4",
            stage_durations={},
            peak_memory_mb=0.0,
            lidar_bytes=b"LIDAR",
            lidar_metadata=lidar_metadata,
        ),
    )

    video_id = test_client.post("/v1/videos", data={"prompt": "Joint drive."}).json()["id"]
    final = _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    assert final["lidar"]["url"] == f"/v1/videos/{video_id}/content?variant=lidar"
    assert final["lidar"]["file_name"] == f"{video_id}.lidar.safetensors"

    lidar = test_client.get(final["lidar"]["url"])
    assert lidar.status_code == 200
    assert lidar.content == b"LIDAR"
    assert lidar.headers["content-type"] == "application/octet-stream"
    assert final["lidar"]["file_name"] in lidar.headers["content-disposition"]
    assert test_client.get(f"/v1/videos/{video_id}/content").content == b"mp4"
    assert test_client.get(f"/v1/videos/{video_id}/content?variant=thumbnail").status_code == 422

    assert test_client.delete(f"/v1/videos/{video_id}").status_code == 200
    assert not os.path.exists(os.path.join(storage.storage_path, video_id))
    assert not os.path.exists(os.path.join(storage.storage_path, f"{video_id}.lidar.safetensors"))


def test_download_lidar_variant_requires_lidar_output(test_client, mocker: MockerFixture):
    mocker.patch("vllm_omni.entrypoints.openai.serving_video._encode_video_bytes", return_value=b"mp4")
    video_id = test_client.post("/v1/videos", data={"prompt": "Camera only."}).json()["id"]
    final = _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    assert final["lidar"] is None

    response = test_client.get(f"/v1/videos/{video_id}/content?variant=lidar")
    assert response.status_code == 404
    assert "no LiDAR output" in response.json()["detail"]


def test_delete_in_progress_job_cancels_task_and_removes_metadata(test_client):
    handler = BlockingVideoHandler()
    test_client.app.state.openai_serving_video = handler

    create_resp = test_client.post("/v1/videos", data={"prompt": "Cancel this video"})
    assert create_resp.status_code == 200
    video_id = create_resp.json()["id"]

    assert handler.started.wait(timeout=2.0)

    delete_resp = test_client.delete(f"/v1/videos/{video_id}")
    assert delete_resp.status_code == 200
    assert delete_resp.json()["id"] == video_id
    assert delete_resp.json()["deleted"] is True
    assert delete_resp.json()["object"] == "video.deleted"

    assert handler.cancelled.wait(timeout=2.0)
    _wait_until(lambda: asyncio.run(stores.JOB_TASKS.get(video_id)) is None)
    assert asyncio.run(stores.JOB_STORE.get(video_id)) is None

    retrieve_resp = test_client.get(f"/v1/videos/{video_id}")
    assert retrieve_resp.status_code == 404


def test_async_video_stays_queued_until_scheduler_admission(test_client):
    handler = SchedulerQueuedVideoHandler()
    test_client.app.state.openai_serving_video = handler

    create_resp = test_client.post("/v1/videos", data={"prompt": "Queue this video"})
    assert create_resp.status_code == 200
    video_id = create_resp.json()["id"]
    assert handler.started.wait(timeout=2.0)

    queued = test_client.get(f"/v1/videos/{video_id}")
    assert queued.status_code == 200
    assert queued.json()["status"] == VideoGenerationStatus.QUEUED.value

    handler.admit.set()
    assert handler.in_progress.wait(timeout=2.0)
    in_progress = test_client.get(f"/v1/videos/{video_id}")
    assert in_progress.status_code == 200
    assert in_progress.json()["status"] == VideoGenerationStatus.IN_PROGRESS.value

    assert test_client.delete(f"/v1/videos/{video_id}").status_code == 200


def test_delete_times_out_engine_abort_and_still_cancels(test_client, monkeypatch):
    monkeypatch.setattr(api_server, "VIDEO_ABORT_TIMEOUT_S", 0.05)
    handler = HangingAbortHandler()
    test_client.app.state.openai_serving_video = handler

    create_resp = test_client.post("/v1/videos", data={"prompt": "Hang abort"})
    assert create_resp.status_code == 200
    video_id = create_resp.json()["id"]
    assert handler.started.wait(timeout=2.0)

    started = time.monotonic()
    delete_resp = test_client.delete(f"/v1/videos/{video_id}")
    assert time.monotonic() - started < 2.0
    assert delete_resp.status_code == 200
    assert handler.cancelled.wait(timeout=2.0)


def test_delete_removes_artifact_if_job_completes_during_abort(test_client):
    handler = CompletingDuringAbortHandler()
    test_client.app.state.openai_serving_video = handler

    create_resp = test_client.post("/v1/videos", data={"prompt": "Complete during delete"})
    assert create_resp.status_code == 200
    video_id = create_resp.json()["id"]
    assert handler.started.wait(timeout=2.0)

    assert test_client.delete(f"/v1/videos/{video_id}").status_code == 200
    file_path = os.path.join(api_server.STORAGE_MANAGER.storage_path, video_id)
    assert not os.path.exists(file_path)
    assert asyncio.run(stores.JOB_STORE.get(video_id)) is None


def test_delete_aborts_engine_request_before_cancelling_task(test_client):
    engine = AbortTrackingOmni()
    test_client.app.state.openai_serving_video = OmniOpenAIServingVideo.for_diffusion(
        engine,
        model_name="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    )

    create_resp = test_client.post("/v1/videos", data={"prompt": "Abort this video"})
    assert create_resp.status_code == 200
    video_id = create_resp.json()["id"]
    assert engine.entered.wait(timeout=2.0)
    _wait_for_status(test_client, video_id, VideoGenerationStatus.IN_PROGRESS.value)

    delete_resp = test_client.delete(f"/v1/videos/{video_id}")
    assert delete_resp.status_code == 200
    assert delete_resp.json()["deleted"] is True
    _wait_until(lambda: engine.aborted == [video_id])
    assert asyncio.run(stores.JOB_STORE.get(video_id)) is None


def test_create_video_rolls_back_job_when_task_registration_fails(test_client, monkeypatch):
    handler = BlockingVideoHandler()
    test_client.app.state.openai_serving_video = handler
    cleanups = []
    monkeypatch.setattr(
        video_generation_helpers.VideoRequestResources, "cleanup", lambda resources: cleanups.append(resources)
    )

    async def failing_upsert(video_id, task):
        del video_id, task
        raise RuntimeError("task registry unavailable")

    monkeypatch.setattr(stores.JOB_TASKS, "upsert", failing_upsert)

    with pytest.raises(RuntimeError, match="task registry unavailable"):
        test_client.post("/v1/videos", data={"prompt": "Roll back this video"})

    assert cleanups
    assert not handler.started.is_set()
    assert asyncio.run(stores.JOB_STORE.list_values()) == []


def test_create_video_cleans_references_when_task_cancelled_before_start(test_client, monkeypatch):
    handler = BlockingVideoHandler()
    test_client.app.state.openai_serving_video = handler
    cleanups = []
    monkeypatch.setattr(
        video_generation_helpers.VideoRequestResources, "cleanup", lambda resources: cleanups.append(resources)
    )
    original_upsert = stores.JOB_TASKS.upsert

    async def cancelling_upsert(video_id, task):
        # The job coroutine never starts, so its own finally block cannot clean up.
        task.cancel()
        await original_upsert(video_id, task)

    monkeypatch.setattr(stores.JOB_TASKS, "upsert", cancelling_upsert)

    create_resp = test_client.post("/v1/videos", data={"prompt": "Cancel before start"})
    assert create_resp.status_code == 200
    _wait_until(lambda: len(cleanups) == 1)
    assert not handler.started.is_set()


def test_delete_unknown_video_returns_404(test_client):
    response = test_client.delete("/v1/videos/missing-video")
    assert response.status_code == 404
    assert response.json()["detail"] == "Video not found"


def test_delete_completed_video_without_output_preserves_metadata(test_client):
    job = VideoResponse(model="test-model", prompt="Missing output", status=VideoGenerationStatus.COMPLETED)
    asyncio.run(stores.JOB_STORE.upsert(job.id, job))

    response = test_client.delete(f"/v1/videos/{job.id}")

    assert response.status_code == 409
    assert response.json()["detail"] == "Video output not yet available. Please try again later."
    assert asyncio.run(stores.JOB_STORE.get(job.id)) is not None


def test_delete_video_storage_error_preserves_metadata(test_client, monkeypatch):
    job = VideoResponse(
        model="test-model", prompt="Storage failure", status=VideoGenerationStatus.COMPLETED, file_name="video.mp4"
    )
    asyncio.run(stores.JOB_STORE.upsert(job.id, job))

    async def fail_delete(key):
        raise OSError("Storage unavailable")

    monkeypatch.setattr(api_server.STORAGE_MANAGER, "delete", fail_delete)
    with pytest.raises(OSError, match="Storage unavailable"):
        test_client.delete(f"/v1/videos/{job.id}")
    assert asyncio.run(stores.JOB_STORE.get(job.id)) is not None


def test_delete_failed_job_removes_unpublished_partial_artifact(test_client):
    job = VideoResponse(model="test-model", prompt="Fail after partial save", status=VideoGenerationStatus.FAILED)
    assert job.file_name is None
    asyncio.run(stores.JOB_STORE.upsert(job.id, job))
    file_path = api_server.STORAGE_MANAGER.get_full_file_path(job.id)
    Path(file_path).write_bytes(b"partial-video")

    delete_resp = test_client.delete(f"/v1/videos/{job.id}")

    assert delete_resp.status_code == 200
    assert delete_resp.json()["deleted"] is True
    assert not os.path.exists(file_path)
    assert asyncio.run(stores.JOB_STORE.get(job.id)) is None


@pytest.mark.asyncio
async def test_cancelled_delete_does_not_interrupt_job_cancellation_cleanup():
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleaned = asyncio.Event()

    async def job() -> None:
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cleanup_started.set()
            await release_cleanup.wait()
            cleaned.set()
            raise

    ref = VideoResponse(model="test-model", prompt="Slow cleanup", status=VideoGenerationStatus.IN_PROGRESS)
    await stores.JOB_STORE.upsert(ref.id, ref)
    task = asyncio.create_task(job())
    await asyncio.sleep(0)
    await stores.JOB_TASKS.upsert(ref.id, task)
    raw_request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(openai_serving_video=BlockingVideoHandler()))
    )

    delete = asyncio.create_task(api_server.delete_video(ref.id, raw_request))
    await asyncio.wait_for(cleanup_started.wait(), timeout=2.0)
    # A client disconnect cancels DELETE; the job's own cleanup must still finish.
    delete.cancel()
    with pytest.raises(asyncio.CancelledError):
        await delete
    assert not task.done()

    release_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()


def test_video_response_file_extension_is_robust():
    response = VideoResponse(model="test-model", prompt="Make something beautiful")
    assert response.file_extension == "mp4"

    with_params = VideoResponse.model_construct(
        model="test-model",
        media_type="video/mp4; charset=binary",
    )
    assert with_params.file_extension == "mp4"

    webm = VideoResponse.model_construct(
        model="test-model",
        media_type="video/webm",
    )
    assert webm.file_extension == "webm"

    with pytest.raises(ValueError):
        unknown = VideoResponse.model_construct(
            model="test-model",
            media_type="application/x-custom-video",
        )
        _ = unknown.file_extension


def test_extra_params_merged_into_extra_args(test_client, mocker: MockerFixture):
    """extra_params JSON object is merged into sampling_params.extra_args."""
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    extra_params = {
        "is_enable_stage2": True,
        "pyramid_num_stages": 3,
        "pyramid_num_inference_steps_list": [1, 1, 1],
        "use_cfg_zero_star": True,
        "color_correction_method": "wavelet",
    }
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A rocket launching.",
            "extra_params": json.dumps(extra_params),
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    engine = test_client.app.state.openai_serving_video._engine_client
    captured = engine.captured_sampling_params_list[0]
    assert captured.extra_args["is_enable_stage2"] is True
    assert captured.extra_args["pyramid_num_stages"] == 3
    assert captured.extra_args["pyramid_num_inference_steps_list"] == [1, 1, 1]
    assert captured.extra_args["use_cfg_zero_star"] is True
    assert captured.extra_args["color_correction_method"] == "wavelet"


def test_extra_params_none_by_default(test_client, mocker: MockerFixture):
    """When extra_params is omitted, extra_args stays empty."""
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "A calm river."},
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    engine = test_client.app.state.openai_serving_video._engine_client
    captured = engine.captured_sampling_params_list[0]
    assert "is_enable_stage2" not in captured.extra_args


def test_extra_params_invalid_json(test_client):
    """Malformed JSON for extra_params returns 400."""
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A forest.",
            "extra_params": "{not valid json}",
        },
    )
    assert response.status_code == 400

    """extra_params must be a JSON object, not an array."""
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A desert.",
            "extra_params": json.dumps([1, 2, 3]),
        },
    )
    assert response.status_code == 400


def test_extra_params_merged_with_existing_extra_args(test_client, mocker: MockerFixture):
    """extra_params is merged on top of existing extra_args (e.g. flow_shift)."""
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A mountain peak.",
            "flow_shift": "0.5",
            "extra_params": json.dumps({"use_zero_init": True, "zero_steps": 2}),
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    engine = test_client.app.state.openai_serving_video._engine_client
    captured = engine.captured_sampling_params_list[0]
    assert captured.extra_args["flow_shift"] == 0.5
    assert captured.extra_args["use_zero_init"] is True
    assert captured.extra_args["zero_steps"] == 2


def test_sample_solver_forwarded_via_extra_params(test_client, mocker: MockerFixture):
    """sample_solver can be passed through existing extra_params for Wan2.2 online serving."""
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A fox running through snow.",
            "extra_params": json.dumps({"sample_solver": "euler"}),
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    engine = test_client.app.state.openai_serving_video._engine_client
    captured = engine.captured_sampling_params_list[0]
    assert captured.extra_args["sample_solver"] == "euler"


def test_extra_params_allows_inline_action(test_client, mocker: MockerFixture):
    """Inline ``action`` data is accepted and forwarded verbatim to
    ``extra_args`` (the supported way to pass forward-dynamics actions)."""
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    action = [[0.1, 0.2], [0.3, 0.4]]
    response = test_client.post(
        "/v1/videos",
        data={
            "prompt": "forward dynamics inline",
            "extra_params": json.dumps({"action_mode": "forward_dynamics", "action": action}),
        },
    )

    assert response.status_code == 200
    video_id = response.json()["id"]
    _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
    engine = test_client.app.state.openai_serving_video._engine_client
    captured = engine.captured_sampling_params_list[0]
    assert captured.extra_args["action"] == action
    assert captured.extra_args["action_mode"] == "forward_dynamics"


# ---------------------------------------------------------------------------
# Sync endpoint tests (POST /v1/videos/sync)
# ---------------------------------------------------------------------------


def _mock_encode_video_bytes(mocker: MockerFixture, return_value: bytes = b"fake-video-bytes"):
    """Mock the raw-bytes encoder used by the sync video path."""
    return mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=return_value,
    )


@pytest.mark.asyncio
async def test_sync_disconnect_cancels_generation_and_cleans_resources(test_client, mocker):
    started = asyncio.Event()
    cancelled = asyncio.Event()
    cleaned = asyncio.Event()
    handler = test_client.app.state.openai_serving_video

    async def generate(prompt, request_id, sampling_params_list):
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        yield MockVideoResult([])

    async def receive():
        await started.wait()
        return {"type": "http.disconnect"}

    mocker.patch.object(handler._engine_client, "generate", generate)
    request = VideoGenerationRequest(prompt="A quiet street.")
    raw = SimpleNamespace(app=test_client.app, state=SimpleNamespace(), receive=receive)
    resources = SimpleNamespace(cleanup=cleaned.set)
    ctx = (request, handler, "test", None, None, None, resources, None)
    await asyncio.wait_for(api_server.create_video_sync(raw_request=raw, ctx=ctx), 3)
    await asyncio.wait_for(cleaned.wait(), 3)
    assert cancelled.is_set()


def test_sync_t2v_returns_video_bytes(test_client, mocker: MockerFixture):
    """Sync endpoint should block until generation finishes and return raw
    video bytes with metadata headers."""
    _mock_encode_video_bytes(mocker, b"fake-video-bytes")
    response = test_client.post(
        "/v1/videos/sync",
        data={
            "prompt": "A cat running across the street.",
            "size": "640x360",
            "seconds": "2",
            "fps": "12",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    assert response.content == b"fake-video-bytes"
    assert response.headers["x-request-id"].startswith("video_sync-")
    assert response.headers["x-model"] == "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    assert float(response.headers["x-inference-time-s"]) >= 0
    assert json.loads(response.headers["x-stage-durations"]) == {}
    assert float(response.headers["x-peak-memory-mb"]) == 0.0
    engine = test_client.app.state.openai_serving_video._engine_client
    assert engine.captured_prompt["modalities"] == ["video"]


def test_sync_t2v_returns_profiler_headers(test_client, mocker: MockerFixture):
    engine = test_client.app.state.openai_serving_video._engine_client

    async def _generate(prompt, request_id, sampling_params_list):
        engine.captured_prompt = prompt
        engine.captured_sampling_params_list = sampling_params_list
        yield MockVideoResult(
            [object()],
            stage_durations={"diffuse": 1.75},
            peak_memory_mb=1234.25,
        )

    engine.generate = _generate
    _mock_encode_video_bytes(mocker, b"profiled-video")

    response = test_client.post("/v1/videos/sync", data={"prompt": "sync profile"})

    assert response.status_code == 200
    assert response.content == b"profiled-video"
    assert json.loads(response.headers["x-stage-durations"]) == {"diffuse": 1.75}
    assert float(response.headers["x-peak-memory-mb"]) == pytest.approx(1234.25, rel=0, abs=1e-3)


def test_sync_i2v_returns_video_bytes(test_client, mocker: MockerFixture):
    """Sync I2V endpoint should accept an uploaded reference image and return
    raw video bytes."""
    image_bytes = _make_test_image_bytes((48, 32))
    _mock_encode_video_bytes(mocker, b"i2v-video-data")
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "A bear playing with yarn."},
        files={"input_reference": ("input.png", image_bytes, "image/png")},
    )

    assert response.status_code == 200
    assert response.content == b"i2v-video-data"
    assert response.headers["content-type"] == "video/mp4"


def test_sync_i2v_with_image_reference(test_client, mocker: MockerFixture):
    """Sync I2V endpoint should accept a JSON image_reference field."""
    _mock_encode_video_bytes(mocker, b"ref-video")
    response = test_client.post(
        "/v1/videos/sync",
        data={
            "prompt": "A fox running through snow.",
            "image_reference": json.dumps({"image_url": _make_test_image_data_url((40, 24))}),
        },
    )

    assert response.status_code == 200
    assert response.content == b"ref-video"


def test_sync_v2v_returns_video_bytes(test_client, mocker: MockerFixture):
    video_bytes = _make_test_video_bytes((32, 24), num_frames=3)
    _mock_encode_video_bytes(mocker, b"v2v-video-data")
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "Continue this motion."},
        files={"input_reference": ("input.mp4", video_bytes, "video/mp4")},
    )

    assert response.status_code == 200
    assert response.content == b"v2v-video-data"
    engine = test_client.app.state.openai_serving_video._engine_client
    input_video = engine.captured_prompt["multi_modal_data"]["video"]
    assert len(input_video) == 3
    assert input_video[0].size == (32, 24)


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
@pytest.mark.parametrize("control_type", ["wsm", "depth"])
def test_cosmos3_accepts_optional_uploaded_control(
    endpoint,
    control_type,
    test_client,
    mocker: MockerFixture,
):
    control_bytes = f"{control_type}-control".encode()
    _mock_encode_video_bytes(mocker, b"controlled-video")
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "Cosmos3OmniDiffusersPipeline"

    response = test_client.post(
        endpoint,
        data={
            "prompt": "Follow the uploaded control.",
            "control_type": control_type,
            "extra_params": json.dumps({control_type: {"control_weight": 0.75}}),
        },
        files=[
            ("input_reference", ("input.mp4", _make_test_video_bytes(), "video/mp4")),
            ("control_reference", (f"{control_type}.mp4", control_bytes, "video/mp4")),
        ],
    )

    assert response.status_code == 200
    if endpoint.endswith("/sync"):
        assert response.content == b"controlled-video"
    else:
        video_id = response.json()["id"]
        _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    captured = engine.captured_sampling_params_list[0].extra_args[control_type]
    assert captured["control_weight"] == 0.75
    assert engine.captured_control_reference_bytes[control_type] == control_bytes
    assert len(engine.captured_prompt["multi_modal_data"]["video"]) == 3
    assert not Path(captured["control_path"]).exists()


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
def test_cosmos3_uploaded_control_selects_transfer_reference_video_decode_policy(
    endpoint,
    test_client,
    mocker: MockerFixture,
):
    _mock_encode_video_bytes(mocker, b"controlled-video")
    test_client.app.state.stage_configs = _cosmos3_stage_configs()

    response = test_client.post(
        endpoint,
        data={
            "prompt": "Preserve all conditioning motion.",
            "control_type": "wsm",
            "num_frames": "9",
            "extra_params": json.dumps({"num_first_chunk_conditional_frames": 9}),
        },
        files=[
            (
                "input_reference",
                ("input.mp4", _make_test_video_bytes(num_frames=6), "video/mp4"),
            ),
            ("control_reference", ("wsm.mp4", b"control", "video/mp4")),
        ],
    )

    assert response.status_code == 200
    if not endpoint.endswith("/sync"):
        video_id = response.json()["id"]
        _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)

    engine = test_client.app.state.openai_serving_video._engine_client
    assert len(engine.captured_prompt["multi_modal_data"]["video"]) == 6


def test_cosmos3_control_upload_is_optional(test_client, mocker: MockerFixture):
    _mock_encode_video_bytes(mocker)
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "Cosmos3OmniDiffusersPipeline"

    response = test_client.post("/v1/videos/sync", data={"prompt": "No control for this request."})

    assert response.status_code == 200
    assert "wsm" not in engine.captured_sampling_params_list[0].extra_args


def test_control_upload_does_not_affect_models_without_capability(test_client):
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "Unsupported control.", "control_type": "wsm"},
        files={"control_reference": ("wsm.mp4", b"control", "video/mp4")},
    )

    assert response.status_code == 400
    assert "not supported by this model" in response.json()["detail"]
    assert test_client.app.state.openai_serving_video._engine_client.captured_prompt is None


@pytest.mark.parametrize(
    ("data", "files", "message"),
    [
        (
            {"prompt": "Missing type."},
            {"control_reference": ("wsm.mp4", b"control", "video/mp4")},
            "requires control_type",
        ),
        (
            {"prompt": "Missing file.", "control_type": "wsm"},
            None,
            "requires a control_reference",
        ),
        (
            {"prompt": "Unknown type.", "control_type": "unknown"},
            {"control_reference": ("control.mp4", b"control", "video/mp4")},
            "not supported by this model",
        ),
    ],
)
def test_cosmos3_control_upload_validates_contract(data, files, message, test_client):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "Cosmos3OmniDiffusersPipeline"

    response = test_client.post("/v1/videos/sync", data=data, files=files)

    assert response.status_code == 400
    assert message in response.json()["detail"]


def test_cosmos3_control_upload_rejects_existing_control_source(test_client):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "Cosmos3OmniDiffusersPipeline"
    response = test_client.post(
        "/v1/videos/sync",
        data={
            "prompt": "Ambiguous control.",
            "control_type": "wsm",
            "extra_params": json.dumps({"wsm": {"control_path": "/already/present.mp4"}}),
        },
        files={"control_reference": ("wsm.mp4", b"control", "video/mp4")},
    )

    assert response.status_code == 400
    assert "not both" in response.json()["detail"]


@pytest.mark.parametrize(
    ("control_bytes", "message"),
    [
        (b"", "must not be empty"),
        (b"control", "size limit"),
    ],
)
def test_cosmos3_control_upload_rejects_invalid_size(control_bytes, message, test_client, monkeypatch):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "Cosmos3OmniDiffusersPipeline"
    monkeypatch.setattr(video_generation_helpers, "CONTROL_REFERENCE_MAX_BYTES", 3)

    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "Invalid control.", "control_type": "wsm"},
        files={"control_reference": ("wsm.mp4", control_bytes, "video/mp4")},
    )

    assert response.status_code == 400
    assert message in response.json()["detail"]
    assert test_client.app.state.openai_serving_video._engine_client.captured_prompt is None


def test_sync_missing_handler_returns_503():
    app = FastAPI()
    app.state.api_server_count = 1
    app.include_router(router)
    app.state.openai_serving_video = None
    client = TestClient(app)

    response = client.post(
        "/v1/videos/sync",
        data={"prompt": "no handler"},
    )
    assert response.status_code == 503
    assert "not initialized" in response.json()["detail"].lower()


def test_sync_missing_prompt_returns_422(test_client):
    response = test_client.post(
        "/v1/videos/sync",
        data={"size": "320x240"},
    )
    assert response.status_code == 422


def test_sync_rejects_both_references(test_client):
    response = test_client.post(
        "/v1/videos/sync",
        data={
            "prompt": "bad refs",
            "image_reference": '{"image_url": "https://example.com/cat.png"}',
        },
        files={"input_reference": ("input.png", _make_test_image_bytes(), "image/png")},
    )
    assert response.status_code == 400
    assert "only one of input_reference, image_reference, or video_reference" in response.json()["detail"].lower()


def test_sync_generation_error_returns_500(test_client, mocker: MockerFixture):
    """If the underlying generation raises, the sync endpoint should return 500."""
    mocker.patch.object(
        OmniOpenAIServingVideo,
        "generate_video_bytes",
        side_effect=RuntimeError("GPU exploded"),
    )
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "will fail"},
    )
    assert response.status_code == 500
    assert "GPU exploded" in response.json()["detail"]


def test_sync_guardrail_error_returns_400(test_client, mocker: MockerFixture):
    mocker.patch.object(
        OmniOpenAIServingVideo,
        "generate_video_bytes",
        side_effect=GuardrailViolationError("Input was blocked by Cosmos3 guardrails."),
    )
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "blocked prompt"},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Input was blocked by Cosmos3 guardrails."


def test_sync_null_ar_diffusion_tick_returns_400(test_client, mocker: MockerFixture):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "Cosmos3NanoSimAutoPipeline"
    runner = object.__new__(ARDiffusionModelRunner)
    runner._ar_diffusion_noisy_kv_capability = None
    runner.kv_cache = mocker.Mock()
    runner._ar_diffusion_capability = mocker.Mock()
    diffusion_engine = object.__new__(DiffusionEngine)

    async def generate(prompt, request_id, sampling_params_list):
        request = OmniDiffusionRequest(prompt=prompt, request_id=request_id, sampling_params=sampling_params_list[0])
        try:
            output = runner.execute_model(request)
        except ARDiffusionRequestRejectedError as exc:
            # Model an exception escaping the worker's typed output envelope.
            MultiprocDiffusionExecutor._raise_for_rpc_error_dict({"status": "error", "error": str(exc)})
            raise
        yield diffusion_engine.postprocess_output(request, output)[0]

    mocker.patch.object(engine, "generate", side_effect=generate)
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "Driving.", "extra_params": '{"ar_diffusion_tick": null}'},
    )

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == "ar_diffusion_tick must be a mapping."


def test_sync_does_not_create_store_entry(test_client, mocker: MockerFixture):
    """The sync endpoint should NOT leave any record in JOB_STORE — it is
    stateless by design."""
    _mock_encode_video_bytes(mocker)
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "stateless test"},
    )
    assert response.status_code == 200
    loop = asyncio.new_event_loop()
    try:
        stored = loop.run_until_complete(stores.JOB_STORE.list_values())
    finally:
        loop.close()
    assert len(stored) == 0


def test_lance_video_seed_per_request(test_client, mocker: MockerFixture):
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.stage_config import load_deploy_config

    _mock_encode_video_bytes(mocker)
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "LancePipeline"
    defaults = load_deploy_config(get_deploy_config_path("lance.yaml")).stages[0].default_sampling_params
    engine.default_sampling_params_list = [OmniDiffusionSamplingParams(**(defaults or {}))]
    # Control only the request's random fallback so the test cannot fail on a seed collision.
    mocker.patch("vllm_omni.diffusion.request.random").randint.side_effect = [17, 23]
    for fields, expected in (({}, 17), ({"seed": "0"}, 0), ({}, 23)):
        response = test_client.post("/v1/videos/sync", data={"prompt": "a cat walking", **fields})
        assert response.status_code == 200, response.text
        params = engine.captured_sampling_params_list[0]
        request = OmniDiffusionRequest(prompt=engine.captured_prompt, request_id=str(expected), sampling_params=params)
        assert request.sampling_params.seed == expected


def test_sync_sampling_params_pass_through(test_client, mocker: MockerFixture):
    """Sampling parameters should propagate to the engine through the sync path."""
    _mock_encode_video_bytes(mocker)
    response = test_client.post(
        "/v1/videos/sync",
        data={
            "prompt": "param pass",
            "seconds": "10",
            "fps": "12.5",
            "num_inference_steps": "30",
            "guidance_scale": "6.5",
            "seed": "42",
            "quality": "high",
        },
    )
    assert response.status_code == 200
    engine = test_client.app.state.openai_serving_video._engine_client
    captured = engine.captured_sampling_params_list[0]
    assert captured.num_inference_steps == 30
    assert captured.guidance_scale == 6.5
    assert captured.seed == 42
    assert captured.quality == "high"
    assert captured.num_frames == 125
    assert captured.fps == 12.5
    assert captured.frame_rate == 12.5
    assert captured.extra_args["duration"] == 10.0


def test_sync_sana_wm_extra_params_payload_passes_to_engine_prompt(test_client, mocker: MockerFixture):
    _mock_encode_video_bytes(mocker)
    response = test_client.post(
        "/v1/videos/sync",
        data={
            "prompt": "drive forward",
            "extra_params": json.dumps(
                {
                    "sana_wm": {"action": "d-4", "rotation_speed_deg": 1.5},
                    "sana_wm_native_max_tokens": 30000,
                }
            ),
        },
    )

    assert response.status_code == 200
    engine = test_client.app.state.openai_serving_video._engine_client
    captured_params = engine.captured_sampling_params_list[0]
    # The camera block reaches the model through extra_args; the Sana preprocess
    # hook is what lifts it onto the prompt.
    assert captured_params.extra_args["sana_wm"]["action"] == "d-4"
    assert captured_params.extra_args["sana_wm"]["rotation_speed_deg"] == 1.5
    assert captured_params.extra_args["sana_wm_native_max_tokens"] == 30000


def test_sync_frame_interpolation_params_pass_to_sampling_params(test_client, mocker: MockerFixture):
    """Frame interpolation parameters should be forwarded on the sync path."""
    encode_mock = _mock_encode_video_bytes(mocker)
    response = test_client.post(
        "/v1/videos/sync",
        data={
            "prompt": "smooth sync",
            "fps": "8",
            "enable_frame_interpolation": "true",
            "frame_interpolation_exp": "2",
            "frame_interpolation_scale": "0.5",
            "frame_interpolation_model_path": "local-rife",
        },
    )

    assert response.status_code == 200
    engine = test_client.app.state.openai_serving_video._engine_client
    captured = engine.captured_sampling_params_list[0]
    assert captured.enable_frame_interpolation is True
    assert captured.frame_interpolation_exp == 2
    assert captured.frame_interpolation_scale == 0.5
    assert captured.frame_interpolation_model_path == "local-rife"
    _, kwargs = encode_mock.call_args
    assert kwargs["fps"] == 8


def test_sync_default_sampling_params_apply_to_video_requests(test_client, mocker: MockerFixture):
    _mock_encode_video_bytes(mocker)
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.default_sampling_params_list = [
        OmniDiffusionSamplingParams(
            num_inference_steps=4,
            guidance_scale=7.5,
            quality="high",
            enable_frame_interpolation=True,
            frame_interpolation_exp=2,
            frame_interpolation_scale=0.5,
            frame_interpolation_model_path="default-rife",
        )
    ]

    response = test_client.post(
        "/v1/videos/sync",
        data={
            "prompt": "sync default param pass-through",
            "fps": "8",
        },
    )

    assert response.status_code == 200
    engine = test_client.app.state.openai_serving_video._engine_client
    captured = engine.captured_sampling_params_list[0]
    assert captured.num_inference_steps == 4
    assert captured.guidance_scale == 7.5
    assert captured.quality == "high"
    assert captured.enable_frame_interpolation is True
    assert captured.frame_interpolation_exp == 2
    assert captured.frame_interpolation_scale == 0.5
    assert captured.frame_interpolation_model_path == "default-rife"


def test_worker_fps_multiplier_is_applied_to_sync_encoding(test_client, mocker: MockerFixture):
    engine = test_client.app.state.openai_serving_video._engine_client
    fps_values = []

    async def _generate(prompt, request_id, sampling_params_list):
        engine.captured_prompt = prompt
        engine.captured_sampling_params_list = sampling_params_list
        yield MockVideoResult(
            [object()],
            multimodal_output={
                "video": [object()],
                "metadata": {"video": {"video_fps_multiplier": 2}},
            },
        )

    engine.generate = _generate

    def _fake_encode(video, fps, **kwargs):
        del video, kwargs
        fps_values.append(fps)
        return b"fps-multiplied"

    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        side_effect=_fake_encode,
    )

    response = test_client.post("/v1/videos/sync", data={"prompt": "fps multiplier", "fps": "8"})

    assert response.status_code == 200
    assert response.content == b"fps-multiplied"
    assert fps_values == [16]


def test_h3_latent_continuation_chains_completed_jobs(test_client, mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    first = test_client.post(
        "/v1/videos",
        data={
            "prompt": "A lighthouse at dusk.",
            # A client cannot pick the cache key; the server tags the job id.
            "extra_params": json.dumps({"task": "t2va", "aspect_ratio": "16:9", "latent_cache_key": "spoofed"}),
        },
    )
    assert first.status_code == 200
    source_id = first.json()["id"]
    _wait_for_status(test_client, source_id, VideoGenerationStatus.COMPLETED.value)
    assert engine.captured_sampling_params_list[0].extra_args["latent_cache_key"] == source_id

    second = test_client.post(
        "/v1/videos",
        data={
            "prompt": "The beam sweeps across the waves.",
            "extra_params": json.dumps({"continue_from": source_id, "continue_overlap_frames": 22}),
        },
    )
    assert second.status_code == 200
    assert second.json()["remixed_from_video_id"] == source_id
    continued_id = second.json()["id"]
    _wait_for_status(test_client, continued_id, VideoGenerationStatus.COMPLETED.value)
    extra_args = engine.captured_sampling_params_list[0].extra_args
    assert extra_args["continue_from"] == source_id
    assert extra_args["latent_cache_key"] == continued_id

    regenerated = test_client.post(
        "/v1/videos",
        data={
            "prompt": "The keeper climbs again.",
            "extra_params": json.dumps({"continue_into": continued_id}),
        },
    )
    assert regenerated.status_code == 200
    assert regenerated.json()["remixed_from_video_id"] is None
    _wait_for_status(test_client, regenerated.json()["id"], VideoGenerationStatus.COMPLETED.value)
    assert engine.captured_sampling_params_list[0].extra_args["continue_into"] == continued_id


@pytest.mark.parametrize("key", ["continue_from", "continue_into"])
@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
@pytest.mark.parametrize(
    "model_class_name,source,detail",
    [
        (
            "MiniMaxH3Pipeline",
            "video_gen_missing",
            "video 'video_gen_missing' is unknown, expired or has not completed",
        ),
        ("MiniMaxH3Pipeline", 7, "must be a video id"),
        ("WanPipeline", "video_gen_missing", "is not supported by this model"),
    ],
)
def test_latent_continuation_rejects_invalid_sources(
    key, endpoint, model_class_name, source, detail, test_client, mocker: MockerFixture
):
    mocker.patch(
        "vllm_omni.entrypoints.openai.serving_video._encode_video_bytes",
        return_value=b"fake-video",
    )
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = model_class_name
    response = test_client.post(
        endpoint,
        data={"prompt": "Continue.", "extra_params": json.dumps({key: source})},
    )
    assert response.status_code == 400
    assert f"{key} {detail}" in response.text
    assert engine.captured_prompt is None


def _serve_latent_directory(engine, directory, **retention):
    engine.get_diffusion_od_config = lambda: OmniDiffusionConfig(  # type: ignore[method-assign]
        model_class_name="MiniMaxH3Pipeline", additional_config={"latent_cache_dir": str(directory), **retention}
    )


def _age(path, seconds):
    mtime = time.time() - seconds
    os.utime(path, (mtime, mtime))


def _continue_from(client, source):
    return client.post(
        "/v1/videos", data={"prompt": "Continue.", "extra_params": json.dumps({"continue_from": source})}
    )


@pytest.mark.parametrize("key", ["continue_from", "continue_into"])
def test_latent_sources_outlive_the_video_store_through_the_latent_directory(
    key, test_client, mocker: MockerFixture, monkeypatch, tmp_path
):
    _mock_encode_video_bytes(mocker)
    resolve = video_generation_helpers.persisted_clip_path
    on_event_loop = []

    def clip_path(*args, **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_event_loop.append(False)
        else:
            on_event_loop.append(True)
        return resolve(*args, **kwargs)

    monkeypatch.setattr(video_generation_helpers, "persisted_clip_path", clip_path)
    engine = test_client.app.state.openai_serving_video._engine_client
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(engine, latents)
    jobs = []
    for _ in range(3):
        job = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
        _wait_for_status(test_client, job, VideoGenerationStatus.COMPLETED.value)
        jobs.append(job)
    deleted, restarted, unpersisted = jobs
    sync = test_client.post("/v1/videos/sync", data={"prompt": "A lighthouse at dusk."}).headers["X-Request-Id"]
    assert "latent_cache_key" not in engine.captured_sampling_params_list[0].extra_args
    for source in (deleted, restarted, sync):
        (latents / f"{source}.pt").write_bytes(b"latents")
    assert sorted(path.name for path in latents.iterdir()) == sorted(
        [*(f"{job}.done" for job in jobs), f"{deleted}.pt", f"{restarted}.pt", f"{sync}.pt"]
    )
    assert test_client.delete(f"/v1/videos/{deleted}").status_code == 200
    assert not (latents / f"{deleted}.pt").exists() and not (latents / f"{deleted}.done").exists()
    for job in (restarted, unpersisted):
        asyncio.run(stores.JOB_STORE.pop(job))

    def send(source):
        data = {"prompt": "Continue.", "extra_params": json.dumps({key: source})}
        return test_client.post("/v1/videos", data=data)

    for source in (deleted, unpersisted, sync):
        response = send(source)
        assert response.status_code == 400
        assert f"{key} video {source!r} is unknown, expired or has not completed" in response.text
    response = send(restarted)
    remixed = restarted if key == "continue_from" else None
    assert response.status_code == 200 and response.json()["remixed_from_video_id"] == remixed
    _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
    assert engine.captured_sampling_params_list[0].extra_args[key] == restarted
    assert on_event_loop and not any(on_event_loop)


def test_delete_removes_the_latents_of_ids_the_video_store_no_longer_holds(
    test_client, mocker: MockerFixture, monkeypatch, tmp_path
):
    _mock_encode_video_bytes(mocker)
    engine = test_client.app.state.openai_serving_video._engine_client
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(engine, latents)
    restarted = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
    _wait_for_status(test_client, restarted, VideoGenerationStatus.COMPLETED.value)
    asyncio.run(stores.JOB_STORE.pop(restarted))
    orphan = "video_gen_orphan"
    for source in (restarted, orphan):
        (latents / f"{source}.pt").write_bytes(b"latents")

    response = test_client.delete(f"/v1/videos/{restarted}")
    assert response.status_code == 200
    assert response.json() == {"id": restarted, "deleted": True, "object": "video.deleted"}
    assert test_client.delete(f"/v1/videos/{orphan}").status_code == 404
    assert [path.name for path in latents.iterdir()] == [f"{orphan}.pt"]
    data = {"prompt": "Continue.", "extra_params": json.dumps({"continue_from": restarted})}
    assert test_client.post("/v1/videos", data=data).status_code == 400
    assert test_client.delete(f"/v1/videos/{restarted}").status_code == 404
    monkeypatch.setattr(test_client.app.state, "openai_serving_video", None)
    assert test_client.delete(f"/v1/videos/{orphan}").status_code == 404


def test_ttl_expiration_removes_the_latents_of_expired_videos(
    test_client, monkeypatch, mocker: MockerFixture, tmp_path
):
    _mock_encode_video_bytes(mocker)
    handler = test_client.app.state.openai_serving_video
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(handler._engine_client, latents)
    storage = LocalStorageTTLManager(storage_path=str(tmp_path / "ttl"), ttl_seconds=60, sweep_interval_seconds=3600)
    monkeypatch.setattr(api_server, "STORAGE_MANAGER", storage)
    monkeypatch.setattr(video_generation_helpers, "STORAGE_MANAGER", storage)

    async def start_storage():
        await storage.start(on_expire=video_generation_helpers._video_expiry(handler))
        await asyncio.sleep(0)

    def continue_from(source):
        data = {"prompt": "Continue.", "extra_params": json.dumps({"continue_from": source})}
        return test_client.post("/v1/videos", data=data)

    test_client.portal.call(start_storage)
    try:
        jobs = []
        for _ in range(2):
            job = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
            _wait_for_status(test_client, job, VideoGenerationStatus.COMPLETED.value)
            (latents / f"{job}.pt").write_bytes(b"latents")
            jobs.append(job)
        expired, retained = jobs
        old_mtime = time.time() - 70
        os.utime(storage.get_full_file_path(expired), (old_mtime, old_mtime))
        assert test_client.portal.call(storage._sweep_once, time.time() - 60) == 1

        assert sorted(path.name for path in latents.iterdir()) == [f"{retained}.done", f"{retained}.pt"]
        response = continue_from(expired)
        assert response.status_code == 400 and "is unknown, expired or has not completed" in response.text
        assert test_client.delete(f"/v1/videos/{expired}").status_code == 404
        response = continue_from(retained)
        assert response.status_code == 200
        _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
    finally:
        test_client.portal.call(storage.stop)


@pytest.mark.parametrize("failing", [".pending", ".pt", ".done"])
def test_ttl_expiration_that_cannot_remove_the_latents_keeps_the_job_for_a_delete_retry(
    test_client, monkeypatch, mocker: MockerFixture, tmp_path, failing
):
    _mock_encode_video_bytes(mocker)
    handler = test_client.app.state.openai_serving_video
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(handler._engine_client, latents)
    storage = LocalStorageTTLManager(storage_path=str(tmp_path / "ttl"), ttl_seconds=60, sweep_interval_seconds=3600)
    monkeypatch.setattr(api_server, "STORAGE_MANAGER", storage)
    monkeypatch.setattr(video_generation_helpers, "STORAGE_MANAGER", storage)

    async def start_storage():
        await storage.start(on_expire=video_generation_helpers._video_expiry(handler))
        await asyncio.sleep(0)

    def continue_from(source):
        data = {"prompt": "Continue.", "extra_params": json.dumps({"continue_from": source})}
        return test_client.post("/v1/videos", data=data)

    test_client.portal.call(start_storage)
    try:
        video_id = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
        _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
        (latents / f"{video_id}.pt").write_bytes(b"latents")
        unlink, blocked = Path.unlink, [latents.resolve() / f"{video_id}{failing}"]

        def flaky_unlink(self, missing_ok=False):
            if self in blocked:
                raise PermissionError(f"cannot remove {self.name}")
            unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", flaky_unlink)
        old_mtime = time.time() - 70
        os.utime(storage.get_full_file_path(video_id), (old_mtime, old_mtime))
        assert test_client.portal.call(storage._sweep_once, time.time() - 60) == 1

        left = ".done" if failing == ".done" else ".pt"
        assert [path.name for path in latents.iterdir()] == [f"{video_id}{left}"]
        response = continue_from(video_id)
        assert response.status_code == 400 and "is unknown, expired or has not completed" in response.text
        job = test_client.get(f"/v1/videos/{video_id}").json()
        assert job["status"] == VideoGenerationStatus.FAILED.value and "Delete it to retry" in job["error"]["message"]
        blocked.clear()
        response = test_client.delete(f"/v1/videos/{video_id}")
        assert response.status_code == 200 and response.json()["deleted"] is True
        assert list(latents.iterdir()) == []
        response = continue_from(video_id)
        assert response.status_code == 400 and "is unknown, expired or has not completed" in response.text
        assert test_client.delete(f"/v1/videos/{video_id}").status_code == 404
        assert asyncio.run(stores.JOB_STORE.list_values()) == []
    finally:
        test_client.portal.call(storage.stop)


def test_a_latent_source_expires_a_ttl_after_its_last_use(test_client, mocker: MockerFixture, monkeypatch, tmp_path):
    _mock_encode_video_bytes(mocker)
    handler = test_client.app.state.openai_serving_video
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(handler._engine_client, latents, latent_cache_ttl=60)
    threads = []

    def recorded(function):
        def call(*args):
            threads.append(threading.current_thread().name)
            return function(*args)

        return call

    for name in ("_latent_source_marker", "_renew_latent_sources"):
        monkeypatch.setattr(video_generation_helpers, name, recorded(getattr(video_generation_helpers, name)))
    jobs = []
    for _ in range(2):
        job = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
        _wait_for_status(test_client, job, VideoGenerationStatus.COMPLETED.value)
        (latents / f"{job}.pt").write_bytes(b"latents")
        _age(latents / f"{job}.done", 50)
        jobs.append(job)
    used, unused = jobs
    response = _continue_from(test_client, used)
    assert response.status_code == 200
    _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
    assert time.time() - (latents / f"{used}.done").stat().st_mtime < 5
    _age(latents / f"{unused}.done", 61)
    test_client.portal.call(video_generation_helpers._sweep_latent_sources, handler)

    assert not (latents / f"{unused}.pt").exists() and not (latents / f"{unused}.done").exists()
    assert (latents / f"{used}.pt").exists() and (latents / f"{used}.done").exists()
    response = _continue_from(test_client, unused)
    assert response.status_code == 400 and "is unknown, expired or has not completed" in response.text
    assert test_client.get(f"/v1/videos/{unused}/content").status_code == 200
    _age(latents / f"{used}.done", 61)
    response = _continue_from(test_client, used)
    assert response.status_code == 400 and "is unknown, expired or has not completed" in response.text
    assert (latents / f"{used}.pt").exists()
    test_client.portal.call(video_generation_helpers._sweep_latent_sources, handler)
    assert not (latents / f"{used}.pt").exists() and not (latents / f"{used}.done").exists()
    assert test_client.delete(f"/v1/videos/{used}").status_code == 200
    assert len(threads) == 5 and all(name.startswith("latent_files") for name in threads)


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
def test_a_request_refused_for_one_latent_source_renews_neither(test_client, mocker: MockerFixture, tmp_path, endpoint):
    _mock_encode_video_bytes(mocker)
    handler = test_client.app.state.openai_serving_video
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(handler._engine_client, latents, latent_cache_ttl=60)
    sources = []
    for _ in range(2):
        job = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
        _wait_for_status(test_client, job, VideoGenerationStatus.COMPLETED.value)
        (latents / f"{job}.pt").write_bytes(b"latents")
        _age(latents / f"{job}.done", 50)
        sources.append(job)
    source, other = sources
    aged = {job: (latents / f"{job}.done").stat().st_mtime for job in sources}
    for extra, refused in (
        ({"continue_from": source, "continue_into": "video_gen_unknown"}, "continue_into"),
        ({"continue_from": "video_gen_unknown", "continue_into": source}, "continue_from"),
    ):
        data = {"prompt": "Continue.", "extra_params": json.dumps(extra)}
        response = test_client.post(endpoint, data=data)
        assert response.status_code == 400
        assert f"{refused} video 'video_gen_unknown' is unknown, expired or has not completed" in response.text
        assert (latents / f"{source}.done").stat().st_mtime == aged[source]
    data = {"prompt": "Continue.", "extra_params": json.dumps({"continue_from": source, "continue_into": other})}
    response = test_client.post(endpoint, data=data)
    assert response.status_code == 200
    assert all(time.time() - (latents / f"{job}.done").stat().st_mtime < 5 for job in sources)


def test_a_continue_into_source_is_held_from_acceptance_until_the_job_ends(
    test_client, mocker: MockerFixture, monkeypatch, tmp_path
):
    _mock_encode_video_bytes(mocker)
    handler = test_client.app.state.openai_serving_video
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(handler._engine_client, latents, latent_cache_ttl=60)
    source = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
    _wait_for_status(test_client, source, VideoGenerationStatus.COMPLETED.value)
    (latents / f"{source}.pt").write_bytes(b"latents")
    started = []

    async def not_started(handler, request, video_id, *args, **kwargs):
        started.append(video_id)
        await asyncio.Future()

    monkeypatch.setattr(api_server, "_run_video_generation_job", not_started)
    data = {"prompt": "Continue.", "extra_params": json.dumps({"continue_into": source})}
    queued = test_client.post("/v1/videos", data=data).json()["id"]
    _wait_until(lambda: started == [queued])
    _age(latents / f"{source}.done", 61)
    test_client.portal.call(video_generation_helpers._sweep_latent_sources, handler)

    assert (latents / f"{source}.pt").exists() and (latents / f"{source}.done").exists()
    assert test_client.delete(f"/v1/videos/{queued}").status_code == 200
    _wait_until(lambda: queued not in video_generation_helpers._CONTINUE_INTO_SOURCES)
    test_client.portal.call(video_generation_helpers._sweep_latent_sources, handler)
    assert not (latents / f"{source}.pt").exists() and not (latents / f"{source}.done").exists()


@pytest.mark.parametrize("source_key", ["continue_from", "continue_into"])
@pytest.mark.parametrize("kind", ["temporary", ".pending", ".pt", ".done"])
def test_the_latent_sweep_removes_orphans_past_their_age_but_never_a_live_jobs_files(
    test_client, mocker: MockerFixture, tmp_path, kind, source_key
):
    _mock_encode_video_bytes(mocker)
    handler = test_client.app.state.openai_serving_video
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(handler._engine_client, latents, latent_cache_ttl=60, latent_cache_orphan_age=600)
    source = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
    _wait_for_status(test_client, source, VideoGenerationStatus.COMPLETED.value)
    (latents / f"{source}.pt").write_bytes(b"latents")

    async def generate_video_bytes(self, request, reference_id, **kwargs):
        await asyncio.Future()

    mocker.patch.object(OmniOpenAIServingVideo, "generate_video_bytes", generate_video_bytes)
    data = {"prompt": "Continue.", "extra_params": json.dumps({source_key: source})}
    live = test_client.post("/v1/videos", data=data).json()["id"]
    _wait_until(lambda: (latents / f"{live}.pending").exists())
    name = (lambda key: f".{key}.pt.4242.tmp") if kind == "temporary" else (lambda key: f"{key}{kind}")
    orphans = {key: latents / name(key) for key in ("video_gen_old", "video_gen_young", live)}
    for key, path in orphans.items():
        path.touch()
        _age(path, 10 if key == "video_gen_young" else 601)
    _age(latents / f"{live}.pending", 601)
    _age(latents / f"{source}.done", 61)
    test_client.portal.call(video_generation_helpers._sweep_latent_sources, handler)

    assert not orphans["video_gen_old"].exists()
    assert orphans["video_gen_young"].exists() and orphans[live].exists() and (latents / f"{live}.pending").exists()
    assert (latents / f"{source}.pt").exists() and (latents / f"{source}.done").exists()
    assert test_client.delete(f"/v1/videos/{live}").status_code == 200
    assert live not in video_generation_helpers._CONTINUE_INTO_SOURCES
    _age(orphans["video_gen_young"], 601)
    test_client.portal.call(video_generation_helpers._sweep_latent_sources, handler)
    assert list(latents.iterdir()) == []


def test_a_startup_sweep_removes_what_a_crashed_server_left_behind(
    test_client, mocker: MockerFixture, monkeypatch, tmp_path
):
    _mock_encode_video_bytes(mocker)
    handler = test_client.app.state.openai_serving_video
    latents = tmp_path / "latents"
    latents.mkdir()
    retention = {"latent_cache_ttl": 60, "latent_cache_sweep_interval": 3600, "latent_cache_orphan_age": 600}
    _serve_latent_directory(handler._engine_client, latents, **retention)
    ages = {
        "video_gen_crashed.pending": 601,
        "video_gen_crashed.pt": 601,
        ".video_gen_crashed.pt.77.tmp": 601,
        "video_gen_expired.pt": 601,
        "video_gen_expired.done": 61,
        "video_gen_kept.pt": 601,
        "video_gen_kept.done": 10,
        "video_gen_young.pending": 10,
        "notes.txt": 601,
    }
    for name, age in ages.items():
        (latents / name).touch()
        _age(latents / name, age)
    sweep, threads = video_generation_helpers._sweep_latent_files, []

    def recorded_sweep(*args):
        sweep(*args)
        threads.append(threading.current_thread().name)

    monkeypatch.setattr(video_generation_helpers, "_sweep_latent_files", recorded_sweep)
    with test_client.portal.wrap_async_context_manager(video_generation_helpers._latent_source_sweep(handler)):
        _wait_until(lambda: threads, timeout_s=5)
    assert len(threads) == 1 and threads[0].startswith("latent_files")
    assert sorted(path.name for path in latents.iterdir()) == [
        "notes.txt",
        "video_gen_kept.done",
        "video_gen_kept.pt",
        "video_gen_young.pending",
    ]
    response = _continue_from(test_client, "video_gen_expired")
    assert response.status_code == 400 and "is unknown, expired or has not completed" in response.text
    response = _continue_from(test_client, "video_gen_kept")
    assert response.status_code == 200
    _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)


@pytest.mark.parametrize("ttl", [0, None])
def test_without_a_latent_ttl_completed_clips_never_expire(test_client, mocker: MockerFixture, tmp_path, ttl):
    _mock_encode_video_bytes(mocker)
    handler = test_client.app.state.openai_serving_video
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(handler._engine_client, latents, latent_cache_ttl=ttl, latent_cache_orphan_age=600)
    job = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
    _wait_for_status(test_client, job, VideoGenerationStatus.COMPLETED.value)
    (latents / f"{job}.pt").write_bytes(b"latents")
    (latents / "video_gen_orphan.pt").touch()
    for path in (latents / f"{job}.pt", latents / f"{job}.done", latents / "video_gen_orphan.pt"):
        _age(path, 365 * 86400)
    mtime = (latents / f"{job}.done").stat().st_mtime
    test_client.portal.call(video_generation_helpers._sweep_latent_sources, handler)

    assert sorted(path.name for path in latents.iterdir()) == [f"{job}.done", f"{job}.pt"]
    response = _continue_from(test_client, job)
    assert response.status_code == 200
    _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
    assert (latents / f"{job}.done").stat().st_mtime == mtime


def test_an_expiry_that_cannot_remove_a_clip_keeps_its_marker_for_the_next_sweep(test_client, monkeypatch, tmp_path):
    handler = test_client.app.state.openai_serving_video
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(handler._engine_client, latents, latent_cache_ttl=60)
    for name in ("video_gen_a.pt", "video_gen_a.done"):
        (latents / name).touch()
        _age(latents / name, 61)
    unlink, blocked = Path.unlink, [latents.resolve() / "video_gen_a.pt"]

    def flaky_unlink(self, missing_ok=False):
        if self in blocked:
            raise PermissionError(f"cannot remove {self.name}")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    test_client.portal.call(video_generation_helpers._sweep_latent_sources, handler)
    assert sorted(path.name for path in latents.iterdir()) == ["video_gen_a.done", "video_gen_a.pt"]
    response = _continue_from(test_client, "video_gen_a")
    assert response.status_code == 400 and "is unknown, expired or has not completed" in response.text
    blocked.clear()
    test_client.portal.call(video_generation_helpers._sweep_latent_sources, handler)
    assert list(latents.iterdir()) == []


@pytest.mark.parametrize(
    "retention",
    [
        {"latent_cache_ttl": -1},
        {"latent_cache_ttl": "1d"},
        {"latent_cache_sweep_interval": 0},
        {"latent_cache_orphan_age": None},
    ],
)
def test_a_nonsensical_latent_retention_stops_the_server_from_starting(test_client, tmp_path, retention):
    handler = test_client.app.state.openai_serving_video
    _serve_latent_directory(handler._engine_client, tmp_path, **retention)
    with pytest.raises(ValueError, match="must be a positive number of seconds"):
        with test_client.portal.wrap_async_context_manager(video_generation_helpers._latent_source_sweep(handler)):
            pass


@pytest.mark.parametrize("outcome", ["failed", "in_flight"])
def test_failed_and_deleted_jobs_remove_the_latents_they_wrote(test_client, mocker: MockerFixture, tmp_path, outcome):
    engine = test_client.app.state.openai_serving_video._engine_client
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(engine, latents)

    async def generate_video_bytes(self, request, reference_id, **kwargs):
        (latents / f"{reference_id}.pt").write_bytes(b"latents")
        if outcome == "failed":
            raise RuntimeError("MP4 encoding failed")
        await asyncio.Future()

    mocker.patch.object(OmniOpenAIServingVideo, "generate_video_bytes", generate_video_bytes)
    video_id = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
    if outcome == "failed":
        _wait_for_status(test_client, video_id, VideoGenerationStatus.FAILED.value)
        assert list(latents.iterdir()) == []
    else:
        _wait_until(lambda: (latents / f"{video_id}.pt").exists())
    response = test_client.delete(f"/v1/videos/{video_id}")
    assert response.status_code == 200 and response.json()["deleted"] is True
    assert list(latents.iterdir()) == []


@pytest.mark.parametrize(
    ("state", "failing"),
    [
        ("completed", ".pt"),
        ("completed", ".done"),
        ("restarted", ".pt"),
        ("restarted", ".done"),
        ("in_flight", ".pending"),
        ("in_flight", ".pt"),
    ],
)
def test_delete_reports_latent_files_it_cannot_remove_and_a_retry_removes_them(
    test_client, mocker: MockerFixture, monkeypatch, tmp_path, state, failing
):
    engine = test_client.app.state.openai_serving_video._engine_client
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(engine, latents)
    if state == "in_flight":

        async def generate_video_bytes(self, request, reference_id, **kwargs):
            (latents / f"{reference_id}.pt").write_bytes(b"latents")
            await asyncio.Future()

        mocker.patch.object(OmniOpenAIServingVideo, "generate_video_bytes", generate_video_bytes)
    else:
        _mock_encode_video_bytes(mocker)
    video_id = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
    if state == "in_flight":
        _wait_until(lambda: (latents / f"{video_id}.pt").exists())
    else:
        _wait_for_status(test_client, video_id, VideoGenerationStatus.COMPLETED.value)
        (latents / f"{video_id}.pt").write_bytes(b"latents")
    if state == "restarted":
        asyncio.run(stores.JOB_STORE.pop(video_id))
    unlink, blocked = Path.unlink, [latents.resolve() / f"{video_id}{failing}"]

    def flaky_unlink(self, missing_ok=False):
        if self in blocked:
            raise PermissionError(f"cannot remove {self.name}")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    response = test_client.delete(f"/v1/videos/{video_id}")
    assert response.status_code == 500 and "Could not remove the persisted latents" in response.text
    assert (latents / f"{video_id}{failing}").exists()
    if state != "restarted":
        assert test_client.get(f"/v1/videos/{video_id}").status_code == 200
    if state == "completed":
        assert test_client.get(f"/v1/videos/{video_id}/content").status_code == 200
    blocked.clear()
    response = test_client.delete(f"/v1/videos/{video_id}")
    assert response.status_code == 200 and response.json()["deleted"] is True
    assert list(latents.iterdir()) == []
    data = {"prompt": "Continue.", "extra_params": json.dumps({"continue_from": video_id})}
    response = test_client.post("/v1/videos", data=data)
    assert response.status_code == 400 and "is unknown, expired or has not completed" in response.text
    assert test_client.delete(f"/v1/videos/{video_id}").status_code == 404
    assert asyncio.run(stores.JOB_STORE.list_values()) == []


@pytest.mark.parametrize("delete_first", [True, False], ids=["delete_while_writing", "delete_after_writing"])
def test_a_late_latent_writer_leaves_no_file_after_delete(
    test_client, mocker: MockerFixture, monkeypatch, tmp_path, delete_first
):
    engine = test_client.app.state.openai_serving_video._engine_client
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(engine, latents)
    worker = LatentClipCache(capacity=4, directory=latents)
    replace, held, released = os.replace, threading.Event(), threading.Event()
    writers: list[threading.Thread] = []

    def held_replace(src, dst):
        if str(dst).endswith(".pt"):
            held.set()
            released.wait(30)
        replace(src, dst)

    async def generate_video_bytes(self, request, reference_id, **kwargs):
        clip = CachedClip(torch.zeros(1, 24, 1, 2, 2), torch.zeros(2, 32, 1), start_frame=0, num_frames=1)
        writers.append(threading.Thread(target=worker.put, args=(reference_id, clip)))
        writers[0].start()
        await asyncio.Future()

    monkeypatch.setattr(latent_cache_module.os, "replace", held_replace)
    mocker.patch.object(OmniOpenAIServingVideo, "generate_video_bytes", generate_video_bytes)
    if not delete_first:
        released.set()
    video_id = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
    assert held.wait(30)
    if not delete_first:
        writers[0].join(30)
        assert sorted(path.name for path in latents.iterdir()) == [f"{video_id}.pending", f"{video_id}.pt"]
    response = test_client.delete(f"/v1/videos/{video_id}")
    released.set()
    writers[0].join(30)
    assert response.status_code == 200 and response.json()["deleted"] is True
    assert not writers[0].is_alive() and list(latents.iterdir()) == []
    data = {"prompt": "Continue.", "extra_params": json.dumps({"continue_from": video_id})}
    response = test_client.post("/v1/videos", data=data)
    assert response.status_code == 400 and "is unknown, expired or has not completed" in response.text
    assert asyncio.run(stores.JOB_STORE.list_values()) == []


@pytest.mark.parametrize("after", [1, 2], ids=["after_the_first_unlink", "after_the_second_unlink"])
def test_a_writer_that_publishes_between_the_deleters_unlinks_leaves_no_file(tmp_path, monkeypatch, after):
    latents = tmp_path / "latents"
    latents.mkdir()
    (latents / "a.pending").touch()
    worker = LatentClipCache(capacity=4, directory=latents)
    handler = SimpleNamespace(supports_latent_continuation=True, latent_cache_dir=latents)
    clip = CachedClip(torch.zeros(1, 24, 1, 2, 2), torch.zeros(2, 32, 1), start_frame=0, num_frames=1)
    unlink, calls = Path.unlink, []

    def unlink_then_publish(self, missing_ok=False):
        unlink(self, missing_ok=missing_ok)
        calls.append(self.name)
        if len(calls) == after:
            worker.put("a", clip)

    monkeypatch.setattr(Path, "unlink", unlink_then_publish)
    assert video_generation_helpers._forget_latent_source(handler, "a")
    assert worker.get("a") is clip and list(latents.iterdir()) == []


def test_a_cancel_waits_for_a_stalled_latent_reservation_and_leaves_no_file(
    test_client, mocker: MockerFixture, monkeypatch, tmp_path
):
    engine = test_client.app.state.openai_serving_video._engine_client
    latents = tmp_path / "latents"
    latents.mkdir()
    _serve_latent_directory(engine, latents)
    touch, submit = Path.touch, video_generation_helpers._LATENT_FILES.submit
    held, released, reserved = threading.Event(), threading.Event(), threading.Event()
    submitted, generated = [], []

    def stalled_touch(self, *args, **kwargs):
        if self.suffix != ".pending":
            return touch(self, *args, **kwargs)
        held.set()
        released.wait(30)
        touch(self, *args, **kwargs)
        reserved.set()

    def submit_then_release(*args, **kwargs):
        submitted.append(submit(*args, **kwargs))
        if len(submitted) > 1:
            released.set()
        return submitted[-1]

    async def generate_video_bytes(self, request, reference_id, **kwargs):
        generated.append(reference_id)
        await asyncio.Future()

    monkeypatch.setattr(Path, "touch", stalled_touch)
    monkeypatch.setattr(video_generation_helpers._LATENT_FILES, "submit", submit_then_release)
    mocker.patch.object(OmniOpenAIServingVideo, "generate_video_bytes", generate_video_bytes)
    video_id = test_client.post("/v1/videos", data={"prompt": "A lighthouse at dusk."}).json()["id"]
    assert held.wait(30)
    response = test_client.delete(f"/v1/videos/{video_id}")
    released.set()
    assert reserved.wait(30)
    assert response.status_code == 200 and response.json()["deleted"] is True
    assert generated == [] and list(latents.iterdir()) == []
    assert asyncio.run(stores.JOB_STORE.list_values()) == []


def test_a_forked_child_runs_latent_file_operations_on_its_own_thread():
    async def on_latent_files(value):
        return await video_generation_helpers._on_latent_files(int, value)

    assert asyncio.run(on_latent_files("1")) == 1
    context = multiprocessing.get_context("fork")
    results = context.Queue()
    child = context.Process(target=lambda: results.put(asyncio.run(on_latent_files("2"))))
    child.start()
    child.join(30)
    if child.is_alive():
        child.kill()
        child.join()
    assert child.exitcode == 0
    assert results.get(timeout=5) == 2


@pytest.mark.parametrize("typed_stage", [False, True], ids=["legacy", "typed"])
def test_remote_diffusion_stage_supplies_the_latent_directory(tmp_path, typed_stage):
    from vllm_omni.config.config_factory import StageConfigFactory

    options = {"model_class_name": "MiniMaxH3Pipeline", "additional_config": {"latent_cache_dir": str(tmp_path)}}
    stage = (
        StageConfigFactory.create_typed_default_diffusion("test-model", options).stage_configs[0]
        if typed_stage
        else StageConfigFactory.create_default_diffusion(options)[0]
    )
    engine = FakeAsyncOmni()
    engine.model_class_name = "MiniMaxH3Pipeline"
    engine.stage_configs = [stage]
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="test-model", stage_configs=engine.stage_configs)
    try:
        assert handler.latent_cache_dir == tmp_path
    finally:
        handler.shutdown()


@pytest.mark.parametrize("endpoint", ["/v1/videos/sync", "/v1/videos"])
def test_clients_cannot_name_the_latent_cache_key(test_client, mocker: MockerFixture, endpoint):
    _mock_encode_video_bytes(mocker)
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    data = {"prompt": "A lighthouse at dusk.", "extra_params": json.dumps({"latent_cache_key": "video_gen_victim"})}
    response = test_client.post(endpoint, data=data)
    assert response.status_code == 200
    if endpoint == "/v1/videos/sync":
        assert "latent_cache_key" not in engine.captured_sampling_params_list[0].extra_args
    else:
        job = response.json()["id"]
        _wait_for_status(test_client, job, VideoGenerationStatus.COMPLETED.value)
        assert engine.captured_sampling_params_list[0].extra_args["latent_cache_key"] == job


@pytest.mark.parametrize(
    ("endpoint", "mode"),
    [
        ("/v1/videos/sync", "canny"),
        ("/v1/videos/sync", "depth"),
        ("/v1/videos/sync", "hed"),
        ("/v1/videos/sync", "mlsd"),
        ("/v1/videos/sync", "pose"),
        ("/v1/videos/sync", "inpaint"),
        ("/v1/videos", "canny"),
        ("/v1/videos", "inpaint"),
    ],
)
def test_h3_control_upload_contract(endpoint, mode, test_client, mocker):
    _mock_encode_video_bytes(mocker, b"controlled")
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    engine.controlnet_model_path = "/configured/control.safetensors"
    captured: dict[str, float | str] = {}
    original = engine.generate

    async def generate(prompt, request_id, sampling_params_list):
        config = sampling_params_list[0].extra_args[mode]
        # Settings travel in request extras; the persisted uploads travel only in multi_modal_data.
        assert config == {"control_context_scale": 0.75}
        media = prompt["multi_modal_data"]["minimax_h3_control"]
        captured.update(config, **media)
        assert set(media) == ({"mask_path"} if mode == "inpaint" else {"control_path"})
        for path in media.values():
            assert Path(path).is_file()
        async for output in original(prompt, request_id, sampling_params_list):
            yield output

    mocker.patch.object(engine, "generate", generate)
    files = (
        {"mask_reference": ("mask.png", _make_test_image_bytes(), "image/png")}
        if mode == "inpaint"
        else {
            "control_reference": ("hint.mp4", _make_test_video_bytes(), "video/mp4"),
        }
    )
    response = test_client.post(
        endpoint,
        data={
            "prompt": "Controlled scene.",
            "aspect_ratio": "16:9",
            "control_type": mode,
            "extra_params": json.dumps({mode: {"control_context_scale": 0.75}}),
        },
        files=files,
    )
    assert response.status_code == 200, response.text
    if not endpoint.endswith("/sync"):
        _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
    assert captured["control_context_scale"] == 0.75
    assert not engine.captured_prompt.get("multi_modal_data", {}).get("video")
    for key in ("control_path", "source_path", "mask_path"):
        if key in captured:
            path = captured[key]
            assert isinstance(path, str)
            assert not Path(path).exists()


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
@pytest.mark.parametrize("path_source", ["filename", "extra_params"])
def test_h3_control_cleanup_preserves_client_named_file(endpoint, path_source, test_client, mocker, tmp_path):
    _mock_encode_video_bytes(mocker)
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    engine.controlnet_model_path = "/configured/control.safetensors"
    sentinel = tmp_path / "keep.mp4"
    sentinel.write_bytes(b"unrelated server file")
    fields = {"prompt": "Follow the control.", "control_type": "canny"}
    if path_source == "extra_params":
        fields["extra_params"] = json.dumps({"canny": {"control_path": str(sentinel)}})
    response = test_client.post(
        endpoint,
        data=fields,
        files={"control_reference": (str(sentinel), _make_test_video_bytes(), "video/mp4")},
    )
    if path_source == "extra_params":
        assert response.status_code == 400
        assert "server-local" in response.json()["detail"]
        assert engine.captured_prompt is None
        assert asyncio.run(stores.JOB_STORE.list_values()) == []
    else:
        assert response.status_code == 200, response.text
        if not endpoint.endswith("/sync"):
            _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
        path = engine.captured_prompt["multi_modal_data"]["minimax_h3_control"]["control_path"]
        assert path != str(sentinel)
        assert not Path(path).exists()
    assert sentinel.read_bytes() == b"unrelated server file"


def test_h3_control_cleanup_when_task_cancelled_before_start(test_client, mocker):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    engine.controlnet_model_path = "/configured/control.safetensors"
    created = []
    original_mkstemp = video_generation_helpers.tempfile.mkstemp
    original_upsert = stores.JOB_TASKS.upsert

    def track(*args, **kwargs):
        result = original_mkstemp(*args, **kwargs)
        created.append(Path(result[1]))
        return result

    async def cancel_before_start(video_id, task):
        task.cancel()
        await original_upsert(video_id, task)

    mocker.patch.object(video_generation_helpers.tempfile, "mkstemp", side_effect=track)
    mocker.patch.object(stores.JOB_TASKS, "upsert", side_effect=cancel_before_start)
    video_bytes = _make_test_video_bytes()
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "Cancel before generation.", "control_type": "canny"},
        files={
            "control_reference": ("hint.mp4", video_bytes, "video/mp4"),
            "source_reference": ("source.mp4", video_bytes, "video/mp4"),
            "mask_reference": ("mask.png", _make_test_image_bytes(), "image/png"),
        },
    )
    assert response.status_code == 200, response.text
    assert len(created) == 3
    _wait_until(lambda: all(not path.exists() for path in created))
    assert engine.captured_prompt is None


@pytest.mark.parametrize(("endpoint", "with_hint"), [("/v1/videos/sync", False), ("/v1/videos", True)])
def test_h3_inpaint_source_is_not_ref2va(endpoint, with_hint, test_client, mocker):
    _mock_encode_video_bytes(mocker)
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3ModularPipeline"
    engine.controlnet_model_path = "/configured/control.safetensors"
    mode = "canny" if with_hint else "inpaint"
    files = {
        "source_reference": ("source.mp4", _make_test_video_bytes(), "video/mp4"),
        "mask_reference": ("mask.png", _make_test_image_bytes(), "image/png"),
    }
    if with_hint:
        files["control_reference"] = ("hint.mp4", _make_test_video_bytes(), "video/mp4")
    response = test_client.post(
        endpoint, data={"prompt": "Repaint.", "aspect_ratio": "16:9", "control_type": mode}, files=files
    )
    assert response.status_code == 200, response.text
    if not endpoint.endswith("/sync"):
        _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
    config = engine.captured_sampling_params_list[0].extra_args[mode]
    assert not any(key.endswith("_path") for key in config)
    media = engine.captured_prompt["multi_modal_data"]["minimax_h3_control"]
    assert {"source_path", "mask_path"} <= set(media)
    assert not engine.captured_prompt.get("multi_modal_data", {}).get("video")
    assert all(not Path(value).exists() for value in media.values())


@pytest.mark.parametrize(
    ("endpoint", "fields", "roles", "message"),
    [
        ("/v1/videos", {"control_type": "canny"}, [], "requires a control_reference"),
        (
            "/v1/videos/sync",
            {"control_type": "inpaint", "extra_params": '{"inpaint":{"control_strength":1}}'},
            ["mask"],
            "Unknown extra_params",
        ),
        ("/v1/videos/sync", {"control_type": "inpaint"}, ["source"], "requires mask_reference"),
        ("/v1/videos/sync", {"control_type": "inpaint"}, [], "requires mask_reference"),
        ("/v1/videos/sync", {}, ["mask"], "requires control_type"),
        ("/v1/videos/sync", {"control_type": "bogus"}, ["control"], "requires control_type"),
        (
            "/v1/videos/sync",
            {"control_type": "canny", "extra_params": '{"depth":{}}'},
            ["control"],
            "only the selected",
        ),
        (
            "/v1/videos/sync",
            {"control_type": "canny", "extra_params": '{"canny":{"control_path":"/secret"}}'},
            ["control"],
            "server-local",
        ),
        (
            "/v1/videos/sync",
            {"control_type": "inpaint", "extra_params": '{"inpaint":{"source_path":"/secret"}}'},
            ["mask"],
            "server-local",
        ),
        ("/v1/videos/sync", {"extra_params": '{"canny":{"control_path":"/secret"}}'}, [], "requires control_type"),
        (
            "/v1/videos/sync",
            {"control_type": "canny", "video_reference": '{"video_url":"https://example.com/a.mp4"}'},
            ["control"],
            "cannot be combined",
        ),
        (
            "/v1/videos/sync",
            {"control_type": "inpaint", "extra_params": '{"inpaint":true}'},
            ["mask"],
            "must be an object",
        ),
    ],
)
def test_h3_control_rejects_before_job_creation(endpoint, fields, roles, message, test_client, mocker):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    engine.controlnet_model_path = "/configured/control.safetensors"
    persist = mocker.spy(video_generation_helpers, "_persist_uploaded_control_reference")
    response = test_client.post(
        endpoint,
        data={"prompt": "Invalid.", **fields},
        files={f"{role}_reference": (f"{role}.mp4", b"unread", "video/mp4") for role in roles},
    )
    assert response.status_code == 400
    assert message in response.json()["detail"]
    persist.assert_not_called()
    assert engine.captured_prompt is None
    assert asyncio.run(stores.JOB_STORE.list_values()) == []


@pytest.mark.parametrize(("task", "accepted"), [("ref2va", True), ("t2va", False), (None, False)])
def test_h3_control_accepts_references_only_for_ref2va(task, accepted, test_client, mocker):
    """FastH3 Omni takes control as Ref2VA, which needs a reference; other tasks keep refusing references."""
    _mock_encode_video_bytes(mocker, b"controlled")
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    engine.controlnet_model_path = "/configured/control.safetensors"
    extra = {"canny": {"control_context_scale": 1.0}}
    if task is not None:
        extra["task"] = task
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "Controlled scene.", "control_type": "canny", "extra_params": json.dumps(extra)},
        files=[
            ("control_reference", ("hint.mp4", _make_test_video_bytes(), "video/mp4")),
            ("input_reference", ("ref.png", _make_test_image_bytes(), "image/png")),
        ],
    )
    if accepted:
        assert response.status_code == 200, response.text
        assert "control_path" in engine.captured_prompt["multi_modal_data"]["minimax_h3_control"]
    else:
        assert response.status_code == 400
        assert "outside task=ref2va" in response.json()["detail"]
        assert engine.captured_prompt is None


@pytest.mark.parametrize("strength", [-1, float("nan"), float("inf"), 10**1000, "1", True])
def test_h3_control_rejects_invalid_strength(strength, test_client):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    engine.controlnet_model_path = "/configured/control.safetensors"
    response = test_client.post(
        "/v1/videos/sync",
        data={
            "prompt": "Invalid.",
            "control_type": "inpaint",
            "extra_params": json.dumps({"inpaint": {"control_context_scale": strength}}),
        },
        files={"mask_reference": ("mask.png", b"unread", "image/png")},
    )
    assert response.status_code == 400
    assert "finite, non-negative" in response.json()["detail"]


def test_h3_control_requires_configured_checkpoint(test_client):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "MiniMaxH3Pipeline"
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "Missing weights.", "control_type": "inpaint"},
        files={"mask_reference": ("mask.png", b"unread", "image/png")},
    )
    assert response.status_code == 400
    assert "--controlnet-model-path" in response.json()["detail"]
    assert asyncio.run(stores.JOB_STORE.list_values()) == []


@pytest.mark.parametrize("role", ["source", "mask"])
def test_non_h3_model_rejects_inpaint_roles(role, test_client):
    test_client.app.state.openai_serving_video._engine_client.model_class_name = "Cosmos3OmniDiffusersPipeline"
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "Unsupported."},
        files={f"{role}_reference": ("media.mp4", b"unread", "video/mp4")},
    )
    assert response.status_code == 400
    assert "not supported" in response.json()["detail"]


@pytest.mark.parametrize(("endpoint", "bad_png_crc"), [("/v1/videos", False), ("/v1/videos/sync", True)])
def test_h3_corrupt_mask_releases_prior_source(endpoint, bad_png_crc, test_client, mocker):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    engine.controlnet_model_path = "/configured/control.safetensors"
    created = []
    original = video_generation_helpers.tempfile.mkstemp

    def track(*args, **kwargs):
        result = original(*args, **kwargs)
        created.append(result[1])
        return result

    mocker.patch.object(video_generation_helpers.tempfile, "mkstemp", side_effect=track)
    mask_bytes = b"corrupt"
    if bad_png_crc:
        # Keep a recognizable PNG but break IDAT verification inside Pillow.
        png = bytearray(_make_test_image_bytes())
        idat = png.index(b"IDAT")
        crc_offset = idat + 4 + int.from_bytes(png[idat - 4 : idat], "big")
        png[crc_offset] ^= 1
        mask_bytes = bytes(png)
    response = test_client.post(
        endpoint,
        data={"prompt": "Invalid mask.", "control_type": "inpaint"},
        files={
            "source_reference": ("source.mp4", _make_test_video_bytes(), "video/mp4"),
            "mask_reference": ("mask.png", mask_bytes, "image/png"),
        },
    )
    assert response.status_code == 400, response.text
    assert "Invalid conditioning media" in response.json()["detail"]
    assert created and all(not Path(path).exists() for path in created)
    assert asyncio.run(stores.JOB_STORE.list_values()) == []


@pytest.mark.parametrize(
    ("failure_stage", "error_type"), [("open", av.error.EOFError), ("decode", av.error.DecoderNotFoundError)]
)
def test_h3_ffmpeg_mask_failure_releases_all_uploads(failure_stage, error_type, test_client, mocker):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    engine.controlnet_model_path = "/configured/control.safetensors"
    payload = _make_test_video_bytes()
    created = []
    original_mkstemp = video_generation_helpers.tempfile.mkstemp
    original_open = av.open

    def track(*args, **kwargs):
        result = original_mkstemp(*args, **kwargs)
        created.append(result[1])
        return result

    @contextmanager
    def failing_decode(path, *args, **kwargs):
        with original_open(path, *args, **kwargs) as container:

            def decode(**decode_kwargs):
                yield next(container.decode(**decode_kwargs))
                raise error_type(1, "test mask decoder failure")

            yield SimpleNamespace(streams=container.streams, decode=decode)

    def open_media(path, *args, **kwargs):
        if Path(path).name.startswith("vllm_omni_mask_reference_"):
            if failure_stage == "open":
                raise error_type(1, "test mask decoder failure")
            return failing_decode(path, *args, **kwargs)
        return original_open(path, *args, **kwargs)

    mocker.patch.object(video_generation_helpers.tempfile, "mkstemp", side_effect=track)
    mocker.patch.object(av, "open", side_effect=open_media)
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "Invalid mask video.", "control_type": "canny"},
        files={
            "control_reference": ("hint.mp4", payload, "video/mp4"),
            "source_reference": ("source.mp4", payload, "video/mp4"),
            "mask_reference": ("mask.mp4", payload, "video/mp4"),
        },
    )
    assert response.status_code == 400, response.text
    assert "Invalid conditioning media" in response.json()["detail"]
    assert "test mask decoder failure" in response.json()["detail"]
    assert len(created) == 3 and all(not Path(path).exists() for path in created)
    assert engine.captured_prompt is None
    assert asyncio.run(stores.JOB_STORE.list_values()) == []


@pytest.mark.parametrize("endpoint", ["/v1/videos", "/v1/videos/sync"])
def test_h3_inpaint_generation_failure_releases_all_uploads(endpoint, test_client, mocker):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    engine.controlnet_model_path = "/configured/control.safetensors"
    paths: list[str] = []

    async def fail(request, *args, **kwargs):
        paths.extend(request._minimax_h3_control_media.values())
        assert len(paths) == 3 and all(Path(path).exists() for path in paths)
        raise RuntimeError("controlled failure")

    mocker.patch.object(OmniOpenAIServingVideo, "generate_video_bytes", side_effect=fail)
    response = test_client.post(
        endpoint,
        data={"prompt": "Fail.", "control_type": "canny"},
        files={
            "control_reference": ("hint.mp4", _make_test_video_bytes(), "video/mp4"),
            "source_reference": ("source.mp4", _make_test_video_bytes(), "video/mp4"),
            "mask_reference": ("mask.png", _make_test_image_bytes(), "image/png"),
        },
    )
    if endpoint.endswith("/sync"):
        assert response.status_code == 500
    else:
        assert response.status_code == 200
        _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.FAILED.value)
    assert len(paths) == 3 and all(not Path(path).exists() for path in paths)


def test_h3_inpaint_timeout_releases_uploads(test_client, mocker, monkeypatch):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    engine.controlnet_model_path = "/configured/control.safetensors"
    paths: list[str] = []
    cancelled = []

    async def block(request, *args, **kwargs):
        paths.extend(request._minimax_h3_control_media.values())
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    mocker.patch.object(OmniOpenAIServingVideo, "generate_video_bytes", side_effect=block)
    monkeypatch.setattr(api_server, "VIDEO_SYNC_TIMEOUT_S", 0.01)
    response = test_client.post(
        "/v1/videos/sync",
        data={"prompt": "Timeout.", "control_type": "inpaint"},
        files={
            "source_reference": ("source.mp4", _make_test_video_bytes(), "video/mp4"),
            "mask_reference": ("mask.png", _make_test_image_bytes(), "image/png"),
        },
    )
    assert response.status_code == 504
    assert cancelled == [True]
    assert len(paths) == 2 and all(not Path(path).exists() for path in paths)


@pytest.mark.parametrize("role", ["source", "mask"])
def test_h3_inpaint_upload_limit(role, test_client, monkeypatch):
    engine = test_client.app.state.openai_serving_video._engine_client
    engine.model_class_name = "MiniMaxH3Pipeline"
    engine.controlnet_model_path = "/configured/control.safetensors"
    monkeypatch.setattr(video_generation_helpers, "CONTROL_REFERENCE_MAX_BYTES", 3)
    files = {"mask_reference": ("mask.png", b"png", "image/png")}
    files[f"{role}_reference"] = (f"{role}.mp4", b"oversize", "video/mp4")
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "Too large.", "control_type": "inpaint"},
        files=files,
    )
    assert response.status_code == 400
    assert f"{role}_reference exceeds" in response.json()["detail"]
    assert asyncio.run(stores.JOB_STORE.list_values()) == []


def test_conditioning_validation_stops_at_frame_budget(mocker):
    class Frame:
        width = height = 16
        time = None

    class Container:
        streams = SimpleNamespace(video=[object()])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def decode(self, **kwargs):
            yield Frame()
            yield Frame()
            raise AssertionError("Decoder read beyond the validation prefix.")

    mocker.patch("av.open", return_value=Container())
    video_api_utils.validate_control_media_file("unused.mp4", max_frames=1)


def test_other_inpaint_capability_does_not_select_h3(test_client, mocker):
    mocker.patch.object(
        OmniOpenAIServingVideo,
        "supported_control_upload_types",
        new_callable=mocker.PropertyMock,
        return_value=frozenset({"inpaint"}),
    )
    response = test_client.post(
        "/v1/videos",
        data={"prompt": "Other model.", "control_type": "inpaint"},
        files={"mask_reference": ("mask.png", b"unread", "image/png")},
    )
    assert response.status_code == 400
    assert "not supported by this model" in response.json()["detail"]


@pytest.mark.parametrize("typed_stage", [False, True])
def test_h3_control_checkpoint_falls_back_to_resolved_stage(typed_stage):
    projection = {
        "model_class_name": "MiniMaxH3ModularPipeline",
        "controlnet_model_path": "/loaded/control.safetensors",
    }
    stage = (
        SimpleNamespace(stage_type="diffusion", diffusion_config=SimpleNamespace(**projection))
        if typed_stage
        else {"stage_type": "diffusion", "engine_args": projection}
    )
    handler = OmniOpenAIServingVideo.for_diffusion(
        SimpleNamespace(od_config=SimpleNamespace(model_class_name="MiniMaxH3ModularPipeline")),
        model_name="h3",
        stage_configs=[stage],
    )
    try:
        assert handler.controlnet_configured
    finally:
        handler.shutdown()


def test_h3_control_full_config_takes_precedence_over_stage():
    handler = OmniOpenAIServingVideo.for_diffusion(
        SimpleNamespace(od_config=SimpleNamespace(model_class_name="MiniMaxH3Pipeline", controlnet_model_path=None)),
        model_name="h3",
        stage_configs=[
            {
                "stage_type": "diffusion",
                "engine_args": {
                    "model_class_name": "MiniMaxH3Pipeline",
                    "controlnet_model_path": "/stale/control.safetensors",
                },
            }
        ],
    )
    try:
        assert not handler.controlnet_configured
    finally:
        handler.shutdown()


def test_h3_control_does_not_borrow_another_stage_checkpoint():
    handler = OmniOpenAIServingVideo.for_diffusion(
        SimpleNamespace(od_config=SimpleNamespace(model_class_name="MiniMaxH3Pipeline")),
        model_name="h3",
        stage_configs=[
            {
                "stage_type": "diffusion",
                "engine_args": {
                    "model_class_name": "AnotherPipeline",
                    "controlnet_model_path": "/other/control.safetensors",
                },
            }
        ],
    )
    try:
        assert not handler.controlnet_configured
    finally:
        handler.shutdown()


@pytest.mark.parametrize("route", ["/v1/videos", "/v1/videos/sync"])
@pytest.mark.parametrize("explicit", [False, True], ids=["inherit", "override-zero"])
def test_video_routes_inherit_engine_defaults(test_client, mocker: MockerFixture, route: str, explicit: bool) -> None:
    _mock_encode_video_bytes(mocker)
    engine = test_client.app.state.openai_serving_video._engine_client
    defaults = OmniDiffusionSamplingParams(
        num_inference_steps=4,
        guidance_scale=3.0,
        seed=42,
        extra_args={"stage_default": "keep"},
    )
    engine.default_sampling_params_list = [defaults]
    for override in (explicit, False):
        payload = {"prompt": "a cat", "fps": "8"}
        if override:
            payload.update(guidance_scale="0", seed="0")
        response = test_client.post(route, data=payload)
        assert response.status_code == 200, response.text
        if route == "/v1/videos":
            _wait_for_status(test_client, response.json()["id"], VideoGenerationStatus.COMPLETED.value)
        params = engine.captured_sampling_params_list[0]
        assert params.num_inference_steps == 4
        assert params.guidance_scale == (0.0 if override else 3.0)
        assert params.seed == (0 if override else 42)
        assert params.extra_args["stage_default"] == "keep"
        params.extra_args["stage_default"] = "mutated"
    assert defaults.extra_args == {"stage_default": "keep"}


@pytest.mark.asyncio
async def test_repeated_video_delete_allows_pending_cleanup_to_finish(monkeypatch):
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleaned = asyncio.Event()

    async def work():
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cleanup_started.set()
            await release_cleanup.wait()
            cleaned.set()
            raise

    monkeypatch.setattr(api_server, "VIDEO_ABORT_TIMEOUT_S", 0.01)
    monkeypatch.setattr(api_server, "VIDEO_DELETE_TIMEOUT_S", 0.01)
    job = VideoResponse(model="test-model", prompt="Slow cleanup", status=VideoGenerationStatus.IN_PROGRESS)
    await stores.JOB_STORE.upsert(job.id, job)
    task = asyncio.create_task(work())
    await asyncio.sleep(0)
    await stores.JOB_TASKS.upsert(job.id, task)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(openai_serving_video=BlockingVideoHandler())))
    try:
        # A timed-out DELETE can be retried while output cleanup is still running.
        for _ in range(2):
            with pytest.raises(HTTPException) as pending:
                await api_server.delete_video(job.id, request)
            assert pending.value.status_code == 409
            assert cleanup_started.is_set()
            assert not task.done()
        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cleaned.is_set()
        assert (await api_server.delete_video(job.id, request)).deleted
    finally:
        release_cleanup.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
