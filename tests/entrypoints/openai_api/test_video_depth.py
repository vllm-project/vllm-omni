# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for the ``/v1/videos/depth`` endpoint with a fake engine."""

import io
import os
from argparse import Namespace
from http import HTTPStatus
from types import SimpleNamespace

import av
import numpy as np
import pybase64 as base64
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from vllm.entrypoints.openai.models.protocol import BaseModelPath

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.engine.omni_engine_base import _derive_supported_tasks
from vllm_omni.entrypoints.openai.api_server import router
from vllm_omni.entrypoints.openai.models.serving import _DiffusionServingModels
from vllm_omni.errors import OmniClientError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

FRAMES, HEIGHT, WIDTH = 3, 5, 7


def _depth() -> np.ndarray:
    """A left-to-right ramp from 1 to 3 that brightens from frame to frame; odd sides exercise padding."""
    ramp = np.linspace(1.0, 2.0, WIDTH, dtype=np.float32)[None, None, :]
    frames = np.arange(FRAMES, dtype=np.float32)[:, None, None] * 0.5
    return np.broadcast_to(ramp + frames, (FRAMES, HEIGHT, WIDTH)).astype(np.float16)


def _cameras() -> dict:
    """Frame 0 at the origin, each later frame one unit further along x; float64 arrays as the pipeline returns."""
    extrinsics = np.tile(np.eye(3, 4), (FRAMES, 1, 1))
    extrinsics[:, 0, 3] = np.arange(FRAMES)
    intrinsics = np.tile(np.array([[6.5, 0, WIDTH / 2], [0, 5.25, HEIGHT / 2], [0, 0, 1]]), (FRAMES, 1, 1))
    return {"convention": "opencv_world_to_camera", "intrinsics": intrinsics, "extrinsics": extrinsics}


class FakeVideoDepthEngine:
    """An engine stand-in that records the request and yields one ``video_depth`` payload or raises ``error``."""

    def __init__(
        self,
        model_class_name: str = "VideoDepthAnythingPipeline",
        extra_payload: dict | None = None,
        error: OmniClientError | None = None,
    ):
        """Serve ``model_class_name``; add ``extra_payload`` to the payload, or fail every request with ``error``."""
        self.od_config = SimpleNamespace(model_class_name=model_class_name, supports_multimodal_inputs=False)
        self.extra_payload = extra_payload or {}
        self.error = error
        self.captured_prompt: dict | None = None
        self.captured_sampling_params_list: list | None = None
        self.video_bytes: bytes | None = None

    def get_diffusion_od_config(self):
        return self.od_config

    async def generate(self, prompt, request_id, sampling_params_list=None, **kwargs):
        """Record the request and the uploaded bytes, then yield the depth payload or raise ``error``."""
        self.captured_prompt = prompt
        self.captured_sampling_params_list = sampling_params_list
        with open(prompt["multi_modal_data"]["video"], "rb") as f:
            self.video_bytes = f.read()
        if self.error is not None:
            raise self.error
        payload = {"depth": _depth(), "fps": 24.0, "width": WIDTH, "height": HEIGHT, "num_frames": FRAMES}
        yield SimpleNamespace(multimodal_output={"video_depth": {**payload, "metric": False, **self.extra_payload}})


def _client(engine) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = engine
    app.state.diffusion_engine = engine
    config = StageConfigFactory.create_typed_default_diffusion(
        "test-model", {"model_class_name": engine.od_config.model_class_name}
    )
    app.state.stage_configs = config.stage_configs
    app.state.supported_tasks = _derive_supported_tasks(config.stage_configs)
    assert "x2v" not in app.state.supported_tasks
    app.state.openai_serving_models = _DiffusionServingModels(
        [BaseModelPath(name="depth-anything/Video-Depth-Anything-Small", model_path="vda")]
    )
    app.state.args = Namespace(default_sampling_params=None, max_generated_image_size=None)
    return TestClient(app)


def _decode(video: str, format: str) -> list[np.ndarray]:
    with av.open(io.BytesIO(base64.b64decode(video))) as container:
        return [frame.to_ndarray(format=format) for frame in container.decode(video=0)]


def test_video_depth_returns_a_normalized_depth_video_and_cleans_up_the_upload():
    """A default request renders the depth video, forwards the options and leaves optional fields empty.

    The worker is told not to return confidence, which only ``return_depth`` uses.
    """
    engine = FakeVideoDepthEngine()
    response = _client(engine).post(
        "/v1/videos/depth",
        files={"video": ("clip.mp4", b"fake video bytes", "video/mp4")},
        data={"input_size": "392", "max_res": "960"},
    )
    assert response.status_code == HTTPStatus.OK, response.text
    body = response.json()
    assert (body["width"], body["height"], body["num_frames"], body["fps"]) == (WIDTH, HEIGHT, FRAMES, 24.0)
    assert body["metric"] is False and (body["depth_min"], body["depth_max"]) == (1.0, 3.0)
    assert body["depth"] is None
    assert body["inverse"] is None and body["frame_indices"] is None and body["cameras"] is None
    # Normalized over the whole video: frame 0 starts black, frame 2 ends white; the odd edge is cropped back.
    frames = [frame[:HEIGHT, :WIDTH] for frame in _decode(body["video"], "gray")]
    assert len(frames) == FRAMES
    assert frames[0][:, 0].max() < 40 and frames[2][:, -1].min() > 215
    assert frames[1].mean() > frames[0].mean()

    assert engine.captured_sampling_params_list is not None and engine.captured_prompt is not None
    assert engine.captured_sampling_params_list[0].extra_args == {
        "input_size": 392,
        "max_res": 960,
        "return_confidence": False,
    }
    assert engine.video_bytes == b"fake video bytes"
    assert not os.path.exists(engine.captured_prompt["multi_modal_data"]["video"])


def test_video_depth_returns_raw_depth_and_a_colored_video_on_request():
    """``return_depth`` adds the NPZ, holding only ``depth`` for a model without confidence."""
    response = _client(FakeVideoDepthEngine()).post(
        "/v1/videos/depth",
        files={"video": ("clip.mp4", b"x", "video/mp4")},
        data={"colormap": "inferno", "return_depth": "true"},
    )
    assert response.status_code == HTTPStatus.OK, response.text
    body = response.json()
    with np.load(io.BytesIO(base64.b64decode(body["depth"]))) as archive:
        assert archive.files == ["depth"]
        np.testing.assert_array_equal(archive["depth"], _depth())
    # Inferno runs from near-black to pale yellow: the far end is dark, the near end bright and warm.
    # Chroma is subsampled on this tiny frame, so compare column means.
    first, last = (frame[:HEIGHT, :WIDTH].astype(float) for frame in _decode(body["video"], "rgb24")[::2])
    assert first[:, 0].sum(axis=-1).mean() < 60 and last[:, -1].sum(axis=-1).mean() > 500
    assert last[:, -1, 0].mean() > last[:, -1, 2].mean()


def test_video_depth_returns_cameras_confidence_and_the_sampled_frames():
    """A multi-view model reports the frames it sampled, their cameras and a confidence map per depth map.

    The depth video plays the sampled frames at the sampled rate, and the
    worker is asked for confidence because the raw maps are requested.
    """
    confidence = (_depth() + 1).astype(np.float16)
    engine = FakeVideoDepthEngine(
        "DepthAnything3Pipeline",
        extra_payload={
            "fps": 6.0,
            "frame_indices": [0, 4, 8],
            "inverse": False,
            "conf": confidence,
            "cameras": _cameras(),
        },
    )
    response = _client(engine).post(
        "/v1/videos/depth",
        files={"video": ("clip.mp4", b"x", "video/mp4")},
        data={"frame_stride": "4", "return_depth": "true"},
    )
    assert response.status_code == HTTPStatus.OK, response.text
    body = response.json()
    assert engine.captured_sampling_params_list is not None
    assert engine.captured_sampling_params_list[0].extra_args == {"frame_stride": 4, "return_confidence": True}
    assert (body["num_frames"], body["fps"], body["frame_indices"]) == (FRAMES, 6.0, [0, 4, 8])
    assert body["metric"] is False and body["inverse"] is False
    with av.open(io.BytesIO(base64.b64decode(body["video"]))) as container:
        assert float(container.streams.video[0].average_rate) == 6.0
    cameras = body["cameras"]
    assert cameras["convention"] == "opencv_world_to_camera"
    assert np.shape(cameras["intrinsics"]) == (FRAMES, 3, 3) and np.shape(cameras["extrinsics"]) == (FRAMES, 3, 4)
    assert cameras["extrinsics"][0] == [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    assert [frame[0][3] for frame in cameras["extrinsics"]] == [0.0, 1.0, 2.0]
    assert cameras["intrinsics"][1] == [[6.5, 0.0, 3.5], [0.0, 5.25, 2.5], [0.0, 0.0, 1.0]]
    with np.load(io.BytesIO(base64.b64decode(body["depth"]))) as archive:
        assert archive.files == ["depth", "conf"]
        np.testing.assert_array_equal(archive["depth"], _depth())
        np.testing.assert_array_equal(archive["conf"], confidence)
        assert archive["conf"].dtype == np.float16


def test_video_depth_surfaces_the_pipeline_rejecting_an_option_as_400():
    """Options such as frame_stride are validated by the served pipeline, not by the endpoint."""
    message = "Video Depth Anything estimates depth for every frame and does not support frame_stride"
    engine = FakeVideoDepthEngine(error=OmniClientError(message))
    response = _client(engine).post(
        "/v1/videos/depth", files={"video": ("clip.mp4", b"x", "video/mp4")}, data={"frame_stride": "2"}
    )
    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert message in response.text
    assert engine.captured_prompt is not None
    assert not os.path.exists(engine.captured_prompt["multi_modal_data"]["video"])


@pytest.mark.parametrize(
    ("files", "data", "message"),
    [
        (None, {}, "Upload the input 'video'"),
        ({"video": ("clip.mp4", b"x", "video/mp4")}, {"colormap": "jet"}, "colormap must be one of"),
    ],
)
def test_video_depth_rejects_bad_requests(files, data, message):
    response = _client(FakeVideoDepthEngine()).post("/v1/videos/depth", files=files, data=data)
    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert message in response.text


def test_video_depth_is_rejected_for_models_without_support():
    response = _client(FakeVideoDepthEngine(model_class_name="Sam3VideoModel")).post(
        "/v1/videos/depth", files={"video": ("clip.mp4", b"x", "video/mp4")}
    )
    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert "does not support video depth" in response.text


@pytest.mark.parametrize(
    "model", [None, "auto", "depth-anything/Video-Depth-Anything-Small", "depth-alias", "missing-model"]
)
def test_video_depth_served_model_names(model):
    engine = FakeVideoDepthEngine()
    client = _client(engine)
    client.app.state.openai_serving_models.base_model_paths.append(BaseModelPath(name="depth-alias", model_path="vda"))
    data = {} if model is None else {"model": model}
    response = client.post("/v1/videos/depth", files={"video": ("clip.mp4", b"video input", "video/mp4")}, data=data)
    if model == "missing-model":
        assert response.status_code == HTTPStatus.BAD_REQUEST
        assert "Model mismatch" in response.text
        assert engine.captured_prompt is None
    else:
        assert response.status_code == HTTPStatus.OK, response.text
        assert len(_decode(response.json()["video"], "gray")) == FRAMES
        assert engine.video_bytes == b"video input"
        assert engine.captured_prompt is not None
        assert not os.path.exists(engine.captured_prompt["multi_modal_data"]["video"])
