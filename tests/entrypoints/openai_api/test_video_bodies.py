# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for the ``/v1/videos/bodies`` endpoint with a fake engine."""

import io
import json
import os
import subprocess
import sys
from argparse import Namespace
from collections.abc import AsyncIterator
from dataclasses import dataclass
from http import HTTPStatus

import numpy as np
import pybase64 as base64
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from vllm.entrypoints.openai.models.protocol import BaseModelPath

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.diffusion.models.sam3d_body import inputs
from vllm_omni.diffusion.models.sam3d_body.payload import VideoBodiesPayload
from vllm_omni.entrypoints.openai.api_server import router
from vllm_omni.entrypoints.openai.models.serving import _DiffusionServingModels
from vllm_omni.entrypoints.openai.video.bodies import helpers
from vllm_omni.entrypoints.openai.video.segmentation.helpers import build_video_segmentation_response

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

WIDTH, HEIGHT = 6, 4
VERTICES, FACES = 5, 2
INTRINSICS = [[10.0, 0.0, 3.0], [0.0, 10.0, 2.0], [0.0, 0.0, 1.0]]


def _rle(mask: np.ndarray) -> list[int]:
    """Encode a mask as COCO uncompressed RLE counts."""
    flat = mask.flatten(order="F").astype(np.uint8)
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(flat)) + 1, [flat.size]])
    counts = np.diff(bounds).tolist()
    return [0, *counts] if flat[0] else counts


def _frames() -> list[dict]:
    """Return a request: person 0 on frames 0 and 2, person 4 on frame 2, frame 1 listed without people."""
    return [
        {"frame_index": 0, "instances": [{"id": 0, "box": [1.0, 0.0, 4.0, 3.0]}]},
        {"frame_index": 1, "instances": []},
        {
            "frame_index": 2,
            "instances": [{"id": 0, "box": [1.0, 0.0, 4.0, 3.0]}, {"id": 4, "box": [0.5, 1.0, 2.5, 3.0]}],
        },
    ]


def _payload(frames: list[dict], with_vertices: bool) -> VideoBodiesPayload:
    """Return what the pipeline returns for ``frames``: one body per instance, with consistent projections."""
    rows = [(frame["frame_index"], instance) for frame in frames for instance in frame["instances"]]
    count = len(rows)
    rng = np.random.default_rng(0)
    keypoints_3d = rng.standard_normal((count, 70, 3)).astype(np.float32) * 0.5
    translation = (
        np.tile(np.array([[0.1, 0.2, 5.0]], np.float32), (count, 1)) + np.arange(count, dtype=np.float32)[:, None]
    )
    points = keypoints_3d + translation[:, None]
    keypoints_2d = (points[..., :2] / points[..., 2:] * 10.0 + np.array([3.0, 2.0])).astype(np.float32)
    payload: VideoBodiesPayload = {
        "width": WIDTH,
        "height": HEIGHT,
        "fps": 24.0,
        "num_frames": 3,
        "frames": [frame["frame_index"] for frame in frames],
        "frame_index": np.array([index for index, _ in rows], np.int32),
        "id": np.array([instance["id"] for _, instance in rows], np.int32),
        "box": np.array([instance["box"] for _, instance in rows], np.float32).reshape(count, 4),
        "focal_length": np.full(count, 10.0, np.float32),
        "camera_translation": translation,
        "keypoints_3d": keypoints_3d,
        "keypoints_2d": keypoints_2d,
        "global_rotation": np.full((count, 3), 0.1, np.float32),
        "body_pose": np.zeros((count, 133), np.float32),
        "hand_pose": np.zeros((count, 108), np.float32),
        "shape": np.ones((count, 45), np.float32),
        "scale": np.zeros((count, 28), np.float32),
    }
    if with_vertices:
        payload["vertices"] = rng.standard_normal((count, VERTICES, 3)).astype(np.float16)
        payload["faces"] = np.arange(FACES * 3, dtype=np.int32).reshape(FACES, 3)
    return payload


@dataclass
class _OdConfig:
    """The part of the diffusion config the route reads."""

    model_class_name: str
    supports_multimodal_inputs: bool = False


@dataclass
class _EngineOutput:
    """The part of an engine result the route reads."""

    multimodal_output: dict[str, VideoBodiesPayload]


class FakeVideoBodiesEngine:
    """An engine that records the request and answers with ``_payload`` for its frames."""

    def __init__(self, model_class_name: str = "Sam3DBodyPipeline"):
        """Serve ``model_class_name`` and start with nothing captured."""
        self.od_config = _OdConfig(model_class_name)
        self.captured_prompt: dict | None = None
        self.captured_extra_args: dict | None = None
        self.video_bytes: bytes | None = None

    def get_diffusion_od_config(self) -> _OdConfig:
        """Return the served model's config."""
        return self.od_config

    async def generate(
        self, prompt: dict, request_id: str, sampling_params_list: list | None = None, **kwargs: object
    ) -> AsyncIterator[_EngineOutput]:
        """Record the prompt, the ``extra_args`` and the uploaded bytes, then yield one result."""
        assert sampling_params_list is not None
        self.captured_prompt = prompt
        extra_args = self.captured_extra_args = sampling_params_list[0].extra_args
        with open(prompt["multi_modal_data"]["video"], "rb") as f:
            self.video_bytes = f.read()
        payload = _payload(extra_args["frames"], extra_args["return_vertices"])
        yield _EngineOutput(multimodal_output={"video_bodies": payload})


def _client(engine: FakeVideoBodiesEngine) -> TestClient:
    """Mount the router on an app that serves ``engine``."""
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = engine
    app.state.diffusion_engine = engine
    config = StageConfigFactory.create_typed_default_diffusion(
        "test-model", {"model_class_name": engine.od_config.model_class_name}
    )
    app.state.stage_configs = config.stage_configs
    app.state.openai_serving_models = _DiffusionServingModels(
        [BaseModelPath(name="facebook/sam-3d-body-dinov3", model_path="sam3d-body")]
    )
    app.state.args = Namespace(default_sampling_params=None, max_generated_image_size=None)
    return TestClient(app)


VIDEO = {"video": ("clip.mp4", b"fake video bytes", "video/mp4")}


def test_video_bodies_returns_bodies_per_frame_and_cleans_up_the_upload():
    """The response groups bodies by frame, keeps float32 values exactly and follows the documented projection."""
    engine = FakeVideoBodiesEngine()
    response = _client(engine).post(
        "/v1/videos/bodies", files=VIDEO, data={"frames": json.dumps(_frames()), "intrinsics": json.dumps(INTRINSICS)}
    )
    assert response.status_code == HTTPStatus.OK, response.text
    body = response.json()
    assert (body["width"], body["height"], body["num_frames"], body["fps"]) == (WIDTH, HEIGHT, 3, 24.0)
    assert body["model"] == "facebook/sam-3d-body-dinov3" and body["vertices"] is None
    assert len(body["keypoint_names"]) == 70 and body["keypoint_names"][:2] == ["nose", "left-eye"]
    assert [13, 11] in body["skeleton"] and "meters" in body["convention"]
    assert [frame["frame_index"] for frame in body["frames"]] == [0, 1, 2]
    assert [[person["id"] for person in frame["bodies"]] for frame in body["frames"]] == [[0], [], [0, 4]]

    expected = _payload(_frames(), with_vertices=False)
    person = body["frames"][2]["bodies"][1]
    assert person["box"] == [0.5, 1.0, 2.5, 3.0] and person["focal_length"] == 10.0
    assert {name: len(person[name]) for name in ("keypoints_3d", "keypoints_2d", "body_pose", "hand_pose")} == {
        "keypoints_3d": 70,
        "keypoints_2d": 70,
        "body_pose": 133,
        "hand_pose": 108,
    }
    assert (len(person["global_rotation"]), len(person["shape"]), len(person["scale"])) == (3, 45, 28)
    for name in ("keypoints_3d", "keypoints_2d", "camera_translation"):
        np.testing.assert_array_equal(np.array(person[name], np.float32), expected[name][2])
    assert person["global_rotation"] == [0.1, 0.1, 0.1]
    points = np.array(person["keypoints_3d"]) + np.array(person["camera_translation"])
    projected = (np.array(INTRINSICS) @ (points / points[:, 2:]).T).T[:, :2]
    np.testing.assert_allclose(person["keypoints_2d"], projected, atol=1e-5)

    assert engine.captured_prompt is not None and engine.captured_extra_args is not None
    assert engine.captured_extra_args == {
        "frames": _frames(),
        "intrinsics": INTRINSICS,
        "use_masks": True,
        "return_vertices": False,
    }
    assert engine.video_bytes == b"fake video bytes"
    assert not os.path.exists(engine.captured_prompt["multi_modal_data"]["video"])


def test_video_bodies_takes_the_frames_of_a_video_segmentation_response():
    """SAM 3 -> SAM 3D Body: the tracked instances are passed on unchanged, as a file part."""
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[1:4, 2:5] = True
    segmentation = build_video_segmentation_response(
        {
            "width": WIDTH,
            "height": HEIGHT,
            "num_frames": 2,
            "fps": 24.0,
            "objects": {3: "person"},
            "frames": [
                {"object_ids": [3], "scores": [0.9], "boxes": [[2.0, 1.0, 4.0, 3.0]], "rle": [_rle(mask)]},
                {"object_ids": [], "scores": [], "boxes": [], "rle": []},
            ],
        },
        "facebook/sam3",
        include_mask_videos=False,
    )
    frames = json.loads(segmentation.model_dump_json())["frames"]
    engine = FakeVideoBodiesEngine()
    response = _client(engine).post(
        "/v1/videos/bodies",
        files={**VIDEO, "frames": ("frames.json", json.dumps(frames).encode(), "application/json")},
        data={"use_masks": "false"},
    )
    assert response.status_code == HTTPStatus.OK, response.text
    assert engine.captured_extra_args == {"frames": frames, "use_masks": False, "return_vertices": False}
    [prompt] = inputs.parse_frames(engine.captured_extra_args["frames"])[0]
    assert (prompt.id, prompt.box) == (3, (2.0, 1.0, 4.0, 3.0))
    assert prompt.mask_counts is not None
    np.testing.assert_array_equal(inputs.decode_rle(prompt.mask_counts, HEIGHT, WIDTH), mask)
    body = response.json()
    assert [[person["id"] for person in frame["bodies"]] for frame in body["frames"]] == [[3], []]


def test_video_bodies_returns_meshes_on_request():
    """The meshes come as an NPZ with float16 vertices, the faces and the body each mesh belongs to."""
    response = _client(FakeVideoBodiesEngine()).post(
        "/v1/videos/bodies", files=VIDEO, data={"frames": json.dumps(_frames()), "return_vertices": "true"}
    )
    assert response.status_code == HTTPStatus.OK, response.text
    expected = _payload(_frames(), with_vertices=True)
    with np.load(io.BytesIO(base64.b64decode(response.json()["vertices"]))) as archive:
        assert sorted(archive.files) == ["faces", "frame_index", "id", "vertices"]
        assert archive["vertices"].dtype == np.float16 and archive["vertices"].shape == (3, VERTICES, 3)
        np.testing.assert_array_equal(archive["vertices"], expected["vertices"])
        np.testing.assert_array_equal(archive["faces"], expected["faces"])
        assert archive["frame_index"].tolist() == [0, 2, 2] and archive["id"].tolist() == [0, 0, 4]


def test_video_bodies_reports_frames_without_people():
    """A listed frame without instances comes back with no bodies."""
    frames = [{"frame_index": 5, "instances": []}]
    response = _client(FakeVideoBodiesEngine()).post(
        "/v1/videos/bodies", files=VIDEO, data={"frames": json.dumps(frames)}
    )
    assert response.status_code == HTTPStatus.OK, response.text
    assert response.json()["frames"] == [{"frame_index": 5, "bodies": []}]


@pytest.mark.parametrize(
    ("files", "data", "message"),
    [
        (None, {"frames": json.dumps(_frames())}, "Upload the input 'video'"),
        (VIDEO, {}, "Provide 'frames'"),
        (VIDEO, {"frames": " "}, "Provide 'frames'"),
        (VIDEO, {"frames": "[{"}, "'frames' must be valid JSON"),
        (VIDEO, {"frames": "{}"}, "frames must be a non-empty list"),
        (VIDEO, {"frames": '[{"frame_index": 0, "instances": [{"id": 0, "box": [3, 0, 1, 2]}]}]'}, "x0 <= x1"),
        (
            VIDEO,
            {"frames": '[{"frame_index": 0, "instances": [{"id": 4294967296, "box": [0, 0, 1, 2]}]}]'},
            "does not fit in 32 bits",
        ),
        (
            VIDEO,
            {"frames": '[{"frame_index": 0, "instances": [{"id": 0, "box": [0, 0, 1e30, 1e30]}]}]'},
            "beyond 1e+06 pixels",
        ),
        (
            VIDEO,
            {"frames": '[{"frame_index": 0, "instances": [{"id": 0, "box": [0, 0, 1, 2], "mask": {"size": [2, 2]}}]}]'},
            "COCO uncompressed RLE",
        ),
        (VIDEO, {"frames": json.dumps(_frames()), "intrinsics": "[[1, 0"}, "'intrinsics' must be valid JSON"),
        (VIDEO, {"frames": json.dumps(_frames()), "intrinsics": "[[10, 0, 3], [0, 10, 2]]"}, "3x3 matrix"),
        (VIDEO, {"frames": json.dumps(_frames()), "intrinsics": json.dumps({"0": INTRINSICS})}, "missing for frame 1"),
        (
            VIDEO,
            {"frames": json.dumps(_frames()), "intrinsics": "[[1e300, 0, 3], [0, 1e300, 2], [0, 0, 1]]"},
            "pinhole matrix",
        ),
        (
            VIDEO,
            {"frames": json.dumps(_frames()), "intrinsics": f'{{"0": {INTRINSICS}, "00": {INTRINSICS}}}'},
            "list frame 0 more than once",
        ),
        (VIDEO, {"frames": json.dumps(_frames()), "model": "other-model"}, "Model mismatch"),
        (
            VIDEO,
            {"frames": '[{"frame_index": 0, "instances": [{"id": 0, "box": [0, 0, 1' + "0" * 400 + ", 2]}]}]"},
            "box must be [x0, y0, x1, y1]",
        ),
        (
            VIDEO,
            {"frames": json.dumps(_frames()), "intrinsics": "[[1" + "0" * 400 + ", 0, 3], [0, 10, 2], [0, 0, 1]]"},
            "3x3 matrix",
        ),
        (VIDEO, {"frames": "[" * 100000 + "]" * 100000}, "'frames' is nested too deeply"),
        (
            VIDEO,
            {"frames": json.dumps(_frames()), "intrinsics": "[" * 100000 + "]" * 100000},
            "'intrinsics' is nested too deeply",
        ),
    ],
)
def test_video_bodies_rejects_bad_requests(files, data, message):
    """Invalid requests answer 400 with the reason and never reach the engine."""
    engine = FakeVideoBodiesEngine()
    response = _client(engine).post("/v1/videos/bodies", files=files, data=data)
    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert message in response.text
    assert engine.captured_prompt is None


def test_video_bodies_caps_instances_and_meshes(monkeypatch):
    """The instance cap, the lower cap with meshes and the JSON file size limit answer 400."""
    monkeypatch.setattr(inputs, "MAX_BODIES", 2)
    client = _client(FakeVideoBodiesEngine())
    response = client.post("/v1/videos/bodies", files=VIDEO, data={"frames": json.dumps(_frames())})
    assert response.status_code == HTTPStatus.BAD_REQUEST and "at most 2 person instances" in response.text
    monkeypatch.setattr(inputs, "MAX_BODIES", 3)
    monkeypatch.setattr(inputs, "MAX_BODIES_WITH_VERTICES", 2)
    assert client.post("/v1/videos/bodies", files=VIDEO, data={"frames": json.dumps(_frames())}).status_code == 200
    response = client.post(
        "/v1/videos/bodies", files=VIDEO, data={"frames": json.dumps(_frames()), "return_vertices": "true"}
    )
    assert response.status_code == HTTPStatus.BAD_REQUEST and "meshes of at most 2 person instances" in response.text
    monkeypatch.setattr(helpers, "VIDEO_BODIES_MAX_JSON_BYTES", 2 * 1024 * 1024)
    padded = json.dumps(_frames()).encode() + b" " * (2 * 1024 * 1024)
    response = client.post("/v1/videos/bodies", files={**VIDEO, "frames": ("frames.json", padded, "application/json")})
    assert response.status_code == HTTPStatus.BAD_REQUEST and "frames exceeds the 2 MiB size limit" in response.text


def test_video_bodies_is_rejected_for_models_without_support():
    """A model that does not declare the capability answers 400."""
    response = _client(FakeVideoBodiesEngine(model_class_name="Sam3VideoModel")).post(
        "/v1/videos/bodies", files=VIDEO, data={"frames": json.dumps(_frames())}
    )
    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert "does not support 3D body estimation" in response.text


def test_api_server_imports_without_the_sam_licensed_package():
    """The shared API server does not load the SAM-licensed code at import time."""
    code = (
        "import importlib.abc, sys\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.startswith('vllm_omni.diffusion.models.sam3d_body.sam_licensed'):\n"
        "            raise ImportError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import vllm_omni.entrypoints.openai.api_server\n"
        "assert not any(m.startswith('vllm_omni.diffusion.models.sam3d_body.sam_licensed') for m in sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
