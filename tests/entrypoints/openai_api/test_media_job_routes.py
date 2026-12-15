# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import io
import sys
import time
import zipfile
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from starlette.responses import Response
from vllm.entrypoints.serve.engine.protocol import ErrorResponse

from vllm_omni.entrypoints.openai import api_server, generation_jobs, stores
from vllm_omni.entrypoints.openai.protocol.jobs import MediaJobResponse
from vllm_omni.entrypoints.openai.protocol.videos import VideoResponse
from vllm_omni.entrypoints.openai.storage import LocalStorageManager
from vllm_omni.entrypoints.openai.stores import AsyncDictStore, TaskRegistry
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
_generate_images = api_server._generate_images


@pytest.fixture
def client(tmp_path, monkeypatch):
    store = AsyncDictStore()
    monkeypatch.setattr(stores, "JOB_STORE", store)
    monkeypatch.setattr(stores, "JOB_TASKS", TaskRegistry())
    storage = LocalStorageManager(str(tmp_path))
    monkeypatch.setattr(generation_jobs, "STORAGE_MANAGER", storage)
    monkeypatch.setattr(api_server, "STORAGE_MANAGER", storage)
    app = FastAPI()
    app.include_router(api_server.router)
    app.state.api_server_count = 1
    app.state.supported_tasks = ("x2i",)
    app.state.engine_client = SimpleNamespace(abort=AsyncMock())
    app.state.stage_configs = [SimpleNamespace(stage_type="diffusion")]
    app.state.args = SimpleNamespace(max_generated_image_size=1024 * 1024)
    app.state.openai_serving_models = SimpleNamespace(base_model_paths=[SimpleNamespace(name="test")])
    app.state.openai_serving_speech = SimpleNamespace(
        _diffusion_mode=False,
        _check_model=AsyncMock(return_value=None),
        _validate_speech_sample_rate=lambda request: None,
    )
    monkeypatch.setattr(
        api_server,
        "_get_engine_and_model",
        lambda request: (
            request.app.state.engine_client,
            "test",
            request.app.state.stage_configs,
        ),
    )

    async def images(request, raw_request, context):
        await asyncio.sleep(0.01)
        await context.mark_started()
        return api_server._image_json_response(
            api_server._build_image_generation_response(
                images=[Image.new("RGB", (8, 8))] * request.n,
                request=request,
                stage_durations=None,
                peak_memory_mb=0.0,
            )
        )

    async def speech(request, raw_request, *, job_context):
        await asyncio.sleep(0.01)
        await job_context.mark_started()
        return Response(b"audio-bytes", media_type="audio/pcm", headers={"X-Audio-Sample-Rate": "24000"})

    monkeypatch.setattr(api_server, "_generate_images", images)
    app.state.openai_serving_speech.create_speech = speech
    with TestClient(app) as test_client:
        yield test_client


def wait_for_job(client, base, job_id):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        response = client.get(f"{base}/{job_id}")
        value = response.json()
        if value["status"] in {"completed", "failed"}:
            return response
        time.sleep(0.01)
    pytest.fail("Media job did not reach a terminal state")


@pytest.mark.parametrize("count", [1, 2])
def test_image_job_http_flow(client, count):
    base = "/v1/images/jobs"
    submitted = client.post(base, json={"prompt": "robot", "n": count, "response_format": "file"})
    assert submitted.status_code == 200
    assert submitted.json()["status"] == "queued"
    job_id = submitted.json()["id"]
    result = wait_for_job(client, base, job_id)
    assert result.json()["status"] == "completed"
    download = client.get(f"{base}/{job_id}/content")
    assert download.status_code == 200
    if count == 1:
        assert download.headers["content-type"] == "image/png"
        assert Image.open(io.BytesIO(download.content)).size == (8, 8)
    else:
        assert download.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
            assert len(archive.namelist()) == count
    assert client.get(base).json()["data"][0]["id"] == job_id
    assert client.delete(f"{base}/{job_id}").json()["deleted"]
    assert client.get(f"{base}/{job_id}").status_code == 404


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("without_orjson", [False, True])
@pytest.mark.parametrize("explicit_format", [False, True])
def test_image_job_json_result(client, monkeypatch, count, without_orjson, explicit_format):
    if without_orjson:
        monkeypatch.setitem(sys.modules, "orjson", None)
    base = "/v1/images/jobs"
    body = {"prompt": "robot", "n": count}
    if explicit_format:
        body["response_format"] = "b64_json"
    submitted = client.post(base, json=body)
    assert submitted.status_code == 200
    job_id = submitted.json()["id"]
    result = wait_for_job(client, base, job_id)
    assert result.json()["status"] == "completed", result.text
    assert result.json()["file_name"].endswith(".json")
    assert result.json()["media_type"] == "application/json"
    download = client.get(f"{base}/{job_id}/content")
    assert download.status_code == 200
    assert download.headers["content-type"] == "application/json"
    images = download.json()["data"]
    assert len(images) == count
    assert all(image["b64_json"] for image in images)
    assert "b64_json" not in result.text
    assert "b64_json" not in client.get(base).text
    assert client.delete(f"{base}/{job_id}").json()["deleted"]
    assert client.get(f"{base}/{job_id}/content").status_code == 404


def test_speech_job_download_preserves_pcm_and_headers(client):
    base = "/v1/audio/speech/jobs"
    submitted = client.post(base, json={"input": "Hello", "response_format": "pcm"})
    assert submitted.status_code == 200
    job_id = submitted.json()["id"]
    result = wait_for_job(client, base, job_id)
    assert result.json()["status"] == "completed"
    assert result.json()["file_name"].endswith(".pcm")
    assert result.json()["output_headers"]["x-audio-sample-rate"] == "24000"
    download = client.get(f"{base}/{job_id}/content")
    assert download.content == b"audio-bytes"
    assert download.headers["content-type"] == "audio/pcm"
    assert download.headers["x-audio-sample-rate"] == "24000"
    assert client.get(f"/v1/images/jobs/{job_id}").status_code == 404
    assert client.get("/v1/images/jobs").json()["data"] == []
    assert client.delete(f"{base}/{job_id}").json()["deleted"]


@pytest.mark.parametrize("body", [{"stream": True}, {"stream_format": "audio"}, {"stream_format": "sse"}])
def test_async_speech_rejects_streaming(client, body):
    response = client.post("/v1/audio/speech/jobs", json={"input": "Hello", "response_format": "wav", **body})
    assert response.status_code == 400
    assert client.get("/v1/audio/speech/jobs").json()["data"] == []


@pytest.mark.parametrize(
    "body",
    [
        {"model": "wrong"},
        {"size": "0x1"},
        {"size": "2048x2048"},
        {"response_format": "url"},
    ],
)
def test_invalid_image_request_creates_no_job(client, body):
    response = client.post("/v1/images/jobs", json={"prompt": "robot", **body})
    assert response.status_code == (422 if body.get("response_format") == "url" else 400)
    assert client.get("/v1/images/jobs").json()["data"] == []


@pytest.mark.parametrize(
    "base,body",
    [
        ("/v1/images/jobs", {"prompt": "robot"}),
        ("/v1/audio/speech/jobs", {"input": "hello"}),
        ("/v1/audio/generate/jobs", {"input": "rain"}),
    ],
)
def test_media_routes_reject_multiple_api_workers(client, base, body):
    client.app.state.api_server_count = 2
    for response in [
        client.post(base, json=body),
        client.get(base),
        client.get(f"{base}/old"),
        client.get(f"{base}/old/content"),
        client.delete(f"{base}/old"),
    ]:
        assert response.status_code == 409


def test_model_capabilities_checked_before_acceptance(client):
    client.app.state.supported_tasks = ()
    assert client.post("/v1/images/jobs", json={"prompt": "robot"}).status_code == 503
    client.app.state.openai_serving_speech = None
    assert client.post("/v1/audio/speech/jobs", json={"input": "Hello"}).status_code == 404


def test_invalid_speech_model_and_sample_rate_create_no_jobs(client):
    handler = client.app.state.openai_serving_speech
    handler._check_model.return_value = ErrorResponse(
        error={"message": "Unknown model", "type": "NotFoundError", "code": 404}
    )
    base = "/v1/audio/speech/jobs"
    assert client.post(base, json={"input": "Hello", "model": "wrong"}).status_code == 404
    handler._check_model.return_value = None
    handler._validate_speech_sample_rate = lambda request: "Unsupported sample rate"
    assert client.post(base, json={"input": "Hello"}).status_code == 400
    assert client.get(base).json()["data"] == []


def test_generation_failure_returns_job_record(client, monkeypatch):
    async def failed(*args):
        raise HTTPException(400, "Invalid model parameters")

    monkeypatch.setattr(api_server, "_generate_images", failed)
    base = "/v1/images/jobs"
    submitted = client.post(base, json={"prompt": "robot"})
    job_id = submitted.json()["id"]
    result = wait_for_job(client, base, job_id)
    assert result.status_code == 400
    assert result.json()["status"] == "failed"
    assert result.json()["error"]["message"] == "Invalid model parameters"
    assert client.get(f"{base}/{job_id}/content").status_code == 422


@pytest.mark.parametrize("multistage", [False, True])
def test_jobs_use_existing_image_generation_paths(client, monkeypatch, multistage):
    monkeypatch.setattr(api_server, "_generate_images", _generate_images)
    engine = client.app.state.engine_client
    engine.default_sampling_params_list = [OmniDiffusionSamplingParams(num_inference_steps=2, generator_device="cpu")]
    output = [Image.new("RGB", (8, 8), color="red")]

    async def generate(**kwargs):
        assert kwargs["sampling_params_list"][0].emit_request_lifecycle
        yield SimpleNamespace(custom_output={"_diffusion_request_lifecycle": "started"})
        assert (await stores.JOB_STORE.get(kwargs["request_id"])).status == "in_progress"
        yield SimpleNamespace(images=output, stage_durations={}, peak_memory_mb=0.0)

    engine.generate = generate
    if multistage:
        client.app.state.stage_configs.append(SimpleNamespace(stage_type="diffusion"))

        async def multistage_generate(**kwargs):
            assert kwargs["request_id"] == kwargs["job_context"].job_id
            await kwargs["job_context"].mark_started()
            return output, {}, 0.0, None, None

        client.app.state.openai_serving_chat = SimpleNamespace(generate_diffusion_images=multistage_generate)
    base = "/v1/images/jobs"
    response = client.post(base, json={"prompt": "robot", "response_format": "file"})
    assert response.status_code == 200
    job_id = response.json()["id"]
    result = wait_for_job(client, base, job_id)
    assert result.json()["status"] == "completed", result.text
    downloaded = client.get(f"{base}/{job_id}/content")
    assert Image.open(io.BytesIO(downloaded.content)).getpixel((0, 0)) == (255, 0, 0)


def test_synchronous_image_entrypoint_keeps_file_response(client, monkeypatch):
    monkeypatch.setattr(api_server, "_generate_images", _generate_images)
    engine = client.app.state.engine_client
    engine.default_sampling_params_list = [OmniDiffusionSamplingParams(generator_device="cpu")]

    async def generate(**kwargs):
        assert not kwargs["sampling_params_list"][0].emit_request_lifecycle
        yield SimpleNamespace(images=[Image.new("RGB", (8, 8))], stage_durations={}, peak_memory_mb=0.0)

    engine.generate = generate
    response = client.post("/v1/images/generations", json={"prompt": "robot", "response_format": "file"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(response.content)).size == (8, 8)
    assert client.get("/v1/images/jobs").json()["data"] == []


def test_shared_store_keeps_all_job_routes_isolated(client):
    bases = {
        "image": "/v1/images/jobs",
        "speech": "/v1/audio/speech/jobs",
        "audio": "/v1/audio/generate/jobs",
        "video": "/v1/videos/jobs",
    }
    for kind in bases:
        fields = dict(id=f"{kind}-mixed", model="test", status="completed", file_name=f"{kind}.bin")
        job = VideoResponse(prompt="video", **fields) if kind == "video" else MediaJobResponse(object=kind, **fields)
        client.portal.call(stores.JOB_STORE.upsert, job.id, job)
        client.portal.call(generation_jobs.STORAGE_MANAGER.save, kind.encode(), job.id)

    assert len(client.portal.call(stores.JOB_STORE.list_values)) == 4
    for kind, base in bases.items():
        job_id = f"{kind}-mixed"
        page = client.get(base).json()
        assert [job["id"] for job in page["data"]] == [job_id]
        assert client.get(base, params={"limit": 0}).json()["has_more"]
        assert client.get(f"{base}/{job_id}").json()["object"] == kind
        assert client.get(f"{base}/{job_id}/content").content == kind.encode()
        for other_kind in bases:
            if other_kind == kind:
                continue
            wrong_id = f"{other_kind}-mixed"
            assert client.get(f"{base}/{wrong_id}").status_code == 404
            assert client.get(f"{base}/{wrong_id}/content").status_code == 404
            assert client.delete(f"{base}/{wrong_id}").status_code == 404
    # Wrong-type deletions must not affect other jobs or their files.
    assert len(client.portal.call(stores.JOB_STORE.list_values)) == 4
    for kind, base in bases.items():
        job_id = f"{kind}-mixed"
        assert client.get(f"{base}/{job_id}/content").content == kind.encode()
        assert client.delete(f"{base}/{job_id}").json()["object"] == f"{kind}.deleted"
    assert client.portal.call(stores.JOB_STORE.list_values) == []
