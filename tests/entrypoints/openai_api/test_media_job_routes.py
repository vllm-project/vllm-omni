# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import io
import sys
import threading
import time
import zipfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.sampling_params import SamplingParams

from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.openai import api_server, generation_jobs, stores
from vllm_omni.entrypoints.openai.images import jobs as image_jobs
from vllm_omni.entrypoints.openai.protocol.jobs import ImageJobResponse
from vllm_omni.entrypoints.openai.protocol.videos import VideoResponse
from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat
from vllm_omni.entrypoints.openai.storage import LocalStorageManager
from vllm_omni.entrypoints.openai.stores import AsyncDictStore, TaskRegistry
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
_generate_images = api_server._generate_images


@pytest.fixture
def client(tmp_path, monkeypatch):
    store = AsyncDictStore()
    monkeypatch.setattr(stores, "JOB_STORE", store)
    monkeypatch.setattr(stores, "JOB_TASKS", TaskRegistry())
    storage = LocalStorageManager(str(tmp_path))
    monkeypatch.setattr(generation_jobs, "STORAGE_MANAGER", storage)
    monkeypatch.setattr(image_jobs, "STORAGE_MANAGER", storage)
    monkeypatch.setattr(api_server, "STORAGE_MANAGER", storage)
    app = FastAPI()
    app.include_router(api_server.router)
    app.state.api_server_count = 1
    app.state.supported_tasks = ("x2i",)
    app.state.engine_client = SimpleNamespace(abort=AsyncMock())
    app.state.stage_configs = [SimpleNamespace(stage_type="diffusion")]
    app.state.args = SimpleNamespace(max_generated_image_size=1024 * 1024)
    app.state.openai_serving_models = SimpleNamespace(base_model_paths=[SimpleNamespace(name="test")])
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

    monkeypatch.setattr(api_server, "_generate_images", images)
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
    base = "/v1/images"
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
    base = "/v1/images"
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
    response = client.post("/v1/images", json={"prompt": "robot", **body})
    assert response.status_code == (422 if body.get("response_format") == "url" else 400)
    assert client.get("/v1/images").json()["data"] == []


@pytest.mark.parametrize("count,status", [(2, 409), (None, 503)])
def test_image_jobs_require_single_api_worker(client, count, status):
    client.app.state.api_server_count = count
    base = "/v1/images"
    for response in [
        client.post(base, json={"prompt": "robot"}),
        client.get(base),
        client.get(f"{base}/old"),
        client.get(f"{base}/old/content"),
        client.delete(f"{base}/old"),
    ]:
        assert response.status_code == status


def test_model_capabilities_checked_before_acceptance(client):
    client.app.state.supported_tasks = ()
    assert client.post("/v1/images", json={"prompt": "robot"}).status_code == 503
    assert client.get("/v1/images").json()["data"] == []


def test_generation_failure_returns_job_record(client, monkeypatch):
    async def failed(*args):
        raise HTTPException(400, "Invalid model parameters")

    monkeypatch.setattr(api_server, "_generate_images", failed)
    base = "/v1/images"
    submitted = client.post(base, json={"prompt": "robot"})
    job_id = submitted.json()["id"]
    result = wait_for_job(client, base, job_id)
    assert result.status_code == 400
    assert result.json()["status"] == "failed"
    assert result.json()["error"]["message"] == "Invalid model parameters"
    assert client.get(f"{base}/{job_id}/content").status_code == 422


@pytest.mark.parametrize("status", ["queued", "in_progress"])
def test_delete_running_image_aborts_generation(client, image_engine, status):
    waiting = threading.Event()
    cancelled = threading.Event()

    async def generate(**kwargs):
        if status == "in_progress":
            yield OmniRequestOutput(finished=False, _custom_output={"_diffusion_request_lifecycle": "started"})
        waiting.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    image_engine.generate = generate
    job_id = client.post("/v1/images", json={"prompt": "robot"}).json()["id"]
    assert waiting.wait(2)
    path = f"/v1/images/{job_id}"
    assert client.get(path).json()["status"] == status
    assert client.delete(path).json() == {"id": job_id, "object": "image.deleted", "deleted": True}
    client.app.state.engine_client.abort.assert_awaited_once_with(job_id, timeout=api_server.VIDEO_ABORT_TIMEOUT_S)
    assert cancelled.is_set()
    assert client.get(path).status_code == 404


@pytest.fixture(params=["single", "multistage"])
def image_engine(client, monkeypatch, request):
    monkeypatch.setattr(api_server, "_generate_images", _generate_images)
    engine = Mock(spec=AsyncOmni, get_tokenizer=None, od_config=None)
    client.app.state.engine_client = engine
    engine.stage_configs = client.app.state.stage_configs
    engine.default_sampling_params_list = [OmniDiffusionSamplingParams(num_inference_steps=2, generator_device="cpu")]
    if request.param == "multistage":
        engine.stage_configs.insert(0, SimpleNamespace(stage_type="llm", is_comprehension=True))
        engine.default_sampling_params_list.insert(0, SamplingParams())
        client.app.state.openai_serving_chat = OmniOpenAIServingChat.for_diffusion(engine, "test")
    return engine


def test_jobs_use_existing_image_generation_paths(client, image_engine):
    output = [Image.new("RGB", (8, 8), color="red")]

    async def generate(request_id, sampling_params_list, **kwargs):
        assert sampling_params_list[-1].emit_request_lifecycle
        assert (await stores.JOB_STORE.get(request_id)).status == "queued"
        yield OmniRequestOutput(finished=False, _custom_output={"_diffusion_request_lifecycle": "started"})
        assert (await stores.JOB_STORE.get(request_id)).status == "in_progress"
        yield OmniRequestOutput(images=output)

    image_engine.generate = generate
    base = "/v1/images"
    response = client.post(base, json={"prompt": "robot", "response_format": "file"})
    assert response.status_code == 200
    job_id = response.json()["id"]
    result = wait_for_job(client, base, job_id)
    assert result.json()["status"] == "completed", result.text
    downloaded = client.get(f"{base}/{job_id}/content")
    assert Image.open(io.BytesIO(downloaded.content)).getpixel((0, 0)) == (255, 0, 0)


def test_image_job_logs_request_under_job_id(client, image_engine, mocker):
    async def generate(request_id, sampling_params_list, **kwargs):
        yield OmniRequestOutput(images=[Image.new("RGB", (8, 8))])

    image_engine.generate = generate
    client.app.state.request_logger = RequestLogger(max_log_len=None)
    info = mocker.spy(api_server.logger, "info")

    job_id = client.post("/v1/images", json={"prompt": "robot", "response_format": "file"}).json()["id"]

    assert wait_for_job(client, "/v1/images", job_id).json()["status"] == "completed"
    logged_ids = [
        call.args[1] for call in info.call_args_list if call.args[0].startswith("Received image generation request")
    ]
    assert logged_ids == [job_id]


@pytest.mark.parametrize("outcome", ["abort", "empty", "started_only"])
def test_image_job_without_result_fails(client, image_engine, outcome):
    async def generate(request_id, **kwargs):
        if outcome == "abort":
            yield AsyncOmni._synthetic_abort_output_message(
                request_id, stage_id=len(image_engine.stage_configs) - 1, final_output_type="image"
            ).engine_outputs
            return
        yield OmniRequestOutput(finished=False, _custom_output={"_diffusion_request_lifecycle": "started"})
        if outcome == "empty":
            yield OmniRequestOutput(images=[])

    image_engine.generate = generate
    base = "/v1/images"
    job_id = client.post(base, json={"prompt": "robot"}).json()["id"]
    result = wait_for_job(client, base, job_id)
    assert result.status_code == 500
    assert result.json()["status"] == "failed"
    assert result.json()["progress"] < 100
    if outcome == "abort":
        assert "abort" in result.json()["error"]["message"].lower()
    assert client.get(f"{base}/{job_id}/content").status_code == 422
    assert not generation_jobs.STORAGE_MANAGER.exists(job_id)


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
    assert client.get("/v1/images").json()["data"] == []


def test_image_and_video_job_path_parameters(client):
    paths = client.get("/openapi.json").json()["paths"]
    for base, name in [("/v1/images", "job_id"), ("/v1/videos", "video_id")]:
        item = f"{base}/{{{name}}}"
        for path, method in [(item, "get"), (item, "delete"), (f"{item}/content", "get")]:
            params = paths[path][method]["parameters"]
            assert [param["name"] for param in params if param["in"] == "path"] == [name]


def test_shared_store_keeps_all_job_routes_isolated(client):
    bases = {
        "image": "/v1/images",
        "video": "/v1/videos",
    }
    for kind in bases:
        fields = dict(id=f"{kind}-mixed", model="test", status="completed", file_name=f"{kind}.bin")
        job = VideoResponse(prompt="video", **fields) if kind == "video" else ImageJobResponse(**fields)
        client.portal.call(stores.JOB_STORE.upsert, job.id, job)
        client.portal.call(generation_jobs.STORAGE_MANAGER.save, kind.encode(), job.id)

    assert len(client.portal.call(stores.JOB_STORE.list_values)) == len(bases)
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
    assert len(client.portal.call(stores.JOB_STORE.list_values)) == len(bases)
    for kind, base in bases.items():
        job_id = f"{kind}-mixed"
        assert client.get(f"{base}/{job_id}/content").content == kind.encode()
        assert client.delete(f"{base}/{job_id}").json()["object"] == f"{kind}.deleted"
    assert client.portal.call(stores.JOB_STORE.list_values) == []
