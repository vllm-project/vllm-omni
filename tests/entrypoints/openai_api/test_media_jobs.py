# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response
from vllm.entrypoints.serve.engine.protocol import ErrorResponse

from vllm_omni.entrypoints.openai import generation_jobs as jobs
from vllm_omni.entrypoints.openai import stores
from vllm_omni.entrypoints.openai.protocol.jobs import ImageJobRequest, MediaJobResponse
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest, VideoGenerationStatus, VideoResponse
from vllm_omni.entrypoints.openai.storage import LocalStorageManager, LocalStorageTTLManager
from vllm_omni.entrypoints.openai.stores import AsyncDictStore, TaskRegistry
from vllm_omni.entrypoints.openai.video.generation.helpers import validate_latent_continuation_source

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def media_storage(tmp_path, monkeypatch):
    storage = LocalStorageManager(str(tmp_path))
    store = AsyncDictStore()
    monkeypatch.setattr(stores, "JOB_STORE", store)
    monkeypatch.setattr(stores, "JOB_TASKS", TaskRegistry())
    monkeypatch.setattr(jobs, "STORAGE_MANAGER", storage)
    return storage


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,media_type", [("image", "image/png"), ("speech", "audio/mpeg"), ("audio", "audio/wav")])
async def test_submit_status_download_and_delete(media_storage, kind, media_type):
    release = asyncio.Event()
    job = MediaJobResponse(
        id=f"{kind}-test", object=kind, model="test", output_format="wav" if kind == "audio" else None
    )
    context = jobs.MediaJobContext(job.id)

    async def generate():
        await release.wait()
        assert await context.consume_lifecycle(
            SimpleNamespace(custom_output={"_diffusion_request_lifecycle": "started"})
        )
        assert (await jobs.get_media_job(job.id, kind)).status == VideoGenerationStatus.IN_PROGRESS
        return Response(b"generated-bytes", media_type=media_type, headers={"X-Audio-Sample-Rate": "24000"})

    accepted = await jobs.submit_media_job(job, generate, SimpleNamespace())
    assert accepted.status == VideoGenerationStatus.QUEUED
    task = await stores.JOB_TASKS.get(job.id)
    with pytest.raises(HTTPException) as pending:
        await jobs.download_media_job(job.id, kind)
    assert pending.value.status_code == 404
    release.set()
    await task
    completed = await jobs.retrieve_media_job(job.id, kind)
    assert completed.status == VideoGenerationStatus.COMPLETED
    assert completed.progress == 100
    download = await jobs.download_media_job(job.id, kind)
    assert Path(download.path).read_bytes() == b"generated-bytes"
    assert download.media_type == media_type
    assert download.headers["x-audio-sample-rate"] == "24000"
    await jobs.delete_media_job(job.id, kind, SimpleNamespace())
    assert not media_storage.exists(job.id)
    assert await stores.JOB_STORE.get(job.id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "http", "model"])
async def test_failed_generation_is_queryable_and_cannot_be_downloaded(media_storage, failure):
    job = MediaJobResponse(id="failed", object="image", model="test")

    async def generate():
        if failure == "http":
            return JSONResponse({"error": {"message": "invalid input"}}, status_code=400)
        if failure == "model":
            return ErrorResponse(error={"message": "invalid input", "type": "BadRequestError", "code": 400})
        raise ValueError("generation failed")

    await jobs.submit_media_job(job, generate, SimpleNamespace())
    task = await stores.JOB_TASKS.get(job.id)
    if task is not None:
        await task
    status = await jobs.retrieve_media_job(job.id, "image")
    assert status.status_code == (500 if failure == "exception" else 400)
    assert json.loads(status.body)["status"] == "failed"
    with pytest.raises(HTTPException) as failed:
        await jobs.download_media_job(job.id, "image")
    assert failed.value.status_code == 422
    assert not media_storage.exists(job.id)


@pytest.mark.asyncio
async def test_partial_save_is_cleaned_and_failure_recorded(media_storage, monkeypatch):
    original_save = media_storage.save

    async def fail_after_save(data, key):
        await original_save(data, key)
        raise OSError("disk failure")

    monkeypatch.setattr(media_storage, "save", fail_after_save)
    job = MediaJobResponse(id="save-failed", object="speech", model="test")

    async def generate():
        return Response(b"audio", media_type="audio/wav")

    await jobs.submit_media_job(job, generate, SimpleNamespace())
    task = await stores.JOB_TASKS.get(job.id)
    await task
    assert (await stores.JOB_STORE.get(job.id)).status == VideoGenerationStatus.FAILED
    assert not media_storage.exists(job.id)


@pytest.mark.asyncio
async def test_delete_aborts_current_retry_before_cancelling(media_storage):
    started = asyncio.Event()
    events = []
    job = MediaJobResponse(id="speech-cancel", object="speech", model="test")
    context = jobs.MediaJobContext(job.id)

    async def generate():
        await context.set_request_id("speech-retry")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            events.append("cancel")

    async def abort(request_id, *, timeout):
        events.append(request_id)

    await jobs.submit_media_job(job, generate, SimpleNamespace())
    await started.wait()
    await jobs.delete_media_job(job.id, "speech", SimpleNamespace(abort=abort))
    assert events == ["speech-retry", "cancel"]
    assert await stores.JOB_STORE.get(job.id) is None


@pytest.mark.asyncio
async def test_cancellation_during_save_cannot_leave_an_orphan(media_storage, monkeypatch):
    saving, release = asyncio.Event(), asyncio.Event()
    original_save = media_storage.save

    async def slow_save(data, key):
        saving.set()
        await release.wait()
        return await original_save(data, key)

    monkeypatch.setattr(media_storage, "save", slow_save)
    job = MediaJobResponse(id="save-cancel", object="image", model="test")

    async def generate():
        return Response(b"image", media_type="image/png")

    await jobs.submit_media_job(job, generate, SimpleNamespace())
    task = await stores.JOB_TASKS.get(job.id)
    await saving.wait()
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not media_storage.exists(job.id)
    assert await stores.JOB_STORE.get(job.id) is None


@pytest.mark.asyncio
async def test_delete_handles_abort_timeout(media_storage, monkeypatch):
    started = asyncio.Event()
    job = MediaJobResponse(id="abort-timeout", object="speech", model="test")

    async def generate():
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(jobs, "MEDIA_ABORT_TIMEOUT_S", 0.01)
    await jobs.submit_media_job(job, generate, SimpleNamespace())
    await started.wait()

    async def abort(_, *, timeout):
        await asyncio.Event().wait()

    result = await jobs.delete_media_job(job.id, "speech", SimpleNamespace(abort=abort))
    assert result.deleted
    assert await stores.JOB_STORE.get(job.id) is None


@pytest.mark.asyncio
async def test_type_isolation_pagination_and_restart_behavior(media_storage):
    for index, kind in enumerate(["image", "speech", "image"]):
        await stores.JOB_STORE.upsert(
            str(index), MediaJobResponse(id=str(index), object=kind, model="test", created_at=index)
        )
    page = await jobs.list_media_jobs("image", None, 1, "asc")
    assert [job.id for job in page.data] == ["0"]
    assert page.has_more
    next_page = await jobs.list_media_jobs("image", "0", 1, "asc")
    assert [job.id for job in next_page.data] == ["2"]
    with pytest.raises(HTTPException) as wrong_type:
        await jobs.get_media_job("1", "image")
    assert wrong_type.value.status_code == 404
    await media_storage.save(b"image", "0")
    await stores.JOB_STORE.remove_many(["0"])
    with pytest.raises(HTTPException) as restarted:
        await jobs.download_media_job("0", "image")
    assert restarted.value.status_code == 404
    assert media_storage.exists("0")


@pytest.mark.asyncio
async def test_ttl_sweeper_removes_media_metadata(media_storage):
    storage = LocalStorageTTLManager(60, 300, storage_path=media_storage.storage_path)
    for kind in ("image", "speech", "audio", "video"):
        job = (
            VideoResponse(id=kind, model="test", prompt="video")
            if kind == "video"
            else MediaJobResponse(id=kind, object=kind, model="test")
        )
        await stores.JOB_STORE.upsert(kind, job)
        await storage.save(b"file", kind)
        os.utime(storage.get_full_file_path(kind), (time.time() - 120,) * 2)
    storage._on_expire = stores.JOB_STORE.remove_many
    assert await storage._sweep_once(time.time() - 60) == 4
    assert await stores.JOB_STORE.list_values() == []


@pytest.mark.asyncio
async def test_registration_failure_rolls_back_job(media_storage, monkeypatch):
    called = False

    async def generate():
        nonlocal called
        called = True
        return Response(b"image", media_type="image/png")

    async def fail_registration(*args):
        raise RuntimeError("registration failed")

    monkeypatch.setattr(stores.JOB_TASKS, "upsert", fail_registration)
    job = MediaJobResponse(id="unregistered", object="image", model="test")
    with pytest.raises(RuntimeError, match="registration failed"):
        await jobs.submit_media_job(job, generate, SimpleNamespace())
    assert not called
    assert await stores.JOB_STORE.get(job.id) is None


@pytest.mark.asyncio
async def test_delete_timeout_preserves_pending_cleanup(media_storage, monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()
    job = MediaJobResponse(id="slow-cancel", object="speech", model="test")

    async def generate():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()
            raise

    async def abort(_, *, timeout):
        pass

    monkeypatch.setattr(jobs, "MEDIA_ABORT_TIMEOUT_S", 0.01)
    monkeypatch.setattr(jobs, "MEDIA_DELETE_TIMEOUT_S", 0.01)
    await jobs.submit_media_job(job, generate, SimpleNamespace())
    task = await stores.JOB_TASKS.get(job.id)
    await started.wait()
    with pytest.raises(HTTPException) as pending:
        await jobs.delete_media_job(job.id, "speech", SimpleNamespace(abort=abort))
    assert pending.value.status_code == 409
    assert await stores.JOB_STORE.get(job.id) is not None
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await stores.JOB_STORE.get(job.id) is None


def test_image_job_schema_defaults_to_b64_json():
    assert ImageJobRequest(prompt="robot").response_format == "b64_json"
    assert ImageJobRequest.model_json_schema()["properties"]["response_format"]["default"] == "b64_json"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["image", "speech", "audio"])
async def test_video_continuation_rejects_completed_non_video_job(media_storage, kind):
    job = MediaJobResponse(id=f"{kind}-source", object=kind, model="test", status="completed")
    await stores.JOB_STORE.upsert(job.id, job)
    request = VideoGenerationRequest(prompt="continue", extra_params={"continue_from": job.id})
    with pytest.raises(HTTPException) as invalid:
        await validate_latent_continuation_source(SimpleNamespace(supports_latent_continuation=True), request)
    assert invalid.value.status_code == 400
    assert await stores.JOB_STORE.get(job.id) is not None
