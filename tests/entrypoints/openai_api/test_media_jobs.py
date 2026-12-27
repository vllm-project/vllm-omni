# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response
from vllm.entrypoints.serve.engine.protocol import ErrorResponse

from vllm_omni.entrypoints.openai import generation_jobs as jobs
from vllm_omni.entrypoints.openai import stores
from vllm_omni.entrypoints.openai.images import jobs as image_jobs
from vllm_omni.entrypoints.openai.protocol.jobs import ImageJobRequest, ImageJobResponse
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest, VideoGenerationStatus, VideoResponse
from vllm_omni.entrypoints.openai.storage import LocalStorageManager, LocalStorageTTLManager
from vllm_omni.entrypoints.openai.stores import AsyncDictStore, TaskRegistry
from vllm_omni.entrypoints.openai.video.generation import helpers as video_generation_helpers

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def media_storage(tmp_path, monkeypatch):
    storage = LocalStorageManager(str(tmp_path))
    store = AsyncDictStore()
    monkeypatch.setattr(stores, "JOB_STORE", store)
    monkeypatch.setattr(stores, "JOB_TASKS", TaskRegistry())
    monkeypatch.setattr(jobs, "STORAGE_MANAGER", storage)
    monkeypatch.setattr(image_jobs, "STORAGE_MANAGER", storage)
    return storage


@pytest.mark.asyncio
async def test_submit_status_download_and_delete(media_storage, mocker):
    release = asyncio.Event()
    job = ImageJobResponse(id="image-test", model="test")
    context = image_jobs.ImageJobContext(job.id)
    updates = mocker.spy(stores.JOB_STORE, "update_fields")

    async def generate():
        await release.wait()
        started = SimpleNamespace(custom_output={"_diffusion_request_lifecycle": "started"})
        assert await context.consume_lifecycle(started)
        assert await context.consume_lifecycle(started)
        assert updates.await_count == 1
        assert (await jobs.get_media_job(job.id, "image")).status == VideoGenerationStatus.IN_PROGRESS
        return Response(b"generated-bytes", media_type="image/png", headers={"X-Request-Id": job.id})

    accepted = await image_jobs.submit_image_job(job, generate, SimpleNamespace())
    assert accepted.status == VideoGenerationStatus.QUEUED
    task = await stores.JOB_TASKS.get(job.id)
    with pytest.raises(HTTPException) as pending:
        await jobs.download_media_job(job.id, "image")
    assert pending.value.status_code == 404
    release.set()
    await task
    completed = await jobs.retrieve_media_job(job.id, "image")
    assert completed.status == VideoGenerationStatus.COMPLETED
    assert completed.progress == 100
    download = await jobs.download_media_job(job.id, "image")
    assert Path(download.path).read_bytes() == b"generated-bytes"
    assert download.media_type == "image/png"
    assert download.headers["x-request-id"] == job.id
    await jobs.delete_media_job(job.id, "image", SimpleNamespace())
    assert not media_storage.exists(job.id)
    assert await stores.JOB_STORE.get(job.id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "http", "model"])
async def test_failed_generation_is_queryable_and_cannot_be_downloaded(media_storage, failure):
    job = ImageJobResponse(id="failed", model="test")

    async def generate():
        if failure == "http":
            return JSONResponse({"error": {"message": "invalid input"}}, status_code=400)
        if failure == "model":
            return ErrorResponse(error={"message": "invalid input", "type": "BadRequestError", "code": 400})
        raise ValueError("generation failed")

    await image_jobs.submit_image_job(job, generate, SimpleNamespace())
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
    job = ImageJobResponse(id="save-failed", model="test")

    async def generate():
        return Response(b"image", media_type="image/png")

    await image_jobs.submit_image_job(job, generate, SimpleNamespace())
    task = await stores.JOB_TASKS.get(job.id)
    await task
    assert (await stores.JOB_STORE.get(job.id)).status == VideoGenerationStatus.FAILED
    assert not media_storage.exists(job.id)


@pytest.mark.asyncio
async def test_delete_aborts_image_request_before_cancelling(media_storage):
    started, release = asyncio.Event(), asyncio.Event()
    events = []
    job = ImageJobResponse(id="image-cancel", model="test")
    other = ImageJobResponse(id="image-keep", model="test")

    async def generate_other():
        await release.wait()
        return Response(b"other", media_type="image/png")

    async def generate():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            events.append("cancel")

    async def abort(request_id, *, timeout):
        events.append(request_id)

    await image_jobs.submit_image_job(other, generate_other, SimpleNamespace())
    other_task = await stores.JOB_TASKS.get(other.id)
    await image_jobs.submit_image_job(job, generate, SimpleNamespace())
    await started.wait()
    await jobs.delete_media_job(job.id, "image", SimpleNamespace(abort=abort))
    assert events == [job.id, "cancel"]
    assert await stores.JOB_STORE.get(job.id) is None
    release.set()
    await other_task
    assert (await stores.JOB_STORE.get(other.id)).status == VideoGenerationStatus.COMPLETED
    assert media_storage.exists(other.id)


@pytest.mark.asyncio
async def test_cancellation_during_save_cannot_leave_an_orphan(media_storage, monkeypatch):
    saving, release = asyncio.Event(), asyncio.Event()
    original_save = media_storage.save

    async def slow_save(data, key):
        saving.set()
        await release.wait()
        return await original_save(data, key)

    monkeypatch.setattr(media_storage, "save", slow_save)
    job = ImageJobResponse(id="save-cancel", model="test")

    async def generate():
        return Response(b"image", media_type="image/png")

    await image_jobs.submit_image_job(job, generate, SimpleNamespace())
    task = await stores.JOB_TASKS.get(job.id)
    await saving.wait()
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not media_storage.exists(job.id)
    assert await stores.JOB_STORE.get(job.id) is None


@pytest.mark.asyncio
async def test_delete_retries_unconfirmed_image_abort(media_storage):
    started = asyncio.Event()
    job = ImageJobResponse(id="abort-timeout", model="test")

    async def generate():
        started.set()
        await asyncio.Event().wait()

    await image_jobs.submit_image_job(job, generate, SimpleNamespace())
    await started.wait()
    task = await stores.JOB_TASKS.get(job.id)

    async def blocked_abort(_, *, timeout):
        await asyncio.Event().wait()

    engine = SimpleNamespace(abort=blocked_abort)
    with pytest.raises(HTTPException) as pending:
        await jobs.delete_media_job(job.id, "image", engine, abort_timeout=0.01)
    assert pending.value.status_code == 409
    assert await stores.JOB_STORE.get(job.id) == job
    assert await stores.JOB_TASKS.get(job.id) is task
    assert not task.done()
    engine.abort = AsyncMock()
    assert (await jobs.delete_media_job(job.id, "image", engine)).deleted
    engine.abort.assert_awaited_once_with(job.id, timeout=jobs.MEDIA_ABORT_TIMEOUT_S)
    assert task.cancelled()
    assert await stores.JOB_STORE.get(job.id) is None


@pytest.mark.asyncio
async def test_image_completes_during_abort_timeout(media_storage):
    release = asyncio.Event()
    saved = False
    job = ImageJobResponse(id="image-race", model="test")

    async def generate():
        await release.wait()
        return Response(b"image", media_type="image/png")

    async def abort(_, *, timeout):
        nonlocal saved
        release.set()
        await task
        saved = media_storage.exists(job.id)
        raise asyncio.TimeoutError

    await image_jobs.submit_image_job(job, generate, SimpleNamespace())
    task = await stores.JOB_TASKS.get(job.id)
    result = await jobs.delete_media_job(job.id, "image", SimpleNamespace(abort=abort))
    assert saved
    assert result.deleted
    assert not media_storage.exists(job.id)
    assert await stores.JOB_STORE.get(job.id) is None


@pytest.mark.asyncio
async def test_type_isolation_pagination_and_restart_behavior(media_storage):
    for job in (
        ImageJobResponse(id="0", model="test", created_at=0),
        VideoResponse(id="1", model="test", prompt="video", created_at=1),
        ImageJobResponse(id="2", model="test", created_at=2),
    ):
        await stores.JOB_STORE.upsert(job.id, job)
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
    for job in (
        ImageJobResponse(id="image", model="test"),
        VideoResponse(id="video", model="test", prompt="video"),
    ):
        await stores.JOB_STORE.upsert(job.id, job)
        await storage.save(b"file", job.id)
        os.utime(storage.get_full_file_path(job.id), (time.time() - 120,) * 2)
    storage._on_expire = video_generation_helpers._video_expiry(None)
    assert await storage._sweep_once(time.time() - 60) == 2
    assert await stores.JOB_STORE.list_values() == []


@pytest.mark.asyncio
async def test_video_latent_cleanup_ignores_image_jobs(media_storage, tmp_path):
    handler = SimpleNamespace(
        supports_latent_continuation=True,
        latent_cache_dir=tmp_path,
        latent_cache_retention=SimpleNamespace(ttl=None, orphan_age=60),
    )
    image = ImageJobResponse(id="image-test", model="test")
    video = VideoResponse(id="video-test", prompt="video", model="test", status="completed")
    for job in (image, video):
        await stores.JOB_STORE.upsert(job.id, job)
        (tmp_path / f"{job.id}.pt").touch()
        (tmp_path / f"{job.id}.done").touch()

    await video_generation_helpers._sweep_latent_sources(handler)
    await video_generation_helpers._video_expiry(handler)([image.id, video.id])
    assert await stores.JOB_STORE.list_values() == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["image-test.done", "image-test.pt"]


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
    job = ImageJobResponse(id="unregistered", model="test")
    with pytest.raises(RuntimeError, match="registration failed"):
        await image_jobs.submit_image_job(job, generate, SimpleNamespace())
    assert not called
    assert await stores.JOB_STORE.get(job.id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True])
async def test_interrupted_delete_preserves_pending_cleanup(media_storage, disconnect):
    started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    job = ImageJobResponse(id="slow-cancel", model="test")

    async def generate():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cleaning.set()
            await release.wait()
            raise

    engine = SimpleNamespace(abort=AsyncMock())
    await image_jobs.submit_image_job(job, generate, SimpleNamespace())
    task = await stores.JOB_TASKS.get(job.id)
    await started.wait()
    if disconnect:
        delete = asyncio.create_task(jobs.delete_media_job(job.id, "image", engine))
        await asyncio.wait_for(cleaning.wait(), timeout=2)
        delete.cancel()
        with pytest.raises(asyncio.CancelledError):
            await delete
    else:
        with pytest.raises(HTTPException) as pending:
            await jobs.delete_media_job(job.id, "image", engine, abort_timeout=0.01, delete_timeout=0.01)
        assert pending.value.status_code == 409
    assert not task.done()
    assert await stores.JOB_STORE.get(job.id) is not None
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await stores.JOB_STORE.get(job.id) is None


def test_image_job_schema_defaults_to_b64_json():
    assert ImageJobRequest(prompt="robot").response_format == "b64_json"
    assert ImageJobRequest.model_json_schema()["properties"]["response_format"]["default"] == "b64_json"


@pytest.mark.asyncio
async def test_video_continuation_rejects_completed_image_job(media_storage):
    job = ImageJobResponse(id="image-source", model="test", status="completed")
    await stores.JOB_STORE.upsert(job.id, job)
    request = VideoGenerationRequest(prompt="continue", extra_params={"continue_from": job.id})
    with pytest.raises(HTTPException) as invalid:
        await video_generation_helpers.validate_latent_continuation_source(
            SimpleNamespace(supports_latent_continuation=True), request
        )
    assert invalid.value.status_code == 400
    assert await stores.JOB_STORE.get(job.id) is not None
