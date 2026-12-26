# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Real S3-compatible endpoint integration tests for the storage backend.

These tests are skipped unless ``VLLM_OMNI_TEST_S3_BUCKET`` is set. They use
the standard AWS credential chain (environment variables, ``~/.aws/credentials``
or an instance role) and clean up every object they create under a unique
prefix.

Example against an existing S3-compatible bucket::

    VLLM_OMNI_TEST_S3_BUCKET=my-bucket \\
    VLLM_OMNI_TEST_S3_REGION=us-east-1 \\
    pytest tests/entrypoints/openai_api/test_storage_s3_integration.py -q

Set ``VLLM_OMNI_TEST_S3_ENDPOINT_URL`` for MinIO/Ceph-compatible endpoints and
``VLLM_OMNI_TEST_S3_PREFIX`` to override the object-root prefix.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import urllib.request
import uuid

import pytest

from vllm_omni.config.server_settings import StorageConfig
from vllm_omni.entrypoints.openai.storage import (
    BackendLease,
    OpenDALBackend,
    StreamStorageHandle,
    UrlStorageHandle,
    get_storage_manager,
)

_S3_BUCKET = os.environ.get("VLLM_OMNI_TEST_S3_BUCKET")
_S3_ENDPOINT_URL = os.environ.get("VLLM_OMNI_TEST_S3_ENDPOINT_URL") or None
_S3_REGION = os.environ.get("VLLM_OMNI_TEST_S3_REGION") or None
_S3_PREFIX = os.environ.get("VLLM_OMNI_TEST_S3_PREFIX", "vllm-omni-storage-itest")

requires_s3 = pytest.mark.skipif(
    not _S3_BUCKET,
    reason="set VLLM_OMNI_TEST_S3_BUCKET (plus endpoint/region/credentials) to run real S3 integration tests",
)
pytestmark = [pytest.mark.core_model, pytest.mark.cpu, requires_s3]


def _build_storage(prefix: str, *, presign: bool = True, proxy: bool = False) -> OpenDALBackend:
    config = StorageConfig(
        type="s3",
        bucket=_S3_BUCKET,
        region=_S3_REGION,
        endpoint_url=_S3_ENDPOINT_URL,
        prefix=prefix,
        presign=presign,
        presign_expires=120,
        proxy=proxy,
    )
    return get_storage_manager(config)


async def _cleanup_prefix(storage: OpenDALBackend) -> None:
    try:
        lister = await storage._op.list("", recursive=True)
    except Exception:
        return
    async for entry in lister:
        if entry.metadata.is_file:
            with contextlib.suppress(Exception):
                await storage._op.delete(entry.path)


@pytest.fixture
def s3_prefix():
    prefix = f"{_S3_PREFIX}-{uuid.uuid4().hex}"
    yield prefix
    asyncio.run(_cleanup_prefix(_build_storage(prefix)))


def test_s3_backend_roundtrip_and_presigned_download(s3_prefix):
    storage = _build_storage(s3_prefix)

    async def scenario():
        context = await storage.save(
            "video-123",
            b"video-bytes",
            content_type="video/mp4",
            content_disposition='attachment; filename="video-123.mp4"',
        )
        assert context.key == "video-123"
        handle = await storage.open("video-123")
        assert isinstance(handle, UrlStorageHandle)
        assert handle.url.startswith(("http://", "https://"))
        with urllib.request.urlopen(handle.url, timeout=30) as response:
            assert response.status == 200
            assert response.read() == b"video-bytes"
            assert response.headers.get_content_type() == "video/mp4"
            assert 'filename="video-123.mp4"' in response.headers.get("Content-Disposition", "")

        assert await storage.record_create("video-123", b"v1") is True
        assert await storage.record_create("video-123", b"v2") is False
        assert await storage.record_compare_and_swap("video-123", None, b"v3") is False
        assert await storage.record_compare_and_swap("video-123", b"v1", b"v3") is True
        assert await storage.record_get("video-123") == b"v3"
        assert await storage.delete("video-123") is True
        assert await storage.open("video-123") is None
        assert await storage.record_get("video-123") is None

    asyncio.run(scenario())


def test_s3_backend_proxy_streams_artifact(s3_prefix):
    storage = _build_storage(s3_prefix, proxy=True)

    async def scenario():
        await storage.save("video-proxy", b"proxy-bytes")
        handle = await storage.open("video-proxy")
        assert isinstance(handle, StreamStorageHandle)
        chunks = [chunk async for chunk in storage.iter_chunks("video-proxy", chunk_size=4)]
        assert b"".join(chunks) == b"proxy-bytes"

    asyncio.run(scenario())


def test_s3_conditional_create_and_lease_are_atomic(s3_prefix):
    storage = _build_storage(s3_prefix)

    async def scenario():
        created = await asyncio.gather(*(storage.record_create("race", str(i).encode()) for i in range(8)))
        assert sum(created) == 1
        winner = await storage.record_get("race")
        swapped = await asyncio.gather(
            *(storage.record_compare_and_swap("race", winner, f"new-{i}".encode()) for i in range(8))
        )
        assert sum(swapped) == 1

        first = BackendLease(storage, owner_id="first")
        second = BackendLease(storage, owner_id="second")
        acquired = await asyncio.gather(first.acquire(), second.acquire())
        assert sum(acquired) == 1
        if acquired[0]:
            await first.release()
        else:
            await second.release()

    asyncio.run(scenario())


def test_s3_video_content_redirect_and_proxy(s3_prefix, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from vllm_omni.entrypoints.openai import api_server
    from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationStatus, VideoResponse
    from vllm_omni.entrypoints.openai.stores import VideoStore

    storage = _build_storage(s3_prefix)
    store = VideoStore(storage)
    video_id = "s3-video"
    job = VideoResponse(
        model="test-model",
        prompt="a prompt",
        id=video_id,
        status=VideoGenerationStatus.COMPLETED,
        file_name=f"{video_id}.mp4",
        media_type="video/mp4",
    )
    asyncio.run(store.upsert(video_id, job))
    asyncio.run(
        storage.save(
            video_id,
            b"video-bytes",
            content_type="video/mp4",
            content_disposition=f'attachment; filename="{video_id}.mp4"',
        )
    )

    monkeypatch.setattr(api_server, "STORAGE_MANAGER", storage)
    monkeypatch.setattr(api_server, "VIDEO_STORE", store)
    app = FastAPI()
    app.include_router(api_server.router)
    with TestClient(app) as client:
        response = client.get(f"/v1/videos/{video_id}/content", follow_redirects=False)
        assert response.status_code == 302
        location = response.headers.get("location")
        assert isinstance(location, str) and location.startswith(("http://", "https://"))
        with urllib.request.urlopen(location, timeout=30) as download:
            assert download.read() == b"video-bytes"

        proxy_storage = _build_storage(s3_prefix, proxy=True)
        monkeypatch.setattr(api_server, "STORAGE_MANAGER", proxy_storage)
        proxy = client.get(f"/v1/videos/{video_id}/content")
        assert proxy.status_code == 200
        assert proxy.content == b"video-bytes"
