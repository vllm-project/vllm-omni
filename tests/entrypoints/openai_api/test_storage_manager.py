# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Unit tests for the OpenAI video storage backend.
"""

import asyncio
import json
import os
import time
from types import SimpleNamespace

import opendal
import pytest

from tests.entrypoints.openai_api.storage_test_utils import build_file_storage, build_memory_storage
from vllm_omni.entrypoints.openai.storage import (
    FileStorageHandle,
    OpenDALBackend,
    SaveContext,
    StreamStorageHandle,
    SweepStrategy,
    UrlStorageHandle,
)
from vllm_omni.entrypoints.openai.storage import opendal_backend as backend_module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_open_returns_file_handle_for_saved_key(tmp_path):
    storage = build_file_storage(tmp_path)
    save_context = asyncio.run(storage.save("video-123", b"video-bytes"))

    handle = asyncio.run(storage.open(save_context.key))

    assert isinstance(handle, FileStorageHandle)
    assert handle.path == os.path.join(storage.storage_path, "artifacts", "video-123")
    with open(handle.path, "rb") as file:
        assert file.read() == b"video-bytes"


def test_open_returns_none_for_missing_key(tmp_path):
    storage = build_file_storage(tmp_path)

    assert asyncio.run(storage.open("missing-video")) is None


def test_delete_removes_artifact_and_record(tmp_path):
    storage = build_file_storage(tmp_path, default_ttl=60, sweep_interval=300)
    save_context = asyncio.run(storage.save("video-delete", b"video-bytes"))
    asyncio.run(storage.record_set(save_context.key, b"{}"))
    assert asyncio.run(storage.record_get(save_context.key)) is not None

    assert asyncio.run(storage.delete(save_context.key)) is True
    assert asyncio.run(storage.open(save_context.key)) is None
    assert asyncio.run(storage.record_get(save_context.key)) is None
    # Idempotent: the second delete reports that nothing was removed.
    assert asyncio.run(storage.delete(save_context.key)) is False


def test_delete_artifact_keeps_the_record(tmp_path):
    storage = build_file_storage(tmp_path, default_ttl=60, sweep_interval=300)
    asyncio.run(storage.save("video-delete", b"video-bytes"))
    asyncio.run(storage.record_set("video-delete", b"{}"))

    assert asyncio.run(storage.delete_artifact("video-delete")) is True

    assert asyncio.run(storage.open("video-delete")) is None
    assert asyncio.run(storage.record_get("video-delete")) is not None
    assert asyncio.run(storage.delete_artifact("video-delete")) is False


@pytest.mark.parametrize("key", ["../escape", "a/../../b", "/absolute", "", "trailing/"])
def test_invalid_keys_are_rejected(tmp_path, key):
    storage = build_file_storage(tmp_path)

    with pytest.raises(ValueError, match="Illegal storage key"):
        asyncio.run(storage.save(key, b"video-bytes"))


def test_iter_chunks_streams_artifact(tmp_path):
    storage = build_file_storage(tmp_path)
    asyncio.run(storage.save("video-chunks", b"0123456789"))

    async def collect():
        return [chunk async for chunk in storage.iter_chunks("video-chunks", chunk_size=4)]

    assert asyncio.run(collect()) == [b"0123", b"4567", b"89"]


def test_save_with_ttl_reports_expiration_without_writing_a_record(tmp_path, monkeypatch):
    storage = build_file_storage(tmp_path, default_ttl=60, sweep_interval=300)
    monkeypatch.setattr(backend_module.time, "time", lambda: 1_700_000_000)

    save_context = asyncio.run(storage.save("video-ttl", b"video-bytes"))

    assert save_context.key == "video-ttl"
    assert isinstance(save_context, SaveContext)
    assert save_context.created_at == 1_700_000_000
    assert save_context.expires_at == 1_700_000_060
    # The caller owns the job record; save() must not create a half record.
    assert asyncio.run(storage.record_get("video-ttl")) is None


def test_save_does_not_touch_existing_record(tmp_path, monkeypatch):
    storage = build_file_storage(tmp_path, default_ttl=60, sweep_interval=300)
    original = b'{"id": "video-record", "status": "in_progress"}'
    asyncio.run(storage.record_set("video-record", original))
    asyncio.run(storage.save("video-record", b"video-bytes"))

    assert asyncio.run(storage.record_get("video-record")) == original


def test_sidecar_artifacts_do_not_create_job_records(tmp_path):
    from vllm_omni.entrypoints.openai.video.paths import lidar_storage_key

    storage = build_memory_storage(default_ttl=60, sweep_interval=60)
    asyncio.run(storage.save("video-1", b"video"))
    asyncio.run(storage.save(lidar_storage_key("video-1"), b"lidar"))

    assert asyncio.run(storage.record_keys()) == []


def test_record_create_and_compare_and_swap(tmp_path):
    storage = build_file_storage(tmp_path)

    assert asyncio.run(storage.record_create("k", b"v1")) is True
    assert asyncio.run(storage.record_create("k", b"v2")) is False
    assert asyncio.run(storage.record_compare_and_swap("k", b"wrong", b"v3")) is False
    assert asyncio.run(storage.record_compare_and_swap("k", b"v1", b"v3")) is True
    assert asyncio.run(storage.record_get("k")) == b"v3"
    assert asyncio.run(storage.record_compare_and_swap("missing", None, b"first")) is True
    assert asyncio.run(storage.record_get("missing")) == b"first"


def test_memory_backend_conditional_create_is_atomic():
    storage = build_memory_storage()

    async def scenario():
        results = await asyncio.gather(*(storage.record_create("race", str(i).encode()) for i in range(8)))
        assert sum(results) == 1
        assert await storage.record_compare_and_swap("race", None, b"other") is False
        assert await storage.record_compare_and_swap("fresh", None, b"created") is True

    asyncio.run(scenario())


def test_fs_record_updates_use_single_shared_lock_file(tmp_path):
    storage = build_file_storage(tmp_path)

    async def scenario():
        for key in ("video-1", "video-2"):
            await storage.record_create(key, b"v1")
            await storage.record_compare_and_swap(key, b"v1", b"v2")
            await storage.record_pop(key)

    asyncio.run(scenario())

    per_record_locks: list[str] = []
    for directory, _, files in os.walk(storage.storage_path):
        per_record_locks.extend(os.path.join(directory, name) for name in files if name.endswith(".json.lock"))
    assert per_record_locks == []


def test_records_roundtrip_and_pop(tmp_path):
    storage = build_file_storage(tmp_path)

    async def scenario():
        await storage.record_set("a", b"{}")
        await storage.record_set("b", b"{}")
        keys = await storage.record_keys()
        popped = await storage.record_pop("a")
        return keys, popped, await storage.record_pop("a"), await storage.record_keys()

    keys, popped, popped_again, remaining = asyncio.run(scenario())
    assert keys == ["a", "b"]
    assert popped == b"{}"
    assert popped_again is None
    assert remaining == ["b"]


def test_ttl_requires_a_sweep_interval(tmp_path):
    with pytest.raises(ValueError, match="sweep_interval"):
        build_file_storage(tmp_path, default_ttl=60)


def test_ttl_sweeper_removes_expired_artifacts_by_last_modified(tmp_path):
    storage = build_file_storage(tmp_path, default_ttl=1, sweep_interval=60)
    asyncio.run(storage.save("video-expired", b"video-bytes"))
    asyncio.run(storage.save("video-fresh", b"video-bytes"))
    stale = time.time() - 10
    os.utime(storage.get_full_file_path("video-expired"), (stale, stale))

    assert asyncio.run(storage.sweeper.strategy()) is SweepStrategy.LAST_MODIFIED
    assert asyncio.run(storage.sweeper.sweep_once()) == 1

    assert asyncio.run(storage.open("video-expired")) is None
    assert asyncio.run(storage.record_get("video-expired")) is None
    assert asyncio.run(storage.open("video-fresh")) is not None


def test_ttl_sweeper_keeps_artifacts_that_have_not_expired(tmp_path):
    storage = build_file_storage(tmp_path, default_ttl=60, sweep_interval=60)
    asyncio.run(storage.save("video-fresh", b"video-bytes"))

    assert asyncio.run(storage.sweeper.sweep_once()) == 0
    assert asyncio.run(storage.open("video-fresh")) is not None


def test_ttl_sweeper_falls_back_to_record_expiry_without_last_modified():
    storage = build_memory_storage(default_ttl=60, sweep_interval=60)
    asyncio.run(storage.save("video-expired", b"video-bytes"))
    asyncio.run(storage.save("video-fresh", b"video-bytes"))
    asyncio.run(storage.record_set("video-expired", json.dumps({"expires_at": int(time.time()) - 1}).encode()))

    assert asyncio.run(storage.sweeper.strategy()) is SweepStrategy.RECORD_EXPIRES_AT
    assert asyncio.run(storage.sweeper.sweep_once()) == 1

    async def remaining():
        return [key async for key, _ in storage.list_artifacts()]

    assert asyncio.run(remaining()) == ["video-fresh"]
    assert asyncio.run(storage.record_get("video-expired")) is None


def test_ttl_sweeper_record_expiry_removes_lidar_sidecar():
    from vllm_omni.entrypoints.openai.video.paths import lidar_storage_key, parent_storage_key

    storage = build_memory_storage(default_ttl=60, sweep_interval=60)
    expired = "video-expired"
    fresh = "video-fresh"
    expired_lidar = lidar_storage_key(expired)
    fresh_lidar = lidar_storage_key(fresh)
    asyncio.run(storage.save(expired, b"video-bytes"))
    asyncio.run(storage.save(expired_lidar, b"lidar-bytes"))
    asyncio.run(storage.save(fresh, b"video-bytes"))
    asyncio.run(storage.save(fresh_lidar, b"lidar-bytes"))
    now = int(time.time())
    asyncio.run(storage.record_set(expired, json.dumps({"expires_at": now - 1}).encode()))
    asyncio.run(storage.record_set(fresh, json.dumps({"expires_at": now + 60}).encode()))

    assert parent_storage_key(expired_lidar) == expired
    assert asyncio.run(storage.sweeper.strategy()) is SweepStrategy.RECORD_EXPIRES_AT
    assert asyncio.run(storage.sweeper.sweep_once()) == 2

    async def remaining():
        return sorted([key async for key, _ in storage.list_artifacts()])

    assert asyncio.run(remaining()) == sorted([fresh, fresh_lidar])
    assert asyncio.run(storage.record_get(expired)) is None
    assert asyncio.run(storage.record_get(fresh)) is not None


def test_ttl_sweeper_record_expiry_removes_sidecar_without_main_artifact():
    from vllm_omni.entrypoints.openai.video.paths import lidar_storage_key

    storage = build_memory_storage(default_ttl=60, sweep_interval=60)
    expired_lidar = lidar_storage_key("video-expired")
    asyncio.run(storage.save(expired_lidar, b"lidar-bytes"))
    asyncio.run(
        storage.record_set(
            "video-expired",
            json.dumps({"expires_at": int(time.time()) - 1}).encode(),
        )
    )

    assert asyncio.run(storage.sweeper.strategy()) is SweepStrategy.RECORD_EXPIRES_AT
    assert asyncio.run(storage.sweeper.sweep_once()) == 2

    assert asyncio.run(storage.open(expired_lidar)) is None
    assert asyncio.run(storage.record_get("video-expired")) is None


def test_ttl_sweeper_keeps_record_when_on_expire_requests_it(tmp_path):
    storage = build_file_storage(tmp_path, default_ttl=1, sweep_interval=60)
    asyncio.run(storage.save("video-expired", b"video-bytes"))
    asyncio.run(storage.record_set("video-expired", b'{"status": "failed"}'))
    stale = time.time() - 10
    os.utime(storage.get_full_file_path("video-expired"), (stale, stale))
    seen: list[str] = []

    async def on_expire(keys: list[str]) -> set[str]:
        seen.extend(keys)
        return set(keys)

    async def scenario():
        await storage.start(on_expire=on_expire)
        try:
            return await storage.sweeper.sweep_once()
        finally:
            await storage.stop()

    assert asyncio.run(scenario()) == 1
    assert seen == ["video-expired"]
    assert asyncio.run(storage.open("video-expired")) is None
    assert asyncio.run(storage.record_get("video-expired")) == b'{"status": "failed"}'


def test_ttl_sweeper_removes_expired_records_without_artifacts(tmp_path):
    storage = build_file_storage(tmp_path, default_ttl=60, sweep_interval=60)
    expired: list[str] = []

    async def on_expire(keys: list[str]) -> None:
        expired.extend(keys)

    old = int(time.time()) - 120
    asyncio.run(
        storage.record_set(
            "video-failed",
            json.dumps({"id": "video-failed", "status": "failed", "completed_at": old}).encode(),
        )
    )
    asyncio.run(
        storage.record_set(
            "video-running",
            json.dumps({"id": "video-running", "status": "in_progress"}).encode(),
        )
    )
    asyncio.run(storage.start(on_expire=on_expire))
    try:
        assert asyncio.run(storage.sweeper.sweep_once()) == 1
    finally:
        asyncio.run(storage.stop())

    assert expired == ["video-failed"]
    assert asyncio.run(storage.record_get("video-failed")) is None
    assert asyncio.run(storage.record_get("video-running")) is not None


def test_ttl_sweeper_respects_active_flag(tmp_path):
    storage = build_file_storage(tmp_path, default_ttl=1, sweep_interval=60)
    storage.set_sweeper_active(False)
    asyncio.run(storage.save("video-expired", b"video-bytes"))
    stale = time.time() - 10
    os.utime(storage.get_full_file_path("video-expired"), (stale, stale))
    # The loop is paused by the flag; an explicit sweep still works.
    assert storage.sweeper._active is False
    assert asyncio.run(storage.sweeper.sweep_once()) == 1


def test_ttl_sweeper_skips_backends_without_listing():
    class _NoListBackend(OpenDALBackend):
        # e.g. redis: objects expire through a native default_ttl instead.
        @property
        def supports_list(self) -> bool:
            return False

    storage = _NoListBackend(opendal.AsyncOperator("memory"), default_ttl=60, sweep_interval=60)

    assert asyncio.run(storage.sweeper.strategy()) is SweepStrategy.NATIVE_TTL
    assert asyncio.run(storage.sweeper.sweep_once()) == 0


def test_ttl_sweeper_notifies_on_expire(tmp_path):
    storage = build_file_storage(tmp_path, default_ttl=1, sweep_interval=60)
    expired: list[str] = []

    async def on_expire(keys: list[str]) -> None:
        expired.extend(keys)

    asyncio.run(storage.start(on_expire=on_expire))
    try:
        asyncio.run(storage.save("video-expired", b"video-bytes"))
        asyncio.run(storage.save("video-fresh", b"video-bytes"))
        stale = time.time() - 10
        os.utime(storage.get_full_file_path("video-expired"), (stale, stale))

        assert asyncio.run(storage.sweeper.sweep_once()) == 1
    finally:
        asyncio.run(storage.stop())

    assert expired == ["video-expired"]


def test_ttl_sweeper_survives_a_failing_on_expire(tmp_path):
    storage = build_file_storage(tmp_path, default_ttl=1, sweep_interval=60)

    async def on_expire(keys: list[str]) -> None:
        raise RuntimeError("handler broke")

    asyncio.run(storage.start(on_expire=on_expire))
    try:
        asyncio.run(storage.save("video-expired", b"video-bytes"))
        stale = time.time() - 10
        os.utime(storage.get_full_file_path("video-expired"), (stale, stale))

        # The artifact is gone and the sweep keeps going even if the handler fails.
        assert asyncio.run(storage.sweeper.sweep_once()) == 1
        assert asyncio.run(storage.open("video-expired")) is None
    finally:
        asyncio.run(storage.stop())


class _StubOperator:
    """Minimal OpenDAL operator stub for the presigned-download path."""

    def __init__(self, *, presign: bool) -> None:
        self._presign = presign

    def capability(self):
        return type("Capability", (), {"list": True, "presign": self._presign})()

    async def stat(self, path):
        return type("Metadata", (), {"is_file": True})()

    async def presign_read(self, path, expire_second):
        # OpenDAL hands back a PresignedRequest, not a bare URL string.
        return SimpleNamespace(url=f"https://objects.example/{path}?expires={expire_second}")


def test_open_returns_presigned_url_when_supported():
    backend = OpenDALBackend(_StubOperator(presign=True), presign=True, presign_expires=120)

    handle = asyncio.run(backend.open("video-id"))

    assert isinstance(handle, UrlStorageHandle)
    assert handle.url == "https://objects.example/artifacts/video-id?expires=120"


def test_open_falls_back_to_streaming_when_proxied():
    backend = OpenDALBackend(_StubOperator(presign=True), presign=True, proxy=True)

    assert isinstance(asyncio.run(backend.open("video-id")), StreamStorageHandle)


def test_open_falls_back_to_streaming_when_presign_is_disabled():
    backend = OpenDALBackend(_StubOperator(presign=True), presign=False)

    assert isinstance(asyncio.run(backend.open("video-id")), StreamStorageHandle)


def test_open_falls_back_to_streaming_when_backend_cannot_presign():
    backend = OpenDALBackend(_StubOperator(presign=False), presign=True)

    assert isinstance(asyncio.run(backend.open("video-id")), StreamStorageHandle)


class _RecordingOperator:
    """Operator stub that records write keywords."""

    def __init__(self, *, object_metadata: bool) -> None:
        self._object_metadata = object_metadata
        self.write_kwargs: list[dict] = []

    def capability(self):
        return type(
            "Capability",
            (),
            {
                "list": True,
                "presign": False,
                "write_with_content_type": self._object_metadata,
                "write_with_content_disposition": self._object_metadata,
            },
        )()

    async def write(self, path, data, **kwargs):
        self.write_kwargs.append(kwargs)


def test_payload_metadata_is_stored_when_supported():
    operator = _RecordingOperator(object_metadata=True)
    backend = OpenDALBackend(operator)

    asyncio.run(
        backend.save(
            "video-id",
            b"video-bytes",
            content_type="video/mp4",
            content_disposition='attachment; filename="video-id.mp4"',
        )
    )

    assert operator.write_kwargs[0] == {
        "content_type": "video/mp4",
        "content_disposition": 'attachment; filename="video-id.mp4"',
    }


def test_payload_metadata_is_dropped_when_unsupported():
    operator = _RecordingOperator(object_metadata=False)
    backend = OpenDALBackend(operator)

    asyncio.run(
        backend.save(
            "video-id",
            b"video-bytes",
            content_type="video/mp4",
            content_disposition='attachment; filename="video-id.mp4"',
        )
    )

    assert operator.write_kwargs[0] == {}


def test_missing_capability_metadata_flags_are_tried_for_newer_opendal():
    """opendal 0.48 removed content-metadata flags while still supporting them."""

    class _NewCapabilityOperator:
        def __init__(self):
            self.write_kwargs: list[dict] = []

        def capability(self):
            return object()

        async def write(self, path, data, **kwargs):
            self.write_kwargs.append(kwargs)

    operator = _NewCapabilityOperator()
    backend = OpenDALBackend(operator)

    asyncio.run(backend.save("video-id", b"video-bytes", content_type="video/mp4", content_disposition="attachment"))

    assert operator.write_kwargs == [{"content_type": "video/mp4", "content_disposition": "attachment"}]
    assert backend.supports_list is False


def test_unsupported_metadata_write_falls_back_without_metadata():
    class _UnsupportedMetadataOperator:
        def __init__(self):
            self.write_kwargs: list[dict] = []

        def capability(self):
            return object()

        async def write(self, path, data, **kwargs):
            self.write_kwargs.append(kwargs)
            if kwargs:
                raise opendal.exceptions.Unsupported("metadata unsupported")

    operator = _UnsupportedMetadataOperator()
    backend = OpenDALBackend(operator)

    asyncio.run(backend.save("video-id", b"video-bytes", content_type="video/mp4", content_disposition="attachment"))

    assert operator.write_kwargs == [
        {"content_type": "video/mp4", "content_disposition": "attachment"},
        {},
    ]


def test_storage_path_can_be_repointed(tmp_path):
    storage = build_file_storage(tmp_path)
    asyncio.run(storage.save("video-1", b"video-bytes"))

    other_root = tmp_path / "other"
    storage.storage_path = str(other_root)

    assert asyncio.run(storage.open("video-1")) is None
    asyncio.run(storage.save("video-2", b"video-bytes"))
    assert os.path.exists(os.path.join(str(other_root), "artifacts", "video-2"))


def test_review_gap_fs_record_pop_is_serialized_with_cas(tmp_path):
    import threading

    storage_a = build_file_storage(tmp_path)
    storage_b = build_file_storage(tmp_path)
    cas_started = threading.Event()
    allow_cas_write = threading.Event()
    original_atomic_write = storage_a._fs_atomic_write

    def blocked_atomic_write(target, data):
        cas_started.set()
        if not allow_cas_write.wait(5):
            raise RuntimeError("test barrier timed out")
        original_atomic_write(target, data)

    async def scenario():
        await storage_a.record_set("race", b"old")
        storage_a._fs_atomic_write = blocked_atomic_write
        cas_task = asyncio.create_task(storage_a.record_compare_and_swap("race", b"old", b"new"))
        assert await asyncio.to_thread(cas_started.wait, 2)
        pop_task = asyncio.create_task(storage_b.record_pop("race"))
        await asyncio.sleep(0.1)
        allow_cas_write.set()
        return await cas_task, await pop_task, await storage_a.record_get("race")

    cas_ok, popped, final = asyncio.run(scenario())

    assert cas_ok is True
    assert popped == b"new"
    assert final is None


@pytest.mark.parametrize("operation", ["create", "replace"])
def test_review_gap_fs_atomic_failure_leaves_no_temp_file(tmp_path, monkeypatch, operation):
    storage = build_file_storage(tmp_path)
    if operation == "replace":
        asyncio.run(storage.record_create("key", b"old"))

    def failing_fsync(fd):
        raise OSError("injected fsync failure")

    monkeypatch.setattr(os, "fsync", failing_fsync)

    with pytest.raises(OSError, match="injected fsync failure"):
        if operation == "create":
            asyncio.run(storage.record_create("new-key", b"new"))
        else:
            asyncio.run(storage.record_compare_and_swap("key", b"old", b"new"))

    temp_files = [
        os.path.join(directory, name)
        for directory, _, files in os.walk(storage.storage_path)
        for name in files
        if name.endswith(".tmp")
    ]
    assert temp_files == []
