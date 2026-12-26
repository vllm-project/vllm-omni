# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Unit tests for the persistent video job store.
"""

import asyncio
import json
import time

import pytest

from tests.entrypoints.openai_api.storage_test_utils import build_file_storage
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationStatus, VideoLidarArtifact, VideoResponse
from vllm_omni.entrypoints.openai.storage import BackendLease
from vllm_omni.entrypoints.openai.stores import (
    DEFAULT_JOB_RECORD_RETENTION_SECONDS,
    ORPHANED_JOB_MESSAGE,
    AsyncDictStore,
    VideoStore,
)
from vllm_omni.entrypoints.openai.video.paths import lidar_storage_key

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _job(video_id: str = "video-1", status: VideoGenerationStatus = VideoGenerationStatus.QUEUED) -> VideoResponse:
    return VideoResponse(model="test-model", prompt="a prompt", id=video_id, status=status)


def _lidar(video_id: str = "video-1") -> VideoLidarArtifact:
    return VideoLidarArtifact(
        url=f"/v1/videos/{video_id}/content?variant=lidar",
        file_name=f"{video_id}.lidar.safetensors",
        shape=[1],
        fps=24,
        num_frames=1,
        channels=["x"],
        units=["m"],
        apply_validity_mask=False,
        validity_threshold=0.5,
        range_projection={},
    )


def test_upsert_writes_the_job_record(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(storage)

    asyncio.run(store.upsert("video-1", _job()))

    record = json.loads(asyncio.run(storage.record_get("video-1")))
    assert record["id"] == "video-1"
    assert record["status"] == "queued"


def test_update_fields_persists_the_merged_record(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(storage)
    asyncio.run(store.upsert("video-1", _job()))

    asyncio.run(
        store.update_fields(
            "video-1",
            {"status": VideoGenerationStatus.COMPLETED, "file_name": "video-1.mp4", "progress": 100},
        )
    )

    record = json.loads(asyncio.run(storage.record_get("video-1")))
    assert record["status"] == "completed"
    assert record["file_name"] == "video-1.mp4"


def test_pop_removes_the_job_record(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(storage)
    asyncio.run(store.upsert("video-1", _job()))

    assert asyncio.run(store.pop("video-1")) is not None

    assert asyncio.run(storage.record_get("video-1")) is None
    assert asyncio.run(store.get("video-1")) is None


def test_jobs_survive_a_restart(tmp_path):
    storage = build_file_storage(tmp_path)
    first = VideoStore(storage)
    asyncio.run(first.upsert("video-1", _job(status=VideoGenerationStatus.COMPLETED)))

    restarted = VideoStore(storage)
    assert [job.id for job in asyncio.run(restarted.list_values())] == ["video-1"]

    assert asyncio.run(restarted.load()) == 1
    job = asyncio.run(restarted.get("video-1"))
    assert job is not None
    assert job.status is VideoGenerationStatus.COMPLETED


def test_get_reads_a_record_that_is_not_in_memory(tmp_path):
    storage = build_file_storage(tmp_path)
    writer = VideoStore(storage)
    asyncio.run(writer.upsert("video-1", _job()))

    reader = VideoStore(storage)
    job = asyncio.run(reader.get("video-1"))

    assert job is not None and job.id == "video-1"


def test_unreadable_records_are_ignored(tmp_path):
    storage = build_file_storage(tmp_path)
    asyncio.run(storage.record_set("video-broken", b"{not json"))
    store = VideoStore(storage)

    assert asyncio.run(store.load()) == 0
    assert asyncio.run(store.get("video-broken")) is None


def test_reconcile_orphans_fails_interrupted_jobs(tmp_path):
    storage = build_file_storage(tmp_path)
    first = VideoStore(storage)
    asyncio.run(first.upsert("video-queued", _job("video-queued", VideoGenerationStatus.QUEUED)))
    asyncio.run(first.upsert("video-running", _job("video-running", VideoGenerationStatus.IN_PROGRESS)))
    asyncio.run(first.upsert("video-done", _job("video-done", VideoGenerationStatus.COMPLETED)))
    # An interrupted job with a partial sidecar but no main artifact must be cleaned up.
    asyncio.run(storage.save(lidar_storage_key("video-running"), b"partial-lidar"))
    # A completed job keeps its artifact.
    asyncio.run(storage.save("video-done", b"video-bytes"))

    restarted = VideoStore(storage)
    orphaned = asyncio.run(restarted.reconcile_orphans())

    assert sorted(orphaned) == ["video-queued", "video-running"]
    for video_id in ("video-queued", "video-running"):
        job = asyncio.run(restarted.get(video_id))
        assert job is not None
        assert job.status is VideoGenerationStatus.FAILED
        assert job.error is not None
        assert job.error.message == ORPHANED_JOB_MESSAGE
        record = json.loads(asyncio.run(storage.record_get(video_id)))
        assert record["status"] == "failed"
    assert asyncio.run(storage.open(lidar_storage_key("video-running"))) is None
    completed = asyncio.run(restarted.get("video-done"))
    assert completed is not None and completed.status is VideoGenerationStatus.COMPLETED
    assert asyncio.run(storage.open("video-done")) is not None


class _FlakyRecordBackend:
    """Wrap a backend and fail the record write for one chosen status."""

    def __init__(self, inner, *, fail_status: str) -> None:
        self._inner = inner
        self._fail_status = fail_status

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _should_fail(self, data: bytes) -> bool:
        return json.loads(data).get("status") == self._fail_status

    async def record_set(self, key, data):
        if self._should_fail(data):
            raise OSError("record store unavailable")
        await self._inner.record_set(key, data)

    async def record_compare_and_swap(self, key, expected, data):
        if self._should_fail(data):
            raise OSError("record store unavailable")
        return await self._inner.record_compare_and_swap(key, expected, data)


def test_completion_is_not_published_when_the_record_write_fails(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(_FlakyRecordBackend(storage, fail_status="completed"))
    asyncio.run(store.upsert("video-1", _job()))
    asyncio.run(storage.save("video-1", b"video-bytes"))

    with pytest.raises(OSError, match="record store unavailable"):
        asyncio.run(
            store.update_fields(
                "video-1",
                {"status": VideoGenerationStatus.COMPLETED, "file_name": "video-1.mp4"},
                durable=True,
            )
        )

    # The client never sees a completion that is not durable.
    job = asyncio.run(store.get("video-1"))
    assert job is not None and job.status is VideoGenerationStatus.QUEUED
    assert json.loads(asyncio.run(storage.record_get("video-1")))["status"] == "queued"

    # After a restart, a complete artifact is recovered (promoted) instead of
    # being deleted; the client-visible completion never existed before that.
    restarted = VideoStore(storage)
    assert asyncio.run(restarted.reconcile_orphans()) == []
    job = asyncio.run(restarted.get("video-1"))
    assert job is not None and job.status is VideoGenerationStatus.COMPLETED
    assert job.file_name == "video-1.mp4"
    assert asyncio.run(storage.open("video-1")) is not None


def test_acknowledged_completion_survives_restart_with_sidecar(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(storage)
    asyncio.run(store.upsert("video-1", _job()))
    asyncio.run(storage.save("video-1", b"mp4"))
    asyncio.run(storage.save(lidar_storage_key("video-1"), b"LIDAR"))

    asyncio.run(
        store.update_fields(
            "video-1",
            {"status": VideoGenerationStatus.COMPLETED, "file_name": "video-1.mp4", "lidar": None},
            durable=True,
        )
    )

    restarted = VideoStore(storage)
    assert asyncio.run(restarted.reconcile_orphans()) == []

    job = asyncio.run(restarted.get("video-1"))
    assert job is not None and job.status is VideoGenerationStatus.COMPLETED
    assert asyncio.run(storage.open("video-1")) is not None
    assert asyncio.run(storage.open(lidar_storage_key("video-1"))) is not None


def test_reconcile_removes_the_lidar_sidecar_of_an_interrupted_job(tmp_path):
    storage = build_file_storage(tmp_path)
    first = VideoStore(storage)
    asyncio.run(first.upsert("video-1", _job("video-1", VideoGenerationStatus.IN_PROGRESS)))
    asyncio.run(storage.save(lidar_storage_key("video-1"), b"partial-lidar"))

    restarted = VideoStore(storage)
    assert asyncio.run(restarted.reconcile_orphans()) == ["video-1"]

    assert asyncio.run(storage.open("video-1")) is None
    assert asyncio.run(storage.open(lidar_storage_key("video-1"))) is None
    job = asyncio.run(restarted.get("video-1"))
    assert job is not None and job.status is VideoGenerationStatus.FAILED


def test_reconcile_promotes_a_job_with_an_existing_artifact(tmp_path):
    storage = build_file_storage(tmp_path)
    first = VideoStore(storage)
    job = _job("video-1", VideoGenerationStatus.IN_PROGRESS).model_copy(update={"lidar": _lidar()})
    asyncio.run(first.upsert("video-1", job))
    asyncio.run(storage.save("video-1", b"complete-mp4"))
    asyncio.run(storage.save(lidar_storage_key("video-1"), b"complete-lidar"))

    restarted = VideoStore(storage)
    assert asyncio.run(restarted.reconcile_orphans()) == []

    job = asyncio.run(restarted.get("video-1"))
    assert job is not None and job.status is VideoGenerationStatus.COMPLETED
    assert job.progress == 100
    assert job.file_name == "video-1.mp4"
    assert job.lidar is not None
    assert asyncio.run(storage.open("video-1")) is not None
    assert asyncio.run(storage.open(lidar_storage_key("video-1"))) is not None


def test_reconcile_promotes_a_job_without_a_missing_lidar_descriptor(tmp_path):
    storage = build_file_storage(tmp_path)
    first = VideoStore(storage)
    job = _job("video-1", VideoGenerationStatus.IN_PROGRESS).model_copy(update={"lidar": _lidar()})
    asyncio.run(first.upsert("video-1", job))
    asyncio.run(storage.save("video-1", b"complete-mp4"))

    restarted = VideoStore(storage)
    assert asyncio.run(restarted.reconcile_orphans()) == []

    job = asyncio.run(restarted.get("video-1"))
    assert job is not None and job.status is VideoGenerationStatus.COMPLETED
    assert job.lidar is None
    assert asyncio.run(storage.open("video-1")) is not None


class _FlakyReadBackend:
    """Fail the first ``record_get`` calls, then behave normally."""

    def __init__(self, inner, *, failures: int) -> None:
        self._inner = inner
        self._remaining = failures

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def record_get(self, key):
        if self._remaining > 0:
            self._remaining -= 1
            raise OSError("transient read failure")
        return await self._inner.record_get(key)


def test_load_retries_records_that_fail_to_read(tmp_path):
    storage = build_file_storage(tmp_path)
    writer = VideoStore(storage)
    asyncio.run(writer.upsert("video-1", _job("video-1", VideoGenerationStatus.IN_PROGRESS)))

    restarted = VideoStore(_FlakyReadBackend(storage, failures=1))
    assert asyncio.run(restarted.load(attempts=3, retry_delay=0)) == 1

    # Because the record was read after the retry, recovery can fail the job
    # instead of leaving it in progress forever.
    assert asyncio.run(restarted.reconcile_orphans()) == ["video-1"]
    job = asyncio.run(restarted.get("video-1"))
    assert job is not None and job.status is VideoGenerationStatus.FAILED
    assert asyncio.run(storage.open("video-1")) is None


def test_load_keeps_going_when_a_record_never_loads(tmp_path, caplog):
    storage = build_file_storage(tmp_path)
    writer = VideoStore(storage)
    asyncio.run(writer.upsert("video-1", _job()))
    asyncio.run(writer.upsert("video-2", _job("video-2")))

    restarted = VideoStore(_FlakyReadBackend(storage, failures=99))
    assert asyncio.run(restarted.load(attempts=2, retry_delay=0)) == 0
    assert asyncio.run(restarted.list_values()) == []


def test_second_server_does_not_reconcile_a_live_jobs_record(tmp_path):
    storage = build_file_storage(tmp_path)
    first = VideoStore(storage)
    first_lease = BackendLease(storage)
    assert asyncio.run(first_lease.acquire()) is True
    asyncio.run(first.upsert("video-1", _job("video-1", VideoGenerationStatus.IN_PROGRESS)))
    asyncio.run(storage.save("video-1", b"partial-mp4"))
    asyncio.run(storage.save(lidar_storage_key("video-1"), b"partial-lidar"))

    # A second process over the same prefix must not take ownership, so it never
    # reaches the destructive recovery below.
    second_lease = BackendLease(storage)
    assert asyncio.run(second_lease.acquire()) is False

    assert asyncio.run(storage.record_get("video-1")) is not None
    assert asyncio.run(storage.open("video-1")) is not None
    assert asyncio.run(storage.open(lidar_storage_key("video-1"))) is not None


def test_restart_after_the_owner_exits_reconciles_interrupted_jobs(tmp_path):
    storage = build_file_storage(tmp_path)
    first = VideoStore(storage)
    first_lease = BackendLease(storage)
    assert asyncio.run(first_lease.acquire()) is True
    asyncio.run(first.upsert("video-1", _job("video-1", VideoGenerationStatus.IN_PROGRESS)))
    asyncio.run(first_lease.release())

    second_lease = BackendLease(storage)
    assert asyncio.run(second_lease.acquire()) is True
    restarted = VideoStore(storage)
    assert asyncio.run(restarted.reconcile_orphans()) == ["video-1"]
    job = asyncio.run(restarted.get("video-1"))
    assert job is not None and job.status is VideoGenerationStatus.FAILED
    assert asyncio.run(storage.open("video-1")) is None


def test_a_second_server_recovers_only_after_the_owner_goes_stale(tmp_path):
    storage = build_file_storage(tmp_path)
    first = VideoStore(storage)
    first_lease = BackendLease(storage)
    assert asyncio.run(first_lease.acquire()) is True
    asyncio.run(first.upsert("video-1", _job("video-1", VideoGenerationStatus.IN_PROGRESS)))

    recovered: list[list[str]] = []

    async def on_acquired() -> None:
        restarted = VideoStore(storage)
        recovered.append(await restarted.reconcile_orphans())

    async def scenario() -> None:
        second_lease = BackendLease(storage, ttl_seconds=1, on_acquired=on_acquired)
        # The live owner blocks recovery...
        assert await second_lease.acquire() is False
        await second_lease.start()
        try:
            await asyncio.sleep(0.5)
            assert recovered == []
            # ...but once its heartbeat is older than the TTL, the retry loop
            # takes over and recovers its interrupted jobs.
            stale = json.loads(await storage.record_get(".owner"))
            stale["heartbeat_at"] -= 10
            await storage.record_set(".owner", json.dumps(stale).encode())
            await asyncio.sleep(1.5)
        finally:
            await second_lease.release()

    asyncio.run(scenario())
    assert recovered == [["video-1"]]
    job = asyncio.run(VideoStore(storage).get("video-1"))
    assert job is not None and job.status is VideoGenerationStatus.FAILED
    assert asyncio.run(storage.open("video-1")) is None


def test_an_abandoned_lease_is_taken_over(tmp_path):
    storage = build_file_storage(tmp_path)
    stale = BackendLease(storage, owner_id="dead")
    assert asyncio.run(stale.acquire()) is True
    # Age the heartbeat beyond the TTL: the owner is gone.
    record = json.loads(asyncio.run(storage.record_get(".owner")))
    record["heartbeat_at"] -= 10 * 60
    asyncio.run(storage.record_set(".owner", json.dumps(record).encode()))

    fresh = BackendLease(storage, owner_id="alive")
    assert asyncio.run(fresh.acquire()) is True
    lease = json.loads(asyncio.run(storage.record_get(".owner")))
    assert lease["owner"] == "alive"


def test_the_ownership_record_is_not_listed_as_a_job(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(storage)
    asyncio.run(store.upsert("video-1", _job()))
    lease = BackendLease(storage)
    assert asyncio.run(lease.acquire()) is True

    assert asyncio.run(storage.record_keys()) == ["video-1"]
    assert asyncio.run(store.load()) == 1

    asyncio.run(lease.release())
    released = json.loads(asyncio.run(storage.record_get(".owner")))
    assert released["released"] is True and released["owner"] == ""
    # The released record is ignored by job enumeration and can be taken over.
    assert asyncio.run(storage.record_keys()) == ["video-1"]
    next_lease = BackendLease(storage)
    assert asyncio.run(next_lease.acquire()) is True


def test_two_contenders_only_one_owns_the_prefix(tmp_path):
    storage = build_file_storage(tmp_path)
    first = BackendLease(storage, owner_id="first")
    second = BackendLease(storage, owner_id="second")

    assert asyncio.run(first.acquire()) is True
    # The record now exists, so the create-if-absent path loses for the other one.
    assert asyncio.run(second.acquire()) is False
    lease = json.loads(asyncio.run(storage.record_get(".owner")))
    assert lease["owner"] == "first"


def test_an_uncertain_lease_read_never_grants_ownership(tmp_path):
    storage = build_file_storage(tmp_path)

    class _Unreadable:
        def __getattr__(self, name):
            return getattr(storage, name)

        async def record_get(self, key):
            raise OSError("lease store unavailable")

    lease = BackendLease(_Unreadable())
    assert asyncio.run(lease.acquire()) is False
    assert lease.held is False
    # Nothing was written: an unknown owner must not be overwritten.
    assert asyncio.run(storage.record_get(".owner")) is None


def test_reconcile_skips_jobs_that_are_still_running_here(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(storage)
    asyncio.run(store.upsert("video-live", _job("video-live", VideoGenerationStatus.IN_PROGRESS)))
    asyncio.run(store.upsert("video-dead", _job("video-dead", VideoGenerationStatus.IN_PROGRESS)))
    asyncio.run(storage.save("video-live", b"artifact"))
    asyncio.run(storage.save(lidar_storage_key("video-dead"), b"partial-lidar"))

    orphaned = asyncio.run(store.reconcile_orphans(skip=["video-live"]))

    assert orphaned == ["video-dead"]
    live = asyncio.run(store.get("video-live"))
    assert live is not None and live.status is VideoGenerationStatus.IN_PROGRESS
    assert asyncio.run(storage.open("video-live")) is not None
    dead = asyncio.run(store.get("video-dead"))
    assert dead is not None and dead.status is VideoGenerationStatus.FAILED
    assert asyncio.run(storage.open(lidar_storage_key("video-dead"))) is None


def test_reconcile_without_a_backend_is_a_no_op():
    store = VideoStore(None)
    asyncio.run(store.upsert("video-1", _job()))

    assert asyncio.run(store.reconcile_orphans()) == ["video-1"]
    job = asyncio.run(store.get("video-1"))
    assert job is not None and job.status is VideoGenerationStatus.FAILED


def test_upsert_fails_when_record_cannot_be_persisted():
    class _BrokenBackend:
        async def record_set(self, key, data):
            raise OSError("storage down")

        async def record_get(self, key):
            return None

        async def record_pop(self, key):
            return None

        async def record_keys(self):
            return []

        async def delete_artifact(self, key):
            return False

    store = VideoStore(_BrokenBackend())
    with pytest.raises(OSError, match="storage down"):
        asyncio.run(store.upsert("video-1", _job()))

    assert asyncio.run(store.get("video-1")) is None


def test_remove_many_evicts_expired_jobs_and_controls(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(storage)
    asyncio.run(store.upsert("video-1", _job()))
    asyncio.run(store.upsert("video-2", _job("video-2")))
    asyncio.run(store.register_job_owner("video-1"))
    asyncio.run(storage.delete("video-1"))

    asyncio.run(store.remove_many(["video-1"]))

    assert [job.id for job in asyncio.run(store.list_values())] == ["video-2"]
    assert asyncio.run(storage.record_get(".jobs/video-1/owner")) is None


def test_multi_worker_jobs_are_shared_and_protected_by_worker_presence(tmp_path):
    storage = build_file_storage(tmp_path)
    worker_a = VideoStore(storage, worker_ttl_seconds=30)
    worker_b = VideoStore(storage, worker_ttl_seconds=30)

    async def scenario():
        await worker_a.start()
        await worker_b.start()
        try:
            await worker_a.upsert("video-1", _job("video-1", VideoGenerationStatus.IN_PROGRESS))
            await worker_a.register_job_owner("video-1")
            job = await worker_b.get("video-1")
            assert job is not None and job.status is VideoGenerationStatus.IN_PROGRESS
            assert [j.id for j in await worker_b.list_values()] == ["video-1"]
            # A live owner worker keeps its job out of orphan recovery.
            assert await worker_b.reconcile_orphans() == []
            # Cross-worker cancel request is visible to the owner.
            assert await worker_b.request_cancel("video-1") is True
            assert await worker_a.is_cancel_requested("video-1") is True
            # Once the owner exits, the job is an orphan and gets failed.
            await worker_a.stop()
            assert await worker_b.reconcile_orphans() == ["video-1"]
            failed = await worker_b.get("video-1")
            assert failed is not None and failed.status is VideoGenerationStatus.FAILED
        finally:
            await worker_a.stop()
            await worker_b.stop()

    asyncio.run(scenario())


def test_worker_stop_removes_presence_record(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(storage)
    asyncio.run(store.start())
    key = store._worker_record_key(store.worker_id)
    assert asyncio.run(storage.record_get(key)) is not None
    asyncio.run(store.stop())
    assert asyncio.run(storage.record_get(key)) is None


def test_pop_removes_controls_and_propagates_record_errors(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(storage)
    asyncio.run(store.upsert("video-1", _job()))
    asyncio.run(store.register_job_owner("video-1"))

    assert asyncio.run(store.pop("video-1")) is not None
    assert asyncio.run(storage.record_get("video-1")) is None
    assert asyncio.run(storage.record_get(".jobs/video-1/owner")) is None

    class _PopFails:
        def __getattr__(self, name):
            return getattr(storage, name)

        async def record_pop(self, key):
            raise OSError("pop failed")

    with pytest.raises(OSError, match="pop failed"):
        asyncio.run(VideoStore(_PopFails()).pop("video-1"))


def test_lease_release_does_not_overwrite_a_new_owner(tmp_path):
    storage = build_file_storage(tmp_path)
    lease = BackendLease(storage, owner_id="old")
    assert asyncio.run(lease.acquire()) is True

    # Simulate another owner taking over after a stall.
    new_record = {"owner": "new", "heartbeat_at": time.time(), "pid": 1, "epoch": 2, "released": False}
    asyncio.run(storage.record_set(".owner", json.dumps(new_record).encode()))

    asyncio.run(lease.release())
    current = json.loads(asyncio.run(storage.record_get(".owner")))
    assert current["owner"] == "new"


def test_lease_heartbeat_drops_ownership_after_takeover(tmp_path):
    storage = build_file_storage(tmp_path)
    lost: list[bool] = []

    async def on_lost() -> None:
        lost.append(True)

    async def scenario():
        lease = BackendLease(storage, owner_id="old", ttl_seconds=1, on_lost=on_lost)
        assert await lease.acquire() is True
        await lease.start()
        try:
            new_record = {"owner": "new", "heartbeat_at": time.time(), "pid": 1, "epoch": 2, "released": False}
            await storage.record_set(".owner", json.dumps(new_record).encode())
            await asyncio.sleep(0.7)
            assert lease.held is False
        finally:
            await lease.release()

    asyncio.run(scenario())
    assert lost == [True]


def test_concurrent_record_create_and_cas_have_single_winner(tmp_path):
    storage = build_file_storage(tmp_path)

    async def scenario():
        created = await asyncio.gather(*(storage.record_create("race", str(i).encode()) for i in range(8)))
        assert sum(created) == 1
        winner = await storage.record_get("race")
        swapped = await asyncio.gather(
            *(storage.record_compare_and_swap("race", winner, f"new-{i}".encode()) for i in range(8))
        )
        assert sum(swapped) == 1

    asyncio.run(scenario())


def test_plain_store_reconcile_is_a_no_op():
    store: AsyncDictStore[VideoResponse] = AsyncDictStore()
    asyncio.run(store.upsert("video-1", _job()))

    assert asyncio.run(store.reconcile_orphans()) == []


def test_cleanup_stale_controls_removes_dead_workers_and_orphan_job_controls(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(storage, worker_id="current", worker_ttl_seconds=10)
    asyncio.run(store.start())
    try:
        now = time.time()
        asyncio.run(
            storage.record_set(
                ".workers/dead",
                json.dumps({"worker_id": "dead", "pid": 1, "heartbeat_at": now - 100}).encode(),
            )
        )
        asyncio.run(
            storage.record_set(
                ".workers/live",
                json.dumps({"worker_id": "live", "pid": 2, "heartbeat_at": now}).encode(),
            )
        )
        asyncio.run(storage.record_set(".jobs/video-orphan/owner", b"{}"))
        asyncio.run(storage.record_set(".jobs/video-orphan/cancel", b"{}"))
        asyncio.run(store.upsert("video-live", _job("video-live")))
        asyncio.run(storage.record_set(".jobs/video-live/owner", b"{}"))

        removed = asyncio.run(store.cleanup_stale_controls(now=now))

        assert removed == 3
        assert asyncio.run(storage.record_get(".workers/dead")) is None
        assert asyncio.run(storage.record_get(".workers/live")) is not None
        assert asyncio.run(storage.record_get(".workers/current")) is not None
        assert asyncio.run(storage.record_get(".jobs/video-orphan/owner")) is None
        assert asyncio.run(storage.record_get(".jobs/video-orphan/cancel")) is None
        assert asyncio.run(storage.record_get(".jobs/video-live/owner")) is not None
    finally:
        asyncio.run(store.stop())


def test_release_job_owner_allows_active_only_reconcile(tmp_path):
    storage = build_file_storage(tmp_path)
    writer = VideoStore(storage)
    asyncio.run(writer.upsert("video-1", _job("video-1", VideoGenerationStatus.IN_PROGRESS)))
    asyncio.run(writer.register_job_owner("video-1"))
    asyncio.run(storage.save("video-1", b"complete-mp4"))
    asyncio.run(writer.release_job_owner("video-1"))

    restarted = VideoStore(storage)
    assert asyncio.run(restarted.reconcile_orphans(active_only=True)) == []

    job = asyncio.run(restarted.get("video-1"))
    assert job is not None and job.status is VideoGenerationStatus.COMPLETED
    assert job.file_name == "video-1.mp4"
    assert asyncio.run(storage.record_get(".jobs/video-1/owner")) is None


class _CountingBackend:
    def __init__(self, inner):
        self._inner = inner
        self.reads: list[str] = []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def record_get(self, key):
        self.reads.append(key)
        return await self._inner.record_get(key)


def test_active_only_reconcile_does_not_read_terminal_history(tmp_path):
    storage = build_file_storage(tmp_path)
    writer = VideoStore(storage)
    for idx in range(3):
        video_id = f"video-done-{idx}"
        asyncio.run(writer.upsert(video_id, _job(video_id, VideoGenerationStatus.COMPLETED)))
    asyncio.run(writer.upsert("video-orphan", _job("video-orphan", VideoGenerationStatus.IN_PROGRESS)))
    asyncio.run(writer.register_job_owner("video-orphan"))
    asyncio.run(writer.release_job_owner("video-orphan"))
    asyncio.run(storage.save("video-orphan", b"complete-mp4"))

    counting = _CountingBackend(storage)
    restarted = VideoStore(counting)
    assert asyncio.run(restarted.reconcile_orphans(active_only=True)) == []

    assert "video-orphan" in counting.reads
    assert not any(key.startswith("video-done-") for key in counting.reads)
    job = asyncio.run(restarted.get("video-orphan"))
    assert job is not None and job.status is VideoGenerationStatus.COMPLETED


def test_list_values_reuses_unchanged_record_cache(tmp_path):
    storage = build_file_storage(tmp_path)
    counting = _CountingBackend(storage)
    store = VideoStore(counting)
    asyncio.run(store.upsert("video-1", _job("video-1")))
    asyncio.run(store.upsert("video-2", _job("video-2")))

    assert [job.id for job in asyncio.run(store.list_values())] == ["video-1", "video-2"]
    assert set(counting.reads) == {"video-1", "video-2"}
    counting.reads.clear()

    assert [job.id for job in asyncio.run(store.list_values())] == ["video-1", "video-2"]
    assert counting.reads == []

    asyncio.run(store.update_fields("video-1", {"status": VideoGenerationStatus.COMPLETED}))
    counting.reads.clear()
    jobs = {job.id: job for job in asyncio.run(store.list_values())}
    assert jobs["video-1"].status is VideoGenerationStatus.COMPLETED
    assert counting.reads == ["video-1"]


def test_prune_expired_jobs_removes_old_terminal_jobs_and_artifacts(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(storage)
    now = int(time.time())
    old = now - 10_000
    old_completed = _job("video-old", VideoGenerationStatus.COMPLETED).model_copy(
        update={"created_at": old, "completed_at": old, "file_name": "video-old.mp4"}
    )
    old_failed = _job("video-failed", VideoGenerationStatus.FAILED).model_copy(
        update={"created_at": old, "completed_at": old}
    )
    fresh = _job("video-fresh", VideoGenerationStatus.COMPLETED).model_copy(
        update={"created_at": now, "completed_at": now, "file_name": "video-fresh.mp4"}
    )
    asyncio.run(store.upsert("video-old", old_completed))
    asyncio.run(store.upsert("video-failed", old_failed))
    asyncio.run(store.upsert("video-fresh", fresh))
    asyncio.run(storage.save("video-old", b"old-mp4"))
    asyncio.run(storage.save(lidar_storage_key("video-old"), b"old-lidar"))
    asyncio.run(storage.save("video-fresh", b"fresh-mp4"))

    removed = asyncio.run(store.prune_expired_jobs(now=now, retention_seconds=3600))

    assert removed == 2
    assert asyncio.run(storage.record_get("video-old")) is None
    assert asyncio.run(storage.record_get("video-failed")) is None
    assert asyncio.run(storage.open("video-old")) is None
    assert asyncio.run(storage.open(lidar_storage_key("video-old"))) is None
    assert asyncio.run(storage.record_get("video-fresh")) is not None
    assert asyncio.run(storage.open("video-fresh")) is not None


def test_prune_respects_longer_file_ttl_and_record_expiry(tmp_path):
    storage = build_file_storage(tmp_path, default_ttl=30 * 24 * 60 * 60, sweep_interval=300)
    store = VideoStore(storage)
    now = int(time.time())
    eight_days_ago = now - 8 * 24 * 60 * 60

    with_expiry = _job("video-expiring", VideoGenerationStatus.COMPLETED).model_copy(
        update={
            "created_at": eight_days_ago,
            "completed_at": eight_days_ago,
            "expires_at": now + 22 * 24 * 60 * 60,
            "file_name": "video-expiring.mp4",
        }
    )
    without_expiry = _job("video-ttl", VideoGenerationStatus.COMPLETED).model_copy(
        update={
            "created_at": eight_days_ago,
            "completed_at": eight_days_ago,
            "file_name": "video-ttl.mp4",
        }
    )
    old = _job("video-old", VideoGenerationStatus.COMPLETED).model_copy(
        update={
            "created_at": now - 31 * 24 * 60 * 60,
            "completed_at": now - 31 * 24 * 60 * 60,
            "file_name": "video-old.mp4",
        }
    )
    for job in (with_expiry, without_expiry, old):
        asyncio.run(store.upsert(job.id, job))
        asyncio.run(storage.save(job.id, b"mp4"))

    removed = asyncio.run(store.prune_expired_jobs(now=now, retention_seconds=DEFAULT_JOB_RECORD_RETENTION_SECONDS))

    assert removed == 1
    assert asyncio.run(storage.record_get("video-expiring")) is not None
    assert asyncio.run(storage.open("video-expiring")) is not None
    assert asyncio.run(storage.record_get("video-ttl")) is not None
    assert asyncio.run(storage.open("video-ttl")) is not None
    assert asyncio.run(storage.record_get("video-old")) is None
    assert asyncio.run(storage.open("video-old")) is None


def test_reconcile_keeps_fresh_owner_control_before_job_record(tmp_path):
    storage = build_file_storage(tmp_path)
    creating = VideoStore(storage, worker_id="creating")
    leader = VideoStore(storage, worker_id="leader")
    asyncio.run(creating.start())
    try:
        asyncio.run(creating.register_job_owner("video-new"))
        assert asyncio.run(leader.cleanup_stale_controls()) == 0
        assert asyncio.run(leader.reconcile_orphans(active_only=True)) == []
        owner = json.loads(asyncio.run(storage.record_get(".jobs/video-new/owner")))
        assert owner["owner"] == "creating"

        asyncio.run(creating.upsert("video-new", _job("video-new")))
        assert asyncio.run(leader.reconcile_orphans()) == []
        job = asyncio.run(leader.get("video-new"))
        assert job is not None and job.status is VideoGenerationStatus.QUEUED
        owner = json.loads(asyncio.run(storage.record_get(".jobs/video-new/owner")))
        assert owner["owner"] == "creating"
    finally:
        asyncio.run(creating.stop())


def test_cleanup_stale_controls_removes_aged_owner_without_job_record(tmp_path):
    storage = build_file_storage(tmp_path)
    store = VideoStore(storage)
    now = int(time.time())
    asyncio.run(
        storage.record_set(
            ".jobs/video-old/owner",
            json.dumps({"owner": "dead", "created_at": now - 120}).encode(),
        )
    )

    assert asyncio.run(store.cleanup_stale_controls(now=now)) == 1
    assert asyncio.run(storage.record_get(".jobs/video-old/owner")) is None


def test_review_gap_start_requires_presence_registration(tmp_path):
    storage = build_file_storage(tmp_path)
    target_key = ".workers/w1"

    class _FailInitialPresence:
        def __init__(self, inner):
            self._inner = inner
            self._failed = False

        def __getattr__(self, name):
            return getattr(self._inner, name)

        async def record_set(self, key, data):
            if key == target_key and not self._failed:
                self._failed = True
                raise OSError("presence store unavailable")
            await self._inner.record_set(key, data)

    async def scenario():
        store = VideoStore(_FailInitialPresence(storage), worker_id="w1")
        start_error = None
        try:
            await store.start()
        except Exception as exc:
            start_error = exc
        try:
            if start_error is None:
                assert await storage.record_get(target_key) is not None
                await store.upsert("video-gap", _job("video-gap", VideoGenerationStatus.IN_PROGRESS))
                await store.register_job_owner("video-gap")
                leader = VideoStore(storage, worker_id="leader")
                assert await leader.reconcile_orphans() == []
                job = await leader.get("video-gap")
                assert job is not None and job.status is VideoGenerationStatus.IN_PROGRESS
        finally:
            await store.stop()

    asyncio.run(scenario())


def test_review_gap_cleanup_stale_controls_preserves_refreshed_heartbeat(tmp_path):
    import threading

    storage = build_file_storage(tmp_path)
    now = time.time()
    key = ".workers/worker-1"
    stale = json.dumps({"worker_id": "worker-1", "pid": 1, "heartbeat_at": now - 100}).encode()
    fresh = json.dumps({"worker_id": "worker-1", "pid": 1, "heartbeat_at": now}).encode()
    asyncio.run(storage.record_set(key, stale))
    read_done = threading.Event()
    allow_continue = threading.Event()

    class _PauseOnWorkerRead:
        def __init__(self, inner):
            self._inner = inner
            self._paused = False
            self._pause_lock = threading.Lock()

        def __getattr__(self, name):
            return getattr(self._inner, name)

        async def record_get(self, k):
            raw = await self._inner.record_get(k)
            if k == key:
                with self._pause_lock:
                    should_pause = not self._paused
                    self._paused = True
                if should_pause:
                    read_done.set()
                    if not await asyncio.to_thread(allow_continue.wait, 5):
                        raise RuntimeError("test barrier timed out")
            return raw

    proxy = _PauseOnWorkerRead(storage)
    store = VideoStore(proxy, worker_id="current", worker_ttl_seconds=10)

    async def scenario():
        cleanup_task = asyncio.create_task(store.cleanup_stale_controls(now=now))
        assert await asyncio.to_thread(read_done.wait, 2)
        await storage.record_set(key, fresh)
        allow_continue.set()
        return await cleanup_task, await storage.record_get(key)

    removed, final = asyncio.run(scenario())

    assert removed == 0
    assert final == fresh


def test_review_gap_active_only_lists_only_control_directories(tmp_path, monkeypatch):
    storage = build_file_storage(tmp_path)
    writer = VideoStore(storage)
    for idx in range(4):
        video_id = f"video-done-{idx}"
        asyncio.run(writer.upsert(video_id, _job(video_id, VideoGenerationStatus.COMPLETED)))
    asyncio.run(writer.upsert("video-live", _job("video-live", VideoGenerationStatus.IN_PROGRESS)))
    asyncio.run(writer.register_job_owner("video-live"))
    listed_paths = []

    class _RecordingOp:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def list(self, path, *args, **kwargs):
            listed_paths.append(path)
            return self._inner.list(path, *args, **kwargs)

    monkeypatch.setattr(storage, "_op", _RecordingOp(storage._op))
    restarted = VideoStore(storage)
    asyncio.run(restarted.reconcile_orphans(active_only=True))

    assert listed_paths
    assert all(path.startswith("meta/.") for path in listed_paths), listed_paths
