# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import contextlib
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError
from vllm.logger import init_logger

from vllm_omni.entrypoints.openai.protocol.videos import VideoError, VideoGenerationStatus, VideoResponse
from vllm_omni.entrypoints.openai.storage import STORAGE_MANAGER
from vllm_omni.entrypoints.openai.storage.base import StorageBackend
from vllm_omni.entrypoints.openai.video.paths import is_lidar_storage_key, lidar_storage_key

logger = init_logger(__name__)

T = TypeVar("T", bound=BaseModel)
U = TypeVar("U")

ORPHANED_JOB_MESSAGE = "The server restarted before this job finished; please submit the request again."

# Internal control records live under dotted keys, which `record_keys()` skips.
WORKER_RECORD_PREFIX = ".workers/"
JOB_CONTROL_PREFIX = ".jobs/"

#: An API worker is considered alive while its presence heartbeat is younger than this.
WORKER_LEASE_TTL_SECONDS = 90.0
WORKER_HEARTBEAT_INTERVAL_SECONDS = 15.0
#: Terminal job records retained for this long even when artifact TTL is unset.
DEFAULT_JOB_RECORD_RETENTION_SECONDS = 7 * 24 * 60 * 60
#: Grace period for controls whose job record is written immediately after them.
JOB_CONTROL_GRACE_SECONDS = 60.0
_CAS_RETRIES = 3


@contextlib.contextmanager
def _log_exceptions(log: Any, message: str):
    try:
        yield
    except Exception:
        log.warning(message, exc_info=True)


class TaskRegistry:
    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> asyncio.Task[None] | None:
        async with self._lock:
            return self._tasks.get(key)

    async def keys(self) -> list[str]:
        """Jobs whose generation task is still running in this process."""
        async with self._lock:
            return list(self._tasks)

    async def pop(self, key: str) -> asyncio.Task[None] | None:
        async with self._lock:
            return self._tasks.pop(key, None)

    async def upsert(self, key: str, task: asyncio.Task[None]) -> None:
        def _cleanup(_: asyncio.Task[None]) -> None:
            asyncio.create_task(self.pop(key))

        task.add_done_callback(_cleanup)

        async with self._lock:
            self._tasks[key] = task


class AsyncDictStore(Generic[T]):
    """A small async-safe in-memory key-value store for dict items.

    This encapsulates the usual pattern of a module-level dict guarded by
    an asyncio.Lock and provides simple CRUD methods that are safe to call
    concurrently from FastAPI request handlers and background tasks.
    """

    def __init__(self) -> None:
        self._items: dict[str, T] = {}
        self._lock = asyncio.Lock()

    async def upsert(self, key: str, value: T) -> None:
        async with self._lock:
            self._items[key] = value

    async def update_fields(self, key: str, updates: dict[str, Any]) -> T | None:
        async with self._lock:
            item: T | None = self._items.get(key)
            if item is None:
                return None
            new_item = item.model_copy(update=updates)
            self._items[key] = new_item
            return new_item

    async def get(self, key: str) -> T | None:
        async with self._lock:
            return self._items.get(key)

    async def pop(self, key: str) -> T | None:
        async with self._lock:
            return self._items.pop(key, None)

    async def remove_many(self, keys: list[str]) -> None:
        async with self._lock:
            for key in keys:
                self._items.pop(key, None)

    async def list_values(self) -> list[T]:
        async with self._lock:
            return list(self._items.values())

    async def reconcile_orphans(self) -> list[str]:
        """Fail records that a previous process left unfinished.

        Stores that persist their items override this; the in-memory store has
        nothing that can outlive the process, so it is a no-op.
        """
        return []


def _is_job_record_key(key: str) -> bool:
    return bool(key) and not key.startswith(".") and not is_lidar_storage_key(key)


class VideoStore(AsyncDictStore[VideoResponse]):
    """Video job records backed by the shared storage record layer.

    Job records in ``meta/{video_id}.json`` are the source of truth across API
    workers: reads go through the backend (with a small in-memory cache), and
    writes are persisted with compare-and-swap where the backend supports it.
    Each running job also gets internal control records under ``.jobs/{id}/``:

    * ``owner``  — the worker id that is generating the job;
    * ``cancel`` — a marker any worker can set to request cancellation.

    Each API worker registers a heartbeat under ``.workers/{worker_id}`` so the
    maintenance leader (see ``BackendLease``) can distinguish live jobs from
    jobs orphaned by a dead worker during startup reconciliation.
    """

    def __init__(
        self,
        backend: StorageBackend | None = None,
        *,
        worker_id: str | None = None,
        worker_ttl_seconds: float = WORKER_LEASE_TTL_SECONDS,
        worker_heartbeat_interval: float = WORKER_HEARTBEAT_INTERVAL_SECONDS,
    ) -> None:
        super().__init__()
        self._backend = backend
        self._worker_id = worker_id or uuid.uuid4().hex
        self._worker_ttl_seconds = worker_ttl_seconds
        self._worker_heartbeat_interval = worker_heartbeat_interval
        self._worker_task: asyncio.Task[None] | None = None
        self._worker_registered = False
        self._record_cache: dict[str, tuple[str | None, VideoResponse]] = {}

    # ---- worker identity / presence ------------------------------------
    @property
    def worker_id(self) -> str:
        return self._worker_id

    @staticmethod
    def _worker_record_key(worker_id: str) -> str:
        return f"{WORKER_RECORD_PREFIX}{worker_id}"

    @staticmethod
    def _owner_record_key(key: str) -> str:
        return f"{JOB_CONTROL_PREFIX}{key}/owner"

    @staticmethod
    def _cancel_record_key(key: str) -> str:
        return f"{JOB_CONTROL_PREFIX}{key}/cancel"

    async def _touch_worker_presence(self) -> None:
        if self._backend is None:
            return
        payload = json.dumps(
            {
                "worker_id": self._worker_id,
                "pid": os.getpid(),
                "heartbeat_at": time.time(),
            }
        ).encode()
        await self._backend.record_set(self._worker_record_key(self._worker_id), payload)
        self._worker_registered = True

    async def start(self) -> None:
        """Register this API worker and keep its presence heartbeat fresh."""
        if self._backend is None:
            return
        if self._worker_task is None or self._worker_task.done():
            # Presence is required before this worker may accept jobs; another
            # worker's maintenance leader relies on it to decide liveness.
            await self._touch_worker_presence()
            self._worker_task = asyncio.create_task(self._worker_heartbeat_loop())

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
            self._worker_task = None
        if self._backend is not None and self._worker_registered:
            with _log_exceptions(logger, "Failed to unregister API worker presence"):
                await self._backend.record_pop(self._worker_record_key(self._worker_id))
        self._worker_registered = False

    async def _worker_heartbeat_loop(self) -> None:
        while True:
            await asyncio.sleep(self._worker_heartbeat_interval)
            try:
                await self._touch_worker_presence()
            except Exception:
                logger.warning("Failed to refresh API worker presence", exc_info=True)

    async def is_worker_alive(self, worker_id: str) -> bool:
        if worker_id == self._worker_id:
            return True
        if self._backend is None:
            return False
        try:
            raw = await self._backend.record_get(self._worker_record_key(worker_id))
        except Exception:
            # Cannot verify liveness: fail safe against deleting live jobs.
            logger.warning("Could not read worker presence for %s", worker_id, exc_info=True)
            return True
        if raw is None:
            return False
        try:
            data = json.loads(raw)
        except ValueError:
            return False
        heartbeat_at = data.get("heartbeat_at") if isinstance(data, dict) else None
        return isinstance(heartbeat_at, int | float) and time.time() - float(heartbeat_at) < self._worker_ttl_seconds

    # ---- job controls (owner + cancel) ---------------------------------
    async def register_job_owner(self, key: str) -> None:
        if self._backend is None:
            return
        payload = json.dumps({"owner": self._worker_id, "created_at": int(time.time())}).encode()
        await self._backend.record_set(self._owner_record_key(key), payload)

    async def release_job_owner(self, key: str) -> None:
        """Mark the job as unowned so the maintenance leader can recover it.

        Keeping the control record (instead of deleting it) lets active-only
        maintenance passes discover a completed-but-unpersisted job.
        """
        if self._backend is None:
            return
        payload = json.dumps({"owner": "", "released_at": int(time.time())}).encode()
        await self._backend.record_set(self._owner_record_key(key), payload)

    async def job_owner(self, key: str) -> tuple[str | None, bool]:
        """Return ``(owner, known)``; ``known`` is False when the read failed."""
        if self._backend is None:
            return self._worker_id, True
        try:
            raw = await self._backend.record_get(self._owner_record_key(key))
        except Exception:
            logger.warning("Could not read job owner for %s", key, exc_info=True)
            return None, False
        if raw is None:
            return None, True
        try:
            data = json.loads(raw)
        except ValueError:
            return None, True
        owner = data.get("owner") if isinstance(data, dict) else None
        return (owner if isinstance(owner, str) and owner else None), True

    async def request_cancel(self, key: str) -> bool:
        if self._backend is None:
            return False
        payload = json.dumps({"requested_at": int(time.time()), "by": self._worker_id}).encode()
        try:
            await self._backend.record_set(self._cancel_record_key(key), payload)
        except Exception:
            logger.warning("Failed to request cancellation for %s", key, exc_info=True)
            return False
        return True

    async def is_cancel_requested(self, key: str) -> bool:
        if self._backend is None:
            return False
        try:
            return await self._backend.record_get(self._cancel_record_key(key)) is not None
        except Exception:
            logger.warning("Failed to check cancellation for %s", key, exc_info=True)
            return False

    async def clear_job_controls(self, key: str) -> None:
        if self._backend is None:
            return
        keys = [key]
        if not is_lidar_storage_key(key):
            keys.append(lidar_storage_key(key))
        for control_key in keys:
            for record_key in (self._owner_record_key(control_key), self._cancel_record_key(control_key)):
                with _log_exceptions(logger, f"Failed to clear job control record {record_key}"):
                    await self._backend.record_pop(record_key)

    # ---- backend record helpers ----------------------------------------
    async def _read_job_record(self, key: str) -> tuple[VideoResponse | None, bytes | None, bool]:
        """Return ``(item, raw, known)``; ``known`` is False on a read error."""
        if self._backend is None:
            return None, None, True
        try:
            raw = await self._backend.record_get(key)
        except Exception:
            logger.warning("Failed to read job record for %s", key, exc_info=True)
            return None, None, False
        if raw is None:
            return None, None, True
        try:
            item = VideoResponse.model_validate_json(raw)
        except ValidationError:
            logger.warning("Discarding unreadable job record for %s", key, exc_info=True)
            return None, raw, True
        return item, raw, True

    async def _publish(self, key: str, item: VideoResponse | None) -> None:
        async with self._lock:
            if item is None:
                self._items.pop(key, None)
            else:
                self._items[key] = item

    async def _persist_cas(self, key: str, expected: bytes | None, data: bytes) -> bool:
        if self._backend is None:
            return True
        cas = getattr(self._backend, "record_compare_and_swap", None)
        if cas is not None:
            return await cas(key, expected, data)
        if expected is None:
            current = await self._backend.record_get(key)
            if current is not None:
                return False
            await self._backend.record_set(key, data)
            return True
        await self._backend.record_set(key, data)
        return True

    # ---- public API -----------------------------------------------------
    async def upsert(self, key: str, value: VideoResponse) -> None:
        if self._backend is not None:
            # Persisting the initial record is a precondition for accepting a
            # job: other workers (and a restart) must be able to see it.
            await self._backend.record_set(key, value.model_dump_json().encode())
            self._record_cache.pop(key, None)
        await super().upsert(key, value)

    async def update_fields(
        self,
        key: str,
        updates: dict[str, Any],
        *,
        durable: bool = False,
    ) -> VideoResponse | None:
        """Apply ``updates`` to the job record.

        ``durable=True`` publishes the update only after it has been persisted,
        so terminal states cannot be observed before they survive a restart.
        Updates read the latest record first (across workers) and use CAS when
        available so concurrent writers cannot clobber each other.
        """
        if self._backend is None:
            return await super().update_fields(key, updates)

        last_exc: Exception | None = None
        for _ in range(_CAS_RETRIES):
            current, raw, known = await self._read_job_record(key)
            if not known:
                last_exc = RuntimeError(f"Could not read job record for {key}")
                if durable:
                    raise last_exc
                break
            if current is None:
                # The record was removed (e.g. deleted/cancelled by another
                # worker): never resurrect it.
                await self._publish(key, None)
                return None
            item = current.model_copy(update=updates)
            payload = item.model_dump_json().encode()
            try:
                ok = await self._persist_cas(key, raw, payload)
                if not ok:
                    last_exc = RuntimeError(f"Concurrent modification of job record {key}")
                    continue
            except Exception as exc:
                last_exc = exc
                if durable:
                    raise
                logger.warning("Failed to persist job record for %s", key, exc_info=True)
                await self._publish(key, item)
                return item
            await self._publish(key, item)
            self._record_cache.pop(key, None)
            if item.status in (VideoGenerationStatus.COMPLETED, VideoGenerationStatus.FAILED):
                await self.clear_job_controls(key)
            return item

        if durable:
            raise last_exc or RuntimeError(f"Could not persist job record for {key}")
        return await super().get(key)

    async def pop(self, key: str) -> VideoResponse | None:
        if self._backend is not None:
            raw = await self._backend.record_pop(key)
            self._record_cache.pop(key, None)
            async with self._lock:
                item = self._items.pop(key, None)
            if item is None and raw is not None:
                with _log_exceptions(logger, f"Could not parse popped record {key}"):
                    item = VideoResponse.model_validate_json(raw)
            await self.clear_job_controls(key)
            return item
        return await super().pop(key)

    async def get(self, key: str) -> VideoResponse | None:
        if self._backend is None:
            return await super().get(key)
        item, _, known = await self._read_job_record(key)
        if not known:
            return await super().get(key)
        await self._publish(key, item)
        return item

    async def list_values(self) -> list[VideoResponse]:
        if self._backend is None:
            return await super().list_values()
        get_versions = getattr(self._backend, "record_versions", None)
        versions: dict[str, str | None] | None = None
        if get_versions is not None:
            try:
                versions = await get_versions()
            except Exception:
                logger.warning("Failed to enumerate job record versions", exc_info=True)
                versions = None
        if versions is not None and not versions:
            self._record_cache.clear()
            async with self._lock:
                self._items = {}
            return []
        if versions is not None and any(version is not None for version in versions.values()):
            items: list[VideoResponse] = []
            for key, version in versions.items():
                if not _is_job_record_key(key):
                    continue
                cached = self._record_cache.get(key)
                if cached is not None and version is not None and cached[0] == version:
                    items.append(cached[1])
                    continue
                item, _, known = await self._read_job_record(key)
                if item is not None:
                    self._record_cache[key] = (version if known else None, item)
                    items.append(item)
                elif known:
                    self._record_cache.pop(key, None)
            for key in list(self._record_cache):
                if key not in versions:
                    self._record_cache.pop(key, None)
            async with self._lock:
                self._items = {item.id: item for item in items}
            return items
        try:
            keys = await self._backend.record_keys()
        except Exception:
            logger.warning("Failed to enumerate job records", exc_info=True)
            return await super().list_values()
        items = []
        for key in keys:
            if not _is_job_record_key(key):
                continue
            item, _, _ = await self._read_job_record(key)
            if item is not None:
                items.append(item)
        async with self._lock:
            self._items = {item.id: item for item in items}
        return items

    async def load(self, *, attempts: int = 3, retry_delay: float = 0.1) -> int:
        """Warm the in-memory cache from persisted job records."""
        if self._backend is None:
            return 0
        try:
            keys = [key for key in await self._backend.record_keys() if _is_job_record_key(key)]
        except Exception:
            logger.warning("Failed to enumerate persisted job records", exc_info=True)
            return 0

        loaded = 0
        pending = keys
        for attempt in range(1, attempts + 1):
            retry: list[str] = []
            for key in pending:
                item, _, known = await self._read_job_record(key)
                if item is not None:
                    await self._publish(key, item)
                    loaded += 1
                elif not known:
                    retry.append(key)
            pending = retry
            if not pending:
                break
            if attempt < attempts:
                await asyncio.sleep(retry_delay)
        if loaded:
            logger.info("Recovered %d video job record(s) from storage", loaded)
        if pending:
            logger.warning(
                "Could not load %d job record(s) at startup; they stay in progress until the next restart: %s",
                len(pending),
                pending,
            )
        return loaded

    async def remove_many(self, keys: list[str]) -> None:
        await super().remove_many(keys)
        for key in keys:
            self._record_cache.pop(key, None)
            await self.clear_job_controls(key)

    async def _artifact_exists(self, key: str) -> bool | None:
        if self._backend is None:
            return False
        try:
            return await self._backend.open(key) is not None
        except Exception:
            logger.warning("Could not check artifact for %s", key, exc_info=True)
            return None

    async def cleanup_stale_controls(self, *, now: float | None = None) -> int:
        """Remove stale worker presence and job-control records.

        Worker presence records are stale once their heartbeat exceeds the
        worker TTL; job control records are stale once their job record no
        longer exists. Only the maintenance leader calls this.
        """
        if self._backend is None:
            return 0
        now_ts = time.time() if now is None else now
        try:
            control_keys = await self._backend.control_record_keys()
        except Exception:
            logger.warning("Failed to enumerate video control records", exc_info=True)
            return 0
        removed = 0
        for control_key in control_keys:
            expected_raw: bytes | None = None
            if control_key.startswith(WORKER_RECORD_PREFIX):
                if control_key == self._worker_record_key(self._worker_id):
                    continue
                try:
                    raw = await self._backend.record_get(control_key)
                except Exception:
                    logger.warning("Could not read worker presence %s", control_key, exc_info=True)
                    continue
                if raw is None:
                    continue
                try:
                    data = json.loads(raw)
                    heartbeat_at = data.get("heartbeat_at") if isinstance(data, dict) else None
                    stale = not isinstance(heartbeat_at, int | float) or (
                        now_ts - float(heartbeat_at) >= self._worker_ttl_seconds
                    )
                except ValueError:
                    stale = True
                if not stale:
                    continue
                expected_raw = raw
            elif control_key.startswith(JOB_CONTROL_PREFIX):
                remainder = control_key[len(JOB_CONTROL_PREFIX) :]
                job_id = remainder.rsplit("/", 1)[0] if "/" in remainder else remainder
                if not job_id:
                    continue
                try:
                    job_record = await self._backend.record_get(job_id)
                except Exception:
                    logger.warning("Could not check job record for control %s", control_key, exc_info=True)
                    continue
                if job_record is not None:
                    continue
                try:
                    control_raw = await self._backend.record_get(control_key)
                except Exception:
                    logger.warning("Could not read job control %s", control_key, exc_info=True)
                    continue
                if control_raw is None:
                    continue
                try:
                    control = json.loads(control_raw)
                except ValueError:
                    control = None
                if isinstance(control, dict):
                    control_times = (
                        control.get("created_at"),
                        control.get("released_at"),
                        control.get("requested_at"),
                    )
                    if any(
                        isinstance(control_time, int | float)
                        and now_ts - float(control_time) < JOB_CONTROL_GRACE_SECONDS
                        for control_time in control_times
                    ):
                        continue
                expected_raw = control_raw
            else:
                continue
            try:
                removed_now = await self._backend.record_pop_if_equal(control_key, expected_raw)
            except Exception:
                logger.warning("Failed to remove stale control record %s", control_key, exc_info=True)
                continue
            if removed_now:
                removed += 1
        return removed

    async def prune_expired_jobs(
        self,
        *,
        now: float | None = None,
        retention_seconds: int = DEFAULT_JOB_RECORD_RETENTION_SECONDS,
        on_expire: Callable[[list[str]], Awaitable[set[str] | None]] | None = None,
    ) -> int:
        """Delete terminal job records and artifacts past the retention window."""
        if self._backend is None or retention_seconds <= 0:
            return 0
        now_ts = time.time() if now is None else now
        backend_ttl = getattr(self._backend, "default_ttl", None)
        effective_retention = retention_seconds
        if isinstance(backend_ttl, int | float) and backend_ttl > effective_retention:
            effective_retention = int(backend_ttl)
        jobs = await self.list_values()
        candidates: list[str] = []
        for job in jobs:
            if job.status not in (VideoGenerationStatus.COMPLETED, VideoGenerationStatus.FAILED):
                continue
            expires_at = getattr(job, "expires_at", None)
            if isinstance(expires_at, int | float):
                if float(expires_at) > now_ts:
                    continue
            else:
                finished_at = getattr(job, "completed_at", None)
                if not isinstance(finished_at, int | float):
                    finished_at = getattr(job, "created_at", None)
                if not isinstance(finished_at, int | float):
                    continue
                if now_ts - float(finished_at) < effective_retention:
                    continue
            try:
                for key in (lidar_storage_key(job.id), job.id):
                    await self._backend.delete_artifact(key)
            except Exception:
                logger.warning("Failed to prune expired video job %s", job.id, exc_info=True)
                continue
            candidates.append(job.id)

        kept: set[str] = set()
        if candidates and on_expire is not None:
            try:
                kept_raw = await on_expire(candidates)
                if kept_raw:
                    kept = set(kept_raw)
            except Exception:
                logger.warning("Expiry handler failed while pruning video jobs %s", candidates, exc_info=True)
                kept = set(candidates)

        removed = 0
        for video_id in candidates:
            if video_id in kept:
                continue
            try:
                await self._backend.record_pop(video_id)
            except Exception:
                logger.warning("Failed to remove pruned video job record %s", video_id, exc_info=True)
                continue
            self._record_cache.pop(video_id, None)
            await self.clear_job_controls(video_id)
            async with self._lock:
                self._items.pop(video_id, None)
            removed += 1
        if removed:
            logger.info("Pruned %d expired video job record(s)", removed)
        return removed

    async def reconcile_orphans(self, *, skip: Iterable[str] = (), active_only: bool = False) -> list[str]:
        """Fail (or recover) jobs whose owning worker is gone.

        Jobs whose owner worker is still registered with a fresh heartbeat are
        left untouched. A job whose artifact already exists is promoted to
        completed instead of being deleted (the process may have crashed
        between writing the artifact and persisting the terminal record).
        With ``active_only`` only jobs that still have control records are
        examined, avoiding a full history scan on every maintenance pass.
        """
        live = set(skip)
        if self._backend is None:
            orphans = [
                job
                for job in await self.list_values()
                if job.status in (VideoGenerationStatus.QUEUED, VideoGenerationStatus.IN_PROGRESS)
                and job.id not in live
            ]
            for job in orphans:
                await super().update_fields(
                    job.id,
                    {
                        "status": VideoGenerationStatus.FAILED,
                        "completed_at": int(time.time()),
                        "error": VideoError(code=500, message=ORPHANED_JOB_MESSAGE),
                    },
                )
            return [job.id for job in orphans]

        if active_only:
            jobs: list[VideoResponse] = []
            try:
                control_keys = await self._backend.control_record_keys(prefix=JOB_CONTROL_PREFIX)
            except Exception:
                logger.warning("Failed to enumerate active video controls", exc_info=True)
                control_keys = []
            job_ids = set()
            for control_key in control_keys:
                remainder = control_key[len(JOB_CONTROL_PREFIX) :] if control_key.startswith(JOB_CONTROL_PREFIX) else ""
                if not remainder:
                    continue
                job_id = remainder.rsplit("/", 1)[0] if "/" in remainder else remainder
                if job_id:
                    job_ids.add(job_id)
            for job_id in sorted(job_ids):
                item, _, known = await self._read_job_record(job_id)
                if known and item is not None:
                    jobs.append(item)
        else:
            jobs = await self.list_values()
        orphaned: list[str] = []
        ttl = getattr(self._backend, "default_ttl", None)
        for job in jobs:
            if job.status not in (VideoGenerationStatus.QUEUED, VideoGenerationStatus.IN_PROGRESS):
                continue
            if job.id in live:
                continue
            owner, owner_known = await self.job_owner(job.id)
            if not owner_known:
                # Cannot verify the owner; leave the job for a later sweep.
                continue
            if owner is not None and await self.is_worker_alive(owner):
                continue

            artifact_exists = await self._artifact_exists(job.id)
            if artifact_exists is None:
                continue
            now = int(time.time())
            if artifact_exists:
                updates: dict[str, Any] = {
                    "status": VideoGenerationStatus.COMPLETED,
                    "progress": 100,
                    "file_name": job.file_name or f"{job.id}.{job.file_extension}",
                    "completed_at": now,
                }
                if job.lidar is not None:
                    lidar_exists = await self._artifact_exists(lidar_storage_key(job.id))
                    if lidar_exists is None:
                        continue
                    if not lidar_exists:
                        updates["lidar"] = None
                if isinstance(ttl, int) and ttl > 0:
                    updates["expires_at"] = now + ttl
                try:
                    await self.update_fields(job.id, updates, durable=True)
                except Exception:
                    logger.warning("Failed to promote interrupted job %s with existing artifact", job.id, exc_info=True)
                    continue
                logger.warning("Recovered completed artifact for interrupted job %s", job.id)
                continue

            for storage_key in (job.id, lidar_storage_key(job.id)):
                try:
                    await self._backend.delete_artifact(storage_key)
                except Exception:
                    logger.warning("Failed to remove interrupted artifact for %s", storage_key, exc_info=True)
            updates = {
                "status": VideoGenerationStatus.FAILED,
                "completed_at": now,
                "error": VideoError(code=500, message=ORPHANED_JOB_MESSAGE),
            }
            if isinstance(ttl, int) and ttl > 0:
                updates["expires_at"] = now + ttl
            try:
                await self.update_fields(job.id, updates, durable=True)
            except Exception:
                logger.warning("Failed to mark interrupted job %s as failed", job.id, exc_info=True)
                continue
            orphaned.append(job.id)
        if orphaned:
            logger.warning("Marked %d interrupted video job(s) as failed after restart", len(orphaned))
        await self.cleanup_stale_controls()
        return orphaned


VIDEO_STORE: VideoStore = VideoStore(STORAGE_MANAGER)
VIDEO_TASKS: TaskRegistry = TaskRegistry()
