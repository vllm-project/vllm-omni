# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""TTL sweeping for storage backends.

Three strategies, picked once per backend:

``LAST_MODIFIED``
    Backends that expose a listing ``last_modified`` (fs, S3): an artifact is
    expired when ``last_modified + ttl`` has passed. Zero record reads, and
    equivalent to the pre-record ``st_mtime`` sweep. The backend's configured
    default TTL is used, as timestamps carry no per-object TTL.
``RECORD_EXPIRES_AT``
    Backends that can list but expose no timestamp (memory): an artifact is
    expired when the ``expires_at`` of its job record has passed. This honours
    per-object TTLs, at the cost of one record read per artifact.
``NATIVE_TTL``
    Backends that cannot enumerate objects (redis): expiry is the backend's
    own business, so the server-side sweeper stays disabled.
"""

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable
from enum import Enum

from vllm.logger import init_logger

from vllm_omni.entrypoints.openai.storage.base import StorageBackend
from vllm_omni.entrypoints.openai.video.paths import is_lidar_storage_key, parent_storage_key

logger = init_logger(__name__)


class SweepStrategy(str, Enum):
    #: Backend expires objects itself (native ``default_ttl``); nothing to sweep.
    NATIVE_TTL = "native_ttl"
    #: Fast path: artifact ``last_modified`` + ttl, zero record reads.
    LAST_MODIFIED = "last_modified"
    #: Fallback: read ``expires_at`` from each job record.
    RECORD_EXPIRES_AT = "record_expires_at"


def _parse_record(data: bytes | None) -> dict | None:
    if data is None:
        return None
    try:
        record = json.loads(data)
    except ValueError:
        logger.warning("Ignoring unreadable job record during TTL sweep")
        return None
    return record if isinstance(record, dict) else None


def _record_expires_at(data: bytes | None) -> float | None:
    record = _parse_record(data)
    if record is None:
        return None
    expires_at = record.get("expires_at")
    return float(expires_at) if isinstance(expires_at, int | float) else None


def _record_expiry_time(data: bytes | None, ttl_seconds: int) -> float | None:
    """Return the authoritative expiry for a job record, if known.

    ``expires_at`` wins; records without it expire ``ttl`` seconds after
    completion (e.g. failed orphan records kept for history). In-progress
    records without ``expires_at`` are never expired by a record-only sweep.
    """
    record = _parse_record(data)
    if record is None:
        return None
    expires_at = record.get("expires_at")
    if isinstance(expires_at, int | float):
        return float(expires_at)
    completed_at = record.get("completed_at")
    if isinstance(completed_at, int | float):
        return float(completed_at) + ttl_seconds
    return None


class TtlSweeper:
    """Delete artifacts (and their records) once their TTL elapsed."""

    def __init__(
        self,
        backend: StorageBackend,
        *,
        ttl_seconds: int,
        sweep_interval_seconds: int,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("`ttl_seconds` must be greater than or equal to 1.")
        if sweep_interval_seconds <= 0:
            raise ValueError("`sweep_interval_seconds` must be greater than or equal to 1.")

        self._backend = backend
        self._ttl_seconds = ttl_seconds
        self._sweep_interval_seconds = sweep_interval_seconds
        self._task: asyncio.Task[None] | None = None
        self._strategy: SweepStrategy | None = None
        self._on_expire: Callable[[list[str]], Awaitable[set[str] | None]] | None = None
        self._active = True

    def set_active(self, active: bool) -> None:
        """Enable/disable sweeps without tearing the background task down."""
        self._active = active
        logger.info("Storage TTL sweeper %s", "enabled" if active else "disabled")

    async def strategy(self) -> SweepStrategy:
        """Detect (once) how expiry is evaluated for this backend."""
        if self._strategy is None:
            if not self._backend.supports_list:
                self._strategy = SweepStrategy.NATIVE_TTL
            elif await self._backend.probe_last_modified():
                self._strategy = SweepStrategy.LAST_MODIFIED
            else:
                self._strategy = SweepStrategy.RECORD_EXPIRES_AT
            logger.info("Storage TTL sweep strategy: %s", self._strategy.value)
        return self._strategy

    async def sweep_once(self) -> int:
        strategy = await self.strategy()
        if strategy is SweepStrategy.NATIVE_TTL:
            return 0

        now = time.time()
        cutoff = now - self._ttl_seconds
        # Evaluate all artifacts before deleting any: sibling artifacts (e.g.
        # a LiDAR sidecar) rely on the parent job record to determine expiry.
        expired_artifacts: list[str] = []
        async for key, last_modified in self._backend.list_artifacts():
            if await self._is_expired(key, last_modified, strategy, cutoff=cutoff, now=now):
                expired_artifacts.append(key)

        deleted_keys: list[str] = []
        for key in expired_artifacts:
            try:
                await self._backend.delete_artifact(key)
            except Exception:
                logger.warning("TTL sweep failed to delete expired artifact %s", key, exc_info=True)
                continue
            deleted_keys.append(key)

        # Records without a matching artifact (e.g. failed/reconciled jobs kept
        # as history) are not visible through list_artifacts(); expire them by
        # the record's own timestamp so meta/ does not grow without bound.
        deleted_set = set(deleted_keys)
        record_candidates: set[str] = {key for key in deleted_keys if not is_lidar_storage_key(key)}
        try:
            record_keys = await self._backend.record_keys()
        except Exception:
            logger.warning("TTL sweep could not enumerate job records", exc_info=True)
            record_keys = []
        for key in record_keys:
            if key in deleted_set:
                continue
            try:
                raw = await self._backend.record_get(key)
            except Exception:
                logger.warning("TTL sweep could not read job record %s", key, exc_info=True)
                continue
            expiry = _record_expiry_time(raw, self._ttl_seconds)
            if expiry is None or expiry > now:
                continue
            try:
                await self._backend.delete_artifact(key)
            except Exception:
                logger.warning("TTL sweep failed to delete expired artifact %s", key, exc_info=True)
                continue
            deleted_keys.append(key)
            deleted_set.add(key)
            record_candidates.add(key)

        kept: set[str] = set()
        if deleted_keys and self._on_expire is not None:
            try:
                kept_raw = await self._on_expire(deleted_keys)
                if kept_raw:
                    kept = set(kept_raw)
            except Exception:
                logger.warning("Expiry handler failed for %s", deleted_keys, exc_info=True)

        # Delete records only after the expiry callback ran: the callback may
        # keep a FAILED job record when its sidecar cleanup failed so a later
        # DELETE retry can finish the cleanup.
        for key in record_candidates - kept:
            try:
                await self._backend.record_pop(key)
            except NotImplementedError:
                logger.debug("Storage backend cannot pop record %s", key)
            except Exception:
                logger.warning("TTL sweep failed to delete expired record %s", key, exc_info=True)
        return len(deleted_keys)

    async def _is_expired(
        self,
        key: str,
        last_modified: float | None,
        strategy: SweepStrategy,
        *,
        cutoff: float,
        now: float,
    ) -> bool:
        if strategy is SweepStrategy.LAST_MODIFIED:
            return last_modified is not None and last_modified < cutoff

        expires_at = _record_expires_at(await self._backend.record_get(parent_storage_key(key)))
        if expires_at is None:
            # No record (or no ttl): nothing tells us this artifact expired.
            logger.debug("TTL sweep skipped %s; no expiry information", key)
            return False
        return expires_at <= now

    async def start(self, *, on_expire: Callable[[list[str]], Awaitable[set[str] | None]] | None = None) -> None:
        if self._task is None or self._task.done():
            self._on_expire = on_expire
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None

    async def _loop(self) -> None:
        while True:
            if self._active:
                try:
                    await self.sweep_once()
                except Exception:
                    logger.exception("Storage TTL sweep failed")
            await asyncio.sleep(self._sweep_interval_seconds)
