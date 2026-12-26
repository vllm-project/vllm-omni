# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Base abstractions for the storage backend layer."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

DEFAULT_CHUNK_SIZE = 1 << 20


@dataclass
class SaveContext:
    key: str
    created_at: int
    expires_at: int | None = None


@dataclass(frozen=True)
class BaseStorageHandle:
    kind: str


@dataclass(frozen=True)
class FileStorageHandle(BaseStorageHandle):
    """The artifact is readable through a local filesystem path."""

    path: str
    kind: Literal["path"] = field(default="path", init=False)


@dataclass(frozen=True)
class UrlStorageHandle(BaseStorageHandle):
    """The artifact is readable through a presigned URL (redirect the client)."""

    url: str
    kind: Literal["url"] = field(default="url", init=False)


@dataclass(frozen=True)
class StreamStorageHandle(BaseStorageHandle):
    """The artifact must be streamed through the API server (``iter_chunks``)."""

    kind: Literal["stream"] = field(default="stream", init=False)


class StorageBackend(ABC):
    """Common contract for storing generated artifacts and their job records.

    Two object families live under one backend root: the artifact payload
    (large, opaque bytes) and the job record (small JSON document, written by
    the caller). Backends only move bytes; serialization stays in the caller.

    Concrete backends may expose extra convenience helpers beyond the
    contract (e.g. ``OpenDALBackend.get_full_file_path``).
    """

    # ---- lifecycle ----------------------------------------------------
    async def start(self, *, on_expire: Callable[[list[str]], Awaitable[set[str] | None]] | None = None) -> None:
        """Optional resource startup (e.g. background TTL sweeper tasks).

        ``on_expire`` receives the keys of artifacts/records the backend
        expired on its own, so callers can drop cached metadata for them. If it
        returns a set of keys, the backend preserves those job records (for
        example when cleanup of a sidecar failed and the caller needs to retry).
        """

    async def stop(self) -> None:
        """Optional resource shutdown."""

    def set_sweeper_active(self, active: bool) -> None:
        """Enable or disable the background expiry sweeper (no-op by default).

        Multi-process deployments run the sweeper only on the maintenance
        leader; other processes keep it started but inactive so ownership can
        move without restarting background tasks.
        """

    @property
    def default_ttl(self) -> int | None:
        """Configured default object TTL in seconds, if any."""
        return None

    # ---- artifact -----------------------------------------------------
    @abstractmethod
    async def save(
        self,
        key: str,
        data: bytes,
        *,
        ttl: int | None = None,
        content_type: str | None = None,
        content_disposition: str | None = None,
    ) -> SaveContext:
        """Persist ``data`` under ``key``.

        ``ttl`` overrides the backend's configured lifetime for this object;
        ``None`` falls back to the backend default. Per-object values are only
        observed by the record-based TTL sweep (see ``TtlSweeper``).
        ``content_type`` and ``content_disposition`` are stored as object
        metadata when the backend supports it, so presigned URLs serve the
        artifact with the right MIME type and download name.
        """

    @abstractmethod
    async def open(self, key: str) -> BaseStorageHandle | None:
        """Return a handle usable to read back the artifact, or None if missing."""

    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Remove the artifact and its record. Returns True if the artifact existed."""

    @abstractmethod
    async def delete_artifact(self, key: str) -> bool:
        """Remove only the artifact, keeping the job record.

        Used when the artifact is known to be unusable (e.g. a generation that
        was interrupted by a restart) but the record must survive as history.
        """

    async def iter_chunks(self, key: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> AsyncIterator[bytes]:
        """Stream the artifact bytes.

        Backends whose artifacts cannot be served from a local path must
        implement this for ``/v1/videos/{id}/content``.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot stream artifacts")
        yield b""  # pragma: no cover - keeps this an async generator

    # ---- record (raw bytes; serialization lives in the caller) --------
    async def record_get(self, key: str) -> bytes | None:
        """Return the stored record bytes for ``key``, or None if absent."""
        raise NotImplementedError(f"{type(self).__name__} does not support records")

    async def record_set(self, key: str, data: bytes) -> None:
        """Create or replace the record for ``key``."""
        raise NotImplementedError(f"{type(self).__name__} does not support records")

    async def record_create(self, key: str, data: bytes) -> bool:
        """Create the record only if it does not exist yet.

        Returns True when this call created it. Backends without a conditional
        write fall back to a check-then-write, which is not atomic.
        """
        if await self.record_get(key) is not None:
            return False
        await self.record_set(key, data)
        return True

    async def record_compare_and_swap(self, key: str, expected: bytes | None, data: bytes) -> bool:
        """Replace the record only when its current bytes equal ``expected``.

        ``expected=None`` means "only if the record is absent". Returns True
        when the new value was written. Backends without a native conditional
        write fall back to a non-atomic read-compare-write; backends should
        override this where the storage service supports it.
        """
        current = await self.record_get(key)
        if expected is None:
            if current is not None:
                return False
            return await self.record_create(key, data)
        if current != expected:
            return False
        await self.record_set(key, data)
        return True

    async def record_pop(self, key: str) -> bytes | None:
        """Remove and return the record for ``key``, or None if absent."""
        raise NotImplementedError(f"{type(self).__name__} does not support records")

    async def record_pop_if_equal(self, key: str, expected: bytes) -> bool:
        """Remove the record only when it still equals ``expected``.

        Returns True when the record was removed. Backends should override
        this with an atomic conditional delete where supported; the default
        is a check-then-pop fallback for non-atomic backends.
        """
        if await self.record_get(key) != expected:
            return False
        return await self.record_pop(key) == expected

    async def record_keys(self) -> list[str]:
        """List the keys that currently have a record.

        Requires the backend to enumerate objects; backends without that
        capability return an empty list (see ``supports_list``).
        """
        return []

    async def record_versions(self) -> dict[str, str | None] | None:
        """Map record keys to opaque backend versions for change detection.

        ``None`` means the backend cannot provide versions (callers must read
        every record); an empty dict means the record set is empty.
        """
        return None

    async def control_record_keys(self, prefix: str = "") -> list[str]:
        """List internal (dot-prefixed) records, e.g. worker leases or job ownership.

        Only keys beginning with a dot are returned, so application job records
        never appear here. ``prefix`` filters on the full dotted key prefix
        (e.g. ``".workers/"``).
        """
        return []

    # ---- enumeration (used by the TTL sweeper) ------------------------
    @property
    def supports_list(self) -> bool:
        """Whether the backend can enumerate artifacts and records."""
        return False

    async def list_artifacts(self) -> AsyncIterator[tuple[str, float | None]]:
        """Yield ``(key, last_modified)`` for every stored artifact.

        ``last_modified`` is a Unix timestamp, or None when the backend does
        not expose it (memory, redis, ...).
        """
        return
        yield "", None  # pragma: no cover - keeps this an async generator

    async def probe_last_modified(self) -> bool:
        """Whether the backend exposes ``last_modified`` for artifacts."""
        return False
