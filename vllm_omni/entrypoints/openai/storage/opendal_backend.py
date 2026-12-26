# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Apache OpenDAL backed storage (local filesystem).

Layout under the backend root::

    artifacts/{key}        # artifact payload (large object)
    meta/{key}.json        # job record (small JSON document)

Only bytes move through this layer; record serialization stays in the caller.
"""

import asyncio
import contextlib
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable

import opendal
from opendal.types import Metadata
from vllm.logger import init_logger

from vllm_omni.entrypoints.openai.storage.base import (
    DEFAULT_CHUNK_SIZE,
    FileStorageHandle,
    SaveContext,
    StorageBackend,
    StreamStorageHandle,
    UrlStorageHandle,
)
from vllm_omni.entrypoints.openai.storage.ttl import TtlSweeper

logger = init_logger(__name__)

ARTIFACT_PREFIX = "artifacts"
RECORD_PREFIX = "meta"
RECORD_SUFFIX = ".json"


def _validate_key(key: str) -> str:
    """Reject keys that could escape the backend root or alias another object."""
    if not key or key.startswith("/") or key.endswith("/"):
        raise ValueError(f"Illegal storage key: {key!r}")
    if any(part in ("", ".", "..") for part in key.split("/")):
        raise ValueError(f"Illegal storage key: {key!r}")
    return key


class OpenDALBackend(StorageBackend):
    """Store artifacts and job records through a single OpenDAL operator."""

    def __init__(
        self,
        operator: opendal.AsyncOperator,
        *,
        artifact_prefix: str = ARTIFACT_PREFIX,
        record_prefix: str = RECORD_PREFIX,
        max_concurrency: int = 4,
        local_root: str | None = None,
        default_ttl: int | None = None,
        sweep_interval: int | None = None,
        presign: bool = False,
        presign_expires: int = 3600,
        proxy: bool = False,
    ) -> None:
        if default_ttl is not None and sweep_interval is None:
            raise ValueError("`sweep_interval` is required when `default_ttl` is set.")

        self._op = operator
        self._artifact_prefix = artifact_prefix.strip("/")
        self._record_prefix = record_prefix.strip("/")
        self._local_root = os.path.realpath(local_root) if local_root is not None else None
        self._default_ttl = default_ttl
        self._presign = presign
        self._presign_expires = presign_expires
        self._proxy = proxy

        self._io_semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._record_lock = asyncio.Lock()
        self._capability = operator.capability()
        self._has_last_modified: bool | None = None

        self._sweeper = (
            TtlSweeper(self, ttl_seconds=default_ttl, sweep_interval_seconds=sweep_interval)
            if default_ttl is not None and sweep_interval is not None
            else None
        )

    # ---- key layout ---------------------------------------------------
    def artifact_path(self, key: str) -> str:
        return f"{self._artifact_prefix}/{_validate_key(key)}"

    def record_path(self, key: str) -> str:
        return f"{self._record_prefix}/{_validate_key(key)}{RECORD_SUFFIX}"

    @property
    def storage_path(self) -> str | None:
        """Root directory for a filesystem backend, None otherwise."""
        return self._local_root

    @storage_path.setter
    def storage_path(self, path: str) -> None:
        """Point a filesystem backend at another root (tests, deployment tools)."""
        root = os.path.realpath(path)
        atomic_write_dir = os.path.join(root, ".tmp")
        os.makedirs(atomic_write_dir, exist_ok=True)
        self._op = opendal.AsyncOperator("fs", root=root, atomic_write_dir=atomic_write_dir)
        self._capability = self._op.capability()
        self._local_root = root
        self._has_last_modified = None

    def _capability_flag(self, name: str) -> bool:
        """Optional capability flags are absent, not False, on some services."""
        return bool(getattr(self._capability, name, False))

    def _metadata_flag(self, name: str) -> bool:
        """Content-metadata flags were removed in opendal 0.48: absent means try."""
        if not hasattr(self._capability, name):
            return True
        return bool(getattr(self._capability, name))

    @property
    def default_ttl(self) -> int | None:
        return self._default_ttl

    def _fs_path(self, path: str) -> str:
        assert self._local_root is not None
        return os.path.join(self._local_root, path)

    @staticmethod
    def _fs_atomic_write(target: str, data: bytes) -> None:
        """Write via a unique sibling temp file and atomic rename (last-writer-wins)."""
        directory = os.path.dirname(target)
        os.makedirs(directory, exist_ok=True)
        tmp = os.path.join(directory, f".{os.path.basename(target)}.{os.getpid()}.{time.monotonic_ns()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            try:
                with os.fdopen(fd, "wb", closefd=False) as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
            finally:
                os.close(fd)
            os.replace(tmp, target)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp)

    @staticmethod
    def _fs_atomic_create(target: str, data: bytes) -> bool:
        """Create ``target`` only if absent using link(2) for atomicity."""
        directory = os.path.dirname(target)
        os.makedirs(directory, exist_ok=True)
        tmp = os.path.join(directory, f".{os.path.basename(target)}.{os.getpid()}.{time.monotonic_ns()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            try:
                with os.fdopen(fd, "wb", closefd=False) as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
            finally:
                os.close(fd)
            try:
                os.link(tmp, target)
            except FileExistsError:
                return False
            return True
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp)

    def _fs_record_lock_path(self) -> str:
        lock_name = f".{self._record_prefix.replace('/', '_')}.lock" if self._record_prefix else ".records.lock"
        return self._fs_path(lock_name)

    def _fs_record_update(self, path: str, expected: bytes | None, data: bytes) -> bool:
        """Atomic record create/CAS for a local filesystem, serialized by flock."""
        import fcntl

        target = self._fs_path(path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        lock_fd = os.open(self._fs_record_lock_path(), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if expected is None:
                return self._fs_atomic_create(target, data)
            try:
                with open(target, "rb") as f:
                    current = f.read()
            except FileNotFoundError:
                return False
            if current != expected:
                return False
            self._fs_atomic_write(target, data)
            return True
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)

    def _fs_record_set(self, path: str, data: bytes) -> None:
        import fcntl

        target = self._fs_path(path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        lock_fd = os.open(self._fs_record_lock_path(), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            self._fs_atomic_write(target, data)
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)

    def _fs_record_remove(
        self,
        path: str,
        expected: bytes | None = None,
        *,
        compare: bool = False,
    ) -> bytes | None:
        import fcntl

        target = self._fs_path(path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        lock_fd = os.open(self._fs_record_lock_path(), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            try:
                with open(target, "rb") as f:
                    current = f.read()
            except FileNotFoundError:
                return None
            if compare and current != expected:
                return None
            try:
                os.unlink(target)
            except FileNotFoundError:
                return None
            return current
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)

    def get_full_file_path(self, key: str) -> str:
        """Absolute path of an artifact; only valid for filesystem backends."""
        if self._local_root is None:
            raise ValueError("Storage backend does not expose filesystem paths")
        return os.path.join(self._local_root, self._artifact_prefix, _validate_key(key))

    # ---- artifact -----------------------------------------------------
    async def save(
        self,
        key: str,
        data: bytes,
        *,
        ttl: int | None = None,
        content_type: str | None = None,
        content_disposition: str | None = None,
    ) -> SaveContext:
        created_at = int(time.time())
        effective_ttl = self._default_ttl if ttl is None else ttl
        expires_at = created_at + effective_ttl if effective_ttl else None

        include_content_type = bool(content_type and self._metadata_flag("write_with_content_type"))
        include_disposition = bool(content_disposition and self._metadata_flag("write_with_content_disposition"))
        has_metadata = include_content_type or include_disposition
        path = self.artifact_path(key)
        async with self._io_semaphore:
            try:
                if include_content_type and include_disposition:
                    await self._op.write(
                        path,
                        data,
                        content_type=content_type,
                        content_disposition=content_disposition,
                    )
                elif include_content_type:
                    await self._op.write(path, data, content_type=content_type)
                elif include_disposition:
                    await self._op.write(path, data, content_disposition=content_disposition)
                else:
                    await self._op.write(path, data)
            except opendal.exceptions.Unsupported:
                if not has_metadata:
                    raise
                logger.warning(
                    "Storage backend does not support object metadata; writing artifact without it",
                    exc_info=True,
                )
                await self._op.write(path, data)
        # NB: object expiry is recorded by the caller's job record (or by
        # reconcile_orphans). Writing a record here as well created half
        # records for sidecars and could fail after the artifact was saved.
        return SaveContext(key=key, created_at=created_at, expires_at=expires_at)

    async def open(self, key: str) -> FileStorageHandle | UrlStorageHandle | StreamStorageHandle | None:
        path = self.artifact_path(key)
        try:
            metadata = await self._op.stat(path)
        except opendal.exceptions.NotFound:
            return None
        if not metadata.is_file:
            return None

        if self._local_root is not None:
            return FileStorageHandle(path=self.get_full_file_path(key))

        if self._presign and not self._proxy and self._capability_flag("presign"):
            try:
                presigned = await self._op.presign_read(path, self._presign_expires)
            except Exception:
                logger.warning("Failed to presign %s; falling back to streaming", path, exc_info=True)
            else:
                # OpenDAL returns a PresignedRequest (url/method/headers); older
                # bindings returned the URL string directly.
                url = presigned if isinstance(presigned, str) else presigned.url
                return UrlStorageHandle(url=url)

        return StreamStorageHandle()

    async def iter_chunks(self, key: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> AsyncIterator[bytes]:
        reader = await self._op.open(self.artifact_path(key), "rb")
        try:
            while True:
                chunk = await reader.read(chunk_size)
                if not chunk:
                    return
                yield chunk
        finally:
            with contextlib.suppress(Exception):
                await reader.close()

    async def delete(self, key: str) -> bool:
        async with self._io_semaphore:
            removed = await self._remove_artifact(key)
        if self._local_root is not None:
            await asyncio.to_thread(self._fs_record_remove, self.record_path(key))
        else:
            async with self._record_lock:
                await self._remove(self.record_path(key))
        return removed

    async def delete_artifact(self, key: str) -> bool:
        async with self._io_semaphore:
            return await self._remove_artifact(key)

    async def _remove_artifact(self, key: str) -> bool:
        return await self._remove(self.artifact_path(key))

    async def _remove(self, path: str) -> bool:
        """Delete one object; returns whether it existed.

        Only "not found" is swallowed: an unreachable or unauthorised backend
        must surface instead of silently leaking objects.
        """
        try:
            existed = await self._op.exists(path)
            await self._op.delete(path)
        except opendal.exceptions.NotFound:
            return False
        return bool(existed)

    # ---- record -------------------------------------------------------
    async def record_get(self, key: str) -> bytes | None:
        return await self._read_record(key)

    async def record_set(self, key: str, data: bytes) -> None:
        if self._local_root is not None:
            await asyncio.to_thread(self._fs_record_set, self.record_path(key), data)
            return
        async with self._record_lock:
            await self._write_record(key, data)

    async def record_pop(self, key: str) -> bytes | None:
        if self._local_root is not None:
            return await asyncio.to_thread(self._fs_record_remove, self.record_path(key))
        async with self._record_lock:
            data = await self._read_record(key)
            if data is None:
                return None
            await self._remove(self.record_path(key))
            return data

    async def record_pop_if_equal(self, key: str, expected: bytes) -> bool:
        path = self.record_path(key)
        if self._local_root is not None:
            removed = await asyncio.to_thread(self._fs_record_remove, path, expected, compare=True)
            return removed is not None
        async with self._record_lock:
            current = await self._read_record(key)
            if current != expected:
                return False
            await self._remove(path)
            return True

    async def _write_record_if_absent(self, path: str, data: bytes) -> bool | None:
        """Conditionally create a record, or return None when unsupported."""
        if self._capability_flag("write_with_if_not_exists"):
            try:
                await self._op.write(path, data, if_not_exists=True)
            except opendal.exceptions.ConditionNotMatch:
                return False
            return True
        if self._capability_flag("write_with_if_none_match"):
            try:
                await self._op.write(path, data, if_none_match="*")
            except opendal.exceptions.ConditionNotMatch:
                return False
            return True
        return None

    async def record_create(self, key: str, data: bytes) -> bool:
        """Create the record only if absent (conditional write where supported)."""
        path = self.record_path(key)
        if self._local_root is not None:
            return await asyncio.to_thread(self._fs_record_update, path, None, data)
        created = await self._write_record_if_absent(path, data)
        if created is not None:
            return created
        return await super().record_create(key, data)

    async def record_compare_and_swap(self, key: str, expected: bytes | None, data: bytes) -> bool:
        """Replace the record only if its current value equals ``expected``."""
        path = self.record_path(key)
        if self._local_root is not None:
            return await asyncio.to_thread(self._fs_record_update, path, expected, data)
        async with self._record_lock:
            if expected is None:
                created = await self._write_record_if_absent(path, data)
                if created is not None:
                    return created
                current = await self._read_record(key)
                if current is not None:
                    return False
                await self._write_record(key, data)
                return True

            if not self._capability_flag("write_with_if_match"):
                # Non-atomic fallback for services without conditional updates.
                current = await self._read_record(key)
                if current != expected:
                    return False
                await self._write_record(key, data)
                return True
            # Capture the version before reading so a concurrent update between
            # the read and the conditional write invalidates the ETag.
            try:
                metadata = await self._op.stat(path)
            except opendal.exceptions.NotFound:
                return False
            etag = getattr(metadata, "etag", None)
            if not etag:
                current = await self._read_record(key)
                if current != expected:
                    return False
                await self._write_record(key, data)
                return True
            current = await self._read_record(key)
            if current != expected:
                return False
            try:
                await self._op.write(path, data, if_match=etag)
            except (opendal.exceptions.ConditionNotMatch, opendal.exceptions.NotFound):
                return False
            return True

    async def _read_record(self, key: str) -> bytes | None:
        try:
            return await self._op.read(self.record_path(key))
        except opendal.exceptions.NotFound:
            return None

    async def _write_record(self, key: str, data: bytes) -> None:
        await self._op.write(self.record_path(key), data)

    async def _all_record_keys(self) -> list[str]:
        prefix = f"{self._record_prefix}/"
        keys: list[str] = []
        async for path, _ in self._iter_files(self._record_prefix):
            if path.startswith(prefix) and path.endswith(RECORD_SUFFIX):
                keys.append(path[len(prefix) : -len(RECORD_SUFFIX)])
        return sorted(keys)

    async def record_keys(self) -> list[str]:
        return [key for key in await self._all_record_keys() if not key.startswith(".")]

    async def record_versions(self) -> dict[str, str | None] | None:
        if not self.supports_list:
            return None
        prefix = f"{self._record_prefix}/"
        versions: dict[str, str | None] = {}
        try:
            async for path, metadata in self._iter_files(self._record_prefix):
                if not (path.startswith(prefix) and path.endswith(RECORD_SUFFIX)):
                    continue
                key = path[len(prefix) : -len(RECORD_SUFFIX)]
                if key.startswith("."):
                    continue
                last_modified = metadata.last_modified
                etag = getattr(metadata, "etag", None)
                if last_modified is not None:
                    versions[key] = f"{last_modified.timestamp()}:{etag or ''}"
                elif etag:
                    versions[key] = str(etag)
                else:
                    versions[key] = None
        except Exception:
            logger.warning("Could not enumerate job record versions", exc_info=True)
            return None
        return {key: versions[key] for key in sorted(versions)}

    async def _record_keys_under(self, key_prefix: str) -> list[str]:
        record_root = f"{self._record_prefix}/"
        keys: list[str] = []
        async for path, _ in self._iter_files(f"{record_root}{key_prefix.strip('/')}"):
            if not (path.startswith(record_root) and path.endswith(RECORD_SUFFIX)):
                continue
            key = path[len(record_root) : -len(RECORD_SUFFIX)]
            if key.startswith(key_prefix):
                keys.append(key)
        return keys

    async def control_record_keys(self, prefix: str = "") -> list[str]:
        if not self.supports_list:
            return []
        key_prefix = prefix.strip("/")
        if key_prefix:
            prefixes = [key_prefix]
        else:
            prefixes = [".workers", ".jobs"]
        keys: list[str] = []
        for control_prefix in prefixes:
            try:
                keys.extend(await self._record_keys_under(control_prefix))
            except Exception:
                logger.warning("Could not enumerate control records under %s", control_prefix, exc_info=True)
        if not key_prefix or key_prefix.startswith(".owner"):
            try:
                if await self._read_record(".owner") is not None:
                    keys.append(".owner")
            except Exception:
                logger.warning("Could not read owner lease record", exc_info=True)
        if prefix:
            keys = [key for key in keys if key.startswith(prefix)]
        return sorted(set(keys))

    # ---- enumeration --------------------------------------------------
    @property
    def supports_list(self) -> bool:
        return self._capability_flag("list")

    async def list_artifacts(self) -> AsyncIterator[tuple[str, float | None]]:
        if not self.supports_list:
            return
        prefix = f"{self._artifact_prefix}/"
        async for path, metadata in self._iter_files(self._artifact_prefix):
            if not path.startswith(prefix):
                continue
            key = path[len(prefix) :]
            if key.startswith("."):
                # Internal probe objects; never swept.
                continue
            last_modified = metadata.last_modified
            yield key, last_modified.timestamp() if last_modified is not None else None

    async def _iter_files(self, prefix: str) -> AsyncIterator[tuple[str, Metadata]]:
        """Yield ``(path, metadata)`` for every file under ``prefix``."""
        lister = await self._op.list(f"{prefix}/", recursive=True)
        async for entry in lister:
            if entry.metadata.is_file:
                yield entry.path, entry.metadata

    async def probe_last_modified(self) -> bool:
        if self._has_last_modified is not None:
            return self._has_last_modified
        if not self.supports_list:
            self._has_last_modified = False
            return False

        probe_path = f"{self._artifact_prefix}/.last_modified_probe"
        try:
            await self._op.write(probe_path, b"probe")
            metadata = await self._op.stat(probe_path)
        except Exception:
            logger.warning("Could not probe last_modified support; falling back to record expiry", exc_info=True)
            self._has_last_modified = False
        else:
            self._has_last_modified = metadata.last_modified is not None
        finally:
            with contextlib.suppress(Exception):
                await self._op.delete(probe_path)
        return self._has_last_modified

    # ---- lifecycle ----------------------------------------------------
    @property
    def sweeper(self) -> TtlSweeper | None:
        """TTL sweeper, present when a TTL is configured."""
        return self._sweeper

    async def start(self, *, on_expire: Callable[[list[str]], Awaitable[set[str] | None]] | None = None) -> None:
        if self._sweeper is not None:
            await self._sweeper.start(on_expire=on_expire)

    async def stop(self) -> None:
        if self._sweeper is not None:
            await self._sweeper.stop()

    def set_sweeper_active(self, active: bool) -> None:
        if self._sweeper is not None:
            self._sweeper.set_active(active)
