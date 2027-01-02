# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import fcntl
import glob
import hashlib
import importlib
import os
import select
import stat
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import suppress
from multiprocessing import shared_memory as shm_pkg
from types import ModuleType
from typing import Any

from vllm_omni.entrypoints.stage_utils import _create_shm_segment, shm_read_bytes, shm_write_bytes

from ..utils.logging import get_connector_logger
from ..utils.serialization import OmniMsgpackDecoder, OmniMsgpackEncoder, OmniSerde
from .base import OmniConnectorBase, PermanentTransferError

logger = get_connector_logger(__name__)


def _wakeup_enabled() -> bool:
    return os.environ.get("VLLM_OMNI_SHM_WAKEUP", "1") == "1"


def _check_segment_name(name: str) -> None:
    if not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\x00" in name:
        raise ValueError("Rust SHM requires a nonempty segment name without path components")


class _RustPayloadSerde(OmniSerde):
    def __init__(self, native: ModuleType):
        class Encoder(OmniMsgpackEncoder):
            _encode_tensor = staticmethod(native.encode_tensor)

        class Decoder(OmniMsgpackDecoder):
            _decode_tensor = staticmethod(native.decode_tensor)

        self.encoder = Encoder()
        self.decoder = Decoder()


class SharedMemoryConnector(OmniConnectorBase):
    """Key-addressed local shared-memory connector.

    SHM is a local-only transport: it reads/writes POSIX shared memory
    segments identified purely by *key*.  It does **not** understand
    remote-transport metadata such as ``source_host`` / ``source_port``
    (that is the RDMA connector's job).  When such metadata is passed in,
    the connector silently falls back to key-based lookup.

    Arrival wakeups: each receiving connector owns a unique named FIFO. A
    ``put`` broadcasts one byte to every FIFO for the destination stage, so the receive loop blocks in
    ``wait_for_change`` until data arrives instead of re-polling on a fixed
    interval. Wakeups are hints: a stage that cannot reach the FIFO (another
    deployment layout, or ``VLLM_OMNI_SHM_WAKEUP=0``) keeps the timed poll.
    """

    shm_directory = "/dev/shm"
    _rust: ModuleType | None
    worker_payload_codec: ModuleType | None = None

    @classmethod
    def _load_shm_backend(cls, config: dict[str, Any]) -> ModuleType | None:
        """Validate a backend without joining a scope or advertising an endpoint."""
        backend = config.get("shm_backend", "python")
        if backend == "python":
            return None
        if backend != "rust":
            raise ValueError(f"Invalid shm_backend {backend!r}, expected 'python' or 'rust'")
        if sys.platform != "linux" or cls is not SharedMemoryConnector or cls.shm_directory != "/dev/shm":
            raise ValueError("shm_backend='rust' requires the standard Linux SharedMemoryConnector")
        try:
            module = importlib.import_module("_omni_connector")
        except ImportError as exc:
            raise RuntimeError("shm_backend='rust' requires the _omni_connector extension") from exc
        version = getattr(module, "ABI_VERSION", None)
        claimed = getattr(module, "ClaimedError", None)
        methods = (
            "locked_write",
            "locked_read",
            "publish_atomic",
            "consume_atomic",
            "encode_tensor",
            "decode_tensor",
            "merge_payload",
        )
        if (
            type(version) is not int
            or version != 2
            or not isinstance(claimed, type)
            or not issubclass(claimed, OSError)
            or not all(callable(getattr(module, name, None)) for name in methods)
        ):
            raise RuntimeError("shm_backend='rust' requires _omni_connector ABI 2")
        return module

    def _shm_name(self, key: str) -> str:
        """Map a logical key to an OS segment name."""
        if self._atomic_dir:
            return os.path.basename(self._atomic_dir) + "/" + hashlib.sha256(key.encode()).hexdigest()
        if self._rust is not None:
            _check_segment_name(key)
        return key

    def _shm_exists(self, key: str) -> bool:
        """Return True while a published payload remains unread.

        Override when segments are not files under ``shm_directory``.
        """
        return os.path.exists(f"{self.shm_directory}/{self._shm_name(key)}")

    def _wakeup_directory(self) -> str:
        # Stage engine processes of one deployment share their launching parent.
        return f"{self.shm_directory}/omni_shm_wake_{os.getuid()}_{os.getppid()}"

    def _lock_file(self, name: str) -> str:
        return f"{self.shm_directory}/shm_{name}_lockfile.lock"

    def _write_bytes(self, payload: bytes | bytearray | memoryview, name: str) -> dict[str, Any]:
        """Publish payload bytes while the caller holds the segment lock."""
        if self._rust is None:
            return shm_write_bytes(payload, name=name)
        segment = _create_shm_segment(len(payload), name)
        try:
            self._rust.locked_write(segment.name, bytes(payload))
            return {"name": segment.name, "size": len(payload)}
        except BaseException:
            segment.unlink()
            raise
        finally:
            segment.close()

    def _read_bytes(self, metadata: dict[str, Any]) -> bytes:
        """Read logical payload bytes and unlink under the segment lock."""
        if self._rust is None:
            return shm_read_bytes(metadata)
        name = metadata["name"]
        data = self._rust.locked_read(name, metadata.get("size"))
        with suppress(FileNotFoundError):
            self._unlink_segment(name)
        return data

    def _unlink_segment(self, name: str) -> None:
        """Unlink a segment by its OS name; raise FileNotFoundError if absent."""
        if self._atomic_dir:
            os.unlink(f"{self.shm_directory}/{name}")
            return
        seg = shm_pkg.SharedMemory(name=name)
        seg.close()
        seg.unlink()

    def get_with_deadline(self, from_stage, to_stage, get_key, metadata=None, *, deadline):
        if time.monotonic() >= deadline:
            return None
        return self.get(from_stage, to_stage, get_key, metadata)

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.stage_id = config.get("stage_id", -1)
        # load_omni_transfer_config puts the scope in the edge's extra, which
        # the factory passes as this config.
        scope = config.get("wakeup_scope")
        self._wake_directory = (
            f"{self.shm_directory}/omni_shm_wake_{os.getuid()}_{hashlib.sha256(str(scope).encode()).hexdigest()[:24]}"
            if scope is not None
            else self._wakeup_directory()
        )
        self._pending_keys: OrderedDict[str, None] = OrderedDict()
        self._pending_keys_lock = threading.Lock()
        self._serde = OmniSerde()
        self._encode_buffer = threading.local()
        self._metrics = {
            "puts": 0,
            "gets": 0,
            "bytes_transferred": 0,
        }
        # Receiver side: FIFO read end (plus a write end of our own, so the
        # FIFO never reports EOF when no sender has it open) and a counter of
        # drained wakeups. Each receiver owns its path, including across restarts.
        self._wake_lock = threading.Lock()
        self._wake_read_fd: int | None = None
        self._wake_hold_fd: int | None = None
        self._wake_path: str | None = None
        self._wake_generation = 0
        self._wake_closed = False
        self._visibility_path: str | None = None
        self._visibility_error: str | None = None
        self._atomic_dir: str | None = None
        self._scope_fd: int | None = None
        self._rust = self._load_shm_backend(config)
        self._publish_visibility()
        if config.get("atomic_chunk_shm") and type(self) is SharedMemoryConnector:
            self._atomic_dir = self._visibility_directory() + "_locked_chunks"
            self._scope_fd = self._join_chunk_scope(self._atomic_dir)
            pattern = f"{self.shm_directory}/omni_shm_visible_{os.getuid()}_" + "[0-9a-f]" * 24 + "_locked_chunks"
            for path in glob.iglob(pattern):
                if path != self._atomic_dir:
                    self._retire_chunk_scope(path)
            logger.info("Atomic SHM chunks enabled for stage %s", self.stage_id)

    def enable_worker_payloads(self) -> None:
        if self._rust is None:
            raise RuntimeError("Rust worker payloads require shm_backend='rust'")
        self._serde = _RustPayloadSerde(self._rust)
        self.worker_payload_codec = self._rust

    @staticmethod
    def _join_chunk_scope(path: str) -> int:
        while True:
            os.makedirs(path, mode=0o700, exist_ok=True)
            try:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            except FileNotFoundError:
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_SH)
                info = os.fstat(fd)
                if info.st_uid != os.getuid() or info.st_mode & 0o077:
                    raise PermissionError(f"Unsafe SHM scope {path}")
                if info.st_nlink:
                    return fd
            except OSError:
                os.close(fd)
                raise
            os.close(fd)

    @staticmethod
    def _retire_chunk_scope(path: str) -> None:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                info = os.fstat(fd)
                if not info.st_nlink or info.st_uid != os.getuid() or info.st_mode & 0o077:
                    return
                for key in os.listdir(fd):
                    if len(key) == 64 and all(c in "0123456789abcdef" for c in key):
                        os.unlink(key, dir_fd=fd)
                os.rmdir(path)
            finally:
                os.close(fd)
        except (FileNotFoundError, BlockingIOError):
            return
        except OSError as exc:
            logger.warning("Cannot retire SHM chunk scope %s: %s", path, exc)

    def _visibility_directory(self) -> str:
        # Key by deployment, as the wakeup directory does: an unrelated
        # deployment under the same UID may reuse these stage ids in this
        # namespace, and its markers must not count as our peer.
        scope = self.config.get("wakeup_scope")
        key = str(scope) if scope is not None else f"ppid_{os.getppid()}"
        digest = hashlib.sha256(key.encode()).hexdigest()[:24]
        return f"{self.shm_directory}/omni_shm_visible_{os.getuid()}_{digest}"

    def _publish_visibility(self) -> None:
        """Leave a file in this process's IPC namespace so peers can see us.

        A connector in another container has its own ``/dev/shm``. Its ``put``
        still succeeds locally, and the receiver polls an empty namespace with
        no error. Publishing here lets the sender refuse that transfer.
        """
        try:
            stage = int(self.stage_id)
        except (TypeError, ValueError):
            return
        if stage < 0:
            return
        try:
            directory = self._visibility_directory()
            os.makedirs(directory, mode=0o700, exist_ok=True)
            # One file per connector. Two connectors for this stage in this
            # process must not share a name: closing one would hide the other.
            path = f"{directory}/{stage}_{os.getpid()}_{uuid.uuid4().hex}"
            fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
        except OSError as exc:
            self._visibility_error = str(exc)
            logger.error("SharedMemoryConnector could not publish visibility for stage %s: %s", stage, exc)
            return
        self._visibility_path = path

    def _peer_visible(self, to_stage: str) -> bool:
        """True when this connector is not a staged sender, or the peer's file is here."""
        try:
            stage = int(to_stage)
            own = int(self.stage_id)
        except (TypeError, ValueError):
            return True
        if own < 0:
            return True
        try:
            names = os.listdir(self._visibility_directory())
        except FileNotFoundError:
            return False
        prefix = f"{stage}_"
        return any(name.startswith(prefix) for name in names)

    def _drop_visibility(self) -> None:
        path = self._visibility_path
        self._visibility_path = None
        if path is None:
            return
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass

    def _thread_encode_buffer(self) -> bytearray:
        """Return this thread's reusable encode buffer."""
        buffer = getattr(self._encode_buffer, "value", None)
        if buffer is None:
            buffer = bytearray()
            self._encode_buffer.value = buffer
        return buffer

    def _open_wakeup_receiver(self) -> bool:
        if self._wake_closed:
            return False
        if self._wake_read_fd is not None:
            return True
        if not _wakeup_enabled():
            return False
        try:
            if int(self.stage_id) < 0:
                return False
            path = f"{self._wake_directory}/{int(self.stage_id)}_{uuid.uuid4().hex}"
        except (TypeError, ValueError):
            return False
        read_fd = hold_fd = None
        created = False
        try:
            os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
            os.mkfifo(path, 0o600)
            created = True
            read_fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            hold_fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as e:
            for fd in (read_fd, hold_fd):
                if fd is not None:
                    os.close(fd)
            if created:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
            logger.debug("SHM wakeup FIFO unavailable at %s: %s", path, e)
            return False
        self._wake_read_fd, self._wake_hold_fd, self._wake_path = read_fd, hold_fd, path
        return True

    def get_wakeup_generation(self) -> int | None:
        """Snapshot before polling; a later arrival changes it (see ``wait_for_change``).

        ``None`` when this stage has no wakeup FIFO: the caller keeps its timed poll.
        """
        with self._wake_lock:
            return self._wake_generation if self._open_wakeup_receiver() else None

    def wait_for_change(self, generation: int, *, timeout: float) -> bool:
        """Block until a ``put`` to this stage since ``generation``, or ``timeout``."""
        with self._wake_lock:
            read_fd = self._wake_read_fd
            if self._wake_closed or read_fd is None:
                return False
        if self._wake_generation == generation:
            try:
                readable, _, _ = select.select([read_fd], [], [], timeout)
            except (OSError, ValueError):
                return False
            if not readable:
                return False
            with self._wake_lock:
                if self._wake_closed or self._wake_read_fd != read_fd:
                    return False
                try:
                    while os.read(read_fd, 4096):
                        pass
                except BlockingIOError:
                    pass
                except OSError:
                    return False
                self._wake_generation += 1
        return self._wake_generation != generation

    def _wake_receiver(self, to_stage: Any) -> None:
        if not _wakeup_enabled():
            return
        try:
            pattern = f"{self._wake_directory}/{int(to_stage)}_*"
        except (TypeError, ValueError):
            return  # non-numeric stage names use the ordinary polling path
        with self._wake_lock:
            if self._wake_closed:
                return
            # Discover every replica, including newly restarted receivers. Do
            # not cache writers across receiver lifetimes or unlink peers' paths.
            for path in glob.iglob(pattern):
                fd = None
                try:
                    fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                    if stat.S_ISFIFO(os.fstat(fd).st_mode):
                        os.write(fd, b"\0")
                except OSError:
                    # Missing reader/file or full pipe: timed polling remains
                    # the correctness fallback. A full FIFO already has hints.
                    pass
                finally:
                    if fd is not None:
                        os.close(fd)

    def _close_wakeups(self) -> None:
        with self._wake_lock:
            self._wake_closed = True
            for fd in (self._wake_read_fd, self._wake_hold_fd):
                if fd is not None:
                    os.close(fd)
            self._wake_read_fd = self._wake_hold_fd = None
            if self._wake_path is not None:
                try:
                    os.unlink(self._wake_path)
                except FileNotFoundError:
                    pass
                self._wake_path = None
                try:
                    os.rmdir(self._wake_directory)
                except OSError:
                    # Other receivers may still own FIFOs in this deployment.
                    pass

    def _publish_atomic(self, name: str, payload: memoryview) -> None:
        if self._rust is not None:
            self._rust.publish_atomic(self._atomic_dir, os.path.basename(name), bytes(payload))
            return
        path = f"{self.shm_directory}/{name}"
        fd = os.open(self.shm_directory, os.O_TMPFILE | os.O_WRONLY, 0o600)
        try:
            while payload:
                n = os.write(fd, payload)
                if not n:
                    raise OSError("Short write to shared memory")
                payload = payload[n:]
            os.link(f"/proc/self/fd/{fd}", path, src_dir_fd=fd, follow_symlinks=True)
        finally:
            os.close(fd)

    def _consume_atomic(self, key: str) -> tuple[Any, int] | None:
        path = f"{self.shm_directory}/{self._shm_name(key)}"
        consumed = False
        try:
            if self._rust is not None:
                raw = self._rust.consume_atomic(self._atomic_dir, os.path.basename(path))
                consumed = True
                self._forget_key(key)
                return self._serde.deserialize(raw), len(raw)
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                os.unlink(path)
                self._forget_key(key)
                with os.fdopen(fd, "rb", closefd=False) as src:
                    raw = src.read()
            finally:
                os.close(fd)
            return self._serde.deserialize(raw), len(raw)
        except Exception as exc:
            if self._rust is not None and (consumed or isinstance(exc, self._rust.ClaimedError)):
                if not consumed:
                    self._forget_key(key)
                raise PermanentTransferError(f"Cannot read claimed SHM payload {key}: {exc}") from exc
            if not isinstance(exc, FileNotFoundError):
                logger.error("SharedMemoryConnector atomic get failed for %s: %s", key, exc)
            return None

    def _forget_key(self, key: str) -> None:
        with self._pending_keys_lock:
            self._pending_keys.pop(key, None)

    def put(
        self,
        from_stage: str,
        to_stage: str,
        put_key: str,
        data: Any,
    ) -> tuple[bool, int, dict[str, Any] | None]:
        try:
            if not self._peer_visible(to_stage):
                logger.error(
                    "SharedMemoryConnector cannot see stage %s shared memory; refusing put for %s",
                    to_stage,
                    put_key,
                )
                return False, 0, None
            # Keep per-send housekeeping small when unread chunks accumulate.
            # Explicit sweeps retain a larger budget to drain stale records.
            self.reap_consumed(max_keys=4)
            buffer = self._thread_encode_buffer()
            size = self._serde.serialize_into(data, buffer)
            payload = memoryview(buffer)[:size]

            name = self._shm_name(put_key)
            if self._atomic_dir:
                self._publish_atomic(name, payload)
                meta = {"name": name, "size": size}
            else:
                lock_file = self._lock_file(name)
                with open(lock_file, "wb+") as lockf:
                    fcntl.flock(lockf, fcntl.LOCK_EX)
                    meta = self._write_bytes(payload, name)
                    fcntl.flock(lockf, fcntl.LOCK_UN)

            # meta contains {'name': ..., 'size': ...}
            metadata = {"shm": meta, "size": size}
            with self._pending_keys_lock:
                self._pending_keys[put_key] = None
            try:
                self._wake_receiver(to_stage)
            except Exception as exc:
                if self._rust is None:
                    raise
                logger.warning("SHM wakeup failed after publishing %s: %s", put_key, exc)

            self._metrics["puts"] += 1
            self._metrics["bytes_transferred"] += size

            return True, size, metadata

        except Exception as e:
            logger.error(f"SharedMemoryConnector put failed for req {put_key}: {e}")
            return False, 0, None

    def _get_data_with_lock(self, key: str, shm_handle: dict[str, Any]) -> tuple[Any, int] | None:
        lock_file = self._lock_file(shm_handle["name"])
        consumed = False
        try:
            with open(lock_file, "rb+") as lockf:
                fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                data_bytes = self._read_bytes(shm_handle)
                consumed = True
                fcntl.flock(lockf, fcntl.LOCK_UN)
            obj = self._serde.deserialize(data_bytes)
            result = (obj, len(data_bytes))
            return result
        except Exception as exc:
            if self._rust is not None and (consumed or isinstance(exc, self._rust.ClaimedError)):
                consumed = True
                self._forget_key(key)
                raise PermanentTransferError(f"Cannot read claimed SHM payload {key}: {exc}") from exc
            if not isinstance(exc, (BlockingIOError, FileNotFoundError)):
                logger.error("SharedMemoryConnector shm get failed for %s: %s", key, exc)
            return None
        finally:
            if consumed:
                try:
                    os.remove(lock_file)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    if self._rust is None:
                        raise
                    logger.warning("Failed to remove SHM lock for %s: %s", key, exc)

    def get(
        self,
        from_stage: str,
        to_stage: str,
        get_key: str,
        metadata=None,
    ) -> tuple[Any, int] | None:
        if self._atomic_dir:
            result = self._consume_atomic(get_key)
        else:
            if isinstance(metadata, dict) and get_key in metadata:
                metadata = metadata.get(get_key)

            if isinstance(metadata, dict) and "shm" in metadata:
                shm_handle = metadata["shm"]
                if self._rust is not None:
                    _check_segment_name(get_key)
                    _check_segment_name(shm_handle["name"])
            else:
                shm_handle = {"name": self._shm_name(get_key)}
            result = self._get_data_with_lock(get_key, shm_handle)
            if result is not None:
                self._forget_key(get_key)

        if result is not None:
            self._metrics["gets"] += 1
        return result

    def cleanup(self, request_id: str) -> bool:
        """Unlink the exact key passed to ``put()``, never a request-id prefix.

        Returns True when an unconsumed segment was actually unlinked.
        """
        key = request_id
        unlinked = False
        with self._pending_keys_lock:
            self._pending_keys.pop(key, None)
            try:
                self._unlink_segment(self._shm_name(key))
                logger.debug("cleanup: unlinked unconsumed SHM segment %s", key)
                unlinked = True
            except FileNotFoundError:
                pass
            except Exception as e:
                logger.debug("cleanup: failed to unlink SHM segment %s: %s", key, e)
            if self._atomic_dir:
                return unlinked
            lock_file = self._lock_file(self._shm_name(key))
            if os.path.exists(lock_file):
                try:
                    os.remove(lock_file)
                except OSError:
                    pass
        return unlinked

    def cleanup_prefix(self, key_prefix: str) -> int:
        """Unlink every tracked key of the form ``{key_prefix}{chunk_id}``.

        Only keys still in ``_pending_keys`` are considered, and the suffix
        must be a bare integer chunk id, so another request whose id merely
        shares the prefix is never matched. Returns the unlinked count.
        """
        with self._pending_keys_lock:
            keys = [k for k in self._pending_keys if k.startswith(key_prefix) and k[len(key_prefix) :].isdigit()]
        return sum(self.cleanup(key) for key in keys)

    def close(self) -> None:
        """Unlink all remaining tracked SHM segments."""
        with self._pending_keys_lock:
            keys = list(self._pending_keys)
        for key in keys:
            self.cleanup(key)
        self._drop_visibility()
        self._close_wakeups()
        if self._scope_fd is not None and self._atomic_dir:
            os.close(self._scope_fd)
            self._scope_fd = None
            self._retire_chunk_scope(self._atomic_dir)

    def reap_consumed(self, *, max_keys: int = 64) -> None:
        """Bounded round-robin sweep; receivers unlink SHM in another process."""
        with self._pending_keys_lock:
            for _ in range(min(max_keys, len(self._pending_keys))):
                key, _ = self._pending_keys.popitem(last=False)
                if self._shm_exists(key):
                    self._pending_keys[key] = None

    def health(self) -> dict[str, Any]:
        if self._visibility_error is not None:
            return {"status": "unhealthy", "error": self._visibility_error, **self._metrics}
        return {"status": "healthy", **self._metrics}
