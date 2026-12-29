# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import fcntl
import glob
import hashlib
import os
import select
import stat
import sys
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from multiprocessing import shared_memory as shm_pkg
from typing import Any

from vllm_omni.entrypoints.stage_utils import shm_read_bytes, shm_write_bytes

from ..utils.logging import get_connector_logger
from ..utils.serialization import OmniSerde
from .base import OmniConnectorBase, PermanentTransferError

logger = get_connector_logger(__name__)

_VERIFIED_F32_DIGEST_LOCK = threading.RLock()
_VERIFIED_F32_DIGESTS: OrderedDict[int, tuple[weakref.ref[Any], int, int, int, bytes, bytes]] = OrderedDict()
_VERIFIED_F32_DIGESTS_BY_ADDR: OrderedDict[tuple[int, int], tuple[weakref.ref[Any], int, int, int, bytes, bytes]] = (
    OrderedDict()
)
_VERIFIED_F32_OWNER_KEYS: dict[int, set[tuple[int, int]]] = {}
_VERIFIED_F32_OWNER_WREFS: dict[int, weakref.ref[Any]] = {}
_VERIFIED_F32_DIGEST_MAX = 256
_WEAKREF_ARRAY_CLS: Any = None


def _get_weakref_array_cls() -> Any:
    global _WEAKREF_ARRAY_CLS
    if _WEAKREF_ARRAY_CLS is None:
        import numpy as np

        class _WeakRefArray(np.ndarray):
            """Minimal ndarray subclass supporting weakref for ABA-free slab tracking."""

        _WEAKREF_ARRAY_CLS = _WeakRefArray
    return _WEAKREF_ARRAY_CLS


def _evict_verified_f32_digest(obj_id: int, ref: weakref.ref[Any]) -> None:
    with _VERIFIED_F32_DIGEST_LOCK:
        entry = _VERIFIED_F32_DIGESTS.get(obj_id)
        if entry is not None and entry[0] is ref:
            _VERIFIED_F32_DIGESTS.pop(obj_id, None)


def _evict_verified_f32_owner(owner_id: int, ref: weakref.ref[Any]) -> None:
    with _VERIFIED_F32_DIGEST_LOCK:
        if _VERIFIED_F32_OWNER_WREFS.get(owner_id) is not ref:
            return
        _VERIFIED_F32_OWNER_WREFS.pop(owner_id, None)
        keys = _VERIFIED_F32_OWNER_KEYS.pop(owner_id, ())
        for addr_key in keys:
            entry = _VERIFIED_F32_DIGESTS_BY_ADDR.get(addr_key)
            if entry is not None and entry[0] is ref:
                _VERIFIED_F32_DIGESTS_BY_ADDR.pop(addr_key, None)


def register_verified_f32_digest(
    tensor: Any,
    digest_bytes: bytes,
    *,
    _owner: Any = None,
    _raw_bytes: bytes | None = None,
) -> None:
    """Associate a verified SHA-256 digest with a freshly materialized CPU float32 1D tensor."""
    if len(digest_bytes) != 32:
        return
    try:
        if (
            tensor.device.type != "cpu"
            or str(tensor.dtype) != "torch.float32"
            or tensor.ndim != 1
            or not tensor.is_contiguous()
            or tensor.numel() == 0
            or tensor.is_inference()
        ):
            return
        obj_id = id(tensor)
        ptr = int(tensor.data_ptr())
        ver = int(tensor._version)
        numel = int(tensor.numel())
        expected_raw = (
            _raw_bytes
            if (_raw_bytes is not None and len(_raw_bytes) == numel * 4)
            else bytes(memoryview(tensor.detach().numpy()).cast("B"))
        )

        def _on_tensor_gc(_ref: Any, oid: int = obj_id) -> None:
            _evict_verified_f32_digest(oid, _ref)

        wref = weakref.ref(tensor, _on_tensor_gc)
        owner = tensor if _owner is None else _owner
        owner_id = id(owner)
    except Exception:
        return
    addr_key = (ptr, numel)
    with _VERIFIED_F32_DIGEST_LOCK:
        _VERIFIED_F32_DIGESTS[obj_id] = (wref, ptr, ver, numel, expected_raw, digest_bytes)
        _VERIFIED_F32_DIGESTS.move_to_end(obj_id)
        while len(_VERIFIED_F32_DIGESTS) > _VERIFIED_F32_DIGEST_MAX:
            _VERIFIED_F32_DIGESTS.popitem(last=False)
        owner_wref = _VERIFIED_F32_OWNER_WREFS.get(owner_id)
        if owner_wref is None or owner_wref() is not owner:
            try:

                def _on_owner_gc(_ref: Any, oid: int = owner_id) -> None:
                    _evict_verified_f32_owner(oid, _ref)

                owner_wref = weakref.ref(owner, _on_owner_gc)
            except TypeError:
                owner_wref = None
            if owner_wref is not None:
                _VERIFIED_F32_OWNER_WREFS[owner_id] = owner_wref
                _VERIFIED_F32_OWNER_KEYS[owner_id] = set()
        if owner_wref is not None:
            _VERIFIED_F32_DIGESTS_BY_ADDR[addr_key] = (owner_wref, ptr, ver, numel, expected_raw, digest_bytes)
            _VERIFIED_F32_DIGESTS_BY_ADDR.move_to_end(addr_key)
            _VERIFIED_F32_OWNER_KEYS.setdefault(owner_id, set()).add(addr_key)
            while len(_VERIFIED_F32_DIGESTS_BY_ADDR) > _VERIFIED_F32_DIGEST_MAX:
                ev_key, ev_entry = _VERIFIED_F32_DIGESTS_BY_ADDR.popitem(last=False)
                ev_owner = ev_entry[0]()
                if ev_owner is not None:
                    ev_oid = id(ev_owner)
                    ev_set = _VERIFIED_F32_OWNER_KEYS.get(ev_oid)
                    if ev_set is not None:
                        ev_set.discard(ev_key)
                        if not ev_set:
                            _VERIFIED_F32_OWNER_KEYS.pop(ev_oid, None)
                            _VERIFIED_F32_OWNER_WREFS.pop(ev_oid, None)


def lookup_verified_f32_digest(tensor: Any) -> bytes | None:
    """Return the cached 32-byte SHA-256 digest if ``tensor`` is byte-identical since registration.

    Survives ``tensor.detach()`` by matching the ABA-safe ``(data_ptr, numel)``
    slab entry while its backing allocation owner remains alive and verifies full
    byte-for-byte equality via CPython's C ``memcmp`` over ``memoryview``.
    """
    try:
        if (
            tensor.device.type != "cpu"
            or str(tensor.dtype) != "torch.float32"
            or tensor.ndim != 1
            or not tensor.is_contiguous()
            or tensor.numel() == 0
            or tensor.is_inference()
        ):
            return None
        obj_id = id(tensor)
        ptr = int(tensor.data_ptr())
        ver = int(tensor._version)
        numel = int(tensor.numel())
        addr_key = (ptr, numel)
        by_addr = False
        with _VERIFIED_F32_DIGEST_LOCK:
            entry = _VERIFIED_F32_DIGESTS.get(obj_id)
            if entry is not None:
                wref, e_ptr, e_ver, e_numel, expected_raw, digest_bytes = entry
                if wref() is not tensor or ptr != e_ptr or ver != e_ver or numel != e_numel:
                    _VERIFIED_F32_DIGESTS.pop(obj_id, None)
                    entry = None
                else:
                    _VERIFIED_F32_DIGESTS.move_to_end(obj_id)
            if entry is None:
                entry = _VERIFIED_F32_DIGESTS_BY_ADDR.get(addr_key)
                if entry is None:
                    return None
                by_addr = True
                wref, e_ptr, e_ver, e_numel, expected_raw, digest_bytes = entry
                if wref() is None or ptr != e_ptr or ver != e_ver or numel != e_numel:
                    _VERIFIED_F32_DIGESTS_BY_ADDR.pop(addr_key, None)
                    return None
                _VERIFIED_F32_DIGESTS_BY_ADDR.move_to_end(addr_key)
        cur_mv = memoryview(tensor.detach().numpy()).cast("B")
        if cur_mv != memoryview(expected_raw):
            with _VERIFIED_F32_DIGEST_LOCK:
                if by_addr:
                    if _VERIFIED_F32_DIGESTS_BY_ADDR.get(addr_key) is entry:
                        _VERIFIED_F32_DIGESTS_BY_ADDR.pop(addr_key, None)
                elif _VERIFIED_F32_DIGESTS.get(obj_id) is entry:
                    _VERIFIED_F32_DIGESTS.pop(obj_id, None)
                addr_entry = _VERIFIED_F32_DIGESTS_BY_ADDR.get(addr_key)
                if addr_entry is not None and addr_entry[1] == ptr and addr_entry[3] == numel:
                    _VERIFIED_F32_DIGESTS_BY_ADDR.pop(addr_key, None)
            return None
        return digest_bytes
    except Exception:
        return None


def _wakeup_enabled() -> bool:
    return os.environ.get("VLLM_OMNI_SHM_WAKEUP", "1") == "1"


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
    _SHM_BLOB_MARKER = "__omni_shm_blob__"
    _SHM_BLOB_MIN_BYTES = 32 * 1024
    _SHM_BLOB_MAX_BYTES = 4 * 1024 * 1024
    _SHM_BLOB_MAX_ENTRIES = 32
    _REF_F32_SLAB_ELEMS = 4 * 1024 * 1024  # 16 MiB pre-faulted bump slab for f32 ref_audio bursts
    _REF_F32_SLAB_ALIGN = 16  # 64-byte SIMD alignment (16 float32 elements)
    _HEX_CHARS = frozenset("0123456789abcdef")

    def atomic_segment_digest(self, key: str) -> str:
        """Return cached hex SHA-256 filename for ``key`` inside ``_atomic_dir``."""
        lock = getattr(self, "_atomic_digest_lock", None)
        if lock is None:
            lock = self._atomic_digest_lock = threading.Lock()
        with lock:
            cache: dict[str, str] | None = getattr(self, "_atomic_digest_cache", None)
            if cache is None:
                cache = {}
                self._atomic_digest_cache: dict[str, str] = cache
            digest = cache.get(key)
            if digest is None:
                digest = hashlib.sha256(key.encode()).hexdigest()
                if len(cache) >= 4096:
                    cache.clear()
                cache[key] = digest
            return digest

    def list_ready_atomic_names(self) -> set[str] | None:
        """Snapshot filenames currently linked in ``_atomic_dir``, or None if inactive."""
        atomic_dir = getattr(self, "_atomic_dir", None)
        if not atomic_dir:
            return None
        try:
            return set(os.listdir(atomic_dir))
        except OSError:
            return None

    def _shm_name(self, key: str) -> str:
        """Map a logical key to an OS segment name."""
        if self._atomic_dir:
            base: str | None = getattr(self, "_atomic_basename", None)
            if base is None:
                base = os.path.basename(self._atomic_dir)
                self._atomic_basename: str | None = base
            return f"{base}/{self.atomic_segment_digest(key)}"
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
        return shm_write_bytes(payload, name=name)

    def _read_bytes(self, metadata: dict[str, Any]) -> bytes:
        """Read logical payload bytes and unlink under the segment lock."""
        return shm_read_bytes(metadata)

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
        self._publish_visibility()
        self._atomic_dir: str | None = None
        self._atomic_basename = None
        self._atomic_digest_lock = threading.Lock()
        self._atomic_digest_cache = {}
        self._blob_lock = threading.Lock()
        self._published_blobs: set[str] = set()
        self._blob_bytes_id_cache: OrderedDict[int, tuple[bytes, str]] = OrderedDict()
        self._blob_read_cache: OrderedDict[str, bytes] = OrderedDict()
        self._blob_digest_bytes_cache: dict[str, bytes] = {}
        self._ref_f32_slab: Any = None
        self._ref_f32_slab_off: int = 0
        self._scope_fd: int | None = None
        if (
            config.get("atomic_chunk_shm")
            and type(self) is SharedMemoryConnector
            and sys.platform == "linux"
            and hasattr(os, "O_TMPFILE")
        ):
            self._atomic_dir = self._visibility_directory() + "_locked_chunks"
            self._atomic_basename = os.path.basename(self._atomic_dir)
            self._scope_fd = self._join_chunk_scope(self._atomic_dir)
            pattern = f"{self.shm_directory}/omni_shm_visible_{os.getuid()}_" + "[0-9a-f]" * 24 + "_locked_chunks"
            for path in glob.iglob(pattern):
                if path != self._atomic_dir:
                    self._retire_chunk_scope(path)
            logger.info("Atomic SHM chunks enabled for stage %s", self.stage_id)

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
                    if (len(key) == 64 and SharedMemoryConnector._HEX_CHARS.issuperset(key)) or (
                        key.startswith("blob_")
                        and len(key) == 69
                        and SharedMemoryConnector._HEX_CHARS.issuperset(key[5:])
                    ):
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

    def wake_receiver(self, to_stage: Any) -> None:
        """Notify receiver stage(s) that queued shared-memory payloads are ready."""
        self._wake_receiver(to_stage)
        self.reap_consumed(max_keys=16)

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

    def _publish_blob_once(self, digest: str, payload: memoryview) -> bool:
        """Atomically publish an immutable content-addressed blob in ``_atomic_dir``."""
        atomic_dir = self._atomic_dir
        if not atomic_dir or not hasattr(os, "O_TMPFILE"):
            return False
        max_published = max(self._SHM_BLOB_MAX_ENTRIES, 256)
        with self._blob_lock:
            if digest in self._published_blobs:
                return True
            if len(self._published_blobs) >= max_published:
                return False
            self._published_blobs.add(digest)
            # Keep the reservation lock until the link is visible. Otherwise a
            # concurrent sender can observe the digest in ``_published_blobs``
            # and publish a referencing chunk before this blob exists.
            path = f"{atomic_dir}/blob_{digest}"
            try:
                fd = os.open(atomic_dir, os.O_TMPFILE | os.O_WRONLY, 0o600)
                try:
                    mv = payload
                    while mv:
                        n = os.write(fd, mv)
                        if not n:
                            raise OSError("Short write to shared memory blob")
                        mv = mv[n:]
                    try:
                        os.link(f"/proc/self/fd/{fd}", path, src_dir_fd=fd, follow_symlinks=True)
                    except FileExistsError:
                        pass
                finally:
                    os.close(fd)
            except OSError:
                self._published_blobs.discard(digest)
                return False
            except BaseException:
                self._published_blobs.discard(digest)
                raise
            return True

    def _intern_ref_blob(self, data: Any) -> Any:
        """Replace repeated large ``codes.ref`` payloads with an atomic-dir blob handle."""
        if not self._atomic_dir:
            return data
        if isinstance(data, dict):
            is_struct = False
            codes = data.get("codes")
            if not isinstance(codes, dict):
                return data
            ref = codes.get("ref")
        else:
            import msgspec

            if not isinstance(data, msgspec.Struct):
                return data
            is_struct = True
            codes = getattr(data, "codes", None)
            if codes is None or not isinstance(codes, msgspec.Struct):
                return data
            ref = getattr(codes, "ref", None)

        if ref is None:
            return data

        if type(ref) is bytes:
            nbytes = len(ref)
            if not (self._SHM_BLOB_MIN_BYTES <= nbytes <= self._SHM_BLOB_MAX_BYTES):
                return data
            obj_id = id(ref)
            digest: str | None = None
            with self._blob_lock:
                cached = self._blob_bytes_id_cache.get(obj_id)
                if cached is not None and cached[0] is ref:
                    self._blob_bytes_id_cache.move_to_end(obj_id)
                    digest = cached[1]
            if digest is None:
                digest = hashlib.sha256(ref).hexdigest()
                with self._blob_lock:
                    self._blob_bytes_id_cache[obj_id] = (ref, digest)
                    self._blob_bytes_id_cache.move_to_end(obj_id)
                    while len(self._blob_bytes_id_cache) > self._SHM_BLOB_MAX_ENTRIES:
                        self._blob_bytes_id_cache.popitem(last=False)
            if not self._publish_blob_once(digest, memoryview(ref)):
                return data
            sentinel: dict[str, Any] = {self._SHM_BLOB_MARKER: digest, "kind": "bytes", "numel": nbytes}
        else:
            import torch

            if not (
                isinstance(ref, torch.Tensor)
                and ref.device.type == "cpu"
                and ref.dtype == torch.float32
                and ref.ndim == 1
                and ref.is_contiguous()
                and not ref.requires_grad
            ):
                return data
            numel = int(ref.numel())
            nbytes = numel * 4
            if not (self._SHM_BLOB_MIN_BYTES <= nbytes <= self._SHM_BLOB_MAX_BYTES):
                return data
            raw_mv = memoryview(ref.detach().numpy()).cast("B")
            # Always hash mutable float32 tensors directly (in-place NumPy/memoryview
            # writes do not bump torch._version). Only immutable ``bytes`` use id-caching.
            digest = hashlib.sha256(raw_mv).hexdigest()
            if not self._publish_blob_once(digest, raw_mv):
                return data
            sentinel = {self._SHM_BLOB_MARKER: digest, "kind": "f32_1d", "numel": numel}

        if is_struct:
            import msgspec

            return msgspec.structs.replace(data, codes=msgspec.structs.replace(codes, ref=sentinel))  # type: ignore[type-var]
        new_codes = dict(codes)
        new_codes["ref"] = sentinel
        new_data = dict(data)
        new_data["codes"] = new_codes
        return new_data

    def _alloc_ref_f32_from_slab_with_owner(self, raw: bytes, numel: int) -> tuple[Any, Any]:
        """Copy an interned float32 ref blob into an owned, non-overlapping mutable tensor.

        Allocates from a pre-faulted 16 MiB weakrefable bump slab so simultaneous
        C=32 first-chunk bursts avoid per-request Linux ``mmap()`` + page-fault
        storms while every returned tensor keeps its own disjoint, 64B-aligned
        mutable slice and ABA-free digest lifetime tracking across ``.detach()``.
        """
        import numpy as np
        import torch

        if numel == 0:
            with torch.inference_mode(False):
                empty = torch.empty(0, dtype=torch.float32)
                return empty, empty
        weak_cls = _get_weakref_array_cls()
        if numel > (self._REF_F32_SLAB_ELEMS // 2):
            arr = np.frombuffer(raw, dtype=np.float32).copy().view(weak_cls)
            with torch.inference_mode(False):
                return torch.from_numpy(arr), arr
        align_mask = self._REF_F32_SLAB_ALIGN - 1
        with self._blob_lock:
            slab = self._ref_f32_slab
            off = self._ref_f32_slab_off
            if slab is None or off + numel > self._REF_F32_SLAB_ELEMS:
                slab = np.empty(self._REF_F32_SLAB_ELEMS, dtype=np.float32).view(weak_cls)
                # Pre-fault every 4 KiB page once per 16 MiB slab.
                slab.view(np.uint8)[::4096] = 0
                self._ref_f32_slab = slab
                off = 0
            view = slab[off : off + numel]
            self._ref_f32_slab_off = (off + numel + align_mask) & ~align_mask
        np.copyto(view, np.frombuffer(raw, dtype=np.float32))
        with torch.inference_mode(False):
            return torch.from_numpy(view), slab

    def _alloc_ref_f32_from_slab(self, raw: bytes, numel: int) -> Any:
        tensor, _ = self._alloc_ref_f32_from_slab_with_owner(raw, numel)
        return tensor

    def _resolve_ref_blob(self, obj: Any) -> Any:
        """Restore an interned ``codes.ref`` blob handle to owned bytes/tensor."""
        if not self._atomic_dir or not isinstance(obj, dict):
            return obj
        codes = obj.get("codes")
        if not isinstance(codes, dict):
            return obj
        ref = codes.get("ref")
        if not isinstance(ref, dict) or self._SHM_BLOB_MARKER not in ref:
            return obj
        digest = ref.get(self._SHM_BLOB_MARKER)
        kind = ref.get("kind")
        numel = ref.get("numel")
        if not (isinstance(digest, str) and len(digest) == 64):
            raise ValueError(f"Invalid SHM blob digest: {digest!r}")
        if kind not in ("bytes", "f32_1d") or isinstance(numel, bool) or not isinstance(numel, int) or numel < 0:
            raise ValueError(f"Invalid SHM blob metadata: kind={kind!r} numel={numel!r}")
        expected_bytes = numel if kind == "bytes" else numel * 4
        with self._blob_lock:
            raw = self._blob_read_cache.get(digest)
            digest_bytes = self._blob_digest_bytes_cache.get(digest) if raw is not None else None
            if raw is not None:
                self._blob_read_cache.move_to_end(digest)
        if digest_bytes is None and not self._HEX_CHARS.issuperset(digest):
            raise ValueError(f"Invalid SHM blob digest: {digest!r}")
        if raw is None:
            path = f"{self._atomic_dir}/blob_{digest}"
            flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
            fd = os.open(path, flags)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode):
                    raise OSError(f"SHM blob {digest} is not a regular file")
                if info.st_size != expected_bytes:
                    raise OSError(f"SHM blob {digest} size mismatch: expected {expected_bytes}, got {info.st_size}")
                with os.fdopen(fd, "rb", closefd=False) as src:
                    raw = src.read()
            finally:
                os.close(fd)
        # The digest identifies the bytes, not the current handle's kind or length.
        if len(raw) != expected_bytes:
            raise OSError(f"SHM blob {digest} size mismatch: expected {expected_bytes}, got {len(raw)}")
        if digest_bytes is None:
            digest_bytes = bytes.fromhex(digest)
            if hashlib.sha256(raw).digest() != digest_bytes:
                raise OSError(f"SHM blob {digest} digest mismatch")
            with self._blob_lock:
                self._blob_read_cache[digest] = raw
                self._blob_digest_bytes_cache[digest] = digest_bytes
                self._blob_read_cache.move_to_end(digest)
                while len(self._blob_read_cache) > self._SHM_BLOB_MAX_ENTRIES:
                    evicted_k, _ = self._blob_read_cache.popitem(last=False)
                    self._blob_digest_bytes_cache.pop(evicted_k, None)
        if kind == "bytes":
            codes["ref"] = raw
        else:
            ref_tensor, owner = self._alloc_ref_f32_from_slab_with_owner(raw, numel)
            register_verified_f32_digest(ref_tensor, digest_bytes, _owner=owner, _raw_bytes=raw)
            codes["ref"] = ref_tensor
        return obj

    def _publish_atomic(self, name: str, payload: memoryview) -> None:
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
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        try:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            with self._pending_keys_lock:
                self._pending_keys.pop(key, None)
            lock = getattr(self, "_atomic_digest_lock", None)
            cache = getattr(self, "_atomic_digest_cache", None)
            if cache is not None:
                if lock is not None:
                    with lock:
                        cache.pop(key, None)
                else:
                    cache.pop(key, None)
            with os.fdopen(fd, "rb", closefd=False) as src:
                raw = src.read()
            obj = self._resolve_ref_blob(self._serde.deserialize(raw))
        except Exception as exc:
            logger.error("SharedMemoryConnector atomic get failed for %s: %s", key, exc)
            raise PermanentTransferError(f"SharedMemoryConnector atomic get failed for {key}: {exc}") from exc
        finally:
            os.close(fd)
        return obj, len(raw)

    def put(
        self,
        from_stage: str,
        to_stage: str,
        put_key: str,
        data: Any,
        *,
        wake: bool = True,
    ) -> tuple[bool, int, dict[str, Any] | None]:
        try:
            if not self._peer_visible(to_stage):
                logger.error(
                    "SharedMemoryConnector cannot see stage %s shared memory; refusing put for %s",
                    to_stage,
                    put_key,
                )
                return False, 0, None
            # Drain small queues on the next send, and sweep every send above
            # the high watermark so cleanup can catch up with consumption.
            # Defer per-item sweeps across wake=False cohort publishes until
            # wake_receiver() (unless pending reaches the safety cap).
            pending = len(self._pending_keys)
            if pending and (
                pending >= 128 or (wake and (pending <= 4 or pending > 32 or (self._metrics["puts"] & 7) == 0))
            ):
                self.reap_consumed(max_keys=4)
            buffer = self._thread_encode_buffer()
            encoded_data = self._intern_ref_blob(data) if self._atomic_dir else data
            size = self._serde.serialize_into(encoded_data, buffer)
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
            if wake:
                self._wake_receiver(to_stage)

            self._metrics["puts"] += 1
            self._metrics["bytes_transferred"] += size

            return True, size, metadata

        except Exception as e:
            logger.error(f"SharedMemoryConnector put failed for req {put_key}: {e}")
            return False, 0, None

    def _get_data_with_lock(self, lock_file: str, shm_handle: dict[str, Any]) -> tuple[Any, int] | None:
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
        except (BlockingIOError, FileNotFoundError):
            return None
        except Exception as e:
            logger.error(f"SharedMemoryConnector shm get failed for req : {e}")
            return None
        finally:
            if consumed:
                try:
                    os.remove(lock_file)
                except FileNotFoundError:
                    pass

    def _get_by_key(self, get_key: str) -> tuple[Any, int] | None:
        """Read a SHM segment addressed purely by *get_key*."""
        # Take the publication lock before opening a possibly unsized segment.
        name = self._shm_name(get_key)
        lock_file = self._lock_file(name)
        result = self._get_data_with_lock(lock_file, {"name": name})
        if result is not None:
            with self._pending_keys_lock:
                self._pending_keys.pop(get_key, None)
        return result

    def get(
        self,
        from_stage: str,
        to_stage: str,
        get_key: str,
        metadata=None,
    ) -> tuple[Any, int] | None:
        if self._atomic_dir:
            result = self._consume_atomic(get_key)
        elif metadata is not None:
            if isinstance(metadata, dict) and get_key in metadata:
                metadata = metadata.get(get_key)

            if isinstance(metadata, dict) and "shm" in metadata:
                shm_handle = metadata["shm"]
                lock_file = self._lock_file(shm_handle["name"])
                result = self._get_data_with_lock(lock_file, shm_handle)
                if result is not None:
                    with self._pending_keys_lock:
                        self._pending_keys.pop(get_key, None)
            else:
                # Missing or non-SHM metadata falls back to key-based lookup.
                result = self._get_by_key(get_key)
        else:
            result = self._get_by_key(get_key)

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
        with self._blob_lock:
            self._ref_f32_slab = None
            self._ref_f32_slab_off = 0
            self._published_blobs.clear()
            self._blob_bytes_id_cache.clear()
            self._blob_read_cache.clear()
            self._blob_digest_bytes_cache.clear()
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
