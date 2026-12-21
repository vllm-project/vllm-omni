# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Node-local ``/dev/shm`` ring safetensors loader with page-cache eviction.

Designed for large multi-rank diffusion and multimodal deployments running on
slow network filesystems (e.g., NFS / SFS Turbo) or tight container memory
cgroups (e.g., 32-64 GiB RAM):

- Parses safetensors JSON headers upfront and applies ``weight_name_patterns``
  before reading any tensor payload bytes.
- Reads contiguous kept tensor batches sequentially with ``os.preadv`` across
  ``n_slots`` concurrent shards (avoiding per-rank redundant I/O and random
  mmap page-fault amplification).
- Shares each ring slot across co-located ranks via an immediately-unlinked
  POSIX ``/dev/shm`` mapping (zero residual files even on ``SIGKILL``).
- Actively calls ``POSIX_FADV_DONTNEED`` and ``malloc_trim(0)`` as batches and
  shards finish so page cache does not trigger container cgroup OOMs.
- Always yields owned tensor copies so ring wrap-around can never corrupt
  tensors retained by consumers.
"""

from __future__ import annotations

import ctypes
import fnmatch
import gc
import json
import os
import socket
import struct
import sys
import threading
import time
from collections.abc import Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from vllm.logger import init_logger

logger = init_logger(__name__)

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_DEFAULT_SUB_READ_BYTES = 16 * 1024 * 1024
_DEFAULT_MAX_GAP_BYTES = 4 * 1024 * 1024
_SHM_RING_HEADROOM_BYTES = 512 * 1024 * 1024
_SHM_FILE_HEADROOM_BYTES = 128 * 1024 * 1024
_LOW_MEM_BATCH_THRESHOLD = 34 * 1024**3
_VERY_LOW_MEM_SLOTS_THRESHOLD = 24 * 1024**3
_CGROUP_UNLIMITED = 1 << 60


def is_shm_ring_weight_load_enabled() -> bool:
    """Return True when ``VLLM_OMNI_SHM_RING_WEIGHT_LOAD`` is set to a truthy value."""
    return os.environ.get("VLLM_OMNI_SHM_RING_WEIGHT_LOAD", "").strip().lower() in _TRUTHY


def _build_dtype_map() -> dict[str, torch.dtype]:
    mapping: dict[str, torch.dtype] = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    for st_name, torch_name in (
        ("U16", "uint16"),
        ("U32", "uint32"),
        ("U64", "uint64"),
        ("F8_E4M3", "float8_e4m3fn"),
        ("F8_E5M2", "float8_e5m2"),
    ):
        dt = getattr(torch, torch_name, None)
        if dt is not None:
            mapping[st_name] = dt
    return mapping


_SAFETENSORS_DTYPE_MAP = _build_dtype_map()


def cgroup_memory_limit_bytes() -> int:
    """Return the active Linux container memory limit in bytes, or ``0`` if unlimited."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not raw or raw == "max":
            continue
        try:
            limit = int(raw)
        except ValueError:
            continue
        if 0 < limit < _CGROUP_UNLIMITED:
            return limit
    return 0


def advise_sequential(fd: int) -> None:
    """Hint sequential reads on ``fd`` when supported by the OS."""
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
        except OSError:
            pass


def advise_willneed(fd: int, offset: int, length: int) -> None:
    """Hint upcoming read-ahead on ``fd`` when supported by the OS."""
    if length > 0 and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_WILLNEED)
        except OSError:
            pass


def advise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    """Best-effort page-cache eviction on an open file descriptor."""
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def drop_page_cache(path: str | os.PathLike[str], offset: int = 0, length: int = 0) -> None:
    """Best-effort eviction of a file range from the Linux page cache."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


_LIBC_MALLOC_TRIM: Any = None
_LIBC_MALLOC_TRIM_CHECKED = False


def malloc_trim() -> None:
    """Best-effort glibc ``malloc_trim(0)`` on Linux to return freed heap arenas."""
    global _LIBC_MALLOC_TRIM, _LIBC_MALLOC_TRIM_CHECKED
    if not sys.platform.startswith("linux"):
        return
    if not _LIBC_MALLOC_TRIM_CHECKED:
        _LIBC_MALLOC_TRIM_CHECKED = True
        try:
            libc = ctypes.CDLL(None)
            fn = getattr(libc, "malloc_trim", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _LIBC_MALLOC_TRIM = fn
        except OSError:
            _LIBC_MALLOC_TRIM = None
    if _LIBC_MALLOC_TRIM is not None:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass


def _shm_identity() -> tuple[str, int] | None:
    """Return ``(hostname, st_dev)`` when ``/dev/shm`` is a writable directory."""
    shm_dir = "/dev/shm"
    if not (os.path.isdir(shm_dir) and os.access(shm_dir, os.W_OK | os.X_OK)):
        return None
    try:
        return (socket.gethostname(), int(os.stat(shm_dir).st_dev))
    except OSError:
        return None


def _dist_rank_world(group: Any = None) -> tuple[bool, int, int]:
    if dist.is_available() and dist.is_initialized():
        return True, int(dist.get_rank(group)), int(dist.get_world_size(group))
    return False, 0, 1


def can_share_local_shm(group: Any = None) -> bool:
    """Return True iff every rank in ``group`` shares one writable local ``/dev/shm``."""
    is_dist, _, world_size = _dist_rank_world(group)
    if not is_dist or world_size <= 1:
        return False
    ident = _shm_identity()
    gathered: list[tuple[str, int] | None] = [None] * world_size
    dist.all_gather_object(gathered, ident, group=group)
    return ident is not None and all(item == ident for item in gathered)


def _source_key(source: Any) -> tuple[Any, ...]:
    patterns = getattr(source, "weight_name_patterns", None)
    return (
        getattr(source, "prefix", ""),
        str(getattr(source, "model_or_path", "")),
        getattr(source, "subfolder", None),
        getattr(source, "revision", None),
        tuple(patterns) if patterns is not None else None,
        bool(getattr(source, "fall_back_to_pt", True)),
        tuple(getattr(source, "allow_patterns_overrides", None) or ()),
    )


def resolve_shared_shm_source_flags(sources: Sequence[Any], *, group: Any = None) -> list[bool]:
    """Collectively decide which sources all ranks load identically via shared ``/dev/shm``.

    Performs a single ``dist.all_gather_object`` across ``group`` so
    rank-asymmetric components (for example a text encoder loaded only on a
    subset of ranks) automatically fall back to non-barrier per-rank reads
    without deadlocking.
    """
    n_sources = len(sources)
    if n_sources == 0:
        return []
    is_dist, _, world_size = _dist_rank_world(group)
    if not is_dist or world_size <= 1:
        return [False] * n_sources
    local_ident = _shm_identity()
    local_keys = [_source_key(src) for src in sources]
    gathered: list[tuple[tuple[str, int] | None, list[tuple[Any, ...]]] | None] = [None] * world_size
    dist.all_gather_object(gathered, (local_ident, local_keys), group=group)

    if local_ident is None or any(entry is None or entry[0] != local_ident for entry in gathered):
        return [False] * n_sources

    flags: list[bool] = []
    for idx in range(n_sources):
        expected = local_keys[idx]
        shared = all(entry is not None and idx < len(entry[1]) and entry[1][idx] == expected for entry in gathered)
        flags.append(shared)
    return flags


def _read_safetensors_header(path: str | os.PathLike[str]) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as fh:
        hdr_len_bytes = fh.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr_raw = fh.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"Truncated safetensors JSON header in {path}")
    return 8 + hdr_len, json.loads(hdr_raw)


def _pread_exact(fd: int, length: int, offset: int) -> bytes:
    rem = length
    pos = offset
    chunks: list[bytes] = []
    while rem > 0:
        data = os.pread(fd, rem, pos)
        if not data:
            raise EOFError(f"Unexpected EOF during pread at offset={pos}, remaining={rem}")
        if len(data) == length:
            return data
        chunks.append(data)
        got = len(data)
        rem -= got
        pos += got
    return b"".join(chunks)


def _pread_into(
    fd: int,
    dst_mv: memoryview,
    offset: int,
    *,
    sub_read_bytes: int = _DEFAULT_SUB_READ_BYTES,
) -> None:
    """Read ``len(dst_mv)`` bytes from ``fd`` at ``offset`` directly into ``dst_mv``.

    Uses ``os.preadv`` when available to avoid allocating intermediate Python
    ``bytes`` buffers and performing an extra memcpy per chunk.
    """
    total = len(dst_mv)
    pos = 0
    if hasattr(os, "preadv"):
        while pos < total:
            step = min(sub_read_bytes, total - pos)
            view = dst_mv[pos : pos + step]
            try:
                n = os.preadv(fd, [view], offset + pos)
            finally:
                view.release()
            if n <= 0:
                raise EOFError(f"Unexpected EOF during preadv at offset={offset + pos}, remaining={total - pos}")
            pos += n
        return
    while pos < total:
        step = min(sub_read_bytes, total - pos)
        raw = _pread_exact(fd, step, offset + pos)
        dst_mv[pos : pos + len(raw)] = raw
        pos += len(raw)


def _matches_patterns(name: str, patterns: tuple[str, ...] | None) -> bool:
    if patterns is None:
        return True
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def _plan_shard_batches(
    files: Sequence[str],
    *,
    batch_cap: int,
    max_gap: int,
    weight_name_patterns: tuple[str, ...] | None,
) -> tuple[list[tuple[str, list[tuple[int, int, list[tuple[str, int, int, torch.dtype, tuple[int, ...]]]]]]], int]:
    shard_plans: list[tuple[str, list[tuple[int, int, list[tuple[str, int, int, torch.dtype, tuple[int, ...]]]]]]] = []
    max_span = 0
    for filename in files:
        data_base, hdr = _read_safetensors_header(filename)
        kept: list[tuple[int, int, str, torch.dtype, tuple[int, ...]]] = []
        for key, meta in hdr.items():
            if key == "__metadata__" or not _matches_patterns(key, weight_name_patterns):
                continue
            st_dtype = meta.get("dtype")
            dt = _SAFETENSORS_DTYPE_MAP.get(st_dtype)
            if dt is None:
                raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for key {key!r} in {filename}")
            s_off, e_off = meta["data_offsets"]
            shape = tuple(int(dim) for dim in meta["shape"])
            kept.append((data_base + int(s_off), data_base + int(e_off), key, dt, shape))
        kept.sort(key=lambda item: item[0])

        batches: list[tuple[int, int, list[tuple[str, int, int, torch.dtype, tuple[int, ...]]]]] = []
        cur_s = 0
        cur_e = 0
        cur_items: list[tuple[str, int, int, torch.dtype, tuple[int, ...]]] = []
        for abs_s, abs_e, key, dt, shape in kept:
            nbytes = abs_e - abs_s
            if not cur_items:
                cur_s = abs_s
                cur_e = abs_e
                cur_items = [(key, 0, nbytes, dt, shape)]
            else:
                gap = abs_s - cur_e
                new_span = abs_e - cur_s
                if 0 <= gap <= max_gap and new_span <= batch_cap:
                    cur_items.append((key, abs_s - cur_s, nbytes, dt, shape))
                    cur_e = abs_e
                else:
                    span = cur_e - cur_s
                    max_span = max(max_span, span)
                    batches.append((cur_s, span, cur_items))
                    cur_s = abs_s
                    cur_e = abs_e
                    cur_items = [(key, 0, nbytes, dt, shape)]
        if cur_items:
            span = cur_e - cur_s
            max_span = max(max_span, span)
            batches.append((cur_s, span, cur_items))
        shard_plans.append((filename, batches))
    return shard_plans, max_span


def _fallback_safe_open_iterator(
    files: Sequence[str],
    *,
    weight_name_patterns: tuple[str, ...] | None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    from safetensors import safe_open

    for idx, filename in enumerate(files):
        with safe_open(filename, framework="pt", device="cpu") as handle:
            for name in handle.keys():  # noqa: SIM118
                if not _matches_patterns(name, weight_name_patterns):
                    continue
                yield name, handle.get_tensor(name)
        drop_page_cache(filename)
        malloc_trim()
        if (idx & 3) == 3:
            gc.collect()
    gc.collect()


def shm_ring_safetensors_weights_iterator(
    hf_weights_files: Sequence[str],
    *,
    max_workers: int = 4,
    weight_name_patterns: tuple[str, ...] | None = None,
    use_distributed_shm: bool = False,
    sub_read_bytes: int = _DEFAULT_SUB_READ_BYTES,
    max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
    group: Any = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Stream safetensors weights using a coalesced multi-shard ring buffer.

    When ``use_distributed_shm`` is True (caller must ensure all ranks in
    ``group`` share ``/dev/shm`` and call with identical ``hf_weights_files``
    and ``weight_name_patterns``), Rank 0 reads sequentially into an
    immediately-unlinked ``/dev/shm`` ring shared by every rank. Otherwise, a
    rank-local CPU ring buffer is used with no collective barriers.
    """
    files = list(hf_weights_files)
    if not files:
        return

    is_dist, rank, world_size = _dist_rank_world(group)
    use_shm = bool(use_distributed_shm and is_dist and world_size > 1)
    is_reader = (not use_shm) or (rank == 0)

    cg_lim = cgroup_memory_limit_bytes()
    batch_cap = (256 * 1024 * 1024) if (0 < cg_lim <= _LOW_MEM_BATCH_THRESHOLD) else (512 * 1024 * 1024)
    plan_ok = True
    shard_plans: list[tuple[str, list[tuple[int, int, list[tuple[str, int, int, torch.dtype, tuple[int, ...]]]]]]] = []
    max_span = 0
    try:
        shard_plans, max_span = _plan_shard_batches(
            files,
            batch_cap=batch_cap,
            max_gap=max_gap_bytes,
            weight_name_patterns=weight_name_patterns,
        )
    except Exception as exc:
        logger.warning("Falling back from /dev/shm ring loader to safe_open due to plan error: %r", exc)
        plan_ok = False

    non_empty = [(idx, fn, bs) for idx, (fn, bs) in enumerate(shard_plans) if bs]
    slot_stride = (((max_span + 4095) // 4096) * 4096) if (plan_ok and max_span > 0) else 0
    req_workers = max(1, int(max_workers))
    n_slots = min(req_workers, len(non_empty)) if (plan_ok and non_empty) else 1
    if 0 < cg_lim <= _VERY_LOW_MEM_SLOTS_THRESHOLD:
        n_slots = min(n_slots, 2)

    shm_bytes = (slot_stride * n_slots) if (plan_ok and slot_stride > 0) else (-1 if not plan_ok else 0)
    shm_path = ""
    if use_shm:
        if is_reader and plan_ok and slot_stride > 0:
            try:
                st = os.statvfs("/dev/shm")
                avail_shm = int(st.f_bavail) * int(st.f_frsize)
                while n_slots > 1 and avail_shm < (slot_stride * n_slots + _SHM_RING_HEADROOM_BYTES):
                    n_slots = max(1, n_slots // 2)
                if avail_shm < slot_stride * n_slots + _SHM_RING_HEADROOM_BYTES:
                    logger.warning(
                        "Insufficient /dev/shm space (%d MiB free, need %d MiB); falling back to safe_open.",
                        avail_shm // (1024 * 1024),
                        (slot_stride + _SHM_RING_HEADROOM_BYTES) // (1024 * 1024),
                    )
                    shm_bytes = -1
                    n_slots = 0
                else:
                    shm_bytes = slot_stride * n_slots
                    nonce = time.time_ns() & 0xFFFFFFFFFFFF
                    shm_path = f"/dev/shm/vllm_omni_ld_{os.getpid()}_{nonce}.bin"
            except OSError as exc:
                logger.warning("statvfs(/dev/shm) failed (%r); falling back to safe_open.", exc)
                shm_bytes = -1
                n_slots = 0
        ctl: list[Any] = [shm_path, shm_bytes, n_slots]
        dist.broadcast_object_list(ctl, src=0, group=group)
        shm_path, shm_bytes, n_slots = str(ctl[0]), int(ctl[1]), int(ctl[2])

    if shm_bytes < 0 or not plan_ok or (max_span > 0 and n_slots < 1):
        yield from _fallback_safe_open_iterator(files, weight_name_patterns=weight_name_patterns)
        return

    if max_span == 0:
        return

    total = len(shard_plans)
    t_all = time.perf_counter()
    storage = None
    u8_buf = None
    executor: ThreadPoolExecutor | None = None
    shard_locks = [threading.Lock() for _ in range(total)]
    shard_fds: list[int | None] = [None] * total
    shard_rem = [len(bs) for _, bs in shard_plans]
    shard_t0 = [0.0] * total
    shard_bytes = [sum(sum(item[2] for item in items) for _, _, items in bs) for _, bs in shard_plans]
    in_flight: dict[int, Any] = {}

    try:
        if use_shm:
            if is_reader:
                shm_fd = os.open(shm_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
                try:
                    os.ftruncate(shm_fd, shm_bytes)
                finally:
                    os.close(shm_fd)
            dist.barrier(group=group)
            storage = torch.UntypedStorage.from_file(shm_path, shared=True, nbytes=shm_bytes)
            u8_buf = torch.tensor([], dtype=torch.uint8, device="cpu").set_(storage)
            dist.barrier(group=group)
            if is_reader:
                try:
                    os.unlink(shm_path)
                except OSError:
                    pass
        else:
            u8_buf = torch.empty(shm_bytes, dtype=torch.uint8, device="cpu")

        slots = [u8_buf[s * slot_stride : (s + 1) * slot_stride] for s in range(n_slots)]

        schedule: list[tuple[int, str, int, int, list[tuple[str, int, int, torch.dtype, tuple[int, ...]]], int, int]]
        schedule = []
        for win_s in range(0, len(non_empty), n_slots):
            win = non_empty[win_s : win_s + n_slots]
            max_b = max(len(entry[2]) for entry in win)
            for b_idx in range(max_b):
                for orig_idx, fname, batches in win:
                    if b_idx < len(batches):
                        b_start, b_span, b_items = batches[b_idx]
                        if b_idx + 1 < len(batches):
                            nxt_s, nxt_l, _ = batches[b_idx + 1]
                        else:
                            nxt_s, nxt_l = 0, 0
                        schedule.append((orig_idx, fname, b_start, b_span, b_items, nxt_s, nxt_l))

        if is_reader:
            executor = ThreadPoolExecutor(max_workers=n_slots, thread_name_prefix="shm-ring-load")

            def _fetch_step(step_k: int) -> None:
                orig_idx, fname, b_start, b_span, _, nxt_s, nxt_l = schedule[step_k]
                slot_idx = step_k % n_slots
                with shard_locks[orig_idx]:
                    fd = shard_fds[orig_idx]
                    if fd is None:
                        shard_t0[orig_idx] = time.perf_counter()
                        fd = os.open(fname, os.O_RDONLY)
                        shard_fds[orig_idx] = fd
                        advise_sequential(fd)
                    if b_span > 0:
                        slot_np = slots[slot_idx][:b_span].numpy()
                        slot_mv = memoryview(slot_np)
                        try:
                            _pread_into(fd, slot_mv, b_start, sub_read_bytes=sub_read_bytes)
                        finally:
                            slot_mv.release()
                            del slot_mv, slot_np
                        advise_dontneed(fd, b_start, b_span)
                        advise_willneed(fd, nxt_s, min(nxt_l, 128 * 1024 * 1024))
                    shard_rem[orig_idx] -= 1
                    if shard_rem[orig_idx] == 0:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                        shard_fds[orig_idx] = None
                        drop_page_cache(fname)
                        malloc_trim()
                        dt_s = max(time.perf_counter() - shard_t0[orig_idx], 1e-6)
                        sz = shard_bytes[orig_idx]
                        logger.debug(
                            "SHM ring loaded shard %d/%d (%s) in %.2fs (%.1f MB/s)",
                            orig_idx + 1,
                            total,
                            os.path.basename(fname),
                            dt_s,
                            (sz / 1048576.0) / dt_s,
                        )

            for pre_k in range(min(n_slots, len(schedule))):
                in_flight[pre_k] = executor.submit(_fetch_step, pre_k)

        for k, step_info in enumerate(schedule):
            _, _, _, _, b_items, _, _ = step_info
            slot_idx = k % n_slots
            if is_reader:
                in_flight.pop(k).result()
            if use_shm:
                dist.barrier(group=group)

            slot_buf = slots[slot_idx]
            for name, rel_off, nbytes, dt, shape in b_items:
                if nbytes == 0:
                    tensor = torch.empty(shape, dtype=dt, device="cpu")
                else:
                    # Yield an owned copy so ring wrap-around never overwrites
                    # tensors retained by the caller (e.g. buffered adapters).
                    tensor = slot_buf[rel_off : rel_off + nbytes].clone().view(dt).reshape(shape)
                yield name, tensor
                del tensor

            if use_shm:
                dist.barrier(group=group)
            nxt_k = k + n_slots
            if is_reader and nxt_k < len(schedule):
                in_flight[nxt_k] = executor.submit(_fetch_step, nxt_k)
            if (k & 15) == 15:
                gc.collect()

        gc.collect()
        if is_reader:
            dt_tot = max(time.perf_counter() - t_all, 1e-6)
            tot_bytes = sum(shard_bytes)
            logger.info(
                "SHM ring loader finished %d shard(s) (%d-slot ring, distributed=%s) in %.2fs (%.1f MB/s)",
                total,
                n_slots,
                use_shm,
                dt_tot,
                (tot_bytes / 1048576.0) / dt_tot,
            )
    finally:
        for fut in in_flight.values():
            fut.cancel()
        if executor is not None:
            executor.shutdown(wait=True)
        for fd in shard_fds:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if is_reader and shm_path and os.path.exists(shm_path):
            try:
                os.unlink(shm_path)
            except OSError:
                pass
        del u8_buf, storage
        gc.collect()
        if is_reader:
            malloc_trim()


def load_safetensors_shm_broadcast(
    filename: str | os.PathLike[str],
    *,
    sub_read_bytes: int = _DEFAULT_SUB_READ_BYTES,
    group: Any = None,
) -> dict[str, torch.Tensor]:
    """Load one safetensors file once on Rank 0 into ``/dev/shm`` and share with local ranks."""
    from safetensors.torch import load_file

    path_str = os.fspath(filename)
    is_dist, rank, world_size = _dist_rank_world(group)
    if not is_dist or world_size <= 1 or not can_share_local_shm(group=group):
        state = load_file(path_str, device="cpu")
        drop_page_cache(path_str)
        return state

    is_reader = rank == 0
    data_base, hdr = _read_safetensors_header(path_str)
    file_size = int(os.path.getsize(path_str))
    payload_bytes = max(0, file_size - data_base)
    if payload_bytes == 0:
        return load_file(path_str, device="cpu")

    shm_path = ""
    ok = True
    if is_reader:
        try:
            st = os.statvfs("/dev/shm")
            avail = int(st.f_bavail) * int(st.f_frsize)
            if avail < payload_bytes + _SHM_FILE_HEADROOM_BYTES:
                ok = False
            else:
                nonce = time.time_ns() & 0xFFFFFFFFFFFF
                shm_path = f"/dev/shm/vllm_omni_sf_{os.getpid()}_{nonce}.bin"
        except OSError:
            ok = False

    ctl: list[Any] = [ok, shm_path]
    dist.broadcast_object_list(ctl, src=0, group=group)
    ok, shm_path = bool(ctl[0]), str(ctl[1])
    if not ok or not shm_path:
        state = load_file(path_str, device="cpu")
        drop_page_cache(path_str)
        return state

    storage = None
    u8_buf = None
    try:
        if is_reader:
            fd_out = os.open(shm_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            try:
                os.ftruncate(fd_out, payload_bytes)
            finally:
                os.close(fd_out)
        dist.barrier(group=group)
        storage = torch.UntypedStorage.from_file(shm_path, shared=True, nbytes=payload_bytes)
        u8_buf = torch.tensor([], dtype=torch.uint8, device="cpu").set_(storage)
        dist.barrier(group=group)
        if is_reader:
            try:
                os.unlink(shm_path)
            except OSError:
                pass
            t0 = time.perf_counter()
            fd_in = os.open(path_str, os.O_RDONLY)
            try:
                advise_sequential(fd_in)
                mv = memoryview(u8_buf.numpy())
                try:
                    _pread_into(fd_in, mv, data_base, sub_read_bytes=sub_read_bytes)
                finally:
                    mv.release()
                advise_dontneed(fd_in)
            finally:
                os.close(fd_in)
            dt_s = max(time.perf_counter() - t0, 1e-6)
            logger.info(
                "SHM broadcast loaded %s (%.2f GB) in %.2fs (%.1f MB/s)",
                os.path.basename(path_str),
                payload_bytes / 1e9,
                dt_s,
                (payload_bytes / 1048576.0) / dt_s,
            )
        dist.barrier(group=group)

        state: dict[str, torch.Tensor] = {}
        for key, meta in hdr.items():
            if key == "__metadata__":
                continue
            st_dtype = meta.get("dtype")
            dt = _SAFETENSORS_DTYPE_MAP.get(st_dtype)
            if dt is None:
                raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for key {key!r} in {path_str}")
            s_off, e_off = meta["data_offsets"]
            shape = tuple(int(dim) for dim in meta["shape"])
            nbytes = int(e_off) - int(s_off)
            if nbytes == 0:
                state[key] = torch.empty(shape, dtype=dt, device="cpu")
            else:
                state[key] = u8_buf[int(s_off) : int(e_off)].clone().view(dt).reshape(shape)
        dist.barrier(group=group)
        return state
    finally:
        if is_reader and shm_path and os.path.exists(shm_path):
            try:
                os.unlink(shm_path)
            except OSError:
                pass
        del u8_buf, storage
        malloc_trim()
