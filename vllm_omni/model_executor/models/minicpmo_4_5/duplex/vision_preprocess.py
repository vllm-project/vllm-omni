# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU worker pools and speculative frame preparation for MiniCPM-o duplex."""

from __future__ import annotations

import os
from collections.abc import Callable, Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path, PurePosixPath
from threading import BoundedSemaphore, Event, Lock
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_MINICPMO45_FRAME_POOL_LOCK = Lock()
_MINICPMO45_FRAME_POOLS: dict[tuple[int, bool], ThreadPoolExecutor] = {}
_MAX_EARLY_FRAME_BATCHES = 32
_MAX_VISION_CPU_WORKERS = 8


def vision_cpu_budget() -> int:
    """Bound both pools by process affinity and the visible Linux CPU quota."""
    available = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        with suppress(OSError):
            available = len(os.sched_getaffinity(0))
    workers = min(_MAX_VISION_CPU_WORKERS, available)
    with suppress(OSError, ValueError):
        groups = Path("/proc/self/cgroup").read_text(encoding="utf-8")
        mounts = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
        quota = _cgroup_cpu_budget(groups, mounts)
        if quota is not None:
            workers = min(workers, quota)
    return workers


def _unescape_mountinfo_path(path: str) -> str:
    return path.replace(r"\040", " ").replace(r"\011", "\t").replace(r"\012", "\n").replace(r"\134", "\\")


def _cgroup_cpu_budget(groups: str, mounts: str) -> int | None:
    memberships: dict[str, PurePosixPath] = {}
    for entry in groups.splitlines():
        _, controllers, membership = entry.split(":", 2)
        if not controllers or "cpu" in controllers.split(","):
            memberships["cgroup" if controllers else "cgroup2"] = PurePosixPath(membership)

    direct_mounts: dict[str, list[tuple[Path, Path]]] = {}
    relative_mounts: dict[str, list[tuple[Path, Path]]] = {}
    for entry in mounts.splitlines():
        mount, _, fs = entry.partition(" - ")
        kind, _, options = fs.split(maxsplit=2)
        if kind not in memberships or (kind == "cgroup" and "cpu" not in options.split(",")):
            continue
        mount_root, mount_point = mount.split()[3:5]
        root = PurePosixPath(_unescape_mountinfo_path(mount_root))
        group_path = memberships[kind]
        if not group_path.is_absolute() or ".." in group_path.parts:
            continue
        direct = group_path.is_relative_to(root)
        relative = group_path.relative_to(root if direct else "/")
        directory = Path(_unescape_mountinfo_path(mount_point))
        group = directory.joinpath(*relative.parts)
        if group.is_dir():
            resolved = direct_mounts if direct else relative_mounts
            resolved.setdefault(kind, []).append((directory, group))

    limits = []
    for kind in memberships:
        resolved_mounts = direct_mounts.get(kind, [])
        if not resolved_mounts and len(relative_mounts.get(kind, [])) == 1:
            resolved_mounts = relative_mounts[kind]
        for directory, group in resolved_mounts:
            limits.extend(_cgroup_mount_cpu_limits(kind, directory, group))
    return min(limits, default=None)


def _cgroup_mount_cpu_limits(kind: str, directory: Path, group: Path) -> Generator[int, None, None]:
    for path in (group, *group.parents):
        if not path.is_relative_to(directory):
            break
        with suppress(OSError, ValueError):
            if kind == "cgroup2":
                quota, period = (path / "cpu.max").read_text(encoding="utf-8").split()
                if quota == "max":
                    continue
            else:
                quota = (path / "cpu.cfs_quota_us").read_text(encoding="utf-8")
                period = (path / "cpu.cfs_period_us").read_text(encoding="utf-8")
            quota_us, period_us = int(quota), int(period)
            if quota_us > 0 and period_us > 0:
                yield max(1, quota_us // period_us)


def frame_preprocess_pool(max_workers: int | None, *, prefetch: bool = False) -> ThreadPoolExecutor | None:
    """Keep incoming prefetch work separate from scheduled frame preparation."""
    available = os.cpu_count() or 1
    workers = min(4 if max_workers is None else max_workers, available)
    if workers <= 1:
        return None
    key = workers, prefetch
    with _MINICPMO45_FRAME_POOL_LOCK:
        pool = _MINICPMO45_FRAME_POOLS.get(key)
        if pool is None:
            name = "minicpmo45-prefetch" if prefetch else "minicpmo45-frames"
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)
            _MINICPMO45_FRAME_POOLS[key] = pool
    return pool


FrameKey = tuple[str, int | None, int]


def _prepare_if_needed(
    prepare: Callable[[tuple[object, ...]], list[Any] | None], frames: tuple[object, ...], discarded: Event
) -> list[Any] | None:
    if discarded.is_set():
        return None
    try:
        return prepare(frames)
    except Exception:  # noqa: BLE001
        logger.debug("MiniCPM-o early CPU frame preprocessing failed", exc_info=True)
        return None


class FramePrefetch:
    """Own queued CPU work until the matching append consumes it or its session closes."""

    def __init__(self, workers: int) -> None:
        self.workers = workers
        self._lock = Lock()
        self._slots = BoundedSemaphore(_MAX_EARLY_FRAME_BATCHES)
        self._pending: dict[FrameKey, tuple[tuple[object, ...], Future[list[Any] | None], Event]] = {}

    def submit(
        self, key: FrameKey, frames: tuple[object, ...], prepare: Callable[[tuple[object, ...]], list[Any] | None]
    ) -> None:
        pool = frame_preprocess_pool(self.workers, prefetch=True)
        if pool is None:
            return
        with self._lock:
            if self.workers == 0 or key in self._pending:
                return
            if len(self._pending) >= _MAX_EARLY_FRAME_BATCHES:
                completed = next((old for old, (_, work, _) in self._pending.items() if work.done()), None)
                if completed is None:
                    return
                del self._pending[completed]
            if not self._slots.acquire(blocking=False):
                return
            discarded = Event()
            try:
                future = pool.submit(_prepare_if_needed, prepare, frames, discarded)
            except (OSError, RuntimeError):
                discarded.set()
                self._slots.release()
                self.workers = 0
                logger.warning_once("MiniCPM-o early frame prefetch disabled after worker startup failure")
                return
            self._pending[key] = (frames, future, discarded)
        future.add_done_callback(lambda _: self._slots.release())

    def take(self, key: FrameKey | None, frames: tuple[object, ...]) -> Future[list[Any] | None] | None:
        if key is None:
            return None
        with self._lock:
            pending = self._pending.get(key)
            if pending is None or pending[0] != frames:
                return None
            _, future, discarded = self._pending.pop(key)
        if not future.done():
            discarded.set()
            return None
        if future.cancelled():
            return None
        logger.info_once("MiniCPM-o early CPU frame preprocessing used")
        return future

    def discard_session(self, session_id: str) -> None:
        with self._lock:
            for key in [key for key in self._pending if key[0] == session_id]:
                _, _, discarded = self._pending.pop(key)
                discarded.set()
