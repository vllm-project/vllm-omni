# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Startup events and process-local memory accounting, independent of Torch."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from typing import Protocol

HOST_KINDS = ("private", "shared", "shard", "checkpoint")
DEVICE_SLOTS = ("ring_rank_local", "ring_allgather", "shard", "overlay")
_context = (0, 0, 1)
_started = time.monotonic()
_pid = os.getpid()
_lock = Lock()
_host: dict[int, tuple[str, int]] = {}
_registered = _staging = 0
_slots: dict[str, int] = {}


def _reset_after_fork() -> None:
    """Reset locks and allocation credits inherited by a forked child."""
    global _pid, _lock, _host, _registered, _staging, _slots
    _pid = os.getpid()
    bind_context(0, 0, 1)
    _lock = Lock()
    _host = {}
    _registered = _staging = 0
    _slots = {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


class HostMappingIdentity(Protocol):
    """Address identity used to remove a tracked host mapping."""

    @property
    def address(self) -> int:
        """Return the mapping's starting virtual address."""
        ...


class HostMappingRecord(HostMappingIdentity, Protocol):
    """Host mapping extent and backing kind used for memory reporting."""

    @property
    def length(self) -> int:
        """Return the mapped extent in bytes."""
        ...

    @property
    def kind(self) -> str:
        """Return the backing kind used to group host-memory credits."""
        ...


def bind_context(stage_id: int, rank: int, world_size: int, *, restart: bool = True) -> None:
    """Bind the worker coordinates, preserving an existing runner timer on request."""
    global _context, _started
    if not restart and _context == (stage_id, rank, world_size):
        return
    _context = stage_id, rank, world_size
    _started = time.monotonic()


def _value(value: object) -> str:
    """Serialize a field as one unambiguous token in a structured event."""
    if isinstance(value, (tuple, list)):
        value = ",".join(str(item) for item in value)
    if isinstance(value, str):
        if (
            not value
            or any(char.isspace() or char in ("=", "\\", '"', "'") for char in value)
            or any(ord(c) < 32 for c in value)
        ):
            return json.dumps(value, ensure_ascii=True)
        return value
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True)


def format_event(event: str, **fields: object) -> str:
    """Render one escaped startup record with deterministic field order."""
    stage, rank, size = _context
    prefix = f"[weight-management][stage {stage}][rank {rank}/{size}][startup] {_value(event)}"
    return prefix + "".join(f" {key}={_value(value)}" for key, value in fields.items())


def log_event(logger: logging.Logger, event: str, *, level: int = logging.INFO, **fields: object) -> None:
    """Emit one weight management event through the shared structured formatter."""
    logger.log(level, "%s", format_event(event, **fields))


def record_host_mapping(mapping: HostMappingRecord) -> None:
    """Record metadata only; tensor aliases of one address count once."""
    if mapping.kind not in HOST_KINDS or mapping.length < 0:
        raise ValueError("invalid host mapping kind or length")
    with _lock:
        _host[mapping.address] = (mapping.kind, mapping.length)


def forget_host_mapping(mapping: HostMappingIdentity) -> None:
    """Remove the mapping's credit when its address is no longer owned."""
    with _lock:
        _host.pop(mapping.address, None)


def record_device_resources(*, registered: int = 0, staging: int = 0, slots: Mapping[str, int] | None = None) -> None:
    """Replace committed fixed resources, or clear them after runtime close."""
    global _registered, _staging, _slots
    slots = {} if slots is None else dict(slots)
    if registered < 0 or staging < 0 or any(k not in DEVICE_SLOTS or v < 0 for k, v in slots.items()):
        raise ValueError("invalid device resource counters")
    with _lock:
        _registered, _staging, _slots = registered, staging, slots


@dataclass(frozen=True)
class WeightMemoryReport:
    """Per-rank memory observations and weight-storage credits."""

    rank: int
    boot_id: str
    machine: str
    pss_bytes: int | None
    host_bytes: Mapping[str, int]
    registered_bytes: int
    staging_bytes: int
    device_slot_bytes: Mapping[str, int]

    def to_dict(self) -> dict[str, object]:
        """Return the report's fields for RPC transport and aggregation."""
        return asdict(self)


def memory_report(*, proc_root: Path = Path("/proc")) -> WeightMemoryReport:
    """Snapshot accounting and read smaps_rollup once, without runtime operations."""
    pss = None
    try:
        for line in (proc_root / "self/smaps_rollup").read_text().splitlines():
            fields = line.split()
            if fields and fields[0] == "Pss:" and len(fields) == 3 and fields[2] == "kB":
                pss = int(fields[1]) * 1024
                break
    except (OSError, ValueError):
        pass
    machine = socket.gethostname()
    try:
        boot_id = (proc_root / "sys/kernel/random/boot_id").read_text().strip() or "host:" + machine
    except OSError:
        boot_id = "host:" + machine
    with _lock:
        host = dict.fromkeys(HOST_KINDS, 0)
        if os.getpid() == _pid:
            for kind, length in _host.values():
                host[kind] += length
        return WeightMemoryReport(
            _context[1],
            boot_id,
            machine,
            pss,
            host,
            _registered,
            _staging,
            {slot: _slots.get(slot, 0) for slot in DEVICE_SLOTS},
        )


def log_startup_summary(handle: object) -> None:
    """Log the committed accounting before the runner enters service."""
    report = memory_report()
    log_event(
        logging.getLogger("vllm_omni.diffusion.weight_management.startup"),
        "startup_summary",
        host_private_bytes=report.host_bytes["private"],
        host_shared_bytes=report.host_bytes["shared"],
        host_shard_bytes=report.host_bytes["shard"],
        host_checkpoint_mapped_bytes=report.host_bytes["checkpoint"],
        registered_bytes=report.registered_bytes,
        staging_bytes=report.staging_bytes,
        device_slot_bytes=sum(report.device_slot_bytes.values()),
        startup_s=time.monotonic() - _started,
    )


_MemoryRPC = Callable[[], Sequence[WeightMemoryReport | None | list[WeightMemoryReport | None]]]


def _rank_reports(
    rpc: _MemoryRPC,
) -> Sequence[WeightMemoryReport | None]:
    """Unwrap the single multiprocess reply or accept individual rank replies."""
    replies = rpc()
    return [report for reply in replies for report in (reply if isinstance(reply, list) else (reply,))]


class MemoryReportCollector:
    """Throttle worker RPCs and publish only changed snapshots."""

    def __init__(self) -> None:
        """Start with no cached report or pending collection."""
        self._next_collection = float("-inf")
        self._previous: list[dict[str, object]] | None = None
        self._warned = False
        self._collecting = False

    @property
    def due(self) -> bool:
        """Return whether another RPC may start after the collection cooldown."""
        return not self._collecting and time.monotonic() >= self._next_collection

    async def collect(
        self,
        rpc: _MemoryRPC,
        executor: Executor | None,
        logger: logging.Logger,
    ) -> list[dict[str, object]] | None:
        """Return changed reports at most every 30s; drain in-flight RPCs on cancellation."""
        import asyncio

        now = time.monotonic()
        if self._collecting or now < self._next_collection:
            return None
        self._collecting = True
        self._next_collection = now + 30
        try:
            future = asyncio.get_running_loop().run_in_executor(executor, _rank_reports, rpc)
            try:
                reports = await asyncio.shield(future)
            except asyncio.CancelledError:
                with contextlib.suppress(BaseException):
                    await asyncio.shield(future)
                raise
            current = [report.to_dict() for report in reports if report is not None]
            if current == self._previous:
                return None
            self._previous = current
            return current
        except Exception:
            if not self._warned:
                logger.warning("Weight memory collection failed; service continues", exc_info=True)
                self._warned = True
            return None
        finally:
            self._collecting = False
