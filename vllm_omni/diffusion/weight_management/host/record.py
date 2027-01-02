# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Picklable local identities and conservative cgroup capacity observations."""

from __future__ import annotations

import logging
import mmap
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .sysapi import SysApi

logger = logging.getLogger(__name__)
_CGROUP_V1_UNLIMITED = (1 << 63) - mmap.PAGESIZE


@dataclass(frozen=True)
class LocalKey:
    """Kernel identities required to share host bytes safely on one machine."""

    boot_id: str
    net_ns: tuple[int, int]
    pid_ns: tuple[int, int]
    memory_cgroup: tuple[int, int]
    euid: int

    def canonical(self) -> list[str | list[int] | int]:
        """Return the ordered JSON-compatible input to sharing fingerprints."""
        return [self.boot_id, list(self.net_ns), list(self.pid_ns), list(self.memory_cgroup), self.euid]


@dataclass(frozen=True)
class LocalRecord:
    """One fresh, resource-free sample for topology and host admission."""

    rank: int
    pid: int
    hostname: str
    machine: str
    local_key: LocalKey | None
    unreadable: tuple[str, ...]
    available_bytes: int | None
    memory_source: str


@dataclass(frozen=True)
class _MemoryCgroup:
    """Resolved controller version and current directory within its visible mount."""

    version: int
    directory: Path
    mountpoint: Path


def _unescape(path: str) -> str:
    """Decode mountinfo octal escapes in path, preserving other characters."""
    result = []
    i = 0
    while i < len(path):
        if path[i] == "\\" and len(path[i + 1 : i + 4]) == 3 and all(c in "01234567" for c in path[i + 1 : i + 4]):
            result.append(chr(int(path[i + 1 : i + 4], 8)))
            i += 4
        else:
            result.append(path[i])
            i += 1
    return "".join(result)


def _absolute(path: str) -> PurePosixPath:
    """Return an absolute POSIX path; reject relative paths and parent traversal with ValueError."""
    parsed = PurePosixPath(path)
    if not parsed.is_absolute() or ".." in parsed.parts:
        raise ValueError(f"invalid absolute cgroup path: {path!r}")
    return parsed


def _memory_cgroups(api: SysApi) -> list[_MemoryCgroup]:
    """Find all visible mounts of the process's memory group, preferring v1.

    Raise OSError for unreadable proc files or ValueError for invalid or invisible groups.
    """
    entries: list[tuple[int, str]] = []
    for line in api.read_text(api.proc_root / "self/cgroup").splitlines():
        hierarchy, controllers, path = line.split(":", 2)
        if "memory" in controllers.split(","):
            entries.insert(0, (1, path))
        elif hierarchy == "0" and not controllers:
            entries.append((2, path))
    if not entries:
        raise ValueError("no memory cgroup entry")
    version, process_path = entries[0]
    process = _absolute(process_path)
    groups = []
    for line in api.read_text(api.proc_root / "self/mountinfo").splitlines():
        left, separator, right = line.partition(" - ")
        fields, mount = left.split(), right.split()
        if not separator or len(fields) < 6 or len(mount) < 3:
            raise ValueError("malformed mountinfo entry")
        if (version == 2 and mount[0] != "cgroup2") or (
            version == 1 and (mount[0] != "cgroup" or "memory" not in mount[2].split(","))
        ):
            continue
        try:
            root = _absolute(_unescape(fields[3]))
        except ValueError:
            continue
        mountpoint = Path(_absolute(_unescape(fields[4])))
        if process.is_relative_to(root):
            groups.append(_MemoryCgroup(version, mountpoint / process.relative_to(root), mountpoint))
    if not groups:
        raise ValueError(f"memory cgroup {process} has no visible mount")
    return groups


def _nonnegative(value: str) -> int:
    """Parse a counter or raise ValueError if it is not a nonnegative integer."""
    parsed = int(value)
    if parsed < 0:
        raise ValueError(f"negative memory counter: {value!r}")
    return parsed


def _meminfo(api: SysApi, unreadable: list[str]) -> dict[str, int]:
    """Read MemTotal and MemAvailable as bytes, appending read or parse failures to unreadable."""
    values: dict[str, int] = {}
    path = api.proc_root / "meminfo"
    try:
        text = api.read_text(path)
    except (OSError, ValueError) as error:
        unreadable.append(f"meminfo {path}: {error}")
        return values
    for line in text.splitlines():
        key, _, raw = line.partition(":")
        if key not in ("MemTotal", "MemAvailable"):
            continue
        try:
            number, unit = raw.split()
            if unit != "kB":
                raise ValueError(f"unexpected unit {unit!r}")
            values[key] = _nonnegative(number) * 1024
        except ValueError as error:
            unreadable.append(f"meminfo {path} {key}: {error}")
    return values


def _capacity(api: SysApi, groups: list[_MemoryCgroup], unreadable: list[str]) -> tuple[int | None, str]:
    """Return fresh available bytes and source, recording failures in unreadable.

    Take the ancestor minimum across visible mounts, then fall back to MemAvailable.
    Return None for bytes when neither source is readable.
    """
    meminfo = _meminfo(api, unreadable)
    best: int | None = None
    source = "unavailable"
    for cgroup in groups:
        directory = cgroup.directory
        while True:
            path = directory / ("memory.max" if cgroup.version == 2 else "memory.limit_in_bytes")
            try:
                raw_limit = api.read_text(path).strip()
                limit = None if cgroup.version == 2 and raw_limit == "max" else _nonnegative(raw_limit)
                if cgroup.version == 1 and limit == _CGROUP_V1_UNLIMITED:
                    limit = None
                if limit is not None and ("MemTotal" not in meminfo or limit < meminfo["MemTotal"]):
                    path = directory / ("memory.current" if cgroup.version == 2 else "memory.usage_in_bytes")
                    usage = _nonnegative(api.read_text(path).strip())
                    path = directory / "memory.stat"
                    counters = {}
                    names = (
                        ("inactive_file", "active_file")
                        if cgroup.version == 2
                        else ("total_inactive_file", "total_active_file")
                    )
                    for line in api.read_text(path).splitlines():
                        fields = line.split()
                        if fields and fields[0] in names:
                            if len(fields) != 2:
                                raise ValueError(f"malformed counter: {line!r}")
                            counters[fields[0]] = _nonnegative(fields[1])
                    available = max(0, limit - usage + sum(counters.values()))
                    if best is None or available < best:
                        best, source = available, f"cgroup-v{cgroup.version}:{directory}"
            except (OSError, ValueError) as error:
                unreadable.append(f"capacity {path}: {error}")
            if directory == cgroup.mountpoint:
                break
            directory = directory.parent
    if best is not None:
        return best, source
    if "MemAvailable" in meminfo:
        return meminfo["MemAvailable"], "meminfo"
    unreadable.append("capacity: no readable finite cgroup limit or MemAvailable")
    return None, "unavailable"


def read_local_record(rank: int, api: SysApi) -> LocalRecord:
    """Reread identity, sealing capability, and available memory without retaining resources."""
    unreadable: list[str] = []
    boot_id = None
    path = api.proc_root / "sys/kernel/random/boot_id"
    try:
        boot_id = api.read_text(path).strip()
        if not boot_id:
            raise ValueError("empty boot ID")
    except (OSError, ValueError) as error:
        unreadable.append(f"boot_id {path}: {error}")
    identities = {}
    for name, suffix in (("net_ns", "net"), ("pid_ns", "pid")):
        path = api.proc_root / "self/ns" / suffix
        try:
            identities[name] = api.identity(path)
        except OSError as error:
            unreadable.append(f"{name} {path}: {error}")
    groups: list[_MemoryCgroup] = []
    try:
        groups = _memory_cgroups(api)
        group_ids = {api.identity(group.directory) for group in groups}
        if len(group_ids) != 1:
            raise ValueError("inconsistent memory cgroup identities across mounts")
        identities["memory_cgroup"] = group_ids.pop()
    except (OSError, ValueError) as error:
        unreadable.append(f"memory_cgroup: {error}")
    capable = False
    try:
        api.probe_memfd()
        capable = True
    except (OSError, AttributeError, ImportError, NotImplementedError) as error:
        unreadable.append(f"memfd sealing: {error}")
    key = None
    if boot_id and len(identities) == 3 and capable:
        key = LocalKey(boot_id, identities["net_ns"], identities["pid_ns"], identities["memory_cgroup"], api.euid())
    if key is None:
        logger.warning("Host weight sharing disabled: %s", "; ".join(unreadable))
    available, source = _capacity(api, groups, unreadable)
    hostname = api.hostname()
    return LocalRecord(
        rank, api.pid(), hostname, boot_id or "host:" + hostname, key, tuple(unreadable), available, source
    )
