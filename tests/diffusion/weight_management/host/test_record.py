# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Linux host records use fresh identity and conservative hierarchical capacity."""

from __future__ import annotations

import dataclasses
import errno
import fcntl
import os
import sys
from multiprocessing.reduction import ForkingPickler
from pathlib import Path

import pytest

from tests.diffusion.weight_management.fakes import make_startup_context
from vllm_omni.diffusion.weight_management.errors import BackendUnavailableError
from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl, LocalKey, create_host_weight_manager
from vllm_omni.diffusion.weight_management.host.sysapi import SysApi

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def counters(directory, *, version=2, limit="1000", usage=900, active=50, inactive=100):
    directory.mkdir(parents=True, exist_ok=True)
    if version == 2:
        write(directory / "memory.max", str(limit))
        write(directory / "memory.current", str(usage))
        write(directory / "memory.stat", f"active_file {active}\ninactive_file {inactive}\nfile 900000\n")
    else:
        write(directory / "memory.limit_in_bytes", str(limit))
        write(directory / "memory.usage_in_bytes", str(usage))
        write(
            directory / "memory.stat",
            f"total_active_file {active}\ntotal_inactive_file {inactive}\n"
            "active_file 80000\ninactive_file 80000\ncache 900000\n",
        )


@pytest.fixture
def host(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    mount = tmp_path / "memory mount"
    leaf = mount / "job"
    write(proc / "sys/kernel/random/boot_id", "boot-a\n")
    write(proc / "self/ns/net", "")
    write(proc / "self/ns/pid", "")
    write(proc / "meminfo", "MemTotal: 10 kB\nMemAvailable: 4 kB\n")
    write(proc / "self/cgroup", "0::/tenant/job\n")
    escaped = str(mount).replace(" ", r"\040")
    write(proc / "self/mountinfo", f"30 20 0:30 /tenant {escaped} rw shared:3 - cgroup2 cgroup rw\n")
    counters(leaf)
    counters(mount, limit="max")
    api = SysApi(proc_root=proc)
    monkeypatch.setattr(api, "probe_memfd", lambda: None)
    return HostWeightManagerImpl(make_startup_context(rank=3, world_size=4), sysapi=api), api, proc, mount, leaf


def test_frozen_canonical_and_process_serialization(host):
    manager, _, _, _, leaf = host
    record = manager.local_record()
    key = record.local_key
    assert isinstance(key, LocalKey)
    assert key.memory_cgroup == (leaf.stat().st_dev, leaf.stat().st_ino)
    assert key.canonical() == [key.boot_id, list(key.net_ns), list(key.pid_ns), list(key.memory_cgroup), os.geteuid()]
    assert ForkingPickler.loads(ForkingPickler.dumps(record)) == record
    for value, field in ((record, "pid"), (key, "boot_id")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(value, field, "changed")


def test_v2_hierarchy_file_exclusion_and_fresh_reads(host, monkeypatch):
    manager, api, proc, mount, leaf = host
    calls = []
    monkeypatch.setattr(api, "probe_memfd", lambda: calls.append("probe"))
    counters(mount, limit="1200", usage=1100, active=20, inactive=30)
    first = manager.local_record()
    assert first.available_bytes == 150
    assert first.memory_source == f"cgroup-v2:{mount}"
    write(proc / "sys/kernel/random/boot_id", "boot-b")
    (proc / "self/ns/net").rename(proc / "self/ns/oldnet")
    write(proc / "self/ns/net", "replacement")
    counters(leaf, usage=995, active=0, inactive=0)
    second = manager.local_record()
    assert second.available_bytes == 5
    assert second.memory_source == f"cgroup-v2:{leaf}"
    assert second.local_key.boot_id == "boot-b"
    assert second.local_key.net_ns != first.local_key.net_ns
    assert calls == ["probe", "probe"]


@pytest.mark.parametrize("limit,expected", [("max", 4096), ("10240", 4096), ("10241", 4096), ("100", 0)])
def test_v2_unlimited_and_clamping(host, limit, expected):
    manager, _, _, _, leaf = host
    counters(leaf, limit=limit, usage=900, active=0, inactive=0)
    record = manager.local_record()
    assert record.available_bytes == expected
    assert record.memory_source == ("meminfo" if expected else f"cgroup-v2:{leaf}")


def test_v1_hybrid_preference_and_total_descendant_counters(host):
    manager, _, proc, mount, _ = host
    v1 = mount.parent / "v1"
    counters(v1, version=1, limit=str(2**63 - os.sysconf("SC_PAGE_SIZE")))
    counters(v1 / "job", version=1, limit="1200", usage=1100, active=20, inactive=30)
    write(proc / "self/cgroup", "0::/tenant/job\n5:cpu,memory:/tenant/job\n")
    with (proc / "self/mountinfo").open("a") as stream:
        stream.write(f"31 20 0:31 /tenant {v1} rw - cgroup cgroup rw,memory\n")
    record = manager.local_record()
    assert record.available_bytes == 150
    assert record.memory_source == f"cgroup-v1:{v1 / 'job'}"
    assert record.local_key.memory_cgroup == (v1.stat().st_dev, (v1 / "job").stat().st_ino)
    counters(v1 / "job", version=1, limit=str(2**63 - os.sysconf("SC_PAGE_SIZE")))
    assert manager.local_record().available_bytes == 4096


def test_mount_root_equality_and_outside_path(host):
    manager, _, proc, mount, _ = host
    write(proc / "self/cgroup", "0::/tenant\n")
    assert manager.local_record().local_key.memory_cgroup == (mount.stat().st_dev, mount.stat().st_ino)
    write(proc / "self/cgroup", "0::/tenant2/job\n")
    record = manager.local_record()
    assert record.local_key is None
    assert record.available_bytes == 4096
    assert any("memory_cgroup" in reason and "visible" in reason for reason in record.unreadable)


@pytest.mark.parametrize("root", ["/..", "/../../../../../..", "relative", "/tenant2"])
def test_unusable_mount_root_does_not_hide_later_exact_cgroup(host, root):
    manager, _, proc, _, leaf = host
    mountinfo = proc / "self/mountinfo"
    valid = mountinfo.read_text()
    write(mountinfo, f"31 20 0:31 {root} /unusable rw - cgroup2 cgroup rw\n" + valid)
    record = manager.local_record()
    assert record.local_key is not None
    assert record.local_key.memory_cgroup == (leaf.stat().st_dev, leaf.stat().st_ino)
    assert record.available_bytes == 250
    assert record.memory_source == f"cgroup-v2:{leaf}"


def test_only_unsafe_mount_roots_disable_identity_with_reason(host):
    manager, _, proc, _, _ = host
    write(
        proc / "self/mountinfo",
        "31 20 0:31 /.. /unusable rw - cgroup2 cgroup rw\n"
        "32 20 0:31 /../../../../../.. /also-unusable rw - cgroup2 cgroup rw\n",
    )
    record = manager.local_record()
    assert record.local_key is None
    assert record.available_bytes == 4096
    assert record.memory_source == "meminfo"
    assert any("memory_cgroup" in reason and "visible" in reason for reason in record.unreadable)


def test_unsafe_process_path_is_rejected_despite_valid_mount(host):
    manager, _, proc, _, _ = host
    write(proc / "self/cgroup", "0::/tenant/../tenant/job\n")
    record = manager.local_record()
    assert record.local_key is None
    assert record.available_bytes == 4096
    assert any("invalid absolute cgroup path" in reason for reason in record.unreadable)


def test_equal_cgroup_paths_with_different_inodes_are_not_identity(host):
    manager, _, _, _, leaf = host
    first = manager.local_record().local_key
    leaf.rename(leaf.with_name("old-job"))
    counters(leaf)
    second = manager.local_record().local_key
    assert first.memory_cgroup != second.memory_cgroup
    assert first.canonical() != second.canonical()


@pytest.mark.parametrize(
    "path,reason", [("sys/kernel/random/boot_id", "boot_id"), ("self/ns/net", "net_ns"), ("self/ns/pid", "pid_ns")]
)
def test_missing_identity_degrades_with_reason_and_capacity(host, path, reason, caplog):
    manager, _, proc, _, _ = host
    (proc / path).unlink()
    record = manager.local_record()
    assert record.local_key is None
    assert record.available_bytes == 250
    assert any(reason in item for item in record.unreadable)
    assert "sharing" in caplog.text
    if reason == "boot_id":
        assert record.machine == "host:" + record.hostname


def test_empty_boot_and_cgroup_stat_failure(host, monkeypatch):
    manager, api, proc, _, leaf = host
    write(proc / "sys/kernel/random/boot_id", "\n")
    original = api.identity

    def identity(path):
        if path == leaf:
            raise PermissionError(errno.EACCES, "denied", str(path))
        return original(path)

    monkeypatch.setattr(api, "identity", identity)
    record = manager.local_record()
    assert record.local_key is None
    assert record.available_bytes == 250
    assert any("boot_id" in item for item in record.unreadable)
    assert any("memory_cgroup" in item and "denied" in item for item in record.unreadable)


def test_partial_and_all_capacity_failures(host):
    manager, _, proc, mount, leaf = host
    write(mount / "memory.max", "broken")
    record = manager.local_record()
    assert record.available_bytes == 250
    assert any("memory.max" in item for item in record.unreadable)
    write(leaf / "memory.current", "-3")
    record = manager.local_record()
    assert record.available_bytes == 4096
    assert record.local_key is not None
    assert any("memory.current" in reason and "negative" in reason for reason in record.unreadable)
    (proc / "meminfo").unlink()
    record = manager.local_record()
    assert record.available_bytes is None
    assert record.memory_source == "unavailable"
    assert any("capacity" in item for item in record.unreadable)


def test_missing_memtotal_and_reclaimable_counters(host):
    manager, _, proc, _, leaf = host
    write(proc / "meminfo", "MemAvailable: 4 kB\n")
    write(leaf / "memory.stat", "file 900000\n")
    assert manager.local_record().available_bytes == 100
    write(leaf / "memory.stat", "active_file broken\n")
    assert manager.local_record().available_bytes == 4096


@pytest.mark.parametrize("failure", [None, "create", "seal"])
def test_memfd_probe_closes_exactly_owned_descriptor(host, monkeypatch, failure):
    manager, api, _, _, _ = host
    monkeypatch.delattr(api, "probe_memfd")
    monkeypatch.setattr(fcntl, "F_ADD_SEALS", 1033, raising=False)
    monkeypatch.setattr(fcntl, "F_SEAL_SEAL", 1, raising=False)
    events: list[tuple[object, ...]] = []

    def create(name, flags):
        events.append(("create", name, flags))
        if failure == "create":
            raise PermissionError(errno.EPERM, "blocked create")
        return 123

    def seal(fd, operation, flags):
        events.append(("seal", fd, operation, flags))
        if failure == "seal":
            raise OSError(errno.EINVAL, "unsupported seal")

    monkeypatch.setattr(os, "memfd_create", create)
    monkeypatch.setattr(os, "set_inheritable", lambda fd, value: events.append(("inherit", fd, value)))
    monkeypatch.setattr(fcntl, "fcntl", seal)
    monkeypatch.setattr(os, "close", lambda fd: events.append(("close", fd)))
    record = manager.local_record()
    assert events[0] == ("create", "vllm-omni-hwm-probe", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    assert events.count(("close", 123)) == (0 if failure == "create" else 1)
    if failure != "create":
        assert events[1] == ("inherit", 123, False)
        assert events[2] == ("seal", 123, fcntl.F_ADD_SEALS, 0x000F)
    assert (record.local_key is None) == (failure is not None)
    if failure:
        assert any("memfd" in item for item in record.unreadable)


def test_factory_linux_only_before_os_access(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(BackendUnavailableError, match="legacy"):
        create_host_weight_manager(make_startup_context())
    monkeypatch.setattr(sys, "platform", "linux")
    assert isinstance(create_host_weight_manager(make_startup_context()), HostWeightManagerImpl)


def test_real_linux_memfd_probe_closes_descriptor(monkeypatch):
    closed: list[int] = []
    original_close = os.close

    def close(fd):
        original_close(fd)
        closed.append(fd)

    monkeypatch.setattr(os, "close", close)
    try:
        SysApi().probe_memfd()
    except (OSError, AttributeError) as error:
        pytest.skip(f"host blocks memfd sealing: {error}")
    assert len(closed) == 1
    with pytest.raises(OSError) as exc_info:
        os.fstat(closed[0])
    assert exc_info.value.errno == errno.EBADF


def test_identity_diagnostics_and_uid_pid_are_fresh(host, monkeypatch):
    manager, api, _, _, _ = host
    first = manager.local_record()
    monkeypatch.setattr(api, "hostname", lambda: "renamed-host")
    monkeypatch.setattr(api, "pid", lambda: 12345)
    monkeypatch.setattr(api, "euid", lambda: first.local_key.euid + 1)
    second = manager.local_record()
    assert second.rank == 3
    assert second.pid == 12345
    assert second.hostname == "renamed-host"
    assert second.machine == first.machine == "boot-a"
    assert second.local_key.euid == first.local_key.euid + 1


def test_memavailable_is_fallback_not_an_extra_cgroup_bound(host):
    manager, _, proc, _, _ = host
    write(proc / "meminfo", "MemTotal: 10 kB\nMemAvailable: 0 kB\n")
    assert manager.local_record().available_bytes == 250


def test_v1_parent_headroom_is_a_bound(host):
    manager, _, proc, mount, leaf = host
    write(proc / "self/cgroup", "2:memory:/tenant/job\n")
    escaped = str(mount).replace(" ", r"\040")
    write(proc / "self/mountinfo", f"30 20 0:30 /tenant {escaped} rw - cgroup memory rw,memory\n")
    counters(leaf, version=1)
    counters(mount, version=1, limit="1200", usage=1190, active=5, inactive=5)
    record = manager.local_record()
    assert record.available_bytes == 20
    assert record.memory_source == f"cgroup-v1:{mount}"


@pytest.mark.parametrize("root", ["/tenant space", "/tenant\\literal", "/tenant\ttab"])
def test_mount_root_escapes_and_visible_ancestor_boundary(host, root):
    manager, _, proc, mount, leaf = host
    escaped_root = root.replace("\\", r"\134").replace(" ", r"\040").replace("\t", r"\011")
    escaped_mount = str(mount).replace(" ", r"\040")
    write(proc / "self/cgroup", f"0::{root}/job\n")
    write(proc / "self/mountinfo", f"30 20 0:30 {escaped_root} {escaped_mount} rw - cgroup2 cgroup rw\n")
    counters(mount.parent, limit="1", usage=1, active=0, inactive=0)
    record = manager.local_record()
    assert record.local_key is not None
    assert record.available_bytes == 250
    assert record.memory_source == f"cgroup-v2:{leaf}"


@pytest.mark.parametrize(
    "path,text",
    [
        ("self/cgroup", ""),
        ("self/cgroup", "bad-line"),
        ("self/cgroup", "1:cpu:/tenant/job\n"),
        ("self/cgroup", "0::/tenant/../other/job\n"),
        ("self/mountinfo", "malformed"),
        ("self/mountinfo", ""),
    ],
)
def test_missing_or_malformed_cgroup_records_degrade(host, path, text):
    manager, _, proc, _, _ = host
    write(proc / path, text)
    record = manager.local_record()
    assert record.local_key is None
    assert record.available_bytes == 4096
    assert record.memory_source == "meminfo"
    assert any("memory_cgroup" in item for item in record.unreadable)


def test_unreadable_leaf_still_uses_parent_capacity(host):
    manager, _, _, mount, leaf = host
    (leaf / "memory.stat").unlink()
    counters(mount, limit="1200", usage=1100, active=20, inactive=30)
    record = manager.local_record()
    assert record.available_bytes == 150
    assert record.memory_source == f"cgroup-v2:{mount}"
    assert record.local_key is not None
    assert any("memory.stat" in reason for reason in record.unreadable)


def test_hybrid_does_not_fall_back_to_v2_when_v1_is_invisible(host):
    manager, _, proc, _, _ = host
    write(proc / "self/cgroup", "0::/tenant/job\n5:memory:/invisible/job\n")
    record = manager.local_record()
    assert record.local_key is None
    assert record.available_bytes == 4096


def test_factory_does_not_probe_or_read_linux_files(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("factory must not acquire resources or sample the host")

    monkeypatch.setattr(SysApi, "probe_memfd", forbidden)
    monkeypatch.setattr(SysApi, "read_text", forbidden)
    assert isinstance(create_host_weight_manager(make_startup_context()), HostWeightManagerImpl)


def test_missing_python_sealing_constants_use_real_kernel_probe(host, monkeypatch):
    manager, api, _, _, _ = host
    monkeypatch.delattr(api, "probe_memfd")
    try:
        api.probe_memfd()
    except (OSError, AttributeError) as error:
        pytest.skip(f"host blocks memfd sealing: {error}")
    monkeypatch.delattr(fcntl, "F_ADD_SEALS", raising=False)
    before = len(os.listdir("/proc/self/fd"))
    record = manager.local_record()
    assert len(os.listdir("/proc/self/fd")) == before
    assert record.local_key is not None


@pytest.mark.parametrize("meminfo", ["MemAvailable: broken kB\n", "MemAvailable: 4 MB\n", "MemAvailable: -1 kB\n"])
def test_malformed_fallback_is_unavailable_with_reason(host, meminfo):
    manager, _, proc, _, leaf = host
    counters(leaf, limit="max")
    write(proc / "meminfo", meminfo)
    record = manager.local_record()
    assert record.local_key is not None
    assert record.available_bytes is None
    assert record.memory_source == "unavailable"
    assert any("MemAvailable" in reason for reason in record.unreadable)


@pytest.mark.parametrize("meminfo,expected", [("MemAvailable: 4 kB\n", 4096), ("", None)])
def test_v1_unlimited_without_memtotal(host, meminfo, expected):
    manager, _, proc, mount, _ = host
    v1 = mount.parent / "v1"
    counters(v1, version=1, limit=str(2**63 - os.sysconf("SC_PAGE_SIZE")))
    write(proc / "self/cgroup", "5:memory:/tenant/job\n")
    write(proc / "self/mountinfo", f"31 20 0:31 /tenant/job {v1} rw - cgroup cgroup rw,memory\n")
    write(proc / "meminfo", meminfo)
    record = manager.local_record()
    assert record.available_bytes == expected
    assert record.memory_source == ("meminfo" if expected else "unavailable")


@pytest.mark.parametrize("leaf_first", [True, False])
def test_leaf_bind_mount_does_not_hide_an_ancestor_limit(host, leaf_first):
    manager, _, proc, mount, leaf = host
    counters(mount, limit="1000", usage=999, active=0, inactive=0)
    bind = mount.parent / "bound"
    bind.symlink_to(leaf, target_is_directory=True)
    info = proc / "self/mountinfo"
    wide = info.read_text()
    narrow = f"31 20 0:30 /tenant/job {bind} rw - cgroup2 cgroup rw\n"
    write(info, narrow + wide if leaf_first else wide + narrow)
    record = manager.local_record()
    assert record.available_bytes == 1
    assert record.memory_source == f"cgroup-v2:{mount}"
    assert record.local_key.memory_cgroup == (leaf.stat().st_dev, leaf.stat().st_ino)


def test_inconsistent_mount_identities_disable_sharing_but_keep_capacity(host):
    manager, _, proc, mount, _ = host
    other = mount.parent / "other"
    counters(other, limit="1000", usage=900, active=0, inactive=0)
    with (proc / "self/mountinfo").open("a") as stream:
        stream.write(f"31 20 0:31 /tenant/job {other} rw - cgroup2 cgroup rw\n")
    record = manager.local_record()
    assert record.local_key is None
    assert any("inconsistent memory cgroup identities" in reason for reason in record.unreadable)
    assert record.available_bytes == 100
    assert record.memory_source == f"cgroup-v2:{other}"
