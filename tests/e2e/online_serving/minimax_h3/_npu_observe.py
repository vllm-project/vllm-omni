# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import os
import platform
import re
import resource
import shutil
import subprocess
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import psutil

ENV_KEYS = (
    "BUILDKITE_COMMIT",
    "BUILDKITE_JOB_ID",
    "HCCL_NPU_SOCKET_PORT_RANGE",
    "HCCL_CONNECT_TIMEOUT",
    "HCCL_INTRA_ROCE_ENABLE",
    "HCCL_OP_EXPANSION_MODE",
    "HCCL_SOCKET_IFNAME",
    "ASCEND_RT_VISIBLE_DEVICES",
    "PYTORCH_NPU_ALLOC_CONF",
    "MINDIE_SD_FA_TYPE",
    "VLLM_OMNI_DLO_DP_WAVE_TIMEOUT",
)
GROUP_KEYS = (
    "memory.current memory.max memory.high memory.peak memory.events memory.events.local "
    "memory.pressure cpuset.mems.effective memory.usage_in_bytes memory.max_usage_in_bytes "
    "memory.limit_in_bytes memory.failcnt"
).split()


def _read(path):
    try:
        return Path(path).read_text(errors="replace").strip()
    except OSError:
        return ""


def _fields(path, keys):
    fields = {}
    for line in _read(path).splitlines():
        key, _, value = line.partition(":")
        if key in keys:
            fields[key] = value.strip()
    return fields


def _iter_memory_cgroup_paths():
    mounts = _read("/proc/self/mountinfo").splitlines()
    for entry in _read("/proc/self/cgroup").splitlines():
        _, controllers, current = entry.split(":", 2)
        if controllers and "memory" not in controllers.split(","):
            continue
        for line in mounts:
            before, after = line.split(" - ", 1)
            fs, _, flags = after.split()[:3]
            if controllers:
                if fs != "cgroup" or "memory" not in flags.split(","):
                    continue
            elif fs != "cgroup2":
                continue
            root, mount = map(Path, before.split()[3:5])
            path = Path(current)
            if ".." in path.parts:
                continue
            leaf = mount / (path.relative_to(root) if path.is_relative_to(root) else current.lstrip("/"))
            while leaf.is_relative_to(mount):
                yield leaf
                if leaf == mount:
                    break
                leaf = leaf.parent


def _command(*args):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL, timeout=5, text=True, errors="replace").strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _topology_files():
    # Only report open results. RootInfo can contain node-specific addresses.
    results = {}
    for name in (
        "/etc/hccl_rootinfo.json",
        "/etc/hccl_rootInfo.json",
        "/var/run/ascend-topologyd/virtualTopology.xml",
        "/etc/ascend_install.info",
    ):
        try:
            with Path(name).open("rb") as stream:
                results[name] = "readable" if stream.read(1) else "empty"
        except OSError as exc:
            results[name] = f"errno={exc.errno}"
    return results


def _environment():
    packages: dict[str, str | None] = {}
    for name in ("torch", "torch-npu", "vllm", "vllm-ascend", "vllm-omni", "mindiesd"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    smi = _command("npu-smi", "info")
    version = re.search(r"npu-smi\s+([\d.]+[\w.-]*)", smi)
    driver = re.search(r"(?im)^version\s*=\s*([\w.-]+)", _read("/usr/local/Ascend/driver/version.info"))
    toolkit = Path("/usr/local/Ascend/ascend-toolkit/latest")
    return {
        "topology_files": _topology_files(),
        "page_bytes": resource.getpagesize(),
        "arch": platform.machine(),
        "kernel": platform.release(),
        "git": _command("git", "rev-parse", "HEAD"),
        "packages": packages,
        "driver": driver[1] if driver else None,
        "cann": toolkit.resolve().name if toolkit.exists() else None,
        "npu_smi": version[1] if version else None,
        "topology": [
            line for line in _command("npu-smi", "info", "-t", "topo").splitlines() if re.match(r"^\s*NPU\s*\d+", line)
        ],
        "sku": re.findall(r"(?m)^\|\s*\d+\s*\|?\s*((?:Ascend)?9\d\d[\w-]*)\s*\|", smi),
        "env": {key: os.getenv(key) for key in ENV_KEYS},
        "memlock_bytes": resource.getrlimit(resource.RLIMIT_MEMLOCK),
    }


def _workers():
    workers: dict[int, dict[str, str | None]] = {}
    try:
        parent = psutil.Process()
        processes = [parent, *parent.children(recursive=True)]
    except (OSError, psutil.Error):
        return workers
    for process in processes:
        proc = Path("/proc") / str(process.pid)
        status = _fields(proc / "status", {"VmRSS", "VmLck", "VmPin", "Mems_allowed_list", "Cpus_allowed_list"})
        if status:
            limits = _read(proc / "limits").splitlines()
            status["memlock"] = next((line for line in limits if line.startswith("Max locked memory")), None)
            workers[process.pid] = status
    return workers


@contextmanager
def observe(path: Path, **profile):
    groups = list(_iter_memory_cgroup_paths())
    stop = threading.Event()

    def sample(phase, **extra):
        try:
            shm = shutil.disk_usage("/dev/shm")._asdict()
        except OSError:
            shm = None
        row = {
            "shm_bytes": shm,
            "utc": datetime.now(timezone.utc).isoformat(),
            "phase": phase,
            **profile,
            **extra,
            "groups": [{key: value for key in GROUP_KEYS if (value := _read(group / key))} for group in groups],
            "buddy": _read("/proc/buddyinfo").splitlines(),
            "compaction": [
                line for line in _read("/proc/vmstat").splitlines() if line.startswith(("compact_", "thp_fault_"))
            ],
            "host": _fields("/proc/meminfo", {"MemFree", "MemTotal", "MemAvailable", "Mlocked", "Unevictable"}),
            "numa": {
                p.parent.name: [line for line in _read(p).splitlines() if "MemFree" in line or "HugePages_" in line]
                for p in Path("/sys/devices/system/node").glob("node*/meminfo")
            },
            "workers": _workers(),
        }
        print(json.dumps(row), file=output, flush=True)

    def monitor():
        while not stop.wait(1):
            sample("during")

    with path.open("w", encoding="utf-8") as output:
        sample("before", **_environment())
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=5)
            sample("after")
