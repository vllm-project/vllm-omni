# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Local hardware discovery for consumer-device deployments.

The probe answers one question: how much device memory does this machine
actually expose? It deliberately avoids importing torch, because the CLI needs
an answer before any model stack is loaded, and it never raises: a probe that
fails should cost one line of output, not the command.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass

from vllm.logger import init_logger

logger = init_logger(__name__)

MIB_PER_GIB = 1024
_PROBE_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class Device:
    """One accelerator or CPU visible to this process."""

    kind: str
    """``cuda``, ``rocm``, ``mps``, ``npu``, ``xpu``, or ``cpu``."""

    name: str
    total_mib: int | None
    """Memory the device exposes, in MiB; ``None`` when it cannot be read."""

    unified_memory: bool = False
    """Apple Silicon shares one memory pool between CPU and GPU."""

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "name": self.name,
            "total_mib": self.total_mib,
            "unified_memory": self.unified_memory,
        }

    @property
    def label(self) -> str:
        if self.total_mib is None:
            return f"{self.name} ({self.kind}, memory unknown)"
        memory = f"{self.total_mib / MIB_PER_GIB:.1f} GiB"
        if self.kind == "cpu":
            return f"{self.name} ({self.kind}, {memory} system memory)"
        pool = "unified" if self.unified_memory else "dedicated"
        return f"{self.name} ({self.kind}, {memory} {pool})"


def _run(*command: str) -> str | None:
    if shutil.which(command[0]) is None:
        return None
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            check=False,
            text=True,
            timeout=_PROBE_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("%s failed: %s", " ".join(command), exc)
        return None
    if completed.returncode != 0:
        logger.debug("%s exited %s", " ".join(command), completed.returncode)
        return None
    return completed.stdout


def _parse_mib(value: str) -> int | None:
    try:
        return int(float(value.strip()))
    except (TypeError, ValueError):
        return None


def _visible_gpu_tokens() -> list[str] | None:
    """GPUs CUDA offers this process, or ``None`` when nothing is hidden.

    A serving process honours ``CUDA_VISIBLE_DEVICES`` (and the container
    runtime's ``NVIDIA_VISIBLE_DEVICES``), so a card hidden from it cannot be
    used for serving and must not be recommended. CUDA treats an empty value
    and ``-1`` as "no devices".

    Numeric entries are matched against ``nvidia-smi``'s index order. On a
    heterogeneous multi-GPU host, CUDA's default ``FASTEST_FIRST`` order can
    differ from that PCI order; use GPU UUIDs (or set
    ``CUDA_DEVICE_ORDER=PCI_BUS_ID``) there so the reported card matches the
    one the server uses.
    """
    for variable in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        raw = os.environ.get(variable)
        if raw is None:
            continue
        raw = raw.strip()
        if raw.lower() in ("all", ""):
            return None if raw.lower() == "all" else []
        if raw in ("-1",) or raw.lower() in ("none", "void"):
            return []
        return [token.strip() for token in raw.split(",") if token.strip()]
    return None


def _is_visible(index: int, uuid: str, tokens: list[str]) -> bool:
    if str(index) in tokens or (uuid and uuid in tokens):
        return True
    # Entries may be abbreviated UUIDs, so compare the shorter prefix.
    return any(
        token.startswith("GPU-") and (uuid.startswith(token) or token.startswith(uuid)) for token in tokens if uuid
    )


def _from_nvidia_smi() -> list[Device]:
    """Read NVIDIA GPUs without importing torch; also covers `nvidia-smi` on WSL2."""
    output = _run("nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits")
    tokens = _visible_gpu_tokens()
    devices: list[Device] = []
    for position, line in enumerate((output or "").splitlines()):
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 2:
            continue
        if len(fields) >= 4:
            index, uuid, memory = fields[0], fields[1], fields[-1]
            name = ", ".join(fields[2:-1])
        else:  # tolerate the older name,memory form
            index, uuid, memory = "", "", fields[-1]
            name = ", ".join(fields[:-1])
        if not name:
            continue
        visible_index = int(index) if index.isdigit() else position
        if tokens is not None and not _is_visible(visible_index, uuid, tokens):
            logger.debug("skipping GPU %s (%s): not visible to this process", visible_index, name)
            continue
        devices.append(Device(kind="cuda", name=name, total_mib=_parse_mib(memory)))
    return devices


def _apple_memory_mib() -> int | None:
    """Total unified memory on Apple Silicon, reported in bytes by sysctl."""
    output = _run("sysctl", "-n", "hw.memsize")
    if not output:
        return None
    try:
        return int(output.strip()) // (1024 * 1024)
    except ValueError:
        return None


def _from_torch() -> list[Device]:
    """Fall back to torch for ROCm, XPU, NPU, and MPS, which have no common CLI."""
    try:
        import torch
    except Exception as exc:  # torch is optional for the probe
        logger.debug("torch unavailable: %s", exc)
        return []

    if torch.cuda.is_available():
        kind = "rocm" if getattr(torch.version, "hip", None) else "cuda"
        count = (
            torch.accelerator.device_count()
            if hasattr(torch, "accelerator")
            else torch.cuda.device_count()  # noqa: TID251 - fallback for PyTorch < 2.7
        )
        devices = []
        for index in range(count):
            properties = torch.cuda.get_device_properties(index)
            devices.append(Device(kind=kind, name=properties.name, total_mib=properties.total_memory // (1024 * 1024)))
        return devices

    for kind, probe in (
        ("npu", lambda: hasattr(torch, "npu") and torch.npu.is_available() and torch.npu.device_count()),
        ("xpu", lambda: hasattr(torch, "xpu") and torch.xpu.is_available() and torch.xpu.device_count()),
    ):
        try:
            count = int(probe() or 0)
        except Exception as exc:
            logger.debug("%s probe failed: %s", kind, exc)
            continue
        if count:
            return [Device(kind=kind, name=f"{kind}{index}", total_mib=None) for index in range(count)]

    try:
        if torch.backends.mps.is_available():
            return [
                Device(
                    kind="mps",
                    name=f"{platform.machine()} Apple Silicon",
                    total_mib=_apple_memory_mib(),
                    unified_memory=True,
                )
            ]
    except Exception as exc:
        logger.debug("mps probe failed: %s", exc)
    return []


def _cpu_memory_mib() -> int | None:
    try:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) // (1024 * 1024)
    except (AttributeError, OSError, ValueError):
        return None


def detect_devices() -> list[Device]:
    """Every accelerator this machine exposes, or the CPU when there is none."""
    devices = _from_nvidia_smi() or _from_torch()
    if devices:
        return devices

    memory_mib = _apple_memory_mib() if platform.system() == "Darwin" else _cpu_memory_mib()
    cpu_name = platform.processor() or platform.machine() or "cpu"
    return [Device(kind="cpu", name=f"CPU ({cpu_name})", total_mib=memory_mib)]
