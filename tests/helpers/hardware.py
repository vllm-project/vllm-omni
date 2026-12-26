# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Runtime device labels shared by accuracy and perf result files.

Kept out of ``tests.dfx.conftest`` so a client script can record hardware
without importing pytest or the DFX server fixtures.
"""

from __future__ import annotations

import re
import subprocess
from typing import Any

# Longer / more specific tokens must appear before shorter substrings
# (e.g. ``H200`` before ``H20``, ``910B4`` before ``910``).
_RUNTIME_DEVICE_ALIASES: tuple[str, ...] = (
    "H100",
    "H800",
    "H200",
    "H20",
    "B200",
    "GB200",
    "L40S",
    "L40",
    "L4",
    "A100",
    "A800",
    "A10G",
    "A10",
    "A30",
    "MI325",
    "MI300",
    "MI250",
    "B60",
    "S5000",
    "910B4",
    "910B",
    "910",
    "310P",
    "A2",
    "A3",
)
_RUNTIME_RESOURCE_LABEL: str | None = None


def _safe_filename_token(value: Any | None, *, default: str = "na") -> str:
    """Make a single path segment safe for result filenames on common filesystems."""
    if value is None:
        return default
    text = str(value).strip()
    for bad in ("/", "\\", ":", "*", "?", '"', "<", ">", "|"):
        text = text.replace(bad, "_")
    return text if text else default


def _normalize_runtime_device_label(raw: str) -> str:
    """Map a platform device name to a short filename-safe resource token."""
    if not raw or not str(raw).strip():
        return "na"
    upper = str(raw).upper()
    for token in _RUNTIME_DEVICE_ALIASES:
        if token.upper() in upper:
            return _safe_filename_token(token)
    compact = re.sub(r"[^a-zA-Z0-9]+", "", str(raw))
    for prefix in ("NVIDIA", "AMD", "ASCEND", "HUAWEI"):
        if compact.upper().startswith(prefix):
            compact = compact[len(prefix) :]
            break
    return _safe_filename_token(compact[:48]) if compact else "na"


def _read_torch_device_name(*, device_id: int = 0) -> str | None:
    """Device name when the Omni platform package cannot import vLLM."""
    try:
        import torch
    except ImportError:
        return None
    npu = getattr(torch, "npu", None)
    if npu is not None:
        try:
            if npu.is_available() and int(npu.device_count()) > device_id:
                raw = npu.get_device_name(device_id)
                if isinstance(raw, str) and raw.strip():
                    return raw.strip()
        except Exception:
            return None
    cuda = getattr(torch, "cuda", None)
    if cuda is not None:
        try:
            if cuda.is_available() and int(cuda.device_count()) > device_id:
                raw = cuda.get_device_name(device_id)
                if isinstance(raw, str) and raw.strip():
                    return raw.strip()
        except Exception:
            return None
    return None


def _npu_smi_stdout(command: list[str]) -> str | None:
    """Run one ``npu-smi`` query. The CPU comparison client has no ``torch.npu``."""
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    text = result.stdout.strip()
    return text or None


def _read_npu_smi_device_name(*, device_id: int = 0) -> str | None:
    """Chip name from ``npu-smi`` when the client interpreter cannot see the NPU."""
    board = _npu_smi_stdout(["npu-smi", "info", "-t", "board", "-i", str(device_id)])
    if board:
        match = re.search(r"Chip Name\s*:\s*(\S+)", board)
        if match:
            return match.group(1)
    info = _npu_smi_stdout(["npu-smi", "info"])
    if not info:
        return None
    # Name sits in the first cell of each NPU row: ``| 0  Ascend910 | OK |``.
    for npu_id, name in re.findall(r"^\|\s*(\d+)\s+([A-Za-z0-9][\w]*)\s+\|", info, re.MULTILINE):
        if int(npu_id) == device_id:
            return name
    return None


def _load_omni_platform() -> Any | None:
    try:
        from vllm_omni.platforms import current_omni_platform
    except ImportError:
        return None
    return current_omni_platform


def _read_platform_device_name(platform: Any, *, device_id: int) -> str | None:
    """Name from the Omni platform, or None when that platform has no such device.

    ``UnspecifiedOmniPlatform`` (the CPU comparison client) reports
    ``get_device_count() == 0``. Its inherited ``device_count()`` is
    ``torch.cpu.device_count()``, which is 1, and the base ``get_device_name``
    then raises ``NotImplementedError``. Count the platform's own devices.
    """
    try:
        count = int(platform.get_device_count())
    except Exception:
        return None
    if count <= device_id:
        return None
    get_name = getattr(platform, "get_device_name", None)
    if not callable(get_name):
        return None
    try:
        raw = get_name(device_id)
    except Exception:
        return None
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _read_runtime_device_name(*, device_id: int = 0) -> str | None:
    """Device name from the active Omni platform, then torch, then ``npu-smi``."""
    platform = _load_omni_platform()
    if platform is not None:
        name = _read_platform_device_name(platform, device_id=device_id)
        if name:
            return name
    return _read_torch_device_name(device_id=device_id) or _read_npu_smi_device_name(device_id=device_id)


def get_runtime_resource_label(*, device_id: int = 0, refresh: bool = False) -> str:
    """Return a filename-safe hardware label detected on the running machine."""
    global _RUNTIME_RESOURCE_LABEL
    if not refresh and _RUNTIME_RESOURCE_LABEL is not None:
        return _RUNTIME_RESOURCE_LABEL
    raw = _read_runtime_device_name(device_id=device_id)
    label = _normalize_runtime_device_label(raw) if raw else "na"
    if not refresh:
        _RUNTIME_RESOURCE_LABEL = label
    return label


def hardware_json_value(resource_label: str | None) -> str:
    """Hardware token stored in result JSON (empty when unknown)."""
    token = _safe_filename_token(resource_label)
    return "" if token == "na" else token
