# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import logging
import os
import stat
import sys
from contextlib import suppress
from dataclasses import asdict, is_dataclass
from multiprocessing import shared_memory as _shm
from typing import Any, cast

from vllm_omni.config.yaml_util import to_dict as _omega_to_dict
from vllm_omni.platforms import current_omni_platform

logger = logging.getLogger(__name__)
_DEV_SHM_DIR = "/dev/shm"
_USE_DIRECT_DEV_SHM = sys.platform == "linux" and os.path.isdir(_DEV_SHM_DIR)


def _direct_dev_shm_path(name: str | None, directory: str | None = None) -> tuple[str, str] | None:
    """Resolve a single POSIX name in the default Linux or an explicit connector directory."""
    # Keep auto-named SharedMemory segments on the resource-tracked path.
    if directory is None and (not _USE_DIRECT_DEV_SHM or not name or name.startswith("psm_")):
        return None
    clean = (name or "").removeprefix("/")
    if not clean or "/" in clean or clean in (".", ".."):
        if directory is not None:
            raise ValueError("Expected a single shared memory segment name")
        return None
    return clean, f"{directory if directory is not None else _DEV_SHM_DIR}/{clean}"


# Default for ``visible_baseline``: read the live device-control env var.
# Explicit ``None`` means the caller captured an unset env and must not fall
# back to a later thread's temporary CUDA_VISIBLE_DEVICES.
_LIVE_DEVICE_ENV = object()


def _is_cpu_devices(devices: Any) -> bool:
    return isinstance(devices, str) and devices.strip().lower() == "cpu"


def resolve_stage_physical_devices(
    stage_id: int,
    devices: str | int | None,
    *,
    visible_baseline: str | None | object = _LIVE_DEVICE_ENV,
) -> str | None:
    """Map logical stage devices to physical IDs without mutating process env.

    ``visible_baseline`` is the device-control env captured at the start of
    replica init. Pass the captured string, or ``None`` when that env was
    unset. Omitting the argument reads the live env (single-threaded callers).

    Parallel stage init must pass the captured value: another thread may have
    already narrowed ``CUDA_VISIBLE_DEVICES`` for a different stage.
    """
    if devices is None or _is_cpu_devices(devices):
        return None

    if not isinstance(devices, (int, str)):
        raise TypeError(f"Expected str or int device IDs for stage initialization, got type {type(devices)}")

    device_list = _parse_device_list(devices)
    env_var = current_omni_platform.device_control_env_var
    visible_devices = (
        os.environ.get(env_var) if visible_baseline is _LIVE_DEVICE_ENV else cast("str | None", visible_baseline)
    )
    if visible_devices is not None:
        visible_device_list = _parse_device_list(visible_devices)
        device_list = _map_device_list(stage_id, device_list, visible_device_list)
    return ",".join(device_list)


def set_stage_devices(
    stage_id: int,
    devices: str | int | None,
    *,
    visible_baseline: str | None | object = _LIVE_DEVICE_ENV,
) -> str | None:
    """Configure per-stage device visibility and current device (CUDA or NPU).

    This function sets environment variables that control which devices are visible
    to the process. It must be called BEFORE worker initialization so that workers
    see the correct devices.


    NOTE: This will set the control variable for the appropriate platform.
        - CUDA: CUDA_VISIBLE_DEVICES
        - NPU: ASCEND_RT_VISIBLE_DEVICES

    Args:
        stage_id: Stage identifier for logging
        devices: Devices specified as either:
            - None / "cpu"; uses the default visibility.
            - An int or a str composed of one or more ints separated by commas,
              which correspond to logical indices. If the control env var is
              set, e.g., CUDA_VISIBLE_DEVICES, we will map the logical indices
              to physical, e.g.,
                    devices: [0,1,2,3]
                    CUDA_VISIBLE_DEVICES -> [1, 3, 4, 5, 6]
            will leverage [1, 3, 4, 5]

    Returns:
        The list of physical devices that were set for the given stage
        or None if we have no passed devices / are using cpu.
    """
    if devices is None or _is_cpu_devices(devices):
        logger.debug("[Stage-%s] Using default device visibility (devices=%s)", stage_id, devices)
        return None

    elif isinstance(devices, (int, str)):
        device_str = resolve_stage_physical_devices(
            stage_id,
            devices,
            visible_baseline=visible_baseline,
        )
        if device_str is None:
            return None
        current_omni_platform.set_device_control_env_var(device_str)
        return device_str

    raise TypeError(f"Expected str or int device IDs for stage initialization, got type {type(devices)}")


def _parse_device_list(devices: str | int) -> list[str]:
    """Given an int or a str representing one or more comma separated
    non-negative IDs, coerce it to a list of strs.

    Args:
        devices: devices to be converted to a list of strs.
    """
    if isinstance(devices, int):
        if devices < 0:
            raise ValueError("Device IDs must be non-negative integers!")
        return [str(devices)]
    # Devices will usually be ints, but not always
    # so we don't explicitly validate that here.
    return [t.strip() for t in devices.split(",") if t.strip() != ""]


def _map_device_list(stage_id: int, device_list: list[str], visible_device_list: list[str]) -> list[str]:
    """Map logical stage devices onto the currently available device pool.

    Args:
        stage_id: The stage ID currently configuring devices.
        device_list: List of (logical) devices to be used, which are strings
            holding non-negative nums counting from 0, 1, ..., n devices needed.
        visible_device_list: List of physical devices available.
    """
    num_visible = len(visible_device_list)

    # Ensure that the logical IDs are actually in range to avoid index errors;
    # if some requested ids exceed the available pool, we will fall back to the
    # subset that can be mapped and leave the final capacity check to the later
    # parallel-config validation path.
    if not all(device.isdigit() for device in device_list):
        raise ValueError("Logical devices must be non-negative integers")

    logical_ids = [int(device) for device in device_list]

    # If ALL logical device IDs are >= num_visible, none can be 0-based indices
    # into the visible list — they must be physical device IDs.  This happens
    # during multi-replica stage initialization where split_devices_for_replicas
    # assigns physical device IDs (e.g. "2") that are not part of the current
    # process's CUDA_VISIBLE_DEVICES but are valid physical GPUs.  Pass them
    # through directly so the replica subprocess inherits the correct device.
    if logical_ids and all(d >= num_visible for d in logical_ids):
        logger.warning(
            "Stage %s has device IDs %s, none of which are < the visible device count %d "
            "(visible=%s). Treating them as physical device IDs and passing through.",
            stage_id,
            device_list,
            num_visible,
            visible_device_list,
        )
        return list(device_list)

    mapped_devices = [visible_device_list[idx] for idx in logical_ids if idx < num_visible]
    mapping_pairs = [
        f"{logical_id}->{visible_device_list[logical_id]}" for logical_id in logical_ids if logical_id < num_visible
    ]
    if not mapped_devices:
        raise ValueError(
            f"Stage {stage_id} has logical IDs {device_list}, none of which map to the visible devices "
            f"{visible_device_list}"
        )
    if len(mapped_devices) < len(logical_ids):
        logger.warning(
            "Stage %s requested logical devices %s, but only %d device(s) are currently available: %s. "
            "Resolved logical-to-physical mapping: %s. Falling back to mapped subset %s",
            stage_id,
            device_list,
            num_visible,
            visible_device_list,
            ", ".join(mapping_pairs) if mapping_pairs else "(none)",
            mapped_devices,
        )
    else:
        logger.info(
            "Stage %s logical-to-physical device mapping: %s",
            stage_id,
            ", ".join(mapping_pairs),
        )
    return mapped_devices


def serialize_obj(obj: Any) -> bytes:
    """Serialize a Python object to bytes using centralized serializer (defaults to cloudpickle)."""
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer

    return OmniSerializer.serialize(obj)


def _write_shm_file(path: str, view: memoryview) -> None:
    """Publish under the caller's lock without truncating an existing mapping."""
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            raise
        os.unlink(path)
        fd = os.open(path, flags, 0o600)
    try:
        try:
            while view:
                try:
                    written = os.write(fd, view)
                except InterruptedError:
                    continue
                if written <= 0:
                    raise OSError("Short write to shared memory")
                view = view[written:]
        finally:
            os.close(fd)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(path)
        raise


def shm_write_bytes(
    payload: bytes | bytearray | memoryview, name: str | None = None, *, directory: str | None = None
) -> dict[str, Any]:
    """Write a byte snapshot and return its name and byte count. The receiver unlinks it."""
    view = memoryview(payload)
    size = view.nbytes
    if not size:
        raise ValueError("Shared memory size must be positive")
    if not view.c_contiguous:
        view = memoryview(view.tobytes())
    elif view.ndim != 1 or view.format != "B":
        view = view.cast("B")
    direct = _direct_dev_shm_path(name, directory)
    if direct is not None:
        clean_name, path = direct
        _write_shm_file(path, view)
        return {"name": clean_name, "size": size}

    try:
        shm = _shm.SharedMemory(create=True, size=size, name=name)
    except FileExistsError:
        if not name:
            raise
        existing = _shm.SharedMemory(name=name)
        try:
            existing.unlink()
        finally:
            existing.close()
        shm = _shm.SharedMemory(create=True, size=size, name=name)

    try:
        shm.buf[:size] = view
        return {"name": shm.name, "size": size}
    except BaseException:
        shm.unlink()
        raise
    finally:
        shm.close()


def _read_shm_file(path: str, size: int | None) -> bytes:
    """Read the requested prefix using the same slice bounds as SharedMemory.buf."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Expected a regular shared memory segment")
        remaining = slice(None, size).indices(info.st_size)[1]
        parts = []
        while remaining:
            try:
                part = os.read(fd, remaining)
            except InterruptedError:
                continue
            if not part:
                raise EOFError("Short read from shared memory")
            parts.append(part)
            remaining -= len(part)
    finally:
        os.close(fd)
    with suppress(FileNotFoundError):
        os.unlink(path)
    return b"".join(parts)


def shm_read_bytes(meta: dict[str, Any], *, directory: str | None = None) -> bytes:
    """Read and unlink shared memory. An omitted size reads the full segment."""
    name = meta["name"]
    direct = _direct_dev_shm_path(name, directory)
    if direct is not None:
        return _read_shm_file(direct[1], meta.get("size"))

    shm = _shm.SharedMemory(name=name)
    try:
        data = bytes(shm.buf[: meta.get("size")])
    finally:
        shm.close()
    with suppress(FileNotFoundError):
        shm.unlink()
    return data


def maybe_load_from_ipc_with_metrics(
    container: dict[str, Any], obj_key: str, shm_key: str
) -> tuple[Any, dict[str, float]]:
    """Load object and return (object, metrics) with RX bytes and decode time.

    Metrics keys:
      - rx_transfer_bytes: int
      - rx_decode_time_ms: float
    """
    import time as _time  # local import to avoid overhead at module import

    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer

    t0 = _time.time()
    if shm_key in container:
        meta = container[shm_key]  # type: ignore[index]
        payload = shm_read_bytes(meta)
        obj = OmniSerializer.deserialize(payload)
        try:
            rx_bytes = int(meta.get("size", len(payload)))  # type: ignore[call-arg]
        except Exception:
            rx_bytes = len(payload)
    else:
        obj = container[obj_key]
        try:
            rx_bytes = len(serialize_obj(obj))
        except Exception:
            rx_bytes = 0
    t1 = _time.time()
    rx_decode_ms = (t1 - t0) * 1000.0
    return obj, {
        "rx_transfer_bytes": int(rx_bytes),
        "rx_decode_time_ms": float(rx_decode_ms),
    }


# Convert OmegaConf/objects to plain dicts
def _to_dict(x: Any) -> dict[str, Any]:
    try:
        if isinstance(x, dict):
            return dict(x)
        if is_dataclass(x) and not isinstance(x, type):
            return asdict(x)
        return _omega_to_dict(x)
    except Exception:
        try:
            return dict(x)
        except Exception:
            return {}
