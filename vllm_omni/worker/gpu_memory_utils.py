# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Per-process GPU memory utilities (NVML, or KFD sysfs on ROCm).

Shared across worker types (OmniGPUWorkerBase, DiffusionWorker, etc.)
for process-scoped GPU memory accounting.
"""

from __future__ import annotations

import os

from vllm.logger import init_logger
from vllm.third_party.pynvml import (
    nvmlDeviceGetComputeRunningProcesses,
    nvmlDeviceGetHandleByIndex,
    nvmlInit,
    nvmlShutdown,
)

from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

_KFD_PROC_DIR = "/sys/class/kfd/kfd/proc"


def is_process_scoped_memory_available() -> bool:
    """Check if NVML process-scoped memory tracking is available.

    When True, concurrent stage initialization is safe because each
    process can accurately measure its own GPU memory via NVML.
    When False, sequential initialization (file locks) is needed.
    """
    try:
        nvmlInit()
        nvmlShutdown()
        return True
    except Exception:
        return False


def parse_cuda_visible_devices() -> list[str | int]:
    """Parse CUDA_VISIBLE_DEVICES into a list of device identifiers.

    Returns list of integers (physical indices) or strings (UUIDs/MIG IDs).
    """
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible_devices:
        return []

    result: list[str | int] = []
    for item in visible_devices.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            result.append(int(item))
        except ValueError:
            # UUID (GPU-xxx) or MIG ID (MIG-xxx)
            result.append(item)
    return result


def get_device_handle(device_id: str | int):
    """Get NVML device handle by index or UUID."""
    if isinstance(device_id, int):
        return nvmlDeviceGetHandleByIndex(device_id)
    else:
        from vllm.third_party.pynvml import nvmlDeviceGetHandleByUUID

        return nvmlDeviceGetHandleByUUID(device_id)


def get_process_gpu_memory(local_rank: int) -> int | None:
    """Get GPU memory used by current process via pynvml, or KFD sysfs on ROCm.

    Supports CUDA_VISIBLE_DEVICES with integer indices, UUIDs, or MIG IDs.

    Returns:
        Memory in bytes used by this process, or None if NVML unavailable.

    Raises:
        RuntimeError: If device validation fails (invalid index or UUID).
    """
    from vllm.third_party.pynvml import nvmlDeviceGetCount

    my_pid = os.getpid()
    visible_devices = parse_cuda_visible_devices()

    try:
        nvmlInit()
    except Exception as e:
        if current_omni_platform.is_rocm():
            return _get_process_gpu_memory_kfd(local_rank)
        logger.warning("NVML init failed, will use profiling fallback: %s", e)
        return None

    try:
        if visible_devices and local_rank < len(visible_devices):
            device_id = visible_devices[local_rank]
            try:
                handle = get_device_handle(device_id)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to get NVML handle for device '{device_id}' (local_rank={local_rank}). "
                    f"Check CUDA_VISIBLE_DEVICES or the deploy config `devices` setting."
                ) from e
        else:
            # No CUDA_VISIBLE_DEVICES or local_rank out of range: use index directly
            device_count = nvmlDeviceGetCount()
            if local_rank >= device_count:
                raise RuntimeError(
                    f"Invalid GPU device {local_rank}. Only {device_count} GPU(s) available. "
                    f"Check CUDA_VISIBLE_DEVICES or the deploy config `devices` setting."
                )
            handle = nvmlDeviceGetHandleByIndex(local_rank)
        for proc in nvmlDeviceGetComputeRunningProcesses(handle):
            if proc.pid == my_pid:
                return proc.usedGpuMemory
        # No NVML entry matched our PID. This usually means the process is
        # running in a container / PID namespace where NVML reports the host
        # PID(s) rather than ours, so we cannot attribute GPU memory to this
        # process via NVML.
        # HACK: [SenseNova-Vision] workaround for memory usage bug when running in Modal shell.
        return None
    except RuntimeError:
        raise
    except Exception as e:
        logger.warning("NVML query failed, will use profiling fallback: %s", e)
        return None
    finally:
        try:
            nvmlShutdown()
        except Exception:
            pass


def _get_process_gpu_memory_kfd(local_rank: int) -> int | None:
    """ROCm counterpart of the NVML query: VRAM held by this process on ``local_rank``'s GPU.

    amdsmi's process list omits the calling process, so read KFD's per-process
    counter ``/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>``. KFD names that
    directory by the host PID; in a container with its own PID namespace it is
    not found and this returns 0.
    """
    try:
        import amdsmi
        from vllm.platforms import current_platform

        amdsmi.amdsmi_init()
    except Exception as e:
        logger.warning("amdsmi init failed, will use profiling fallback: %s", e)
        return None

    try:
        handles = amdsmi.amdsmi_get_processor_handles()
        physical_id = current_platform.device_id_to_physical_device_id(local_rank)
        if physical_id >= len(handles):
            raise RuntimeError(
                f"Invalid GPU device {local_rank}. Only {len(handles)} GPU(s) available. "
                f"Check HIP_VISIBLE_DEVICES/CUDA_VISIBLE_DEVICES or the deploy config `devices` setting."
            )
        gpu_id = amdsmi.amdsmi_get_gpu_kfd_info(handles[physical_id])["kfd_id"]
        counter = os.path.join(_KFD_PROC_DIR, str(os.getpid()), f"vram_{gpu_id}")
        if not os.path.exists(counter):
            return 0
        with open(counter) as f:
            return int(f.read())
    except RuntimeError:
        raise
    except Exception as e:
        logger.warning("KFD memory query failed, will use profiling fallback: %s", e)
        return None
    finally:
        try:
            amdsmi.amdsmi_shut_down()
        except Exception:
            pass
