# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_omni.platforms.npu.platform import NPUOmniPlatform

__all__ = ["NPUOmniPlatform", "isolate_npu_triton_cache_dir", "log_ascend_runtime_build", "npu_runtime_settings"]


def _parse_non_negative_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if not isinstance(value, str):
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def isolate_npu_triton_cache_dir(
    rank: int | None = None,
    world_size: int | None = None,
) -> str | None:
    """Isolate ``TRITON_CACHE_DIR`` per rank on multi-NPU workers.

    Concurrent Triton-Ascend compilations across ranks sharing one cache
    directory can race on cache writes during cold startup. Single-rank runs
    keep ``TRITON_CACHE_DIR`` untouched; multi-rank workers append
    ``rank_<rank>`` once (idempotently).
    """
    resolved_world_size = _parse_non_negative_int(
        world_size if world_size is not None else os.environ.get("WORLD_SIZE")
    )
    if resolved_world_size is None or resolved_world_size <= 1:
        return None

    resolved_rank = _parse_non_negative_int(rank if rank is not None else os.environ.get("RANK"))
    if resolved_rank is None:
        return None

    rank_dir = f"rank_{resolved_rank}"
    base_dir = os.environ.get("TRITON_CACHE_DIR", "").strip() or os.path.join(
        os.path.expanduser("~"), ".triton", "cache"
    )
    if Path(base_dir).name == rank_dir:
        return base_dir

    isolated_dir = os.path.join(base_dir, rank_dir)
    os.environ["TRITON_CACHE_DIR"] = isolated_dir
    return isolated_dir


def log_ascend_runtime_build() -> None:
    """Log the torch_npu / CANN build identity (#9286, request 2).

    torch_npu post-release builds of the same ``2.10.0`` line carry
    materially different op-plugin behavior (e.g. the ``with_stack``
    SIGSEGV fixed upstream by ``dc5c4b4`` in post6 while the nightly
    images still shipped post4). Writing the running build into each
    stage's startup log makes that class of image/stack mismatch
    diagnosable from the log alone.
    """
    try:
        import torch_npu
    except ImportError:
        return
    from vllm.logger import init_logger

    init_logger(__name__).info(
        "Ascend runtime build: torch_npu %s (git %s), CANN %s, torch %s",
        torch_npu.__version__,
        getattr(getattr(torch_npu, "version", None), "git_version", "unknown"),
        getattr(torch.version, "cann", "unknown"),
        torch.__version__,
    )


def is_a5(device: torch.device | None = None) -> bool:
    """Return True on Ascend 950 (A5) devices, False otherwise."""
    if device is not None and device.type != "npu":
        return False
    try:
        from vllm_ascend.device.device_config import is_950

        return bool(is_950())
    except (ImportError, AttributeError):
        return False


@contextmanager
def npu_runtime_settings(*, disable_internal_format: bool, disable_jit_compile: bool) -> Iterator[None]:
    """Restore effective process settings after exit, including setup failures.

    TorchNPU's internal-format property is write-only. Its native option getter
    returns an empty value for the default (enabled). JIT's public getter resolves
    the effective device-dependent default. Avoid redundant JIT writes, which
    synchronize the device even when the mode is unchanged.
    """
    with ExitStack() as restore:
        if disable_internal_format:
            import torch_npu

            previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"disable"
            if previous:
                restore.callback(setattr, torch.npu.config, "allow_internal_format", previous)
                torch.npu.config.allow_internal_format = False
        if disable_jit_compile and not torch.npu.is_jit_compile_false():
            restore.callback(torch.npu.set_compile_mode, jit_compile=True)
            torch.npu.set_compile_mode(jit_compile=False)
        yield


def __getattr__(name: str):
    if name != "NPUOmniPlatform":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from vllm_omni.platforms.npu.platform import NPUOmniPlatform

    globals()[name] = NPUOmniPlatform
    return NPUOmniPlatform
