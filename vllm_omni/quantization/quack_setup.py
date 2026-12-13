# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Process-wide setup shared by the optional QuACK (CuteDSL) GEMM paths.

QuACK compiles kernels on first use and caches them on disk, and vLLM-Omni runs
model workers as daemonic processes. The autotuner therefore has to (a) keep
its cache under the vLLM cache root and (b) suppress the compiler child process
inside a daemon worker. Both requirements belong to the library, not to one
dtype path.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import contextmanager
from importlib import import_module
from multiprocessing import current_process
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)


def set_cache_dir() -> None:
    """Place QuACK's kernel cache under the vLLM cache root unless already set."""
    if os.environ.get("QUACK_CACHE_DIR"):
        return
    root = (
        os.environ.get("VLLM_CACHE_ROOT")
        or os.environ.get("XDG_CACHE_HOME")
        or os.path.join(os.path.expanduser("~"), ".cache")
    )
    os.environ["QUACK_CACHE_DIR"] = os.path.join(root, "vllm_omni", "quack")


def configure_compilation(
    *,
    import_module_fn: Callable[[str], Any] = import_module,
    current_process_fn: Callable[[], Any] = current_process,
) -> None:
    """Keep autotuning in daemon workers without starting compiler children.

    The injection points let a caller that already patched its own module-level
    ``import_module`` / ``current_process`` keep one implementation. Older Quack
    releases compile synchronously and have no async pool.
    """
    try:
        async_compile = import_module_fn("quack.cache.async_compile")
    except ModuleNotFoundError as exc:
        if exc.name not in {"quack.cache", "quack.cache.async_compile"}:
            raise
        return
    original_pool_scope = getattr(async_compile, "pool_scope", None)
    suppress_pool = getattr(async_compile, "suppress_pool", None)
    if not callable(original_pool_scope) or not callable(suppress_pool):
        logger.warning(
            "Quack async compilation API is unsupported: pool_scope and suppress_pool must be callable. "
            "Skipping the compilation patch; autotuning in daemon workers may fail."
        )
        return
    if getattr(original_pool_scope, "_omni_daemon_safe", False):
        return

    @contextmanager
    def daemon_safe_pool_scope():
        """Check the daemon flag at tuning time: spawn can import this module
        before the child installs it, and ``suppress_pool`` keeps compilation
        in-process."""
        if current_process_fn().daemon:
            with suppress_pool():
                yield None
        else:
            with original_pool_scope() as pool:
                yield pool

    setattr(daemon_safe_pool_scope, "_omni_daemon_safe", True)
    async_compile.pool_scope = daemon_safe_pool_scope
