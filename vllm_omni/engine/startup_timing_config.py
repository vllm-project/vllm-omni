# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Small adapters for the upstream vLLM startup timing collector.

This module deliberately does not collect or aggregate timings. The collector
and its JSON schema live in vLLM PR #74339; Omni only gives each stage launch
an isolated, attributable output directory before the engine is constructed.
"""

from __future__ import annotations

import os
from pathlib import Path

VLLM_STARTUP_TIMING_DIR = "VLLM_STARTUP_TIMING_DIR"


def get_startup_timing_root() -> str | None:
    """Return the timing root configured by the caller, without mutating env."""
    return os.environ.get(VLLM_STARTUP_TIMING_DIR) or None


def build_startup_timing_dir(
    root: str | os.PathLike[str] | None,
    *,
    stage_id: int | None,
    replica_id: int,
    launch_id: str | None,
) -> str | None:
    """Build a process-local report directory with stable Omni attribution."""
    if not root:
        return None

    path = Path(root)
    if stage_id is not None:
        path /= f"stage-{int(stage_id)}"
    path /= f"replica-{int(replica_id)}"
    if launch_id:
        path /= f"launch-{launch_id}"
    return str(path)


def configure_process_startup_timing(report_dir: str | os.PathLike[str] | None) -> None:
    """Enable upstream startup timing in the current child process.

    The environment write is intentionally performed only in the spawned
    process. When timing is requested, fail clearly if the vLLM runtime does
    not contain the API introduced by vLLM #74339.
    """
    if report_dir is None:
        return

    os.environ[VLLM_STARTUP_TIMING_DIR] = str(report_dir)
    try:
        from vllm.tracing import startup_timing
    except ImportError as exc:
        raise RuntimeError(
            "Omni startup timing requires a vLLM build containing startup_timing "
            "from vLLM #74339; install the pinned Omni dev build/backport before "
            "setting VLLM_STARTUP_TIMING_DIR."
        ) from exc

    missing = [
        name for name in ("start", "phase", "dump") if not callable(getattr(startup_timing, name, None))
    ]
    if missing:
        raise RuntimeError(
            "Omni startup timing requires vLLM #74339; the loaded vLLM "
            f"startup_timing module is missing: {', '.join(missing)}"
        )
