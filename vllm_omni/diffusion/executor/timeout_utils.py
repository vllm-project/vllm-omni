# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Deadline-budget helpers shared by the diffusion executors."""

from __future__ import annotations

import math
import os


def positive_timeout_seconds(env_name: str, default: float) -> float:
    """Parse a deadline budget from the environment.

    Zero, negative, NaN and infinite values all defeat the deadline arithmetic in
    ``collective_rpc``: zero expires before any reply can arrive, while NaN and
    infinity never expire and leave a live-but-stuck rank hanging forever. Reject
    them at import so a bad setting fails loudly instead of silently disabling
    worker recovery.
    """
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{env_name} must be a finite positive number of seconds, got {raw!r}")
    return value
