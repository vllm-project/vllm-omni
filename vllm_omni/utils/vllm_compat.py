# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Small compatibility helpers shared across Omni engine and output subsystems."""

from __future__ import annotations

import numpy as np
import torch


def resolve_collect_stats(
    collect_stats: bool | None,
    log_stats: bool | None,
    *,
    owner: str,
    default: bool | None = None,
) -> bool:
    """Resolve upstream's ``collect_stats`` against Omni's legacy ``log_stats``.

    vLLM 0.36 renamed the stats flag from ``log_stats`` to ``collect_stats`` on
    both ``OutputProcessor`` and the EngineCore clients. Omni's own callers
    (stage runtime, tests) still pass ``log_stats``, so it stays accepted as a
    keyword alias everywhere.

    Precedence is identical across callers: an explicit ``collect_stats``
    (upstream's name) wins, ``log_stats`` is used when only it was given, and
    two explicit values that disagree raise instead of silently dropping one.
    ``default`` is used when neither was given; ``None`` makes the flag
    required.
    """
    if collect_stats is not None and log_stats is not None and bool(collect_stats) != bool(log_stats):
        raise ValueError(
            f"{owner} got conflicting stats flags: collect_stats={collect_stats!r} "
            f"and log_stats={log_stats!r} are two names for one flag."
        )
    if collect_stats is not None:
        return bool(collect_stats)
    if log_stats is not None:
        return bool(log_stats)
    if default is None:
        raise TypeError(f"{owner} requires collect_stats (upstream name) or log_stats (omni alias)")
    return default


def logprobs_rows(carrier: object) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return a logprobs carrier's ``(token_ids, logprobs, ranks)`` rows as numpy.

    Accepts both shapes that reach the omni output processor: upstream's
    ``LogprobsLists`` (already numpy) and ``LogprobsTensors`` (torch), which is
    what omni's schedulers attach per output. Returns ``None`` when the carrier
    is missing or does not expose the three leading arrays.
    """
    if carrier is None or not isinstance(carrier, tuple | list):
        return None
    if len(carrier) < 3:
        return None
    token_ids, logprobs, ranks = carrier[0], carrier[1], carrier[2]

    def _as_numpy(value: object) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    return _as_numpy(token_ids), _as_numpy(logprobs), _as_numpy(ranks)
