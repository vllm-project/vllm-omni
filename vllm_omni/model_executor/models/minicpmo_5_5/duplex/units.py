# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stateless boundaries for a completed MiniCPM-o 5.5 tool unit."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ToolUnit:
    model_listen: bool
    empty_spoken: bool
    spoken: slice
    non_spoken: slice


def parse_unit(
    ids: Sequence[int], *, spoken_end: int, stop: int, listen: int | None, spoken_boundaries: Collection[int] = ()
) -> ToolUnit | None:
    """Locate the last unit. The spoken slice includes the decision token."""
    if not ids or ids[-1] != stop:
        return None
    start = len(ids) - 1
    while start and ids[start - 1] != stop:
        start -= 1
    try:
        split = ids.index(spoken_end, start)
    except ValueError:
        return None
    if split == start:
        return None
    model_listen = ids[start] == listen
    return ToolUnit(
        model_listen=model_listen,
        empty_spoken=not model_listen and (split == start + 1 or ids[start + 1] in spoken_boundaries),
        spoken=slice(start, split),
        non_spoken=slice(split + 1, len(ids) - 1),
    )
