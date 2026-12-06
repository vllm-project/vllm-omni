# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Detect Omni config fields misplaced in ``--additional-config``.

``--additional-config`` is forwarded unchanged to the platform plugin through
``VllmConfig.additional_config``. It is not an overlay for Omni's diffusion
configuration, so keys that name ``OmniDiffusionConfig`` or
``DiffusionParallelConfig`` fields are silently ignored by the diffusion
engine. This module owns the pure path scan; the CLI layer supplies the field
sets and turns the result into one startup warning.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

PARALLEL_CONFIG_KEY = "parallel_config"


def misplaced_omni_fields(
    additional_config: Mapping[str, Any],
    *,
    top_level_fields: Collection[str],
    parallel_fields: Collection[str],
) -> tuple[str, ...]:
    """Return dotted paths that name Omni fields misplaced in ``additional_config``.

    Both the top level and ``additional_config.parallel_config`` are scanned.
    Unknown keys are left to the platform plugin and are never reported.

    Args:
        additional_config: The parsed ``--additional-config`` mapping.
        top_level_fields: Omni field names that are not valid at the top level.
        parallel_fields: ``DiffusionParallelConfig`` field names.

    Returns:
        Sorted dotted paths, for example ``("parallel_config.vae_parallel_mode",
        "vae_use_tiling")``.
    """
    found: set[str] = set()

    for key in additional_config:
        if key == PARALLEL_CONFIG_KEY:
            # The container is scanned below; only its leaves are misplaced.
            continue
        if isinstance(key, str) and key in top_level_fields:
            found.add(key)

    parallel_config = additional_config.get(PARALLEL_CONFIG_KEY)
    if isinstance(parallel_config, Mapping):
        for key in parallel_config:
            if isinstance(key, str) and key in parallel_fields:
                found.add(f"{PARALLEL_CONFIG_KEY}.{key}")

    return tuple(sorted(found))


def dedicated_flags(paths: Collection[str], *, flags_by_field: Mapping[str, str]) -> tuple[str, ...]:
    """Map dotted paths to the dedicated CLI flag that owns each leaf field."""
    flags = {
        flags_by_field[path.rsplit(".", maxsplit=1)[-1]]
        for path in paths
        if path.rsplit(".", maxsplit=1)[-1] in flags_by_field
    }
    return tuple(sorted(flags))
