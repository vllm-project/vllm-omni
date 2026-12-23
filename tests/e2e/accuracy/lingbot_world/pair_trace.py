# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary #12225 pair diagnostic: record the noise each worker actually draws.

`pair_12225.py` copies this file into the `lingbot_world` package of each
temporary checkout and adds three calls to it. It observes only: every draw is
returned to the sampler untouched. Each measured session writes one small JSON
per rank holding the seed, the schedule in use and one SHA-256 per draw.

`LB_PAIR_TRACE` is the output directory (unset: every call is a no-op) and
`LB_PAIR_RANKS` the required sequence-parallel world size.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

# 40 chunks of 3 latent frames, re-noised after 3 of the 4 DMD steps. A rollout
# of any other length is a warmup and is not recorded.
LATENT_FRAMES = 120
DRAWS = 120

_OUT = os.environ.get("LB_PAIR_TRACE")
_RANKS = int(os.environ.get("LB_PAIR_RANKS", "0"))
_sessions = 0  # measured sessions this worker has started, in execution order
_current: dict[str, Any] | None = None


def _digest(noise: Any) -> str:
    """SHA-256 of the draw's own FP32 bytes; nothing is cast."""
    if str(noise.dtype) != "torch.float32":
        raise RuntimeError(f"pair_trace: noise is {noise.dtype}, expected torch.float32")
    return hashlib.sha256(noise.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _add(name: str, value: list) -> None:
    assert _current is not None
    if value not in _current[name]:
        _current[name].append(value)


def _write(mode: str) -> None:
    assert _current is not None and _OUT is not None
    path = Path(_OUT) / f"s{_current['session']:02d}-rank{_current['rank']}.json"
    # "x" on the first write: a restarted worker must not overwrite a session.
    with path.open(mode) as handle:
        handle.write(json.dumps(_current, indent=1) + "\n")


def start(noise: Any, schedule: Any, generator: Any) -> None:
    """Open a measured session on its initial draw; warmups stay unrecorded."""
    global _current, _sessions
    _current = None
    if not _OUT or noise.shape[2] != LATENT_FRAMES:
        return
    import torch.distributed as distributed

    grouped = distributed.is_available() and distributed.is_initialized()
    rank, world_size = (distributed.get_rank(), distributed.get_world_size()) if grouped else (0, 1)
    if world_size != _RANKS:
        raise RuntimeError(f"pair_trace: world size {world_size}, expected {_RANKS}")
    _current = {
        "session": _sessions,
        "rank": rank,
        "world_size": world_size,
        "device": str(noise.device),
        "seed": generator.initial_seed(),
        "schedule": [
            {
                "timestep": step.timestep,
                "timestep_type": type(step.timestep).__name__,
                "sigma": step.sigma,
                "noise_sigma": step.noise_sigma,
            }
            for step in schedule
        ],
        "initial": {"sha256": _digest(noise), "shape": list(noise.shape)},
        "renoise": [],
        "renoise_shapes": [],
        "timesteps": [],  # distinct (python type, value, tensor dtype) the transformer was given
        "transitions": [],  # distinct (inversion sigma, re-noise sigma) applied around a draw
        "complete": False,
    }
    _sessions += 1
    _write("x")


def probe(value: Any, timestep: Any) -> None:
    if _current is not None:
        _add("timesteps", [type(value).__name__, value, str(timestep.dtype)])


def renoise(noise: Any, generator: Any, sigma: float, next_sigma: float) -> None:
    global _current
    if _current is None:
        return
    if generator.initial_seed() != _current["seed"]:
        raise RuntimeError(
            f"pair_trace: re-noise generator seed {generator.initial_seed()}, session seed {_current['seed']}"
        )
    _current["renoise"].append(_digest(noise))
    _add("renoise_shapes", list(noise.shape))
    _add("transitions", [sigma, next_sigma])
    if len(_current["renoise"]) == DRAWS:
        _current["complete"] = True
        _write("w")
        _current = None
