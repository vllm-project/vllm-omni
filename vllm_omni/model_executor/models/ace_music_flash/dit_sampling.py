# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Flow-ODE samplers (Euler and AB3) for ACE-Music-V1-Flash DiT.

Ported from ACE-Music-V1-Flash ``acemusic/backend/pytorch/dit_sampling.py`` with
precomputed timestep schedules and zero-sync GPU scalar passing.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache

import torch
from torch import Tensor

FLOW_SAMPLERS = ("euler", "ab3")


@lru_cache(maxsize=64)
def _euler_times_tuple(steps: int, shift: float) -> tuple[float, ...]:
    if steps < 1:
        raise ValueError("steps must be at least 1")
    u = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    t = (shift * u / (1.0 + (shift - 1.0) * u)).to(torch.float32)
    return tuple(float(v) for v in t.tolist())


def euler_times(steps: int, shift: float) -> Tensor:
    """Euler node times fp32 ``[steps + 1]`` from ``t = 1`` down to ``t = 0``."""
    return torch.tensor(_euler_times_tuple(steps, float(shift)), dtype=torch.float32)


def adams_bashforth_weights(nodes: list[float], start: float, end: float) -> list[float]:
    """Weights ``w_j`` of polynomial extrapolation over ``[end, start]``."""
    middle, half = (start + end) / 2.0, (start - end) / 2.0
    points = (middle - half / math.sqrt(3.0), middle + half / math.sqrt(3.0))

    def basis(index: int, x: float) -> float:
        value = 1.0
        for other, node in enumerate(nodes):
            if other != index:
                value *= (x - node) / (nodes[index] - node)
        return value

    return [sum(basis(index, x) for x in points) / 2.0 for index in range(len(nodes))]


@lru_cache(maxsize=64)
def _ab3_schedule(steps: int, shift: float) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    """Precompute AB3 node times and polynomial extrapolation weights."""
    times = _euler_times_tuple(steps - 1, float(shift))
    # Build node history weights for index >= 1
    weights_per_step: list[tuple[float, ...]] = [()]
    node_hist: list[float] = [times[0]]
    for index in range(1, len(times) - 1):
        time = times[index]
        step = time - times[index + 1]
        node_hist = [time, *node_hist[:2]]
        weights_per_step.append(tuple(adams_bashforth_weights(node_hist, time, time - step)))
    return times, tuple(weights_per_step)


def _check_flow_sampler(sampler: str, steps: int) -> None:
    if sampler not in FLOW_SAMPLERS:
        raise ValueError(f"unknown flow sampler {sampler!r}, expected one of {FLOW_SAMPLERS}")
    if sampler == "ab3" and steps < 2:
        raise ValueError(f"the {sampler} sampler needs steps >= 2, got {steps}")


def euler_sample(
    predict: Callable[[Tensor, Tensor, float, Tensor], Tensor],
    noise: Tensor,
    steps: int,
    shift: float,
) -> Tensor:
    """Integrate the flow ODE with Euler using precomputed GPU time scalars."""
    times = _euler_times_tuple(steps, float(shift))
    time_tensors = torch.tensor(times[:-1], device=noise.device, dtype=torch.float32)
    x0 = torch.zeros_like(noise)
    eps = noise
    for index in range(len(times) - 1):
        time = times[index]
        velocity = predict(x0, eps, time, time_tensors[index : index + 1]).to(torch.float32)
        state = (1.0 - time) * x0 + time * eps
        x0 = state - time * velocity
        eps = state + (1.0 - time) * velocity
    return x0


def ab3_sample(
    predict: Callable[[Tensor, Tensor, float, Tensor], Tensor],
    noise: Tensor,
    steps: int,
    shift: float,
) -> Tensor:
    """Integrate the flow ODE with AB3 (midpoint start + AB2 + AB3) and zero CPU-GPU sync."""
    times, weights_table = _ab3_schedule(steps, float(shift))
    if len(times) < 2:
        raise ValueError("the ab3 sampler needs at least two grid nodes")
    step0 = times[0] - times[1]
    all_times = [times[0], times[0] - step0 / 2.0, *times[1:-1]]
    time_tensors = torch.tensor(all_times, device=noise.device, dtype=torch.float32)

    x0 = torch.zeros_like(noise)
    eps = noise
    history: list[Tensor] = []
    for index in range(len(times) - 1):
        time = times[index]
        state = (1.0 - time) * x0 + time * eps
        t_idx = 0 if index == 0 else index + 1
        velocity = predict(x0, eps, time, time_tensors[t_idx : t_idx + 1]).to(torch.float32)
        history = [velocity, *history[:2]]
        if index == 0:
            half_x0 = state - time * velocity
            half_eps = state + (1.0 - time) * velocity
            increment = predict(half_x0, half_eps, time - step0 / 2.0, time_tensors[1:2]).to(torch.float32)
        else:
            weights = weights_table[index]
            increment = weights[0] * history[0]
            for w, v in zip(weights[1:], history[1:], strict=True):
                increment = increment + w * v
        x0 = state - time * increment
        eps = state + (1.0 - time) * increment
    return x0


def flow_sample(
    sampler: str,
    predict: Callable[[Tensor, Tensor, float, Tensor], Tensor],
    noise: Tensor,
    steps: int,
    shift: float,
) -> Tensor:
    """Sample one chunk's flow ODE with exactly ``steps`` network forwards."""
    _check_flow_sampler(sampler, steps)
    if sampler == "euler":
        return euler_sample(predict, noise, steps, shift)
    return ab3_sample(predict, noise, steps, shift)


__all__ = [
    "FLOW_SAMPLERS",
    "ab3_sample",
    "adams_bashforth_weights",
    "euler_sample",
    "euler_times",
    "flow_sample",
]
