# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Realization noise=0/data=1 clocks, including the original DMD re-noise protocol."""

import torch


def sampling_grid(steps):
    u = torch.linspace(1.0, 0.0, 1001)[:-1]
    indices = torch.arange(steps) * 1000 // steps
    times = tuple((1 - 5.0 * u / (1 + 4.0 * u))[indices].tolist())
    return times, tuple(1 - t for t in times), times[1:] + (1.0,)


def renoise(media, noise, next_time):
    for value, eps in zip(media, noise, strict=True):
        value.mul_(next_time).add_((1 - next_time) * eps)
