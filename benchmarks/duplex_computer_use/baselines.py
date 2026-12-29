# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Paths without a model: what chance scores, and what a perfect player scores.

They run on simulated time, so a full set takes a second and needs no server.
"""

from __future__ import annotations

import random

from benchmarks.duplex_computer_use.paths import World
from benchmarks.duplex_computer_use.screen import COLOURS

BASELINES = ("oracle", "random")
_SPEECH_S = 3.0


def simulate(name: str, world: World, *, click_interval_s: float, seed: int) -> None:
    """Click every ``click_interval_s``: on the target (oracle) or on any square (random)."""
    episode, choices = world.episode, random.Random(f"clicks-{seed}")
    now = 0.0
    while not episode.done:
        if episode.wants_speech is not None:
            now += _SPEECH_S
            episode.speak(ends_at=now)
        next_click = now + click_interval_s
        if next_click <= now:
            raise ValueError("click interval is too small to advance simulated time")
        episode.tick(next_click)
        if episode.done:
            break
        if episode.wants_speech is not None:
            now = episode.opportunities[-1].deadline
            continue
        now = next_click
        episode.frame_sent(now)
        colour = episode.target if name == "oracle" else choices.choice(sorted(COLOURS))
        layout, point = episode.screen.layout, episode.screen.centres[colour]
        outcome = episode.click(*point, now)
        world.note("click", now, source=name, x=point[0], y=point[1], layout=layout, outcome=outcome)
