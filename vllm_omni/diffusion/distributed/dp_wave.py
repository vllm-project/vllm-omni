# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Callable

from torch.distributed import ProcessGroup
from vllm.config import ParallelConfig


class DiffusionDPWave:
    """Track one engine rank's participation in coupled DP waves.

    The engine loop owns this state. The coordinator wakes every rank for the
    same wave. All ranks must use the same sync interval and keep stepping until
    the wave drains. The caller owns the process group and must tear down the
    coupled engines if a step or collective fails.
    """

    def __init__(self, group: ProcessGroup, *, sync_interval: int) -> None:
        if sync_interval < 1:
            raise ValueError("The DP wave sync interval must be positive")
        self._group = group
        self._sync_interval = sync_interval
        self._steps = 0
        self.current_wave = 0
        self.running = False

    def start(self, wave: int) -> bool:
        """Accept a coordinator wakeup once, ignoring delayed duplicates."""
        if wave < self.current_wave:
            return False
        if wave > self.current_wave:
            raise ValueError(f"Expected DP wave {self.current_wave}, got {wave}")
        if self.running:
            return False
        self.running = True
        return True

    def step(self, run_step: Callable[[], bool]) -> int | None:
        """Advance an active wave and return the drained wave ID, if any.

        Every rank calls run_step while the wave is active, even when idle.
        The callback applies pending cancellations at the step boundary,
        participates in pass agreement and execution, and reports whether the
        local scheduler still has unfinished requests after the step.
        """
        if not self.running:
            return None

        has_unfinished = run_step()
        self._steps += 1
        if self._steps % self._sync_interval:
            return None
        if ParallelConfig.has_unfinished_dp(self._group, has_unfinished):
            return None

        completed_wave = self.current_wave
        self.current_wave += 1
        self.running = False
        self._steps = 0
        return completed_wave
