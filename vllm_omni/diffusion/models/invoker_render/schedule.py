# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass

DEFAULT_RECENT_LATENTS = 12


@dataclass(frozen=True)
class Window:
    start: int
    stop: int
    eos: bool
    recent_latents: int = DEFAULT_RECENT_LATENTS

    @property
    def recent_start(self) -> int:
        # The bootstrap continuation uses the released history before the limit applies.
        recent_latents = DEFAULT_RECENT_LATENTS if self.start <= 9 else self.recent_latents
        return max(1, self.start - recent_latents)

    @property
    def rope_shift_blocks(self) -> int:
        if self.eos and self.stop <= 47:
            return 0
        return max(0, self.start // 5 - 8)


class WindowPlanner:
    def __init__(self, *, recent_latents: int = DEFAULT_RECENT_LATENTS, paired_windows: bool = False) -> None:
        self.recent_latents = recent_latents
        self.paired_windows = paired_windows
        self.available = 0
        self.position = 0
        self.next_stop = 9
        self.ended = False

    def append(self, *, eos: bool = False, paired_packet: bool = False) -> tuple[Window, ...]:
        if self.ended or (eos and self.available < 10):
            raise ValueError("Invoker-Render requires two full proxy packets before EOS and no packets after EOS")
        self.available += 2 if eos or paired_packet else 5
        windows = []
        while self.position < self.available:
            stop = self.next_stop
            if not self.paired_windows:
                stop = next((boundary for boundary in (45, 70) if self.position < boundary < stop), stop)
            if stop > self.available:
                if not eos:
                    break
                stop = self.available
            windows.append(Window(self.position, stop, eos and stop == self.available, self.recent_latents))
            self.position = stop
            if self.paired_windows:
                # Finish the decoder pair left by the nine-latent bootstrap.
                self.next_stop = stop + (1 if stop == 9 else 2)
            elif stop == self.next_stop or stop == 45:
                self.next_stop = stop + 5
        self.ended = eos
        return tuple(windows)
