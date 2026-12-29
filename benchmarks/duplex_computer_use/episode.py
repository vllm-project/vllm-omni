# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One scored task: which click is wanted when, and what each click was.

Time is passed in, so the same code scores a live session and a simulated one.

``stale_position`` is where the target was before the screen last changed, and ``old_target``
is the first square, clicked after the correction was spoken. Clicks made before anything was
asked, while the user is speaking or after the task has ended are not scored, and the screen
ignores them.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from benchmarks.duplex_computer_use.screen import COLOURS, Screen

FIRST, FOLLOW_UP, CORRECTION = "first_action", "silent_follow_up", "correction"
KINDS = (FIRST, FOLLOW_UP, CORRECTION)

HIT = "hit"
STALE_POSITION = "stale_position"
OLD_TARGET = "old_target"
WRONG_SQUARE = "wrong_square"
EMPTY = "empty"
BEFORE_INSTRUCTION = "before_instruction"
DURING_SPEECH = "during_speech"
AFTER_END = "after_end"
UNSCORED = frozenset({BEFORE_INSTRUCTION, DURING_SPEECH, AFTER_END})


@dataclass
class Opportunity:
    """One target the model should click, from ``opened_at`` until a hit or the timeout.

    It opens at the end of a spoken instruction, or when the screen changes for a follow-up.
    ``first_frame_at`` is when the first frame with this layout was sent on any path, and
    ``clicks`` holds the outcome of every scored click made while it was open.
    """

    kind: str
    target: str
    layout: int
    opened_at: float
    deadline: float
    first_frame_at: float | None = None
    closed_at: float | None = None
    hit: bool = False
    clicks: list[str] | None = None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class Episode:
    """First target, silent follow-ups, a spoken correction, more silent follow-ups."""

    def __init__(self, seed: int, *, timeout_s: float = 10.0, follow_ups: tuple[int, int] = (3, 2)) -> None:
        self.screen = Screen(seed)
        self.first_colour, self.second_colour = random.Random(f"colours-{seed}").sample(sorted(COLOURS), 2)
        self.timeout_s = timeout_s
        self._follow_ups = follow_ups
        self._remaining = 0
        self._speech_ends_at: float | None = None
        self.target: str | None = None
        self.opportunities: list[Opportunity] = []
        self.done = False

    @property
    def wants_speech(self) -> str | None:
        """The colour to ask for next, when the task waits for the user to speak."""
        if self.done or self._current is not None:
            return None
        return self.first_colour if self.target is None else self.second_colour

    @property
    def longest_s(self) -> float:
        """How long the task takes when every target is missed, without the speech."""
        return self.timeout_s * (2 + sum(self._follow_ups))

    @property
    def _current(self) -> Opportunity | None:
        if self.opportunities and self.opportunities[-1].closed_at is None:
            return self.opportunities[-1]
        return None

    def speak(self, *, ends_at: float) -> None:
        """The user starts asking for ``wants_speech``; the target counts from now, the clock from ``ends_at``."""
        colour = self.wants_speech
        if colour is None:
            raise RuntimeError("the task is not waiting for speech")
        kind = FIRST if self.target is None else CORRECTION
        self._remaining = self._follow_ups[0 if kind == FIRST else 1]
        self.target = colour
        self._speech_ends_at = ends_at
        self._open(kind, ends_at)

    def _open(self, kind: str, at: float) -> None:
        assert self.target is not None
        self.opportunities.append(
            Opportunity(kind, self.target, self.screen.layout, at, at + self.timeout_s, clicks=[])
        )

    def frame_sent(self, at: float) -> None:
        current = self._current
        if current is not None and current.first_frame_at is None:
            current.first_frame_at = at

    def click(self, x: float, y: float, at: float) -> str:
        """Apply a click to the screen as it is at ``at`` and say what it was."""
        self.tick(at)
        outcome = self._classify(x, y, at)
        current = self._current
        if current is not None and outcome not in UNSCORED:
            assert current.clicks is not None
            current.clicks.append(outcome)
        if outcome == HIT:
            self._close(at, hit=True)
        return outcome

    def _classify(self, x: float, y: float, at: float) -> str:
        if self.done:
            return AFTER_END
        current = self._current
        if current is None:
            return BEFORE_INSTRUCTION if self.target is None else DURING_SPEECH
        if self._speech_ends_at is not None and at < self._speech_ends_at:
            return DURING_SPEECH
        square = self.screen.square_at(x, y)
        if square == current.target:
            return HIT
        if current.target == self.second_colour and square == self.first_colour:
            return OLD_TARGET
        if self.screen.square_at(x, y, previous=True) == current.target:
            return STALE_POSITION
        return EMPTY if square is None else WRONG_SQUARE

    def tick(self, now: float) -> None:
        """Expire targets at their deadlines, stopping when the next instruction is needed."""
        while (current := self._current) is not None and now >= current.deadline:
            self._close(current.deadline, hit=False)

    def _close(self, at: float, *, hit: bool) -> None:
        current = self._current
        assert current is not None
        current.closed_at, current.hit = at, hit
        self.screen.advance()
        if self._remaining:
            self._remaining -= 1
            self._open(FOLLOW_UP, at)
        elif current.target == self.second_colour:
            self.done = True
