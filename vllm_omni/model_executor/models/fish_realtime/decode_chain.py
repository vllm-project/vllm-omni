# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming post-processing decode chain for Fish Audio Realtime1-Mini-ATD.

Stages:
1. ``TwoChunkAggregator``: two-chunk event probability summation with chained
   refractory clustering and voice re-arming for ``<|user_turn_end_eager|>``.
2. ``TurnStateMachine``: turn-state grammar enforcement with confirmation
   window and silence timeout.
3. ``SessionResetPolicy``: soft quiet-boundary reset and hard context-limit reset.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

BG_SILENT = "<|background_user_silent|>"
BG_SPEAK = "<|background_user_speak|>"
BG_THIRD_PARTY = "<|background_third_party|>"
EV_TAKEN = "<|user_turn_taken|>"
EV_BACKCHANNEL = "<|user_backchannel|>"
EV_EAGER = "<|user_turn_end_eager|>"
EV_RESUMED = "<|user_turn_resumed|>"
EV_TURN_END = "<|user_turn_end|>"

STATE_PLAYING = "<|asst_playing|>"
STATE_IDLE = "<|asst_idle|>"
TURN_SLOT_TOKEN = "<|turn_slot|>"

TURN_TOKEN_ORDER: tuple[str, ...] = (
    BG_SILENT,
    BG_SPEAK,
    BG_THIRD_PARTY,
    EV_TAKEN,
    EV_BACKCHANNEL,
    EV_EAGER,
    EV_RESUMED,
    EV_TURN_END,
)
DEFAULT_TURN_TOKEN_IDS: tuple[int, ...] = (
    252230,
    252221,
    252231,
    252232,
    252227,
    252233,
    252234,
    252229,
)
BACKGROUND_TOKENS: frozenset[str] = frozenset({BG_SILENT, BG_SPEAK, BG_THIRD_PARTY})
EVENT_TOKENS: tuple[str, ...] = (EV_TAKEN, EV_BACKCHANNEL, EV_EAGER, EV_RESUMED, EV_TURN_END)
VOICE_TOKENS: frozenset[str] = frozenset({BG_SPEAK, EV_TAKEN, EV_RESUMED, EV_BACKCHANNEL})
CLASS_BACKGROUND: dict[str, str] = {
    EV_TURN_END: BG_SILENT,
    EV_EAGER: BG_SILENT,
    EV_TAKEN: BG_SPEAK,
    EV_RESUMED: BG_SPEAK,
    EV_BACKCHANNEL: BG_SPEAK,
}
DEFAULT_VOICE_REARM: tuple[str, ...] = (EV_EAGER,)

SOFT_RESET_CHUNKS = 906
HARD_RESET_CHUNKS = 2000
RESET_QUIET_CHUNKS = 6


@dataclass(frozen=True)
class AggregatorParams:
    """Parameters for ``TwoChunkAggregator``."""

    theta: float = 0.6
    theta_ev: float = 0.2
    tol: int = 2
    voice_rearm: tuple[str, ...] = DEFAULT_VOICE_REARM
    label_theta: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        for name, th in ((None, self.theta), *self.label_theta):
            if not 0.0 < th <= 2.0:
                raise ValueError(f"theta{'' if name is None else f' of {name}'} must be in (0, 2]")
        labels = [e for e, _ in self.label_theta]
        if set(labels) - set(EVENT_TOKENS) or len(set(labels)) != len(labels):
            raise ValueError(f"label_theta requires distinct event tokens, got {labels}")
        if not 0.0 < self.theta_ev <= 1.0:
            raise ValueError(f"theta_ev must be in (0, 1], got {self.theta_ev}")
        if self.tol < 0:
            raise ValueError(f"tol must be >= 0, got {self.tol}")
        bad = set(self.voice_rearm) - set(EVENT_TOKENS)
        if bad:
            raise ValueError(f"voice_rearm contains non-event tokens {sorted(bad)}")


class TwoChunkAggregator:
    """Two-chunk event probability summation with chained refractory clustering."""

    def __init__(
        self,
        order: Sequence[str] = TURN_TOKEN_ORDER,
        params: AggregatorParams = AggregatorParams(),
    ) -> None:
        missing = [e for e in EVENT_TOKENS if e not in order]
        if missing:
            raise ValueError(f"probability column order missing event tokens {missing}")
        self.params = params
        self.idx = {e: list(order).index(e) for e in EVENT_TOKENS}
        self.theta = {e: dict(params.label_theta).get(e, params.theta) for e in EVENT_TOKENS}
        self.reset()

    def reset(self) -> None:
        self.k = 0
        self.prev: Sequence[float] | None = None
        self.anchor: dict[str, int | None] = dict.fromkeys(EVENT_TOKENS)
        self.ref: dict[str, int | None] = dict.fromkeys(EVENT_TOKENS)
        self.voice_since: dict[str, bool] = dict.fromkeys(EVENT_TOKENS, False)

    def _is_open(self, event: str, k: int) -> bool:
        p = self.params
        ref = self.ref[event]
        return (
            self.anchor[event] is not None
            and ref is not None
            and k - ref <= p.tol
            and not (event in p.voice_rearm and self.voice_since[event])
        )

    def step(self, token: str, probs: Sequence[float]) -> tuple[str, str | None]:
        """Consume raw token and 8-way probabilities; return ``(token, rule_or_None)``."""
        if probs is None:
            raise ValueError("probs must not be None")
        p, k = self.params, self.k
        out = CLASS_BACKGROUND.get(token, token)
        cands = []
        for e in EVENT_TOKENS:
            pk = probs[self.idx[e]]
            score = pk + (self.prev[self.idx[e]] if self.prev is not None else 0.0)
            is_open = self._is_open(e, k)
            if score >= self.theta[e] and not is_open:
                cands.append((score, pk, e))
            elif is_open and pk >= p.theta_ev:
                self.ref[e] = k
        if cands:
            chosen = max(cands)[2]
            out = chosen
            self.anchor[chosen] = self.ref[chosen] = k
            self.voice_since[chosen] = False
        if out in VOICE_TOKENS:
            for e in EVENT_TOKENS:
                anchor = self.anchor[e]
                if anchor is not None and k > anchor:
                    self.voice_since[e] = True
        self.prev = probs
        self.k += 1
        if out == token:
            return out, None
        return out, "aggregator_fired" if out in CLASS_BACKGROUND else "aggregator_suppressed"


class TurnStateMachine:
    """Streaming turn-state grammar enforcer with confirmation window and silence timeout."""

    def __init__(
        self,
        k_confirm: int = 2,
        max_silent_chunks: int = 6,
        confirm_extra_chunks: int = 1,
    ) -> None:
        self.k_confirm = int(k_confirm)
        self.max_silent_chunks = int(max_silent_chunks)
        self.confirm_extra_chunks = int(confirm_extra_chunks)
        self.reset()

    def reset(self) -> None:
        self.turn = False
        self.pending = False
        self.n_no_onset = 0
        self.n_since_eager = 0
        self.voice_since_commit = False

    def _commit(self) -> None:
        self.turn = False
        self.pending = False
        self.n_no_onset = 0
        self.n_since_eager = 0
        self.voice_since_commit = False

    def _arm(self) -> None:
        self.pending = True
        self.n_since_eager = 0

    def step(self, token: str) -> tuple[str, str | None]:
        """Consume one aggregated token; return ``(decoded_token, rule_or_None)``."""
        voice = token in VOICE_TOKENS
        if voice:
            self.voice_since_commit = True

        if not self.turn:
            if token == EV_TAKEN:
                self.turn, self.n_no_onset = True, 0
            elif token in (EV_EAGER, EV_TURN_END) and not self.voice_since_commit:
                return BG_SILENT, "orphan_eager_dropped" if token == EV_EAGER else "orphan_turn_end_dropped"
            elif token == EV_RESUMED:
                self.turn, self.n_no_onset = True, 0
                return BG_SPEAK, "resumed_on_floor_idle_as_speak"
            elif token in (EV_EAGER, EV_TURN_END):
                self.turn = True
                if token == EV_EAGER:
                    self._arm()
                else:
                    self._commit()
            return token, None

        if self.pending:
            if voice:
                self.n_no_onset = 0
                self.pending = False
                if token == EV_RESUMED:
                    return EV_RESUMED, None
                return EV_RESUMED, "resumed_written"
            if token == EV_TURN_END:
                self._commit()
                return token, None
            self.n_since_eager += 1
            self.n_no_onset += 1
            if self.n_since_eager >= self.k_confirm + self.confirm_extra_chunks:
                self._commit()
                return EV_TURN_END, "eager_confirm_turn_end"
            if token == EV_EAGER:
                return BG_SILENT, "duplicate_eager_masked"
            return token, None

        if token == EV_EAGER:
            self._arm()
        elif token in (EV_TAKEN, EV_BACKCHANNEL, EV_RESUMED):
            self.n_no_onset = 0
            return BG_SPEAK, "in_turn_event_masked"
        elif token == EV_TURN_END:
            self._commit()
        elif voice:
            self.n_no_onset = 0
        else:
            self.n_no_onset += 1
            if self.max_silent_chunks and self.n_no_onset >= self.max_silent_chunks:
                self._commit()
                return EV_TURN_END, "silence_timeout_turn_end"
        return token, None


class SessionReset(NamedTuple):
    reason: str
    prefix: str
    ctx_chunks: int


class SessionResetPolicy:
    """Soft quiet-boundary reset and hard context-limit reset policy."""

    def __init__(
        self,
        hard_limit: int = HARD_RESET_CHUNKS,
        soft_limit: int = SOFT_RESET_CHUNKS,
        quiet_chunks: int = RESET_QUIET_CHUNKS,
        initial_state: str = BG_SILENT,
    ) -> None:
        if int(hard_limit) <= int(soft_limit):
            raise ValueError(f"hard_limit ({hard_limit}) must exceed soft_limit ({soft_limit})")
        if initial_state not in BACKGROUND_TOKENS:
            raise ValueError(f"initial_state {initial_state!r} must be a background token")
        self.hard_limit = int(hard_limit)
        self.soft_limit = int(soft_limit)
        self.quiet_chunks = int(quiet_chunks)
        self.initial_state = initial_state
        self.ctx_chunks = 0
        self.last_background = initial_state

    def reset(self, initial_state: str | None = None) -> None:
        self.ctx_chunks = 0
        self.last_background = self.initial_state if initial_state is None else initial_state

    def check_after_chunk(
        self,
        raw_token: str,
        floor_idle: bool,
        n_no_onset: int,
    ) -> SessionReset | None:
        """Advance context chunk counter and return ``SessionReset`` if a reset is due."""
        if raw_token in BACKGROUND_TOKENS:
            self.last_background = raw_token
        self.ctx_chunks += 1
        if self.ctx_chunks >= self.hard_limit:
            reason = "hard"
        elif self.ctx_chunks > self.soft_limit and floor_idle and n_no_onset >= self.quiet_chunks:
            reason = "quiet"
        else:
            return None
        due = SessionReset(reason=reason, prefix=self.last_background, ctx_chunks=self.ctx_chunks)
        self.ctx_chunks = 0
        return due


__all__ = [
    "AggregatorParams",
    "BACKGROUND_TOKENS",
    "BG_SILENT",
    "BG_SPEAK",
    "BG_THIRD_PARTY",
    "CLASS_BACKGROUND",
    "DEFAULT_TURN_TOKEN_IDS",
    "DEFAULT_VOICE_REARM",
    "EVENT_TOKENS",
    "EV_BACKCHANNEL",
    "EV_EAGER",
    "EV_RESUMED",
    "EV_TAKEN",
    "EV_TURN_END",
    "HARD_RESET_CHUNKS",
    "RESET_QUIET_CHUNKS",
    "SOFT_RESET_CHUNKS",
    "STATE_IDLE",
    "STATE_PLAYING",
    "SessionReset",
    "SessionResetPolicy",
    "TURN_SLOT_TOKEN",
    "TURN_TOKEN_ORDER",
    "TwoChunkAggregator",
    "TurnStateMachine",
    "VOICE_TOKENS",
]
