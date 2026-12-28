# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""How a Sophon-Realtime v2 session takes turns and replies, and the options a session may set for itself."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from vllm_omni.model_executor.models.sophon_realtime_v2.reply import ReplyOptions
from vllm_omni.model_executor.models.sophon_realtime_v2.turn import TurnConfig

# Per-session engine options: seconds, clamped into these ranges
ENGINE_RANGES = {
    "long_hold": (0.0, 2.0),
    "twait": (0.3, 90.0),
    "fallback": (0.5, 4.0),
    "vad_k": (1.5, 8.0),
}
ENGINE_FLAGS = ("fill_hist", "fill_once")
# Tools whose result is the answer (direct), and tools after whose call nothing more is said (silent: the client
# speaks for them)
TOOL_LISTS = ("direct_tools", "silent_tools")
MAX_LISTED_TOOLS = 16


def engine_options(values: object, previous: Mapping[str, object] | None = None) -> dict[str, object]:
    """A session's engine options updated from the client's: unknown names and bad values are ignored, numbers are
    clamped."""
    options = dict(previous or {})
    if not isinstance(values, Mapping):
        return options
    for name, (low, high) in ENGINE_RANGES.items():
        value = values.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            options[name] = min(high, max(low, float(value)))
    for name in ENGINE_FLAGS:
        if isinstance(values.get(name), bool):
            options[name] = values[name]
    for key in TOOL_LISTS:
        names = values.get(key)
        if isinstance(names, list):
            options[key] = frozenset(
                name.strip() for name in names[:MAX_LISTED_TOOLS] if isinstance(name, str) and name.strip()
            )
    return options


def is_measure(value: object) -> bool:
    """A number of seconds, milliseconds or a probability as a deployment may set it: finite and not negative. A
    negative lead, for one, would hold a reply in its pacing loop for ever."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


@dataclass
class SophonV2Options:
    """How a v2 session takes turns and replies. Seconds unless named otherwise."""

    language: str = "en"
    voice: str = "chelsie"
    # 3: the six-option turn question, which adds "only the conditions so far" and "talking to someone else"; needed
    # by side_gate
    turn_question_version: int = 1
    # The language the turn question is asked in: the 27B is more decisive with "zh" whatever the conversation's
    # language; "auto" follows the conversation
    turn_question_language: str = "zh"
    # Seconds of silence at which the turn question is asked, and the P(finished) that takes the turn at each
    turn_checks: list[float] = field(default_factory=lambda: [0.2, 0.35, 0.5, 0.8, 1.3, 2.0])
    turn_thresholds: list[float] = field(default_factory=lambda: [0.7, 0.6, 0.5, 0.35, 0.25, 0.15])
    # Silence after which the turn is taken whatever the model says
    fallback: float = 2.0
    # After an utterance of 6 s or more the first sound waits this long: a user who goes on (a question in several
    # sentences) withdraws the reply unheard. Off by default: the released package waits 0.5 s, which made the first
    # sound 0.46 s later and no answer better on 200 BBA questions. A session's engine option long_hold overrides it.
    long_hold: float = 0.0
    # The user's voice over a playing reply needed to stop it
    barge_ms: float = 450.0
    # The user going on within this long after the turn was taken merges the reply back into the utterance
    merge_t: float = 2.0
    # Backchannels and side talk neither stop a reply nor get answered (turn_question_version 3)
    side_gate: bool = False
    think_budget: int = 1600
    # A tool round thinks before it calls; off, the thinker writes the call at once, and is asked again with a
    # thought only if it then calls nothing
    tool_thinking: bool = False
    # Words the first clause needs before it ends at a clause mark: 2 lets a short acknowledgment ("On it.") be said
    # at once
    first_min_words: int = 6
    lead: float = 1.2
    hold_max: float = 3.0
    end_max: float = 8.0

    def with_custom(self, custom: Mapping[str, object]) -> SophonV2Options:
        """These options with a deployment's own values (duplex_session.model_custom_options in the deploy
        config): a name that is not an option, or a value of another type, is refused at startup."""
        values: dict[str, object] = {}
        for name, value in custom.items():
            if name not in OPTION_TYPES:
                raise ValueError(f"sophon_realtime_v2: {name!r} is not an option; known: {sorted(OPTION_TYPES)}")
            kind = OPTION_TYPES[name]
            if kind is list:
                is_valid = isinstance(value, list) and all(is_measure(item) for item in value)
                value = [float(item) for item in value] if is_valid else value
            elif kind is float:
                is_valid = is_measure(value)
                value = float(value) if is_valid else value
            elif kind is int:
                # A count: at least one
                is_valid = isinstance(value, int) and not isinstance(value, bool) and value >= 1
            else:
                is_valid = isinstance(value, kind)
            if not is_valid:
                wanted = {list: "list of numbers from 0 up", float: "number from 0 up", int: "whole number from 1 up"}
                raise ValueError(
                    f"sophon_realtime_v2: option {name!r} needs a {wanted.get(kind, kind.__name__)}, got {value!r}"
                )
            values[name] = value
        options = replace(self, **values)
        if len(options.turn_checks) != len(options.turn_thresholds):
            raise ValueError("sophon_realtime_v2: turn_checks and turn_thresholds need the same length")
        return options

    def turn_config(self) -> TurnConfig:
        return TurnConfig(
            checks=list(self.turn_checks),
            thresholds=list(self.turn_thresholds),
            fallback=self.fallback,
            barge_ms=self.barge_ms,
            merge_t=self.merge_t,
            side_gate=self.side_gate and self.turn_question_version == 3,
        )

    def reply_options(self) -> ReplyOptions:
        return ReplyOptions(
            think_budget=self.think_budget,
            tool_thinking=self.tool_thinking,
            first_min_words=self.first_min_words,
            lead=self.lead,
            hold_max=self.hold_max,
            end_max=self.end_max,
        )


# The options a deployment may set, and the type each takes
OPTION_TYPES: dict[str, type] = {
    "language": str,
    "voice": str,
    "turn_question_version": int,
    "turn_question_language": str,
    "turn_checks": list,
    "turn_thresholds": list,
    "fallback": float,
    "long_hold": float,
    "barge_ms": float,
    "merge_t": float,
    "side_gate": bool,
    "think_budget": int,
    "tool_thinking": bool,
    "first_min_words": int,
    "lead": float,
    "hold_max": float,
    "end_max": float,
}
