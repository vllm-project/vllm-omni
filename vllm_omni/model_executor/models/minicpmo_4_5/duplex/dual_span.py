# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keep up to two salient runs of whole media units before the recent tail."""

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
from heapq import nsmallest
from itertools import accumulate
from typing import Any, TypeVar

_Unit = TypeVar("_Unit")
BUDGET = 800
PAIR_LIMIT = 24
Gaps = list[tuple[int, int]]


@dataclass
class SpanScorer:
    """Rank a unit against past units without inspecting future input."""

    last_seq: int | None = None
    last_score: float = 0.0
    previous_frame: bytes = b""
    visual_history: deque[float] = field(default_factory=lambda: deque(maxlen=64))
    audio_history: deque[float] = field(default_factory=lambda: deque(maxlen=64))

    @staticmethod
    def _rank(value: float, history: deque[float]) -> float:
        rank = sum(1.0 if item < value else 0.5 if item == value else 0.0 for item in history)
        result = rank / len(history) if history and value > 0 else 0.0
        history.append(value)
        return result

    def observe(self, frame: bytes, energy: float) -> tuple[float, float]:
        visual = 0.0
        if frame:
            difference = 0.0
            if len(frame) == len(self.previous_frame):
                difference = sum(abs(a - b) for a, b in zip(frame, self.previous_frame, strict=True)) / len(frame)
            self.previous_frame = frame
            visual = self._rank(difference, self.visual_history)
        return visual, self._rank(energy, self.audio_history)


def score_unit(session: Any, unit: dict) -> None:
    previous = (getattr(session, "model_intermediate_buffer", None) or {}).get("duplex", {})
    observation = previous.get("span_observation")
    if observation is None:
        return
    scorer = getattr(session, "_minicpmo45_span_scorer", None)
    if scorer is None:
        scorer = session._minicpmo45_span_scorer = SpanScorer()
    seq = previous.get("seq")
    if seq is None or scorer.last_seq != seq:
        visual, audio = scorer.observe(*observation)
        scorer.last_score = max(abs(visual - audio), min(visual, audio))
        scorer.last_seq = seq
    unit["score"] = scorer.last_score
    unit["input_seq"] = previous.get("seq")


def choose_gaps(units: list[dict], prefix: int, computed: int, projected: int, low: int) -> Gaps:
    recent = low - prefix - BUDGET - 400
    if recent <= 0 or projected <= low:
        return []
    starts = list(accumulate((u["length"] for u in units), initial=prefix))
    cutoff = bisect_right(starts, computed - recent) - 1
    candidates: dict[tuple[int, int], float] = {}
    stop = cutoff
    for i in reversed(range(cutoff)):
        seq = units[i].get("input_seq")
        if i + 1 < cutoff and (seq is None or units[i + 1].get("input_seq") != seq + 1):
            stop = i + 1
        for budget in (BUDGET, BUDGET // 2):
            j = bisect_right(starts, starts[i] + budget, i + 1, stop + 1) - 1
            if j <= i:
                continue
            top = sorted((u.get("score", 0.0) for u in units[i:j]), reverse=True)[:3]
            candidates[i, j] = sum(top) / 3
    ranked = sorted(candidates, key=lambda span: (-candidates[span], span))
    if not ranked:
        return []

    def pairs():
        lengths = {span: starts[span[1]] - starts[span[0]] for span in ranked}
        smallest = min(lengths.values())
        eligible = [span for span in ranked if lengths[span] + smallest <= BUDGET]
        threshold = candidates[ranked[0]] + 0.10
        for k, a in enumerate(eligible):
            accepted = 0
            for index in range(k + 1, len(eligible)):
                b = eligible[index]
                value = candidates[a] + 0.55 * candidates[b]
                if value <= threshold:
                    break
                if lengths[a] + lengths[b] > BUDGET:
                    continue
                left, right = (a, b) if a < b else (b, a)
                if left[1] >= right[0]:
                    continue
                yield -value, left, right
                accepted += 1
                if accepted == PAIR_LIMIT:
                    break

    choices: list[tuple[tuple[int, int], ...]] = [(a, b) for _, a, b in nsmallest(PAIR_LIMIT, pairs())]
    choices.extend((a,) for a in ranked)
    for spans in choices:
        cursor = prefix
        gaps = []
        for i, j in spans:
            if starts[i] > cursor:
                gaps.append((cursor, starts[i]))
            cursor = starts[j]
        remaining = projected - low - sum(b - a for a, b in gaps)
        end = next((p for p in starts if p >= cursor + max(1, remaining)), None)
        if end is not None and end <= computed and projected - end >= recent:
            return [*gaps, (cursor, end)]
    return []


def partition_units(units: list[_Unit], lengths: list[int], prefix: int, gaps: Gaps) -> tuple[list[_Unit], list[_Unit]]:
    """Split whole units in playback order, including evictions needed for rollback."""
    retained, evicted = [], []
    for unit, length in zip(units, lengths, strict=True):
        end = prefix + length
        if any(prefix < b and a < end for a, b in gaps):
            evicted.append(unit)
        else:
            retained.append(unit)
        prefix = end
    return retained, evicted
