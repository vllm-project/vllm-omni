# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil

from .workload import CUE_START_MS, PERIODS_MS, RADIUS, Point, Trial


@dataclass(frozen=True)
class Click:
    trial: int
    at_ms: int
    x: int
    y: int

    def hits(self, point: Point) -> bool:
        return abs(self.x - point[0]) <= RADIUS and abs(self.y - point[1]) <= RADIUS


def _cue_metrics(n: int, latencies: list[int]) -> dict[str, int | float | None]:
    values = sorted(latencies)
    return {
        "missed_cues": n - len(values),
        "cue_miss_rate": (n - len(values)) / n,
        "cue_to_correct_p50_ms": values[ceil(0.5 * len(values)) - 1] if values else None,
        "cue_to_correct_p95_ms": values[ceil(0.95 * len(values)) - 1] if values else None,
    }


def score(trials: list[Trial], period_ms: int, clicks: list[Click]) -> dict[str, object]:
    """Score a chronological click trace against the full scheduled trial list."""
    if type(period_ms) is not int or period_ms not in PERIODS_MS:
        raise ValueError("period_ms must be 200 or 250")
    swaps = {t.pair: (t.bright, t.dim, t.width_ms, t.mirrored) for t in trials if t.symbol == "swap"}
    controls = {t.pair: (t.bright, t.dim, t.width_ms, t.mirrored) for t in trials if t.symbol != "swap"}
    if not swaps or swaps != controls or len(trials) != 2 * len(swaps):
        raise ValueError("expected one swap and one control per pair")

    first: dict[int, Click] = {}
    last_ms = -1
    late = 0
    for click in clicks:
        if any(type(v) is not int for v in (click.trial, click.at_ms, click.x, click.y)):
            raise ValueError("click fields must be integers")
        if not 0 <= click.trial < len(trials):
            raise ValueError("unknown trial")
        if click.at_ms < last_ms or click.at_ms < click.trial * period_ms:
            raise ValueError("clicks must be chronological and cannot precede their trial")
        last_ms = click.at_ms
        if click.at_ms >= (click.trial + 1) * period_ms:
            late += 1
        else:
            first.setdefault(click.trial, click)

    hits: list[int] = []
    cue_counts = Counter(t.width_ms for t in trials if t.symbol == "swap")
    control_counts = Counter(t.symbol for t in trials if t.symbol != "swap")
    latencies: dict[int, list[int]] = defaultdict(list)
    switches = Counter[str]()
    correct = Counter[int]()
    visible_hits = early = 0
    for i, trial in enumerate(trials):
        if i not in first:
            continue
        click = first[i]
        offset = click.at_ms - i * period_ms
        swap = trial.symbol == "swap"
        if not swap and click.hits(trial.dim):
            switches[trial.symbol] += 1
        if offset < CUE_START_MS:
            early += 1
            continue
        if not click.hits(trial.dim if swap else trial.bright):
            continue
        hits.append(click.at_ms)
        correct[trial.pair] += 1
        if swap:
            latencies[trial.width_ms].append(offset - CUE_START_MS)
            visible_hits += int(trial.visible(offset))

    duration = len(trials) * period_ms
    windows = [bisect_left(hits, t + 5000) - bisect_left(hits, t) for t in range(0, duration - 5000 + 1, 1000)]
    successes = [ms for values in latencies.values() for ms in values]
    false_switches = sum(switches.values())
    pairs = len(swaps)
    return {
        "trials": len(trials),
        "duration_ms": duration,
        "correct": len(hits),
        "correct_per_s": len(hits) * 1000 / duration,
        "windows_5s": len(windows),
        "windows_4_to_5_hz": sum(20 <= n <= 25 for n in windows),
        "pairs": pairs,
        "pair_accuracy": sum(n == 2 for n in correct.values()) / pairs,
        "control_failures": pairs - (len(hits) - len(successes)),
        "false_switches": false_switches,
        "false_switch_rate": false_switches / pairs,
        "controls_by_symbol": {
            symbol: {"trials": n, "false_switches": switches[symbol], "false_switch_rate": switches[symbol] / n}
            for symbol, n in sorted(control_counts.items())
        },
        **_cue_metrics(pairs, successes),
        "cues_by_width_ms": {
            str(width): {"trials": n, **_cue_metrics(n, latencies[width])} for width, n in sorted(cue_counts.items())
        },
        "timeouts": len(trials) - len(first),
        "premature": early,
        "late_clicks": late,
        "ignored_retries": len(clicks) - late - len(first),
        "correct_while_visible": visible_hits,
        "correct_after_cue": len(successes) - visible_hits,
    }
