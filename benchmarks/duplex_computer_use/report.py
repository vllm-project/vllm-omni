# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Aggregate trials into one result per path, and results into one table."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from benchmarks.duplex_computer_use.episode import AFTER_END, CORRECTION, FIRST, FOLLOW_UP, HIT, KINDS

if TYPE_CHECKING:
    from benchmarks.duplex_computer_use.paths import ToolTrace

_MIN_FOR_P95 = 20


def percentile(values: Sequence[float], q: float) -> float | None:
    ordered = sorted(values)
    return ordered[math.ceil(q * len(ordered)) - 1] if ordered else None


def aggregate(
    trials: Sequence[Mapping[str, object]], *, follow_ups: tuple[int, int], tool_trace: ToolTrace | None = None
) -> dict[str, object]:
    """Score finished and failed trials alike: a target a failed trial never reached is a miss."""
    per_trial = {FIRST: 1, FOLLOW_UP: sum(follow_ups), CORRECTION: 1}
    summary: dict[str, object] = {
        "trials": len(trials),
        "failed_trials": sum(bool(trial.get("failure")) for trial in trials),
        "kinds": {
            kind: _summarize_kind([_of_kind(trial, kind) for trial in trials], expected_per_trial=per_trial[kind])
            for kind in KINDS
        },
    }
    rows = [row for trial in trials for row in trial["trace"]]
    clicks = [row for row in rows if row["kind"] == "click" and row["outcome"] != AFTER_END]
    ages = [row["unit_frame_age_s"] for row in clicks if "unit_frame_age_s" in row]
    summary["clicks"] = {
        "total": len(clicks),
        "outcomes": dict(sorted(Counter(row["outcome"] for row in clicks).items())),
        "with_known_frame": len(ages),
        "frame_age_p50_s": percentile(ages, 0.5),
        "made_on_an_older_layout": sum(
            "unit_frame_layout" in row and row["unit_frame_layout"] != row["layout"] for row in clicks
        ),
    }
    summary["unusable_actions"] = sum(row["kind"] == "unusable_action" for row in rows)
    summary["reprompts"] = sum(row["kind"] == "reprompt" for row in rows)
    summary["errors"] = sum(
        row["kind"] in {"client_error", "planner_error", "request_unanswered"}
        or (row["kind"] == "server_event" and row["event"].get("type") == "error")
        for row in rows
    )
    if tool_trace is not None:
        calls = [row for row in rows if "call_id" in row and row["kind"] in ("click", "unusable_action")]
        summary["tool_trace"] = {
            "calls": len(calls),
            "results_sent": sum("result_sent_at_s" in row for row in calls),
            "rejected": sum(row["kind"] == "unusable_action" for row in calls),
            "verified_silent_hits": sum(_verified_silent_hits(trial) for trial in trials)
            if tool_trace == "ordered"
            else None,
        }
    return summary


def _verified_silent_hits(trial: Mapping[str, object]) -> int:
    """Count ordered hits within one session. Layout and call IDs may recur across sessions."""
    silent = {target["layout"] for target in _of_kind(trial, FOLLOW_UP)}
    replied_layouts = set()
    first_sends = {}
    arrivals = {}
    verified = 0
    for index, row in enumerate(trial["trace"]):
        if row["kind"] == "tool_result_sent":
            if row["moved_to_layout"] is not None:
                replied_layouts.add(row["moved_to_layout"])
        elif row["kind"] == "frame_sent":
            layout = row["layout"]
            first_sends.setdefault(layout, index if layout in replied_layouts else None)
        elif row["kind"] == "tool_call_received":
            arrivals.setdefault(row["for_call_id"], index)
        elif row["kind"] in ("click", "unusable_action") and "call_id" in row:
            arrived = arrivals.pop(row["call_id"], None)
            if arrived is None or row["kind"] != "click" or row["outcome"] != HIT:
                continue
            layout = row["layout"]
            sent = first_sends.get(layout)
            if layout in silent and sent is not None and sent < arrived:
                verified += 1
    return verified


def _of_kind(trial: Mapping[str, object], kind: str) -> list[Mapping[str, object]]:
    return [target for target in trial["opportunities"] if target["kind"] == kind]


def _summarize_kind(trials: Sequence[Sequence[Mapping[str, object]]], *, expected_per_trial: int) -> dict[str, object]:
    targets = [target for trial in trials for target in trial]
    expected = len(trials) * expected_per_trial
    hits = [target for target in targets if target["hit"]]
    latencies = [target["closed_at"] - target["opened_at"] for target in hits]
    first_right = [sum(target["clicks"][:1] == [HIT] for target in trial) / expected_per_trial for trial in trials]
    ranked = [*latencies, *[math.inf] * (expected - len(hits))]
    frame_waits = [
        target["first_frame_at"] - target["opened_at"]
        for target in targets
        if target["kind"] == FOLLOW_UP and target["first_frame_at"] is not None
    ]
    return {
        "targets": expected,
        "hits": len(hits),
        "misses": expected - len(hits),
        "first_click_right": sum(first_right) / len(trials) if trials else None,
        "first_click_right_ci95": _interval(first_right),
        "clicks_per_target": sum(len(target["clicks"]) for target in targets) / expected if expected else None,
        "hit_latency_mean_s": sum(latencies) / len(latencies) if latencies else None,
        "hit_latency_p50_s": percentile(latencies, 0.5),
        "hit_latency_p95_s": percentile(latencies, 0.95) if len(latencies) >= _MIN_FOR_P95 else None,
        "time_to_hit_p50_s": _finite(percentile(ranked, 0.5)),
        "screen_change_to_frame_p50_s": percentile(frame_waits, 0.5),
    }


def _finite(value: float | None) -> float | None:
    """JSON has no infinity; None means that at least half the targets were missed."""
    return None if value is None or math.isinf(value) else value


def _interval(per_trial: Sequence[float]) -> list[float] | None:
    """95% Wilson interval. A session counts once, because its targets are not independent."""
    count = len(per_trial)
    if count < 2:
        return None
    z = 1.96
    share = sum(per_trial) / count
    middle = share + z * z / (2 * count)
    spread = z * math.sqrt(share * (1 - share) / count + z * z / (4 * count * count))
    return [max(0.0, (middle - spread) / (1 + z * z / count)), min(1.0, (middle + spread) / (1 + z * z / count))]


def session_overlap(trials: Sequence[Mapping[str, object]], concurrency: int) -> dict[str, object]:
    """Measure live client streams, excluding connection setup, teardown and gaps between waves."""
    events = []
    for trial in trials:
        times = {
            r["kind"]: r["at_s"] for r in trial["trace"] if r["kind"] in ("microphone_started", "session_stopping")
        }
        if len(times) == 2 and times["session_stopping"] > times["microphone_started"]:
            events.extend([(times["microphone_started"], 1), (times["session_stopping"], -1)])
    active = peak = 0
    busy = full = previous = 0.0
    for now, delta in sorted(events):
        if active:
            busy += now - previous
        if active == concurrency:
            full += now - previous
        active += delta
        peak = max(peak, active)
        previous = now
    return {
        "measured_sessions": len(events) // 2,
        "peak_sessions": peak,
        "active_s": busy,
        "at_requested_concurrency_s": full,
        "at_requested_concurrency_fraction": full / busy if busy else None,
    }


def markdown(results: Sequence[Mapping[str, object]]) -> str:
    """One row per path and kind of target. Every latency stands next to its hit count."""
    lines = [
        "| Path | Next action comes from | Target | Hit | First click right (95% CI) | Clicks per target "
        "| Time to hit, P50 of all targets | Hit latency mean / P50 / P95 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def label(config):
        name = config["path"]
        return f"{name} (C={config['concurrency']})" if config.get("concurrency", 1) > 1 else name

    for result in results:
        config, summary = result["config"], result["summary"]
        for kind, row in summary["kinds"].items():
            interval = row["first_click_right_ci95"]
            interval_text = f" ({interval[0]:.0%} to {interval[1]:.0%})" if interval else ""
            p50 = row["time_to_hit_p50_s"]
            lines.append(
                f"| {label(config)} | {config['follow_up_trigger']} | {kind.replace('_', ' ')} "
                f"| {row['hits']}/{row['targets']} | {row['first_click_right']:.0%}{interval_text} "
                f"| {row['clicks_per_target']:.1f} "
                f"| {f'{p50:.2f} s' if p50 is not None else '> ' + format(config['timeout_s'], 'g') + ' s'} "
                f"| {' / '.join(_seconds(row[f'hit_latency_{name}_s']) for name in ('mean', 'p50', 'p95'))} |"
            )
    lines += [
        "",
        "| Path | Clicks | Outcomes | Unusable replies | Re-prompts | Errors | Failed trials "
        "| Clicks tied to a frame | Frame age P50 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for result in results:
        summary, clicks = result["summary"], result["summary"]["clicks"]
        outcomes = ", ".join(f"{name.replace('_', ' ')} {count}" for name, count in clicks["outcomes"].items())
        lines.append(
            f"| {label(result['config'])} | {clicks['total']} | {outcomes or '-'} | {summary['unusable_actions']} "
            f"| {summary['reprompts']} | {summary['errors']} | {summary['failed_trials']}/{summary['trials']} "
            f"| {clicks['with_known_frame']} | {_seconds(clicks['frame_age_p50_s'])} |"
        )
    for result in results:
        trace = result["summary"].get("tool_trace")
        if trace and result["config"]["path"] == "native-tools" and trace.get("verified_silent_hits") is not None:
            targets = result["summary"]["kinds"][FOLLOW_UP]["targets"]
            if not trace["calls"]:
                lines.append(
                    f"\n{label(result['config'])}: no click tool calls recorded, 0/{targets} verified silent hits."
                )
                continue
            lines.append(
                f"\n{label(result['config'])}: {trace['results_sent']}/{trace['calls']} tool results sent, "
                f"{trace['rejected']} rejected calls, {trace['verified_silent_hits']}/{targets} silent targets "
                "hit after sending the tool result and then the first frame of the moved layout."
            )
    return "\n".join(lines) + "\n"


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f} s"
