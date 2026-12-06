# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare complete paired prefixes without dropping unanswered questions."""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import statistics
from pathlib import Path

from benchmarks.qwen3_omni.history_policy.data import SEED, write_json


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * probability) - 1)]


def service_throughput(cohort: dict) -> dict:
    """Include admission, answers and teardown, excluding client import time."""
    sessions = cohort.get("sessions", [])
    elapsed = max(s["ended"] for s in sessions) - min(s["started"] for s in sessions) if sessions else 0
    completed = sum(s["turns"] for s in sessions)
    return {
        "service_wall_s": elapsed,
        "completed_turns": completed,
        "qps": completed / elapsed if elapsed > 0 else None,
    }


def processing_throughput(rows: list[dict]) -> dict:
    """Completed QA per union of active answer intervals, including failures.

    Real-clock video waiting is excluded. Concurrent intervals are merged,
    never summed. This is processing efficiency at the fixed offered load,
    not a measurement of saturated server capacity.
    """
    intervals = sorted(
        (row["started"], row["ended"])
        for row in rows
        if row.get("event") in ("turn", "failure")
        and isinstance(row.get("started"), (int, float))
        and isinstance(row.get("ended"), (int, float))
        and row["ended"] >= row["started"]
    )
    active = 0.0
    end = float("-inf")
    for start, stop in intervals:
        active += max(0.0, stop - max(start, end))
        end = max(end, stop)
    completed = sum(row.get("event") == "turn" for row in rows)
    return {
        "active_answer_wall_s": active,
        "completed_turns": completed,
        "qps": completed / active if active else None,
    }


def input_token_counts(directory: Path) -> dict:
    """Join engine-expanded foreground input lengths to actual questions."""
    rows = read_jsonl(directory / "results.jsonl")
    observed = [r for p in directory.glob("observe-*.jsonl") for r in read_jsonl(p) if r["event"] == "foreground_input"]
    result = {}
    for turn in (r for r in rows if r["event"] == "turn"):
        values = [
            r
            for r in observed
            if r.get("session_id") == turn["session_id"]
            and turn["started"] <= r["mono"] <= turn["ended"]
            and r.get("input_tokens") is not None
        ]
        result[turn["video_id"], turn["question_id"]] = (
            min(values, key=lambda r: r["mono"])["input_tokens"] if values else None
        )
    return result


def delivery_audit(directory: Path) -> dict:
    path = directory / "client-settings.json"
    settings = json.loads(path.read_text()) if path.exists() else {}
    if settings.get("clock") != "realtime":
        return {"clock": settings.get("clock", "replay"), "passed": True}
    cohort = json.loads((directory / "cohort.json").read_text())
    turns = [r for r in read_jsonl(directory / "results.jsonl") if r["event"] == "turn"]
    frame_late = max((s.get("max_frame_lateness_ms", float("inf")) for s in cohort["sessions"]), default=0)
    ack_late = max((s.get("max_frame_ack_lateness_ms", float("inf")) for s in cohort["sessions"]), default=0)
    question_late = max((r.get("question_lateness_ms", float("inf")) for r in turns), default=0)
    return {
        "clock": "realtime",
        "max_frame_lateness_ms": frame_late,
        "max_frame_ack_lateness_ms": ack_late,
        "max_question_lateness_ms": question_late,
        "passed": max(frame_late, ack_late, question_late) <= 1000,
    }


def observations(directory: Path) -> dict:
    rows = [row for path in directory.glob("observe-*.jsonl") for row in read_jsonl(path)]
    session_ids = {row["session_id"] for row in read_jsonl(directory / "results.jsonl") if row["event"] == "session"}
    requests = {row["request_id"]: row.get("session_id") for row in rows if row["event"] == "port_submit_started"}
    rows = [
        row
        for row in rows
        if row.get("session_id", requests.get(row.get("request_id"))) in session_ids
        or row["event"] in ("observer_closed", "observer_loaded")
    ]
    prepared = [row for row in rows if row["event"] == "aux_prepared"]
    completed = [row for row in rows if row["event"] == "aux_completed"]
    applications = [row for row in rows if row["event"] == "summary_apply"]
    repeated = collections.Counter(
        (row.get("session_id"), row["source_key"], row["text_sha256"])
        for row in applications
        if not row["accepted"] and row.get("finish_reason") == "length"
    )
    repeated_sources = collections.Counter(
        (row.get("session_id"), row["source_key"])
        for row in applications
        if not row["accepted"] and row.get("finish_reason") == "length"
    )
    states = [row["state"] for row in rows if isinstance(row.get("state"), dict)]
    used = [
        row
        for row in rows
        if row["event"] == "foreground_built" and (row["summary_used"] or row["visual_summaries_used"])
    ]
    used_hashes = {(r.get("session_id"), h) for r in used for h in r.get("memory_sha256", [])}
    progress = {}
    for identity in sorted(session_ids):
        own = [r for r in rows if r.get("session_id") == identity]
        snapshots = [r for r in own if isinstance(r.get("state"), dict)]
        progress[identity] = {
            "accepted": sum(r["accepted"] for r in own if r["event"] == "summary_apply"),
            "foreground_prompts_using_memory": sum(r in used for r in own),
            "last_state": snapshots[-1]["state"] if snapshots else None,
            "max_visual_backlog": max(
                (r["state"]["visual_inputs"] - r["state"]["visual_covered"] for r in snapshots), default=0
            ),
        }
    return {
        "session_progress": progress,
        "prepared": len(prepared),
        "submitted": sum(row["event"] == "port_submit_started" and "auxiliary-" in row["request_id"] for row in rows),
        "submission_returned": sum(
            row["event"] == "port_submit_returned" and "auxiliary-" in row["request_id"] for row in rows
        ),
        "completed": len(completed),
        "accepted": sum(row["accepted"] for row in applications),
        "rejected": sum(not row["accepted"] for row in applications),
        "truncated": sum(row.get("finish_reason") == "length" for row in applications),
        "cancelled_or_incomplete": sum(row["event"] == "aux_cleanup" and not row["completed"] for row in rows),
        "preparation_cancelled": sum(row["event"] == "aux_preparation_cancelled" for row in rows),
        "failed": sum(row["event"] in ("aux_error", "aux_preparation_error") for row in rows),
        "retries": sum(row["event"] == "aux_retry" for row in rows),
        "proposals": sum(row["event"] == "work_proposed" and row.get("proposal_key") is not None for row in rows),
        "planned_input_tokens": sum(row.get("planned_input_tokens") or 0 for row in prepared),
        "completed_input_tokens": sum(row["input_tokens"] for row in completed)
        if all(row["input_tokens"] is not None for row in completed)
        else None,
        "completed_output_tokens": sum(row["output_tokens"] for row in completed)
        if all(row["output_tokens"] is not None for row in completed)
        else None,
        "completed_input_tokens_unknown_requests": sum(row["input_tokens"] is None for row in completed),
        "completed_output_tokens_unknown_requests": sum(row["output_tokens"] is None for row in completed),
        "cancelled_token_cost": None,
        "foreground_prompts_using_memory": len(used),
        "accepted_batches_used_directly": sum(
            row["accepted"] and (row.get("session_id"), row.get("memory_sha256")) in used_hashes for row in applications
        ),
        "max_identical_truncated_rejections": max(repeated.values(), default=0),
        "max_source_truncated_rejections": max(repeated_sources.values(), default=0),
        "max_visual_backlog": max((s["visual_inputs"] - s["visual_covered"] for s in states), default=0),
        "max_oldest_uncovered_age_s": max((s.get("oldest_uncovered_age_s", 0) for s in states), default=0),
        "max_proposal_wait_s": max((r.get("proposal_wait_s") or 0 for r in prepared), default=0),
        "minimum_token_headroom": min(
            (r["token_headroom"] for r in rows if r.get("token_headroom") is not None), default=None
        ),
        "minimum_visual_slot_headroom": min(
            (s["visual_slot_headroom"] for s in states if "visual_slot_headroom" in s), default=None
        ),
        "visual_omissions": max((s["visual_omissions"] for s in states), default=0),
        "dialogue_omissions": max((s["dialogue_omissions"] for s in states), default=0),
        "foreground_context_omissions": sum(
            r.get("context_messages_omitted") or 0 for r in rows if r["event"] == "foreground_built"
        ),
        "observer_dropped": sum(row.get("dropped", 0) for row in rows if row["event"] == "observer_closed"),
        "observation_files": len(list(directory.glob("observe-*.jsonl"))),
    }


def quality_group(case: dict, question: dict) -> str:
    if case["subset"] == "sqa":
        return "conversation_memory"
    return {"working memory": "current_visual", "episodic memory": "visual_memory"}.get(question["ability"], "other")


def context_audit(directory: Path) -> dict:
    """Match owner-loop prompt snapshots to actual client question intervals."""
    turns = [r for r in read_jsonl(directory / "results.jsonl") if r["event"] == "turn"]
    contexts = [
        r for p in directory.glob("observe-*.jsonl") for r in read_jsonl(p) if r["event"] == "foreground_context"
    ]
    missing, future = [], []
    for turn in turns:
        rows = [
            r
            for r in contexts
            if r.get("session_id") == turn["session_id"] and turn["started"] <= r["mono"] <= turn["ended"]
        ]
        identity = [turn["video_id"], turn["question_id"]]
        if not rows:
            missing.append(identity)
        if any(max(r["frame_times"], default=-1) > turn["time_s"] for r in rows):
            future.append(identity)
    return {
        "turns": len(turns),
        "unobserved": missing,
        "future_frame_contexts": future,
        "passed": bool(turns) and not missing and not future,
    }


def segmented_latency(pairs: list[tuple[dict, dict]], directory: Path) -> dict:
    accepted = {}
    for path in directory.glob("observe-*.jsonl"):
        for row in read_jsonl(path):
            if row["event"] == "summary_apply" and row["accepted"]:
                identity = row["session_id"]
                accepted[identity] = min(accepted.get(identity, float("inf")), row["mono"])
    groups = collections.defaultdict(list)
    for before, after in pairs:
        groups[("early", "middle", "late")[min(2, int(after["time_s"] // 200))]].append((before, after))
        phase = (
            "after_first_summary"
            if accepted.get(after["session_id"], float("inf")) <= after["started"]
            else "before_first_summary"
        )
        groups[phase].append((before, after))
    return {
        name: {
            "questions": len(values),
            **{
                f"{metric}_p{int(p * 100)}": {
                    "baseline": percentile([a[metric] for a, _ in values], p),
                    "candidate": percentile([b[metric] for _, b in values], p),
                }
                for metric in ("ttft_ms", "ttfp_ms", "e2e_ms")
                for p in (0.5, 0.95)
                if all(isinstance(r.get(metric), (int, float)) for pair in values for r in pair)
            },
        }
        for name, values in groups.items()
    }


def freeze_prefixes(manifest: dict, baseline_directories: list[Path]) -> dict:
    cutoffs = {case["id"]: case["horizon_s"] for case in manifest["cases"]}
    for directory in baseline_directories:
        for row in read_jsonl(directory / "results.jsonl"):
            if row["event"] != "failure":
                continue
            if row["status"] != "capacity" or row.get("time_s") is None:
                raise ValueError(f"Baseline has a non-capacity failure: {directory}/{row['video_id']}")
            cutoffs[row["video_id"]] = min(cutoffs[row["video_id"]], row["time_s"])
    result = {}
    for case in manifest["cases"]:
        legal = [q for q in case["questions"] if q["time_s"] < cutoffs[case["id"]]]
        result[case["id"]] = {
            "horizon_s": legal[-1]["time_s"] + 0.000001 if legal else 0.0,
            "question_ids": [q["id"] for q in legal],
            "capacity_time_s": cutoffs[case["id"]],
            "status": "comparable" if legal else "no_question_before_capacity",
        }
    return result


def bootstrap_ratio(by_video: dict[str, list[tuple[int, int]]], repeats: int = 10000) -> dict:
    values = list(by_video.values())
    baseline = sum(a for pairs in values for a, _ in pairs)
    candidate = sum(b for pairs in values for _, b in pairs)
    total = sum(map(len, values))
    if not total or not baseline:
        return {
            "questions": total,
            "baseline_accuracy": baseline / total if total else None,
            "candidate_accuracy": candidate / total if total else None,
            "ratio": None,
            "ci95": None,
        }
    rng = random.Random(SEED)
    samples, undefined = [], 0
    totals = [(sum(a for a, _ in pairs), sum(b for _, b in pairs)) for pairs in values]
    for _ in range(repeats):
        selected = rng.choices(totals, k=len(totals))
        before, after = sum(a for a, _ in selected), sum(b for _, b in selected)
        if before:
            samples.append(after / before)
        else:
            undefined += 1
    return {
        "questions": total,
        "videos": len(values),
        "baseline_accuracy": baseline / total,
        "candidate_accuracy": candidate / total,
        "ratio": candidate / baseline,
        # Missing intervals FAIL the quality gates in compare() and report.py.
        # Do not discard undefined draws and manufacture a narrow interval.
        "ci95": [percentile(samples, 0.025), percentile(samples, 0.975)] if not undefined else None,
        "undefined_bootstrap_samples": undefined,
    }


def pooled_quality(manifest: dict, pairs: list[tuple[Path, Path]], prefixes: dict) -> dict:
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for baseline_directory, candidate_directory in pairs:
        baseline = {
            (r["video_id"], r["question_id"]): r
            for r in read_jsonl(baseline_directory / "results.jsonl")
            if r["event"] == "turn"
        }
        candidate = {
            (r["video_id"], r["question_id"]): r
            for r in read_jsonl(candidate_directory / "results.jsonl")
            if r["event"] == "turn"
        }
        for case in manifest["cases"]:
            for question in case["questions"]:
                if question["id"] not in prefixes[case["id"]]["question_ids"]:
                    continue
                identity = case["id"], question["id"]
                b, c = baseline.get(identity), candidate.get(identity)
                groups[quality_group(case, question)][case.get("source_group", case["id"])].append(
                    (
                        int(b is not None and b["parsed"] == question["answer"]),
                        int(c is not None and c["parsed"] == question["answer"]),
                    )
                )
    return {name: bootstrap_ratio(values) for name, values in groups.items()}


def compare(manifest: dict, baseline_directory: Path, candidate_directory: Path, prefixes: dict | None = None) -> dict:
    baseline_rows, candidate_rows = (
        read_jsonl(baseline_directory / "results.jsonl"),
        read_jsonl(candidate_directory / "results.jsonl"),
    )
    if prefixes is None:
        prefixes = freeze_prefixes(manifest, [baseline_directory])
    baseline = {(row["video_id"], row["question_id"]): row for row in baseline_rows if row["event"] == "turn"}
    candidate = {(row["video_id"], row["question_id"]): row for row in candidate_rows if row["event"] == "turn"}
    paired, missing_baseline, missing_candidate = [], [], []
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    after_window = collections.defaultdict(list)
    tail_responses = collections.defaultdict(list)
    settings = json.loads((candidate_directory / "client-settings.json").read_text())
    evaluate_tail = not settings.get("prefixes")
    for case in manifest["cases"]:
        prefix_ids = set(prefixes[case["id"]]["question_ids"])
        for question in case["questions"]:
            identity = case["id"], question["id"]
            group = quality_group(case, question)
            b, c = baseline.get(identity), candidate.get(identity)
            if question["id"] not in prefix_ids:
                if evaluate_tail:
                    after_window[group].append(int(c is not None and c["parsed"] == question["answer"]))
                    if c is not None:
                        tail_responses[group].append(c)
                continue
            if b is None:
                missing_baseline.append(identity)
            if c is None:
                missing_candidate.append(identity)
            groups[group][case.get("source_group", case["id"])].append(
                (
                    int(b is not None and b["parsed"] == question["answer"]),
                    int(c is not None and c["parsed"] == question["answer"]),
                )
            )
            if b is not None and c is not None:
                paired.append((b, c))
    quality = {name: bootstrap_ratio(values) for name, values in groups.items()}
    performance = {}
    for metric in ("ttft_ms", "ttfp_ms", "e2e_ms"):
        before, after = [b.get(metric) for b, _ in paired], [c.get(metric) for _, c in paired]
        complete = bool(before) and all(isinstance(value, (int, float)) and value >= 0 for value in before + after)
        for probability in (0.5, 0.95):
            b = percentile(before, probability) if complete else None
            c = percentile(after, probability) if complete else None
            performance[f"{metric}_p{int(probability * 100)}"] = {
                "baseline": b,
                "candidate": c,
                "ratio": c / b if b and c is not None else None,
            }
    settings_before = json.loads((baseline_directory / "client-settings.json").read_text())
    if settings.get("clock", "replay") != settings_before.get("clock", "replay"):
        raise ValueError("Cannot compare fast replay with real-clock delivery")
    realtime = settings.get("clock") == "realtime"
    legal_questions = {(case["id"], q) for case in manifest["cases"] for q in prefixes[case["id"]]["question_ids"]}
    for name, directory, rows in (
        ("baseline", baseline_directory, baseline_rows),
        ("candidate", candidate_directory, candidate_rows),
    ):
        cohort = json.loads((directory / "cohort.json").read_text())
        performance.setdefault("qps", {})[name] = (
            processing_throughput([r for r in rows if (r.get("video_id"), r.get("question_id")) in legal_questions])[
                "qps"
            ]
            if realtime
            else service_throughput(cohort)["qps"]
        )
    b, c = performance["qps"]["baseline"], performance["qps"]["candidate"]
    performance["qps"]["ratio"] = b / c if c else None  # All ratios below one mean improvement.
    observation = observations(candidate_directory)
    causal = {"baseline": context_audit(baseline_directory), "candidate": context_audit(candidate_directory)}
    delivery = {"baseline": delivery_audit(baseline_directory), "candidate": delivery_audit(candidate_directory)}
    required_groups = {"current_visual", "visual_memory", "conversation_memory"}
    quality_pass = required_groups <= quality.keys() and all(
        quality[name]["ci95"] is not None and quality[name]["ci95"][0] >= 0.90 for name in required_groups
    )
    ratios = [value["ratio"] for value in performance.values()]
    performance_pass = bool(paired) and all(ratio is not None and ratio < 1.0 for ratio in ratios)
    reliability_pass = (
        not missing_baseline
        and not missing_candidate
        and json.loads((candidate_directory / "cohort.json").read_text())["passed"]
        and all(row["status"] == "capacity" for row in baseline_rows if row["event"] == "failure")
        and bool(observation["accepted"])
        and bool(observation["foreground_prompts_using_memory"])
        and observation["max_source_truncated_rejections"] < 2
        and not observation["visual_omissions"]
        and not observation["dialogue_omissions"]
        and not observation["foreground_context_omissions"]
        and not observation["observer_dropped"]
        and all(value["passed"] for value in causal.values())
        and all(value["passed"] for value in delivery.values())
    )
    input_before, input_after = input_token_counts(baseline_directory), input_token_counts(candidate_directory)
    token_pairs = [
        {
            "video_id": b["video_id"],
            "question_id": b["question_id"],
            "baseline": input_before.get((b["video_id"], b["question_id"])),
            "candidate": input_after.get((b["video_id"], b["question_id"])),
        }
        for b, _ in paired
    ]
    token_complete = bool(token_pairs) and all(
        r["baseline"] is not None and r["candidate"] is not None for r in token_pairs
    )
    before_tokens = sum(r["baseline"] for r in token_pairs) if token_complete else None
    after_tokens = sum(r["candidate"] for r in token_pairs) if token_complete else None
    return {
        "clock": settings.get("clock", "replay"),
        "throughput_scope": "completed_QA_per_active_answer_interval_union"
        if realtime
        else "complete_service_envelope",
        "input_tokens": {
            "per_turn": token_pairs,
            "complete": token_complete,
            "baseline_sum": before_tokens,
            "candidate_sum": after_tokens,
            "reduction_ratio": 1 - after_tokens / before_tokens if before_tokens else None,
        },
        "paired_turns": len(paired),
        "videos_without_comparable_questions": [name for name, value in prefixes.items() if not value["question_ids"]],
        "missing_baseline": missing_baseline,
        "missing_candidate": missing_candidate,
        "quality": quality,
        "performance": performance,
        "observation": observation,
        "context_audit": causal,
        "delivery_audit": delivery,
        "segments": segmented_latency(paired, candidate_directory),
        "late_half": {
            "questions": sum(q["time_s"] >= 300 for case in manifest["cases"] for q in case["questions"])
            if evaluate_tail
            else 0,
            "correct": sum(c["parsed"] == c["answer"] for c in candidate.values() if c["time_s"] >= 300)
            if evaluate_tail
            else 0,
        },
        "post_window": {
            name: {
                "questions": len(values),
                "answered": len(tail_responses[name]),
                "accuracy": statistics.mean(values),
                "latency": {
                    f"{metric}_p{int(p * 100)}": percentile(
                        [r[metric] for r in tail_responses[name] if r.get(metric) is not None], p
                    )
                    for metric in ("ttft_ms", "ttfp_ms", "e2e_ms")
                    for p in (0.5, 0.95)
                },
            }
            for name, values in after_window.items()
        },
        "output": {
            "baseline_characters": sum(len(b["pred"]) for b, _ in paired),
            "candidate_characters": sum(len(c["pred"]) for _, c in paired),
            "baseline_audio_ms": sum(b["played_ms"] for b, _ in paired),
            "candidate_audio_ms": sum(c["played_ms"] for _, c in paired),
        },
        "gates": {"reliability": reliability_pass, "quality": quality_pass, "performance": performance_pass},
        "worst_performance_ratio": max(ratio for ratio in ratios if ratio is not None)
        if all(r is not None for r in ratios)
        else None,
    }


def visual_batch_sizes(directory: Path) -> dict:
    """Count prepared visual sources after fitting to the actual input budget."""
    counts = {"frames": collections.Counter(), "long": collections.Counter()}
    for path in directory.glob("observe-*.jsonl"):
        for row in read_jsonl(path):
            kind, size = row.get("visual_source_kind"), row.get("visual_source_items")
            if row.get("event") == "aux_prepared" and kind in counts and type(size) is int and size > 0:
                counts[kind][size] += 1
    return {
        kind: {"prepared_requests": sum(values.values()), "source_count_histogram": dict(sorted(values.items()))}
        for kind, values in counts.items()
    }


def extended_replay(manifest: dict, directory: Path, prefixes: dict) -> dict:
    """Score the complete horizon without comparing unequal QPS denominators."""
    cohort = json.loads((directory / "cohort.json").read_text())
    rows = read_jsonl(directory / "results.jsonl")
    answers = {(r["video_id"], r["question_id"]): r for r in rows if r["event"] == "turn"}
    scores = collections.defaultdict(list)
    missing = []
    for case in manifest["cases"]:
        for question in case["questions"]:
            identity = case["id"], question["id"]
            answer = answers.get(identity)
            if answer is None:
                missing.append(identity)
            correct = int(answer is not None and answer["parsed"] == question["answer"])
            group = quality_group(case, question)
            scores[("all", group)].append(correct)
            if question["time_s"] >= 300:
                scores[("late_half", group)].append(correct)
            if question["id"] not in prefixes[case["id"]]["question_ids"]:
                scores[("post_window", group)].append(correct)
    observation, causal = observations(directory), context_audit(directory)
    delivery = delivery_audit(directory)
    cases = {case["id"]: case for case in manifest["cases"]}
    complete = (
        cohort["passed"]
        and not missing
        and len(cohort["sessions"]) == len(cases)
        and all(
            s["frames"] == s["accepted_frames"] == min(600, int(cases[s["video_id"]]["horizon_s"]))
            for s in cohort["sessions"]
        )
    )
    progress = observation["session_progress"]
    progressing = bool(progress) and all(
        s["accepted"] and s["foreground_prompts_using_memory"] for s in progress.values()
    )
    reliable = (
        complete
        and progressing
        and causal["passed"]
        and delivery["passed"]
        and observation["max_source_truncated_rejections"] < 2
        and not observation["visual_omissions"]
        and not observation["dialogue_omissions"]
        and not observation["foreground_context_omissions"]
        and not observation["observer_dropped"]
    )
    return {
        "passed": bool(reliable),
        "cohort": cohort,
        "missing_answers": missing,
        "quality": {
            phase: {
                group: {"questions": len(values), "correct": sum(values), "accuracy": statistics.mean(values)}
                for (p, group), values in scores.items()
                if p == phase
            }
            for phase in ("all", "late_half", "post_window")
        },
        "observation": observation,
        "context_audit": causal,
        "delivery_audit": delivery,
        "throughput_scope": "Complete replay only; no ratio to a shorter baseline prefix",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--prefixes", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(
        json.loads(args.manifest.read_text()),
        args.baseline,
        args.candidate,
        json.loads(args.prefixes.read_text()) if args.prefixes else None,
    )
    write_json(args.output, result)
    print(json.dumps(result["gates"]))


if __name__ == "__main__":
    main()
