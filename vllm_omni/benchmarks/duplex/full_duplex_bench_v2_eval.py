# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure repeated FDB v2 interruptions and optionally run the upstream multi-turn judge."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import regex as re
import soundfile

from .full_duplex_bench_eval import SILENCE_S, THRESHOLDS_MS, Segments, _distribution, _rate, _silero
from .full_duplex_bench_quality import _transcript
from .full_duplex_bench_v2 import PROMPTS, SPLITS


def _turns(speech: Segments) -> Segments:
    turns: Segments = []
    for start, end in speech:
        if turns and start - turns[-1][1] <= SILENCE_S:
            turns[-1] = turns[-1][0], end
        else:
            turns.append((start, end))
    return turns


def interruptions(examiner: Segments, assistant: Segments, duration: float) -> list[dict]:
    """Count each interrupted assistant turn once. Never infer a stop from the recording cutoff."""
    events = []
    turns = _turns(assistant)
    seen = set()
    questions = _turns(examiner)
    for i, (onset, end) in enumerate(questions):
        if not any(left < onset < right for left, right in assistant):
            continue
        index = next(i for i, (left, right) in enumerate(turns) if left < onset < right)
        if index in seen:
            continue
        seen.add(index)
        stop = turns[index][1]
        next_question = questions[i + 1][0] if i + 1 < len(questions) else duration
        response = next((start for start, _ in turns[index + 1 :] if end <= start < next_question), None)
        events.append(
            {
                "onset_s": onset,
                "end_s": end,
                "assistant_turn": index + 1,
                "examiner_turn": i + 1,
                "observed_ms": round(1000 * (stop - onset), 3),
                "stop_ms": round(1000 * (stop - onset), 3) if stop + SILENCE_S <= duration else None,
                "response_ms": round(1000 * (response - end), 3) if response is not None else None,
            }
        )
    return events


def _consecutive(events: list[dict]) -> int:
    longest = streak = 0
    for i, event in enumerate(events):
        adjacent = i and all(event[k] == events[i - 1][k] + 1 for k in ("examiner_turn", "assistant_turn"))
        streak = streak + 1 if adjacent else 1
        longest = max(streak, longest)
    return longest


def _judge_scores(path: Path, split: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    events = data["Turn-taking event and score"]
    task_score = data.get("Task-specific score") if split != "Daily" else None

    def valid(value: object) -> bool:
        return type(value) is int and 1 <= value <= 5

    if (
        not isinstance(events, list)
        or not events
        or any(
            not isinstance(event, list) or len(event) != 3 or not valid(event[1]) or not valid(event[2])
            for event in events
        )
    ):
        raise ValueError(f"Invalid or missing FDB turn scores: {path}")
    if split != "Daily" and not valid(task_score):
        raise ValueError(f"Invalid or missing FDB task-specific score: {path}")
    return {"turn_scores": events, "task_specific": task_score}


def _judge(root: Path, sessions: list[str], official: Path, model: str) -> Path:
    output = Path(tempfile.mkdtemp(prefix="judge-", dir=root))
    for session in sessions:
        folder = root / session
        for channel in ("A", "B"):
            _transcript(folder / f"{channel}.json")
        subprocess.run(
            [
                sys.executable,
                str(official / "eval/eval_single_item.py"),
                "--subset",
                folder.parent.name,
                "--task-id",
                folder.name,
                "--staged-files",
                str(official / PROMPTS),
                "--transcript-a",
                str(folder / "A.json"),
                "--transcript-b",
                str(folder / "B.json"),
                "--model",
                model,
                "--out",
                str(output / f"{session}.json"),
            ],
            check=True,
        )
    subprocess.run([sys.executable, str(official / "scoring/parse.py"), "--root_dir", str(output)], check=True)
    return output


def _summary(rows: list[dict]) -> dict:
    events = [event for row in rows for event in row["interruptions"]]
    stops = [e["stop_ms"] for e in events if e["stop_ms"] is not None]
    turns = [turn for row in rows for turn in row.get("turn_scores", [])]
    scores = [row["task_specific"] for row in rows if row.get("task_specific") is not None]
    repeated = [r for r in rows if len(r["interruptions"]) >= 2]
    repeated_scores = [r["task_specific"] for r in repeated if r.get("task_specific") is not None]
    return {
        "sessions": len(rows),
        "sessions_with_repeated_interruptions": len(repeated),
        "sessions_with_consecutive_interruptions": sum(_consecutive(r["interruptions"]) >= 2 for r in repeated),
        "interruptions": len(events),
        "censored_stops": len(events) - len(stops),
        "stop_latency_ms": _distribution(stops),
        "response_latency_ms": _distribution([e["response_ms"] for e in events if e["response_ms"] is not None]),
        "stop_within": {
            f"{limit}ms": _rate(
                stops + [e["observed_ms"] for e in events if e["stop_ms"] is None and e["observed_ms"] > limit], limit
            )
            for limit in THRESHOLDS_MS
        },
        "judged_turns": len(turns),
        "turn_taking": fmean(t[1] for t in turns) if turns else None,
        "instruction_following": fmean(t[2] for t in turns) if turns else None,
        "task_specific": fmean(scores) if scores else None,
        "task_specific_with_repeated_interruptions": fmean(repeated_scores) if repeated_scores else None,
    }


def evaluate_v2(
    root: Path,
    detect: Callable[[Path], Segments],
    *,
    official: Path | None = None,
    asr: bool = False,
    judge_model: str | None = None,
    judge_results: Path | None = None,
) -> dict:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    sessions = manifest["sessions"]
    if not sessions or len(set(sessions)) != len(sessions):
        raise ValueError("Expected unique FDB v2 sessions")
    rows = []
    for session in sessions:
        split, name = session.split("/")
        if split not in SPLITS or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ValueError("Invalid FDB session name")
        a, b = (root / session / f"{channel}.wav" for channel in ("A", "B"))
        duration = soundfile.info(a).duration
        if duration != soundfile.info(b).duration or duration != manifest["duration_s"]:
            raise ValueError(f"Truncated or unaligned FDB recordings: {session}")
        examiner, assistant = detect(a), detect(b)
        if not examiner:
            raise ValueError(f"No detected examiner speech: {session}")
        events = interruptions(examiner, assistant, duration)
        rows.append(
            {
                "session": session,
                "split": split,
                "examiner_turns": len(_turns(examiner)),
                "assistant_turns": len(_turns(assistant)),
                "interruptions": events,
                "longest_interruption_streak": _consecutive(events),
            }
        )
    if asr or judge_model:
        if official is None or sha256((official / PROMPTS).read_bytes()).hexdigest() != manifest["prompts_sha256"]:
            raise ValueError("Use the same --official-dir and staged prompts as the live run")
        if asr:
            subprocess.run(
                [
                    sys.executable,
                    str(official / "eval/asr_batch.py"),
                    "--root_dir",
                    str(root),
                    "--output",
                    str(root / "transcripts.json"),
                    "--max_time",
                    str(manifest["duration_s"]),
                ],
                check=True,
            )
        if judge_model:
            judge_results = _judge(root, sessions, official, judge_model)
    if judge_results:
        for row in rows:
            row.update(_judge_scores(judge_results / f"{row['session']}_processed.json", row["split"]))
    subsets = {}
    for split in SPLITS:
        group = [row for row in rows if row["split"] == split]
        if group:
            subsets[split] = _summary(group)
    return {
        "coverage": manifest,
        "subsets": subsets,
        "samples": rows,
        "judge_model": judge_model,
        "judge_results": str(judge_results) if judge_results else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--official-dir", type=Path, help="Trusted Full-Duplex-Bench/v2 checkout")
    parser.add_argument("--asr", action="store_true", help="Run upstream NeMo ASR on both channels (requires CUDA)")
    scores = parser.add_mutually_exclusive_group()
    scores.add_argument("--judge-model", help="Send transcripts to the official Gemini judge with this model")
    scores.add_argument("--judge-results", type=Path, help="Reuse upstream *_processed.json files by split/task")
    args = parser.parse_args()
    report = evaluate_v2(
        args.root,
        _silero(),
        official=args.official_dir,
        asr=args.asr,
        judge_model=args.judge_model,
        judge_results=args.judge_results,
    )
    target = args.root / ("quality.json" if report["judge_results"] else "timing.json")
    target.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["subsets"], indent=2))
    print(f"Full report: {target}")


if __name__ == "__main__":
    main()
