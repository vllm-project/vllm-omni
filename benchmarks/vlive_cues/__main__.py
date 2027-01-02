# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from .metrics import Click, score
from .workload import CUE_START_MS, FRAME_MS, PERIODS_MS, RADIUS, Trial, make_trials


def _workload(seed: int, pairs: int, period_ms: int) -> tuple[list[Trial], str]:
    if type(period_ms) is not int or period_ms not in PERIODS_MS:
        raise ValueError("period_ms must be 200 or 250")
    trials = make_trials(seed, pairs)
    schedule = json.dumps(
        [seed, period_ms, FRAME_MS, CUE_START_MS, RADIUS, [asdict(t) for t in trials]], sort_keys=True
    )
    return trials, hashlib.sha256(schedule.encode()).hexdigest()


def generate(directory: Path, seed: int, pairs: int, period_ms: int) -> None:
    trials, schedule_id = _workload(seed, pairs, period_ms)
    run_id = uuid4().hex
    config = {"seed": seed, "pairs": pairs, "period_ms": period_ms, "run_id": run_id, "schedule_id": schedule_id}
    frames = directory / "input"
    directory.mkdir(parents=True)
    frames.mkdir()
    for i, trial in enumerate(trials):
        for t in range(0, period_ms, FRAME_MS):
            trial.frame(t).save(frames / f"{i}_{t}.png")
    manifest = {"run_id": run_id, "trials": len(trials), "period_ms": period_ms, "frame_ms": FRAME_MS}
    (frames / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    (directory / "config.json").write_text(json.dumps(config) + "\n", encoding="utf-8")


def evaluate(directory: Path, trace: Path) -> dict[str, object]:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    trials, schedule_id = _workload(config["seed"], config["pairs"], config["period_ms"])
    if schedule_id != config["schedule_id"]:
        raise ValueError("regenerated schedule does not match the export")
    data = json.loads(trace.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("run_id") != config["run_id"]:
        raise ValueError("trace does not match the workload")
    if not isinstance(data.get("clicks"), list):
        raise ValueError("clicks must be a list")
    if any(not isinstance(row, dict) or row.keys() != {"trial", "at_ms", "x", "y"} for row in data["clicks"]):
        raise ValueError("each click requires trial, at_ms, x and y")
    clicks = [Click(row["trial"], row["at_ms"], row["x"], row["y"]) for row in data["clicks"]]
    return {
        "run_id": config["run_id"],
        "seed": config["seed"],
        "period_ms": config["period_ms"],
        **score(trials, config["period_ms"], clicks),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate transient visual cues or score a timed click trace.")
    commands = parser.add_subparsers(dest="command", required=True)
    generate_cmd = commands.add_parser("generate")
    generate_cmd.add_argument("directory", type=Path)
    generate_cmd.add_argument("--seed", type=int, default=secrets.randbits(64))
    generate_cmd.add_argument("--pairs", type=int, default=75)
    generate_cmd.add_argument("--period-ms", type=int, choices=PERIODS_MS, default=200)
    score_cmd = commands.add_parser("score")
    score_cmd.add_argument("directory", type=Path)
    score_cmd.add_argument("trace", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.directory, args.seed, args.pairs, args.period_ms)
    else:
        print(json.dumps(evaluate(args.directory, args.trace), indent=2))


if __name__ == "__main__":
    main()
