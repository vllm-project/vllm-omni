# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Command line: run one path, or put several results in one table."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from collections.abc import Callable
from pathlib import Path

from benchmarks.duplex_computer_use.baselines import BASELINES, simulate
from benchmarks.duplex_computer_use.episode import Episode
from benchmarks.duplex_computer_use.paths import PATHS, PathOptions, World
from benchmarks.duplex_computer_use.report import aggregate, markdown, session_overlap
from benchmarks.duplex_computer_use.sweep import run_sweep
from benchmarks.duplex_computer_use.voice import load_voice
from vllm_omni.clients.duplex import reference_audio_data_url

_FOLLOW_UPS = (3, 2)
_WARMUP_SEED = 1_000_000


def _at_least(minimum: int) -> Callable[[str], int]:
    def count(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"{value} is less than {minimum}")
        return value

    return count


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.duplex_computer_use", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run one path and write its result")
    run.add_argument("--path", choices=[*PATHS, *BASELINES], required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--url", default="ws://127.0.0.1:8099/v1/realtime")
    run.add_argument("--model", help="served model name; required for a served path")
    run.add_argument("--trials", type=_at_least(1), default=15)
    run.add_argument(
        "--concurrency",
        type=_at_least(1),
        default=1,
        help="maximum simultaneous served sessions per wave; --trials is the total across waves",
    )
    run.add_argument("--warmup", type=_at_least(0), default=1, help="unscored trials first, on screens of their own")
    run.add_argument("--seed", type=int, default=0, help="seed of the first trial; each trial adds one")
    run.add_argument("--timeout-s", type=float, default=10.0, help="time to hit a target before it counts as missed")
    run.add_argument(
        "--frame-mode",
        choices=("paired", "standalone"),
        default="paired",
        help="native paths: a frame inside the audio append, or an append of its own",
    )
    run.add_argument("--no-unit-receipts", action="store_true", help="measure without the server's unit receipts")
    run.add_argument("--voice-dir", type=Path, help="WAV files to use; missing ones are made with espeak-ng")
    run.add_argument("--ref-audio", help="speaker WAV; Sage-Interaction has no default voice")
    run.add_argument("--planner-url", help="OpenAI-compatible base URL of the planner, for sage-planner")
    run.add_argument("--planner-model")
    run.add_argument("--click-interval-s", type=float, default=1.0, help="baselines: time between clicks")
    run.add_argument(
        "--note", action="append", default=[], metavar="KEY=VALUE", help="recorded as is: revisions, card, deploy file"
    )
    sweep = commands.add_parser("sweep", help="measure one native-tools standalone silent window")
    sweep.add_argument("--url", default=run.get_default("url"))
    sweep.add_argument("--model", required=True)
    sweep.add_argument("--output-dir", type=Path, required=True)
    sweep.add_argument("--voice-dir", type=Path)
    sweep.add_argument("--seed", type=int, default=3)
    sweep.add_argument("--fps", type=float, required=True)
    sweep.add_argument("--window-s", type=float, default=30.0)
    sweep.add_argument("--drain-s", type=float, default=2.0)
    sweep.add_argument("--timeout-s", type=float, default=10.0, help="first correct click timeout after speech")
    report = commands.add_parser("report", help="print one Markdown table for several results")
    report.add_argument("results", type=Path, nargs="+")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Exit 1 when a session broke. A path that never clicked is a result."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "sweep":
        for key in ("fps", "window_s", "drain_s", "timeout_s"):
            value = getattr(args, key)
            if not math.isfinite(value) or value < 0 or (key != "drain_s" and not value):
                parser.error(f"invalid --{key.replace('_', '-')}")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        voice, recordings = load_voice(args.voice_dir or args.output_dir / "voice")
        sweep = asyncio.run(run_sweep(args, voice))
        sweep["config"]["recordings"] = recordings
        _write(args.output_dir / "sweep.json", sweep)
        print(json.dumps(sweep["summary"], indent=2))
        return int(bool(sweep["failure"]))
    if args.command == "report":
        print(markdown([json.loads(path.read_text(encoding="utf-8")) for path in args.results]))
        return 0
    if args.path in BASELINES and args.concurrency != 1:
        parser.error("concurrency requires a served path")
    if args.path in PATHS and not args.model:
        parser.error("--model is required for a served path")
    if args.path.startswith("sage") and args.ref_audio is None:
        parser.error("--ref-audio is required: Sage-Interaction ships no default voice")
    if args.path == "sage-planner" and not (args.planner_url and args.planner_model):
        parser.error("sage-planner needs --planner-url and --planner-model")
    if any("=" not in note for note in args.note):
        parser.error("--note takes KEY=VALUE")
    result = asyncio.run(run_path(args))
    print(markdown([result]))
    return 1 if result["summary"]["failed_trials"] else 0


async def run_path(args: argparse.Namespace, *, connect: object = None) -> dict[str, object]:
    """Run the warm-ups and the scored trials of one path, in separate waves, and write every result."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, object] = {
        "path": args.path,
        "seeds": list(range(args.seed, args.seed + args.trials)),
        "warmup_trials": args.warmup if args.path in PATHS else 0,
        "concurrency": args.concurrency,
        "timeout_s": args.timeout_s,
        "follow_ups": list(_FOLLOW_UPS),
        "notes": dict(note.split("=", 1) for note in args.note),
    }
    trials = []
    tool_trace = None
    if args.path in BASELINES:
        config |= {"follow_up_trigger": "a timer", "click_interval_s": args.click_interval_s}
        for seed in config["seeds"]:
            world = World(Episode(seed, timeout_s=args.timeout_s, follow_ups=_FOLLOW_UPS))
            simulate(args.path, world, click_interval_s=args.click_interval_s, seed=seed)
            trials.append(_trial(seed, world, None))
    else:
        voice, recordings = load_voice(args.voice_dir or args.output_dir / "voice")
        options = PathOptions(
            url=args.url,
            model=args.model,
            frame_mode=args.frame_mode,
            unit_receipts=not args.no_unit_receipts,
            ref_audio=reference_audio_data_url(args.ref_audio),
            planner_url=args.planner_url,
            planner_model=args.planner_model,
        )
        path_type = PATHS[args.path]
        tool_trace = path_type.tool_trace
        config |= {
            "follow_up_trigger": path_type.follow_up_trigger,
            "model": args.model,
            "planner_model": args.planner_model,
            "instructions": path_type.instructions,
            "temperature": options.temperature,
            "frame_mode": "image items" if args.path == "qwen-vad" else args.frame_mode,
            "frame_interval_ms": path_type.audio_chunk_ms * round(options.frame_interval_ms / path_type.audio_chunk_ms),
            "audio_chunk_ms": path_type.audio_chunk_ms,
            "unit_receipts": options.unit_receipts and args.path != "qwen-vad",
            "recordings": recordings,
        }

        async def play(index: int) -> dict[str, object]:
            seed = args.seed + index if index >= 0 else _WARMUP_SEED - index
            world = World(Episode(seed, timeout_s=args.timeout_s, follow_ups=_FOLLOW_UPS))
            failure = None
            try:
                await path_type(options, world, connect=connect).run(voice)
            except Exception as exc:
                failure = repr(exc)
            trial = _trial(seed, world, failure)
            if args.concurrency > 1 and index >= 0:
                trial["wave"], trial["slot"] = divmod(index, args.concurrency)
            return trial

        # Keep warm-ups out of scored waves, and disk writes off the streaming path.
        for begin, end in [(-args.warmup, 0), (0, args.trials)]:
            for start in range(begin, end, args.concurrency):
                indices = range(start, min(start + args.concurrency, end))
                wave = await asyncio.gather(*(play(i) for i in indices))
                for index, trial in zip(indices, wave, strict=True):
                    name = f"trial-{trial['seed']}" if index >= 0 else f"warmup-{index + args.warmup}"
                    _write(args.output_dir / f"{name}.json", trial)
                    hits = sum(target["hit"] for target in trial["opportunities"])
                    print(f"{args.path} {name}: {hits} hits, failure: {trial['failure']}", flush=True)
                    if index >= 0:
                        trials.append(trial)
    result = {"config": config, "summary": aggregate(trials, follow_ups=_FOLLOW_UPS, tool_trace=tool_trace)}
    if args.path in PATHS:
        result["session_overlap"] = session_overlap(trials, args.concurrency)
    _write(args.output_dir / "result.json", result)
    (args.output_dir / "result.md").write_text(markdown([result]), encoding="utf-8")
    return result


def _trial(seed: int, world: World, failure: str | None) -> dict[str, object]:
    return {
        "seed": seed,
        "failure": failure,
        "opportunities": [target.as_dict() for target in world.episode.opportunities],
        "trace": world.trace,
    }


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")
