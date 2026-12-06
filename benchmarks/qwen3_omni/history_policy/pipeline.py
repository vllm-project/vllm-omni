# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare on CPU and acquire GPUs only for each bounded inference phase."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from benchmarks.qwen3_omni.history_policy.data import MANIFEST_VERSION, digest, prepare, write_json
from benchmarks.qwen3_omni.history_policy.experiment import CHECKOUT, evaluation_plan, realtime_cohort
from benchmarks.qwen3_omni.history_policy.report import generate
from benchmarks.qwen3_omni.history_policy.speech import verified_recordings


def verified_cohort(root: Path, name: str, workers: int) -> None:
    if name not in ("calibration", "formal"):
        raise ValueError("The bounded experiment only prepares calibration and the 64-video formal cohort")
    path = root / f"{name}.json"
    if not path.exists():
        prepare(root, name, workers=workers)
        return
    manifest = json.loads(path.read_text())
    if manifest.get("version") != MANIFEST_VERSION or "source_identity" not in manifest:
        raise ValueError("Existing cohort predates the source audit; use a new data directory")
    for subset, checksum in manifest["annotation_sha256"].items():
        if digest(root / "annotations" / f"{subset}.json") != checksum:
            raise ValueError("Frozen annotations changed")
    for case in manifest["cases"]:
        if digest(root / case["video"]) != case["video_sha256"]:
            raise ValueError("Frozen media changed")
        if any(digest(root / frame["path"]) != frame["sha256"] for frame in case["frames"]):
            raise ValueError("Frozen frames changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    parser.add_argument("--model")
    parser.add_argument("--port", type=int, default=18981)
    parser.add_argument("--gpu-wait", default="30m", help="Bounded scheduler wait for each inference phase")
    parser.add_argument("--gpu-ids", default="")
    parser.add_argument("--gpu-memory-threshold", type=int, default=100)
    parser.add_argument("--legacy-fixture", type=Path)
    parser.add_argument("--summary-during-audio", action="store_true")
    parser.add_argument("--final-repeats", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--summary-token-limits", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--summary-target-tokens", type=int, default=768)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Run the pipeline outside a GPU allocation; each inference phase uses gpu run")
    args.output.mkdir(parents=True, exist_ok=True)
    evaluation = evaluation_plan(args)
    plan = {
        "phases": [
            "prepare",
            "speech_before_tuning",
            *(["legacy"] if args.legacy_fixture else []),
            "pilot",
            "tune",
            "formal64",
            "realtime",
        ],
        "scheduler": f"gpu run --wait {args.gpu_wait}",
        "gpu_count": args.gpus,
        "summary_during_audio": args.summary_during_audio,
        "clock": "realtime",
        "maximum_videos_per_allocation": 8,
        "tuning_concurrency": evaluation["tuning_concurrency"],
        "formal_video_counts": evaluation["formal_video_counts"],
        "formal_repeats": evaluation["final_repeats"],
        "automatic_extension": False,
        "summary_token_limits": evaluation["summary_token_limits"],
        "summary_target_tokens": evaluation["summary_target_tokens"],
        "live_ten_minute_sessions": 9 * evaluation["final_repeats"],
    }
    write_json(args.output / "pipeline-plan.json", plan)
    if not args.execute:
        print(json.dumps(plan))
        return
    for name in ("calibration", "formal"):
        verified_cohort(args.data_root, name, args.workers)

    def infer(phase, *, size=64):
        destination = args.output / "preflight" if phase == "smoke" else args.output
        gpu_count = 1 if phase == "speech" else args.gpus
        command = [
            "gpu",
            "--memory-threshold",
            str(args.gpu_memory_threshold),
            "--booking-protection-window",
            "12h",
            "run",
            "--gpus",
            str(gpu_count),
            "--wait",
            args.gpu_wait,
            "--timeout",
            "12h",
            "--note",
            f"qwen-history-{phase}-{size}",
            "--",
            sys.executable,
            "-m",
            "benchmarks.qwen3_omni.history_policy.experiment",
            "--data-root",
            str(args.data_root),
            "--output",
            str(destination),
            "--phase",
            phase,
            "--formal-size",
            str(size),
            "--final-repeats",
            str(args.final_repeats),
            "--summary-target-tokens",
            str(args.summary_target_tokens),
            "--summary-token-limits",
            *(str(limit) for limit in args.summary_token_limits),
            "--gpus",
            str(gpu_count),
            "--port",
            str(args.port),
            "--execute",
        ]
        if args.gpu_ids:
            command[command.index("--") : command.index("--")] = [
                "--gpu-ids",
                ",".join(args.gpu_ids.split(",")[:gpu_count]),
            ]
        if phase in ("smoke", "pilot", "tune", "formal", "realtime"):
            command = command[command.index("--") + 1 :] + [
                "--schedule-runs",
                "--gpu-wait",
                args.gpu_wait,
                "--gpu-ids",
                args.gpu_ids,
                "--gpu-memory-threshold",
                str(args.gpu_memory_threshold),
            ]
        if phase in ("tune", "pilot") and args.summary_during_audio:
            command += ["--summary-during-audio"]
        if args.model:
            command += ["--model", args.model]
        if args.legacy_fixture:
            command += ["--legacy-fixture", str(args.legacy_fixture)]
        write_json(args.output / "pipeline-status.json", {"phase": phase, "size": size, "state": "running"})
        result = subprocess.run(command, cwd=CHECKOUT, check=False)
        if result.returncode:
            write_json(
                args.output / "pipeline-status.json",
                {
                    "phase": phase,
                    "size": size,
                    "state": "stopped",
                    "exit_code": result.returncode,
                    "note": "Inspect scheduler output and immutable attempt logs; no failed attempt is replaced.",
                },
            )
            raise SystemExit(result.returncode)

    spoken_path = realtime_cohort(args)
    spoken = json.loads(spoken_path.read_text())
    if not verified_recordings(spoken, args.data_root / "speech"):
        infer("speech")
    if not verified_recordings(spoken, args.data_root / "speech"):
        raise ValueError("Spoken content and timing must be verified before tuning")
    speech_hash = digest(args.data_root / "speech" / "manifest.json")
    stamp = args.output / "speech-frozen-before-tuning.json"
    if stamp.exists() and json.loads(stamp.read_text())["sha256"] != speech_hash:
        raise ValueError("Spoken material changed after calibration began")
    write_json(stamp, {"sha256": speech_hash, "questions": sum(len(c["questions"]) for c in spoken["cases"])})
    if args.legacy_fixture:
        if (args.output / "legacy-summary-audit.json").exists():
            from benchmarks.qwen3_omni.history_policy.experiment import MODEL, legacy_regression

            legacy_args = argparse.Namespace(**vars(args))
            legacy_args.model = args.model or MODEL
            legacy_regression(legacy_args)
        else:
            infer("legacy")
    infer("pilot")
    infer("tune")
    infer("formal")
    if digest(args.data_root / "speech" / "manifest.json") != speech_hash:
        raise ValueError("Spoken material changed after calibration began")
    infer("realtime")
    report = generate(args.output)
    write_json(args.output / "pipeline-status.json", {"state": "completed", "acceptance_passed": report["passed"]})
    print(json.dumps(report))


if __name__ == "__main__":
    main()
