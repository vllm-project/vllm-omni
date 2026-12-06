# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Schedule bounded real-clock cohorts; retain each immutable raw attempt."""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmarks.qwen3_omni.history_policy.data import digest, write_json


def aggregate(directory: Path, parts: list[Path], videos: list[str]) -> Path:
    """Publish a derived cohort atomically; inference records stay in parts."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".collect-", dir=directory.parent) as temporary:
        staging = Path(temporary) / "cohort"
        staging.mkdir()
        cohorts = [json.loads((part / "cohort.json").read_text()) for part in parts]
        for name in ("source.json", "deploy.yaml"):
            shutil.copyfile(parts[0] / name, staging / name)
        settings = json.loads((parts[0] / "client-settings.json").read_text())
        settings.update(output=str(directory), videos=",".join(videos))
        write_json(staging / "client-settings.json", settings)
        for name in ("results.jsonl", "resources.jsonl"):
            with (staging / name).open("wb") as output:
                for part in parts:
                    if (part / name).exists():
                        with (part / name).open("rb") as source:
                            shutil.copyfileobj(source, output)
        for index, part in enumerate(parts):
            for path in part.glob("observe-*.jsonl"):
                shutil.copyfile(path, staging / f"observe-part{index:02d}-{path.name[8:]}")
        service = sum(cohort["service_wall_s"] for cohort in cohorts)
        turns = sum(cohort["completed_turns"] for cohort in cohorts)
        write_json(
            staging / "cohort.json",
            {
                "parts": [str(part) for part in parts],
                "wall_s": sum(cohort["wall_s"] for cohort in cohorts),
                "service_wall_s": service,
                "completed_turns": turns,
                "qps": turns / service if service else None,
                "videos": sum(cohort["videos"] for cohort in cohorts),
                "sessions": [session for cohort in cohorts for session in cohort["sessions"]],
                "passed": all(cohort["passed"] for cohort in cohorts),
            },
        )
        write_json(
            staging / "launch.json",
            {
                "kind": "aggregate",
                "parts": [str(part) for part in parts],
                "model": json.loads((parts[0] / "launch.json").read_text())["model"],
            },
        )
        if directory.exists():
            raise ValueError("Refusing to replace an existing aggregate")
        staging.rename(directory)
    return directory


def scheduled_run(
    args,
    name: str,
    options: dict,
    mode: str,
    manifest: Path,
    concurrency: int,
    *,
    clock: str = "realtime",
    modality: str = "text",
    videos: list[str] | None = None,
    prefixes: Path | None = None,
    max_questions: int = 0,
) -> Path:
    from benchmarks.qwen3_omni.history_policy.experiment import CHECKOUT, run_once, source_manifest

    kwargs = {
        "clock": clock,
        "modality": modality,
        "videos": videos,
        "prefixes": prefixes,
        "max_questions": max_questions,
    }
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Schedule cohorts outside an existing GPU allocation")
    directory = args.output / "runs" / name
    if (directory / "cohort.json").exists():
        cached = copy.copy(args)
        cached.schedule_runs = False
        return run_once(cached, name, options, mode, manifest, concurrency, **kwargs)
    if directory.exists():
        raise ValueError(f"Partial attempt is preserved: {directory}")
    cases = [
        case
        for case in json.loads(manifest.read_text())["cases"]
        if not kwargs.get("videos") or case["id"] in kwargs["videos"]
    ]
    if kwargs.get("prefixes"):
        prefixes = json.loads(kwargs["prefixes"].read_text())
        cases = [case for case in cases if prefixes[case["id"]]["question_ids"]]
    if len(cases) > 8:
        parts = []
        for index in range(0, len(cases), 8):
            selected = [case["id"] for case in cases[index : index + 8]]
            parts.append(
                run_once(
                    args,
                    f"{name}-part{index // 8:02d}",
                    options,
                    mode,
                    manifest,
                    concurrency,
                    **{**kwargs, "videos": selected},
                )
            )
        return aggregate(directory, parts, kwargs.get("videos") or [])
    request = {
        "name": name,
        "options": options,
        "mode": mode,
        "manifest": str(manifest),
        "manifest_sha256": digest(manifest),
        "source_sha256": source_manifest()["sha256"],
        "concurrency": concurrency,
        "kwargs": {k: str(v) if isinstance(v, Path) else v for k, v in kwargs.items()},
    }
    request_path = args.output / "schedule" / f"{name}.json"
    request_path.parent.mkdir(parents=True, exist_ok=True)
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise ValueError("Scheduled inputs changed")
    write_json(request_path, request)
    # Eight serial ten-minute videos plus warmup/startup remain bounded.
    expected = max(case["horizon_s"] for case in cases) * math.ceil(len(cases) / concurrency)
    hours = max(1, math.ceil(2 * (expected + 900) / 3600))
    command = [
        "gpu",
        "--memory-threshold",
        str(args.gpu_memory_threshold),
        "--booking-protection-window",
        f"{hours}h",
        "run",
    ]
    command += ["--gpu-ids", args.gpu_ids] if args.gpu_ids else ["--gpus", str(args.gpus)]
    command += [
        "--wait",
        args.gpu_wait,
        "--timeout",
        f"{hours}h",
        "--note",
        f"qwen-history-realclock-{name}",
        "--",
        sys.executable,
        "-m",
        "benchmarks.qwen3_omni.history_policy.experiment",
        "--data-root",
        str(args.data_root),
        "--output",
        str(args.output),
        "--model",
        args.model,
        "--gpus",
        str(args.gpus),
        "--port",
        str(args.port),
        "--phase",
        "run",
        "--run-request",
        str(request_path),
        "--execute",
    ]
    write_json(request_path.with_suffix(".launch.json"), {"command": command, "clock": "realtime"})
    subprocess.run(command, cwd=CHECKOUT, check=True)
    if not (directory / "cohort.json").exists():
        raise RuntimeError("Scheduled worker did not publish its cohort")
    return directory
