# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Capture matched LingBot A2 SP4 deployments from the repository root."""

import json
import subprocess
import sys
from pathlib import Path

import yaml

PROFILE = Path("tests/e2e/accuracy/lingbot_world/configs/npu.json")
RESULTS = Path("tests/e2e/accuracy/results/lingbot_world/npu-a2-vae-comparison")
MODES = ("stock", "exact", "fused")


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2) + "\n")


def prepare_profiles(profile):
    source_deploy = Path(profile["deploy_config"]).read_bytes()
    profiles = RESULTS / "profiles"
    profiles.mkdir()
    for mode in MODES:
        deploy_path = profiles / f"{mode}.yaml"
        if mode == "stock":
            deploy_path.write_bytes(source_deploy)
        else:
            deploy = yaml.safe_load(source_deploy)
            deploy["stages"][0]["model_config"]["lingbot_vae_decode_fast_path"] = mode
            deploy_path.write_text(yaml.safe_dump(deploy, sort_keys=False))
        write_json(profiles / f"{mode}.json", {**profile, "deploy_config": deploy_path.as_posix()})
    return profiles


def summarize(output, cases, exit_code):
    candidate = output / "candidate"
    precision = candidate / "precision.npz"
    scenes = {}
    for case in cases:
        case_dir = candidate / case["id"]
        document = read_json(case_dir / "benchmark.json")
        if not document:
            document = read_json(case_dir / "serve-result.json").get("realtime_video") or {}
        metrics = document.get("metrics") or {}
        scenes[case["id"]] = {
            "passed": document.get("passed"),
            "video_rtf": metrics.get("video_rtf"),
            "steady_p95_ms": (metrics.get("interval_steady") or {}).get("p95_ms"),
            "frames": metrics.get("total_frames"),
        }
    return {
        "capture_exit_code": exit_code,
        "complete": read_json(output / "generation.json").get("complete") is True,
        "cleanup_passed": read_json(candidate / "cleanup.json").get("passed") is True,
        "visible_devices": read_json(output / "allocation.json").get("visible_devices"),
        "fixed_input_precision": precision.as_posix() if precision.is_file() else None,
        "scenes": scenes,
    }


def main():
    profile = read_json(PROFILE)
    RESULTS.mkdir(parents=True)
    profiles = prepare_profiles(profile)
    arms: dict[str, dict] = {}
    comparison: dict[str, object] = {"arms": arms}
    comparison_path = RESULTS / "comparison.json"
    write_json(comparison_path, comparison)
    failed = False
    for mode in MODES:
        print(f"Capturing {mode}", flush=True)
        output = RESULTS / mode
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.e2e.accuracy.lingbot_world.prepare",
                "capture",
                "--profile",
                str(profiles / f"{mode}.json"),
                "--output",
                str(output),
            ],
            check=False,
        )
        arm = summarize(output, profile["cases"], result.returncode)
        arms[mode] = arm
        if result.returncode or not arm["complete"]:
            failed = True
        if not arm["cleanup_passed"]:
            comparison["stop_reason"] = f"{mode} did not confirm device cleanup"
        elif arm["visible_devices"] is None or arm["visible_devices"] != arms["stock"]["visible_devices"]:
            comparison["stop_reason"] = f"{mode} did not confirm the same devices as stock"
        write_json(comparison_path, comparison)
        if "stop_reason" in comparison:
            print(comparison["stop_reason"], file=sys.stderr)
            return 1
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
