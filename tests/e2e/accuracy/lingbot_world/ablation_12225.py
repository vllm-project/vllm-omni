# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary #12225 diagnostic: capture boardwalk-42 once per source variant.

Each mode runs the unchanged capture entrypoint inside an isolated copy of this
checkout with hash-checked source deltas applied, so the real tree and every
product file stay untouched. Captures videos only: no score gate is applied
here. Remove this helper with the diagnostic PR.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DELTAS = Path(__file__).with_name("ablation_12225_deltas")
PROFILE = "tests/e2e/accuracy/lingbot_world/configs/npu.json"
MODES = ("post", "pre", "old_noise", "old_schedule", "old_transformer")
CASE = "boardwalk-42"
EXPECTED_FRAMES = 477
IGNORED = {
    ".git",
    ".lbinput",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".ipynb_checkpoints",
    ".venv",
    "venv",
    "build",
    "dist",
    "results",
}


def default_work_dir() -> Path:
    """Prefer the roomy filesystem holding the checkout, fall back to /tmp."""
    parent = ROOT.parent
    return parent if os.access(parent, os.W_OK) else Path(tempfile.gettempdir())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def write_json(path: Path, document: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")


def _ignore(directory: str, names: list[str]) -> set[str]:
    return {name for name in names if name in IGNORED or name.endswith(".egg-info")}


def apply_delta(source: Path, delta: dict) -> dict[str, str]:
    """Rewrite the variant files inside `source`, checking every sha256."""
    applied = {}
    for relative, expected in delta["result"].items():
        path = source / relative
        actual = sha256(path)
        if actual != delta["base"][relative]:
            raise RuntimeError(f"{relative}: base sha256 {actual} != recorded {delta['base'][relative]}")
        blocks = delta["edits"].get(relative, [])
        if blocks:
            lines = path.read_text().splitlines(keepends=True)
            for block in sorted(blocks, key=lambda item: item["start"], reverse=True):
                lines[block["start"] : block["end"]] = block["lines"]
            path.write_text("".join(lines))
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"{relative}: patched sha256 {actual} != recorded {expected}")
        applied[relative] = actual
    return applied


def single_case_profile() -> dict:
    """The NPU profile with its filename and settings kept, one case only."""
    profile = read_json(ROOT / PROFILE)
    cases = [case for case in profile.get("cases", []) if case.get("id") == CASE]
    if len(cases) != 1:
        raise RuntimeError(f"{PROFILE} does not define exactly one {CASE} case")
    return {**profile, "cases": cases}


def summarize(output: Path, exit_code: int) -> dict:
    candidate = output / "candidate"
    document = read_json(candidate / CASE / "benchmark.json")
    if not document:
        document = read_json(candidate / CASE / "serve-result.json").get("realtime_video") or {}
    metrics = document.get("metrics") or {}
    generation = read_json(output / "generation.json")
    video = candidate / CASE / "rollout.mp4"
    frames = metrics.get("total_frames")
    return {
        "capture_exit_code": exit_code,
        "complete": generation.get("complete") is True,
        "errors": generation.get("errors"),
        "cleanup_passed": read_json(candidate / "cleanup.json").get("passed") is True,
        "visible_devices": read_json(output / "allocation.json").get("visible_devices"),
        "candidate_revision": generation.get("candidate_revision"),
        "deploy_sha256": (generation.get("contract") or {}).get("deploy_sha256"),
        "case": {
            "passed": document.get("passed"),
            "total_frames": frames,
            "expected_frames": EXPECTED_FRAMES,
            "frames_match": frames == EXPECTED_FRAMES,
            "video_rtf": metrics.get("video_rtf"),
            "steady_p95_ms": (metrics.get("interval_steady") or {}).get("p95_ms"),
            "video": video.as_posix() if video.is_file() else None,
            "video_sha256": sha256(video) if video.is_file() else None,
        },
    }


def run_mode(mode: str, profile: dict, args: argparse.Namespace) -> dict:
    delta = read_json(DELTAS / f"{mode}.json")
    if not delta:
        raise RuntimeError(f"Missing delta for {mode}; regenerate with .lbinput/generate.py")
    work = Path(tempfile.mkdtemp(prefix=f"lingbot-12225-{mode}-", dir=args.work_dir))
    source = work / "source"
    try:
        print(f"[{mode}] copying {ROOT} -> {source}", flush=True)
        shutil.copytree(ROOT, source, symlinks=True, ignore=_ignore)
        record = {"mode": mode, "files": apply_delta(source, delta)}
        profile_path = source / PROFILE
        write_json(profile_path, profile)
        output = (args.output / mode).resolve()
        command = [
            sys.executable,
            "-m",
            "tests.e2e.accuracy.lingbot_world.prepare",
            "capture",
            "--profile",
            str(profile_path),
            "--output",
            str(output),
        ]
        record["command"] = command
        if args.dry_run:
            print(f"[{mode}] dry run: deltas verified, profile written, capture skipped", flush=True)
            return {**record, "dry_run": True}
        paths = [str(source)]
        if inherited := os.environ.get("PYTHONPATH"):
            paths.append(inherited)
        result = subprocess.run(
            command, cwd=source, env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)}, check=False
        )
        return {**record, **summarize(output, result.returncode)}
    finally:
        if args.keep_work:
            print(f"[{mode}] keeping {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Capture root; one subdirectory per mode")
    parser.add_argument("--modes", default=",".join(MODES), help="Comma-separated subset of modes, in order")
    parser.add_argument(
        "--work-dir", type=Path, default=None, help="Where the temporary source copy is made (default: checkout parent)"
    )
    parser.add_argument("--dry-run", action="store_true", help="Copy and verify deltas without capturing")
    parser.add_argument("--keep-work", action="store_true", help="Keep the temporary copy for inspection")
    args = parser.parse_args()
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    if unknown := [mode for mode in modes if mode not in MODES]:
        parser.error(f"Unknown modes: {', '.join(unknown)}")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.work_dir is None:
        args.work_dir = default_work_dir()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    profile = single_case_profile()
    # Saved so the uploaded captures can be scored later with the same profile
    # content that `generation.json` records in its contract.
    write_json(args.output / "npu.json", profile)
    summary: dict[str, object] = {"issue": 12225, "case": CASE, "dry_run": args.dry_run, "modes": {}}
    summary_path = args.output / "summary.json"
    write_json(summary_path, summary)
    arms: dict[str, dict] = {}
    summary["modes"] = arms
    for mode in modes:
        print(f"=== {mode} ===", flush=True)
        try:
            arms[mode] = run_mode(mode, profile, args)
        except Exception as error:  # keep the remaining arms runnable
            arms[mode] = {"mode": mode, "error": f"{type(error).__name__}: {error}"}
            print(f"[{mode}] failed: {arms[mode]['error']}", file=sys.stderr, flush=True)
        write_json(summary_path, summary)
    if args.dry_run:
        incomplete = [mode for mode, arm in arms.items() if "error" in arm]
    else:
        first = arms.get("post", {}) or next(iter(arms.values()), {})
        reference = first.get("visible_devices")
        incomplete = [
            mode
            for mode, arm in arms.items()
            if not arm.get("complete")
            or not arm.get("cleanup_passed")
            or not (arm.get("case") or {}).get("frames_match")
            or arm.get("visible_devices") != reference
        ]
    summary["comparable"] = not incomplete
    summary["incomplete_modes"] = incomplete
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return int(bool(incomplete))


if __name__ == "__main__":
    raise SystemExit(main())
