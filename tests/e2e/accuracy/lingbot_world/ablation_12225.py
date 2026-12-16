# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary #12225 diagnostic: capture one instrumented boardwalk session.

The arm is built from the exact PR #12116 HEAD source, fetched once into a
temporary checkout: `post` is that source unchanged, `pre` is the inverse of
#10621 applied to it. The selected mode runs the unchanged capture entrypoint
inside its own hash-checked copy of that checkout, so this working tree and
every product file stay untouched. `install_trace.install` additionally wraps
the denoising loop inside that copy, dumping per-chunk tensors into a trace
directory kept beside the generation output. Captures one boardwalk-42 video
plus that trace: no score gate is applied here. Remove this helper with the
diagnostic PR.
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
LINGBOT_PROFILE = "a2_sp4"
MODES = ("post", "pre")
# PR #12116 HEAD; `post` is this source unchanged, `pre` is the #10621 inverse.
SOURCE_URL = "https://github.com/vllm-project/vllm-omni.git"
SOURCE_REVISION = "7177262ad8d75b5d793c2492bd2f0c370285f708"
TEMPLATE_CASE = "boardwalk-42"
EXPECTED_FRAMES = 477
# The one session the instrumentation traces: 40 chunks of 4 denoising steps,
# one clean latent per chunk, one dump per rank, the initial latent and the
# rollout frames. Only the chunk count is passed to the capture (LB_CHUNKS);
# the remaining counts describe what `install_trace` is expected to write.
TRACE_CHUNKS = 40
TRACE_STEPS = 4
TRACE_RANKS = 4
TRACE_ROLLOUTS = 120
# The outer image tag, recorded before the capture environment is pointed at the
# source revision under test.
BUILD_COMMIT = os.environ.get("BUILDKITE_COMMIT")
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


def head_revision(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def fetch_source(work_dir: Path) -> Path:
    """Shallow-fetch the pinned revision once; CI images carry no Git metadata."""
    path = Path(tempfile.mkdtemp(prefix="lingbot-12225-source-", dir=work_dir)) / "checkout"
    path.mkdir(parents=True)
    print(f"[source] fetching {SOURCE_REVISION} from {SOURCE_URL} -> {path}", flush=True)
    subprocess.run(["git", "init", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "remote", "add", "origin", SOURCE_URL], check=True)
    # Avoid the HTTP/2 stream cancellations observed during pinned fetches.
    subprocess.run(
        ["git", "-c", "http.version=HTTP/1.1", "-C", str(path), "fetch", "--depth=1", "origin", SOURCE_REVISION],
        check=True,
        timeout=1800,
    )
    subprocess.run(["git", "-C", str(path), "checkout", "--detach", "FETCH_HEAD"], check=True)
    return verified_source(path)


def verified_source(path: Path) -> Path:
    actual = head_revision(path)
    if actual != SOURCE_REVISION:
        raise RuntimeError(f"Source checkout is at {actual}, expected {SOURCE_REVISION}: {path}")
    print(f"[source] verified HEAD {actual}", flush=True)
    return path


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


def ablation_profile(checkout: Path) -> dict:
    """The fetched NPU profile, settings kept, narrowed to the traced session."""
    profile = read_json(checkout / PROFILE)
    if not profile:
        raise RuntimeError(f"{PROFILE} is missing from {checkout}")
    templates = [case for case in profile.get("cases", []) if case.get("id") == TEMPLATE_CASE]
    if len(templates) != 1:
        raise RuntimeError(f"{PROFILE} does not define exactly one {TEMPLATE_CASE} case")
    if profile.get("num_chunks") != TRACE_CHUNKS:
        raise RuntimeError(f"{PROFILE} sets num_chunks {profile.get('num_chunks')}, expected {TRACE_CHUNKS}")
    return {**profile, "lingbot_profile": LINGBOT_PROFILE, "cases": [templates[0]]}


def trace_dir(output: Path) -> Path:
    """Absolute trace root, a sibling of every per-mode generation directory.

    Keeping it outside `output/<mode>` leaves the capture's own output tree, and
    the contract `generation.json` attests, exactly as the unmodified entrypoint
    writes it.
    """
    return output.resolve() / "trace"


def expected_trace_files() -> list[str]:
    """Every file one traced session must leave in the trace root."""
    names = [f"c{chunk:02d}s{step}.npz" for chunk in range(TRACE_CHUNKS) for step in range(TRACE_STEPS)]
    names += [f"clean{chunk:02d}.npy" for chunk in range(TRACE_CHUNKS)]
    names += [f"rank{rank}.json" for rank in range(TRACE_RANKS)]
    names.append("initial.npy")
    names += [f"r{index:03d}.npy" for index in range(TRACE_ROLLOUTS)]
    return names


def verify_trace(trace: Path) -> dict:
    """Check the captured trace against the expected file set."""
    expected = expected_trace_files()
    present: set[str] = {path.name for path in trace.iterdir() if path.is_file()} if trace.is_dir() else set()
    missing = [name for name in expected if name not in present]
    return {
        "path": trace.as_posix(),
        "expected_files": len(expected),
        "present_files": len(present),
        "missing_count": len(missing),
        # Truncated: a failed capture can miss every file.
        "missing": missing[:20],
        "unexpected": sorted(present.difference(expected))[:20],
        "complete": not missing,
    }


def summarize(output: Path, exit_code: int, cases: list[dict]) -> dict:
    candidate = output / "candidate"
    generation = read_json(output / "generation.json")
    results = {}
    for case in cases:
        document = read_json(candidate / case["id"] / "benchmark.json")
        if not document:
            document = read_json(candidate / case["id"] / "serve-result.json").get("realtime_video") or {}
        metrics = document.get("metrics") or {}
        video = candidate / case["id"] / "rollout.mp4"
        frames = metrics.get("total_frames")
        results[case["id"]] = {
            "seed": case["seed"],
            "passed": document.get("passed"),
            "total_frames": frames,
            "expected_frames": EXPECTED_FRAMES,
            "frames_match": frames == EXPECTED_FRAMES,
            "video_rtf": metrics.get("video_rtf"),
            "steady_p95_ms": (metrics.get("interval_steady") or {}).get("p95_ms"),
            "video": video.as_posix() if video.is_file() else None,
            "video_sha256": sha256(video) if video.is_file() else None,
        }
    complete_cases = [
        case_id for case_id, case in results.items() if case["passed"] and case["frames_match"] and case["video_sha256"]
    ]
    return {
        "capture_exit_code": exit_code,
        "complete": generation.get("complete") is True,
        "errors": generation.get("errors"),
        "cleanup_passed": read_json(candidate / "cleanup.json").get("passed") is True,
        "visible_devices": read_json(output / "allocation.json").get("visible_devices"),
        "candidate_revision": generation.get("candidate_revision"),
        "deploy_sha256": (generation.get("contract") or {}).get("deploy_sha256"),
        "cases_complete": len(complete_cases) == len(cases),
        "incomplete_cases": [case_id for case_id in results if case_id not in complete_cases],
        "cases": results,
    }


def run_mode(mode: str, checkout: Path, profile: dict, args: argparse.Namespace) -> dict:
    delta = read_json(DELTAS / f"{mode}.json")
    if not delta:
        raise RuntimeError(f"Missing delta for {mode}; regenerate with .lbinput/generate.py")
    work = Path(tempfile.mkdtemp(prefix=f"lingbot-12225-{mode}-", dir=args.work_dir))
    source = work / "source"
    try:
        print(f"[{mode}] copying {checkout} -> {source}", flush=True)
        shutil.copytree(checkout, source, symlinks=True, ignore=_ignore)
        record: dict[str, object] = {
            "mode": mode,
            "source_revision": SOURCE_REVISION,
            "build_commit": BUILD_COMMIT,
            "files": apply_delta(source, delta),
        }
        # Wrap the denoising loop in the hash-checked copy only, after its
        # checksums are verified, so the instrumentation never reaches a
        # product file in this working tree.
        from .install_trace import install

        install(source)
        trace = trace_dir(args.output)
        record["trace"] = trace.as_posix()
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
            print(f"[{mode}] dry run: deltas verified, trace installed, profile written, capture skipped", flush=True)
            return {**record, "dry_run": True}
        paths = [str(source)]
        if inherited := os.environ.get("PYTHONPATH"):
            paths.append(inherited)
        # The copy carries no .git, so the capture attests the fetched source
        # revision rather than the outer image tag.
        environment = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(paths),
            "BUILDKITE_COMMIT": SOURCE_REVISION,
            "LB_TRACE": str(trace),
            "LB_CHUNKS": str(TRACE_CHUNKS),
        }
        result = subprocess.run(command, cwd=source, env=environment, check=False)
        return {**record, **summarize(output, result.returncode, profile["cases"])}
    finally:
        if args.keep_work:
            print(f"[{mode}] keeping {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Capture root; one subdirectory per mode")
    parser.add_argument("--modes", default="post", help=f"Exactly one of: {', '.join(MODES)}")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Where the temporary checkout and copies are made (default: checkout parent)",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help=f"Local git repo already at {SOURCE_REVISION}; offline --dry-run only",
    )
    parser.add_argument("--dry-run", action="store_true", help="Copy and verify deltas without capturing")
    parser.add_argument("--keep-work", action="store_true", help="Keep the temporary copies for inspection")
    args = parser.parse_args()
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    if unknown := [mode for mode in modes if mode not in MODES]:
        parser.error(f"Unknown modes: {', '.join(unknown)}")
    # One trace root per invocation: a second arm would overwrite the first.
    if len(modes) != 1:
        parser.error("Exactly one mode runs per invocation; the trace root holds a single arm")
    if args.source is not None and not args.dry_run:
        parser.error("--source is only accepted with --dry-run")
    args.output.mkdir(parents=True, exist_ok=True)
    trace_dir(args.output).mkdir(parents=True, exist_ok=True)
    if args.work_dir is None:
        args.work_dir = default_work_dir()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "issue": 12225,
        "source_revision": SOURCE_REVISION,
        "build_commit": BUILD_COMMIT,
        "dry_run": args.dry_run,
        "modes": {},
    }
    summary_path = args.output / "summary.json"
    write_json(summary_path, summary)
    checkout = verified_source(args.source.resolve()) if args.source else fetch_source(args.work_dir)
    profile = ablation_profile(checkout)
    summary["cases"] = [case["id"] for case in profile["cases"]]
    # Saved so the uploaded captures can be scored later with the same profile
    # content that `generation.json` records in its contract.
    write_json(args.output / "npu.json", profile)
    arms: dict[str, dict] = {}
    summary["modes"] = arms
    write_json(summary_path, summary)
    try:
        for mode in modes:
            print(f"=== {mode} ===", flush=True)
            try:
                arms[mode] = run_mode(mode, checkout, profile, args)
            except Exception as error:  # keep the remaining arms runnable
                arms[mode] = {"mode": mode, "error": f"{type(error).__name__}: {error}"}
                print(f"[{mode}] failed: {arms[mode]['error']}", file=sys.stderr, flush=True)
            write_json(summary_path, summary)
    finally:
        if args.source is None:
            if args.keep_work:
                print(f"[source] keeping {checkout.parent}", flush=True)
            else:
                shutil.rmtree(checkout.parent, ignore_errors=True)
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
            or not arm.get("cases_complete")
            or arm.get("visible_devices") != reference
        ]
    trace = None if args.dry_run else verify_trace(trace_dir(args.output))
    summary["trace"] = trace
    summary["comparable"] = not incomplete
    summary["incomplete_modes"] = incomplete
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return int(bool(incomplete) or (trace is not None and not trace["complete"]))


if __name__ == "__main__":
    raise SystemExit(main())
