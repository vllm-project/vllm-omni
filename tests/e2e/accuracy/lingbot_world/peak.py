# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary #12358 diagnostic: NPU peak memory of PR #12550 HEAD vs its parent.

One invocation runs the official NPU accuracy profile twice, unchanged, in the
same job and the same A2B3 allocation, as two arms taken from one fetched
checkout of PR #12550 HEAD:

  1. `base` -- that checkout with *only* `transformer.py` replaced by the
     parent commit's file. Generation output `base/`.
  2. `head` -- that checkout as fetched. Generation output `head/`.

The two revisions differ in exactly two files -- the transformer module and its
unit test -- which is asserted against `git diff --name-only`, not assumed. The
unit test is not run here, so substituting the transformer alone is the whole
product difference between the arms.

Each arm runs the unchanged capture entrypoint
(`tests.e2e.accuracy.lingbot_world.prepare capture`) on the fetched profile as
it stands: all three cases, one warmup each, the profile's own chunk count,
deploy config and topology. Nothing else is varied -- no tracing, no timing
mode, no head intervention -- and both arms run sequentially inside one
allocation, so the only thing between them is the transformer source.

The only instrumentation is a CPU-only memory counter helper injected as inline
text into `pipeline.py` *inside each arm's isolated copy*; this working tree and
every product file stay untouched. It records one snapshot at entry into
`prepare_encode` (before any request geometry is read) and one after the chunk
index is advanced at the end of the final `post_decode` of each request, into
per-rank JSONL under the arm's own output (`LB_PEAK_DIR`). Peak counters are
reset at `prepare_encode` *after* the snapshot is written, so the startup and
prior-request peaks are retained and the overall peak of an arm is the maximum
over all its snapshots, warmups included.

The run fails unless both arms report a complete, clean generation, both saw the
same allocation and the same profile, each arm produced three complete 477-frame
videos, and each arm's four rank logs each contain three full-length request
ends. Failed arms keep their output and their logs. The outer CI shell wraps
this helper with its own independent `npu-smi` sampling, which this diagnostic
neither reads nor coordinates with. Remove this helper with the diagnostic PR.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import ablation_12225 as ab

# PR #12550 HEAD, and the parent it is compared against. The HEAD revision is
# the one `ab.fetch_source` pins, which is checked rather than restated.
HEAD_REVISION = "6c22f5b74ab5aa6241d7f4f7b906bb9f8ce86d9f"
BASE_REVISION = "9697ddd0becf76133f51977f70068af5df3ef25b"
# The one product file the arms differ in; the parent's copy is substituted into
# the base arm.
TRANSFORMER = "vllm_omni/diffusion/models/lingbot_world/transformer.py"
PIPELINE = "vllm_omni/diffusion/models/lingbot_world/pipeline.py"
ARMS = ("base", "head")
# The product revision each arm attests: the base arm is HEAD with the parent's
# transformer, and the transformer is the whole difference, so the parent
# revision is what its generation is recorded under.
PRODUCT_REVISION = {"base": BASE_REVISION, "head": HEAD_REVISION}
# What the unchanged profile must still describe, so a profile change is a
# failure here rather than a silently different comparison.
EXPECTED_CASES = 3
EXPECTED_FRAMES = 477
# One warmup session per case, as the unchanged capture always requests.
WARMUPS_PER_CASE = 1
# Four ranks of the A2B3 allocation, each ending three full-length requests --
# the three measured cases. Warmup requests also end, with fewer chunks, and are
# counted separately.
PEAK_RANKS = 4
FULL_REQUEST_ENDS = 3
PEAK_DIR_NAME = "peak"
# Inherited diagnostic settings from an outer job must not reach either arm: a
# stray trace or timing pin would change what is being measured.
DROPPED_ENVIRONMENT = ("LB_TRACE", "LB_REPLAY", "LB_TIMED", "LB_CHUNKS", "LB_EXPECT_SP", "LB_PEAK_DIR")

# The outer Buildkite build's provenance, snapshotted at import -- before any
# arm environment is pointed at a product revision under test -- and handed to
# both arms under the LB_ names, exactly as the #12225 helper does. The capture
# overwrites BUILDKITE_COMMIT with the revision it attests, so the real outer
# commit, branch, build number, PR and pipeline would otherwise be lost.
BUILD_METADATA = {name: os.environ[source] for name, source in ab.BUILD_ENVIRONMENT.items() if os.environ.get(source)}
BUILD_COMMIT = os.environ.get("BUILDKITE_COMMIT")

# Inline instrumentation, applied to the copies only. Module-level text first,
# then the two call sites, each anchored on an exact unique snippet.
PEAK_HELPER_ANCHOR = "logger = init_logger(__name__)\n"
PEAK_HELPER = '''
# --- temporary #12358 peak-memory diagnostic (injected into an isolated copy) ---
import json as _lb_json
import time as _lb_time

_LB_PEAK_DIR = os.environ.get("LB_PEAK_DIR")


def _lb_peak(event: str, state: Any, *, reset: bool = False) -> None:
    """Append one NPU memory snapshot for this rank, then optionally reset peaks.

    Pure counter reads plus a host-side JSONL append: nothing here allocates on
    the device, so the measurement does not move what it measures. The reset
    happens after the snapshot is written, which keeps the peak that preceded it
    (startup, or the previous request) in the record rather than discarding it.
    """
    if not _LB_PEAK_DIR:
        return
    try:
        npu = getattr(torch, "npu", None)
        if npu is None or not npu.is_available():
            return
        import torch.distributed as dist

        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else -1
        npu.synchronize()
        try:
            free, total = npu.mem_get_info()
        except (AttributeError, RuntimeError):
            free, total = -1, -1
        record = {
            "event": event,
            "rank": rank,
            "pid": os.getpid(),
            "time_ns": _lb_time.time_ns(),
            "device": int(npu.current_device()),
            "chunk_index": getattr(state, "chunk_index", None),
            "total_chunks": getattr(state, "total_chunks", None),
            "memory_allocated": int(npu.memory_allocated()),
            "memory_reserved": int(npu.memory_reserved()),
            "max_memory_allocated": int(npu.max_memory_allocated()),
            "max_memory_reserved": int(npu.max_memory_reserved()),
            "mem_get_info_free": int(free),
            "mem_get_info_total": int(total),
        }
        with open(os.path.join(_LB_PEAK_DIR, "rank%d.jsonl" % rank), "a") as handle:
            handle.write(_lb_json.dumps(record) + "\\n")
            handle.flush()
        if reset:
            npu.reset_peak_memory_stats()
    except Exception:
        # A diagnostic may not fail the generation it is observing; a missing
        # snapshot is caught by the rank-log verification instead.
        logger.exception("LB peak snapshot failed for %s", event)
'''

_PREPARE_ENCODE_DEF = "    def prepare_encode(self, state: StepRequestState, **kwargs: Any) -> StepRequestState:\n"

PEAK_EDITS = (
    # At entry, before any request geometry is parsed: nothing is assumed about
    # the requested shapes, and `total_chunks` is simply not known yet.
    (
        _PREPARE_ENCODE_DEF + "        del kwargs\n",
        _PREPARE_ENCODE_DEF + '        _lb_peak("prepare_encode", state, reset=True)\n        del kwargs\n',
    ),
    # After the committed chunk index is advanced, on the request's final chunk.
    (
        "        session_state.next_chunk_index += 1\n        state.chunk_index += 1\n",
        "        session_state.next_chunk_index += 1\n"
        "        state.chunk_index += 1\n"
        "        if state.request_denoise_completed:\n"
        '            _lb_peak("request_end", state)\n',
    ),
)


def _ignore(directory: str, names: list[str]) -> set[str]:
    return {name for name in names if name in ab.IGNORED or name.endswith(".egg-info")}


def git(checkout: Path, *arguments: str) -> str:
    return subprocess.check_output(["git", "-C", str(checkout), *arguments], text=True)


def fetch_base(checkout: Path) -> None:
    """Make the parent commit available in the same checkout, fetching if needed."""
    probe = subprocess.run(
        ["git", "-C", str(checkout), "cat-file", "-e", f"{BASE_REVISION}^{{commit}}"],
        check=False,
        capture_output=True,
    )
    if probe.returncode == 0:
        print(f"[base] {BASE_REVISION} already present in {checkout}", flush=True)
        return
    print(f"[base] fetching {BASE_REVISION} into {checkout}", flush=True)
    subprocess.run(
        ["git", "-c", "http.version=HTTP/1.1", "-C", str(checkout), "fetch", "--depth=1", "origin", BASE_REVISION],
        check=True,
        timeout=1800,
    )


def commit_parents(checkout: Path, revision: str) -> list[str]:
    """Parents read from the raw commit object, which a shallow graft cannot hide.

    `rev-parse <head>^` answers "no such revision" in a shallow checkout even
    once the parent object has been fetched, because the graft stays in place;
    the commit object itself always names its parents.
    """
    header = git(checkout, "cat-file", "commit", revision).split("\n\n", 1)[0]
    return [line.split(" ", 1)[1].strip() for line in header.splitlines() if line.startswith("parent ")]


def verify_revisions(checkout: Path) -> dict[str, object]:
    """Assert the two revisions differ only in the transformer and its unit test."""
    if ab.SOURCE_REVISION != HEAD_REVISION:
        raise RuntimeError(f"{ab.__name__} pins {ab.SOURCE_REVISION}, this diagnostic pins {HEAD_REVISION}")
    if ab.EXPECTED_FRAMES != EXPECTED_FRAMES:
        raise RuntimeError(
            f"{ab.__name__} expects {ab.EXPECTED_FRAMES} frames, this diagnostic expects {EXPECTED_FRAMES}"
        )
    parents = commit_parents(checkout, HEAD_REVISION)
    parent = parents[0] if len(parents) == 1 else ",".join(parents)
    if parent != BASE_REVISION:
        raise RuntimeError(f"{HEAD_REVISION} has parent {parent}, expected {BASE_REVISION}")
    changed = sorted(name for name in git(checkout, "diff", "--name-only", BASE_REVISION, HEAD_REVISION).splitlines())
    tests = [name for name in changed if name.startswith("tests/")]
    if len(changed) != 2 or TRANSFORMER not in changed or len(tests) != 1:
        raise RuntimeError(f"{BASE_REVISION}..{HEAD_REVISION} changes {changed}, expected {TRANSFORMER} and one test")
    return {"changed_files": changed, "unit_test": tests[0]}


def install_base_transformer(checkout: Path, source: Path) -> dict[str, str]:
    """Replace only `transformer.py` in `source` with the parent commit's file."""
    blob = subprocess.check_output(["git", "-C", str(checkout), "show", f"{BASE_REVISION}:{TRANSFORMER}"])
    target = source / TRANSFORMER
    head_digest = ab.sha256(target)
    target.write_bytes(blob)
    digest = ab.sha256(target)
    if digest == head_digest:
        raise RuntimeError(f"{TRANSFORMER} is identical at {BASE_REVISION} and {HEAD_REVISION}; nothing to compare")
    print(f"[base] substituted {TRANSFORMER} from {BASE_REVISION} ({digest[:12]})", flush=True)
    # The base arm keeps HEAD's unit test, which this diagnostic never runs.
    return {"transformer_sha256": digest, "head_transformer_sha256": head_digest}


def install_peak(source: Path) -> dict[str, str]:
    """Inject the counter helper and its two call sites into the copy's pipeline."""
    path = source / PIPELINE
    before = ab.sha256(path)
    text = path.read_text()
    for anchor, replacement in ((PEAK_HELPER_ANCHOR, PEAK_HELPER_ANCHOR + PEAK_HELPER), *PEAK_EDITS):
        if text.count(anchor) != 1:
            raise RuntimeError(f"{PIPELINE}: anchor occurs {text.count(anchor)} times, expected 1: {anchor!r}")
        text = text.replace(anchor, replacement)
    path.write_text(text)
    return {"pipeline_sha256_before": before, "pipeline_sha256": ab.sha256(path)}


def checked_profile(checkout: Path) -> dict:
    """The fetched NPU profile, read but never rewritten: the arms run it as is."""
    profile = ab.read_json(checkout / ab.PROFILE)
    if not profile:
        raise RuntimeError(f"{ab.PROFILE} is missing from {checkout}")
    cases = profile.get("cases") or []
    if len(cases) != EXPECTED_CASES or any("id" not in case or "seed" not in case for case in cases):
        raise RuntimeError(f"{ab.PROFILE} defines {len(cases)} usable cases, expected {EXPECTED_CASES}")
    if not isinstance(profile.get("num_chunks"), int) or profile["num_chunks"] <= 0:
        raise RuntimeError(f"{ab.PROFILE} sets num_chunks {profile.get('num_chunks')!r}")
    return profile


def allocation_identity(profile: dict) -> dict[str, object]:
    """The settings that fix the allocation both arms must share."""
    return {name: profile.get(name) for name in ("platform", "hardware", "cards", "dies", "lingbot_profile")}


def peak_report(peak_dir: Path, num_chunks: int) -> dict:
    """Summarize one arm's per-rank snapshots and check the expected rank logs."""
    present = sorted(path.name for path in peak_dir.iterdir() if path.is_file()) if peak_dir.is_dir() else []
    expected = [f"rank{rank}.jsonl" for rank in range(PEAK_RANKS)]
    ranks: dict[str, dict] = {}
    problems: list[str] = []
    for name in expected:
        path = peak_dir / name
        if not path.is_file():
            problems.append(f"{name}: missing")
            continue
        records, broken = [], 0
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                broken += 1
        full_ends = [r for r in records if r.get("event") == "request_end" and r.get("total_chunks") == num_chunks]
        entries = [r for r in records if r.get("event") == "prepare_encode"]
        ranks[name] = {
            "snapshots": len(records),
            "broken_lines": broken,
            "prepare_encode": len(entries),
            "request_ends": sum(1 for r in records if r.get("event") == "request_end"),
            "full_request_ends": len(full_ends),
            # Peaks are reset after each prepare_encode snapshot, so the arm's
            # overall peak is the maximum over every snapshot it wrote.
            "peak_allocated": max((int(r.get("max_memory_allocated") or 0) for r in records), default=None),
            "peak_reserved": max((int(r.get("max_memory_reserved") or 0) for r in records), default=None),
            "min_free_bytes": min(
                (int(r["mem_get_info_free"]) for r in records if "mem_get_info_free" in r), default=None
            ),
            "total_bytes": next((int(r["mem_get_info_total"]) for r in records if "mem_get_info_total" in r), None),
            "pids": sorted({r.get("pid") for r in records if r.get("pid") is not None}),
            "devices": sorted({r.get("device") for r in records if r.get("device") is not None}),
        }
        if broken:
            problems.append(f"{name}: {broken} unparsable lines")
        if not entries:
            problems.append(f"{name}: no prepare_encode snapshot")
        if len(full_ends) != FULL_REQUEST_ENDS:
            problems.append(f"{name}: {len(full_ends)} full request ends, expected {FULL_REQUEST_ENDS}")
    unexpected = sorted(set(present) - set(expected))
    if unexpected:
        problems.append(f"unexpected rank logs: {unexpected}")
    return {
        "path": peak_dir.as_posix(),
        "expected_ranks": PEAK_RANKS,
        "ranks": ranks,
        "unexpected": unexpected,
        "problems": problems[:20],
        "problem_count": len(problems),
        "peak_allocated": max((rank["peak_allocated"] or 0 for rank in ranks.values()), default=None),
        "peak_reserved": max((rank["peak_reserved"] or 0 for rank in ranks.values()), default=None),
        "complete": not problems and len(ranks) == PEAK_RANKS,
    }


def sample_hbm(path: Path, stop: threading.Event) -> None:
    """Preserve device-level memory samples without process or host details."""
    with path.open("w") as stream:
        while not stop.is_set():
            try:
                started = time.time_ns()
                result = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=8)
                table = result.stdout.partition("Process id")[0]
                rows = [line for line in table.splitlines() if "910B" in line or (" / " in line and "|" in line)]
                sample = {"start_ns": started, "end_ns": time.time_ns(), "rc": result.returncode, "rows": rows}
                print(json.dumps(sample), file=stream, flush=True)
            except FileNotFoundError:
                return
            except subprocess.TimeoutExpired:
                continue
            stop.wait(1)


def run_arm(arm: str, checkout: Path, profile: dict, args: argparse.Namespace) -> dict:
    """Run one arm of the comparison in its own fresh copy of the checkout."""
    work = Path(tempfile.mkdtemp(prefix=f"lingbot-12358-{arm}-", dir=args.work_dir))
    source = work / "source"
    output = (args.output / arm).resolve()
    peak_dir = output / PEAK_DIR_NAME
    try:
        print(f"[{arm}] copying {checkout} -> {source}", flush=True)
        shutil.copytree(checkout, source, symlinks=True, ignore=_ignore)
        record: dict[str, object] = {
            "arm": arm,
            "product_revision": PRODUCT_REVISION[arm],
            "head_revision": HEAD_REVISION,
            "base_revision": BASE_REVISION,
            "build_commit": BUILD_COMMIT,
            "lingbot_profile": profile["lingbot_profile"],
            "deploy_config": profile.get("deploy_config"),
            "num_chunks": profile["num_chunks"],
            "allocation": allocation_identity(profile),
            "peak_dir": peak_dir.as_posix(),
        }
        if arm == "base":
            files = install_base_transformer(checkout, source)
        else:
            files = {"transformer_sha256": ab.sha256(source / TRANSFORMER)}
        # Instrument the copy only, so no product file in this working tree is
        # ever touched, and the profile is left exactly as fetched.
        record["files"] = {**files, **install_peak(source)}
        profile_path = source / ab.PROFILE
        record["profile_sha256"] = ab.sha256(profile_path)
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
            print(f"[{arm}] dry run: copy prepared, instrumentation installed, capture skipped", flush=True)
            return {**record, "dry_run": True}
        peak_dir.mkdir(parents=True, exist_ok=True)
        paths = [str(source)]
        if inherited := os.environ.get("PYTHONPATH"):
            paths.append(inherited)
        environment = {
            **os.environ,
            **BUILD_METADATA,
            "PYTHONPATH": os.pathsep.join(paths),
            # The copy carries no .git, so the capture attests the revision this
            # arm's product is, not the outer image tag.
            "BUILDKITE_COMMIT": PRODUCT_REVISION[arm],
            "LB_PEAK_DIR": str(peak_dir),
        }
        for name in DROPPED_ENVIRONMENT:
            if name != "LB_PEAK_DIR":
                environment.pop(name, None)
        stop = threading.Event()
        sampler = threading.Thread(target=sample_hbm, args=(output / "hbm.jsonl", stop), daemon=True)
        sampler.start()
        try:
            result = subprocess.run(command, cwd=source, env=environment, check=False)
        finally:
            stop.set()
            sampler.join(timeout=10)
        summary = ab.summarize(output, result.returncode, profile["cases"])
        return {**record, **summary, "peak": peak_report(peak_dir, profile["num_chunks"])}
    finally:
        # The arm's output and rank logs live under --output and are kept even
        # when the arm fails; only the source copy is temporary.
        if args.keep_work:
            print(f"[{arm}] keeping {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Capture root; one subdirectory per arm")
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
        help=f"Local git repo already at {HEAD_REVISION}, carrying {BASE_REVISION}; offline --dry-run only",
    )
    parser.add_argument("--dry-run", action="store_true", help="Prepare and verify both arms without capturing")
    parser.add_argument("--keep-work", action="store_true", help="Keep the temporary copies for inspection")
    args = parser.parse_args()
    if args.source is not None and not args.dry_run:
        parser.error("--source is only accepted with --dry-run")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.work_dir is None:
        args.work_dir = ab.default_work_dir()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "issue": 12358,
        "head_revision": HEAD_REVISION,
        "base_revision": BASE_REVISION,
        "product_revisions": dict(PRODUCT_REVISION),
        "build_commit": BUILD_COMMIT,
        # The outer Buildkite provenance both arms are handed, so an uploaded
        # capture can be traced back to the build that produced it.
        "build": dict(BUILD_METADATA),
        "dry_run": args.dry_run,
        "warmups_per_case": WARMUPS_PER_CASE,
        "arms": {},
    }
    summary_path = args.output / "summary.json"
    ab.write_json(summary_path, summary)
    checkout = ab.verified_source(args.source.resolve()) if args.source else ab.fetch_source(args.work_dir)
    arms: dict[str, dict] = {}
    summary["arms"] = arms
    try:
        fetch_base(checkout)
        summary["revisions"] = verify_revisions(checkout)
        profile = checked_profile(checkout)
        summary["profile"] = {
            "path": ab.PROFILE,
            "sha256": ab.sha256(checkout / ab.PROFILE),
            "cases": [case["id"] for case in profile["cases"]],
            "num_chunks": profile["num_chunks"],
            "allocation": allocation_identity(profile),
        }
        ab.write_json(args.output / "npu.json", profile)
        ab.write_json(summary_path, summary)
        for arm in ARMS:
            print(f"=== {arm} ({PRODUCT_REVISION[arm]}) {profile['lingbot_profile']} ===", flush=True)
            try:
                arms[arm] = run_arm(arm, checkout, profile, args)
            except Exception as error:  # keep the remaining arm runnable
                arms[arm] = {"arm": arm, "error": f"{type(error).__name__}: {error}"}
                print(f"[{arm}] failed: {arms[arm]['error']}", file=sys.stderr, flush=True)
            ab.write_json(summary_path, summary)
    finally:
        if args.source is None:
            if args.keep_work:
                print(f"[source] keeping {checkout.parent}", flush=True)
            else:
                shutil.rmtree(checkout.parent, ignore_errors=True)
    failures: list[str] = []
    for arm in ARMS:
        document = arms.get(arm) or {"error": "arm did not run"}
        if "error" in document:
            failures.append(f"{arm}: {document['error']}")
        elif not args.dry_run:
            for reason, satisfied in (
                ("generation incomplete", document.get("complete")),
                ("device cleanup did not pass", document.get("cleanup_passed")),
                (
                    f"fewer than {EXPECTED_CASES} complete {EXPECTED_FRAMES}-frame videos",
                    document.get("cases_complete"),
                ),
                ("peak rank logs incomplete", (document.get("peak") or {}).get("complete")),
            ):
                if not satisfied:
                    failures.append(f"{arm}: {reason}")
    if not args.dry_run and all("error" not in (arms.get(arm) or {"error": "missing"}) for arm in ARMS):
        for name in ("visible_devices", "allocation", "profile_sha256"):
            values = {arm: arms[arm].get(name) for arm in ARMS}
            if values["base"] is None or values["base"] != values["head"]:
                failures.append(f"{name} differs between arms: {values}")
    summary["peak"] = {arm: (arms.get(arm) or {}).get("peak") for arm in ARMS}
    summary["comparable"] = not failures
    summary["failures"] = failures
    ab.write_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
