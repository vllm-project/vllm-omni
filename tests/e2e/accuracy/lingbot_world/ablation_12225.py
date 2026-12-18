# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary #12225 diagnostic: capture one SP4 session, then replay it at SP1.

The arm is built from the exact PR #12116 HEAD source, fetched once into a
temporary checkout: `post` is that source unchanged, `pre` is the inverse of
#10621 applied to it. One invocation runs that single arm twice, from two
separate fresh copies of the same checkout, inside the same job and the same
four-card allocation:

  1. `sp4` -- the fetched `a2_sp4` profile. Generation output `post/` (the mode
     directory) and trace `trace/`, both exactly as this helper always wrote
     them. Rank 0 records the session's noise draws.
  2. `gather` -- the same `a2_sp4` profile, unchanged, on the same four cards,
     replaying the recorded noise, with the temporary head probe gathering the
     hidden states before the head. Generation output `gather/` and trace
     `trace_gather/`.
  3. `pad` -- the same `a2_sp4` profile again, on the same four cards, replaying
     the same recorded noise, with the stock phase 4 and gather left in place and
     only the head's own GEMM padded from this rank's 1170 tokens to the global
     4680. Generation output `pad/` and trace `trace_pad/`.
  4. `sp1` -- a derived explicit `a2_sp1` profile on one card, replaying that
     recorded noise. Generation output `sp1/` and trace `trace_sp1/`.

Each stage runs the unchanged capture entrypoint inside its own hash-checked
copy of that checkout, so this working tree and every product file stay
untouched. `install_trace.install` wraps the denoising loop inside that copy,
dumping per-chunk tensors into the stage's trace directory;
`sp1_stage.install_staging` additionally stages the SP1 copy, and
`head_probe.install_head` instruments the head in every copy -- only the
`gather` copy additionally gathers before it, and only the `pad` copy pads the
head's GEMM. `timed.install_timing` is installed in the three SP4-topology
stages, which also run with `LB_TIMED=1`; the SP1 stage runs with `LB_TIMED=0`
and no timing patch. All four stages keep all four cards visible: only the
deploy profile narrows the engine to one rank, so the hardware contract, the
allocation and the cleanup gate are unchanged.

Captures one boardwalk-42 video per stage plus all four traces: no score gate
is applied here. The run fails unless every generation is complete and clean,
the expected trace file sets are exact, every rank wrote one head record per
measured probe, the allocation is identical across stages, and all thirteen rank
manifests (four SP4 ranks, four gather ranks, four pad ranks and the single SP1
rank) agree on every normalized noise hash. Remove this helper with the
diagnostic PR.
"""

from __future__ import annotations

import argparse
import copy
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
LINGBOT_PROFILE_SP1 = "a2_sp1"
# The derived profile is written beside the fetched deploy config, inside the
# copy's own package: `resolve_deploy_yaml` flags a LingBot deploy file from
# outside that directory as an explicit topology declaration, which would
# change how the profile is resolved.
DEPLOY_DIR = "vllm_omni/deploy"
SP1_DEPLOY_NAME = "lingbot_world_v2_stepwise_a2_sp1_12225.yaml"
# The only three settings `a2_sp1` changes, and the `a2_sp4` values it requires.
SP4_TOPOLOGY = {"devices": "0,1,2,3", "sequence_parallel_size": 4, "ulysses_degree": 4}
SP1_TOPOLOGY = {"devices": "0", "sequence_parallel_size": 1, "ulysses_degree": 1}
MODES = ("post", "pre")
# The capture first, then the three replays of it; no replay may run before the
# noise it replays exists.
STAGES = ("sp4", "gather", "pad", "sp1")
# The stages that keep the SP4 topology. They carry the timing patch and run
# with LB_TIMED=1; the SP1 stage takes neither.
TIMED_STAGES = ("sp4", "gather", "pad")
# PR #12116 HEAD; `post` is this source unchanged, `pre` is the #10621 inverse.
SOURCE_URL = "https://github.com/vllm-project/vllm-omni.git"
SOURCE_REVISION = "7177262ad8d75b5d793c2492bd2f0c370285f708"
TEMPLATE_CASE = "boardwalk-42"
EXPECTED_FRAMES = 477
# The one session each stage traces: 40 chunks of 4 denoising steps, one clean
# latent per chunk, one dump per rank, the initial latent and the 120 inter-step
# re-noise draws (3 latent frames per chunk). Only the chunk count is passed to
# the capture (LB_CHUNKS); the remaining counts describe what `install_trace` is
# expected to write.
TRACE_CHUNKS = 40
TRACE_STEPS = 4
TRACE_RANKS = 4
TRACE_RANKS_SP1 = 1
TRACE_DRAWS = 120
# One head-probe record per measured probe, per rank: the head probe is inert
# outside the traced begin()/finish() windows.
HEAD_ROWS = TRACE_CHUNKS * TRACE_STEPS
# The outer Buildkite build's own provenance, snapshotted here -- before any
# stage environment is pointed at the source revision under test -- and handed
# to every stage under the LB_ names. The capture overwrites BUILDKITE_COMMIT
# with the pinned revision it attests, so the real outer commit would otherwise
# be unavailable to the stage; the branch, build number, PR and pipeline are
# read from the standard Buildkite settings and forwarded verbatim.
BUILD_ENVIRONMENT = {
    "LB_BUILD_SHA": "BUILDKITE_COMMIT",
    "LB_BUILD_BRANCH": "BUILDKITE_BRANCH",
    "LB_BUILD_NUMBER": "BUILDKITE_BUILD_NUMBER",
    "LB_PR": "BUILDKITE_PULL_REQUEST",
    "LB_PIPELINE": "BUILDKITE_PIPELINE_SLUG",
}


def _build_metadata() -> dict[str, str]:
    """The outer build's provenance under the LB_ names.

    Unset or empty settings are dropped rather than forwarded as "", so a local
    run outside Buildkite passes none of these instead of passing blanks.
    """
    metadata: dict[str, str] = {}
    for name, source in BUILD_ENVIRONMENT.items():
        value = os.environ.get(source)
        if value:
            metadata[name] = value
    return metadata


BUILD_METADATA = _build_metadata()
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
    if profile.get("lingbot_profile") != LINGBOT_PROFILE:
        raise RuntimeError(f"{PROFILE} selects {profile.get('lingbot_profile')}, expected {LINGBOT_PROFILE}")
    if Path(profile.get("deploy_config", "")).parent.as_posix() != DEPLOY_DIR:
        raise RuntimeError(f"{PROFILE} deploy config {profile.get('deploy_config')} is not under {DEPLOY_DIR}")
    return {**profile, "lingbot_profile": LINGBOT_PROFILE, "cases": [templates[0]]}


def sp1_profile(profile: dict) -> dict:
    """The same traced session, served by the derived single-rank profile.

    Only the profile name and the deploy config it is looked up in change: the
    workload, the case, and `cards`/`dies` are those of the SP4 profile, so the
    capture still demands and attests the full four-card allocation.
    """
    derived = copy.deepcopy(profile)
    derived["lingbot_profile"] = LINGBOT_PROFILE_SP1
    derived["deploy_config"] = f"{DEPLOY_DIR}/{SP1_DEPLOY_NAME}"
    if derived == profile:
        raise RuntimeError("The SP1 profile is indistinguishable from the SP4 profile")
    return derived


def _load_yaml(path: Path) -> dict:
    """Read a deploy YAML exactly as the product does, as plain containers."""
    from omegaconf import OmegaConf

    document = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    if not isinstance(document, dict):
        raise RuntimeError(f"{path} is not a YAML mapping")
    return document


def changed_paths(before: object, after: object, prefix: tuple = ()) -> set[tuple]:
    """Every path at which two plain container trees differ."""
    if isinstance(before, dict) and isinstance(after, dict):
        paths: set[tuple] = set()
        for key in set(before) | set(after):
            if key not in before or key not in after:
                paths.add(prefix + (key,))
            else:
                paths |= changed_paths(before[key], after[key], prefix + (key,))
        return paths
    if isinstance(before, list) and isinstance(after, list):
        if len(before) != len(after):
            return {prefix}
        paths = set()
        for index, (left, right) in enumerate(zip(before, after)):
            paths |= changed_paths(left, right, prefix + (index,))
        return paths
    return set() if before == after else {prefix}


def derive_sp1_deploy(source: Path, relative: str) -> str:
    """Add an explicit `a2_sp1` profile to a temporary copy of the deploy config.

    `a2_sp1` is a deep copy of the fetched `a2_sp4` profile with exactly three
    settings changed -- the stage's visible `devices`, `sequence_parallel_size`
    and `ulysses_degree` -- which is asserted, not assumed. Both profiles are
    saved in the written file, and the fetched config and every other profile in
    it are left byte-identical in meaning (any YAML anchors are expanded, which
    the reload check verifies). Returns the new config's path relative to
    `source`.
    """
    original = source / relative
    if not original.is_file():
        raise RuntimeError(f"{relative} is missing from {source}")
    document = _load_yaml(original)
    platform = ((document.get("platforms") or {}).get("npu")) or {}
    profiles = platform.get("lingbot_profiles")
    if not isinstance(profiles, dict) or LINGBOT_PROFILE not in profiles:
        raise RuntimeError(f"{relative} defines no npu profile {LINGBOT_PROFILE}")
    if LINGBOT_PROFILE_SP1 in profiles:
        raise RuntimeError(f"{relative} already defines {LINGBOT_PROFILE_SP1}")
    sp4 = profiles[LINGBOT_PROFILE]
    stages = sp4.get("stages") if isinstance(sp4, dict) else None
    if not isinstance(stages, list) or len(stages) != 1 or not isinstance(stages[0], dict):
        raise RuntimeError(f"{LINGBOT_PROFILE} must define exactly one stage")
    parallel = stages[0].get("parallel_config")
    if not isinstance(parallel, dict):
        raise RuntimeError(f"{LINGBOT_PROFILE} stage has no parallel_config")
    observed = {
        "devices": stages[0].get("devices"),
        **{name: parallel.get(name) for name in ("sequence_parallel_size", "ulysses_degree")},
    }
    if observed != SP4_TOPOLOGY:
        raise RuntimeError(f"{LINGBOT_PROFILE} topology is {observed}, expected {SP4_TOPOLOGY}")
    derived = copy.deepcopy(sp4)
    derived["stages"][0]["devices"] = SP1_TOPOLOGY["devices"]
    for name in ("sequence_parallel_size", "ulysses_degree"):
        derived["stages"][0]["parallel_config"][name] = SP1_TOPOLOGY[name]
    expected = {
        ("stages", 0, "devices"),
        ("stages", 0, "parallel_config", "sequence_parallel_size"),
        ("stages", 0, "parallel_config", "ulysses_degree"),
    }
    difference = changed_paths(sp4, derived)
    if difference != expected:
        raise RuntimeError(f"{LINGBOT_PROFILE_SP1} changes {sorted(difference)}, expected {sorted(expected)}")
    profiles[LINGBOT_PROFILE_SP1] = derived
    target = source / DEPLOY_DIR / SP1_DEPLOY_NAME
    if not target.parent.is_dir():
        raise RuntimeError(f"{DEPLOY_DIR} is missing from {source}")
    if target.exists():
        raise RuntimeError(f"{target} already exists; start from a clean checkout")
    from omegaconf import OmegaConf

    target.write_text(OmegaConf.to_yaml(OmegaConf.create(document), sort_keys=False))
    if _load_yaml(target) != document:
        raise RuntimeError(f"{target} does not reload as the derived deploy config")
    print(f"[sp1] derived {LINGBOT_PROFILE_SP1} from {LINGBOT_PROFILE} in {target}", flush=True)
    return target.relative_to(source).as_posix()


def expected_trace_files(*, ranks: int, noise: bool) -> list[str]:
    """Every file one traced session must leave in its trace root.

    `noise` selects a capture, which additionally records the pinned draws; a
    replay reads them from the capture's root and writes none of its own.
    """
    names = [f"c{chunk:02d}s{step}.npz" for chunk in range(TRACE_CHUNKS) for step in range(TRACE_STEPS)]
    names += [f"clean{chunk:02d}.npy" for chunk in range(TRACE_CHUNKS)]
    names += [f"rank{rank}.json" for rank in range(ranks)]
    names += [f"head{rank}.jsonl" for rank in range(ranks)]
    if noise:
        names.append("initial.npy")
        names += [f"r{index:03d}.npy" for index in range(TRACE_DRAWS)]
    return names


def noise_files() -> list[str]:
    """The pinned-noise files a replay reads, as written by the capture."""
    return ["initial.npy", *(f"r{index:03d}.npy" for index in range(TRACE_DRAWS))]


def missing_noise(trace: Path) -> list[str]:
    return [name for name in noise_files() if not (trace / name).is_file()]


def head_rows(trace: Path, ranks: int) -> dict[str, int]:
    """Per-rank head-probe record counts; -1 marks a head file that is missing."""
    counts = {}
    for rank in range(ranks):
        path = trace / f"head{rank}.jsonl"
        counts[f"head{rank}"] = (
            sum(1 for line in path.read_text().splitlines() if line.strip()) if path.is_file() else -1
        )
    return counts


def verify_trace(trace: Path, *, ranks: int, noise: bool) -> dict:
    """Check one captured trace against its exact expected file set."""
    expected = expected_trace_files(ranks=ranks, noise=noise)
    present: set[str] = {path.name for path in trace.iterdir() if path.is_file()} if trace.is_dir() else set()
    missing = [name for name in expected if name not in present]
    unexpected = sorted(present.difference(expected))
    rows = head_rows(trace, ranks)
    # A head file with the wrong row count means the probe window moved: it fired
    # outside the measured probes, or missed some of them.
    short = sorted(name for name, count in rows.items() if count != HEAD_ROWS)
    return {
        "path": trace.as_posix(),
        "expected_files": len(expected),
        "present_files": len(present),
        "missing_count": len(missing),
        # Truncated: a failed capture can miss every file.
        "missing": missing[:20],
        "unexpected_count": len(unexpected),
        "unexpected": unexpected[:20],
        "expected_head_rows": HEAD_ROWS,
        "head_rows": rows,
        "head_wrong_rows": short,
        # A replay that still wrote noise files, or a stray rank dump, is a
        # changed trace contract rather than a complete one.
        "complete": not missing and not unexpected and not short,
    }


def compare_hashes(plans: dict[str, dict]) -> dict:
    """Compare the normalized noise hashes of all thirteen traced ranks.

    The four SP4 capture ranks, the four gather replay ranks, the four pad
    replay ranks and the single SP1 replay rank must record the same initial
    draw and the same 120 re-noise draws; the manifests are also checked for the
    rank, world size and mode each stage must report.
    """
    records = {
        f"{name}:rank{rank}": read_json(plans[name]["trace"] / f"rank{rank}.json")
        for name in STAGES
        for rank in range(plans[name]["ranks"])
    }
    expected_draws = [f"r{index:03d}" for index in range(TRACE_DRAWS)]
    problems: list[str] = []
    for label, document in records.items():
        stage, rank = label.split(":rank")
        if not document:
            problems.append(f"{label}: no rank manifest")
            continue
        wanted = {
            "rank": int(rank),
            "world_size": plans[stage]["world_size"],
            "mode": "capture" if plans[stage]["replay"] is None else "replay",
            "chunks": TRACE_CHUNKS,
        }
        for name, value in wanted.items():
            if document.get(name) != value:
                problems.append(f"{label}: {name} is {document.get(name)!r}, expected {value!r}")
        if sorted(document.get("renoise") or {}) != expected_draws:
            problems.append(f"{label}: {len(document.get('renoise') or {})} re-noise draws, expected {TRACE_DRAWS}")
    present = [label for label, document in records.items() if document]
    mismatched: list[str] = []
    for name in ("initial", *expected_draws):
        values = {
            label: records[label].get("initial")
            if name == "initial"
            else (records[label].get("renoise") or {}).get(name)
            for label in present
        }
        distinct = set(values.values())
        if len(distinct) != 1 or None in distinct:
            mismatched.append(name)
    return {
        "ranks": sorted(records),
        "ranks_present": sorted(present),
        "draws": 1 + TRACE_DRAWS,
        "mismatched_count": len(mismatched),
        "mismatched": mismatched[:20],
        "problem_count": len(problems),
        "problems": problems[:20],
        "identical": not mismatched and not problems and len(present) == len(records),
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


def stage_plans(mode: str, output: Path, profiles: dict[str, dict]) -> dict[str, dict]:
    """Per-stage output, trace root, replay source and expected topology.

    The SP4 stage keeps this helper's original layout -- `<mode>/` beside
    `trace/` -- so only the gather, pad and SP1 stages add paths. All three
    replays read their pinned noise from the capture's trace root.
    """
    output = output.resolve()
    capture_trace = output / "trace"
    return {
        "sp4": {
            "stage": "sp4",
            "profile": profiles["sp4"],
            "output": output / mode,
            "trace": capture_trace,
            "replay": None,
            "world_size": TRACE_RANKS,
            "ranks": TRACE_RANKS,
            "noise": True,
        },
        # Byte-identical to the SP4 stage apart from the pinned noise and the
        # paths: the same `a2_sp4` profile, deploy config and four-card topology,
        # so only the head probe's gather distinguishes the two.
        "gather": {
            "stage": "gather",
            "profile": profiles["gather"],
            "output": output / "gather",
            "trace": output / "trace_gather",
            "replay": capture_trace,
            "world_size": TRACE_RANKS,
            "ranks": TRACE_RANKS,
            "noise": False,
        },
        # Also byte-identical to the SP4 stage apart from the pinned noise and
        # the paths -- the same `a2_sp4` profile, deploy config and four-card
        # topology, and the product's own phase 4 and gather -- so only the
        # head probe's padded GEMM distinguishes the two.
        "pad": {
            "stage": "pad",
            "profile": profiles["pad"],
            "output": output / "pad",
            "trace": output / "trace_pad",
            "replay": capture_trace,
            "world_size": TRACE_RANKS,
            "ranks": TRACE_RANKS,
            "noise": False,
        },
        "sp1": {
            "stage": "sp1",
            "profile": profiles["sp1"],
            "base_deploy": profiles["sp4"]["deploy_config"],
            "output": output / "sp1",
            "trace": output / "trace_sp1",
            "replay": capture_trace,
            "world_size": TRACE_RANKS_SP1,
            "ranks": TRACE_RANKS_SP1,
            "noise": False,
        },
    }


def run_stage(plan: dict, mode: str, checkout: Path, args: argparse.Namespace) -> dict:
    """Run one stage of the arm in its own fresh copy of the checkout."""
    stage = plan["stage"]
    label = f"{mode}/{stage}"
    profile = plan["profile"]
    delta = read_json(DELTAS / f"{mode}.json")
    if not delta:
        raise RuntimeError(f"Missing delta for {mode}; regenerate with .lbinput/generate.py")
    work = Path(tempfile.mkdtemp(prefix=f"lingbot-12225-{mode}-{stage}-", dir=args.work_dir))
    source = work / "source"
    try:
        print(f"[{label}] copying {checkout} -> {source}", flush=True)
        shutil.copytree(checkout, source, symlinks=True, ignore=_ignore)
        record: dict[str, object] = {
            "stage": stage,
            "mode": mode,
            "source_revision": SOURCE_REVISION,
            "build_commit": BUILD_COMMIT,
            "lingbot_profile": profile["lingbot_profile"],
            "deploy_config": profile["deploy_config"],
            "files": apply_delta(source, delta),
        }
        # Wrap the denoising loop in the hash-checked copy only, after its
        # checksums are verified, so the instrumentation never reaches a
        # product file in this working tree.
        from .install_trace import install

        install(source)
        if stage == "sp1":
            derived = derive_sp1_deploy(source, plan["base_deploy"])
            if derived != profile["deploy_config"]:
                raise RuntimeError(f"Derived {derived}, but the profile names {profile['deploy_config']}")
            from .sp1_stage import install_staging

            install_staging(source)
        # After the trace and staging patches, so every anchor is matched
        # against the fully patched copy. Only the gather stage moves the SP
        # output gather ahead of the head and only the pad stage pads the head's
        # own GEMM -- the two are mutually exclusive and no stage takes both;
        # every stage records the head's exact input, conditioning and output
        # bytes.
        from .head_probe import install_head

        gather_first = stage == "gather"
        pad = stage == "pad"
        install_head(source, gather_first=gather_first, pad=pad)
        record["gather_first"] = gather_first
        record["pad"] = pad
        # Last, and only for the three stages that keep the SP4 topology. The
        # timing patch is owned by its own assignment; this helper only installs
        # it and arms it through LB_TIMED.
        timed = stage in TIMED_STAGES
        if timed:
            from .timed import install_timing

            install_timing(source)
        record["timed"] = timed
        trace = plan["trace"]
        record["trace"] = trace.as_posix()
        profile_path = source / PROFILE
        write_json(profile_path, profile)
        output = plan["output"]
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
        record["replay"] = plan["replay"].as_posix() if plan["replay"] is not None else None
        record["expect_sp"] = plan["world_size"]
        if args.dry_run:
            print(
                f"[{label}] dry run: deltas verified, trace and head probe"
                f"{' and timing' if timed else ''} installed, profile written, capture skipped",
                flush=True,
            )
            return {**record, "dry_run": True}
        paths = [str(source)]
        if inherited := os.environ.get("PYTHONPATH"):
            paths.append(inherited)
        # The copy carries no .git, so the capture attests the fetched source
        # revision rather than the outer image tag.
        environment = {
            **os.environ,
            **BUILD_METADATA,
            "PYTHONPATH": os.pathsep.join(paths),
            "BUILDKITE_COMMIT": SOURCE_REVISION,
            "LB_TRACE": str(trace),
            "LB_CHUNKS": str(TRACE_CHUNKS),
            "LB_EXPECT_SP": str(plan["world_size"]),
            # Armed for the three SP4-topology stages, explicitly disarmed for
            # SP1, so no stage falls back to an inherited setting.
            "LB_TIMED": "1" if timed else "0",
        }
        if plan["replay"] is None:
            # A capture must draw its own noise, even if the job inherited a pin.
            environment.pop("LB_REPLAY", None)
        else:
            environment["LB_REPLAY"] = str(plan["replay"])
        result = subprocess.run(command, cwd=source, env=environment, check=False)
        if timed:
            record["timing"] = read_json(output / "candidate" / "boardwalk-42" / "timing-status.json")
        return {**record, **summarize(output, result.returncode, profile["cases"])}
    finally:
        if args.keep_work:
            print(f"[{label}] keeping {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Capture root; one subdirectory per stage")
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
    # One pair of trace roots per invocation: a second arm would overwrite them.
    if len(modes) != 1:
        parser.error("Exactly one mode runs per invocation; each trace root holds a single arm")
    if args.source is not None and not args.dry_run:
        parser.error("--source is only accepted with --dry-run")
    (mode,) = modes
    args.output.mkdir(parents=True, exist_ok=True)
    if args.work_dir is None:
        args.work_dir = default_work_dir()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "issue": 12225,
        "source_revision": SOURCE_REVISION,
        "build_commit": BUILD_COMMIT,
        # The outer Buildkite provenance each stage is handed, so an uploaded
        # capture can be traced back to the build that produced it.
        "build": BUILD_METADATA,
        "dry_run": args.dry_run,
        "mode": mode,
        "stages": {},
    }
    summary_path = args.output / "summary.json"
    write_json(summary_path, summary)
    checkout = verified_source(args.source.resolve()) if args.source else fetch_source(args.work_dir)
    profile = ablation_profile(checkout)
    # `gather` and `pad` are the SP4 profile itself, not copies of it.
    profiles = {"sp4": profile, "gather": profile, "pad": profile, "sp1": sp1_profile(profile)}
    summary["cases"] = [case["id"] for case in profile["cases"]]
    summary["lingbot_profiles"] = {name: profiles[name]["lingbot_profile"] for name in STAGES}
    # Both profiles are saved so the uploaded captures can be scored later with
    # the same profile content each `generation.json` records in its contract.
    write_json(args.output / "npu.json", profiles["sp4"])
    write_json(args.output / "npu_sp1.json", profiles["sp1"])
    plans = stage_plans(mode, args.output, profiles)
    stages: dict[str, dict] = {}
    summary["stages"] = stages
    write_json(summary_path, summary)
    try:
        for name in STAGES:
            plan = plans[name]
            plan["trace"].mkdir(parents=True, exist_ok=True)
            print(f"=== {mode} {name} ({plan['profile']['lingbot_profile']}) ===", flush=True)
            pending = [] if args.dry_run or plan["replay"] is None else missing_noise(plan["replay"])
            if pending:
                # Replaying an incomplete capture would pin nothing and quietly
                # compare two independent sessions.
                stages[name] = {
                    "stage": name,
                    "mode": mode,
                    "error": f"{plan['replay'].as_posix()} is missing {len(pending)} pinned noise files "
                    f"(first: {pending[0]}); replay not attempted",
                }
                print(f"[{mode}/{name}] skipped: {stages[name]['error']}", file=sys.stderr, flush=True)
                write_json(summary_path, summary)
                continue
            try:
                stages[name] = run_stage(plan, mode, checkout, args)
            except Exception as error:  # keep the remaining stage runnable
                stages[name] = {"stage": name, "mode": mode, "error": f"{type(error).__name__}: {error}"}
                print(f"[{mode}/{name}] failed: {stages[name]['error']}", file=sys.stderr, flush=True)
            write_json(summary_path, summary)
    finally:
        if args.source is None:
            if args.keep_work:
                print(f"[source] keeping {checkout.parent}", flush=True)
            else:
                shutil.rmtree(checkout.parent, ignore_errors=True)
    failures: list[str] = []
    for name in STAGES:
        arm = stages.get(name) or {"error": "stage did not run"}
        if "error" in arm:
            failures.append(f"{name}: {arm['error']}")
        elif not args.dry_run:
            for reason, satisfied in (
                ("timing failed", name not in TIMED_STAGES or (arm.get("timing") or {}).get("passed")),
                ("generation incomplete", arm.get("complete")),
                ("device cleanup did not pass", arm.get("cleanup_passed")),
                ("case output incomplete", arm.get("cases_complete")),
            ):
                if not satisfied:
                    failures.append(f"{name}: {reason}")
    traces = hashes = None
    if not args.dry_run:
        traces = {
            name: verify_trace(plans[name]["trace"], ranks=plans[name]["ranks"], noise=plans[name]["noise"])
            for name in STAGES
        }
        for name, report in traces.items():
            if not report["complete"]:
                failures.append(
                    f"{name}: trace set changed ({report['missing_count']} missing, "
                    f"{report['unexpected_count']} unexpected)"
                )
        hashes = compare_hashes(plans)
        if not hashes["identical"]:
            failures.append(
                f"hashes: {hashes['mismatched_count']} of {hashes['draws']} draws differ across "
                f"{len(hashes['ranks'])} ranks, {hashes['problem_count']} manifest problems"
            )
        allocation = {name: (stages.get(name) or {}).get("visible_devices") for name in STAGES}
        summary["visible_devices"] = allocation
        if all("error" not in (stages.get(name) or {"error": "missing"}) for name in STAGES) and (
            allocation["sp4"] is None or any(allocation[name] != allocation["sp4"] for name in STAGES)
        ):
            failures.append(f"allocation changed between stages: {allocation}")
    summary["traces"] = traces
    summary["hashes"] = hashes
    summary["comparable"] = not failures
    summary["failures"] = failures
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
