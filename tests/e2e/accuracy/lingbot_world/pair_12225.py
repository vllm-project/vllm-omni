# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary #12225 diagnostic: 24 paired sessions, post- against pre-#10621 time math.

Two runs, one per invocation, each 3 scenes x 8 seeds:

* default, the holdout: `post` and `pre` on seeds 50..57, which no earlier run
  used (the first pair run, #15044, used 42..49);
* `--repeat-current`: `post` alone on the original seeds 42..49, an independent
  repeat of the frozen `post` capture of #15044.

Both arms are built from one pinned runtime source, fetched once into a
temporary checkout and copied once per arm. `post` keeps the sampler as it is.
`pre` restores only the pre-#10621 schedule: continuous warped timesteps, one
sigma shared by inversion and re-noising, and FP32 timestep tensors. Noise
generation, the x0 inversion, the transformer and the deployment are the same
files in both copies.

Both copies also record the noise their workers actually draw (`pair_trace.py`).
The run counts as comparable only when every session drew its 1 + 120 tensors
from the case's seed, identically on all four ranks and in both arms (in the one
arm of `--repeat-current`; its records are uploaded for comparison with those of
#15044). Captures videos only: no score gate is applied here. Remove with the
diagnostic PR.

Proposed acceptance rule, frozen before either run and scored offline. With
8 seeds per scene, the mean of candidate minus reference score must be

* >= -0.020 over all 24 pairs,
* >= -0.030 within each scene, and
* >= -0.100 for each single pair.

It is applied to the repeat `post` against the #15044 `post`, and to holdout
A against B, with the reversed direction as a stress case. The scorer is checked
on identical inputs with synthetic drops, each tested in isolation: 0.025
overall, 0.04 in one scene, 0.11 in one pair; each must be rejected. The
thresholds are not tuned on the holdout.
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

PROFILE = "tests/e2e/accuracy/lingbot_world/configs/npu.json"
PACKAGE = "vllm_omni/diffusion/models/lingbot_world"
PIPELINE = f"{PACKAGE}/pipeline.py"
DMD_BLOCK = f"{PACKAGE}/dmd_block.py"
TRACE = "pair_trace.py"
MODES = ("post", "pre")
# Runtime #12550; `post` is this sampler unchanged, `pre` restores the #10621 time math.
SOURCE_URL = "https://github.com/tzhouam/vllm-omni.git"
SOURCE_REVISION = "6c22f5b74ab5aa6241d7f4f7b906bb9f8ce86d9f"
BASE_SHA256 = {
    PIPELINE: "ca93044ae19921e5d29370e73096715acac53c445946fe1f3d8bb8e3358da6f6",
    DMD_BLOCK: "dce51dcd130fda0cef5f52df16d9cadb2a1dcc67b7dc5078e96e5cd11bdb62a5",
}
SCENES = ("boardwalk", "blossom", "street")
SEEDS = (50, 51, 52, 53, 54, 55, 56, 57)  # holdout
# `--repeat-current`: the seeds of #15044, `post` only.
REPEAT_SEEDS = (42, 43, 44, 45, 46, 47, 48, 49)
REPEAT_MODES = ("post",)
REQUIRED_PROFILE = {"platform": "npu", "dies": 4, "num_chunks": 40, "lingbot_profile": "a2_sp4"}
RANKS = 4
EXPECTED_DEVICES = [{"name": "Ascend910B3", "total_bytes": 65452113920}] * RANKS
DRAWS = 120  # 40 chunks x 3 re-noise draws, after the one initial draw
DEVICE = "npu"
EXPECTED_FRAMES = 477
TIMESTEP_DTYPE = {"post": "torch.int64", "pre": "torch.float32"}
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

# (old, new) replacements; each `old` must occur exactly once in the pinned file.
_IMPORT = (
    "from diffusers.utils.torch_utils import randn_tensor\n",
    "from diffusers.utils.torch_utils import randn_tensor\n\n"
    "import vllm_omni.diffusion.models.lingbot_world.pair_trace as _pair_trace\n",
)
# Both arms: observe the draws without touching the expressions that make them.
TRACE_EDITS = {
    PIPELINE: (
        _IMPORT,
        (
            """            "camera_embedding_cache": camera_embedding_cache,
        }
""",
            """            "camera_embedding_cache": camera_embedding_cache,
        }
        _pair_trace.start(state.extra["initial_noise"], state.extra["schedule"], inputs.generator)
""",
        ),
    ),
    DMD_BLOCK: (
        _IMPORT,
        (
            """        # Checkpoint channel contract:
""",
            """        _pair_trace.probe(timestep_value, timestep)
        # Checkpoint channel contract:
""",
        ),
        (
            """        noise = randn_tensor(current_latents.shape, generator=generator, device=self.device, dtype=torch.float32)
""",
            """        noise = randn_tensor(current_latents.shape, generator=generator, device=self.device, dtype=torch.float32)
        _pair_trace.renoise(noise, generator, sigma, next_sigma)
""",
        ),
    ),
}
# `pre` only: the schedule and timestep dtype hunks of #10621, reversed.
PRE_EDITS = {
    PIPELINE: (
        (
            """    scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0)
    scheduler.set_timesteps(1000, device="cpu", shift=flow_shift)
    steps = []
    for index in LINGBOT_DMD_TIMESTEP_INDICES:
        timestep = scheduler.timesteps[index]
        inversion_index = int((scheduler.timesteps - timestep).abs().argmin().item())
        noise_index = scheduler.index_for_timestep(timestep)
        steps.append(
            LingBotDMDStep(
                int(timestep.item()),
                float(scheduler.sigmas[inversion_index].item()),
                float(scheduler.sigmas[noise_index].item()),
            )
        )
    return tuple(steps)
""",
            """    base_sigmas = torch.tensor((1000, 750, 500, 250), dtype=torch.float64) / 1000
    shifted_numerators = flow_shift * base_sigmas
    shifted_sigmas = shifted_numerators / ((1.0 - base_sigmas) + shifted_numerators)
    warped_timesteps = shifted_sigmas * 1000
    return tuple(
        LingBotDMDStep(float(timestep), float(sigma), float(sigma))
        for timestep, sigma in zip(warped_timesteps.tolist(), shifted_sigmas.tolist(), strict=True)
    )
""",
        ),
        (
            """            [step.timestep for step in extra["schedule"]],
            device=self.device,
            dtype=torch.int64,
""",
            """            [step.timestep for step in extra["schedule"]],
            device=self.device,
            dtype=torch.float32,
""",
        ),
    ),
    DMD_BLOCK: (
        (
            "timestep = torch.full((1,), timestep_value, device=self.device, dtype=torch.int64)\n",
            "timestep = torch.full((1,), float(timestep_value), device=self.device, dtype=torch.float32)\n",
        ),
    ),
}


def default_work_dir() -> Path:
    """Prefer the roomy filesystem holding the checkout, fall back to /tmp."""
    parent = Path(__file__).resolve().parents[4].parent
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


def patch_source(source: Path, mode: str) -> dict[str, dict[str, str]]:
    """Edit the two pinned runtime files of one arm's copy and add the recorder."""
    files = {}
    for relative, expected in BASE_SHA256.items():
        path = source / relative
        base = sha256(path)
        if base != expected:
            raise RuntimeError(f"{relative}: sha256 {base} != pinned {expected}")
        text = path.read_text()
        for old, new in (PRE_EDITS[relative] if mode == "pre" else ()) + TRACE_EDITS[relative]:
            if text.count(old) != 1:
                raise RuntimeError(f"{relative}: anchor occurs {text.count(old)} times, expected 1:\n{old}")
            text = text.replace(old, new)
        compile(text, relative, "exec")
        path.write_text(text)
        files[relative] = {"base": base, "patched": sha256(path)}
    shutil.copyfile(Path(__file__).with_name(TRACE), source / PACKAGE / TRACE)
    return files


def pair_profile(checkout: Path, seeds: tuple[int, ...] = SEEDS) -> dict:
    """The fetched NPU profile, settings kept, with the 24 scene-seed sessions."""
    profile = read_json(checkout / PROFILE)
    actual = {name: profile.get(name) for name in REQUIRED_PROFILE}
    # A warmup as long as a measured session would be recorded as one.
    if actual != REQUIRED_PROFILE or profile.get("warmup_num_chunks") == profile.get("num_chunks"):
        raise RuntimeError(f"{PROFILE} is not the expected A2 SP4 40-chunk workload: {actual}")
    templates = {case["id"]: case for case in profile["cases"]}
    if missing := [scene for scene in SCENES if f"{scene}-42" not in templates]:
        raise RuntimeError(f"{PROFILE} has no seed-42 case for: {', '.join(missing)}")
    cases = [{**templates[f"{scene}-42"], "id": f"{scene}-{seed}", "seed": seed} for scene in SCENES for seed in seeds]
    return {**profile, "cases": cases}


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
        "hardware": generation.get("hardware"),
        "candidate_revision": generation.get("candidate_revision"),
        "deploy_sha256": (generation.get("contract") or {}).get("deploy_sha256"),
        "cases_complete": len(complete_cases) == len(cases),
        "incomplete_cases": [case_id for case_id in results if case_id not in complete_cases],
        "cases": results,
    }


def load_noise(mode: str, directory: Path, cases: list[dict]) -> tuple[dict[str, dict], list[str]]:
    """One arm's records, by case in execution order, agreed on by every rank."""
    errors = []
    expected = {f"s{index:02d}-rank{rank}.json" for index in range(len(cases)) for rank in range(RANKS)}
    found = {path.name for path in directory.iterdir()}
    if found != expected:
        errors.append(f"{mode}: records are not {len(cases)} sessions x {RANKS} ranks: {sorted(found ^ expected)}")
    sessions = {}
    for index, case in enumerate(cases):
        ranks = [read_json(directory / f"s{index:02d}-rank{rank}.json") for rank in range(RANKS)]
        first = {name: value for name, value in ranks[0].items() if name not in ("rank", "device")}
        problems = []
        for rank, record in enumerate(ranks):
            if (record.get("session"), record.get("rank"), record.get("world_size")) != (index, rank, RANKS):
                problems.append(f"rank {rank} identity")
            elif not str(record.get("device")).startswith(DEVICE):
                problems.append(f"rank {rank} drew on {record.get('device')}")
            elif not record.get("complete") or len(record.get("renoise", [])) != DRAWS:
                problems.append(f"rank {rank} has {len(record.get('renoise', []))} of {DRAWS} re-noise draws")
            elif record.get("seed") != case["seed"]:
                problems.append(f"rank {rank} drew from seed {record.get('seed')}, case seed {case['seed']}")
            elif {name: value for name, value in record.items() if name not in ("rank", "device")} != first:
                problems.append(f"rank {rank} differs from rank 0")
        problems = problems or schedule_problems(mode, ranks[0])
        if problems:
            errors.append(f"{mode}/{case['id']}: {'; '.join(problems)}")
        else:
            sessions[case["id"]] = ranks[0]
    return sessions, errors


def schedule_problems(mode: str, record: dict) -> list[str]:
    """The recorded schedule must be this arm's, and the one the sampler used."""
    schedule = record["schedule"]
    used = [[step["timestep_type"], step["timestep"], TIMESTEP_DTYPE[mode]] for step in schedule]
    transitions = [[step["sigma"], following["noise_sigma"]] for step, following in zip(schedule, schedule[1:])]
    if len(schedule) != 4 or record["timesteps"] != used or record["transitions"] != transitions:
        return ["the timesteps or sigmas in use differ from the recorded schedule"]
    if mode == "post":
        expected = all(step["timestep_type"] == "int" for step in schedule)
    else:
        expected = all(
            step["timestep_type"] == "float"
            and step["sigma"] == step["noise_sigma"]
            and abs(step["timestep"] - 1000 * step["sigma"]) < 1e-6
            for step in schedule
        )
    return [] if expected else [f"schedule is not the {mode}-#10621 form"]


def compare_noise(root: Path, cases: list[dict], modes: tuple[str, ...] = MODES) -> dict:
    arms, errors = {}, []
    for mode in modes:
        arms[mode], problems = load_noise(mode, root / mode, cases)
        errors += problems
        schedules = {json.dumps(record["schedule"]) for record in arms[mode].values()}
        if len(schedules) > 1:
            errors.append(f"{mode}: the schedule changed between sessions")
        for scene in SCENES:
            initial = {
                record["seed"]: record["initial"]["sha256"]
                for case_id, record in arms[mode].items()
                if case_id.rsplit("-", 1)[0] == scene
            }
            if len(set(initial.values())) != len(initial):
                errors.append(f"{mode}/{scene}: different seeds produced the same initial noise")
    paired = [case["id"] for case in cases if all(case["id"] in arms[mode] for mode in modes)]
    if "pre" in modes:
        post, pre = arms["post"], arms["pre"]
        for case_id in paired:
            for name in ("seed", "initial", "renoise", "renoise_shapes"):
                if post[case_id][name] != pre[case_id][name]:
                    errors.append(f"{case_id}: {name} differs between arms")
            if post[case_id]["schedule"] == pre[case_id]["schedule"]:
                errors.append(f"{case_id}: both arms used the same schedule")
    return {
        "valid": not errors and len(paired) == len(cases),
        "errors": errors,
        "schedule": {mode: next(iter(arms[mode].values()), {}).get("schedule") for mode in modes},
    }


def run_mode(mode: str, checkout: Path, profile: dict, args: argparse.Namespace) -> dict:
    work = Path(tempfile.mkdtemp(prefix=f"lingbot-12225-{mode}-", dir=args.work_dir))
    source = work / "source"
    try:
        print(f"[{mode}] copying {checkout} -> {source}", flush=True)
        shutil.copytree(checkout, source, symlinks=True, ignore=_ignore)
        record: dict[str, object] = {
            "mode": mode,
            "source_revision": SOURCE_REVISION,
            "build_commit": BUILD_COMMIT,
            "files": patch_source(source, mode),
        }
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
            print(f"[{mode}] dry run: edits verified, profile written, capture skipped", flush=True)
            return {**record, "dry_run": True}
        noise = (args.output / "noise" / mode).resolve()
        noise.mkdir(parents=True)
        paths = [str(source)]
        if inherited := os.environ.get("PYTHONPATH"):
            paths.append(inherited)
        # The copy carries no .git, so the capture attests the fetched source
        # revision rather than the outer image tag.
        environment = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(paths),
            "BUILDKITE_COMMIT": SOURCE_REVISION,
            "LB_PAIR_TRACE": str(noise),
            "LB_PAIR_RANKS": str(RANKS),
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
    parser.add_argument("--output", type=Path, required=True, help="Fresh capture root; one subdirectory per arm")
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
    parser.add_argument(
        "--repeat-current",
        action="store_true",
        help="Capture `post` alone on the original seeds 42..49 instead of the holdout pair on 50..57",
    )
    parser.add_argument("--dry-run", action="store_true", help="Copy and verify the edits without capturing")
    parser.add_argument("--keep-work", action="store_true", help="Keep the temporary copies for inspection")
    args = parser.parse_args()
    if args.source is not None and not args.dry_run:
        parser.error("--source is only accepted with --dry-run")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"--output must be empty, earlier results would be mixed in: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.work_dir is None:
        args.work_dir = default_work_dir()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    modes = REPEAT_MODES if args.repeat_current else MODES
    seeds = REPEAT_SEEDS if args.repeat_current else SEEDS
    arms: dict[str, dict] = {}
    summary: dict[str, object] = {
        "issue": 12225,
        "variant": "repeat-current" if args.repeat_current else "holdout",
        "seeds": list(seeds),
        "source_revision": SOURCE_REVISION,
        "build_commit": BUILD_COMMIT,
        "dry_run": args.dry_run,
        "comparable": False,
        "modes": arms,
    }
    summary_path = args.output / "summary.json"
    write_json(summary_path, summary)
    checkout = verified_source(args.source.resolve()) if args.source else fetch_source(args.work_dir)
    try:
        profile = pair_profile(checkout, seeds)
        cases = profile["cases"]
        summary["cases"] = [case["id"] for case in cases]
        # Saved so the uploaded captures can be scored later with the same profile
        # content that `generation.json` records in its contract.
        write_json(args.output / "npu.json", profile)
        for mode in modes:
            print(f"=== {mode} ===", flush=True)
            try:
                arms[mode] = run_mode(mode, checkout, profile, args)
            except Exception as error:  # keep the remaining arm runnable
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
        summary["comparable"] = not incomplete
    else:
        reference = arms["post"]
        incomplete = [
            mode
            for mode, arm in arms.items()
            if arm.get("capture_exit_code") != 0
            or not arm.get("complete")
            or (arm.get("hardware") or {}).get("devices") != EXPECTED_DEVICES
            or not arm.get("cleanup_passed")
            or not arm.get("cases_complete")
            or not arm.get("visible_devices")
            or arm.get("visible_devices") != reference.get("visible_devices")
            or arm.get("hardware") != reference.get("hardware")
            or arm.get("deploy_sha256") != reference.get("deploy_sha256")
        ]
        try:
            noise = compare_noise(args.output / "noise", cases, modes)
        except Exception as error:  # a missing or malformed record is a failed run
            noise = {"valid": False, "errors": [f"{type(error).__name__}: {error}"]}
        summary["noise"] = noise
        summary["comparable"] = not incomplete and noise["valid"]
    summary["incomplete_modes"] = incomplete
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return int(not summary["comparable"])


if __name__ == "__main__":
    raise SystemExit(main())
