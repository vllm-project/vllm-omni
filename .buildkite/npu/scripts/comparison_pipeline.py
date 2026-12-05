# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Render the opt-in Ascend comparison image and its admitted workloads.

The image step always uses ``comparison_image.py``. That builder accepts only
the upstream digest-pinned A3 recipe (currently ``lmsysorg/sglang:v0.5.23-cann9.1.0-a3``).
Smoke stays the single MiniCPM request. Performance jobs are the issue 192
adapters already implemented on this branch, invoked with ``--adapter``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ModuleNotFoundError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyyaml"], check=True)
    import yaml
from comparison_image import IMAGE, check_hex

ROOT = Path(__file__).resolve().parents[3]
IMAGE_KEY = "image-build-backend-comparison-npu"
MODEL_REVISION = "503e754207c94da6bb26850b4469f367c9ea3582"
RESULTS = "tests/dfx/perf/results"
PR_REF = "refs/pull/1994/head"
PIPELINE = "vllm-omni-npu-ci"
REPO = "https://github.com/vllm-project/vllm-omni.git"
# In-script selection, same shape as CUDA's candidate adapters. Not a route catalog.
PERFORMANCE_ADAPTERS = {
    "minicpm-o-seed-tts-c64": "tests/dfx/perf/adapters/minicpmo_seed_tts_npu.json",
    "qwen3-omni-seed-tts-c64": "tests/dfx/perf/adapters/qwen3_omni_seed_tts_npu.json",
    "qwen3-tts-base-c64": "tests/dfx/perf/adapters/qwen3_tts_base_npu_c64.json",
    "hunyuan-image3-ar-dit": "tests/dfx/perf/adapters/hunyuan_image3_ar_dit_npu.json",
    "hunyuan-image3-dit-sp4": "tests/dfx/perf/adapters/hunyuan_image3_dit_sp4_npu.json",
}
CONCURRENCY_GROUP = "vllm-omni/pr1994/sglang-npu-perf"


def _count(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, list):
        return len(value)
    return 1


def sweep_count(params: dict) -> int:
    """Match run_benchmark's request-rate loop plus its concurrency loop."""
    counted = _count(params.get("request_rate")) + _count(params.get("max_concurrency"))
    return counted or _count(params.get("num_prompts")) or 1


def parse_cases(raw: str | None) -> tuple[str, ...]:
    if not raw:
        raise ValueError("Select at least one admitted NPU adapter")
    cases = tuple(raw.split(","))
    if len(cases) != len(set(cases)) or any(case not in PERFORMANCE_ADAPTERS for case in cases):
        admitted = ", ".join(PERFORMANCE_ADAPTERS)
        raise ValueError(f"Select distinct admitted NPU adapters: {admitted}")
    return cases


def load_case(case: str) -> dict:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tests.dfx.perf.scripts.resolve_comparison_config import resolve_comparison_config

    adapter = PERFORMANCE_ADAPTERS[case]
    (spec,) = resolve_comparison_config(adapter, repo_root=ROOT)
    hardware = [mark["hardware_marks"] for mark in spec["mark"] if isinstance(mark, dict) and "hardware_marks" in mark]
    if len(hardware) != 1 or hardware[0].get("res") != {"npu": "A3"}:
        raise ValueError(f"{case} must resolve to one A3 hardware declaration")
    cards = hardware[0]["num_cards"]
    if not isinstance(cards, int) or isinstance(cards, bool):
        raise ValueError(f"{case} must resolve to an integer A3 card count")
    (params,) = spec["benchmark_params"]
    return {
        "key": case,
        "adapter": adapter,
        "test_name": spec["test_name"],
        "server_type": spec["server_type"],
        "hardware": hardware[0],
        "cards": cards,
        "sweep_count": sweep_count(params),
    }


def admission(env: dict[str, str], checkout: str) -> tuple[str, str, tuple[str, ...]]:
    if env.get("BUILDKITE_PIPELINE_SLUG") != PIPELINE or env.get("BUILDKITE_REPO") != REPO:
        raise ValueError("NPU comparison requires the configured Ascend pipeline and repository")
    if any(env.get(key) for key in ("NIGHTLY", "WEEKLY", "NON_CRITICAL", "MIRROR_HW")):
        raise ValueError("NPU comparison cannot enable ordinary suites or hardware mirrors")
    explicit = bool(env.get("BACKEND_COMPARISON_PLATFORM") or env.get("BACKEND_COMPARISON_ONLY"))
    if explicit:
        if env.get("BACKEND_COMPARISON_PLATFORM") != "npu" or env.get("BUILDKITE_BRANCH") != PR_REF:
            raise ValueError("NPU comparison requires the Ascend platform and PR 1994 ref")
        mode = env.get("BACKEND_COMPARISON_ONLY")
        source = env.get("BUILDKITE_SOURCE")
        if mode == "smoke":
            if source != "api" or env.get("BACKEND_COMPARISON_CASES") != "minicpm-o":
                raise ValueError("Select the explicit PR 1994 MiniCPM NPU API smoke")
            selected, cases = "smoke", ()
        elif mode == "refresh":
            if source != "api":
                raise ValueError("NPU performance refresh requires an API build")
            selected, cases = "performance", parse_cases(env.get("BACKEND_COMPARISON_CASES"))
        elif mode == "1":
            if source != "schedule":
                raise ValueError("The NPU performance schedule requires source schedule")
            if env.get("BACKEND_COMPARISON_CASES"):
                raise ValueError("The NPU performance schedule runs every admitted adapter")
            selected, cases = "performance", tuple(PERFORMANCE_ADAPTERS)
        else:
            raise ValueError("Select the MiniCPM smoke or an admitted NPU performance set")
    elif (
        env.get("BUILDKITE_PULL_REQUEST") != "1994"
        or env.get("BUILDKITE_SOURCE") not in {"api", "webhook"}
        or env.get("BACKEND_COMPARISON_CASES") not in {None, "", "minicpm-o"}
    ):
        raise ValueError("Label smoke is limited to PR 1994 and MiniCPM")
    else:
        selected, cases = "smoke", ()
    commit = check_hex(env["BUILDKITE_COMMIT"], 40)
    if checkout != commit or env.get("BACKEND_COMPARISON_COMMIT", commit) != commit:
        raise ValueError("Comparison checkout differs from the frozen runner")
    return commit, selected, cases


def validate_request(env: dict[str, str], checkout: str) -> str:
    commit, _, _ = admission(env, checkout)
    return commit


def require_lock(lock: dict, env: dict[str, str], commit: str) -> None:
    digest = lock["image_digest"]
    check_hex(digest.removeprefix("sha256:"), 64)
    if (
        not digest.startswith("sha256:")
        or lock["image_reference"] != f"{IMAGE}@{digest}"
        or lock["runner_commit"] != commit
        or lock["build_id"] != env["BUILDKITE_BUILD_ID"]
    ):
        raise ValueError("NPU image must belong to this build and runner, with an immutable digest")


def image_step(env: dict[str, str], commit: str, mode: str, cases: tuple[str, ...]) -> dict:
    bootstrap = yaml.safe_load((ROOT / ".buildkite/npu/bootstrap-upload-steps.yml").read_text())
    template = next(step for step in bootstrap["steps"] if step["key"] == "image-build-a3")
    step = {key: copy.deepcopy(template[key]) for key in ("agents", "plugins")}
    step_env = {"BACKEND_COMPARISON_COMMIT": commit}
    if mode == "performance":
        # The image script re-renders this pipeline. Keep the admission on the
        # step so the device jobs still see it if the build env is narrowed.
        step_env["BACKEND_COMPARISON_PLATFORM"] = "npu"
        step_env["BACKEND_COMPARISON_ONLY"] = env["BACKEND_COMPARISON_ONLY"]
        if env.get("BACKEND_COMPARISON_ONLY") == "refresh":
            step_env["BACKEND_COMPARISON_CASES"] = ",".join(cases)
    step.update(
        label="Build Ascend SGLang comparison image",
        key=IMAGE_KEY,
        env=step_env,
        command="bash .buildkite/npu/scripts/build-comparison-image.sh",
        timeout_in_minutes=90,
    )
    return step


def smoke_step(commit: str, lock: dict) -> dict:
    hardware = yaml.safe_load((ROOT / ".buildkite/common/ci_mirror_hardwares.yml").read_text())
    step = copy.deepcopy(hardware["mirror_hardwares"]["a3_npu_2"])
    step.update(
        label="SGLang MiniCPM Seed-TTS Ascend smoke (1 request)",
        key="smoke-backend-comparison-npu-minicpm",
        depends_on=IMAGE_KEY,
        image=lock["image_reference"],
        env={"BACKEND_COMPARISON_COMMIT": commit},
        timeout_in_minutes=75,
        artifact_paths=f"{RESULTS}/**/*",
        command="\n".join(
            [
                "bash -e <<'BACKEND_SMOKE'",
                "source /usr/local/Ascend/ascend-toolkit/set_env.sh",
                "set -euo pipefail",
                f"buildkite-agent artifact download '{RESULTS}/comparison-npu-image.json' . --step {IMAGE_KEY}",
                "python3 -m tests.dfx.perf.scripts.resolve_comparison_config "
                "--adapter tests/dfx/perf/adapters/minicpmo_seed_tts_h100.json "
                f"--output-dir {RESULTS}/npu-resolved",
                "python3 -m tests.dfx.perf.scripts.run_sglang_npu_smoke "
                f"--resolved-dir {RESULTS}/npu-resolved --model-revision {MODEL_REVISION} "
                f"--output-dir {RESULTS}/npu-minicpm-smoke "
                f"--image-lock {RESULTS}/comparison-npu-image.json "
                f"--image {shlex.quote(lock['image_reference'])}",
                "BACKEND_SMOKE",
            ]
        ),
    )
    return step


def performance_step(commit: str, lock: dict, case: dict) -> dict:
    hardware = yaml.safe_load((ROOT / ".buildkite/common/ci_mirror_hardwares.yml").read_text())
    preset = f"a3_npu_{case['cards']}"
    if preset not in hardware["mirror_hardwares"]:
        raise ValueError(f"{case['key']} needs an A3 preset for {case['cards']} cards")
    step = copy.deepcopy(hardware["mirror_hardwares"][preset])
    snapshot = f"{RESULTS}/generated/{case['key']}"
    config = f"{snapshot}/resolved.json"
    result = f"{RESULTS}/result_{case['test_name']}_*.json"
    product = "SGLang-Omni" if case["server_type"] == "sglang-omni" else "SGLang"
    emoji = ":speaker:" if case["server_type"] == "sglang-omni" else ":frame_with_picture:"
    # ``$$`` is Buildkite's escape. The agent shell receives a single ``$``.
    command = "\n".join(
        [
            "set -e",
            "source /usr/local/Ascend/ascend-toolkit/set_env.sh",
            "set -euo pipefail",
            'test "$$(git rev-parse HEAD)" = "$${BACKEND_COMPARISON_COMMIT}"',
            f"buildkite-agent artifact download '{RESULTS}/comparison-npu-image.json' . --step {IMAGE_KEY}",
            "jq -e --arg ref "
            + shlex.quote(lock["image_reference"])
            + f" '.image_reference == $$ref' {RESULTS}/comparison-npu-image.json",
            "python3 -m tests.dfx.perf.scripts.resolve_comparison_config "
            f"--adapter {case['adapter']} --output-dir {snapshot}",
            "jq -e --arg name "
            + shlex.quote(case["test_name"])
            + " --argjson hardware "
            + shlex.quote(json.dumps(case["hardware"]))
            + " 'length == 1 and (.[0] | .test_name == $$name and "
            + "[.mark[] | objects | .hardware_marks // empty] == [$$hardware])' "
            + '"$${COMPARISON_CONFIG}"',
            f"export BENCHMARK_DIR={RESULTS}",
            "python3 -m pytest -s -v tests/dfx/perf/scripts/run_benchmark.py "
            '--test-config-file "$${COMPARISON_CONFIG}" --run-level full_model',
            "jq -se --arg config "
            + '"$${COMPARISON_CONFIG}" '
            + f"'length == {case['sweep_count']} and all(.[]; .completed > 0 and .completed == .num_prompts "
            + "and .failed == 0 and .experiment_metadata.test_config.path == $$config)' "
            + result,
        ]
    )
    step.update(
        label=f"{emoji} {product} · {case['key']} · {case['cards']} A3 · unqualified candidate",
        key=f"perf-sglang-npu-{case['key']}",
        depends_on=IMAGE_KEY,
        image=lock["image_reference"],
        env={
            "BACKEND_COMPARISON_COMMIT": commit,
            "COMPARISON_CONFIG": config,
            "COMPARISON_IMAGE_DIGEST": lock["image_digest"],
        },
        timeout_in_minutes=240,
        concurrency=2,
        concurrency_group=CONCURRENCY_GROUP,
        artifact_paths=[result, f"{snapshot}/*.json", f"{snapshot}/*.yaml"],
        command=command,
    )
    return step


def render_pipeline(env: dict[str, str], checkout: str, lock: dict | None = None) -> dict:
    commit, mode, cases = admission(env, checkout)
    loaded = [load_case(case) for case in cases]
    if lock is None:
        return {"steps": [image_step(env, commit, mode, cases)]}
    require_lock(lock, env, commit)
    if mode == "smoke":
        return {"steps": [smoke_step(commit, lock)]}
    return {"steps": [performance_step(commit, lock, case) for case in loaded]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-lock", type=Path)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    lock = json.loads(args.image_lock.read_text()) if args.image_lock else None
    checkout = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    rendered = json.dumps(render_pipeline(dict(os.environ), checkout, lock))
    if args.upload:
        subprocess.run(["buildkite-agent", "pipeline", "upload"], input=rendered, text=True, check=True)
    else:
        print(rendered)


if __name__ == "__main__":
    main()
