# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Render the opt-in Ascend comparison smoke; no ordinary or weekly tests."""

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


def validate_request(env: dict[str, str], checkout: str) -> str:
    if (
        env.get("BUILDKITE_PIPELINE_SLUG") != "vllm-omni-npu-ci"
        or env.get("BUILDKITE_REPO") != "https://github.com/vllm-project/vllm-omni.git"
    ):
        raise ValueError("NPU comparison requires the configured Ascend pipeline and repository")
    if any(env.get(key) for key in ("NIGHTLY", "WEEKLY", "NON_CRITICAL", "MIRROR_HW")):
        raise ValueError("NPU comparison cannot enable ordinary suites or hardware mirrors")
    explicit = bool(env.get("BACKEND_COMPARISON_PLATFORM") or env.get("BACKEND_COMPARISON_ONLY"))
    if explicit:
        if (
            env.get("BACKEND_COMPARISON_PLATFORM") != "npu"
            or env.get("BACKEND_COMPARISON_ONLY") != "smoke"
            or env.get("BACKEND_COMPARISON_CASES") != "minicpm-o"
            or env.get("BUILDKITE_SOURCE") != "api"
            or env.get("BUILDKITE_BRANCH") != "refs/pull/1994/head"
        ):
            raise ValueError("Select the explicit PR 1994 MiniCPM NPU API smoke; weekly admission is pending")
    elif (
        env.get("BUILDKITE_PULL_REQUEST") != "1994"
        or env.get("BUILDKITE_SOURCE") not in {"api", "webhook"}
        or env.get("BACKEND_COMPARISON_CASES") not in {None, "", "minicpm-o"}
    ):
        raise ValueError("Label smoke is limited to PR 1994 and MiniCPM")
    commit = check_hex(env["BUILDKITE_COMMIT"], 40)
    if checkout != commit or env.get("BACKEND_COMPARISON_COMMIT", commit) != commit:
        raise ValueError("Comparison checkout differs from the frozen runner")
    return commit


def render_pipeline(env: dict[str, str], checkout: str, lock: dict | None = None) -> dict:
    commit = validate_request(env, checkout)
    if lock is None:
        bootstrap = yaml.safe_load((ROOT / ".buildkite/npu/bootstrap-upload-steps.yml").read_text())
        template = next(step for step in bootstrap["steps"] if step["key"] == "image-build-a3")
        step = {key: copy.deepcopy(template[key]) for key in ("agents", "plugins")}
        step.update(
            label="Build Ascend SGLang comparison image",
            key=IMAGE_KEY,
            env={"BACKEND_COMPARISON_COMMIT": commit},
            command="bash .buildkite/npu/scripts/build-comparison-image.sh",
            timeout_in_minutes=180,
        )
    else:
        digest = lock["image_digest"]
        check_hex(digest.removeprefix("sha256:"), 64)
        if (
            not digest.startswith("sha256:")
            or lock["image_reference"] != f"{IMAGE}@{digest}"
            or lock["runner_commit"] != commit
            or lock["build_id"] != env["BUILDKITE_BUILD_ID"]
        ):
            raise ValueError("NPU image must belong to this build and runner, with an immutable digest")
        hardware = yaml.safe_load((ROOT / ".buildkite/common/ci_mirror_hardwares.yml").read_text())
        step = copy.deepcopy(hardware["mirror_hardwares"]["a3_npu_2"])
        step.update(
            label="SGLang MiniCPM Seed-TTS Ascend smoke (1 request)",
            key="smoke-backend-comparison-npu-minicpm",
            depends_on=IMAGE_KEY,
            image=lock["image_reference"],
            env={"BACKEND_COMPARISON_COMMIT": commit},
            timeout_in_minutes=75,
            artifact_paths=[
                f"{RESULTS}/**/*.json",
                f"{RESULTS}/**/*.jsonl",
                f"{RESULTS}/**/*.yaml",
                f"{RESULTS}/**/*.yml",
                f"{RESULTS}/**/*.log",
                f"{RESULTS}/**/*.txt",
            ],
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
    return {"steps": [step]}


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
