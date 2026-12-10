# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Render issue 192 comparison jobs from hardware presets in the main registry."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import sys
from pathlib import Path

import yaml

PIPELINE = Path(__file__).resolve().parents[1] / "test-sglang-omni.yml"
COMMON_SCRIPTS = Path(__file__).resolve().parents[2] / "common" / "scripts"
KUBERNETES_PLUGIN = "github.com/buildkite-plugins/kubernetes-buildkite-plugin"
NPU_COMPARISON_IMAGE = (
    "swr.cn-southwest-2.myhuaweicloud.com/modelfoundry/sglang-omni-comparison-npu:${BUILDKITE_COMMIT}-a3"
)
NPU_DIFFUSION_IMAGE_KEY = "image-build-sglang-diffusion-npu"
NPU_DIFFUSION_IMAGE = (
    "swr.cn-southwest-2.myhuaweicloud.com/modelfoundry/"
    "sglang-omni-comparison-npu:${BUILDKITE_COMMIT}-a3-sglang-diffusion"
)
DIFFUSION_IMAGE_KEY = "image-build-sglang-diffusion"

# CUDA jobs the comparison schedule and the label upload actually run.
# Each key is an issue 192 row that already has a matching source JSON.
WEEKLY_MODEL_KEYS = {
    "qwen3-omni-seed-tts": "perf-sglang-qwen3-omni-seed-tts",
    "qwen3-tts-base-c64": "perf-sglang-qwen3-tts-base-c64",
    "minicpm-o-seed-tts": "perf-sglang-minicpm-o-seed-tts",
    "minicpm-o-duplex-eval-c1": "perf-sglang-minicpm-o-duplex-eval-c1",
    "qwen3-omni-duplex-eval-c1": "perf-sglang-qwen3-omni-duplex-eval-c1",
    "minicpm-o-duplex-eval-c8": "perf-sglang-minicpm-o-duplex-eval-c8",
    "qwen3-omni-duplex-eval-c8": "perf-sglang-qwen3-omni-duplex-eval-c8",
}


# Variants under validation are reachable only through an explicit CUDA refresh.
OPT_IN_MODEL_KEYS: dict[str, str] = {}


# Scheduled comparison can upload one image family per day.
# Unset keeps both families. The values name the image, not the platform:
# omni is SGLang-Omni on H100 and A3; diffusion is SGLang Diffusion on H100 and A3.
COMPARISON_PARTS = ("omni", "diffusion")


def comparison_part() -> str | None:
    value = os.environ.get("BACKEND_COMPARISON_PART", "")
    if value == "":
        return None
    if value not in COMPARISON_PARTS:
        raise ValueError("BACKEND_COMPARISON_PART must be omni or diffusion, or unset to run both")
    return value


def _expander():
    if str(COMMON_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(COMMON_SCRIPTS))
    from upload_pipeline import _expand_mirror_hardwares

    return _expand_mirror_hardwares


def _use_benchmark_client_check(step: dict) -> None:
    """The comparison image has the benchmark client, not the ordinary CUDA runtime."""
    plain = "python3 .buildkite/cuda/scripts/check_vllm_runtime.py"
    commands = step.get("commands")
    if isinstance(commands, list):
        step["commands"] = [plain + " --benchmark-client" if item == plain else item for item in commands]


def _retarget_comparison_image(step: dict, preset: str) -> None:
    """Keep main's machine preset and point it at the comparison image tag."""
    if preset.startswith("h100_"):
        suffix = "-sglang-diffusion" if step.get("depends_on") == DIFFUSION_IMAGE_KEY else "-sglang-omni"
        container = step["plugins"][0]["kubernetes"]["podSpec"]["containers"][0]
        image = container["image"]
        for token in ("${BUILDKITE_COMMIT}", "$BUILDKITE_COMMIT"):
            if image.endswith(token):
                container["image"] = image[: -len(token)] + token + suffix
                return
        raise ValueError(f"H100 preset image is not the standard CI tag: {image}")
    if preset.startswith("a3_"):
        step["image"] = (
            NPU_DIFFUSION_IMAGE if step.get("depends_on") == NPU_DIFFUSION_IMAGE_KEY else NPU_COMPARISON_IMAGE
        )


def _normalize_step(step: dict) -> None:
    plugins = []
    for plugin in step.get("plugins") or []:
        if "kubernetes" in plugin:
            plugins.append({KUBERNETES_PLUGIN: plugin["kubernetes"]})
        else:
            plugins.append(plugin)
    if plugins:
        step["plugins"] = plugins
    commands = step.get("commands")
    if isinstance(commands, list):
        step["command"] = "\n".join(commands)
        step.pop("commands", None)


def render_pipeline(*, include_opt_in: bool = False) -> dict:
    """Expand mirror_hardwares the way main's uploader does, then retarget images."""
    document = yaml.safe_load(PIPELINE.read_text())
    expand = _expander()
    steps = []
    for step in document["steps"]:
        if not include_opt_in and step["key"] in OPT_IN_MODEL_KEYS.values():
            continue
        preset = step.get("mirror_hardwares")
        expanded = expand(copy.deepcopy(step))
        if expanded is None:
            continue
        if isinstance(preset, str):
            _retarget_comparison_image(expanded, preset)
            if preset.startswith("h100_"):
                _use_benchmark_client_check(expanded)
        _normalize_step(expanded)
        steps.append(expanded)
    rendered = {"steps": steps}
    if "env" in document:
        rendered["env"] = document["env"]
    return rendered


def _container(job: dict) -> dict:
    plugin = next(iter(job["plugins"][0].values()))
    return plugin["podSpec"]["containers"][0]


def weekly_job(job: dict, environment: dict) -> None:
    """Attach one CUDA comparison job to the immutable image recorded by the build."""
    container = _container(job)
    repository = container["image"].split("@", 1)[0].rsplit(":", 1)[0]
    container["image"] = repository + "@" + environment["image_digest"]
    job["depends_on"] = "image-build-sglang-omni"
    job["env"] = {
        **job.get("env", {}),
        "COMPARISON_IMAGE_DIGEST": environment["image_digest"],
        "COMPARISON_SGLANG_OMNI_REVISION": environment["sglang_omni_revision"],
        "COMPARISON_SGLANG_REVISION": environment["installed_packages"]["sglang"]["sglang"],
        "COMPARISON_ENVIRONMENT_LOCK": "tests/dfx/perf/results/comparison-environment.json",
    }
    job["command"] = "\n".join(
        [
            "set -eu",
            'test "$$(git rev-parse HEAD)" = "$${BACKEND_COMPARISON_COMMIT}"',
            'buildkite-agent artifact download "tests/dfx/perf/results/comparison-environment.json" . '
            "--step image-build-sglang-omni",
            job["command"],
        ]
    )


NPU_IMAGE_KEY = "image-build-sglang-omni-npu"


def _depends_on_npu_image(step: dict) -> bool:
    depends = step.get("depends_on")
    if depends == NPU_IMAGE_KEY:
        return True
    return isinstance(depends, list) and NPU_IMAGE_KEY in depends


def weekly_npu_steps(rendered: dict) -> list[dict]:
    """NPU image and the cases that already depend on it, without the platform gate."""
    image = copy.deepcopy(next(step for step in rendered["steps"] if step["key"] == NPU_IMAGE_KEY))
    image.pop("if", None)
    cases = []
    for step in rendered["steps"]:
        if not _depends_on_npu_image(step):
            continue
        job = copy.deepcopy(step)
        job.pop("if", None)
        cases.append(job)
    return [image, *cases]


def weekly_npu_diffusion_steps(rendered: dict) -> list[dict]:
    """A3 SGLang Diffusion image and the NPU cases that depend on it."""
    image = copy.deepcopy(next(step for step in rendered["steps"] if step["key"] == NPU_DIFFUSION_IMAGE_KEY))
    image.pop("if", None)
    cases = []
    for step in rendered["steps"]:
        if step.get("depends_on") != NPU_DIFFUSION_IMAGE_KEY:
            continue
        job = copy.deepcopy(step)
        job.pop("if", None)
        cases.append(job)
    return [image, *cases]


def weekly_diffusion_steps(rendered: dict) -> list[dict]:
    """SGLang 1.0.0 diffusion image and the diffusion cases that depend on it."""
    image = copy.deepcopy(next(step for step in rendered["steps"] if step["key"] == DIFFUSION_IMAGE_KEY))
    image.pop("if", None)
    cases = []
    for step in rendered["steps"]:
        if step.get("depends_on") != DIFFUSION_IMAGE_KEY:
            continue
        job = copy.deepcopy(step)
        job.pop("if", None)
        cases.append(job)
    return [image, *cases]


def comparison_pipeline(
    *,
    weekly: bool = False,
    environment: dict | None = None,
    only_models: list[str] | None = None,
) -> dict:
    available = WEEKLY_MODEL_KEYS | OPT_IN_MODEL_KEYS
    unknown = set(only_models or []) - available.keys()
    if only_models is not None and (
        not weekly or not only_models or len(only_models) != len(set(only_models)) or unknown
    ):
        raise ValueError("Select distinct issue 192 comparison model keys from: " + ", ".join(sorted(available)))
    rendered = render_pipeline(include_opt_in=bool(only_models))
    by_key = {step["key"]: step for step in rendered["steps"]}
    image = copy.deepcopy(by_key["image-build-sglang-omni"])
    if weekly and environment is None:
        commands = [
            'test "$$(git rev-parse HEAD)" = "$${BACKEND_COMPARISON_COMMIT}"',
            "aws ecr-public get-login-password --region us-east-1 | "
            "docker login --username AWS --password-stdin public.ecr.aws/q9t5s3a7",
            "python3 -c 'import importlib.util, sys; "
            """sys.exit(not (importlib.util.find_spec("tomllib") or importlib.util.find_spec("tomli")))' """
            "|| python3 -m pip install tomli==2.4.1",
            "python3 .buildkite/cuda/scripts/build_weekly_comparison.py",
        ]
        if only_models is not None:
            commands[-1] += " --only-models " + shlex.quote(",".join(only_models))
        part = comparison_part()
        if part == "diffusion":
            if only_models is not None:
                raise ValueError(
                    "BACKEND_COMPARISON_PART=diffusion cannot be combined with a CUDA SGLang-Omni model list"
                )
            return {
                "env": rendered.get("env", {}),
                "steps": [
                    *weekly_diffusion_steps(rendered),
                    *weekly_npu_diffusion_steps(rendered),
                ],
            }
        image["command"] = "\n".join(commands)
        steps = [image]
        # The schedule sets only BACKEND_COMPARISON_ONLY=1. Refresh still asks
        # for a CUDA model list and stays on the SGLang-Omni image.
        if only_models is None:
            if part is None:
                steps.extend(weekly_diffusion_steps(rendered))
            steps.extend(weekly_npu_steps(rendered))
            if part is None:
                steps.extend(weekly_npu_diffusion_steps(rendered))
        return {"env": rendered.get("env", {}), "steps": steps}
    if environment is not None and not weekly:
        raise ValueError("An environment lock is only supported for weekly jobs")
    if not weekly:
        raise ValueError(
            "Removed comparison workloads are not issue 192 cases. Select one of: " + ", ".join(sorted(available))
        )
    if comparison_part() == "diffusion":
        raise ValueError("BACKEND_COMPARISON_PART=diffusion does not upload CUDA SGLang-Omni jobs")
    selected = WEEKLY_MODEL_KEYS if only_models is None else {name: available[name] for name in only_models}
    jobs = []
    for key in selected.values():
        job = copy.deepcopy(by_key[key])
        job.pop("if", None)
        weekly_job(job, environment)
        jobs.append(job)
    return {"env": rendered.get("env", {}), "steps": jobs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("cases", nargs="?", help="Removed smoke selector; issue 192 jobs use --weekly")
    selection.add_argument("--weekly", action="store_true", help="Run the issue 192 CUDA comparison jobs")
    selection.add_argument("--render", action="store_true", help="Print the expanded comparison pipeline")
    parser.add_argument("--environment-lock", type=Path, help="Built weekly image and exact package versions")
    parser.add_argument("--only-models", help="Comma-separated issue 192 model keys to run with a freshly locked image")
    args = parser.parse_args()
    try:
        if args.render:
            print(json.dumps(render_pipeline()))
        else:
            environment = json.loads(args.environment_lock.read_text()) if args.environment_lock else None
            only_models = args.only_models.split(",") if args.only_models is not None else None
            print(json.dumps(comparison_pipeline(weekly=args.weekly, environment=environment, only_models=only_models)))
    except ValueError as exc:
        parser.error(str(exc))
