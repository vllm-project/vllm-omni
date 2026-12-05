# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise both Buildkite entry expressions and the two-stage Ascend smoke renderer."""

from __future__ import annotations

import builtins
import importlib.util
import json
import os
import runpy
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import regex as re
import yaml

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "a" * 40
PR_REF = "refs/pull/1994/head"
LABEL = "backend-comparison-test"
CUDA = "upload-backend-comparison"
NPU = "upload-backend-comparison-npu"
ORDINARY = "upload-ci-pipeline"


@pytest.fixture
def renderer(monkeypatch):
    directory = ROOT / ".buildkite/npu/scripts"
    with monkeypatch.context() as imports:
        imports.syspath_prepend(str(directory))
        imports.delitem(sys.modules, "comparison_image", raising=False)
        spec = importlib.util.spec_from_file_location("npu_comparison_pipeline", directory / "comparison_pipeline.py")
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop("comparison_image", None)
    return module


def test_minimal_uploader_bootstraps_yaml(monkeypatch, api):
    real_import = builtins.__import__
    installed = False

    def importing(name, *args, **kwargs):
        if name == "yaml" and not installed:
            raise ModuleNotFoundError("No module named yaml", name="yaml")
        return real_import(name, *args, **kwargs)

    def install(command, *, check):
        nonlocal installed
        assert command == [sys.executable, "-m", "pip", "install", "-q", "pyyaml"]
        assert check
        installed = True

    directory = ROOT / ".buildkite/npu/scripts"
    monkeypatch.syspath_prepend(str(directory))
    monkeypatch.setattr(builtins, "__import__", importing)
    monkeypatch.setattr(subprocess, "run", install)
    module = runpy.run_path(str(directory / "comparison_pipeline.py"))
    assert installed
    assert len(module["render_pipeline"](api, COMMIT)["steps"]) == 1


def entry_keys(file: str, branch: str, labels: tuple[str, ...], env: dict[str, str]) -> list[str]:
    selected = []
    for step in yaml.safe_load((ROOT / ".buildkite" / file).read_text())["steps"]:
        expr = re.sub(r'build.env\("([A-Z_]+)"\)', lambda match: repr(env.get(match[1])), step["if"])
        expr = re.sub(r'build.pull_request.labels includes "([^"]+)"', lambda match: repr(match[1] in labels), expr)
        expr = expr.replace("build.branch", repr(branch)).replace("null", "None")
        expr = expr.replace("&&", "and").replace("||", "or").replace("!(", "not (")
        if eval(expr, {"__builtins__": {}}):
            selected.append(step["key"])
    return selected


@pytest.mark.parametrize(
    ("branch", "labels", "env", "cuda_steps", "npu_steps"),
    [
        ("main", (), {}, [ORDINARY], [ORDINARY]),
        ("ci/separate-image", ("npu-test",), {}, [ORDINARY], [ORDINARY]),
        ("ci/separate-image", (LABEL,), {}, [CUDA], []),
        ("ci/separate-image", (LABEL, "npu-test"), {}, [], [NPU]),
        (PR_REF, (), {"BACKEND_COMPARISON_ONLY": "1"}, [CUDA], []),
        (PR_REF, (), {"BACKEND_COMPARISON_ONLY": "smoke", "BACKEND_COMPARISON_PLATFORM": "npu"}, [], [NPU]),
        (
            PR_REF,
            (),
            {
                "BACKEND_COMPARISON_ONLY": "refresh",
                "BACKEND_COMPARISON_PLATFORM": "npu",
                "BACKEND_COMPARISON_CASES": "minicpm-o-seed-tts-c64",
            },
            [],
            [NPU],
        ),
        (PR_REF, (), {"BACKEND_COMPARISON_ONLY": "1", "BACKEND_COMPARISON_PLATFORM": "npu"}, [], [NPU]),
        (PR_REF, (LABEL, "npu-test"), {"BACKEND_COMPARISON_ONLY": "smoke"}, [], [NPU]),
        ("main", (), {"BACKEND_COMPARISON_PLATFORM": "npu"}, [], [NPU]),
    ],
)
def test_entry_selection(branch, labels, env, cuda_steps, npu_steps):
    assert entry_keys("cuda/pipeline.yml", branch, labels, env) == cuda_steps
    assert entry_keys("npu/pipeline-npu.yml", branch, labels, env) == npu_steps


@pytest.fixture
def api():
    return {
        "BUILDKITE_PIPELINE_SLUG": "vllm-omni-npu-ci",
        "BUILDKITE_REPO": "https://github.com/vllm-project/vllm-omni.git",
        "BUILDKITE_SOURCE": "api",
        "BUILDKITE_BRANCH": PR_REF,
        "BUILDKITE_COMMIT": COMMIT,
        "BUILDKITE_BUILD_ID": "same-build",
        "BACKEND_COMPARISON_PLATFORM": "npu",
        "BACKEND_COMPARISON_ONLY": "smoke",
        "BACKEND_COMPARISON_CASES": "minicpm-o",
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"BACKEND_COMPARISON_CASES": ""},
        {"BACKEND_COMPARISON_CASES": "minicpm-o,qwen3-omni"},
        {"BACKEND_COMPARISON_ONLY": "refresh"},
        {"BACKEND_COMPARISON_ONLY": "refresh", "BACKEND_COMPARISON_CASES": "not-a-case"},
        {"BACKEND_COMPARISON_ONLY": "1"},
        {"BUILDKITE_SOURCE": "schedule"},
        {"BUILDKITE_BRANCH": "main"},
        {"BUILDKITE_PIPELINE_SLUG": "vllm-omni"},
        {"BUILDKITE_REPO": "https://github.com/example/vllm-omni.git"},
        {"BUILDKITE_COMMIT": "b" * 40},
        {"BACKEND_COMPARISON_COMMIT": "b" * 40},
        {"NIGHTLY": "1"},
    ],
)
def test_api_request_rejection(renderer, api, overrides):
    with pytest.raises(ValueError):
        renderer.render_pipeline(api | overrides, COMMIT)


def test_label_request_is_limited_to_pr_1994(renderer, api):
    webhook = {key: val for key, val in api.items() if not key.startswith("BACKEND_COMPARISON_")}
    webhook.update(BUILDKITE_SOURCE="webhook", BUILDKITE_PULL_REQUEST="1994", BUILDKITE_BRANCH="ci/separate-image")
    assert renderer.validate_request(webhook, COMMIT) == COMMIT
    for changes in ({"BUILDKITE_PULL_REQUEST": "100"}, {"BACKEND_COMPARISON_CASES": "all"}):
        with pytest.raises(ValueError):
            renderer.render_pipeline(webhook | changes, COMMIT)


def test_selected_smoke_uses_same_build_image_and_shared_resolver(renderer, api, tmp_path, monkeypatch):
    (build,) = renderer.render_pipeline(api, COMMIT)["steps"]
    assert build["key"] == renderer.IMAGE_KEY
    assert build["env"]["BACKEND_COMPARISON_COMMIT"] == COMMIT
    assert "build-comparison-image.sh" in build["command"]
    digest = "sha256:" + "d" * 64
    lock = {
        "build_id": api["BUILDKITE_BUILD_ID"],
        "runner_commit": COMMIT,
        "image_digest": digest,
        "image_reference": f"{renderer.IMAGE}@{digest}",
    }
    (worker,) = renderer.render_pipeline(api, COMMIT, lock)["steps"]
    assert worker["depends_on"] == build["key"]
    assert worker["agents"] == {"queue": "ascend-a3", "resource_class": "npu-2"}
    assert worker["image"] == lock["image_reference"]
    subprocess.run(["/bin/sh", "-n", "-c", worker["command"]], check=True)
    commands = worker["command"].splitlines()
    assert any("artifact download" in cmd and f"--step {build['key']}" in cmd for cmd in commands)
    resolve = shlex.split(next(cmd for cmd in commands if "resolve_comparison_config" in cmd))
    smoke = shlex.split(next(cmd for cmd in commands if "run_sglang_npu_smoke" in cmd))
    assert smoke[smoke.index("--image") + 1] == lock["image_reference"]
    assert smoke[smoke.index("--resolved-dir") + 1] == resolve[resolve.index("--output-dir") + 1]
    assert smoke[smoke.index("--model-revision") + 1] == renderer.MODEL_REVISION
    resolve[0] = sys.executable
    resolve[resolve.index("--output-dir") + 1] = str(tmp_path / "resolved")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    subprocess.run(resolve, cwd=ROOT, check=True)
    assert (tmp_path / "resolved/source-deploy-base-0.yaml").is_file()
    for override in ({"build_id": "earlier-build"}, {"runner_commit": "e" * 40}, {"image_reference": "tag:latest"}):
        with pytest.raises(ValueError):
            renderer.render_pipeline(api, COMMIT, lock | override)


def performance_env(api, *, source="api", only="refresh", cases="minicpm-o-seed-tts-c64"):
    env = {
        key: value
        for key, value in api.items()
        if key not in {"BACKEND_COMPARISON_ONLY", "BACKEND_COMPARISON_CASES"}
    }
    env["BUILDKITE_SOURCE"] = source
    env["BACKEND_COMPARISON_ONLY"] = only
    if cases is not None:
        env["BACKEND_COMPARISON_CASES"] = cases
    return env


def test_performance_refresh_builds_only_the_a3_image(renderer, api):
    env = performance_env(api, cases="hunyuan-image3-dit-sp4,minicpm-o-seed-tts-c64")
    (build,) = renderer.render_pipeline(env, COMMIT)["steps"]
    assert build["key"] == renderer.IMAGE_KEY
    assert build["env"]["BACKEND_COMPARISON_CASES"] == env["BACKEND_COMPARISON_CASES"]
    assert build["env"]["BACKEND_COMPARISON_ONLY"] == "refresh"
    assert "build-comparison-image.sh" in build["command"]
    assert "Dockerfile" not in build["command"]


def test_schedule_selects_every_admitted_adapter_without_a_subset(renderer, api):
    env = performance_env(api, source="schedule", only="1", cases=None)
    (build,) = renderer.render_pipeline(env, COMMIT)["steps"]
    assert "BACKEND_COMPARISON_CASES" not in build["env"]
    with pytest.raises(ValueError):
        renderer.render_pipeline(env | {"BACKEND_COMPARISON_CASES": "minicpm-o-seed-tts-c64"}, COMMIT)
    with pytest.raises(ValueError):
        renderer.render_pipeline(performance_env(api, source="schedule", only="refresh"), COMMIT)


def test_performance_jobs_pin_the_a3_image_and_adapter(renderer, api, tmp_path, monkeypatch):
    cases = ",".join(renderer.PERFORMANCE_ADAPTERS)
    env = performance_env(api, cases=cases)
    digest = "sha256:" + "d" * 64
    lock = {
        "build_id": api["BUILDKITE_BUILD_ID"],
        "runner_commit": COMMIT,
        "image_digest": digest,
        "image_reference": f"{renderer.IMAGE}@{digest}",
    }
    steps = renderer.render_pipeline(env, COMMIT, lock)["steps"]
    assert [step["key"] for step in steps] == [f"perf-sglang-npu-{case}" for case in renderer.PERFORMANCE_ADAPTERS]
    monkeypatch.delenv("PYTHONPATH", raising=False)
    for step, (case, adapter) in zip(steps, renderer.PERFORMANCE_ADAPTERS.items()):
        assert step["depends_on"] == renderer.IMAGE_KEY
        assert step["image"] == lock["image_reference"]
        assert step["agents"]["queue"] == "ascend-a3"
        assert step["env"]["COMPARISON_IMAGE_DIGEST"] == digest
        assert step["concurrency"] == 2
        assert step["concurrency_group"] == renderer.CONCURRENCY_GROUP
        cards = 4 if case.startswith("hunyuan-") else 2
        assert step["agents"]["resource_class"] == f"npu-{cards}"
        assert "unqualified candidate" in step["label"]
        script = step["command"].replace("$$", "$")
        subprocess.run(["/bin/bash", "-n", "-c", script], check=True)
        lines = script.splitlines()
        resolve = shlex.split(next(line for line in lines if "resolve_comparison_config" in line))
        assert resolve[resolve.index("--adapter") + 1] == adapter
        assert "run_sglang_npu_smoke" not in script
        assert '--test-config-file "${COMPARISON_CONFIG}"' in script
        output = tmp_path / case
        resolve[0] = sys.executable
        resolve[resolve.index("--output-dir") + 1] = str(output)
        subprocess.run(resolve, cwd=ROOT, check=True)
        config = output / "resolved.json"
        spec = json.loads(config.read_text())[0]
        job_root = tmp_path / "job" / case
        resolved_path = job_root / step["env"]["COMPARISON_CONFIG"]
        resolved_path.parent.mkdir(parents=True)
        resolved_path.write_bytes(config.read_bytes())
        job_env = {**os.environ, "COMPARISON_CONFIG": step["env"]["COMPARISON_CONFIG"]}
        check = next(line for line in lines if line.startswith("jq -e --arg name"))
        subprocess.run(["/bin/bash", "-c", check], cwd=job_root, env=job_env, check=True)
        broken = json.loads(config.read_text())
        broken[0]["mark"][0]["hardware_marks"]["num_cards"] = 1
        (job_root / "broken.json").write_text(json.dumps(broken))
        assert (
            subprocess.run(
                ["/bin/bash", "-c", check],
                cwd=job_root,
                env={**job_env, "COMPARISON_CONFIG": "broken.json"},
            ).returncode
            != 0
        )
        prompts = spec["benchmark_params"][0]["num_prompts"]
        prompt_values = prompts if isinstance(prompts, list) else [prompts]
        result_dir = job_root / "tests/dfx/perf/results"
        result_dir.mkdir(parents=True, exist_ok=True)
        audit = next(line for line in lines if line.startswith("jq -se"))

        def write_result(index: int, count: int) -> None:
            (result_dir / f"result_{spec['test_name']}_{index}.json").write_text(
                json.dumps(
                    {
                        "completed": count,
                        "num_prompts": count,
                        "failed": 0,
                        "experiment_metadata": {"test_config": {"path": step["env"]["COMPARISON_CONFIG"]}},
                    }
                )
            )

        write_result(0, prompt_values[0])
        first = subprocess.run(["/bin/bash", "-c", audit], cwd=job_root, env=job_env)
        if len(prompt_values) == 1:
            assert first.returncode == 0, first.stderr
        else:
            assert first.returncode != 0
            write_result(1, prompt_values[1])
            subprocess.run(["/bin/bash", "-c", audit], cwd=job_root, env=job_env, check=True)
