# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise both Buildkite entry expressions and the two-stage Ascend smoke renderer."""

from __future__ import annotations

import builtins
import importlib.util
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
        expr = step["if"].replace('build.source_event == "issue_comment"', "False")
        expr = expr.replace('build.source_event != "issue_comment"', "True")
        expr = re.sub(r'build.env\("([A-Z_]+)"\)', lambda match: repr(env.get(match[1])), expr)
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
        (PR_REF, (), {"BACKEND_COMPARISON_ONLY": "smoke", "BACKEND_COMPARISON_PLATFORM": "npu"}, [CUDA], [NPU]),
        (PR_REF, (LABEL, "npu-test"), {"BACKEND_COMPARISON_ONLY": "smoke"}, [], [NPU]),
        ("main", (), {"BACKEND_COMPARISON_PLATFORM": "npu"}, [CUDA], [NPU]),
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
