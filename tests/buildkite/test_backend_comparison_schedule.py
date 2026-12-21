# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise PR-owned comparison routing with local stubs; never submit jobs."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / ".buildkite/cuda/pipeline.yml"
COMMIT = "a" * 40


@pytest.fixture
def comparison_runner(tmp_path: Path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    calls = tmp_path / "calls"
    stub = bindir / "buildkite-agent"
    stub.write_text(
        "#!/bin/bash\n"
        'if [[ "$*" == *"--dry-run"* ]]; then cat "$TEST_TEMPLATE"; exit 0; fi\n'
        'printf "%s %s\\n" "${0##*/}" "$*" >> "$TEST_CALLS"\n'
        'if [[ "$*" == "pipeline upload" ]]; then cat > "$TEST_CALLS.json"; fi\n'
    )
    stub.chmod(0o755)
    template = tmp_path / "template.json"
    pipeline = yaml.safe_load((ROOT / ".buildkite/cuda/test-sglang-omni.yml").read_text())
    for step in pipeline["steps"]:
        # The agent's JSON dry run expands YAML command lists to one string.
        step["command"] = "\n".join(step.pop("commands"))
        for plugin in step.get("plugins", []):
            if "kubernetes" in plugin:
                plugin["github.com/buildkite-plugins/kubernetes-buildkite-plugin"] = plugin.pop("kubernetes")
    template.write_text(json.dumps(pipeline))
    git = bindir / "git"
    git.write_text('#!/bin/bash\nprintf "%s\\n" "$TEST_CHECKOUT"\n')
    git.chmod(0o755)
    # Set up the checked-out renderer path used by the real upload command.
    python = bindir / "python3"
    python.write_text(f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n')
    python.chmod(0o755)
    (tmp_path / ".buildkite").symlink_to(ROOT / ".buildkite", target_is_directory=True)
    entry = yaml.safe_load(ENTRY.read_text())
    command = next(step for step in entry["steps"] if step["key"] == "upload-backend-comparison")["commands"][0]
    # Every dollar in the routing command is interpreted at job time, including the regex end anchor.
    assert "$" not in command.replace("$$", ""), "Unescaped dollar in Buildkite upload command"
    command = command.replace("$$", "$")
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "TEST_CALLS": str(calls),
        "TEST_TEMPLATE": str(template),
        "TEST_CHECKOUT": COMMIT,
        "BACKEND_COMPARISON_ONLY": "1",
        "BUILDKITE_SOURCE": "schedule",
        "BUILDKITE_BRANCH": "refs/pull/1994/head",
        "BUILDKITE_PIPELINE_SLUG": "vllm-omni",
        "BUILDKITE_REPO": "https://github.com/vllm-project/vllm-omni.git",
        "BUILDKITE_COMMIT": COMMIT,
    }

    def run(overrides: dict[str, str], environment: dict | None = None, only_models: str | None = None):
        selected_command = command
        if environment is not None:
            lock = tmp_path / "environment.json"
            lock.write_text(json.dumps(environment))
            selected_command = (
                "set -euo pipefail; python3 .buildkite/cuda/scripts/comparison_smoke_pipeline.py --weekly "
                f"--environment-lock {lock} "
                + (f"--only-models {only_models} " if only_models is not None else "")
                + "| buildkite-agent pipeline upload"
            )
        result = subprocess.run(
            ["/bin/bash", "-c", selected_command],
            cwd=tmp_path,
            env={**env, **overrides},
            capture_output=True,
            text=True,
        )
        return result, calls.read_text().splitlines() if calls.exists() else []

    return run


@pytest.mark.parametrize(
    ("source", "models", "success"),
    [
        ("api", "qwen3-tts-base-c64", True),
        ("api", "qwen3-omni-seed-tts", True),
        ("api", "minicpm-o-seed-tts", True),
        ("api", "hunyuan-image3-dit-sp4", False),
        ("schedule", "qwen3-omni-seed-tts", False),
        ("api", "wan22-i2v", False),
        ("api", "qwen3-tts", False),
        ("schedule", "wan22-i2v", False),
        ("webhook", "wan22-i2v", False),
        ("api", "", False),
        ("api", "npu", False),
        ("api", "cosmos3-t2i", False),
        ("api", "hunyuanvideo15", False),
        ("api", "wan22-i2v,npu", False),
        ("api", "wan22-i2v,wan22-i2v", False),
    ],
)
def test_targeted_refresh_builds_image_only_for_explicit_valid_selection(
    comparison_runner, tmp_path, source, models, success
):
    result, calls = comparison_runner(
        {"BACKEND_COMPARISON_ONLY": "refresh", "BUILDKITE_SOURCE": source, "BACKEND_COMPARISON_CASES": models}
    )
    assert (result.returncode == 0) == success, result.stderr
    assert calls == (["buildkite-agent pipeline upload"] if success else [])
    if success:
        (job,) = json.loads((tmp_path / "calls.json").read_text())["steps"]
        assert job["key"] == "image-build-sglang-omni"
        assert job["agents"] == {"queue": "medium_cpu_queue_premerge"}
        assert "commands" not in job
        assert job["command"].splitlines()[-1].endswith(f"build_weekly_comparison.py --only-models {models}")
        assert "docker build --progress=plain" not in job["command"]


@pytest.mark.parametrize(
    ("case", "adapter", "cards"),
    [
        ("qwen3-tts-base-c64", "qwen3_tts_base_h100_c64.json", 2),
        ("qwen3-tts-base-c1", "qwen3_tts_base_h100_c1.json", 1),
        ("minicpm-o-seed-tts", "minicpmo_seed_tts_h100.json", 1),
    ],
)
def test_targeted_refresh_uploads_only_the_selected_model(comparison_runner, tmp_path, case, adapter, cards):
    digest = "sha256:" + "c" * 64
    environment = {
        "image_digest": digest,
        "sglang_omni_revision": "b" * 40,
        "installed_packages": {"sglang": {"sglang": "0.5.23"}},
    }
    result, calls = comparison_runner({}, environment, only_models=case)
    assert result.returncode == 0, result.stderr
    assert calls == ["buildkite-agent pipeline upload"]
    (job,) = json.loads((tmp_path / "calls.json").read_text())["steps"]
    assert job["key"] == f"perf-sglang-{case}"
    assert job["depends_on"] == "image-build-sglang-omni"
    container = next(iter(job["plugins"][0].values()))["podSpec"]["containers"][0]
    assert container["resources"]["limits"]["nvidia.com/gpu"] == cards
    assert container["image"].endswith("@" + digest)
    assert "artifact download" in job["command"]
    assert adapter in job["command"]
    assert "git -C /tmp apply" not in job["command"]


def test_targeted_refresh_uploads_only_tts_without_schedule_condition(comparison_runner, tmp_path):
    digest = "sha256:" + "c" * 64
    environment = {
        "image_digest": digest,
        "sglang_omni_revision": "b" * 40,
        "installed_packages": {"sglang": {"sglang": "0.5.23"}},
    }
    result, calls = comparison_runner(
        {"BACKEND_COMPARISON_ONLY": "refresh", "BUILDKITE_SOURCE": "api"},
        environment,
        only_models="qwen3-tts-base-c64",
    )
    assert result.returncode == 0, result.stderr
    assert calls == ["buildkite-agent pipeline upload"]
    (job,) = json.loads((tmp_path / "calls.json").read_text())["steps"]
    assert job["key"] == "perf-sglang-qwen3-tts-base-c64"
    assert "if" not in job  # The explicit API selection must survive Buildkite's condition evaluation.
    assert job["depends_on"] == "image-build-sglang-omni"
    assert job["agents"] == {"queue": "mithril-h100-pool"}
    assert "qwen3_tts_base_h100_c64.json" in job["command"]
    container = next(iter(job["plugins"][0].values()))["podSpec"]["containers"][0]
    assert container["resources"]["limits"]["nvidia.com/gpu"] == 2
    assert container["image"].endswith("@" + digest)
    assert "artifact download" in job["command"]


def test_issue_192_omni_job_resolves_one_replica_adapter(comparison_runner, tmp_path):
    digest = "sha256:" + "c" * 64
    environment = {
        "image_digest": digest,
        "sglang_omni_revision": "b" * 40,
        "installed_packages": {"sglang": {"sglang": "0.5.23"}},
    }
    result, calls = comparison_runner({}, environment, only_models="qwen3-omni-seed-tts")
    assert result.returncode == 0, result.stderr
    assert calls == ["buildkite-agent pipeline upload"]
    (job,) = json.loads((tmp_path / "calls.json").read_text())["steps"]
    assert job["key"] == "perf-sglang-qwen3-omni-seed-tts"
    assert "commands" not in job
    assert job["agents"]["queue"] == "mithril-h100-pool"
    container = next(iter(job["plugins"][0].values()))["podSpec"]["containers"][0]
    assert container["resources"]["limits"]["nvidia.com/gpu"] == 2
    assert container["image"].endswith("@" + digest)
    assert "qwen3_omni_seed_tts_h100.json" in job["command"]
    assert "qwen3_omni_seed_tts_replica2.json" not in job["command"]
    output = tmp_path / "generated"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.dfx.perf.scripts.resolve_comparison_config",
            "--adapter",
            "tests/dfx/perf/adapters/qwen3_omni_seed_tts_h100.json",
            "--output-dir",
            str(output),
        ],
        cwd=ROOT,
        check=True,
    )
    (case_spec,) = json.loads((output / "resolved.json").read_text())
    assert case_spec["server_params"]["serve_args"]["config"].endswith("target-deploy.yaml")
    deploy = yaml.safe_load((output / "target-deploy.yaml").read_text())
    assert "processes" not in deploy
    by_name = {item["name"]: item for item in case_spec["benchmark_params"]}
    assert set(by_name) == {"async-prefix-seed-tts-c1", "async-prefix-seed-tts-c64"}
    assert by_name["async-prefix-seed-tts-c1"]["max_concurrency"] == [1]
    assert by_name["async-prefix-seed-tts-c64"]["max_concurrency"] == [64]
    assert all(item["omni_isolate_prefix_cache"] is True for item in by_name.values())


def test_retired_minicpm_h100_duplex_c8_is_not_selectable(comparison_runner):
    result, calls = comparison_runner(
        {
            "BACKEND_COMPARISON_ONLY": "refresh",
            "BUILDKITE_SOURCE": "api",
            "BACKEND_COMPARISON_CASES": "minicpm-o-duplex-eval-c8",
        }
    )
    assert result.returncode != 0
    assert calls == []


def test_schedule_first_uploads_cuda_image_and_npu_cases(comparison_runner, tmp_path):
    result, calls = comparison_runner({})
    assert result.returncode == 0, result.stderr
    assert calls == ["buildkite-agent pipeline upload"]
    steps = json.loads((tmp_path / "calls.json").read_text())["steps"]
    by_key = {step["key"]: step for step in steps}
    cuda = by_key["image-build-sglang-omni"]
    assert cuda["agents"] == {"queue": "medium_cpu_queue_premerge"}
    assert cuda["timeout_in_minutes"] == 120
    assert cuda["command"].splitlines()[-1] == "python3 .buildkite/cuda/scripts/build_weekly_comparison.py"
    npu_image = by_key["image-build-sglang-omni-npu"]
    assert "if" not in npu_image
    assert npu_image["timeout_in_minutes"] == 180
    assert npu_image["agents"] == {"queue": "ascend-a3", "resource_class": "npu-2"}
    assert "build-comparison-image.sh --image-only" in npu_image["command"]
    assert "vault.hashicorp.com/role" in str(npu_image["plugins"])
    npu_cases = [step for step in steps if step.get("depends_on") == "image-build-sglang-omni-npu"]
    assert [step["key"] for step in npu_cases] == [
        "perf-sglang-npu-minicpm-o-seed-tts",
        "perf-sglang-npu-minicpm-o-duplex-eval-c1",
        "perf-sglang-npu-minicpm-o-duplex-eval-c8",
        "perf-sglang-npu-qwen3-tts-base-c64",
        "perf-sglang-npu-qwen3-tts-base-c1",
    ]
    assert all("if" not in step for step in npu_cases)
    minicpm = by_key["perf-sglang-npu-minicpm-o-seed-tts"]
    assert minicpm["agents"] == {"queue": "ascend-a3", "resource_class": "npu-2"}
    assert minicpm["image"].endswith("sglang-omni-comparison-npu:${BUILDKITE_COMMIT}-a3")
    assert not minicpm["image"].endswith("-a3-sglang-diffusion")
    qwen_tts = by_key["perf-sglang-npu-qwen3-tts-base-c64"]
    assert qwen_tts["image"] == minicpm["image"]
    npu_diffusion = by_key["image-build-sglang-diffusion-npu"]
    assert "if" not in npu_diffusion
    assert npu_diffusion["timeout_in_minutes"] == 180
    assert npu_diffusion["agents"] == {"queue": "ascend-a3", "resource_class": "npu-2"}
    assert "build-comparison-diffusion-image.sh --image-only" in npu_diffusion["command"]
    assert "build-comparison-image.sh" not in npu_diffusion["command"]
    npu_diffusion_cases = [step for step in steps if step.get("depends_on") == "image-build-sglang-diffusion-npu"]
    assert {step["key"] for step in npu_diffusion_cases} == {
        "perf-sglang-npu-minimax-h3-t2va-4",
        "perf-sglang-npu-wan22-t2v-a14b-w8a8",
    }
    wan = next(step for step in npu_diffusion_cases if step["key"] == "perf-sglang-npu-wan22-t2v-a14b-w8a8")
    assert wan["agents"] == {"queue": "ascend-a3", "resource_class": "npu-2"}
    assert wan["image"].endswith("sglang-omni-comparison-npu:${BUILDKITE_COMMIT}-a3-sglang-diffusion")
    assert "test_wan22_t2v_a14b_w8a8_npu_sglang.json" in wan["command"]
    minimax = next(step for step in npu_diffusion_cases if step["key"] == "perf-sglang-npu-minimax-h3-t2va-4")
    assert minimax["agents"] == {"queue": "ascend-a3", "resource_class": "npu-4"}
    assert minimax["image"].endswith("sglang-omni-comparison-npu:${BUILDKITE_COMMIT}-a3-sglang-diffusion")
    assert "minimax_h3_t2va_npu_4.json" in minimax["command"]
    assert "run_benchmark.py" in minimax["command"]
    assert "npu_bench.py" not in minimax["command"]
    diffusion = by_key["image-build-sglang-diffusion"]
    assert "if" not in diffusion
    assert "docker/Dockerfile.sglang-diffusion" in diffusion["command"]
    assert "sha256:e48aa4d5616bcd0c6e817a91625b0664148b389be8d542fc987021ac8a0a2475" in diffusion["command"]
    assert "build_weekly_comparison.py" in by_key["image-build-sglang-omni"]["command"]
    diffusion_cases = [step for step in steps if step.get("depends_on") == "image-build-sglang-diffusion"]
    for step in npu_cases + npu_diffusion_cases + diffusion_cases:
        assert step["artifact_paths"] == [
            "tests/dfx/perf/results/**/*.json",
            "tests/dfx/perf/results/**/*.jsonl",
            "tests/dfx/perf/results/**/*.yaml",
            "tests/dfx/perf/results/**/*.yml",
            "tests/dfx/perf/results/**/*.log",
            "tests/dfx/perf/results/**/*.txt",
        ]
    assert [step["key"] for step in diffusion_cases] == [
        "perf-sglang-qwen-image-21-turbo-t2i",
        "perf-sglang-qwen-image-21-turbo-edit",
        "perf-sglang-minimax-h3-image-h100-1",
        "perf-sglang-minimax-h3-image-h100-4",
        "perf-sglang-minimax-h3-t2va-h100-4",
        "perf-sglang-lingbot-world-realtime-h100-4",
        "perf-sglang-wan22-ti2v-5b-h100",
    ]
    assert "perf-sglang-hunyuan-image3-ar-dit" not in by_key
    assert "perf-sglang-hunyuan-image3-dit-sp4" not in by_key
    assert all("-sglang-diffusion" in str(step) for step in diffusion_cases)
    assert all("-sglang-omni" not in str(step) for step in diffusion_cases)
    assert all("if" not in step for step in diffusion_cases)
    assert {step["key"] for step in steps} == {
        cuda["key"],
        diffusion["key"],
        npu_image["key"],
        npu_diffusion["key"],
        *(step["key"] for step in npu_cases),
        *(step["key"] for step in npu_diffusion_cases),
        *(step["key"] for step in diffusion_cases),
    }


@pytest.mark.parametrize("toml_available", [False, True])
def test_weekly_cpu_installs_tomli_only_when_no_toml_parser_exists(comparison_runner, tmp_path, toml_available):
    result, _ = comparison_runner({})
    assert result.returncode == 0, result.stderr
    steps = json.loads((tmp_path / "calls.json").read_text())["steps"]
    job = next(step for step in steps if step["key"] == "image-build-sglang-omni")
    bootstrap = job["command"].splitlines()[-2]
    bindir = tmp_path / "bootstrap-bin"
    bindir.mkdir()
    stub = bindir / "python3"
    stub.write_text(
        '#!/bin/bash\nif [[ "$1" == "-c" ]]; then exit "$TEST_IMPORT_EXIT"; fi\n'
        'printf "%s\\n" "$*" > "$TEST_PIP_CALL"\n'
    )
    stub.chmod(0o755)
    pip_call = tmp_path / "pip-call"
    result = subprocess.run(
        ["/bin/bash", "-c", bootstrap],
        env={
            "PATH": f"{bindir}:/usr/bin:/bin",
            "TEST_IMPORT_EXIT": "0" if toml_available else "1",
            "TEST_PIP_CALL": str(pip_call),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert pip_call.exists() is not toml_available
    if not toml_available:
        assert pip_call.read_text().strip() == "-m pip install tomli==2.4.1"


def test_built_weekly_image_uploads_only_validated_sglang_workloads(comparison_runner, tmp_path):
    digest = "sha256:" + "c" * 64
    environment = {
        "image_reference": "public.ecr.aws/q9t5s3a7/vllm-ci-test-repo@" + digest,
        "image_digest": digest,
        "sglang_omni_revision": "b" * 40,
        "installed_packages": {"sglang": {"sglang": "0.5.23"}},
    }
    result, calls = comparison_runner({}, environment)
    assert result.returncode == 0, result.stderr
    assert calls == ["buildkite-agent pipeline upload"]
    pipeline = json.loads((tmp_path / "calls.json").read_text())
    assert pipeline["env"] == {"BACKEND_COMPARISON_COMMIT": "${BUILDKITE_COMMIT}"}
    jobs = {step["key"]: step for step in pipeline["steps"]}
    assert set(jobs) == {
        "perf-sglang-qwen3-omni-seed-tts",
        "perf-sglang-qwen3-tts-base-c64",
        "perf-sglang-qwen3-tts-base-c1",
        "perf-sglang-minicpm-o-seed-tts",
        "perf-sglang-minicpm-o-duplex-eval-c1",
        "perf-sglang-qwen3-omni-duplex-eval-c1",
        "perf-sglang-qwen3-omni-duplex-eval-c8",
    }
    for key, cards in (
        ("perf-sglang-qwen3-omni-seed-tts", 2),
        ("perf-sglang-qwen3-tts-base-c64", 2),
        ("perf-sglang-qwen3-tts-base-c1", 1),
        ("perf-sglang-minicpm-o-seed-tts", 1),
        ("perf-sglang-minicpm-o-duplex-eval-c1", 2),
        ("perf-sglang-qwen3-omni-duplex-eval-c1", 3),
        ("perf-sglang-qwen3-omni-duplex-eval-c8", 3),
    ):
        job = jobs[key]
        assert job["artifact_paths"] == [
            "tests/dfx/perf/results/**/*.json",
            "tests/dfx/perf/results/**/*.jsonl",
            "tests/dfx/perf/results/**/*.yaml",
            "tests/dfx/perf/results/**/*.yml",
            "tests/dfx/perf/results/**/*.log",
            "tests/dfx/perf/results/**/*.txt",
        ]
        assert job["agents"] == {"queue": "mithril-h100-pool"}
        assert "concurrency" not in job
        assert "concurrency_group" not in job
        pod = next(iter(job["plugins"][0].values()))["podSpec"]
        assert pod["serviceAccountName"] == "h100-job"
        assert pod["runtimeClassName"] == "nvidia"
        assert pod["nodeSelector"] == {"vllm.ai/ci-pool": "h100-isolated"}
        container = pod["containers"][0]
        assert container["env"][0]["valueFrom"]["secretKeyRef"]["name"] == "hf-readonly-token"
        assert container["resources"]["limits"]["nvidia.com/gpu"] == cards
        assert "resolve_comparison_config --adapter" in job["command"]
        assert "test_qwen3_omni_sglang.json" not in job["command"]
        assert "test_qwen3_tts_sglang.json" not in job["command"]
        assert container["image"] == (
            "936637512419.dkr.ecr.us-west-2.amazonaws.com/"
            "vllm-ci-pull-through-cache/q9t5s3a7/vllm-ci-test-repo@" + digest
        )
        assert job["depends_on"] == "image-build-sglang-omni"
        assert "commands" not in job
        assert "artifact download" in job["command"]
        assert job["env"]["COMPARISON_SGLANG_OMNI_REVISION"] == "b" * 40
        assert job["env"]["COMPARISON_SGLANG_REVISION"] == "0.5.23"
    assert "qwen3_omni_seed_tts_h100.json" in jobs["perf-sglang-qwen3-omni-seed-tts"]["command"]
    # Rendering the private pull URI does not rewrite the published source lock.
    assert json.loads((tmp_path / "environment.json").read_text()) == environment


@pytest.mark.parametrize(
    "overrides",
    [
        {"BACKEND_COMPARISON_ONLY": ""},
        {"BACKEND_COMPARISON_ONLY": "0"},
        {"BUILDKITE_SOURCE": "webhook"},
        {"BUILDKITE_SOURCE": "ui"},
        {"BUILDKITE_SOURCE": "api"},
        {"BUILDKITE_BRANCH": "main"},
        {"BUILDKITE_BRANCH": "congw729:ci/separate-image"},
        {"BUILDKITE_PIPELINE_SLUG": "vllm-omni-npu-ci"},
        {"BUILDKITE_REPO": "https://github.com/congw729/vllm-omni.git"},
        {"BUILDKITE_COMMIT": "HEAD"},
        {"TEST_CHECKOUT": "b" * 40},
        {"NIGHTLY": "1"},
        {"WEEKLY": "1"},
        {"NON_CRITICAL": "1"},
        {"MIRROR_HW": "B200"},
        {"BACKEND_COMPARISON_PLATFORM": "npu"},
        {"BACKEND_COMPARISON_PLATFORM": "unknown"},
        {"BACKEND_COMPARISON_PLATFORM": "cuda", "BACKEND_COMPARISON_ONLY": ""},
    ],
)
def test_invalid_comparison_stops_without_uploading_any_pipeline(comparison_runner, overrides):
    result, calls = comparison_runner(overrides)
    assert result.returncode != 0
    assert calls == []


@pytest.mark.parametrize(
    ("mode", "source", "cases", "success"),
    [
        ("smoke", "api", "qwen-image,cosmos3-nano", False),
        ("smoke", "webhook", "qwen-image", False),
        ("smoke", "schedule", "qwen-image", False),
        ("smoke", "api", "npu", False),
        ("smoke", "api", "qwen3-omni-seed-tts", False),
        ("smoke", "api", "", False),
    ],
)
def test_manual_smokes_require_explicit_models_and_api_source(
    comparison_runner, tmp_path, mode, source, cases, success
):
    result, calls = comparison_runner(
        {"BACKEND_COMPARISON_ONLY": mode, "BUILDKITE_SOURCE": source, "BACKEND_COMPARISON_CASES": cases}
    )
    assert (result.returncode == 0) == success, result.stderr
    assert calls == []


def test_minicpm_h100_is_not_a_comparison_job(comparison_runner):
    result, calls = comparison_runner(
        {"BACKEND_COMPARISON_ONLY": "smoke", "BUILDKITE_SOURCE": "api", "BACKEND_COMPARISON_CASES": "minicpm-o-perf"}
    )
    assert result.returncode != 0
    assert calls == []
    pipeline = (ROOT / ".buildkite/cuda/test-sglang-omni.yml").read_text()
    assert "minicpmo_seed_tts_h100.json" in pipeline
    assert "minicpmo_duplex_eval_c1_h100.json" in pipeline
    assert "qwen3_omni_duplex_eval_c1_h100.json" in pipeline
    assert (ROOT / "tests/dfx/perf/adapters/minicpmo_duplex_eval_c1_h100.json").is_file()
    assert (ROOT / "tests/dfx/perf/adapters/qwen3_omni_duplex_eval_c1_h100.json").is_file()
    assert "test_minicpmo_4_5_sglang.json" not in pipeline


def test_npu_platform_uploads_sglang_omni_yaml(comparison_runner, tmp_path):
    result, calls = comparison_runner({"BACKEND_COMPARISON_PLATFORM": "npu", "BACKEND_COMPARISON_ONLY": ""})
    assert result.returncode == 0, result.stderr
    assert calls == ["buildkite-agent pipeline upload"]
    uploaded = json.loads((tmp_path / "calls.json").read_text())
    keys = {step["key"] for step in uploaded["steps"]}
    assert "image-build-sglang-omni-npu" in keys
    assert "perf-sglang-npu-qwen3-omni-seed-tts-c64" not in keys
    npu = next(step for step in uploaded["steps"] if step["key"] == "perf-sglang-npu-minicpm-o-seed-tts")
    assert npu["agents"]["resource_class"] == "npu-2"
    assert npu["image"].endswith("${BUILDKITE_COMMIT}-a3")
    assert not npu["image"].endswith("-a3-sglang-diffusion")
    assert "mirror_hardwares" not in npu
    minimax = next(step for step in uploaded["steps"] if step["key"] == "perf-sglang-npu-minimax-h3-t2va-4")
    assert minimax["agents"] == {"queue": "ascend-a3", "resource_class": "npu-4"}
    assert minimax["depends_on"] == "image-build-sglang-diffusion-npu"
    assert minimax["image"].endswith("${BUILDKITE_COMMIT}-a3-sglang-diffusion")
    qwen_tts = next(step for step in uploaded["steps"] if step["key"] == "perf-sglang-npu-qwen3-tts-base-c64")
    assert qwen_tts["image"] == npu["image"]
    assert qwen_tts["depends_on"] == "image-build-sglang-omni-npu"
    assert (ROOT / "tests/dfx/perf/adapters/qwen3_omni_seed_tts_npu.json").is_file()


def test_existing_label_selected_comparison_still_uploads(comparison_runner, tmp_path):
    result, calls = comparison_runner(
        {"BACKEND_COMPARISON_ONLY": "", "BUILDKITE_BRANCH": "congw729:ci/separate-image", "BUILDKITE_SOURCE": "webhook"}
    )
    assert result.returncode == 0, result.stderr
    assert calls == ["buildkite-agent pipeline upload"]
    uploaded = json.loads((tmp_path / "calls.json").read_text())
    omni = next(step for step in uploaded["steps"] if step["key"] == "perf-sglang-qwen3-omni-seed-tts")
    cuda_if = (
        'build.env("BACKEND_COMPARISON_PLATFORM") == null || '
        'build.env("BACKEND_COMPARISON_PLATFORM") == "" || '
        'build.env("BACKEND_COMPARISON_PLATFORM") == "cuda"'
    )
    assert omni["if"] == cuda_if
    container = next(iter(omni["plugins"][0].values()))["podSpec"]["containers"][0]
    assert container["image"].endswith("$BUILDKITE_COMMIT-sglang-omni")
    assert container["resources"]["limits"]["nvidia.com/gpu"] == 2
    assert "check_vllm_runtime.py --benchmark-client" in omni["command"]
    assert "qwen3_omni_seed_tts_replica2" not in omni["command"]


def test_shared_bootstrap_reaches_the_pr_owned_cuda_entry():
    # The installed init selects v2 only when this file is present. Recheck
    # this contract when rebasing: a new generator needs its own routing.
    assert not (ROOT / ".buildkite/.pipeline_gen_v2").exists()
    assert ENTRY.is_file()


@pytest.mark.parametrize("branch", ["main", "refs/pull/1994/head", "congw729:ci/separate-image"])
@pytest.mark.parametrize("flag", [None, "", "0", "1"])
@pytest.mark.parametrize("comparison_label", [False, True])
def test_only_one_entry_route_is_selected(branch: str, flag: str | None, comparison_label: bool):
    selected = []
    for step in yaml.safe_load(ENTRY.read_text())["steps"]:
        # Evaluate the boolean subset used by these actual YAML expressions;
        # values are fixed test inputs, and no builtins are available.
        expression = step["if"].replace('build.source_event == "issue_comment"', "False")
        expression = expression.replace('build.source_event != "issue_comment"', "True")
        expression = expression.replace('build.env("BACKEND_COMPARISON_ONLY")', repr(flag))
        expression = expression.replace('build.env("BACKEND_COMPARISON_PLATFORM")', "None")
        expression = expression.replace('build.pull_request.labels includes "npu-test"', "False")
        expression = expression.replace(
            'build.pull_request.labels includes "backend-comparison-test"', repr(comparison_label)
        )
        expression = expression.replace("build.branch", repr(branch)).replace("null", "None")
        expression = expression.replace("&&", "and").replace("||", "or").replace("!(", "not (")
        if eval(expression, {"__builtins__": {}}):
            selected.append(step["key"])
    if flag or branch == "refs/pull/1994/head" or (branch != "main" and comparison_label):
        assert selected == ["upload-backend-comparison"]
    else:
        assert selected == ["upload-ci-pipeline"]


@pytest.mark.parametrize("checkout_matches", [False, True])
def test_child_jobs_verify_the_uploader_commit_before_work(tmp_path: Path, checkout_matches: bool):
    pipeline = yaml.safe_load((ROOT / ".buildkite/cuda/test-sglang-omni.yml").read_text())
    assert pipeline["env"] == {"BACKEND_COMPARISON_COMMIT": "${BUILDKITE_COMMIT}"}
    stub = tmp_path / "git"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$TEST_CHECKOUT"\n')
    stub.chmod(0o755)
    for step in pipeline["steps"]:
        result = subprocess.run(
            ["/bin/bash", "-c", step["commands"][0].replace("$$", "$")],
            env={
                "PATH": f"{tmp_path}{os.pathsep}/usr/bin:/bin",
                "TEST_CHECKOUT": COMMIT if checkout_matches else "b" * 40,
                "BACKEND_COMPARISON_COMMIT": COMMIT,
            },
            capture_output=True,
            text=True,
        )
        assert (result.returncode == 0) == checkout_matches


@pytest.mark.parametrize(
    "cases",
    ["qwen-image-21-perf", "wan22-i2v-perf", "cosmos3-t2i-perf", "hunyuanvideo15,minimax-h3", "minimax-h3-perf"],
)
def test_removed_workloads_are_not_uploaded(comparison_runner, cases):
    result, calls = comparison_runner(
        {"BACKEND_COMPARISON_ONLY": "smoke", "BUILDKITE_SOURCE": "api", "BACKEND_COMPARISON_CASES": cases}
    )
    assert result.returncode != 0, result.stdout
    assert calls == []
    pipeline = (ROOT / ".buildkite/cuda/test-sglang-omni.yml").read_text()
    for leftover in (
        "test_qwen3_omni_sglang.json",
        "test_qwen3_tts_sglang.json",
        "test_cosmos3_t2i_sglang.json",
        "test_hunyuanvideo15_sglang.json",
        "test_qwen_image_21_sglang.json",
        "test_wan22_i2v_sglang.json",
        "test_minimax_h3_sglang.json",
        "test_minicpmo_4_5_sglang.json",
    ):
        assert leftover not in pipeline


OMNI_FIRST_UPLOAD = {
    "image-build-sglang-omni",
    "image-build-sglang-omni-npu",
    "perf-sglang-npu-minicpm-o-seed-tts",
    "perf-sglang-npu-minicpm-o-duplex-eval-c1",
    "perf-sglang-npu-minicpm-o-duplex-eval-c8",
    "perf-sglang-npu-qwen3-tts-base-c64",
    "perf-sglang-npu-qwen3-tts-base-c1",
}
DIFFUSION_FIRST_UPLOAD = {
    "image-build-sglang-diffusion",
    "perf-sglang-qwen-image-21-turbo-t2i",
    "perf-sglang-qwen-image-21-turbo-edit",
    "perf-sglang-minimax-h3-image-h100-1",
    "perf-sglang-minimax-h3-image-h100-4",
    "perf-sglang-minimax-h3-t2va-h100-4",
    "perf-sglang-wan22-ti2v-5b-h100",
    "perf-sglang-lingbot-world-realtime-h100-4",
    "image-build-sglang-diffusion-npu",
    "perf-sglang-npu-minimax-h3-t2va-4",
    "perf-sglang-npu-wan22-t2v-a14b-w8a8",
}


def uploaded_keys(tmp_path: Path) -> set[str]:
    pipeline = json.loads((tmp_path / "calls.json").read_text())
    return {step["key"] for step in pipeline["steps"]}


def test_comparison_part_omni_uploads_only_sglang_omni_images_and_cases(comparison_runner, tmp_path):
    result, calls = comparison_runner({"BACKEND_COMPARISON_PART": "omni"})
    assert result.returncode == 0, result.stderr
    assert calls == ["buildkite-agent pipeline upload"]
    assert uploaded_keys(tmp_path) == OMNI_FIRST_UPLOAD


def test_comparison_part_diffusion_uploads_only_sglang_diffusion_images_and_cases(comparison_runner, tmp_path):
    result, calls = comparison_runner({"BACKEND_COMPARISON_PART": "diffusion"})
    assert result.returncode == 0, result.stderr
    assert calls == ["buildkite-agent pipeline upload"]
    assert uploaded_keys(tmp_path) == DIFFUSION_FIRST_UPLOAD


def test_unset_comparison_part_still_uploads_both_image_families(comparison_runner, tmp_path):
    result, calls = comparison_runner({})
    assert result.returncode == 0, result.stderr
    assert calls == ["buildkite-agent pipeline upload"]
    assert uploaded_keys(tmp_path) == OMNI_FIRST_UPLOAD | DIFFUSION_FIRST_UPLOAD


def test_invalid_comparison_part_stops_without_uploading(comparison_runner):
    result, calls = comparison_runner({"BACKEND_COMPARISON_PART": "h100"})
    assert result.returncode != 0
    assert calls == []
    assert "BACKEND_COMPARISON_PART must be omni or diffusion" in result.stderr


def test_locked_omni_part_still_uploads_cuda_sglang_omni_jobs(comparison_runner, tmp_path):
    digest = "sha256:" + "c" * 64
    environment = {
        "image_reference": "public.ecr.aws/q9t5s3a7/vllm-ci-test-repo@" + digest,
        "image_digest": digest,
        "sglang_omni_revision": "b" * 40,
        "installed_packages": {"sglang": {"sglang": "0.5.23"}},
    }
    result, calls = comparison_runner({"BACKEND_COMPARISON_PART": "omni"}, environment)
    assert result.returncode == 0, result.stderr
    assert calls == ["buildkite-agent pipeline upload"]
    assert uploaded_keys(tmp_path) == {
        "perf-sglang-qwen3-omni-seed-tts",
        "perf-sglang-qwen3-tts-base-c64",
        "perf-sglang-qwen3-tts-base-c1",
        "perf-sglang-minicpm-o-seed-tts",
        "perf-sglang-minicpm-o-duplex-eval-c1",
        "perf-sglang-qwen3-omni-duplex-eval-c1",
        "perf-sglang-qwen3-omni-duplex-eval-c8",
    }


def test_locked_diffusion_part_does_not_upload_cuda_sglang_omni_jobs(comparison_runner):
    digest = "sha256:" + "c" * 64
    environment = {
        "image_reference": "public.ecr.aws/q9t5s3a7/vllm-ci-test-repo@" + digest,
        "image_digest": digest,
        "sglang_omni_revision": "b" * 40,
        "installed_packages": {"sglang": {"sglang": "0.5.23"}},
    }
    result, calls = comparison_runner({"BACKEND_COMPARISON_PART": "diffusion"}, environment)
    assert result.returncode != 0
    assert "BACKEND_COMPARISON_PART=diffusion does not upload CUDA SGLang-Omni jobs" in result.stderr
