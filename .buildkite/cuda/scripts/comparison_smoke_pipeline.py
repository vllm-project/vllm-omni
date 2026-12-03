# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Render PR 1994's weekly comparisons or explicitly selected SGLang diagnostics."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shlex
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1] / "test-sglang-omni.yml"
# Accelerator requests correspond to each runner's actual model placement.
GPU_COUNTS = {
    "minicpm-o": 1,
    "minicpm-o-perf": 1,
    "qwen-image": 1,
    "wan22-i2v": 1,
    "hunyuan-image3": 4,
    "minimax-h3": 2,
    "cosmos3-nano": 1,
    "hunyuanvideo15": 1,
}
WEEKLY_MODEL_KEYS = {
    "qwen3-omni": "nightly-sglang-omni-qwen3-omni",
    "qwen3-tts": "nightly-sglang-omni-qwen3-tts",
    "qwen-image-21": "perf-sglang-qwen-image-21",
    "minicpm-o": "perf-sglang-minicpm-o",
    "minimax-h3": "perf-sglang-minimax-h3",
    "wan22-i2v": "perf-sglang-wan22-i2v",
}


CANDIDATE_ADAPTERS = {
    "qwen3-omni-seed-tts-c64": "qwen3_omni_seed_tts_replica2.json",
    "minicpm-o-seed-tts-c64": "minicpmo_seed_tts_h100.json",
}


# The #18852 image ran this exact model successfully; only the checkout's
# benchmark adapter/configuration differs for this native online run.
QWEN_IMAGE_DIGEST = "sha256:125988c0f4ec5f9e9f0e19d94b92b7e3855dbf6aaf063c3025af4ca8c3b990b7"


def qwen_image_performance_job(benchmark: dict) -> dict:
    job = deepcopy(benchmark)
    job.pop("depends_on", None)
    kube = job["plugins"][0]["github.com/buildkite-plugins/kubernetes-buildkite-plugin"]
    container = kube["podSpec"]["containers"][0]
    container["resources"]["limits"]["nvidia.com/gpu"] = 1
    container["image"] = container["image"].rsplit(":", 1)[0] + "@" + QWEN_IMAGE_DIGEST
    job.update(
        key="perf-sglang-qwen-image-21",
        label=":frame_with_picture: SGLang · Qwen-Image-2.1 · 512x512 · 20 steps · 10 prompts · C1",
        env={
            "COMPARISON_CONFIG": "tests/dfx/perf/tests/test_qwen_image_21_sglang.json",
            "COMPARISON_IMAGE_DIGEST": QWEN_IMAGE_DIGEST,
        },
        command="\n".join(
            [
                'test "$$(git rev-parse HEAD)" = "$${BACKEND_COMPARISON_COMMIT}"',
                'export HF_TOKEN="$${VLLM_CI_HF_TOKEN}"',
                'export PYTHONPATH="$$PWD$${PYTHONPATH:+:$$PYTHONPATH}"',
                "export BENCHMARK_DIR=tests/dfx/perf/results",
                "python3 .buildkite/cuda/scripts/check_vllm_runtime.py --benchmark-client",
                "python3 -m pytest -s -v tests/dfx/perf/scripts/run_benchmark.py "
                '--test-config-file "$${COMPARISON_CONFIG}" --run-level full_model',
                "jq -se 'length == 1 and (.[0] | .completed == 10 and .failed == 0 and .total_images == 10 "
                "and .average_pixels_per_image == 262144 and .request_throughput > 0 and .mean_e2el_ms > 0 "
                'and .Hardware == "H100" and .experiment_metadata.server_revision == "0.5.22")\' '
                '"$${BENCHMARK_DIR}"/result_test_sglang_qwen_image_21_single_device_*.json',
            ]
        ),
        artifact_paths=["tests/dfx/perf/results/result_test_sglang_qwen_image_21_single_device_*.json"],
    )
    return job


def video_performance_job(benchmark: dict, case: str, *, weekly: bool = False) -> dict:
    filenames = {
        "wan22-i2v": ("test_wan22_i2v_sglang.json", "wan", "wan22_i2v"),
        "hunyuanvideo15": ("test_hunyuanvideo15_sglang.json", "hunyuanvideo", "hunyuanvideo15"),
        "minimax-h3": ("test_minimax_h3_sglang.json", "minimax-h3", "minimax_h3"),
    }
    filename, stem, audit_name = filenames[case]
    config = f"tests/dfx/perf/tests/{filename}"
    (spec,) = json.loads((PIPELINE.parents[2] / config).read_text())
    (workload,) = spec["benchmark_params"]
    prompts = workload["num_prompts"]
    test_name = spec["test_name"]
    job = qwen_image_performance_job(benchmark)
    container = next(iter(job["plugins"][0].values()))["podSpec"]["containers"][0]
    cards = spec["mark"][0]["hardware_marks"]["num_cards"]
    container["resources"]["limits"]["nvidia.com/gpu"] = cards
    commands = [
        "set -eu",
        'test "$$(git rev-parse HEAD)" = "$${BACKEND_COMPARISON_COMMIT}"',
        'export HF_TOKEN="$${VLLM_CI_HF_TOKEN}"',
        'export PYTHONPATH="$$PWD$${PYTHONPATH:+:$$PYTHONPATH}"',
        "export BENCHMARK_DIR=tests/dfx/perf/results",
        f'test ! -e "$${{BENCHMARK_DIR}}/{stem}-videos"',
        f'mkdir -p "$${{BENCHMARK_DIR}}/{stem}-videos"',
        "sglang_source_root=\"$$(/opt/sglang/bin/python3 -c 'import sglang; from pathlib import Path; "
        "print(Path(sglang.__file__).resolve().parent.parent)')\"",
    ]
    patches = ["sglang-video-image-reference.patch"]
    checks = ["test_sglang_video_api.py"]
    if case == "hunyuanvideo15":
        patches.extend(["sglang-diffusion-config-only-guider.patch", "sglang-diffusers-revision.patch"])
        checks.extend(["test_sglang_diffusion_loader.py", "test_sglang_diffusers_revision.py"])
    for patch in [] if weekly else patches:
        commands.extend(
            [
                'git -C /tmp apply --unsafe-paths --directory="$${sglang_source_root}" --check '
                f'"$$PWD/docker/patches/{patch}"',
                'git -C /tmp apply --unsafe-paths --directory="$${sglang_source_root}" '
                f'"$$PWD/docker/patches/{patch}"',
            ]
        )
    commands.extend(
        [
            'CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 /opt/sglang/bin/python3 -m pytest '
            "--noconftest -o addopts='' -q " + " ".join(f"tests/dfx/perf/tests/{test}" for test in checks),
            "export COMPARISON_VIDEO_PATCH=1",
            "python3 .buildkite/cuda/scripts/check_vllm_runtime.py --benchmark-client",
        ]
    )
    if case == "hunyuanvideo15":
        commands.append("export COMPARISON_DIFFUSERS_PATCHES=1")
    commands.extend(
        [
            f"export BENCHMARK_DIR=tests/dfx/perf/results/{stem}-smoke",
            'test ! -e "$${BENCHMARK_DIR}"',
            'jq \'.[0].server_params.serve_args["output-path"] = '
            f'"tests/dfx/perf/results/{stem}-smoke/videos" | '
            ".[0].benchmark_params[0] += {num_prompts:1,num_warmups:0}' "
            f'"$${{COMPARISON_CONFIG}}" > /tmp/{stem}-smoke.json',
            "python3 -m pytest -s -v tests/dfx/perf/scripts/run_benchmark.py "
            f"--test-config-file /tmp/{stem}-smoke.json --run-level full_model",
            "jq -se 'length == 1 and (.[0] | .completed == 1 and .failed == 0)' "
            f'"$${{BENCHMARK_DIR}}"/result_{test_name}_*.json',
            "python3 tests/dfx/perf/scripts/validate_sglang_videos.py "
            f'"$${{BENCHMARK_DIR}}/videos" --config /tmp/{stem}-smoke.json '
            '--output "$${BENCHMARK_DIR}/validated_media.json"',
            "export BENCHMARK_DIR=tests/dfx/perf/results",
        ]
    )
    artifacts = [
        f"tests/dfx/perf/results/{stem}-smoke/*.json",
        f"tests/dfx/perf/results/result_{test_name}_*.json",
        f"tests/dfx/perf/results/validated_{audit_name}_media.json",
    ]
    if case == "hunyuanvideo15":
        # The online smoke resolves the pinned snapshot, including on a cold node.
        # Audit its effective settings before measuring the formal requests.
        commands.append(
            'CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 /opt/sglang/bin/python3 '
            "tests/dfx/perf/scripts/audit_diffusers_snapshot.py "
            '--config "$${COMPARISON_CONFIG}" '
            '--output "$${BENCHMARK_DIR}/validated_hunyuanvideo15_config.json"'
        )
        artifacts.append("tests/dfx/perf/results/validated_hunyuanvideo15_config.json")
    video_metrics = ""
    if case != "minimax-h3":
        media = workload["extra_body"]
        frames = prompts * media["num_frames"]
        video_metrics = f"and .total_video_frames == {frames} and .total_video_duration_s == {frames / media['fps']} "
    commands.extend(
        [
            "python3 -m pytest -s -v tests/dfx/perf/scripts/run_benchmark.py "
            '--test-config-file "$${COMPARISON_CONFIG}" --run-level full_model',
            f"jq -se 'length == 1 and (.[0] | .completed == {prompts} and .failed == 0 "
            + video_metrics
            + "and .request_throughput > 0 and .mean_e2el_ms > 0 "
            'and .Hardware == "H100" and .experiment_metadata.server_revision == "0.5.22")\' '
            f'"$${{BENCHMARK_DIR}}"/result_{test_name}_*.json',
            "python3 tests/dfx/perf/scripts/validate_sglang_videos.py "
            f'"$${{BENCHMARK_DIR}}/{stem}-videos" --config "$${{COMPARISON_CONFIG}}" '
            f'--output "$${{BENCHMARK_DIR}}/validated_{audit_name}_media.json"',
        ]
    )
    backend = "SGLang (Diffusers fallback)" if case == "hunyuanvideo15" else "SGLang"
    job.update(
        key=f"perf-sglang-{case}",
        label=f":movie_camera: {backend} · {case} · {cards} H100 · smoke then C1/{prompts}",
        concurrency=2,
        concurrency_group="vllm-omni/pr1994/sglang-smoke",
        env={"COMPARISON_CONFIG": config, "COMPARISON_IMAGE_DIGEST": QWEN_IMAGE_DIGEST},
        artifact_paths=artifacts,
        command="\n".join(commands),
    )
    return job


def cosmos_performance_job(benchmark: dict) -> dict:
    job = qwen_image_performance_job(benchmark)
    container = next(iter(job["plugins"][0].values()))["podSpec"]["containers"][0]
    container["resources"]["limits"]["nvidia.com/gpu"] = 2
    job.update(
        key="perf-sglang-cosmos3-t2i",
        label=":frame_with_picture: SGLang · Cosmos3 T2I · TP2 H100 · 1024x1024 · 4 steps · C1/3",
        env={
            "COMPARISON_CONFIG": "tests/dfx/perf/tests/test_cosmos3_t2i_sglang.json",
            "COMPARISON_IMAGE_DIGEST": QWEN_IMAGE_DIGEST,
        },
        artifact_paths=[
            "tests/dfx/perf/results/cosmos-smoke/*.json",
            "tests/dfx/perf/results/result_test_sglang_cosmos3_t2i_tp2_*.json",
        ],
        concurrency=2,
        concurrency_group="vllm-omni/pr1994/sglang-smoke",
        command="\n".join(
            [
                "set -eu",
                'test "$$(git rev-parse HEAD)" = "$${BACKEND_COMPARISON_COMMIT}"',
                'export HF_TOKEN="$${VLLM_CI_HF_TOKEN}"',
                'export PYTHONPATH="$$PWD$${PYTHONPATH:+:$$PYTHONPATH}"',
                "python3 .buildkite/cuda/scripts/check_vllm_runtime.py --benchmark-client",
                "export BENCHMARK_DIR=tests/dfx/perf/results/cosmos-smoke",
                "jq '.[0].benchmark_params[0] += {num_prompts:1,num_warmups:0}' "
                '"$${COMPARISON_CONFIG}" > /tmp/cosmos-smoke.json',
                "python3 -m pytest -s -v tests/dfx/perf/scripts/run_benchmark.py "
                "--test-config-file /tmp/cosmos-smoke.json --run-level full_model",
                "jq -se 'length == 1 and (.[0] | .completed == 1 and .failed == 0 and .total_images == 1 "
                "and .average_pixels_per_image == 1048576)' "
                '"$${BENCHMARK_DIR}"/result_test_sglang_cosmos3_t2i_tp2_*.json',
                "export BENCHMARK_DIR=tests/dfx/perf/results",
                "python3 -m pytest -s -v tests/dfx/perf/scripts/run_benchmark.py "
                '--test-config-file "$${COMPARISON_CONFIG}" --run-level full_model',
                "jq -se 'length == 1 and (.[0] | .completed == 3 and .failed == 0 and .total_images == 3 "
                "and .average_pixels_per_image == 1048576 and .request_throughput > 0 and .mean_e2el_ms > 0 "
                'and .Hardware == "H100" and .experiment_metadata.num_gpus == 2 '
                'and .experiment_metadata.server_revision == "0.5.22")\' '
                '"$${BENCHMARK_DIR}"/result_test_sglang_cosmos3_t2i_tp2_*.json',
            ]
        ),
    )
    return job


def shared_candidate_job(benchmark: dict, case: str) -> dict:
    if importlib.util.find_spec("yaml") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "PyYAML==6.0.3"], stdout=sys.stderr, check=True)
    root = PIPELINE.parents[2]
    sys.path.insert(0, str(root))
    from tests.dfx.perf.scripts.resolve_comparison_config import resolve_comparison_config

    adapter = f"tests/dfx/perf/adapters/{CANDIDATE_ADAPTERS[case]}"
    (spec,) = resolve_comparison_config(adapter, repo_root=root)
    (hardware,) = [
        mark["hardware_marks"] for mark in spec["mark"] if isinstance(mark, dict) and "hardware_marks" in mark
    ]
    if hardware["res"] != {"cuda": "H100"}:
        raise ValueError("The candidate comparison queue requires H100")
    cards = hardware["num_cards"]
    test_name = spec["test_name"]
    result_dir = "tests/dfx/perf/results"
    snapshot = f"{result_dir}/generated/{case}"
    config = f"{snapshot}/resolved.json"
    result = f"{result_dir}/result_{test_name}_*.json"
    job = deepcopy(benchmark)
    container = next(iter(job["plugins"][0].values()))["podSpec"]["containers"][0]
    container["resources"]["limits"]["nvidia.com/gpu"] = cards
    job.update(
        key=f"candidate-sglang-{case}",
        label=f":speaker: SGLang-Omni · {case} · {cards} H100 · unqualified candidate",
        env={"COMPARISON_CONFIG": config},
        artifact_paths=[result, f"{snapshot}/*.json", f"{snapshot}/*.yaml"],
        commands=[
            f"python3 -m tests.dfx.perf.scripts.resolve_comparison_config --adapter {adapter} --output-dir {snapshot}",
            f"jq -e --arg name {shlex.quote(test_name)} --argjson hardware {shlex.quote(json.dumps(hardware))} "
            "'length == 1 and (.[0] | .test_name == $$name and "
            "[.mark[] | objects | .hardware_marks // empty] == [$$hardware])' "
            '"$${COMPARISON_CONFIG}"',
            *benchmark["commands"],
            'jq -se --arg config "$${COMPARISON_CONFIG}" '
            "'length == 1 and (.[0] | .completed > 0 and .completed == .num_prompts and .failed == 0 "
            f"and .experiment_metadata.test_config.path == $$config)' {result}",
        ],
    )
    return job


def weekly_job(job: dict, environment: dict) -> None:
    """Attach every weekly job to the same immutable build and recorded versions."""
    container = next(iter(job["plugins"][0].values()))["podSpec"]["containers"][0]
    # GPU agents pull through the private ECR cache used by the template.
    # Keep the public source reference in the lock and pin the same digest here.
    repository = container["image"].split("@", 1)[0].rsplit(":", 1)[0]
    container["image"] = repository + "@" + environment["image_digest"]
    job.update(
        depends_on="image-build-sglang-omni",
        concurrency=2,
        concurrency_group="vllm-omni/pr1994/sglang-smoke",
    )
    job["env"].update(
        COMPARISON_IMAGE_DIGEST=environment["image_digest"],
        COMPARISON_SGLANG_OMNI_REVISION=environment["sglang_omni_revision"],
        COMPARISON_SGLANG_REVISION=environment["installed_packages"]["sglang"]["sglang"],
        COMPARISON_ENVIRONMENT_LOCK="tests/dfx/perf/results/comparison-environment.json",
    )
    # Some helpers inherit the YAML command list; Buildkite accepts one command
    # representation, so normalize it before prepending the artifact download.
    commands = job.pop("command", None)
    inherited = job.pop("commands", [])
    if commands is None:
        commands = "\n".join(inherited)
    commands = commands.replace(
        '.experiment_metadata.server_revision == "0.5.22"',
        ".experiment_metadata.server_revision == " + json.dumps(environment["installed_packages"]["sglang"]["sglang"]),
    )
    job["command"] = "\n".join(
        [
            "set -eu",
            'test "$$(git rev-parse HEAD)" = "$${BACKEND_COMPARISON_COMMIT}"',
            'buildkite-agent artifact download "tests/dfx/perf/results/comparison-environment.json" . '
            "--step image-build-sglang-omni",
            commands,
        ]
    )


def smoke_pipeline(
    cases: list[str], *, weekly: bool = False, environment: dict | None = None, only_models: list[str] | None = None
) -> dict:
    selectable_models = WEEKLY_MODEL_KEYS.keys() | CANDIDATE_ADAPTERS.keys()
    if only_models is not None and (
        not weekly
        or not only_models
        or len(only_models) != len(set(only_models))
        or set(only_models) - selectable_models
    ):
        raise ValueError(f"Select distinct comparison model keys from: {', '.join(sorted(selectable_models))}")
    qwen_performance = cases == ["qwen-image-21-perf"]
    video_cases = {"wan22-i2v-perf", "hunyuanvideo15-perf", "minimax-h3-perf"}
    video_performance = len(cases) == 1 and cases[0] in video_cases
    cosmos_performance = cases == ["cosmos3-t2i-perf"]
    if not (qwen_performance or video_performance or cosmos_performance) and (
        not cases or len(cases) != len(set(cases)) or set(cases) - GPU_COUNTS.keys()
    ):
        raise ValueError(f"Select distinct model keys from: {', '.join(GPU_COUNTS)}")
    # The same agent that uploads the result resolves the YAML anchors. Leave
    # environment interpolation to the final upload, after building the steps.
    base = subprocess.check_output(
        ["buildkite-agent", "pipeline", "upload", "--dry-run", "--no-interpolation", "--format", "json", str(PIPELINE)]
    )
    pipeline = json.loads(base)
    weekly_steps = {step["key"]: step for step in pipeline["steps"]}
    image = weekly_steps["image-build-sglang-omni"]
    benchmark = weekly_steps["nightly-sglang-omni-qwen3-omni"]
    candidates = [shared_candidate_job(benchmark, model) for model in only_models or [] if model in CANDIDATE_ADAPTERS]
    if weekly and environment is None:
        image["commands"] = [
            'test "$$(git rev-parse HEAD)" = "$${BACKEND_COMPARISON_COMMIT}"',
            "aws ecr-public get-login-password --region us-east-1 | "
            "docker login --username AWS --password-stdin public.ecr.aws/q9t5s3a7",
            "python3 -c 'import importlib.util, sys; "
            """sys.exit(not (importlib.util.find_spec("tomllib") or importlib.util.find_spec("tomli")))' """
            "|| python3 -m pip install tomli==2.4.1",
            "python3 .buildkite/cuda/scripts/build_weekly_comparison.py",
        ]
        if only_models is not None:
            image["commands"][-1] += " --only-models " + shlex.quote(",".join(only_models))
        pipeline["steps"] = [image]
        return pipeline
    if environment is not None and not weekly:
        raise ValueError("An environment lock is only supported for weekly jobs")
    if qwen_performance:
        pipeline["steps"] = [qwen_image_performance_job(benchmark)]
        return pipeline
    if video_performance:
        pipeline["steps"] = [video_performance_job(benchmark, cases[0].removesuffix("-perf"))]
        return pipeline
    if cosmos_performance:
        pipeline["steps"] = [cosmos_performance_job(benchmark)]
        return pipeline
    pinned_diagnostics = not weekly and set(cases) <= {"hunyuanvideo15", "minimax-h3"}
    pipeline["steps"] = [] if pinned_diagnostics or weekly else [image]
    if weekly:
        tts_benchmark = weekly_steps["nightly-sglang-omni-qwen3-tts"]
        # This route also handles explicit API refreshes. Keep the template's
        # schedule restriction only for the separate label-triggered upload.
        tts_benchmark.pop("if", None)
        pipeline["steps"].extend(
            [
                benchmark,
                tts_benchmark,
                qwen_image_performance_job(benchmark),
                video_performance_job(benchmark, "minimax-h3", weekly=True),
                video_performance_job(benchmark, "wan22-i2v", weekly=True),
            ]
        )
    for case in cases:
        job = deepcopy(benchmark)
        job.update(
            key=f"smoke-sglang-{case}",
            label=f":gpu: SGLang · {case} · one request",
            env={"SMOKE_CASE": case},
            concurrency=2,
            concurrency_group="vllm-omni/pr1994/sglang-smoke",
            artifact_paths=["tests/dfx/perf/results/smoke_*.json"],
        )
        plugin = job["plugins"][0]["github.com/buildkite-plugins/kubernetes-buildkite-plugin"]
        container = plugin["podSpec"]["containers"][0]
        container["resources"]["limits"]["nvidia.com/gpu"] = GPU_COUNTS[case]
        if pinned_diagnostics:
            job.pop("depends_on", None)
            job["env"]["COMPARISON_IMAGE_DIGEST"] = QWEN_IMAGE_DIGEST
            container["image"] = container["image"].rsplit(":", 1)[0] + "@" + QWEN_IMAGE_DIGEST
        commands = [
            'test "$$(git rev-parse HEAD)" = "$${BACKEND_COMPARISON_COMMIT}"',
            'export HF_TOKEN="$${VLLM_CI_HF_TOKEN}"',
            'export PYTHONPATH="$$PWD$${PYTHONPATH:+:$$PYTHONPATH}"',
        ]
        if pinned_diagnostics:
            commands.insert(0, "set -eu")
        if case in {"minicpm-o", "minicpm-o-perf"}:
            commands.insert(0, "set -eu")
            # Use the same client/voice-conditioning path as the measured case.
            # Keep the single request in a distinct artifact directory.
            commands.extend(
                [
                    "export BENCHMARK_DIR=tests/dfx/perf/results/minicpm-smoke",
                    """jq '.[0].benchmark_params[0] += {num_prompts:[1],num_warmups:0,ready_check_timeout_sec:0}' """
                    "tests/dfx/perf/tests/test_minicpmo_4_5_sglang.json > /tmp/minicpm-smoke.json",
                    "pytest -s -v tests/dfx/perf/scripts/run_benchmark.py --test-config-file /tmp/minicpm-smoke.json "
                    "--run-level full_model",
                    "jq -se 'length == 1 and (.[0] | .completed == 1 and .failed == 0 "
                    "and .total_audio_duration_s > 0 and .total_audio_frames > 0 and .mean_audio_ttfp_ms > 0)' "
                    '"$${BENCHMARK_DIR}"/*.json',
                ]
            )
            job["artifact_paths"] = ["tests/dfx/perf/results/minicpm-smoke/*.json"]
            if case == "minicpm-o-perf":
                job.update(
                    key="perf-sglang-minicpm-o",
                    label=":speaker: SGLang-Omni · MiniCPM-o 4.5 · smoke then C1/32",
                )
                commands.extend(
                    [
                        "export BENCHMARK_DIR=tests/dfx/perf/results",
                        "python3 .buildkite/cuda/scripts/check_vllm_runtime.py --benchmark-client",
                        "pytest -s -v tests/dfx/perf/scripts/run_benchmark.py "
                        "--test-config-file tests/dfx/perf/tests/test_minicpmo_4_5_sglang.json --run-level full_model",
                        "jq -se 'length == 1 and (.[0] | .completed == 32 and .failed == 0 "
                        "and .num_audio_rtf_samples == 32 and .num_audio_ttfp_samples == 32 "
                        "and .total_audio_duration_s > 0 and .mean_audio_ttfp_ms > 0)' "
                        '"$${BENCHMARK_DIR}"/result_test_sglang_minicpmo_4_5_*.json',
                    ]
                )
                job["artifact_paths"].append("tests/dfx/perf/results/result_test_sglang_minicpmo_4_5_*.json")
        else:
            if case == "hunyuanvideo15" and pinned_diagnostics:
                commands.extend(
                    [
                        "sglang_source_root=\"$$(/opt/sglang/bin/python3 -c 'import sglang; from pathlib import Path; "
                        "print(Path(sglang.__file__).resolve().parent.parent)')\"",
                        'git -C /tmp apply --unsafe-paths --directory="$${sglang_source_root}" --check '
                        '"$$PWD/docker/patches/sglang-diffusion-config-only-guider.patch"',
                        'git -C /tmp apply --unsafe-paths --directory="$${sglang_source_root}" '
                        '"$$PWD/docker/patches/sglang-diffusion-config-only-guider.patch"',
                        'CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 /opt/sglang/bin/python3 -m pytest '
                        "--noconftest -o addopts='' -q tests/dfx/perf/tests/test_sglang_diffusion_loader.py",
                    ]
                )
            commands.append(
                '/opt/sglang/bin/python3 tests/dfx/perf/scripts/run_sglang_diffusion_smoke.py "$${SMOKE_CASE}"'
            )
        job["command"] = "\n".join(commands)
        pipeline["steps"].append(job)
    if weekly:
        if only_models is not None:
            selected_keys = {WEEKLY_MODEL_KEYS[model] for model in only_models if model in WEEKLY_MODEL_KEYS}
            pipeline["steps"] = [job for job in pipeline["steps"] if job["key"] in selected_keys] + candidates
        for job in pipeline["steps"]:
            weekly_job(job, environment)
    return pipeline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("cases", nargs="?", help="Comma-separated model keys")
    selection.add_argument("--weekly", action="store_true", help="Run the validated comparison workloads")
    parser.add_argument("--environment-lock", type=Path, help="Built weekly image and exact package versions")
    parser.add_argument(
        "--only-models", help="Comma-separated comparison model keys to run with a freshly locked image"
    )
    args = parser.parse_args()
    try:
        cases = ["minicpm-o-perf"] if args.weekly else args.cases.split(",")
        environment = json.loads(args.environment_lock.read_text()) if args.environment_lock else None
        only_models = args.only_models.split(",") if args.only_models is not None else None
        print(json.dumps(smoke_pipeline(cases, weekly=args.weekly, environment=environment, only_models=only_models)))
    except ValueError as exc:
        parser.error(str(exc))
