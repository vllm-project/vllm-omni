# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 T2VA comparison keeps the official 50-step custom workload."""

import json
from pathlib import Path

import pytest
import yaml

from tests.dfx.perf.scripts.resolve_comparison_config import resolve_comparison_config
from tests.dfx.perf.scripts.sglang_omni_server import _serve_args
from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "tests/dfx/perf/tests/test_minimax_h3_vllm_omni.json"
ADAPTER = ROOT / "tests/dfx/perf/adapters/minimax_h3_t2va_h100_4.json"
NPU_ADAPTER = ROOT / "tests/dfx/perf/adapters/minimax_h3_t2va_npu_4.json"
ASSET = ROOT / "tests/assets/minimax_h3/perf_t2va.jsonl"
PIPELINE = ROOT / ".buildkite/cuda/test-sglang-omni.yml"


def test_partial_hsdp_cases_are_present_and_the_asset_is_one_prompt():
    names = {case["test_name"] for case in json.loads(SOURCE.read_text())}
    assert "test_minimax_h3_t2v_partial_hsdp_4gpu" in names
    assert "test_minimax_h3_t2v_partial_hsdp_50step_4gpu" in names
    row = json.loads(ASSET.read_text())
    assert row["prompt"].startswith("At night, while their owner sleeps")


def test_h100_job_keeps_the_official_t2va_request_and_sglang_topology():
    case = resolve_comparison_config(ADAPTER, repo_root=ROOT)[0]
    (params,) = case["benchmark_params"]
    assert case["server_type"] == "sglang-diffusion"
    assert case["server_params"]["model"] == "MiniMaxAI/MiniMax-H3"
    assert case["mark"][0]["hardware_marks"] == {"res": {"cuda": "H100"}, "num_cards": 4}
    assert params["name"] == "1344x768_duration5_steps50"
    assert params["dataset_name"] == "custom"
    assert params["dataset_path"] == "tests/assets/minimax_h3/perf_t2va.jsonl"
    assert params["endpoint"] == "/v1/videos"
    assert (params["num_prompts"], params["max_concurrency"], params["num_warmups"]) == (3, 1, 1)
    assert params["extra_body"]["width"] == 1344
    assert params["extra_body"]["height"] == 768
    assert params["extra_body"]["num_inference_steps"] == 50
    assert "num_frames" not in params["extra_body"]
    extra = json.loads(params["extra_body"]["extra_params"])
    assert extra == {
        "task": "t2va",
        "duration": 5.0,
        "aspect_ratio": "16:9",
        "audio_flow_shift": 3.0,
    }
    assert params["extra_body"]["target"] == {
        "short_edge": 768,
        "aspect_ratio": "16:9",
        "duration_seconds": 5.0,
    }
    assert params["extra_body"]["conditions"] == []
    assert params["extra_body"]["seconds"] == 5
    assert params["result_metadata"]["comparison_config"]["request_additions"]["target"]["duration_seconds"] == 5.0
    assert "baseline" not in params
    assert params["result_metadata"]["resolution"] == "1344x768"
    assert params["result_metadata"]["num_inference_steps"] == 50
    serve = case["server_params"]["serve_args"]
    assert serve == {
        "backend": "sglang",
        "model-variant": "fl2va",
        "num-gpus": 4,
        "tp-size": 2,
        "sp-degree": 2,
        "ulysses-degree": 2,
        "ring-degree": 1,
        "performance-mode": "speed",
        "enable-torch-compile": False,
        "trust-remote-code": True,
    }
    assert "cache-dit-config" not in serve
    assert "num-inference-steps" not in serve
    assert "laser_attn" not in json.dumps(serve)


def test_npu_candidate_keeps_the_official_request_and_measured_sglang_serve():
    case = resolve_comparison_config(NPU_ADAPTER, repo_root=ROOT)[0]
    assert case["server_params"]["env"]["PYTORCH_NPU_ALLOC_CONF"] == "expandable_segments:True"
    (params,) = case["benchmark_params"]
    source_case = next(
        item
        for item in json.loads(SOURCE.read_text())
        if item["test_name"] == "test_minimax_h3_t2v_partial_hsdp_50step_4gpu"
    )
    assert "diffusion-offload-config" not in source_case["server_params"]["serve_args"]
    assert source_case["server_params"]["serve_args"]["use-hsdp"] is True
    assert "test_minimax_h3_t2v_resident_50step_4npu_a3" not in SOURCE.read_text()
    assert case["server_type"] == "sglang-diffusion"
    assert case["server_params"]["model"] == "MiniMaxAI/MiniMax-H3"
    assert case["mark"][0]["hardware_marks"] == {"res": {"npu": "A3"}, "num_cards": 4}
    assert {mark.name for mark in hardware_marks(res={"npu": "A3"}, num_cards=4)} >= {"npu", "A3", "cards_4"}
    assert params["name"] == "1344x768_duration5_steps50"
    assert params["dataset_name"] == "custom"
    assert params["dataset_path"] == "tests/assets/minimax_h3/perf_t2va.jsonl"
    assert params["endpoint"] == "/v1/videos"
    assert (params["num_prompts"], params["max_concurrency"], params["num_warmups"]) == (3, 1, 1)
    assert params["extra_body"]["width"] == 1344
    assert params["extra_body"]["height"] == 768
    assert params["extra_body"]["num_inference_steps"] == 50
    assert params["extra_body"]["seed"] == 1101
    assert params["extra_body"]["flow_shift"] == 12.0
    extra = json.loads(params["extra_body"]["extra_params"])
    assert extra == {
        "task": "t2va",
        "duration": 5.0,
        "aspect_ratio": "16:9",
        "audio_flow_shift": 3.0,
    }
    assert params["extra_body"]["target"] == {
        "short_edge": 768,
        "aspect_ratio": "16:9",
        "duration_seconds": 5.0,
    }
    assert params["extra_body"]["conditions"] == []
    assert params["extra_body"]["seconds"] == 5
    assert "baseline" not in params
    assert params["result_metadata"]["comparison_status"] == "candidate"
    assert params["result_metadata"]["resolution"] == "1344x768"
    assert params["result_metadata"]["num_inference_steps"] == 50
    serve = case["server_params"]["serve_args"]
    assert serve == {
        "backend": "sglang",
        "model-type": "diffusion",
        "model-variant": "fl2va",
        "num-gpus": 4,
        "tp-size": 1,
        "sp-degree": 4,
        "ulysses-degree": 4,
        "ring-degree": 1,
        "attention-backend": "laser_attn",
        "dit-cpu-offload": False,
        "component-residency": "text_encoder=layerwise-offload",
        "component-precisions.text_encoder": "bf16",
        "enable-torch-compile": False,
        "minimax-h3-adaln-online": True,
        "vae-config.use-parallel-decode": True,
        "vae-config.use-parallel-tiling": True,
        "vae-config.parallel-decode-mode": "tiled",
    }
    assert "cache-dit-config" not in serve
    assert "quantization" not in serve
    assert _serve_args(serve) == [
        "--backend",
        "sglang",
        "--model-type",
        "diffusion",
        "--model-variant",
        "fl2va",
        "--num-gpus",
        "4",
        "--tp-size",
        "1",
        "--sp-degree",
        "4",
        "--ulysses-degree",
        "4",
        "--ring-degree",
        "1",
        "--attention-backend",
        "laser_attn",
        "--dit-cpu-offload",
        "false",
        "--component-residency",
        "text_encoder=layerwise-offload",
        "--component-precisions.text_encoder",
        "bf16",
        "--enable-torch-compile",
        "false",
        "--minimax-h3-adaln-online",
        "true",
        "--vae-config.use-parallel-decode",
        "true",
        "--vae-config.use-parallel-tiling",
        "true",
        "--vae-config.parallel-decode-mode",
        "tiled",
    ]


def _step_commands(document: dict) -> str:
    chunks: list[str] = []
    for step in document["steps"]:
        command = step.get("commands", step.get("command", ""))
        chunks.append("\n".join(command) if isinstance(command, list) else str(command))
        chunks.append(str(step.get("key", "")))
    return "\n".join(chunks)


def test_npu_case_is_scheduled_on_the_a3_diffusion_image():
    document = yaml.safe_load(PIPELINE.read_text())
    by_key = {step["key"]: step for step in document["steps"]}
    job = by_key["perf-sglang-npu-minimax-h3-t2va-4"]
    command = "\n".join(job["commands"])
    assert job["depends_on"] == "image-build-sglang-diffusion-npu"
    assert job["mirror_hardwares"] == "a3_npu_4"
    assert "minimax_h3_t2va_npu_4.json" in command
    assert "run_benchmark.py" in command
    assert "npu_bench.py" not in command
    assert by_key["perf-sglang-npu-minicpm-o-seed-tts"]["depends_on"] == "image-build-sglang-omni-npu"
    assert by_key["perf-sglang-npu-qwen3-tts-base-c64"]["depends_on"] == "image-build-sglang-omni-npu"
    diffusion = by_key["image-build-sglang-diffusion-npu"]
    assert diffusion["agents"] == {"queue": "ascend-a3", "resource_class": "npu-2"}
    assert "build-comparison-diffusion-image.sh --image-only" in "\n".join(diffusion["commands"])
    assert "minimax_h3_t2va_h100_4.json" in PIPELINE.read_text()
    npu_pipeline = (ROOT / ".buildkite/npu/pipeline-npu.yml").read_text()
    assert "minimax_h3_t2va_npu_4" not in npu_pipeline
    image_builder = (ROOT / ".buildkite/npu/scripts/comparison_image.py").read_text()
    assert 'version = stack["sglang-version"]' in image_builder
    assert "quay.io/ascend/sglang:main-cann9.0.0-910b" not in image_builder
    dockerfile = (ROOT / "docker/Dockerfile.sglang-diffusion-npu").read_text()
    assert "lmsysorg/sglang:v1.0.0-cann9.1.0-a3@sha256:549deeb92f366645e9b86d536389695fa0f717c697708e0763d3ecf11554eb4b" in dockerfile
    assert "import sglang.multimodal_gen" in dockerfile
    assert "910" not in dockerfile
