# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 T2VA comparison keeps the official 50-step custom workload."""

import json
from pathlib import Path

import pytest

from tests.dfx.perf.scripts.resolve_comparison_config import resolve_comparison_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "tests/dfx/perf/tests/test_minimax_h3_vllm_omni.json"
ADAPTER = ROOT / "tests/dfx/perf/adapters/minimax_h3_t2va_h100_4.json"
ASSET = ROOT / "tests/assets/minimax_h3/perf_t2va.jsonl"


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
