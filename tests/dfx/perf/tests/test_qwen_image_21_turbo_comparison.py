# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen-Image-2.1-Turbo comparison adapters stay on the official H100 workloads."""

import json
from pathlib import Path

import pytest

from tests.dfx.perf.scripts.resolve_comparison_config import resolve_comparison_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "tests/dfx/perf/tests/test_qwen_image_21_turbo_vllm_omni.json"
ADAPTERS = {
    "1024x1024_t2i_steps8": ROOT / "tests/dfx/perf/adapters/qwen_image_21_turbo_t2i_h100.json",
    "1024x1024_edit_1img_steps8": ROOT / "tests/dfx/perf/adapters/qwen_image_21_turbo_edit_h100.json",
}


def test_official_source_keeps_h100_and_a3_rows():
    names = {case["test_name"] for case in json.loads(SOURCE.read_text())}
    assert names == {
        "test_qwen_image_21_turbo_single_device",
        "test_qwen_image_21_turbo_t2i_single_device_a3",
        "test_qwen_image_21_turbo_edit_single_device_a3",
    }


@pytest.mark.parametrize("workload", ["1024x1024_t2i_steps8", "1024x1024_edit_1img_steps8"])
def test_h100_adapter_keeps_official_workload(workload):
    case = resolve_comparison_config(ADAPTERS[workload], repo_root=ROOT)[0]
    params = case["benchmark_params"][0]
    assert case["server_type"] == "sglang-diffusion"
    assert case["server_params"]["model"] == "Qwen/Qwen-Image-2.1-Turbo"
    assert case["server_params"]["serve_args"] == {
        "backend": "sglang",
        "num-gpus": 1,
        "performance-mode": "speed",
        "attention-backend": "fa",
        "enable-torch-compile": False,
    }
    assert "quantization" not in case["server_params"]["serve_args"]
    assert params["name"] == workload
    assert params["max_concurrency"] == [1, 8]
    assert params["num_prompts"] == [20, 160]
    assert params["extra_body"] == {"width": 1024, "height": 1024, "true_cfg_scale": 1.0}
    assert "num_inference_steps" not in params["extra_body"]
    assert params["result_metadata"]["resolution"] == "1024x1024"
    assert params["result_metadata"]["num_inference_steps"] == 8
    assert "num-inference-steps" not in case["server_params"]["serve_args"]
    assert "baseline" not in params
    assert "SEED_TTS_SIM_EVAL" not in json.dumps(case)
    assert "wer" not in json.dumps(params).lower()
    if workload == "1024x1024_t2i_steps8":
        assert params["dataset_name"] == "random"
        assert params["endpoint"] == "/v1/images/generations"
    else:
        assert params["dataset_name"] == "random-mm"
        assert params["endpoint"] == "/v1/images/edits"
        assert params["random_mm_base_items_per_request"] == 1
