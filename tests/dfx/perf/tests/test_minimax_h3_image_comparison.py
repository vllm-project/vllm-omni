# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3-Image comparison jobs keep one server per H100 topology."""

import json
from pathlib import Path

import pytest

from tests.dfx.perf.scripts.resolve_comparison_config import resolve_comparison_config
from tests.dfx.perf.scripts.sglang_omni_server import _serve_args

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "tests/dfx/perf/tests/test_minimax_h3_image_vllm_omni.json"
ADAPTERS = {
    1: ROOT / "tests/dfx/perf/adapters/minimax_h3_image_h100_1.json",
    4: ROOT / "tests/dfx/perf/adapters/minimax_h3_image_h100_4.json",
}


def test_official_source_keeps_11765_profiles_without_two_card():
    names = {case["test_name"] for case in json.loads(SOURCE.read_text())}
    assert names == {
        "test_minimax_h3_image_single_gpu_dlo",
        "test_minimax_h3_image_tp4",
        "test_minimax_h3_image_tp4_mi325",
        "test_minimax_h3_image_single_gpu_mi325",
        "test_minimax_h3_image_a3_1card_sp2_dlo",
        "test_minimax_h3_image_a3_4card_tp8",
    }
    assert "test_minimax_h3_image_tp2" not in names
    assert "test_minimax_h3_image_a3_2card_sp4_dlo" not in names


@pytest.mark.parametrize("cards", [1, 4])
def test_h100_job_runs_t2i_and_edit_on_one_server(cards):
    case = resolve_comparison_config(ADAPTERS[cards], repo_root=ROOT)[0]
    by_name = {item["name"]: item for item in case["benchmark_params"]}
    assert case["server_type"] == "sglang-diffusion"
    assert case["server_params"]["model"] == "MiniMaxAI/MiniMax-H3-Image"
    assert list(by_name) == ["t2i_2048x2048_steps6", "edit_2048x2048_steps6"]
    for params in by_name.values():
        assert params["max_concurrency"] == [1, 16]
        assert params["num_prompts"] == [10, 32]
        assert params["num_warmups"] == 2
        assert params["extra_body"] == {
            "size": "2048x2048",
            "num_inference_steps": 6,
            "guidance_scale": 1,
            "seed": 42,
            "generator_device": "cpu",
        }
        assert "baseline" not in params
    assert by_name["t2i_2048x2048_steps6"]["dataset_name"] == "random"
    assert by_name["edit_2048x2048_steps6"]["dataset_name"] == "random-mm"
    assert by_name["edit_2048x2048_steps6"]["random_mm_bucket_config"] == {"(1024, 1024, 1)": 1.0}
    serve = case["server_params"]["serve_args"]
    assert serve["num-gpus"] == cards
    assert serve["enable-torch-compile"] is False
    assert serve["disable-conditioning-cache"] is True
    assert "quantization" not in serve
    rendered = _serve_args(serve)
    index = rendered.index("--disable-conditioning-cache")
    assert index + 1 == len(rendered) or rendered[index + 1].startswith("--")
    if cards == 1:
        assert serve["layerwise-offload-components"] == "dit,text_encoder"
        assert serve["minimax-h3-adaln-online"] is True
        assert case["mark"][0]["hardware_marks"]["num_cards"] == 1
    else:
        assert serve["tp-size"] == 4
        assert serve["sp-degree"] == 1
        assert serve["encoder-parallel"] == "fold"
        assert serve["dit-layerwise-offload"] is False
        assert case["mark"][0]["hardware_marks"]["num_cards"] == 4
