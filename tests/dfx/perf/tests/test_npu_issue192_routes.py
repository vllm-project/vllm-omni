# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Issue 192 NPU routes resolve shared workloads without rewriting the source cases."""

import json
import shutil
from pathlib import Path

import pytest

from tests.dfx.perf.scripts import resolve_comparison_config as resolver

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
CATALOG = Path("tests/dfx/perf/adapters/npu_issue192_routes.json")
SMOKE_ADAPTER = "tests/dfx/perf/adapters/minicpmo_seed_tts_h100.json"
SMOKE_DEPLOY = "tests/dfx/perf/deploy/sgl_minicpmo_seed_tts_ascend.yaml"


def catalog():
    return json.loads((resolver.ROOT / CATALOG).read_text(encoding="utf-8"))


def resolve(scenario: str):
    return resolver.resolve_comparison_config(resolver.scenario_adapter(scenario), repo_root=resolver.ROOT)[0]


@pytest.mark.parametrize("scenario", sorted(json.loads((resolver.ROOT / CATALOG).read_text())["routes"]))
def test_issue_route_keeps_source_workload(scenario):
    case = resolve(scenario)
    params = case["benchmark_params"][0]
    mark = case["mark"][0]["hardware_marks"]
    assert mark["res"] == {"npu": "A3"}
    assert case["server_type"] in {"sglang-omni", "sglang-diffusion"}
    assert "quantization" not in case["server_params"].get("serve_args", {})
    if scenario == "minicpm-seed-tts-c64":
        assert (params["dataset_name"], params["max_concurrency"], params["num_prompts"], params["num_warmups"]) == (
            "seed-tts",
            [64],
            [1088],
            0,
        )
        assert params["extra_body"]["talker_max_new_tokens"]
        assert mark["num_cards"] == 2
    elif scenario == "qwen3-omni-seed-tts-c64":
        assert (params["dataset_name"], params["max_concurrency"], params["num_prompts"]) == ("seed-tts", [64], [1088])
        assert params["omni_isolate_prefix_cache"] is False
        assert mark["num_cards"] == 2
    elif scenario == "qwen3-tts-base-2card-c64":
        assert (params["dataset_name"], params["max_concurrency"], params["num_prompts"]) == ("seed-tts", [64], [128])
        assert params["dataset_path"] == "linyueqian/seed-tts-eval-subset"
        assert mark["num_cards"] == 2
    elif scenario == "hunyuan-image-ar-dit-custom":
        assert (params["dataset_name"], params["max_concurrency"], params["num_prompts"]) == (
            "custom_image",
            [1, 16],
            [16, 96],
        )
        assert case["server_params"]["serve_args"]["stages"][0]["tensor_parallel_size"] == 2
        assert case["server_params"]["serve_args"]["stages"][1]["ulysses_degree"] == 2
        assert mark["num_cards"] == 4
    elif scenario == "hunyuan-image-dit-random":
        assert (params["dataset_name"], params["max_concurrency"]) == ("random", [1, 4])
        assert params["extra_body"]["num_inference_steps"] == 8
        assert case["server_params"]["serve_args"]["ulysses-degree"] == 4
        assert mark["num_cards"] == 4
    elif scenario.startswith("h3-image-") and scenario.endswith("c1"):
        assert params["max_concurrency"] == 1
        assert params["extra_body"]["num_inference_steps"] == 6
        assert params["extra_body"]["size"] == "2048x2048"
        serve = case["server_params"]["serve_args"]
        rejected = {"text-encoder-tp-size", "enforce-eager", "diffusion-offload-config"}
        assert rejected.isdisjoint(serve)
        assert serve["encoder-parallel"] == "fold"
        assert serve["warmup-mode"] == "off"
        assert mark["num_cards"] == (8 if "4card" in scenario else 2)
        if "4card" in scenario:
            assert (serve["num-gpus"], serve["tp-size"], serve["ulysses-degree"]) == (8, 8, 1)
            assert "dit-layerwise-offload" not in serve
        else:
            assert (serve["num-gpus"], serve["tp-size"], serve["ulysses-degree"]) == (2, 1, 2)
            assert serve["dit-layerwise-offload"] is True
        if "random-mm" in scenario:
            assert params["dataset_name"] == "random-mm"
            assert params["random_mm_bucket_config"] == {"(1024, 1024, 1)": 1.0}
        else:
            assert params["dataset_name"] == "random"


def test_skipped_rows_are_not_routed_and_name_real_files():
    data = catalog()
    skipped = {item["id"] for item in data["skipped"]}
    assert skipped and not skipped & set(data["routes"])
    for item in data["skipped"]:
        assert item["model"] and item["deploy"] and item["dataset"] and item["traffic"] and item["reason"]
        for relative in item["searched"]:
            assert (resolver.ROOT / relative).is_file(), relative


def test_formal_minicpm_stays_distinct_from_the_smoke():
    smoke = (resolver.ROOT / "tests/dfx/perf/scripts/run_sglang_npu_smoke.py").read_text(encoding="utf-8")
    assert f'ADAPTER = Path("{SMOKE_ADAPTER}")' in smoke
    assert SMOKE_DEPLOY in smoke
    formal = resolve("minicpm-seed-tts-c64")
    params = formal["benchmark_params"][0]
    assert formal["server_params"]["model"] == "openbmb/MiniCPM-o-4_5"
    target = params["result_metadata"]["comparison_config"]["target_deploy"]["path"]
    assert target.endswith("sgl_minicpmo_seed_tts_npu_c64.yaml")
    assert params["max_concurrency"] == [64]


def test_card_count_override_and_source_drift_fail(tmp_path):
    adapter_path = resolver.scenario_adapter("qwen3-tts-base-2card-c64")
    adapter = json.loads((resolver.ROOT / adapter_path).read_text(encoding="utf-8"))
    files = [adapter_path, Path(adapter["source"]["file"]), Path(adapter["server_params"]["serve_args"]["config"])]
    for path in files:
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resolver.ROOT / path, destination)
    shutil.copyfile(resolver.ROOT / CATALOG, tmp_path / CATALOG)
    copied = tmp_path / adapter_path
    payload = json.loads(copied.read_text(encoding="utf-8"))
    payload["hardware_override"]["value"]["num_cards"] = 1
    copied.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="card count"):
        resolver.resolve_comparison_config(adapter_path, repo_root=tmp_path)
    payload["hardware_override"]["value"]["num_cards"] = 2
    copied.write_text(json.dumps(payload), encoding="utf-8")
    source = tmp_path / adapter["source"]["file"]
    cases = json.loads(source.read_text(encoding="utf-8"))
    case = next(item for item in cases if item["test_name"] == adapter["source"]["test_name"])
    workload = next(item for item in case["benchmark_params"] if item.get("eval_phase") == "throughput")
    workload["max_concurrency"] = [8, 16, 32]
    source.write_text(json.dumps(cases), encoding="utf-8")
    with pytest.raises(ValueError, match="max_concurrency"):
        resolver.resolve_comparison_config(adapter_path, repo_root=tmp_path)


def test_scenario_cli_rejects_unknown_names():
    with pytest.raises(ValueError, match="Unknown NPU scenario"):
        resolver.scenario_adapter("qwen-image-21-turbo-random-c8")
