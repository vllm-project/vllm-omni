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
        assert (params["num_warmups"], params["seed"], params["extra_body"]["seed"]) == (2, 42, 42)
        assert params["extra_body"]["num_inference_steps"] == 8
        serve = case["server_params"]["serve_args"]
        assert serve == {"backend": "sglang", "num-gpus": 4, "vae-tiling": True, "warmup-mode": "off"}
        assert mark["num_cards"] == 4
    elif scenario == "hunyuan-image-dit-random":
        assert (params["dataset_name"], params["max_concurrency"], params["num_prompts"]) == (
            "random",
            [1, 4],
            [16, 32],
        )
        assert (params["num_warmups"], params["seed"]) == (2, 42)
        assert (params["extra_body"]["width"], params["extra_body"]["height"]) == (1024, 1024)
        assert (params["extra_body"]["num_inference_steps"], params["extra_body"]["seed"]) == (8, 42)
        serve = case["server_params"]["serve_args"]
        assert (
            serve["num-gpus"],
            serve["tp-size"],
            serve["ulysses-degree"],
            serve["ring-degree"],
            serve["cfg-parallel-size"],
            serve["vae-tiling"],
        ) == (4, 1, 4, 1, 1, True)
        for rejected in ("stages", "vae-use-tiling", "vae-patch-parallel-size", "quantization"):
            assert rejected not in serve
        assert mark["num_cards"] == 4


def test_h3_image_is_removed():
    data = catalog()
    assert not any("h3" in name for name in data["routes"])
    assert not any(item["id"].startswith("h3-image") for item in data["skipped"])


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
