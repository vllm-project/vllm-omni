# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU adapters resolve shared workloads when invoked with --adapter."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from tests.dfx.perf.scripts import resolve_comparison_config as resolver

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
SMOKE_ADAPTER = "tests/dfx/perf/adapters/minicpmo_seed_tts_h100.json"
SMOKE_DEPLOY = "tests/dfx/perf/deploy/sgl_minicpmo_seed_tts_ascend.yaml"
ADAPTERS = {
    "minicpm": Path("tests/dfx/perf/adapters/minicpmo_seed_tts_npu.json"),
    "minicpm-duplex": Path("tests/dfx/perf/adapters/minicpmo_duplex_eval_c1_npu.json"),
    "qwen3-omni": Path("tests/dfx/perf/adapters/qwen3_omni_seed_tts_npu.json"),
    "qwen3-omni-duplex": Path("tests/dfx/perf/adapters/qwen3_omni_duplex_eval_c1_npu.json"),
    "qwen3-tts": Path("tests/dfx/perf/adapters/qwen3_tts_base_npu_c64.json"),
    "hunyuan-ar-dit": Path("tests/dfx/perf/adapters/hunyuan_image3_ar_dit_npu.json"),
    "hunyuan-dit": Path("tests/dfx/perf/adapters/hunyuan_image3_dit_sp4_npu.json"),
}
GPU_ADAPTERS = {
    "qwen3-omni": Path("tests/dfx/perf/adapters/qwen3_omni_seed_tts_h100.json"),
    "qwen3-omni-duplex": Path("tests/dfx/perf/adapters/qwen3_omni_duplex_eval_c1_h100.json"),
    "qwen3-tts": Path("tests/dfx/perf/adapters/qwen3_tts_base_h100_c64.json"),
    "hunyuan-ar-dit": Path("tests/dfx/perf/adapters/hunyuan_image3_ar_dit_h100.json"),
    "hunyuan-dit": Path("tests/dfx/perf/adapters/hunyuan_image3_dit_sp4_h100.json"),
}


def resolve(adapter: Path):
    return resolver.resolve_comparison_config(adapter, repo_root=resolver.ROOT)[0]


@pytest.mark.parametrize("name", sorted(ADAPTERS))
def test_adapter_keeps_source_workload(name):
    case = resolve(ADAPTERS[name])
    params = case["benchmark_params"][0]
    mark = case["mark"][0]["hardware_marks"]
    assert mark["res"] == {"npu": "A3"}
    assert case["server_type"] in {"sglang-omni", "sglang-diffusion"}
    assert "quantization" not in case["server_params"].get("serve_args", {})
    if name == "minicpm":
        by_name = {item["name"]: item for item in case["benchmark_params"]}
        assert list(by_name) == ["seed-tts-c1", "seed-tts-c64"]
        assert (by_name["seed-tts-c64"]["max_concurrency"], by_name["seed-tts-c64"]["num_prompts"]) == ([64], [1088])
        assert (by_name["seed-tts-c1"]["max_concurrency"], by_name["seed-tts-c1"]["num_prompts"]) == ([1], [32])
        assert by_name["seed-tts-c64"]["extra_body"]["talker_max_new_tokens"] == 3968
        assert by_name["seed-tts-c64"]["seed_tts_wer_eval"] is False
        assert by_name["seed-tts-c64"]["max_seed_tts_mean_wer"] is None
        assert by_name["seed-tts-c64"]["min_seed_tts_mean_sim"] is None
        assert "SEED_TTS_SIM_EVAL" not in by_name["seed-tts-c64"].get("benchmark_env", {})
        deploy = yaml.safe_load(
            (resolver.ROOT / case["server_params"]["serve_args"]["config"]).read_text(encoding="utf-8")
        )
        assert "processes" not in deploy
        assert "async_chunk" not in deploy
        assert [deploy["stages"][stage].get("gpu") for stage in ("thinker", "talker", "code2wav")] == [0, 0, 0]
        assert "speculative_algorithm" not in deploy["stages"]["thinker"]["engine"]
        assert deploy["stages"]["talker"]["engine"]["max_running_requests"] == 32
        assert deploy["stages"]["thinker"]["engine"]["max_running_requests"] == 64
        assert params["result_metadata"]["inference_devices"] == 1
        assert mark["num_cards"] == 2
    elif name == "minicpm-duplex":
        assert (params["name"], params["dataset_name"], params["max_concurrency"], params["num_prompts"]) == (
            "c1_perf",
            "omni-duplex-eval",
            [1],
            [15],
        )
        assert params["duplex_eval_protocol"] == "sglang-session"
        assert params["required_duplex_metrics"] == ["unit_lag_s", "duplex_client_ttfp_ms", "duplex_client_ttft_ms"]
        assert params["extra_body"] == {"force_listen_count": 0}
        assert params["duplex_eval_evaluate"] is False
        assert mark["num_cards"] == 2
        deploy = yaml.safe_load((resolver.ROOT / case["server_params"]["serve_args"]["config"]).read_text())
        assert deploy["config_cls"] == "MiniCPMODuplexPipelineConfig"
        assert deploy["speech"]["enable_chunk_cuda_graph"] is False
        assert params["result_metadata"]["inference_devices"] == 1
    elif name == "qwen3-omni":
        assert (params["dataset_name"], params["max_concurrency"], params["num_prompts"]) == ("seed-tts", [64], [1088])
        assert params["omni_isolate_prefix_cache"] is False
        assert params["seed_tts_wer_eval"] is False
        assert params["benchmark_env"]["SEED_TTS_WER_EVAL"] == "0"
        assert "SEED_TTS_SIM_EVAL" not in params["benchmark_env"]
        assert params["result_validation"]["accuracy"] is False
        assert "accuracy_baseline" not in params["result_validation"]
        assert mark["num_cards"] == 3
        deploy = yaml.safe_load(
            (resolver.ROOT / "tests/dfx/perf/deploy/sgl_qwen3_omni_seed_tts_npu.yaml").read_text(encoding="utf-8")
        )
        stages = deploy["stages"]
        assert (stages["thinker"]["gpu"], stages["thinker"]["tp_size"], stages["thinker"]["gpu_memory_fraction"]) == (
            [0, 1],
            2,
            0.6,
        )
        assert (stages["talker_ar"]["gpu"], stages["code2wav"]["gpu"]) == (2, 2)
        assert (stages["talker_ar"]["gpu_memory_fraction"], stages["code2wav"]["gpu_memory_fraction"]) == (0.6, 0.3)
        assert "processes" not in deploy
    elif name == "qwen3-omni-duplex":
        assert (params["name"], params["dataset_name"], params["max_concurrency"], params["num_prompts"]) == (
            "c1_response_stats",
            "omni-duplex-eval",
            [1],
            [16],
        )
        assert params["required_duplex_metrics"] == [
            "real_time_factor",
            "duplex_client_rtf",
            "duplex_client_ttfp_ms",
            "duplex_client_ttft_ms",
        ]
        assert params["duplex_eval_protocol"] == "sglang-session"
        assert "duplex_eval_evaluate" not in params
        assert mark["num_cards"] == 4
        assert case["server_params"]["serve_args"]["enable-realtime"] is True
        assert case["server_params"]["serve_args"]["config"].endswith("sgl_qwen3_omni_session_npu.yaml")
        assert params["result_metadata"]["inference_devices"] == 3
    elif name == "qwen3-tts":
        assert (params["dataset_name"], params["max_concurrency"], params["num_prompts"]) == ("seed-tts", [64], [128])
        assert params["dataset_path"] == "linyueqian/seed-tts-eval-subset"
        assert params.get("seed_tts_wer_eval") is not True
        assert "SEED_TTS_SIM_EVAL" not in params.get("benchmark_env", {})
        assert mark["num_cards"] == 2
    elif name == "hunyuan-ar-dit":
        assert (params["dataset_name"], params["max_concurrency"], params["num_prompts"]) == (
            "custom_image",
            [1, 16],
            [16, 96],
        )
        assert (params["num_warmups"], params["seed"], params["extra_body"]["seed"]) == (2, 42, 42)
        assert params["extra_body"]["num_inference_steps"] == 8
        serve = case["server_params"]["serve_args"]
        assert serve == {
            "backend": "sglang",
            "num-gpus": 4,
            "vae-tiling": True,
            "text-encoder-cpu-offload": True,
            "warmup-mode": "off",
        }
        assert mark["num_cards"] == 4
    elif name == "hunyuan-dit":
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
            serve["sp-degree"],
            serve["ulysses-degree"],
            serve["ring-degree"],
            serve["cfg-parallel-size"],
            serve["vae-tiling"],
        ) == (4, 1, 4, 4, 1, 1, True)
        for rejected in ("stages", "vae-use-tiling", "vae-patch-parallel-size", "quantization"):
            assert rejected not in serve
        assert mark["num_cards"] == 4


@pytest.mark.parametrize("name", sorted(GPU_ADAPTERS))
def test_h100_adapter_keeps_cuda_mark(name):
    case = resolve(GPU_ADAPTERS[name])
    params = case["benchmark_params"][0]
    mark = case["mark"][0]["hardware_marks"]
    assert mark["res"] == {"cuda": "H100"}
    serve_args = case["server_params"].get("serve_args", {})
    if name.startswith("hunyuan"):
        assert serve_args["quantization"] == "fp8"
        adapter = json.loads((resolver.ROOT / GPU_ADAPTERS[name]).read_text(encoding="utf-8"))
        shared = yaml.safe_load(
            (resolver.ROOT / adapter["server_params"]["serve_args"]["config"]).read_text(encoding="utf-8")
        )
        assert "quantization" not in shared["serve_args"]
        source = adapter["source"]
        source_case = next(
            entry
            for entry in json.loads((resolver.ROOT / source["file"]).read_text(encoding="utf-8"))
            if entry["test_name"] == source["test_name"]
        )
        workload = next(entry for entry in source_case["benchmark_params"] if entry["name"] == source["benchmark_name"])
        # Dataset seed and warmups must follow CUDA, including runner defaults when omitted.
        for field in ("seed", "num_warmups", "num_prompts", "max_concurrency"):
            assert params.get(field) == workload.get(field)
    else:
        assert "quantization" not in serve_args
    if name == "qwen3-omni":
        by_name = {item["name"]: item for item in case["benchmark_params"]}
        assert list(by_name) == ["async-prefix-seed-tts-c1", "async-prefix-seed-tts-c64"]
        assert (
            by_name["async-prefix-seed-tts-c1"]["num_prompts"],
            by_name["async-prefix-seed-tts-c1"]["max_concurrency"],
        ) == (
            [32],
            [1],
        )
        assert (
            by_name["async-prefix-seed-tts-c64"]["num_prompts"],
            by_name["async-prefix-seed-tts-c64"]["max_concurrency"],
        ) == (
            [1088],
            [64],
        )
        assert all(item["dataset_name"] == "seed-tts" for item in by_name.values())
        assert all(item["omni_isolate_prefix_cache"] is True for item in by_name.values())
        assert all(item["benchmark_env"]["SEED_TTS_WER_EVAL"] == "0" for item in by_name.values())
        assert all(item["benchmark_env"].get("SEED_TTS_SIM_EVAL", "0") == "0" for item in by_name.values())
        assert mark["num_cards"] == 2
        deploy_path = resolver.ROOT / case["server_params"]["serve_args"]["config"]
        deploy = yaml.safe_load(deploy_path.read_text(encoding="utf-8"))
        assert deploy_path.name == "sgl_qwen3_omni.yaml"
        assert deploy["config_cls"] == "Qwen3OmniSpeechPipelineConfig"
        assert "processes" not in deploy
        assert [deploy["stages"][stage]["gpu"] for stage in ("thinker", "talker_ar", "code2wav")] == [0, 1, 0]
        assert deploy["stages"]["code2wav"]["gpu_memory_fraction"] == 0.02
        assert deploy["stages"]["code2wav"]["factory"] == {
            "initial_codec_chunk_frames": 0,
            "stream_chunk_size": 10,
            "left_context_size": 25,
        }
        assert deploy["stages"]["talker_ar"]["factory"] == {
            "codec_coalesce_first_frames": 0,
            "codec_coalesce_early_frames": 10,
            "codec_coalesce_frames": 10,
        }
        assert deploy["stages"]["audio_encoder"]["gpu"] == 0
        assert deploy["stages"]["thinker"]["engine"]["disable_radix_cache"] is True
        assert deploy["stages"]["talker_ar"]["engine"]["disable_radix_cache"] is True
        assert all(item["backend"] == "openai-chat-omni" for item in by_name.values())
        assert all(item["endpoint"] == "/v1/chat/completions" for item in by_name.values())
    elif name == "qwen3-omni-duplex":
        assert (params["name"], params["dataset_name"], params["max_concurrency"], params["num_prompts"]) == (
            "c1_response_stats",
            "omni-duplex-eval",
            [1],
            [16],
        )
        assert params["required_duplex_metrics"] == [
            "real_time_factor",
            "duplex_client_rtf",
            "duplex_client_ttfp_ms",
            "duplex_client_ttft_ms",
        ]
        assert params["duplex_eval_protocol"] == "sglang-session"
        assert mark["num_cards"] == 3
        assert case["server_params"]["serve_args"]["enable-realtime"] is True
        assert case["server_params"]["serve_args"]["config"].endswith("sgl_qwen3_omni_session_h100.yaml")
        deploy = yaml.safe_load(
            (resolver.ROOT / "tests/dfx/perf/deploy/sgl_qwen3_omni_session_h100.yaml").read_text(encoding="utf-8")
        )
        assert [deploy["stages"][stage]["gpu"] for stage in ("thinker", "talker_ar", "code2wav")] == [0, 1, 1]
        assert "processes" not in deploy
    elif name == "qwen3-tts":
        assert (params["dataset_name"], params["max_concurrency"], params["num_prompts"]) == ("seed-tts", [64], [128])
        assert mark["num_cards"] == 2
    elif name == "hunyuan-ar-dit":
        assert (params["dataset_name"], params["max_concurrency"]) == ("custom_image", [1, 16])
        assert case["server_params"]["serve_args"]["num-gpus"] == 4
        assert case["server_params"]["serve_args"]["quantization"] == "fp8"
        assert mark["num_cards"] == 4
    else:
        assert (params["dataset_name"], params["max_concurrency"], params["extra_body"]["num_inference_steps"]) == (
            "random",
            [1, 4],
            8,
        )
        assert case["server_params"]["serve_args"]["ulysses-degree"] == 4
        assert mark["num_cards"] == 4


@pytest.mark.parametrize("platform", ["h100", "npu"])
def test_qwen_paired_c1_uses_session_rtf_without_changing_c8(platform):
    adapter_path = Path(f"tests/dfx/perf/adapters/qwen3_omni_duplex_eval_c1_{platform}.json")
    adapter = json.loads((resolver.ROOT / adapter_path).read_text())
    sources = json.loads((resolver.ROOT / adapter["source"]["file"]).read_text())
    source = next(case for case in sources if case["test_name"] == adapter["source"]["test_name"])
    cases = {case["name"]: case for case in source["benchmark_params"]}
    assert "real_time_factor" in cases["c1_response_stats"]["required_duplex_metrics"]
    assert "real_time_factor" not in cases["c8_accuracy_response_stats"]["required_duplex_metrics"]
    case = resolve(adapter_path)
    assert case["benchmark_params"][0]["max_concurrency"] == [1]
    config = yaml.safe_load((resolver.ROOT / case["server_params"]["serve_args"]["config"]).read_text())
    assert config["config_cls"] == "Qwen3OmniSessionPipelineConfig"
    assert config["max_utterance_frames"] == 8
    assert config["max_output_lead_ms"] == 1000000
    if platform == "npu":
        assert config["stages"]["thinker"]["gpu"] == [0, 1]
        assert config["stages"]["talker_ar"]["gpu"] == config["stages"]["code2wav"]["gpu"] == 2


def test_duplex_realtime_flag_is_bare():
    from tests.dfx.perf.scripts.sglang_omni_server import _serve_args

    case = resolve(Path("tests/dfx/perf/adapters/minicpmo_duplex_eval_c1_h100.json"))
    assert case["benchmark_params"][0]["required_duplex_metrics"] == [
        "unit_lag_s",
        "duplex_client_ttfp_ms",
        "duplex_client_ttft_ms",
    ]
    assert case["benchmark_params"][0]["duplex_eval_protocol"] == "sglang-session"
    rendered = _serve_args(case["server_params"]["serve_args"])
    assert case["server_params"]["serve_args"]["enable-realtime"] is True
    assert "--enable-realtime" in rendered
    assert "true" not in rendered


def test_formal_minicpm_stays_distinct_from_the_smoke():
    smoke = (resolver.ROOT / "tests/dfx/perf/scripts/run_sglang_npu_smoke.py").read_text(encoding="utf-8")
    assert f'ADAPTER = Path("{SMOKE_ADAPTER}")' in smoke
    assert SMOKE_DEPLOY in smoke
    formal = resolve(ADAPTERS["minicpm"])
    params = next(item for item in formal["benchmark_params"] if item["name"] == "seed-tts-c64")
    assert formal["server_params"]["model"] == "openbmb/MiniCPM-o-4_5"
    target = params["result_metadata"]["comparison_config"]["target_deploy"]["path"]
    assert target.endswith("sgl_minicpmo_seed_tts_npu_c64.yaml")
    assert params["max_concurrency"] == [64]


def test_card_count_override_and_source_drift_fail(tmp_path):
    adapter_path = ADAPTERS["qwen3-tts"]
    adapter = json.loads((resolver.ROOT / adapter_path).read_text(encoding="utf-8"))
    files = [adapter_path, Path(adapter["source"]["file"]), Path(adapter["server_params"]["serve_args"]["config"])]
    for path in files:
        destination = tmp_path / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resolver.ROOT / path, destination)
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
