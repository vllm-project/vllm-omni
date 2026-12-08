# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""LingBot-World SGLang comparison keeps the vLLM-Omni USP4 workload and record shape."""

import copy
import json
from pathlib import Path

import pytest
import yaml

from tests.dfx.conftest import build_result_record_fields, resolve_pytest_marks
from tests.dfx.perf.scripts.resolve_comparison_config import resolve_comparison_config
from tests.dfx.perf.scripts.sglang_omni_server import sglang_server_entries

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "tests/dfx/perf/tests/test_lingbot_world_realtime.json"
ADAPTER = ROOT / "tests/dfx/perf/adapters/lingbot_world_realtime_h100_usp4.json"
DEPLOY = ROOT / "tests/dfx/perf/deploy/sgl_lingbot_world_h100_usp4.yaml"
PIPELINE = ROOT / ".buildkite/cuda/test-sglang-omni.yml"
SOURCE_TEST = "test_lingbot_world_realtime_cuda_usp4"
STEP_KEY = "perf-sglang-lingbot-world-realtime-h100-4"


def _source_case() -> dict:
    (case,) = [case for case in json.loads(SOURCE.read_text()) if case["test_name"] == SOURCE_TEST]
    return case


def _resolved() -> dict:
    (case,) = resolve_comparison_config(ADAPTER, repo_root=ROOT)
    return case


def test_resolved_case_runs_the_source_workload_on_four_h100s():
    source = _source_case()
    (source_params,) = source["benchmark_params"]
    case = _resolved()
    (params,) = case["benchmark_params"]
    assert case["server_type"] == "sglang-diffusion"
    assert case["server_params"]["model"] == source["server_params"]["model"]
    assert case["mark"][0]["hardware_marks"] == {"res": {"cuda": "H100"}, "num_cards": 4}
    marks = {mark.name for mark in resolve_pytest_marks(case["mark"])}
    assert {"full_model", "diffusion"} <= marks
    # Every workload field is inherited unchanged; only provenance and protocol differ.
    changed = {"metadata", "result_record", "result_metadata"}
    added = {"realtime_video_protocol", "realtime_video_sglang_init"}
    assert set(params) == (set(source_params) - {"baseline"}) | added | {"result_metadata"}
    assert {k: v for k, v in params.items() if k not in changed | added} == {
        k: v for k, v in source_params.items() if k not in changed | {"baseline"}
    }
    assert (params["num_prompts"], params["max_concurrency"], params["num_warmups"]) == (3, 1, 1)
    assert (params["realtime_video_num_chunks"], params["realtime_video_warmup_num_chunks"]) == (40, 8)
    assert (params["realtime_video_width"], params["realtime_video_height"]) == (832, 480)
    assert params["realtime_video_seed"] == 42
    assert "baseline" not in params and "baseline_confirmation" not in params
    assert params["realtime_video_protocol"] == "sglang"
    assert params["realtime_video_sglang_init"] == {
        "num_inference_steps": 4,
        "guidance_scale": 1.0,
        "quality": "high",
        "realtime_causal_sink_size": 9,
        "realtime_causal_kv_cache_num_frames": 18,
    }
    evidence = params["result_metadata"]["comparison_config"]
    assert evidence["source"]["test_name"] == SOURCE_TEST
    assert evidence["source_deploy"]["path"] == "benchmarks/lingbot_world/configs/usp4_compiled.yaml"


def test_sglang_server_uses_the_pinned_revision_and_default_bf16_weights():
    source = _source_case()
    case = _resolved()
    serve = case["server_params"]["serve_args"]
    assert serve == yaml.safe_load(DEPLOY.read_text())["serve_args"]
    assert serve["revision"] == source["server_params"]["serve_args"]["revision"]
    assert (serve["num-gpus"], serve["ulysses-degree"], serve["sp-degree"], serve["ring-degree"]) == (4, 4, 4, 1)
    assert serve["tp-size"] == 1
    assert serve["pipeline-class-name"] == "LingBotWorldCausalDMDPipeline"
    assert serve["vae-config.parallel-decode-mode"] == "spatial"
    text = json.dumps(serve)
    for lossy in ("quantization", "kv-cache-quant", "cache-dit", "teacache"):
        assert lossy not in text
    assert "env" not in case["server_params"]
    ((entry, test_name),) = sglang_server_entries([case])
    assert test_name == "test_sglang_lingbot_world_realtime_h100_usp4"
    args = entry["serve_args"]
    assert args[args.index("--revision") + 1] == serve["revision"]
    assert args[args.index("--vae-config.use-parallel-decode") + 1] == "true"
    assert args[args.index("--enable-torch-compile") + 1] == "false"


def test_record_fields_match_the_vllm_omni_record_shape():
    source = _source_case()
    case = _resolved()
    (params,) = case["benchmark_params"]
    vllm = build_result_record_fields(source, source["benchmark_params"][0])
    sglang = build_result_record_fields(case, params)
    assert sglang.pop("framework") == "sglang"
    assert vllm.pop("deploy_config") == "benchmarks/lingbot_world/configs/usp4_compiled.yaml"
    assert sglang == vllm
    assert sglang["dataset_name"] == "test_lingbot_world_realtime.json"
    assert (sglang["platform"], sglang["physical_model_cards"], sglang["usp"]) == ("cuda", 4, 4)
    # Declared values must agree with what the server and client actually run.
    assert sglang["num_inference_steps"] == params["realtime_video_sglang_init"]["num_inference_steps"]
    assert (
        sglang["lingbot_vae_spatial_sharding"] is case["server_params"]["serve_args"]["vae-config.use-parallel-decode"]
    )


def test_declared_record_fields_are_sglang_only_and_cannot_override_derived_fields():
    source = _source_case()
    params = copy.deepcopy(source["benchmark_params"][0])
    params["result_record"]["declared_fields"] = {"dtype": "bfloat16"}
    with pytest.raises(ValueError, match="only for SGLang"):
        build_result_record_fields(source, params)
    case = _resolved()
    (params,) = copy.deepcopy(case["benchmark_params"])
    params["result_record"]["declared_fields"]["usp"] = 8
    with pytest.raises(ValueError, match="cannot overwrite"):
        build_result_record_fields(case, params)


def test_resolved_params_parse_as_realtime_video_cli_arguments():
    from vllm_omni.benchmarks.realtime_video.serving import build_serve_args, get_realtime_video_samples

    (params,) = _resolved()["benchmark_params"]
    skip = {"name", "result_metadata", "result_record", "num_prompts", "max_concurrency", "num_warmups"}
    argv = ["--num-prompts", "3", "--max-concurrency", "1", "--num-warmups", "1"]
    for key, value in params.items():
        if key in skip:
            continue
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, dict):
            argv += [flag, json.dumps(value)]
        elif isinstance(value, list):
            argv += [flag, *map(str, value)]
        else:
            argv += [flag, str(value)]
    args = build_serve_args(argv)
    samples = get_realtime_video_samples(args)
    assert len(samples) == 3
    options, workload = samples[0].options, samples[0].workload
    assert options.protocol == "sglang" and options.sglang_init_extra["quality"] == "high"
    assert (workload.num_chunks, workload.num_frames, workload.flow_shift) == (40, 477, 5.0)


def test_buildkite_step_runs_on_four_h100s_without_baseline_assertions():
    steps = yaml.safe_load(PIPELINE.read_text())["steps"]
    (step,) = [step for step in steps if step.get("key") == STEP_KEY]
    assert step["mirror_hardwares"] == "h100_4"
    assert step["depends_on"] == "image-build-sglang-diffusion"
    commands = " ".join(step["commands"])
    assert "tests/dfx/perf/adapters/lingbot_world_realtime_h100_usp4.json" in commands
    assert "--assert-baseline" not in commands and "--require-baseline" not in commands
