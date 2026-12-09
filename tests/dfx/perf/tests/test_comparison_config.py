# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for shared workloads and explicit backend adaptations."""

import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from tests.dfx.perf.scripts import resolve_comparison_config as resolver

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
ADAPTER = Path("tests/dfx/perf/adapters/qwen3_omni_seed_tts_replica2.json")


@pytest.fixture
def recipe(tmp_path):
    adapter = json.loads((resolver.ROOT / ADAPTER).read_text())
    files = [
        ADAPTER,
        Path(adapter["source"]["file"]),
        Path(adapter["source_deploy"]["file"]),
        Path(adapter["server_params"]["serve_args"]["config"]),
    ]
    for path in files:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resolver.ROOT / path, tmp_path / path)
    return tmp_path, adapter


def source_case(root, adapter):
    path = root / adapter["source"]["file"]
    configs = json.loads(path.read_text())
    case = next(case for case in configs if case["test_name"] == adapter["source"]["test_name"])
    params = next(
        params for params in case["benchmark_params"] if params["name"] == adapter["source"]["benchmark_name"]
    )
    return path, configs, case, params


def resolve(recipe):
    root, _ = recipe
    return resolver.resolve_comparison_config(ADAPTER, repo_root=root)[0]


def test_shared_workload_updates_propagate_without_editing_adapter(recipe):
    root, adapter = recipe
    path, configs, _, params = source_case(root, adapter)
    before_adapter = (root / ADAPTER).read_bytes()
    params.update(
        num_prompts=[7], max_concurrency=[3], num_warmups=2, seed_tts_system_prompt="Read this exact text.", seed=11
    )
    params["dataset_source"]["revision"] = "a" * 40
    params["extra_body"]["modalities"] = ["audio"]
    params["baseline_confirmation"] = {"attempts": 3}
    path.write_text(json.dumps(configs))
    source_bytes = path.read_bytes()
    result = resolve(recipe)
    workload = result["benchmark_params"][0]
    for field in ("num_prompts", "max_concurrency", "num_warmups", "seed_tts_system_prompt", "seed", "dataset_source"):
        assert workload[field] == params[field]
    assert workload["result_validation"]["accuracy"] is False
    assert workload["result_validation"]["require_audio"] is True
    assert "accuracy_baseline" not in workload["result_validation"]
    assert workload["seed_tts_wer_eval"] is False
    assert workload["benchmark_env"]["SEED_TTS_WER_EVAL"] == "0"
    assert "SEED_TTS_SIM_EVAL" not in workload["benchmark_env"]
    assert "baseline" not in workload and "baseline_confirmation" not in workload
    assert workload["result_metadata"]["comparison_status"] == "candidate"
    assert "model_runner" not in workload["result_metadata"]
    assert workload["extra_body"]["modalities"] == workload["result_metadata"]["modalities"] == ["audio"]
    assert result["mark"][0]["hardware_marks"]["res"] == {"cuda": "H100"}
    assert result["server_params"]["model"] == adapter["source"]["model"]
    assert path.read_bytes() == source_bytes
    assert (root / ADAPTER).read_bytes() == before_adapter


@pytest.mark.parametrize("mutation", ["missing", "duplicate_case", "duplicate_workload", "disabled"])
def test_selector_must_be_unique_and_enabled(recipe, mutation):
    root, adapter = recipe
    path, configs, case, params = source_case(root, adapter)
    if mutation == "missing":
        params["name"] = "renamed"
    elif mutation == "duplicate_case":
        configs.append(copy.deepcopy(case))
    elif mutation == "duplicate_workload":
        case["benchmark_params"].append(copy.deepcopy(params))
    else:
        params["enabled"] = False
    path.write_text(json.dumps(configs))
    with pytest.raises(ValueError, match="Expected one|disabled"):
        resolve(recipe)


@pytest.mark.parametrize(
    "field",
    [
        "audio",
        "seed",
        "talker_top_p",
        "voice",
        "speaker",
        "stage_sampling_params",
        "tts_local_seed",
        "ref_audio",
        "ref_text",
    ],
)
def test_source_request_semantics_cannot_be_silently_overridden(recipe, field):
    root, adapter = recipe
    path, configs, _, params = source_case(root, adapter)
    params["extra_body"][field] = "new-source-value"
    path.write_text(json.dumps(configs))
    with pytest.raises(ValueError, match="Source (now supplies|supplies)"):
        resolve(recipe)


@pytest.mark.parametrize(
    "field", ["model", "endpoint", "hardware", "cache_override", "stage_update", "duplicate_deploy"]
)
def test_source_contract_changes_require_review(recipe, field):
    root, adapter = recipe
    path, configs, case, params = source_case(root, adapter)
    if field == "model":
        case["server_params"]["model"] = "different/model"
    elif field == "endpoint":
        params["endpoint"] = "/v1/audio/speech"
    elif field == "hardware":
        case["mark"][0]["hardware_marks"]["num_cards"] = 4
    elif field == "cache_override":
        params["omni_isolate_prefix_cache"] = False
    elif field == "stage_update":
        case["server_params"]["update"]["stages"]["1"]["default_sampling_params"] = {"temperature": 0.3}
    else:
        case["server_params"]["extra_cli_args"].extend(["--deploy-config", "another-deploy.yaml"])
    path.write_text(json.dumps(configs))
    with pytest.raises(ValueError, match="review|reviewed"):
        resolve(recipe)


def test_sampling_comes_from_effective_cuda_stage1_not_stage2(recipe):
    root, adapter = recipe
    path = root / adapter["source_deploy"]["file"]
    deploy = yaml.safe_load(path.read_text())
    deploy["stages"][1]["default_sampling_params"].update(seed=17, temperature=0.7, top_p=0.93)
    deploy["stages"][2]["default_sampling_params"]["top_p"] = 0.2
    deploy["platforms"]["cuda"]["stages"].append({"stage_id": 1, "default_sampling_params": {"temperature": 0.6}})
    path.write_text(yaml.safe_dump(deploy))
    extra = resolve(recipe)["benchmark_params"][0]["extra_body"]
    assert (extra["seed"], extra["talker_temperature"], extra["talker_top_p"]) == (17, 0.6, 0.93)
    assert "voice" not in extra["audio"]


def test_cuda_cache_override_has_runtime_precedence_over_source_update(recipe):
    root, adapter = recipe
    path = root / adapter["source_deploy"]["file"]
    deploy = yaml.safe_load(path.read_text())
    deploy["platforms"]["cuda"]["stages"][0]["enable_prefix_caching"] = False
    path.write_text(yaml.safe_dump(deploy))
    with pytest.raises(ValueError, match="Source deployment changed"):
        resolve(recipe)


@pytest.mark.parametrize("field", ["replicas", "cache", "placement", "chunk", "model"])
def test_target_changes_cannot_retain_stale_candidate_metadata(recipe, field):
    root, adapter = recipe
    path = root / adapter["server_params"]["serve_args"]["config"]
    deploy = yaml.safe_load(path.read_text())
    if field == "replicas":
        deploy["processes"]["code2wav"]["num_replicas"] = 3
    elif field == "cache":
        deploy["stages"]["thinker"]["engine"]["disable_radix_cache"] = False
    elif field == "placement":
        deploy["stages"]["talker_ar"]["gpu"] = 0
    elif field == "chunk":
        deploy["stages"]["code2wav"]["factory"]["stream_chunk_size"] = 12
    else:
        deploy["model_path"] = "different/model"
    path.write_text(yaml.safe_dump(deploy))
    with pytest.raises(ValueError, match="SGLang"):
        resolve(recipe)


def test_provenance_hashes_the_bytes_that_were_parsed(recipe, monkeypatch):
    root, adapter = recipe
    path, configs, _, params = source_case(root, adapter)
    original = path.read_bytes()
    params["num_prompts"] = [99]
    read_bytes = Path.read_bytes

    def change_after_read(self):
        raw = read_bytes(self)
        if self == path:
            self.write_text(json.dumps(configs))
        return raw

    monkeypatch.setattr(Path, "read_bytes", change_after_read)
    workload = resolve(recipe)["benchmark_params"][0]
    assert workload["num_prompts"] == [1088]
    assert workload["result_metadata"]["comparison_config"]["source"]["sha256"] == hashlib.sha256(original).hexdigest()


def test_cli_saves_exact_source_evidence_and_does_not_overwrite(recipe, monkeypatch):
    root, _ = recipe
    output = root / "rendered"
    monkeypatch.setattr(resolver, "ROOT", root)
    monkeypatch.setattr(sys, "argv", ["resolve", "--adapter", str(ADAPTER), "--output-dir", str(output)])
    resolver.main()
    configs = json.loads((output / "resolved.json").read_text())
    evidence = configs[0]["benchmark_params"][0]["result_metadata"]["comparison_config"]
    assert evidence["schema_version"] == 1
    frozen_deploy = Path(configs[0]["server_params"]["serve_args"]["config"])
    assert frozen_deploy == (output / "target-deploy.yaml").resolve()
    assert hashlib.sha256(frozen_deploy.read_bytes()).hexdigest() == evidence["target_deploy"]["sha256"]
    for key, filename in (
        ("source", "source.json"),
        ("adapter", "adapter.json"),
        ("source_deploy", "source-deploy.yaml"),
        ("target_deploy", "target-deploy.yaml"),
    ):
        assert hashlib.sha256((output / filename).read_bytes()).hexdigest() == evidence[key]["sha256"]
    with pytest.raises(FileExistsError):
        resolver.main()


def test_cli_rejects_source_change_between_resolution_and_snapshot(recipe, monkeypatch):
    root, adapter = recipe
    output = root / "rendered"
    resolve_original = resolver.resolve_comparison_config

    def resolve_then_mutate(*args, **kwargs):
        result = resolve_original(*args, **kwargs)
        (root / adapter["source"]["file"]).write_text("[]")
        return result

    monkeypatch.setattr(resolver, "resolve_comparison_config", resolve_then_mutate)
    monkeypatch.setattr(resolver, "ROOT", root)
    monkeypatch.setattr(sys, "argv", ["resolve", "--adapter", str(ADAPTER), "--output-dir", str(output)])
    with pytest.raises(ValueError, match="changed during materialization"):
        resolver.main()
    assert not (output / "resolved.json").exists()


def test_unnamed_workload_match_inherits_prompt_count(recipe):
    root, adapter = recipe
    path, configs, _, params = source_case(root, adapter)
    del params["name"]
    params["num_prompts"] = [17]
    del adapter["source"]["benchmark_name"]
    adapter["source"]["benchmark_match"] = {"dataset_name": params["dataset_name"], "max_concurrency": [64]}
    del adapter["benchmark_overrides"]["name"]
    path.write_text(json.dumps(configs))
    (root / ADAPTER).write_text(json.dumps(adapter))
    result = resolve(recipe)["benchmark_params"][0]
    assert result["num_prompts"] == [17]
    assert result["result_metadata"]["comparison_config"]["source"]["benchmark_match"] == {
        "dataset_name": "seed-tts",
        "max_concurrency": [64],
    }
    configs[0] = next(case for case in configs if case["test_name"] == adapter["source"]["test_name"])
    configs[0]["benchmark_params"].append(copy.deepcopy(params))
    path.write_text(json.dumps([configs[0]]))
    with pytest.raises(ValueError, match="Expected one benchmark_match"):
        resolve(recipe)


def test_benchmark_addition_records_provenance_and_rejects_source_collision(recipe):
    root, adapter = recipe
    path, configs, _, source = source_case(root, adapter)
    source.pop("benchmark_env", None)
    adapter["benchmark_overrides"].pop("benchmark_env", None)
    path.write_text(json.dumps(configs))
    adapter["benchmark_additions"] = {
        "benchmark_env": {"value": {"SEED_TTS_EVAL_DEVICE": "cuda:1"}, "reason": "Use the existing scorer allocation."}
    }
    (root / ADAPTER).write_text(json.dumps(adapter))
    params = resolve(recipe)["benchmark_params"][0]
    assert params["benchmark_env"] == {"SEED_TTS_EVAL_DEVICE": "cuda:1"}
    assert params["result_metadata"]["comparison_config"]["benchmark_additions"] == adapter["benchmark_additions"]
    path, configs, _, source = source_case(root, adapter)
    source["benchmark_env"] = {"SEED_TTS_EVAL_DEVICE": "cuda:2"}
    path.write_text(json.dumps(configs))
    with pytest.raises(ValueError, match="Source already supplies"):
        resolve(recipe)


@pytest.mark.parametrize(
    "adapter",
    [
        "tests/dfx/perf/adapters/qwen3_omni_seed_tts_h100.json",
        "tests/dfx/perf/adapters/qwen3_omni_seed_tts_npu.json",
        "tests/dfx/perf/adapters/qwen3_omni_seed_tts_replica2.json",
    ],
)
def test_qwen3_seed_tts_comparisons_request_client_audio_icl(adapter):
    cases = resolver.resolve_comparison_config(adapter)
    assert cases
    for case in cases:
        for params in case["benchmark_params"]:
            metrics = params["percentile-metrics"].split(",")
            assert "audio_icl" in metrics
            assert "icl" not in metrics


def test_h100_speech_file_keeps_official_sglang_defaults():
    for adapter in (
        "tests/dfx/perf/adapters/qwen3_omni_seed_tts_h100.json",
        "tests/dfx/perf/adapters/qwen3_omni_duplex_eval_c1_h100.json",
    ):
        resolver.resolve_comparison_config(adapter)
    deploy = yaml.safe_load((resolver.ROOT / "tests/dfx/perf/deploy/sgl_qwen3_omni.yaml").read_text())
    assert "engine" not in deploy["stages"]["thinker"]
    assert deploy["stages"]["talker_ar"]["engine"] == {"max_running_requests": 64}
    assert "factory" not in deploy["stages"]["talker_ar"]
    assert "factory" not in deploy["stages"]["code2wav"]
    windows = {"codec_windows": [4, 25, 25]}
    resolver._audit_qwen_sglang_cache_and_codec(deploy["stages"], windows, layout="h100-one-replica")
    disabled = copy.deepcopy(deploy["stages"])
    disabled["thinker"]["engine"] = {"disable_radix_cache": True}
    with pytest.raises(ValueError, match="cache policy"):
        resolver._audit_qwen_sglang_cache_and_codec(disabled, windows, layout="h100-one-replica")
    aligned = copy.deepcopy(deploy["stages"])
    aligned["talker_ar"]["factory"] = {
        "codec_coalesce_first_frames": 4,
        "codec_coalesce_early_frames": 0,
        "codec_coalesce_frames": 25,
    }
    aligned["code2wav"]["factory"] = {
        "initial_codec_chunk_frames": 4,
        "stream_chunk_size": 25,
        "left_context_size": 25,
    }
    with pytest.raises(ValueError, match="official speech defaults"):
        resolver._audit_qwen_sglang_cache_and_codec(aligned, windows, layout="h100-one-replica")
    metadata = json.loads((resolver.ROOT / "tests/dfx/perf/adapters/qwen3_omni_seed_tts_h100.json").read_text())
    assert metadata["result_metadata"]["thinker_prefix_caching"] is True
    assert any("ordinary speech defaults" in gap for gap in metadata["result_metadata"]["comparison_gaps"])


def test_deploy_chain_tracks_parent_bytes_and_rejects_cycle(tmp_path):
    leaf, base = tmp_path / "turn.yaml", tmp_path / "base.yaml"
    leaf.write_text("base_config: base.yaml\nsession_mode: turn\n")
    base.write_text("pipeline: minicpmo_4_5\n")
    documents, evidence = resolver._deploy_chain(leaf, tmp_path)
    assert documents == [{"base_config": "base.yaml", "session_mode": "turn"}, {"pipeline": "minicpmo_4_5"}]
    assert evidence[1] == {"path": "base.yaml", "sha256": hashlib.sha256(base.read_bytes()).hexdigest()}
    base.write_text("base_config: turn.yaml\n")
    with pytest.raises(ValueError, match="Cyclic"):
        resolver._deploy_chain(leaf, tmp_path)
