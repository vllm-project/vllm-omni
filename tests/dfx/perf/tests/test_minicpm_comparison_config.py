# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared MiniCPM C64 workload and inherited CUDA deploy evidence."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from tests.dfx.perf.scripts import resolve_comparison_config as resolver

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
ADAPTER = Path("tests/dfx/perf/adapters/minicpmo_seed_tts_h100.json")
BASE = Path("vllm_omni/deploy/minicpmo_4_5.yaml")
SOURCE = Path("tests/dfx/perf/tests/test_minicpmo_4_5.json")


@pytest.fixture
def recipe(tmp_path):
    adapter = json.loads((resolver.ROOT / ADAPTER).read_text())
    for path in (ADAPTER, BASE, SOURCE, Path(adapter["server_params"]["serve_args"]["config"])):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resolver.ROOT / path, tmp_path / path)
    return tmp_path


def workload(recipe):
    benches = resolver.resolve_comparison_config(ADAPTER, repo_root=recipe)[0]["benchmark_params"]
    return next(item for item in benches if item["name"] == "seed-tts-c64")


def test_seed_tts_workload_and_cli_evidence(recipe, monkeypatch):
    output_dir = recipe / "snapshot"
    monkeypatch.setattr(resolver, "ROOT", recipe)
    monkeypatch.setattr(sys, "argv", ["resolve", "--adapter", str(ADAPTER), "--output-dir", str(output_dir)])
    resolver.main()
    result = json.loads((output_dir / "resolved.json").read_text())[0]
    params = next(item for item in result["benchmark_params"] if item["name"] == "seed-tts-c64")
    assert [item["name"] for item in result["benchmark_params"]] == ["seed-tts-c1", "seed-tts-c64"]
    assert (params["name"], params["num_prompts"], params["max_concurrency"], params["num_warmups"]) == (
        "seed-tts-c64",
        [1088],
        [64],
        0,
    )
    assert params["max_seed_tts_mean_wer"] is None and params["min_seed_tts_mean_sim"] is None
    assert params["seed_tts_wer_eval"] is False
    assert params["extra_body"]["talker_max_new_tokens"] == 3968
    assert "SEED_TTS_SIM_EVAL" not in params.get("benchmark_env", {})
    assert "SEED_TTS_WER_EVAL" not in params.get("benchmark_env", {})
    assert result["mark"][0]["hardware_marks"] == {"res": {"cuda": "H100"}, "num_cards": 1}
    assert "baseline" not in params
    raw = (recipe / BASE).read_bytes()
    assert (output_dir / "source-deploy.yaml").read_bytes() == raw
    assert params["result_metadata"]["comparison_config"]["source_deploy"] == {
        "path": str(BASE),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    assert params["result_metadata"]["comparison_config"]["source_deploy_bases"] == []


def test_source_prompt_count_and_base_sampling_propagate(recipe):
    before = workload(recipe)
    path = recipe / SOURCE
    cases = json.loads(path.read_text())
    case = next(case for case in cases if case["test_name"] == "test_minicpmo_4_5_cuda_async_seed_tts")
    params = next(p for p in case["benchmark_params"] if p["name"] == "seed-tts-c64")
    params["num_prompts"] = [512]
    path.write_text(json.dumps(cases))
    base_path = recipe / BASE
    base = yaml.safe_load(base_path.read_bytes())
    base["stages"][1]["default_sampling_params"]["temperature"] = 0.7
    # A partial CUDA sampling override must retain the inherited seed.
    base["platforms"]["cuda"]["stages"][0]["default_sampling_params"] = {"top_p": 1.0}
    base_path.write_text(yaml.safe_dump(base))
    after = workload(recipe)
    assert after["num_prompts"] == [512]
    assert after["extra_body"]["talker_temperature"] == 0.7
    assert (
        before["result_metadata"]["comparison_config"]["source_deploy"]
        != after["result_metadata"]["comparison_config"]["source_deploy"]
    )


def test_unreviewed_source_stage_placement_is_rejected(recipe):
    path = BASE
    file = recipe / path
    deploy = yaml.safe_load(file.read_bytes())
    deploy["platforms"]["cuda"]["stages"][-1]["devices"] = "1"
    file.write_text(yaml.safe_dump(deploy))
    with pytest.raises(ValueError, match="MiniCPM"):
        workload(recipe)


@pytest.mark.parametrize("change", ["platform_capacity", "stage_index", "target_capacity"])
def test_stage_capacity_and_index_drift_require_review(recipe, change):
    if change == "target_capacity":
        adapter = json.loads((recipe / ADAPTER).read_text())
        path = recipe / adapter["server_params"]["serve_args"]["config"]
        deploy = yaml.safe_load(path.read_bytes())
        deploy["stages"]["talker"]["engine"]["max_running_requests"] = 4
    else:
        path = recipe / BASE
        deploy = yaml.safe_load(path.read_bytes())
        stages = deploy["platforms"]["cuda"]["stages"]
        if change == "platform_capacity":
            stages[1]["max_num_seqs"] = 4
        else:
            stages[0], stages[1] = stages[1], stages[0]
    path.write_text(yaml.safe_dump(deploy))
    with pytest.raises(ValueError, match="MiniCPM"):
        workload(recipe)


def test_h100_spec_variant_reuses_the_c64_workload_and_binds_the_drafts():
    adapter = ADAPTER.with_name("minicpmo_seed_tts_h100_spec.json")
    result = resolver.resolve_comparison_config(adapter)[0]
    case = result["benchmark_params"][0]
    original = next(
        item
        for item in resolver.resolve_comparison_config(ADAPTER)[0]["benchmark_params"]
        if item["name"] == "seed-tts-c64"
    )
    assert case["seed_tts_chat_ref_audio_field"] == "audio.ref_audio"
    assert {k: v for k, v in case.items() if k not in {"result_metadata", "seed_tts_chat_ref_audio_field"}} == {
        k: v for k, v in original.items() if k != "result_metadata"
    }
    assert result["mark"][0]["hardware_marks"] == {"res": {"cuda": "H100"}, "num_cards": 1}
    assert case["result_metadata"]["comparison_status"] == "candidate"
    target = resolver.ROOT / case["result_metadata"]["comparison_config"]["target_deploy"]["path"]
    stages = yaml.safe_load(target.read_bytes())["stages"]
    for name in ("thinker", "talker"):
        engine = stages[name]["engine"]
        assert engine["speculative_algorithm"] == "DSPARK"
        assert name in engine["speculative_draft_model_path"]
        assert len(engine["speculative_draft_model_revision"]) == 40
