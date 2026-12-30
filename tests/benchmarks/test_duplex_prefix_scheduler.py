# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the benchmark pipeline with the production cache managers on CPU."""

import json
from dataclasses import replace

import pytest

from benchmarks.duplex_prefix import PIPELINE, POLICY, SCHEDULER, register_pipeline
from benchmarks.duplex_prefix.preflight import check_configs
from benchmarks.duplex_prefix.run import configs
from benchmarks.duplex_prefix.scheduler import MeasuredScheduler
from tests.core.sched import test_minicpmo55_duplex_prefix as fixtures
from tests.core.sched.test_minicpmo55_duplex_prefix import (
    BLOCK,
    PROMPT,
    RequestStatus,
    _prefill_output,
    _request,
    _scheduler,
)
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.engine import stage_init_utils

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def measured(tmp_path, monkeypatch):
    monkeypatch.setenv("DUPLEX_BENCH_DIR", str(tmp_path))
    monkeypatch.setattr(fixtures, "OmniARScheduler", MeasuredScheduler)
    return tmp_path


@pytest.mark.parametrize(("ids", "util"), [(["0"], 0.95), (["3", "1"], 0.9)])
def test_effective_config(tmp_path, ids, util, monkeypatch):
    default = OMNI_PIPELINES["minicpmo_5_5_thinker_only"]
    monkeypatch.delitem(OMNI_PIPELINES, PIPELINE, raising=False)
    try:
        register_pipeline()
        configs(tmp_path, 8192, util, len(ids))
        assert check_configs(tmp_path, ids) == util
        cfg = load_deploy_config(tmp_path / "on.yaml")
        pipe = StageConfigFactory._get_deploy_override_pipe_config(None, cfg)
        (stage,) = merge_pipeline_deploy(pipe, cfg)
        assert stage.scheduler_cls == SCHEDULER and stage.yaml_engine_args["scheduler_prefix_policy"] == POLICY
        typed = VllmOmniConfig.from_pipeline_config(pipe, user_deploy_config=cfg)
        monkeypatch.setattr(stage_init_utils.current_omni_platform, "get_omni_ar_worker_cls", lambda: "test.Worker")
        args = stage_init_utils.build_engine_args_dict_from_omni_stage_config(typed.stage_by_id(0), "/local/model")
        assert args["scheduler_cls"] == SCHEDULER and args["scheduler_prefix_policy"] == POLICY
        assert args["enable_prefix_caching"] is True and args["async_scheduling"] is False
        assert OMNI_PIPELINES["minicpmo_5_5_thinker_only"] is default
        assert default.stages[0].scheduler_cls != SCHEDULER
    finally:
        OMNI_PIPELINES.pop(PIPELINE, None)


def ticket(dest, name, case="repeat"):
    (dest / "trial.json").write_text(json.dumps(dict(id=name, case=case, session="session-" + name)))


def complete(s, name):
    s.max_num_scheduled_tokens = BLOCK
    for _ in range(PROMPT // BLOCK):
        step = s.schedule()
        assert step.num_scheduled_tokens == {name: BLOCK}
        s.update_from_output(step, _prefill_output(name))
        if s._pending_trial is None:
            break
    s.finish_requests([name], RequestStatus.FINISHED_ABORTED)


@pytest.mark.parametrize("enabled", [True, False])
def test_measured_hits(measured, enabled):
    s = _scheduler(enabled=enabled, model_arch="Alias")
    assert isinstance(s, MeasuredScheduler)
    for name, alter, want in [
        ("cold", {}, 0),
        ("repeat", {}, 64),
        ("reference", {"ref": 1}, 0),
        ("schema", {"tool": 4}, 32),
        ("salt", {}, 0),
        ("reset", {}, 0),
    ]:
        ticket(measured, name, name)
        s.add_request(_request(name, **alter))
        complete(s, name)
        row = json.loads((measured / f"{name}.json").read_text())
        assert row["reused"] == row["proof"] == (want if enabled else 0)
        assert row["computed"] + row["reused"] == PROMPT
        assert row["common"] >= row["reused"] and row["static"] == 64
        assert row["active"] == row["enabled"] == enabled and row["prefill_ms"] >= 0
        assert row["policy"] == (POLICY if enabled else None)
        if enabled and name in ("cold", "reset"):
            assert row["reset_ok"] is True


@pytest.mark.parametrize("primed", [True, False])
def test_rejected_reply_is_not_a_successful_sample(measured, primed):
    s = _scheduler()
    s.max_num_scheduled_tokens = BLOCK
    if primed:
        ticket(measured, "prime", "cold")
        s.add_request(_request("prime", tool=4))
        complete(s, "prime")
    ticket(measured, "failed")
    s.add_request(_request("failed"))
    step = s.schedule()
    assert step.scheduled_new_reqs[0].num_computed_tokens == (32 if primed else 0)
    s.update_from_output(step, _prefill_output("failed", {"failed": "rejected"}))
    assert not (measured / "failed.json").exists() and s._pending_trial is None
    ticket(measured, "retry")
    s.add_request(_request("retry"))
    complete(s, "retry")
    row = json.loads((measured / "retry.json").read_text())
    assert row["reused"] == (32 if primed else 0)


@pytest.mark.parametrize("change", ["session_id", "epoch", "context_digest", "recurrent_blocks", "missing"])
def test_stale_proof(measured, monkeypatch, change):
    s = _scheduler()
    ticket(measured, "prime", "cold")
    s.add_request(_request("prime"))
    complete(s, "prime")
    ticket(measured, "repeat")
    s.add_request(_request("repeat"))
    measure = s._measure

    def alter(output):
        item = output.scheduled_new_reqs[0]
        assert item.local_duplex_hit is not None
        value = (-1,) if change == "recurrent_blocks" else -1
        item.local_duplex_hit = None if change == "missing" else replace(item.local_duplex_hit, **{change: value})
        measure(output)

    monkeypatch.setattr(s, "_measure", alter)
    with pytest.raises(RuntimeError, match="prefix proof"):
        s.schedule()
