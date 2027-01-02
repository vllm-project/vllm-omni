# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check deployment projection and trace publication without a GPU or model."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.duplex_prefix import POLICY
from benchmarks.duplex_prefix.preflight import check_configs
from benchmarks.duplex_prefix.run import configs
from benchmarks.duplex_prefix.scheduler import MeasuredScheduler
from benchmarks.duplex_prefix.serve import PIPELINE, SCHEDULER, register_pipeline
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.engine import stage_init_utils

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(("ids", "util"), [(["0"], 0.95), (["3", "1"], 0.9)])
def test_effective_config(tmp_path, ids, util, monkeypatch):
    default = OMNI_PIPELINES["minicpmo_5_5_thinker_only"]
    monkeypatch.delitem(OMNI_PIPELINES, PIPELINE, raising=False)
    try:
        register_pipeline()
        configs(tmp_path, 8192, util, len(ids))
        policy = getattr(default.stages[0], "scheduler_prefix_policy", None)
        if policy is None:
            with pytest.raises(RuntimeError, match="#13173"):
                check_configs(tmp_path, ids)
        else:
            assert policy == POLICY and check_configs(tmp_path, ids) == util
        cfg = load_deploy_config(tmp_path / "on.yaml")
        pipe = StageConfigFactory._get_deploy_override_pipe_config(None, cfg)
        (stage,) = merge_pipeline_deploy(pipe, cfg)
        assert stage.scheduler_cls == SCHEDULER and stage.yaml_engine_args.get("scheduler_prefix_policy") == policy
        typed = VllmOmniConfig.from_pipeline_config(pipe, user_deploy_config=cfg)
        monkeypatch.setattr(stage_init_utils.current_omni_platform, "get_omni_ar_worker_cls", lambda: "test.Worker")
        args = stage_init_utils.build_engine_args_dict_from_omni_stage_config(typed.stage_by_id(0), "/local/model")
        assert args["scheduler_cls"] == SCHEDULER and args.get("scheduler_prefix_policy") == policy
        assert args["enable_prefix_caching"] is True and args["async_scheduling"] is False
        assert OMNI_PIPELINES["minicpmo_5_5_thinker_only"] is default
        assert default.stages[0].scheduler_cls != SCHEDULER
    finally:
        OMNI_PIPELINES.pop(PIPELINE, None)


@pytest.fixture
def dispatch(tmp_path, monkeypatch):
    scheduler = MeasuredScheduler.__new__(MeasuredScheduler)
    scheduler._folder = tmp_path
    scheduler.requests = {}
    scheduler._pending_trial = None
    scheduler._prefix_history = []
    scheduler.block_size = 16
    scheduler.cache_config = SimpleNamespace(enable_prefix_caching=True)
    scheduler.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(scheduler_prefix_policy=POLICY),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    module, name = POLICY.rsplit(".", 1)
    scheduler._prefix_policy = type(name, (), {"__module__": module})()
    scheduler.reset_prefix_cache = Mock(return_value=True)
    scheduler._static_context = Mock(
        return_value=SimpleNamespace(
            session_id="s1", epoch=0, before=[1], after=[2], length=32, audio_id="clip", digest=b"ctx"
        )
    )
    monkeypatch.setattr(OmniARScheduler, "add_request", lambda s, r: s.requests.update({r.request_id: r}))
    monkeypatch.setattr(OmniARScheduler, "update_from_output", lambda *args: "ok")
    req = SimpleNamespace(
        request_id="req",
        cache_salt=None,
        num_prompt_tokens=48,
        num_stale_output_tokens=0,
        is_finished=lambda: False,
        model_intermediate_buffer={"duplex": {"session_id": "s1", "seq": 1}},
    )
    item = SimpleNamespace(req_id="req", num_computed_tokens=0, model_intermediate_buffer=req.model_intermediate_buffer)
    step = SimpleNamespace(num_scheduled_tokens={"req": 16}, scheduled_new_reqs=[item])
    monkeypatch.setattr(OmniARScheduler, "schedule", lambda *args: step)
    (tmp_path / "trial.json").write_text(json.dumps(dict(id="0000-cold", session="s1", case="cold")))
    return scheduler, req, step, SimpleNamespace(req_ids=["req"])


def test_publish_after_last_reply(tmp_path, dispatch):
    scheduler, req, step, reply = dispatch
    scheduler.add_request(req)
    scheduler.reset_prefix_cache.assert_called_once_with()
    trace = tmp_path / "0000-cold.json"
    for _ in range(3):
        assert scheduler.schedule() is step
        step.scheduled_new_reqs = []
        assert not trace.exists() and not scheduler._prefix_history
        assert scheduler.update_from_output(step, reply) == "ok"
    data = json.loads(trace.read_text())
    assert data["computed"] == data["prompt"] == 48 and data["chunks"] == 3
    assert data["active"] and data["reset_ok"] and data["reused"] == data["proof"] == 0
    assert data["session"] == "s1" and data["audio_tokens"] == 30
    assert len(scheduler._prefix_history) == 1 and "_history" not in data and "start" not in data


@pytest.mark.parametrize("problem", ["stale", "missing", "error", "logits", "finished", "aborted"])
def test_failed_chunk_leaves_no_trace_or_history(tmp_path, dispatch, problem):
    scheduler, req, step, reply = dispatch
    scheduler.add_request(req)
    scheduler.update_from_output(scheduler.schedule(), reply)
    if problem == "stale":
        req.num_stale_output_tokens = 1
    if problem == "missing":
        reply.req_ids = []
    if problem == "error":
        reply.request_errors = {"req": "rejected"}
    if problem == "logits":
        reply.invalid_logits_req_ids = {"req"}
    if problem == "finished":
        req.is_finished = lambda: True
    if problem == "aborted":
        scheduler.requests.clear()
    scheduler.update_from_output(step, reply)
    assert scheduler._pending_trial is None and not scheduler._prefix_history
    assert not (tmp_path / "0000-cold.json").exists()


@pytest.mark.parametrize("reason", ["late", "other-session", "no-ticket"])
def test_unrelated_request_does_not_reset_cache(tmp_path, dispatch, reason):
    scheduler, req, _, _ = dispatch
    if reason == "late":
        req.model_intermediate_buffer["duplex"]["seq"] = 2
    if reason == "other-session":
        req.model_intermediate_buffer["duplex"]["session_id"] = "other"
    if reason == "no-ticket":
        (tmp_path / "trial.json").unlink()
    scheduler.add_request(req)
    assert scheduler.requests["req"] is req and scheduler._pending_trial is None
    scheduler.reset_prefix_cache.assert_not_called()


@pytest.mark.parametrize("invalid", ["missing", "session", "epoch", "digest", "blocks", "length"])
def test_unverified_hit_never_counts(dispatch, invalid):
    scheduler, req, step, _ = dispatch
    item = step.scheduled_new_reqs[0]
    item.num_computed_tokens = 32
    if invalid != "missing":
        item.local_duplex_hit = SimpleNamespace(
            session_id="other" if invalid == "session" else "s1",
            epoch=int(invalid == "epoch"),
            context_digest=b"wrong" if invalid == "digest" else b"ctx",
            block_size=16,
            num_tokens=48 if invalid == "length" else 32,
            matches=lambda item: invalid != "blocks",
        )
    scheduler.add_request(req)
    with pytest.raises(RuntimeError, match="prefix proof"):
        scheduler.schedule()


@pytest.mark.parametrize(
    "context", [None, SimpleNamespace(session_id="other"), SimpleNamespace(session_id="s1", audio_id=None)]
)
def test_bad_context_without_hit(dispatch, context):
    scheduler, req, _, _ = dispatch
    scheduler._static_context.return_value = context
    scheduler.add_request(req)
    with pytest.raises(RuntimeError, match="reference context"):
        scheduler.schedule()


def test_overlapping_first_prefill(dispatch):
    scheduler, req, _, _ = dispatch
    scheduler.add_request(req)
    other = SimpleNamespace(request_id="other", model_intermediate_buffer=req.model_intermediate_buffer)
    with pytest.raises(RuntimeError, match="Overlapping"):
        scheduler.add_request(other)
    assert scheduler._pending_trial[0] == "req"


def test_invalid_token_total_is_not_published(dispatch, tmp_path):
    scheduler, req, step, reply = dispatch
    scheduler.add_request(req)
    step.num_scheduled_tokens["req"] = req.num_prompt_tokens + 1
    with pytest.raises(RuntimeError, match="exceeded"):
        scheduler.update_from_output(scheduler.schedule(), reply)
    assert not scheduler._prefix_history and not (tmp_path / "0000-cold.json").exists()


@pytest.mark.parametrize("case", ["repeat", "salt"])
def test_warm_trace_requires_same_salt(dispatch, tmp_path, case):
    scheduler, req, step, reply = dispatch
    scheduler._prefix_history.append((None, (1, *("clip",) * 30, 2)))
    ticket = dict(id=f"0000-{case}", session="s1", case=case)
    (tmp_path / "trial.json").write_text(json.dumps(ticket))
    scheduler.add_request(req)
    item = step.scheduled_new_reqs[0]
    if case == "repeat":
        item.num_computed_tokens = 32
        item.local_duplex_hit = SimpleNamespace(
            session_id="s1", epoch=0, context_digest=b"ctx", block_size=16, num_tokens=32, matches=lambda i: i is item
        )
    else:
        assert req.cache_salt == "bench-salt-0000-salt"
        step.num_scheduled_tokens["req"] = 48
    scheduler.update_from_output(scheduler.schedule(), reply)
    row = json.loads((tmp_path / f"0000-{case}.json").read_text())
    assert row["proof"] == row["reused"] == row["common"] == (32 if case == "repeat" else 0)
    assert row["salt_injected"] == (case == "salt")
    assert row["reused"] + row["computed"] == row["prompt"] == 48
    assert row["chunks"] == 1 and row["prefill_ms"] >= 0
    scheduler.reset_prefix_cache.assert_not_called()
