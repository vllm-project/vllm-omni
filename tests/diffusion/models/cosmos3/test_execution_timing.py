# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json

import pytest

from vllm_omni.diffusion.models.cosmos3 import execution_timing as timing

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class Transformer:
    def forward(self):
        return 3


@timing.instrument_pipeline
class Pipeline:
    def __init__(self, fail=False):
        self.transformer = Transformer()
        self.fail = fail
        self.observed_timing = None

    def forward(self):
        self.observed_timing = timing._CURRENT.get()
        if self.fail:
            raise RuntimeError("inference failed")
        return self.transformer.forward()


@pytest.mark.parametrize("setting", [None, "0"])
def test_disabled_timing_does_not_construct_request_state(monkeypatch, tmp_path, setting):
    monkeypatch.delenv("COSMOS3_EXECUTION_TIMING", raising=False)
    if setting is not None:
        monkeypatch.setenv("COSMOS3_EXECUTION_TIMING", setting)
    path = tmp_path / "timeline.jsonl"
    monkeypatch.setenv("COSMOS3_WORKER_TIMELINE", str(path))
    monkeypatch.setenv("COSMOS3_TIMING_SYNC", "0")

    def unexpected_state(*args):
        pytest.fail("disabled diagnostic constructed WorkerTiming")

    monkeypatch.setattr(timing, "WorkerTiming", unexpected_state)
    pipeline = Pipeline()
    assert pipeline.forward() == 3
    assert pipeline.observed_timing is None
    assert timing._CURRENT.get() is None
    assert not path.exists()


@pytest.mark.parametrize("fail", [False, True])
def test_opt_in_timing_records_spans_and_restores_context(monkeypatch, tmp_path, fail):
    monkeypatch.setenv("COSMOS3_EXECUTION_TIMING", "1")
    monkeypatch.setenv("COSMOS3_TIMING_SYNC", "0")
    path = tmp_path / "timeline.jsonl"
    monkeypatch.setenv("COSMOS3_WORKER_TIMELINE", str(path))
    pipeline = Pipeline(fail=fail)
    if fail:
        with pytest.raises(RuntimeError, match="inference failed"):
            pipeline.forward()
    else:
        assert pipeline.forward() == 3
    assert pipeline.observed_timing is not None
    assert timing._CURRENT.get() is None
    row = json.loads(path.read_text())
    stages = [event["stage"] for event in row["events"]]
    assert "forward" in stages
    assert ("transformer" in stages) is not fail


@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_missing_boot_id_keeps_trace_without_clock_domain(monkeypatch, tmp_path, error):
    path = tmp_path / "timeline.jsonl"
    monkeypatch.setenv("COSMOS3_EXECUTION_TIMING", "1")
    monkeypatch.setenv("COSMOS3_TIMING_SYNC", "0")
    monkeypatch.setenv("COSMOS3_WORKER_TIMELINE", str(path))

    def unavailable(self):
        assert str(self) == "/proc/sys/kernel/random/boot_id"
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(timing.Path, "read_text", unavailable)
        assert Pipeline().forward() == 3
    assert json.loads(path.read_text())["clock_domain"] is None
    assert timing._CURRENT.get() is None


@pytest.mark.parametrize("fail", [False, True])
def test_trace_write_failure_preserves_result_or_original_error(monkeypatch, tmp_path, fail):
    monkeypatch.setenv("COSMOS3_EXECUTION_TIMING", "1")
    monkeypatch.setenv("COSMOS3_TIMING_SYNC", "0")

    monkeypatch.setenv("COSMOS3_WORKER_TIMELINE", str(tmp_path))
    monkeypatch.setenv("COSMOS3_WORKER_STARTUP_TIMELINE", str(tmp_path))
    pipeline = Pipeline(fail=fail)
    if fail:
        with pytest.raises(RuntimeError, match="inference failed"):
            pipeline.forward()
    else:
        assert pipeline.forward() == 3
    assert timing._CURRENT.get() is None


@pytest.mark.parametrize("fails", [False, True])
def test_startup_trace_records_worker_hostname(monkeypatch, tmp_path, fails):
    path = tmp_path / "startup.jsonl"
    monkeypatch.setenv("COSMOS3_WORKER_STARTUP_TIMELINE", str(path))
    monkeypatch.setattr(timing.socket, "gethostname", lambda: "worker-unit-02")

    @timing.timed_startup("initialize")
    def initialize():
        if fails:
            raise RuntimeError("startup failed")
        return 7

    if fails:
        with pytest.raises(RuntimeError, match="startup failed"):
            initialize()
    else:
        assert initialize() == 7
    row = json.loads(path.read_text())
    assert row["host"] == "worker-unit-02"
    assert row["outcome"] == ("RuntimeError" if fails else "complete")
