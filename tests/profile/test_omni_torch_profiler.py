# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# tests/test_omni_torch_profiler.py
from __future__ import annotations

import gzip
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import pytest
from openpyxl import load_workbook

import vllm_omni.profiler.omni_torch_profiler as profiler_mod
from vllm_omni.profiler.omni_torch_profiler import OmniTorchProfilerWrapper

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# Captured before any fixture runs: the real base-class __init__, which the
# autouse patch_worker_profiler_init fixture replaces for the direct-call
# tests. Tests that drive the public start()/step() lifecycle restore it.
_REAL_WORKER_PROFILER_INIT = profiler_mod.WorkerProfiler.__init__


@pytest.fixture(autouse=True)
def patch_worker_profiler_init(monkeypatch):
    def fake_init(self, profiler_config):
        self.profiler_config = profiler_config

    monkeypatch.setattr(
        profiler_mod.WorkerProfiler,
        "__init__",
        fake_init,
    )


@dataclass
class DummyProfilerConfig:
    torch_profiler_dir: str
    torch_profiler_use_gzip: bool = False
    torch_profiler_record_shapes: bool = True
    torch_profiler_with_memory: bool = True
    torch_profiler_with_stack: bool = True
    torch_profiler_with_flops: bool = False
    torch_profiler_dump_cuda_time_total: bool = False
    wait_iterations: int = 0
    warmup_iterations: int = 0
    active_iterations: int = 5
    delay_iterations: int = 0
    max_iterations: int = 0


class FakeEvent:
    def __init__(
        self,
        *,
        name: str = "aten::mm",
        count: int = 1,
        input_shapes=None,
        stack=None,
        self_cpu_time_total: float = 10.0,
        cpu_time_total: float = 12.0,
        self_cuda_time_total: float = 20.0,
        cuda_time_total: float = 25.0,
        self_xpu_time_total: float = 0.0,
        xpu_time_total: float = 0.0,
        self_cpu_memory_usage: int = 128,
        cpu_memory_usage: int = 256,
        self_cuda_memory_usage: int = 1024,
        cuda_memory_usage: int = 2048,
        self_xpu_memory_usage: int = 0,
        xpu_memory_usage: int = 0,
        device_type: str = "CUDA",
        node_id: int = 0,
        overload_name: str = "",
        is_async: bool = False,
        is_legacy: bool = False,
    ):
        self.key = name
        self.name = name
        self.count = count
        self.input_shapes = input_shapes if input_shapes is not None else [[2, 2], [2, 2]]
        self.stack = stack if stack is not None else ["frame_a", "frame_b"]
        self.self_cpu_time_total = self_cpu_time_total
        self.cpu_time_total = cpu_time_total
        self.self_cuda_time_total = self_cuda_time_total
        self.cuda_time_total = cuda_time_total
        self.self_xpu_time_total = self_xpu_time_total
        self.xpu_time_total = xpu_time_total
        self.self_cpu_memory_usage = self_cpu_memory_usage
        self.cpu_memory_usage = cpu_memory_usage
        self.self_cuda_memory_usage = self_cuda_memory_usage
        self.cuda_memory_usage = cuda_memory_usage
        self.self_xpu_memory_usage = self_xpu_memory_usage
        self.xpu_memory_usage = xpu_memory_usage
        self.device_type = device_type
        self.node_id = node_id
        self.overload_name = overload_name
        self.is_async = is_async
        self.is_legacy = is_legacy


class FakeEventList(list):
    def table(self, sort_by=None, row_limit=-1):
        return f"fake_table(sort_by={sort_by}, row_limit={row_limit}, len={len(self)})"


class FakeTorchProfiler:
    def __init__(self, on_trace_ready=None):
        self.started = False
        self.stopped = False
        self.on_trace_ready = on_trace_ready
        self.exported_traces = []
        self.exported_stacks = []
        self.step_calls = 0

    def start(self):
        self.started = True

    def step(self):
        self.step_calls += 1

    def stop(self):
        self.stopped = True
        if self.on_trace_ready is not None:
            self.on_trace_ready(self)

    def export_chrome_trace(self, path):
        Path(path).write_text('{"traceEvents": []}')
        self.exported_traces.append(path)

    def export_stacks(self, path, metric):
        Path(path).write_text(f"metric={metric}\nstack_line_1\nstack_line_2\n")
        self.exported_stacks.append((path, metric))

    def key_averages(self, group_by_input_shape=False, group_by_stack_n=0):
        if group_by_input_shape:
            return FakeEventList(
                [
                    FakeEvent(
                        name="aten::bmm",
                        input_shapes=[[4, 8, 16], [4, 16, 32]],
                    )
                ]
            )
        if group_by_stack_n:
            return FakeEventList(
                [
                    FakeEvent(
                        name="aten::all_reduce",
                        stack=["python_a", "python_b", "python_c"],
                    )
                ]
            )
        return FakeEventList(
            [
                FakeEvent(name="aten::mm"),
                FakeEvent(name="nccl:all_reduce"),
            ]
        )


@pytest.fixture
def fake_config(tmp_path):
    return DummyProfilerConfig(torch_profiler_dir=str(tmp_path))


@pytest.fixture
def fake_profiler_factory(monkeypatch):
    created: dict[str, object] = {}

    @wraps(profiler_mod.torch.profiler.profile)
    def fake_profile(*args, **kwargs):
        profiler = FakeTorchProfiler(on_trace_ready=kwargs.get("on_trace_ready"))
        created["profiler"] = profiler
        created["args"] = args
        created["kwargs"] = kwargs
        return profiler

    monkeypatch.setattr(profiler_mod.torch.profiler, "profile", fake_profile)
    return created


@pytest.fixture
def wrapper(fake_config, fake_profiler_factory):
    return OmniTorchProfilerWrapper(
        profiler_config=fake_config,
        worker_name="worker0",
        local_rank=0,
        activities=["CPU", "CUDA"],
    )


def test_replicas_with_same_rank_and_start_second_keep_separate_traces(fake_config, fake_profiler_factory, monkeypatch):
    instant = profiler_mod.datetime.now()
    monkeypatch.setattr(profiler_mod, "datetime", SimpleNamespace(now=lambda: instant))
    paths = []
    for replica in range(2):
        worker = OmniTorchProfilerWrapper(fake_config, worker_name="stage2_rank0", local_rank=0, activities=["CPU"])
        worker.set_trace_filename("vocoder")
        path = Path(worker._artifact_path("trace", ".json"))
        path.write_text(str(replica))
        paths.append(path)
    assert paths[0].parent != paths[1].parent
    assert [path.read_text() for path in paths] == ["0", "1"]


def test_session_profiler_kwargs_override_and_reset_defaults(wrapper, fake_profiler_factory):
    wrapper._active = False
    overrides = {"record_shapes": False, "with_stack": False}
    wrapper.set_profiler_kwargs(overrides)
    assert fake_profiler_factory["kwargs"]["record_shapes"] is False
    assert fake_profiler_factory["kwargs"]["with_stack"] is False
    assert fake_profiler_factory["kwargs"]["on_trace_ready"] == wrapper._on_trace_ready
    assert overrides == {"record_shapes": False, "with_stack": False}

    wrapper.set_profiler_kwargs(None)
    assert fake_profiler_factory["kwargs"]["record_shapes"] is True
    assert fake_profiler_factory["kwargs"]["with_stack"] is True


def test_session_profiler_kwargs_do_not_replace_an_active_profiler(wrapper):
    wrapper._active = True
    original = wrapper.profiler
    wrapper.set_profiler_kwargs({"record_shapes": False})
    assert wrapper.profiler is original


@pytest.mark.parametrize("overrides", [[], "record_shapes"])
def test_session_profiler_kwargs_reject_non_mapping_without_changing_state(wrapper, overrides):
    wrapper._active = False
    original = wrapper.profiler
    with pytest.raises(TypeError, match="profiler_kwargs must be a mapping"):
        wrapper.set_profiler_kwargs(overrides)
    assert wrapper.profiler is original
    assert wrapper._profiler_kwargs == {}


def test_session_profiler_kwargs_reject_unknown_keyword_before_construction(wrapper, fake_profiler_factory):
    wrapper._active = False
    original = wrapper.profiler
    with pytest.raises(TypeError, match="Invalid profiler_kwargs.*record_shape"):
        wrapper.set_profiler_kwargs({"record_shape": True})
    assert wrapper.profiler is original
    assert fake_profiler_factory["profiler"] is original
    assert wrapper._profiler_kwargs == {}


def test_session_profiler_kwargs_reuse_unchanged_scalar_options_and_defaults(wrapper):
    wrapper._active = False
    original = wrapper.profiler
    wrapper.set_profiler_kwargs(None)
    assert wrapper.profiler is original

    wrapper.set_profiler_kwargs({"record_shapes": False})
    changed = wrapper.profiler
    assert changed is not original
    wrapper.set_profiler_kwargs({"record_shapes": False})
    assert wrapper.profiler is changed

    wrapper.set_profiler_kwargs(None)
    restored = wrapper.profiler
    assert restored is not changed
    wrapper.set_profiler_kwargs({})
    assert wrapper.profiler is restored


@pytest.mark.parametrize("acc_events", [False, True])
def test_session_profiler_kwargs_reused_cpu_profiler_keeps_sessions_separate(fake_config, monkeypatch, acc_events):
    traces = []

    def capture(_self, profiler):
        traces.append({event.key for event in profiler.key_averages()})

    monkeypatch.setattr(OmniTorchProfilerWrapper, "_on_trace_ready", capture)
    wrapper = OmniTorchProfilerWrapper(fake_config, "worker0", 0, activities=["CPU"])
    wrapper._active = False
    profilers = []
    for factory in (profiler_mod.torch.ones, profiler_mod.torch.zeros):
        wrapper.set_profiler_kwargs({"acc_events": True} if acc_events else None)
        profilers.append(wrapper.profiler)
        with wrapper.profiler:
            factory(2)
    assert "aten::ones" in traces[0] and "aten::zeros" not in traces[0]
    assert "aten::zeros" in traces[1] and "aten::ones" not in traces[1]
    assert (profilers[0] is profilers[1]) is not acc_events


def test_session_profiler_kwargs_preserve_callbacks_activities_and_mutable_options(wrapper, fake_profiler_factory):
    wrapper._active = False
    activities = [profiler_mod.torch.profiler.ProfilerActivity.CPU]

    def callback(_profiler):
        pass

    options = {"activities": activities, "on_trace_ready": callback, "acc_events": True}
    wrapper.set_profiler_kwargs(options)
    assert fake_profiler_factory["kwargs"]["activities"] is activities
    assert fake_profiler_factory["kwargs"]["on_trace_ready"] is callback
    assert fake_profiler_factory["kwargs"]["acc_events"] is True
    original = wrapper.profiler
    activities.append(profiler_mod.torch.profiler.ProfilerActivity.CUDA)
    wrapper.set_profiler_kwargs(options)
    assert wrapper.profiler is not original
    assert fake_profiler_factory["kwargs"]["activities"] == activities


def test_session_profiler_kwargs_restore_state_when_backend_construction_fails(wrapper, monkeypatch):
    wrapper._active = False
    wrapper.set_profiler_kwargs({"record_shapes": False})
    original = wrapper.profiler

    def fail(*_args):
        raise RuntimeError("profiler backend unavailable")

    monkeypatch.setattr(wrapper, "_create_profiler", fail)
    with pytest.raises(RuntimeError, match="profiler backend unavailable"):
        wrapper.set_profiler_kwargs({"record_shapes": True})
    assert wrapper.profiler is original
    assert wrapper._profiler_kwargs == {"record_shapes": False}


def test_session_profiler_kwargs_log_active_overrides_without_changing_state(wrapper, caplog):
    wrapper._active = True
    original = wrapper.profiler
    with caplog.at_level("WARNING"):
        wrapper.set_profiler_kwargs({"record_shapes": False})
    assert "Ignoring profiler_kwargs" in caplog.text
    assert wrapper.profiler is original
    assert wrapper._profiler_kwargs == {}


def test_set_trace_filename_creates_timestamped_session_dir(wrapper, monkeypatch, tmp_path):
    class FixedDatetime:
        @classmethod
        def now(cls):
            class _Now:
                def strftime(self, fmt):
                    return "20260403-034200"

            return _Now()

    monkeypatch.setattr(profiler_mod, "datetime", FixedDatetime)

    wrapper.set_trace_filename("stage_0_llm_1234567890")

    session_dir = Path(wrapper._session_dir)
    assert session_dir.exists()
    assert session_dir.parent == tmp_path
    assert session_dir.name == "20260403-034200_stage_0_llm_1234567890"


def test_set_trace_filename_with_full_path_creates_timestamped_leaf(wrapper, monkeypatch, tmp_path):
    class FixedDatetime:
        @classmethod
        def now(cls):
            class _Now:
                def strftime(self, fmt):
                    return "20260403-111111"

            return _Now()

    monkeypatch.setattr(profiler_mod, "datetime", FixedDatetime)

    target = tmp_path / "nested" / "stage_x"
    wrapper.set_trace_filename(str(target))

    session_dir = Path(wrapper._session_dir)
    assert session_dir.exists()
    assert session_dir.parent == target.parent
    assert session_dir.name == "20260403-111111_stage_x"


def test_on_trace_ready_exports_trace_json(wrapper):
    wrapper.set_trace_filename("case_trace")

    wrapper._on_trace_ready(wrapper.profiler)

    trace_path = Path(wrapper._trace_path)
    assert trace_path.exists()
    assert trace_path.name == "trace_rank0.json"
    assert trace_path.read_text() == '{"traceEvents": []}'


def test_on_trace_ready_exports_gzip_trace(fake_config, fake_profiler_factory, monkeypatch):
    fake_config.torch_profiler_use_gzip = True

    wrapper = OmniTorchProfilerWrapper(
        profiler_config=fake_config,
        worker_name="worker0",
        local_rank=0,
        activities=["CPU", "CUDA"],
    )
    wrapper.set_trace_filename("case_gzip")

    def fake_popen(cmd):
        assert cmd[:2] == ["gzip", "-f"]
        src = Path(cmd[2])
        gz_path = src.with_suffix(src.suffix + ".gz")
        gz_path.write_bytes(gzip.compress(src.read_bytes()))
        src.unlink()

        class DummyProc:
            pass

        return DummyProc()

    monkeypatch.setattr(profiler_mod.subprocess, "Popen", fake_popen)

    wrapper._on_trace_ready(wrapper.profiler)

    assert wrapper._trace_path.endswith(".json.gz")
    gz_path = Path(wrapper._trace_path)
    assert gz_path.exists()
    assert gzip.decompress(gz_path.read_bytes()) == b'{"traceEvents": []}'


def test_start_enables_memory_history(wrapper, monkeypatch):
    calls = []

    monkeypatch.setattr(profiler_mod.torch.cuda, "is_available", lambda: True)

    def fake_record_memory_history(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(
        profiler_mod.torch.cuda.memory,
        "_record_memory_history",
        fake_record_memory_history,
    )

    wrapper.set_trace_filename("case_memory_start")
    wrapper._start()

    assert wrapper.profiler.started is True
    assert wrapper._memory_history_enabled is True
    assert len(calls) == 1
    assert calls[0][1]["enabled"] == "all"
    assert calls[0][1]["context"] == "all"
    assert calls[0][1]["stacks"] == "python"
    assert calls[0][1]["max_entries"] == 100000
    assert calls[0][1]["clear_history"] is True


def test_start_skips_memory_history_when_memory_disabled(fake_config, fake_profiler_factory, monkeypatch):
    fake_config.torch_profiler_with_memory = False

    wrapper = OmniTorchProfilerWrapper(
        profiler_config=fake_config,
        worker_name="worker0",
        local_rank=0,
        activities=["CPU", "CUDA"],
    )

    called = {"n": 0}

    monkeypatch.setattr(profiler_mod.torch.cuda, "is_available", lambda: True)

    def fake_record_memory_history(*args, **kwargs):
        called["n"] += 1

    monkeypatch.setattr(
        profiler_mod.torch.cuda.memory,
        "_record_memory_history",
        fake_record_memory_history,
    )

    wrapper.set_trace_filename("case_skip_memory")
    wrapper._start()

    assert called["n"] == 0
    assert wrapper._memory_history_enabled is False


def test_try_dump_memory_snapshot_writes_pickle(wrapper, monkeypatch):
    wrapper.set_trace_filename("case_snapshot")
    wrapper._memory_history_enabled = True
    wrapper._memory_history_backend = "CUDA"
    wrapper._memory_history_module = profiler_mod.torch.cuda.memory

    disable_calls = []

    def fake_record_memory_history(*args, **kwargs):
        disable_calls.append((args, kwargs))

    def fake_dump_snapshot(path):
        Path(path).write_bytes(b"fake pickle bytes")

    monkeypatch.setattr(
        profiler_mod.torch.cuda.memory,
        "_record_memory_history",
        fake_record_memory_history,
    )
    monkeypatch.setattr(
        profiler_mod.torch.cuda.memory,
        "_dump_snapshot",
        fake_dump_snapshot,
    )

    wrapper._try_dump_memory_snapshot()

    snapshot = Path(wrapper._artifact_paths["memory_snapshot"])
    assert snapshot.exists()
    assert snapshot.name == "memory_snapshot_rank0.pickle"
    assert snapshot.read_bytes() == b"fake pickle bytes"
    assert wrapper._memory_history_enabled is False

    assert disable_calls[-1][1]["enabled"] is None


def test_stop_always_dumps_memory_snapshot_on_success_path(wrapper, monkeypatch):
    wrapper.set_trace_filename("case_stop")

    record_calls = []
    dump_calls = []

    monkeypatch.setattr(profiler_mod.torch.cuda, "is_available", lambda: True)

    def fake_record_memory_history(*args, **kwargs):
        record_calls.append((args, kwargs))

    def fake_dump_snapshot(path):
        dump_calls.append(path)
        Path(path).write_bytes(b"snapshot-bytes")

    monkeypatch.setattr(
        profiler_mod.torch.cuda.memory,
        "_record_memory_history",
        fake_record_memory_history,
    )
    monkeypatch.setattr(
        profiler_mod.torch.cuda.memory,
        "_dump_snapshot",
        fake_dump_snapshot,
    )

    wrapper._start()
    wrapper._stop()

    session_dir = Path(wrapper._session_dir)

    assert wrapper.profiler.started is True
    assert wrapper.profiler.stopped is True
    assert (session_dir / "memory_snapshot_rank0.pickle").exists()
    assert len(dump_calls) == 1
    assert record_calls[0][1]["enabled"] == "all"
    assert record_calls[-1][1]["enabled"] is None


def test_on_stop_hook_generates_stack_and_excel_artifacts(wrapper):
    wrapper.set_trace_filename("case_artifacts")
    wrapper._on_stop_hook()

    session_dir = Path(wrapper._session_dir)

    assert not (session_dir / "ops_summary_rank0.txt").exists()
    assert not (session_dir / "ops_by_shape_rank0.txt").exists()
    assert not (session_dir / "ops_by_stack_rank0.txt").exists()
    assert (session_dir / "stacks_cpu_rank0.txt").exists()
    assert (session_dir / "stacks_cuda_rank0.txt").exists()
    assert (session_dir / "ops_rank0.xlsx").exists()


def test_excel_contains_expected_sheets(wrapper):
    wrapper.set_trace_filename("case_excel")
    wrapper._on_stop_hook()

    xlsx_path = Path(wrapper._session_dir) / "ops_rank0.xlsx"
    wb = load_workbook(xlsx_path)

    assert "summary" in wb.sheetnames
    assert "by_shape" in wb.sheetnames
    assert "by_stack" in wb.sheetnames


def test_excel_summary_has_expected_columns(wrapper):
    wrapper.set_trace_filename("case_excel_columns")
    wrapper._on_stop_hook()

    xlsx_path = Path(wrapper._session_dir) / "ops_rank0.xlsx"
    wb = load_workbook(xlsx_path)
    ws = wb["summary"]

    headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    assert "name" in headers
    assert "count" in headers
    assert "self_cpu_time_total_us" in headers
    assert "self_cuda_time_total_us" in headers
    assert "self_cpu_memory_usage_bytes" in headers
    assert "self_cuda_memory_usage_bytes" in headers
    assert "input_shapes" in headers
    assert "stack" in headers


def test_get_results_returns_all_artifact_paths(wrapper, monkeypatch):
    wrapper.set_trace_filename("case_results")

    monkeypatch.setattr(profiler_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        profiler_mod.torch.cuda.memory,
        "_record_memory_history",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        profiler_mod.torch.cuda.memory,
        "_dump_snapshot",
        lambda path: Path(path).write_bytes(b"snapshot"),
    )

    wrapper._start()
    wrapper._stop()

    results = wrapper.get_results()

    assert "trace" in results
    assert "table" in results
    assert "session_dir" in results
    assert "ops" in results
    assert "memory_snapshot" in results
    assert Path(results["session_dir"]).exists()
    assert Path(results["ops"]).exists()
    assert Path(results["table"]).exists()
    assert Path(results["table"]).name == "ops_rank0.xlsx"
    assert Path(results["memory_snapshot"]).exists()


def test_start_uses_xpu_memory_history_when_available(wrapper, monkeypatch):
    calls = []

    def fake_record_memory_history(*args, **kwargs):
        calls.append((args, kwargs))

    fake_memory_module = SimpleNamespace(
        _record_memory_history=fake_record_memory_history,
    )
    monkeypatch.setattr(
        wrapper,
        "_resolve_memory_history_backend",
        lambda: ("XPU", fake_memory_module),
    )

    wrapper.set_trace_filename("case_xpu_memory_start")
    wrapper._start()

    assert wrapper._memory_history_enabled is True
    assert wrapper._memory_history_backend == "XPU"
    assert wrapper._memory_history_module is fake_memory_module
    assert calls[0][1]["enabled"] == "all"


def test_start_uses_npu_memory_history_when_available(wrapper, monkeypatch):
    calls = []

    def fake_record_memory_history(*args, **kwargs):
        calls.append((args, kwargs))

    fake_memory_module = SimpleNamespace(
        _record_memory_history=fake_record_memory_history,
    )
    monkeypatch.setattr(
        wrapper,
        "_resolve_memory_history_backend",
        lambda: ("NPU", fake_memory_module),
    )

    wrapper.set_trace_filename("case_npu_memory_start")
    wrapper._start()

    assert wrapper._memory_history_enabled is True
    assert wrapper._memory_history_backend == "NPU"
    assert wrapper._memory_history_module is fake_memory_module
    assert calls[0][1]["enabled"] == "all"


def test_start_skips_memory_history_when_backend_api_missing(wrapper, monkeypatch):
    fake_memory_module = SimpleNamespace()
    monkeypatch.setattr(
        wrapper,
        "_resolve_memory_history_backend",
        lambda: ("XPU", fake_memory_module),
    )

    wrapper.set_trace_filename("case_missing_memory_api")
    wrapper._start()

    assert wrapper._memory_history_enabled is False
    assert wrapper._memory_history_backend is None
    assert wrapper._memory_history_module is None


def test_try_dump_memory_snapshot_uses_resolved_backend_module(wrapper):
    wrapper.set_trace_filename("case_xpu_snapshot")
    wrapper._memory_history_enabled = True
    wrapper._memory_history_backend = "XPU"

    calls = []

    def fake_record_memory_history(*args, **kwargs):
        calls.append((args, kwargs))

    def fake_dump_snapshot(path):
        Path(path).write_bytes(b"xpu snapshot bytes")

    wrapper._memory_history_module = SimpleNamespace(
        _record_memory_history=fake_record_memory_history,
        _dump_snapshot=fake_dump_snapshot,
    )

    wrapper._try_dump_memory_snapshot()

    snapshot = Path(wrapper._artifact_paths["memory_snapshot"])
    assert snapshot.exists()
    assert snapshot.read_bytes() == b"xpu snapshot bytes"
    assert calls[-1][1]["enabled"] is None
    assert wrapper._memory_history_enabled is False
    assert wrapper._memory_history_backend is None
    assert wrapper._memory_history_module is None


def test_event_list_to_rows_contains_expected_fields(wrapper):
    rows = wrapper._event_list_to_rows(
        [
            FakeEvent(
                name="aten::linear",
                input_shapes=[[8, 16], [16, 32]],
                stack=["f1", "f2"],
            )
        ]
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["name"] == "aten::linear"
    assert row["count"] == 1
    assert row["self_cpu_time_total_us"] == 10.0
    assert row["self_cuda_time_total_us"] == 20.0
    assert row["self_cpu_memory_usage_bytes"] == 128
    assert row["self_cuda_memory_usage_bytes"] == 1024
    assert "[[8, 16], [16, 32]]" == row["input_shapes"]
    assert row["stack"] == "f1\nf2"


# =============================================================================
# Schedule support: wait/warmup/active iterations (#9286)
# =============================================================================


def test_no_schedule_built_by_default(wrapper, fake_profiler_factory):
    assert wrapper._uses_schedule is False
    assert "schedule" not in fake_profiler_factory["kwargs"]


def test_schedule_forwarded_when_warmup_configured(fake_config, fake_profiler_factory):
    fake_config.wait_iterations = 1
    fake_config.warmup_iterations = 2
    fake_config.active_iterations = 3

    wrapper = OmniTorchProfilerWrapper(
        profiler_config=fake_config,
        worker_name="worker0",
        local_rank=0,
        activities=["CPU", "CUDA"],
    )

    assert wrapper._uses_schedule is True
    assert fake_profiler_factory["kwargs"]["schedule"] is wrapper._schedule
    # start() consumes schedule step 0, leaving wait + warmup - 1 steps.
    assert wrapper._initial_warmup_steps_remaining == 2


def test_schedule_built_from_wait_alone(fake_config, fake_profiler_factory):
    fake_config.wait_iterations = 2

    wrapper = OmniTorchProfilerWrapper(
        profiler_config=fake_config,
        worker_name="worker0",
        local_rank=0,
        activities=["CPU", "CUDA"],
    )

    assert wrapper._uses_schedule is True
    assert wrapper._initial_warmup_steps_remaining == 1


def test_profiler_step_true_without_schedule(wrapper):
    assert wrapper._profiler_step() is True
    assert wrapper.profiler.step_calls == 0


def test_profiler_step_advances_schedule_and_skips_warmup(fake_config, fake_profiler_factory):
    fake_config.wait_iterations = 1
    fake_config.warmup_iterations = 2

    wrapper = OmniTorchProfilerWrapper(
        profiler_config=fake_config,
        worker_name="worker0",
        local_rank=0,
        activities=["CPU", "CUDA"],
    )

    results = [wrapper._profiler_step() for _ in range(4)]
    # Two warmup-trailing steps record nothing, active steps return True.
    assert results == [False, False, True, True]
    assert wrapper.profiler.step_calls == 4


def test_profiler_step_stops_session_once_schedule_cycle_exhausted(fake_config, fake_profiler_factory, monkeypatch):
    fake_config.wait_iterations = 1
    fake_config.warmup_iterations = 2
    fake_config.active_iterations = 3
    # Drive the exhaustion through the public step() with the real stop():
    # restore the base-class __init__ the autouse fixture replaces, so the
    # lifecycle lock and the session counters are the real ones.
    monkeypatch.setattr(profiler_mod.WorkerProfiler, "__init__", _REAL_WORKER_PROFILER_INIT)

    wrapper = OmniTorchProfilerWrapper(
        profiler_config=fake_config,
        worker_name="worker0",
        local_rank=0,
        activities=["CPU", "CUDA"],
    )
    wrapper.set_trace_filename("case_schedule_exhaustion")

    wrapper.start()
    for _ in range(6):
        wrapper.step()

    # wait+warmup-1 non-active steps then 3 active steps exhaust the
    # repeat=1 cycle; the 6th worker step stopped the session through the
    # public stop() instead of advancing the profiler past RECORD_AND_SAVE.
    # Fails on a46ba0adb, which stepped a 6th time and never stopped.
    assert wrapper.profiler.step_calls == 5
    assert wrapper.profiler.stopped is True
    assert wrapper.is_running is False
    assert wrapper._profiling_for_iters == 0
    # The stop() from inside the hook is observable through the base class:
    # later worker steps are no-ops, and the reset counters let a later
    # start() open a fresh session instead of being ignored.
    wrapper.step()
    assert wrapper.profiler.step_calls == 5
    wrapper.start()
    assert wrapper.is_running is True
    assert wrapper.profiler.step_calls == 0
    assert wrapper.profiler.started is True


def test_start_rebuilds_profiler_and_resets_warmup_with_schedule(fake_config, fake_profiler_factory, monkeypatch):
    fake_config.warmup_iterations = 2
    monkeypatch.setattr(profiler_mod.torch.cuda, "is_available", lambda: False)

    wrapper = OmniTorchProfilerWrapper(
        profiler_config=fake_config,
        worker_name="worker0",
        local_rank=0,
        activities=["CPU", "CUDA"],
    )
    wrapper.set_trace_filename("case_schedule_restart")

    wrapper._start()
    first = wrapper.profiler
    wrapper._profiler_step()
    assert wrapper._warmup_steps_remaining == 0

    # Second session: the exhausted schedule must be rebuilt and the warmup
    # counter reset, matching vLLM's wrapper.
    wrapper._active = False
    wrapper._start()
    assert wrapper.profiler is not first
    assert wrapper.profiler.started is True
    assert wrapper._warmup_steps_remaining == wrapper._initial_warmup_steps_remaining


def test_start_keeps_reusing_profiler_without_schedule(wrapper, monkeypatch):
    monkeypatch.setattr(profiler_mod.torch.cuda, "is_available", lambda: False)
    wrapper.set_trace_filename("case_no_schedule_reuse")

    wrapper._start()
    first = wrapper.profiler
    wrapper._active = False
    wrapper._start()

    assert wrapper.profiler is first
