# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import multiprocessing
import os
import queue
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import msgspec
import pytest
from pytest_mock import MockerFixture
from vllm.config import VllmConfig
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreRequestType, FinishReason
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.request import RequestStatus
from vllm.v1.serial_utils import run_method

from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.engine import OmniEngineCoreOutputs
from vllm_omni.engine.stage_engine_core_proc import (
    StageEngineCoreProc,
    _bind_first_audio_sink,
    _extend_handshake_timeout,
)
from vllm_omni.worker.first_audio_sender import supports_in_process_first_audio

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux fork and process signals")
@pytest.mark.parametrize("repeated_signal", [signal.SIGTERM, signal.SIGINT])
def test_shutdown_survives_repeated_termination_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture, repeated_signal: int
) -> None:
    from vllm_omni.engine import stage_engine_core_proc as module

    monkeypatch.setenv("VLLM_OMNI_SHM_WAKEUP", "1")
    created = tmp_path / "created"
    connector: SharedMemoryConnector | None = None

    def construct(self: StageEngineCoreProc, *args: object, **kwargs: object) -> None:
        nonlocal connector
        self.input_queue = queue.Queue()
        connector = SharedMemoryConnector({"stage_id": 0, "wakeup_scope": str(tmp_path)})
        assert connector.get_wakeup_generation() is not None
        assert connector._wake_path is not None
        created.write_text(connector._wake_path)

    def run(self: StageEngineCoreProc) -> None:
        os.kill(os.getpid(), signal.SIGTERM)

    def shutdown(self: StageEngineCoreProc) -> None:
        assert connector is not None
        os.kill(os.getpid(), repeated_signal)
        connector.close()

    # Substitute model construction/execution, retaining the real process
    # entrypoint, signal handlers and an owned OS FIFO in the forked child.
    mocker.patch.object(StageEngineCoreProc, "__init__", construct)
    mocker.patch.object(StageEngineCoreProc, "run_busy_loop", run)
    mocker.patch.object(StageEngineCoreProc, "shutdown", shutdown)
    mocker.patch.object(module, "maybe_register_config_serialize_by_value")
    config = object.__new__(VllmConfig)
    config.model_config = None
    config.logging_config = None
    process = multiprocessing.get_context("fork").Process(
        target=StageEngineCoreProc.run_stage_core, kwargs={"vllm_config": config, "omni_stage_id": 0}
    )
    process.start()
    try:
        process.join(timeout=15)
        assert not process.is_alive(), "Stage shutdown did not finish"
        assert created.exists(), "Child did not create its FIFO"
        assert not Path(created.read_text()).exists(), "Termination interrupted FIFO cleanup"
        assert process.exitcode == 128 + signal.SIGTERM
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        if created.exists():
            owned = Path(created.read_text())
            owned.unlink(missing_ok=True)
            try:
                owned.parent.rmdir()
            except FileNotFoundError:
                pass
        process.close()


def test_ordered_abort_supports_scheduler_without_overflow_fences(mocker):
    engine = StageEngineCoreProc.__new__(StageEngineCoreProc)
    engine.scheduler = mocker.Mock(spec=Scheduler)

    engine._handle_client_request(EngineCoreRequestType.ABORT, ["request"])

    engine.scheduler.finish_requests.assert_called_once_with(["request"], RequestStatus.FINISHED_ABORTED)


@pytest.mark.parametrize("unsupported_model", [False, True])
def test_input_stream_admission_error_does_not_enter_the_scheduler(mocker, unsupported_model):
    engine = StageEngineCoreProc.__new__(StageEngineCoreProc)
    reason = (
        "This model does not support text input append"
        if unsupported_model
        else "Text input exceeds its token capacity"
    )
    engine._input_stream_factory = None if unsupported_model else mocker.Mock(side_effect=ValueError(reason))
    engine.vllm_config = SimpleNamespace()
    engine.output_queue = mocker.Mock()
    engine.scheduler = mocker.Mock()
    request = SimpleNamespace(
        request_id="invalid",
        client_index=3,
        additional_information={"input_stream": {"token_ids": [31, 32]}},
        model_intermediate_buffer=None,
    )

    with patch.object(EngineCoreProc, "add_request") as add_request:
        engine.add_request(request)

    add_request.assert_not_called()
    engine.scheduler.register_input_stream.assert_not_called()
    output = engine.output_queue.put_nowait.call_args.args[0][1]
    assert output.finished_requests == {"invalid"}
    assert output.outputs[0].finish_reason == FinishReason.ERROR
    assert output.outputs[0].stop_reason == reason
    decoded: OmniEngineCoreOutputs = msgspec.msgpack.decode(msgspec.msgpack.encode(output), type=OmniEngineCoreOutputs)
    assert decoded.finished_requests == {"invalid"}
    assert decoded.outputs[0].stop_reason == reason


def test_input_stream_is_registered_only_after_parent_admission(mocker):
    engine = StageEngineCoreProc.__new__(StageEngineCoreProc)
    stream = object()
    engine._input_stream_factory = mocker.Mock(return_value=stream)
    engine.vllm_config = SimpleNamespace()
    engine.output_queue = mocker.Mock()
    engine.scheduler = mocker.Mock()
    request = SimpleNamespace(
        request_id="valid",
        client_index=0,
        additional_information={"input_stream": {"token_ids": [31]}},
        model_intermediate_buffer=None,
        is_finished=lambda: False,
    )

    with patch.object(
        EngineCoreProc,
        "add_request",
        side_effect=lambda *_args: engine.scheduler.register_input_stream.assert_not_called(),
    ) as add_request:
        engine.add_request(request, request_wave=4)

    add_request.assert_called_once_with(request, 4)
    engine.scheduler.register_input_stream.assert_called_once_with("valid", stream)


def test_release_reaches_native_data_plane_runner(mocker):
    """MRv2 sends from the runner, so the release must reach its data plane."""
    runner = mocker.Mock()
    worker_wrapper = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
    engine = StageEngineCoreProc.__new__(StageEngineCoreProc)
    engine.scheduler = SimpleNamespace(_native_data_plane=True)
    engine.model_executor = SimpleNamespace(
        collective_rpc=lambda method, args=(): [run_method(worker_wrapper, method, args, {})]
    )

    engine.omni_release_request_resources(["a", "b"])

    runner.release_omni_shm_resources.assert_called_once_with(["a", "b"])


class WrappedUniProcExecutor(UniProcExecutor):
    pass


@pytest.mark.parametrize(
    "backend,executor_class,tp,pp,expected",
    [
        ("uni", UniProcExecutor, 1, 1, True),
        ("mp", MultiprocExecutor, 1, 1, False),
        (UniProcExecutor, UniProcExecutor, 1, 1, True),
        (MultiprocExecutor, MultiprocExecutor, 1, 1, False),
        ("uni", WrappedUniProcExecutor, 1, 1, True),
        ("uni", UniProcExecutor, 2, 1, False),
        ("uni", UniProcExecutor, 1, 2, False),
    ],
)
def test_decoder_capability_matches_sink_binding(mocker, backend, executor_class, tp, pp, expected):
    executor = executor_class.__new__(executor_class)
    executor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            distributed_executor_backend=backend, tensor_parallel_size=tp, pipeline_parallel_size=pp
        )
    )
    executor.driver_worker = mocker.Mock()
    runner = executor.driver_worker.worker.model_runner
    runner.model.first_frame_decoder = object()
    assert supports_in_process_first_audio(executor.vllm_config) is expected
    assert _bind_first_audio_sink(executor, mocker.Mock(), mocker.Mock()) is expected
    assert runner.model_state.set_first_audio_sink.call_count == int(expected)


@pytest.mark.parametrize(
    "first_decoder,stream_decoder,stream_first_audio,expected",
    [(True, False, False, True), (False, True, False, False), (False, True, True, True), (False, False, True, False)],
)
def test_first_audio_sink_preserves_first_decoder_and_opts_in_stream_decoder(
    mocker,
    first_decoder,
    stream_decoder,
    stream_first_audio,
    expected,
):
    executor = UniProcExecutor.__new__(UniProcExecutor)
    executor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1)
    )
    executor.driver_worker = mocker.Mock()
    runner = executor.driver_worker.worker.model_runner
    runner.model.first_frame_decoder = object() if first_decoder else None
    runner.model.stream_decoder = object() if stream_decoder else None
    runner.model.stream_first_audio = stream_first_audio
    runner._omni_data_plane = None
    assert _bind_first_audio_sink(executor, mocker.Mock(), mocker.Mock()) is expected
    assert runner.model_state.set_first_audio_sink.call_count == int(expected)


def test_preprocess_add_request_preserves_omni_fields():
    engine = StageEngineCoreProc.__new__(StageEngineCoreProc)
    request = SimpleNamespace(
        request_id="internal",
        external_req_id="external",
        additional_information={"conditioning": "payload"},
    )
    scheduler_request = SimpleNamespace()

    with patch.object(
        EngineCoreProc,
        "preprocess_add_request",
        return_value=(scheduler_request, 3),
    ):
        result, current_wave = engine.preprocess_add_request(request)

    assert result is scheduler_request
    assert current_wave == 3
    assert result.external_req_id == "external"
    assert result.additional_information == {"conditioning": "payload"}
    # No sampling_params and no typed field: the hidden-states opt-in stays off.
    assert result.return_hidden_states is False


@pytest.mark.parametrize(
    ("typed", "extra_args", "expected"),
    [
        # Frontends that build a plain EngineCoreRequest never set the typed
        # field; the SamplingParams.extra_args opt-in must still be lifted.
        (False, {"return_hidden_states": True}, True),
        ("missing", {"return_hidden_states": True}, True),
        # A typed opt-in does not depend on the extra_args flag.
        (True, None, True),
        (True, {}, True),
        (False, None, False),
        (False, {"unrelated": 1}, False),
        ("missing", {}, False),
    ],
)
def test_preprocess_add_request_lifts_hidden_states_opt_in(mocker, typed, extra_args, expected):
    engine = StageEngineCoreProc.__new__(StageEngineCoreProc)
    request = SimpleNamespace(
        request_id="internal",
        additional_information=None,
        sampling_params=SimpleNamespace(extra_args=extra_args),
    )
    if typed != "missing":
        request.return_hidden_states = typed
    scheduler_request = SimpleNamespace()
    mocker.patch.object(EngineCoreProc, "preprocess_add_request", return_value=(scheduler_request, 0))

    result, _ = engine.preprocess_add_request(request)

    assert result is scheduler_request
    assert result.return_hidden_states is expected


def test_first_audio_binding_preserves_talker_marker():
    import queue

    import torch

    from vllm_omni.data_entry_keys import FIRST_AUDIO_KEY
    from vllm_omni.engine import stage_engine_core_proc as module

    calls: dict[str, Any] = {}
    runner = SimpleNamespace(
        model=SimpleNamespace(first_frame_decoder=object()),
        model_state=SimpleNamespace(set_first_audio_sink=lambda sink: calls.update(sink=sink)),
    )
    executor = UniProcExecutor.__new__(UniProcExecutor)
    executor.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1)
    )
    executor.driver_worker = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))
    outputs: queue.Queue = queue.Queue()
    scheduler = SimpleNamespace(requests={"r": SimpleNamespace(client_index=0)})
    assert module._bind_first_audio_sink(executor, outputs, scheduler)
    calls["sink"].prepare(["r"])(["r"], [torch.ones(2)], torch.tensor(24000))
    assert outputs.get_nowait()[1].outputs[0].multimodal_output[FIRST_AUDIO_KEY]
    executor.vllm_config.parallel_config.tensor_parallel_size = 2
    assert not module._bind_first_audio_sink(executor, outputs, scheduler)


@pytest.mark.parametrize(("timeout_s", "expected_minutes"), [(900.0, 15), (901.0, 16), (60.0, 5)])
def test_handshake_wait_is_extended_but_never_shortened(monkeypatch, timeout_s, expected_minutes) -> None:
    import vllm.v1.engine.core as engine_core_module

    monkeypatch.setattr(engine_core_module, "HANDSHAKE_TIMEOUT_MINS", 5)
    _extend_handshake_timeout(timeout_s)
    assert engine_core_module.HANDSHAKE_TIMEOUT_MINS == expected_minutes


def test_platform_compat_runs_before_engine_construction(monkeypatch):
    from vllm_omni.engine import stage_engine_core_proc as module

    calls = []

    class ConstructionStoppedError(Exception):
        pass

    def construct(self, *args, **kwargs):
        calls.append("engine")
        raise ConstructionStoppedError

    monkeypatch.setattr(module.current_omni_platform, "prepare_stage_engine", lambda: calls.append("platform"))
    monkeypatch.setattr(EngineCoreProc, "__init__", construct)
    with pytest.raises(ConstructionStoppedError):
        StageEngineCoreProc()
    assert calls == ["platform", "engine"]


def test_stage_engine_core_proc_binds_encoder_readiness_and_defer_budget(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    from vllm_omni.distributed.ec_transfer.stateless import StatelessEncoderClient
    from vllm_omni.engine import stage_engine_core_proc as module

    monkeypatch.setattr(module.current_omni_platform, "prepare_stage_engine", lambda: None)
    monkeypatch.setattr(module, "_bind_first_audio_sink", lambda *a, **kw: False)
    monkeypatch.setattr(module, "_bind_native_data_plane_ready_sink", lambda *a, **kw: False)

    def make_proc(model, model_state=None):
        executor = UniProcExecutor.__new__(UniProcExecutor)
        executor.driver_worker = SimpleNamespace(
            worker=SimpleNamespace(model_runner=SimpleNamespace(model=model, model_state=model_state))
        )
        scheduler = SimpleNamespace(
            request_input_ready=None,
            input_defer_seconds=0.0,
            flush_encoder_inputs=None,
            release_encoder_prefix_features=None,
            finish_requests=Mock(),
        )

        def init_parent(self, *args, **kwargs):
            self.vllm_config = SimpleNamespace(
                model_config=SimpleNamespace(
                    architectures=["Dummy"],
                    registry=SimpleNamespace(resolve_model_cls=lambda *a, **kw: (SimpleNamespace(), None)),
                )
            )
            self.model_executor = executor
            self.scheduler = scheduler
            self.output_queue = Mock()
            self.input_queue = Mock()

        monkeypatch.setattr(EngineCoreProc, "__init__", init_parent)
        return StageEngineCoreProc(), scheduler

    # Buffer-level model hook (MiniCPM-o) is adapted to a single request-level readiness hook.
    ready_fn = Mock(return_value=False)
    flush_fn = Mock()
    model = SimpleNamespace(
        early_input_prefetch=Mock(),
        input_ready=ready_fn,
        input_defer_seconds=0.040,
        flush_encoder_inputs=flush_fn,
    )
    proc, scheduler = make_proc(model)
    assert proc._early_input_prefetch is model.early_input_prefetch
    assert callable(scheduler.request_input_ready)
    assert scheduler.request_input_ready(SimpleNamespace(request_id="r0", model_intermediate_buffer=None)) is True
    ready_fn.assert_not_called()
    req_with_buf = SimpleNamespace(request_id="r1", model_intermediate_buffer={"duplex": {}})
    assert scheduler.request_input_ready(req_with_buf) is False
    ready_fn.assert_called_once_with("r1", {"duplex": {}})
    assert scheduler.input_defer_seconds == pytest.approx(0.040)
    assert scheduler.flush_encoder_inputs is flush_fn

    ext_client = StatelessEncoderClient.__new__(StatelessEncoderClient)
    ext_client.input_defer_seconds = 0.080
    ext_client.prefetcher = None
    state = SimpleNamespace(external_encoder_client=ext_client)
    disabled, scheduler = make_proc(SimpleNamespace(), state)
    assert disabled._early_request_prefetch is disabled._finish_request_prefetch is None
    assert scheduler.request_input_ready is scheduler.release_encoder_prefix_features is None
    assert scheduler.input_defer_seconds == 0

    prefetcher = ext_client.prefetcher = Mock()
    proc2, scheduler2 = make_proc(SimpleNamespace(), state)
    assert proc2._early_request_prefetch is prefetcher.prefetch_request
    assert proc2._finish_request_prefetch is prefetcher.finish_requests
    assert scheduler2.request_input_ready is prefetcher.is_request_ready
    assert scheduler2.input_defer_seconds == pytest.approx(0.080)
    assert scheduler2.release_encoder_prefix_features is prefetcher.release_request_features

    overrides = Mock(
        spec=[
            "early_request_prefetch",
            "finish_request_prefetch",
            "request_input_ready",
            "release_encoder_prefix_features",
        ]
    )
    custom, scheduler3 = make_proc(overrides, state)
    assert custom._early_request_prefetch is overrides.early_request_prefetch
    assert custom._finish_request_prefetch is overrides.finish_request_prefetch
    assert scheduler3.request_input_ready is overrides.request_input_ready
    assert scheduler3.release_encoder_prefix_features is overrides.release_encoder_prefix_features

    proc2._handle_client_request(EngineCoreRequestType.ABORT, ["r1", "r2"])
    prefetcher.finish_requests.assert_called_once_with({"r1", "r2"})

    prefetcher.finish_requests.reset_mock()
    proc2._send_input_stream_error(SimpleNamespace(request_id="bad", client_index=0), "invalid stream")
    prefetcher.finish_requests.assert_called_once_with({"bad"})


@pytest.mark.parametrize("outcome", ["admitted", "dropped", "raises"])
def test_add_request_releases_prefetch_when_not_admitted_or_raises(mocker, outcome):
    engine = StageEngineCoreProc.__new__(StageEngineCoreProc)
    engine._input_stream_factory = None
    engine._finish_request_prefetch = mocker.Mock()
    engine.scheduler = SimpleNamespace(requests={})
    request = SimpleNamespace(request_id="req-1", is_finished=lambda: False)

    def fake_add(req, _wave=0):
        if outcome == "raises":
            raise ValueError("invalid prompt")
        if outcome == "admitted":
            engine.scheduler.requests[req.request_id] = req

    with patch.object(EngineCoreProc, "add_request", side_effect=fake_add):
        if outcome == "raises":
            with pytest.raises(ValueError, match="invalid prompt"):
                engine.add_request(request)
        else:
            engine.add_request(request)

    if outcome == "admitted":
        engine._finish_request_prefetch.assert_not_called()
    else:
        engine._finish_request_prefetch.assert_called_once_with({"req-1"})
