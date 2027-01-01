# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MRV2 admission, capture, dispatch and request lifecycle contracts."""

import inspect
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
import torch
from pytest_mock import MockerFixture
from vllm import SamplingParams
from vllm.compilation.cuda_graph import CUDAGraphEntry, CUDAGraphWrapper
from vllm.config import SchedulerConfig, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.lora import LoRAConfig
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.lora.request import LoRARequest
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.lora_utils import LoraState
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.sample.sampler import Sampler

from vllm_omni.config.model import OmniModelConfig
from vllm_omni.core.sched.output import OmniSchedulerOutput
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.worker import staged_writes
from vllm_omni.worker.model_states import init_omni_model_state
from vllm_omni.worker.model_states.omni_model_state import OmniModelState
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner, _runner_assisted_batch_descriptor
from vllm_omni.worker.runner_assisted_metadata import RunnerAssistedFullAttentionMetadataRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(("num_reqs", "bucket"), [(2, 2), (3, 4), (4, 4), (5, 8), (6, 8), (7, 8), (8, 8)])
def test_runner_assisted_decode_pads_to_unified_bucket(num_reqs: int, bucket: int) -> None:
    original = BatchExecutionDescriptor(CUDAGraphMode.NONE, num_reqs, None)
    request = RunnerAssistedFullAttentionMetadataRequest(bucket, True)
    padded = _runner_assisted_batch_descriptor(original, request, num_reqs, 8)
    assert padded is not None
    assert (padded.num_reqs, padded.num_tokens, padded.cg_mode) == (bucket, bucket, CUDAGraphMode.NONE)


def test_runner_assisted_decode_rejects_undersized_or_overbudget_bucket() -> None:
    original = BatchExecutionDescriptor(CUDAGraphMode.NONE, 7, None)
    for bucket in (4, 9):
        assert (
            _runner_assisted_batch_descriptor(original, RunnerAssistedFullAttentionMetadataRequest(bucket, False), 7, 8)
            is None
        )


def test_runner_assisted_mixed_batch_has_independent_token_and_request_capacity() -> None:
    original = BatchExecutionDescriptor(CUDAGraphMode.NONE, 7, None)
    request = RunnerAssistedFullAttentionMetadataRequest(4, True, 8)
    padded = _runner_assisted_batch_descriptor(original, request, 3, 8)
    assert padded is not None
    assert (padded.num_reqs, padded.num_tokens, padded.cg_mode) == (4, 8, CUDAGraphMode.NONE)
    assert original.num_tokens == 7
    invalid = RunnerAssistedFullAttentionMetadataRequest(4, True, 3)
    assert _runner_assisted_batch_descriptor(original, invalid, 3, 8) is None


def _make_runner():
    """Create an OmniGPUModelRunner without calling __init__."""
    runner = object.__new__(OmniGPUModelRunner)
    runner.vllm_config = SimpleNamespace(additional_config={})
    runner._staged_writes = staged_writes.StagedWrites()
    runner.model = MagicMock()
    runner.model_config = SimpleNamespace(logits_processors=None)
    runner.req_states = SimpleNamespace(req_id_to_index={"r1": 0, "r2": 1})
    runner.execute_model_state = None
    return runner


@pytest.mark.parametrize("is_new", [False, True])
def test_model_input_delivery_follows_new_and_cached_request_ownership(mocker, is_new):
    runner = _make_runner()
    runtime = {"req_id": "request", "restored": not is_new}
    runner.req_states.req_id_to_index = {} if is_new else {"request": 0}
    runner.model_state = SimpleNamespace(intermediate_buffer=SimpleNamespace(buffers=[runtime]))
    events = []

    def admit_requests(_output):
        events.append("admit")
        if is_new:
            runner.req_states.req_id_to_index = {"request": 0}
            runtime["restored"] = True

    mocker.patch.object(GPUModelRunner, "add_requests", side_effect=admit_requests)
    mocker.patch.object(GPUModelRunner, "update_requests", side_effect=lambda _output: events.append("cached"))
    runner.model.apply_text_input_update = lambda info, payload, *, replace: events.append(
        f"input:{info['restored']}:{replace}"
    )
    output = OmniSchedulerOutput(**SchedulerOutput.make_empty().__dict__)
    output.num_scheduled_tokens = {"request": 1}
    output.total_num_scheduled_tokens = 1
    payload = {"input_stream_update": {"token_ids": [31], "final": False}}
    if is_new:
        output.scheduled_new_reqs = [
            SimpleNamespace(req_id="request", model_intermediate_buffer=payload, sampling_params=None)
        ]
    else:
        output.scheduled_cached_reqs.req_ids = ["request"]
        output.scheduled_cached_reqs.additional_information = {"request": payload}
        runner.model_state.intermediate_buffer.update = lambda *_args: events.append("merged")
    runner.add_requests(output)
    runner.update_requests(output)
    assert events == ["admit"] + (["input:True:True", "cached"] if is_new else ["cached", "input:True:False", "merged"])


def test_dummy_sampler_run_uses_stateless_prompt_logits(monkeypatch) -> None:
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_omni.platforms import current_omni_platform

    runner = _make_runner()
    runner._kstep_frames = 0
    hidden_states = torch.randn(3, 4)
    logits = torch.randn(3, 8)
    runner.model = SimpleNamespace(
        compute_prompt_logits=MagicMock(return_value=logits),
        compute_logits=MagicMock(side_effect=AssertionError("stateful logits must not run during profiling")),
    )
    runner.model_state = SimpleNamespace(dummy_sampler_run=MagicMock(return_value=False))
    runner.sampler = MagicMock()
    runner.input_buffers = object()
    dummy_input_batch = object()
    make_dummy = MagicMock(return_value=dummy_input_batch)
    warmup_params = object()
    monkeypatch.setattr(InputBatch, "make_dummy", make_dummy)
    monkeypatch.setattr(current_omni_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(SamplingParams, "for_sampler_warmup", MagicMock(return_value=warmup_params))

    runner._dummy_sampler_run(hidden_states)

    runner.model_state.dummy_sampler_run.assert_called_once_with(runner.sampler, hidden_states)
    runner.model.compute_prompt_logits.assert_called_once_with(hidden_states)
    runner.model.compute_logits.assert_not_called()
    make_dummy.assert_called_once_with(3, 3, runner.input_buffers)
    assert runner.sampler.call_args_list == [call(logits, dummy_input_batch), call(logits, dummy_input_batch)]
    assert runner.sampler.add_request.call_args_list == [
        call(0, warmup_params),
        call(1, warmup_params),
        call(2, warmup_params),
    ]
    runner.sampler.apply_staged_writes.assert_called_once_with()


def test_kstep_sampler_warmup_uses_model_vocabulary_and_device(monkeypatch):
    runner = _make_runner()
    runner._kstep_frames = 25
    runner.device = torch.device("cuda", 0)
    runner.dtype = torch.bfloat16
    runner.max_num_reqs = 64
    runner.vocab_size = 6562
    warmup = MagicMock()
    runner.model = SimpleNamespace(warmup_kstep_sampling_kernels=warmup)
    monkeypatch.setattr(torch.version, "hip", None)
    assert runner._dummy_sampler_run(None) is None
    warmup.assert_called_once_with(runner.device, dtype=runner.dtype, frames=25, max_rows=16, vocab_size=6562)


def test_dummy_sampler_run_without_stateless_hook_keeps_upstream_path() -> None:
    runner = _make_runner()
    runner._kstep_frames = 0
    runner.model = SimpleNamespace(compute_logits=MagicMock())
    hidden_states = torch.randn(2, 4)
    sentinel = object()

    with patch.object(GPUModelRunner, "_dummy_sampler_run", return_value=sentinel) as parent:
        assert runner._dummy_sampler_run(hidden_states) is sentinel

    parent.assert_called_once_with(hidden_states)


def test_native_output_freezes_each_requests_current_perf_chunk():
    runner = _make_runner()
    runner._omni_data_plane = SimpleNamespace(reserve_outputs=MagicMock())
    first, second = {"duplex": {"perf_chunk": [3, 7]}}, {"duplex": {"perf_chunk": [8, 2]}}
    runner.model_state = SimpleNamespace(intermediate_buffer=SimpleNamespace(buffers=[first, second]))
    output = SimpleNamespace(req_ids=["r2", "r1"])

    runner._reserve_native_data_plane_outputs(output)
    first["duplex"]["perf_chunk"][:] = [3, 8]
    second["duplex"]["perf_chunk"] = [9, 0]

    assert output._duplex_perf_chunks == {"r1": (3, 7), "r2": (8, 2)}
    runner._omni_data_plane.reserve_outputs.assert_called_once_with(["r2", "r1"])


@pytest.mark.parametrize("backbone_mode", [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.NONE])
@pytest.mark.parametrize("num_reqs,bucket", [(1, 1), (3, 4), (4, 4)])
def test_mtp_graph_replay_is_independent_of_backbone_mode(mocker, backbone_mode, num_reqs, bucket):
    runner = _make_runner()
    runner.scheduler_config = SchedulerConfig(max_model_len=16, is_encoder_decoder=False, max_num_seqs=4)
    runner.model_state = mocker.Mock(spec=OmniModelState)
    runner.model_state._get_mtp_capture_sizes.return_value = [4, 1]
    manager = runner.cudagraph_manager = object.__new__(CudaGraphManager)
    manager._graphs_captured = True
    manager._candidates = {
        (size, 0): [BatchExecutionDescriptor(backbone_mode, size, size, 1)]
        for size in (1, 4)
        if backbone_mode != CUDAGraphMode.NONE
    }

    # MTP capture forces FULL even when the backbone dispatches PIECEWISE/NONE.
    captured = runner._dispatch_mtp_batch_descriptor(bucket)
    replay = mocker.Mock()
    output = torch.ones(bucket, 2)
    wrapper = object.__new__(CUDAGraphWrapper)
    wrapper.runtime_mode = CUDAGraphMode.FULL
    wrapper.runnable = mocker.Mock(side_effect=AssertionError("MTP graph was bypassed"))
    wrapper.is_debugging_mode = False
    wrapper.concrete_cudagraph_entries = {
        captured: CUDAGraphEntry(batch_descriptor=captured, cudagraph=replay, output=output)
    }
    dispatched = runner._dispatch_mtp_batch_descriptor(num_reqs)
    context = ForwardContext({}, {}, {}, cudagraph_runtime_mode=dispatched.cg_mode, batch_descriptor=dispatched)
    with override_forward_context(context):
        assert wrapper() is output
    replay.replay.assert_called_once_with()
    wrapper.runnable.assert_not_called()
    assert dispatched.num_tokens == dispatched.num_reqs == bucket


@pytest.mark.parametrize("capture_sizes,num_reqs", [([], 1), ([8], 3), ([8, 4, 1], 5)])
def test_mtp_dispatch_without_supported_bucket_stays_eager(mocker, capture_sizes, num_reqs):
    runner = _make_runner()
    runner.scheduler_config = SchedulerConfig(max_model_len=16, is_encoder_decoder=False, max_num_seqs=4)
    runner.model_state = mocker.Mock(spec=OmniModelState)
    runner.model_state._get_mtp_capture_sizes.return_value = capture_sizes
    desc = runner._dispatch_mtp_batch_descriptor(num_reqs)
    assert desc == BatchExecutionDescriptor(CUDAGraphMode.NONE, num_reqs, num_reqs)


@pytest.mark.parametrize("upstream_hook", [True, False])
@pytest.mark.parametrize("hook_fails", [False, True])
def test_load_model_captures_custom_sampler_warmups_without_leaking_context(monkeypatch, hook_fails, upstream_hook):
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
    from vllm.v1.worker.gpu import model_runner as upstream_model_runner

    from vllm_omni.worker import omni_model_runner

    runner = _make_runner()
    runner.jit_warmup_registry = JitWarmupRegistry(SimpleNamespace())
    runner.use_aux_hidden_state_outputs = False
    runner.model = SimpleNamespace(has_preprocess=False)
    runner.vllm_config = runner.encoder_cache = runner.device = None
    state = object.__new__(OmniModelState)
    state.model = runner.model
    sampler_kernel = object()
    outer_kernel = object()
    outer_registry = JitWarmupRegistry(SimpleNamespace())

    def custom_sampler(sampler):
        JitWarmupRegistry.register(sampler_kernel)
        if hook_fails:
            raise RuntimeError("custom sampler initialization failed")
        return sampler, None

    runner.model.mrv2_custom_sampler = custom_sampler

    def upstream_load(self):
        # Match the target's ordering: model state and its sampler hook are
        # initialized after the model-construction registry context ends.
        if upstream_hook:
            self.model_state = self._init_model_state()
        else:
            self.model_state = upstream_model_runner.init_model_state(None, self.model, None, None)
        self.model_state.custom_sampler(object())

    monkeypatch.setattr(omni_model_runner, "_UPSTREAM_HAS_MODEL_STATE_HOOK", upstream_hook)
    monkeypatch.setattr(GPUModelRunner, "load_model", upstream_load)
    monkeypatch.setattr(omni_model_runner, "init_omni_model_state", lambda *args: state)
    monkeypatch.setattr(runner, "_configure_cudagraph_output_contract", lambda: None)

    original_init_model_state = upstream_model_runner.init_model_state
    with outer_registry.activate():
        if hook_fails:
            with pytest.raises(RuntimeError, match="custom sampler initialization failed"):
                runner.load_model()
        else:
            runner.load_model()
        JitWarmupRegistry.register(outer_kernel)

    assert set(runner.jit_warmup_registry._registrations) == {sampler_kernel}
    assert set(outer_registry._registrations) == {outer_kernel}
    assert upstream_model_runner.init_model_state is original_init_model_state


@pytest.mark.parametrize("moss", [False, True])
@pytest.mark.parametrize("sender_fails", [False, True])
def test_shutdown_closes_model_owned_first_audio_and_other_resources(moss, sender_fails):
    from vllm_omni.model_executor.models.moss_tts.local_model_state import MossLocalModelState

    runner = _make_runner()
    state = object.__new__(MossLocalModelState if moss else OmniModelState)
    sender = MagicMock()
    if sender_fails:
        sender.close.side_effect = RuntimeError("sender failed")
    stream = None if moss else MagicMock()
    state._mtp_state = SimpleNamespace(first_audio_stream=stream, first_audio_sender=None if moss else sender)
    if moss:
        state._early_first_audio = object()
        state._first_audio_sender = sender
    runner.model_state = state
    materializer = runner._native_output_materializer = MagicMock()
    plane = runner._omni_data_plane = MagicMock()
    with patch.object(GPUModelRunner, "shutdown") as parent:
        if sender_fails:
            with pytest.raises(RuntimeError, match="sender failed"):
                runner.shutdown()
        else:
            runner.shutdown()
        parent.assert_called_once()
    if stream is not None:
        stream.synchronize.assert_called_once_with()
        assert state._mtp_state.first_audio_stream is None
    sender.close.assert_called_once()
    materializer.close.assert_called_once()
    plane.close.assert_called_once()
    assert runner._native_output_materializer is None


def test_shutdown_accepts_upstream_states_without_an_audio_sender():
    runner = _make_runner()
    runner.model_state = object.__new__(DefaultModelState)
    # Upstream DefaultModelState reads mm_prefix_ranges (None: disabled).
    runner.model_state.mm_prefix_ranges = None
    runner._native_output_materializer = None
    runner._omni_data_plane = None
    with patch.object(GPUModelRunner, "shutdown") as parent:
        runner.shutdown()
    parent.assert_called_once()


def test_shutdown_unlinks_owned_wakeup_fifo_across_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """Runner shutdown releases real FIFO/thread owners without removing a peer."""
    monkeypatch.setenv("VLLM_OMNI_SHM_WAKEUP", "1")
    config = object.__new__(OmniModelConfig)
    config.stage_id = 1
    config.async_chunk = True
    config.worker_type = "ar"
    config.stage_connector_config = {
        "name": "SharedMemoryConnector",
        "extra": {"role": "receiver", "wakeup_scope": str(tmp_path)},
    }
    engine_config = object.__new__(VllmConfig)
    engine_config.model_config = config
    # Only upstream model/GPU teardown is substituted. The data-plane
    # constructor, background threads, runner shutdown and FIFO close are real.
    mocker.patch.object(GPUModelRunner, "shutdown")
    peer = SharedMemoryConnector({"stage_id": 1, "wakeup_scope": str(tmp_path)})
    try:
        assert peer.get_wakeup_generation() is not None
        assert peer._wake_path is not None
        peer_path = Path(peer._wake_path)
        for _ in range(3):
            plane = OmniRunnerDataPlane(engine_config, config)
            try:
                connector = plane._omni_connector
                assert isinstance(connector, SharedMemoryConnector)
                assert connector.get_wakeup_generation() is not None
                assert connector._wake_path is not None
                path = Path(connector._wake_path)
                assert path.exists()
                threads = (plane._recv_thread, plane._save_thread, plane._native_output_worker)
                runner = object.__new__(OmniGPUModelRunner)
                runner.model_state = object.__new__(DefaultModelState)
                # Upstream DefaultModelState reads mm_prefix_ranges (None: disabled).
                runner.model_state.mm_prefix_ranges = None
                runner._native_output_materializer = None
                runner._omni_data_plane = plane

                runner.shutdown()
                runner.shutdown()

                assert not path.exists()
                assert peer_path.exists()
                assert not any(thread.is_alive() for thread in threads if thread is not None)
            finally:
                plane.close()
    finally:
        peer.close()
    assert not peer_path.exists()


def test_add_requests_empty_admission_and_stop_id_sanitization():
    runner = _make_runner()
    runner.sampler = Sampler.__new__(Sampler)
    runner.sampler.logits_processors = [object.__new__(c) for c in (LogitBiasState, PenaltiesState, BadWordsState)]
    with patch.object(GPUModelRunner, "add_requests", return_value=None) as parent:
        runner.add_requests(SchedulerOutput.make_empty())
        parent.assert_not_called()

        # New requests always go upstream; narrow logits heads sanitize stop ids.
        sampling_params = SamplingParams(min_tokens=2, stop_token_ids=[2150])
        sampling_params.update_from_generation_config({}, 151645)
        runner.model = SimpleNamespace(logits_processor=SimpleNamespace(vocab_size=3072))
        output = SchedulerOutput.make_empty()
        output.scheduled_new_reqs = [SimpleNamespace(sampling_params=sampling_params)]
        runner.add_requests(output)
        parent.assert_called_once_with(output)
    assert sampling_params.all_stop_token_ids == {2150}
    assert sampling_params.eos_token_id == 151645


def test_add_requests_tracks_hidden_states_opt_in():
    runner = _make_runner()
    runner.model = SimpleNamespace()
    runner.sampler = Sampler.__new__(Sampler)
    runner.sampler.logits_processors = [object.__new__(c) for c in (LogitBiasState, PenaltiesState, BadWordsState)]

    def new_request(req_id: str, opted_in: bool) -> SimpleNamespace:
        return SimpleNamespace(req_id=req_id, sampling_params=None, return_hidden_states=opted_in)

    with patch.object(GPUModelRunner, "add_requests", return_value=None) as parent:
        # Request data without the field predates the opt-in and stays untracked.
        untagged = SimpleNamespace(req_id="untagged", sampling_params=None)
        output = SchedulerOutput.make_empty()
        output.scheduled_new_reqs = [new_request("opted", True), new_request("plain", False), untagged]
        runner.add_requests(output)
        parent.assert_called_once_with(output)
        assert runner._hidden_state_req_ids == {"opted"}

        # Bookkeeping runs on the no-new-requests fast path too, which returns
        # before the upstream call.
        output = SchedulerOutput.make_empty()
        output.finished_req_ids = {"opted"}
        runner.add_requests(output)
        parent.assert_called_once()
        assert runner._hidden_state_req_ids == set()

        output = SchedulerOutput.make_empty()
        output.scheduled_new_reqs = [new_request("later", True)]
        runner.add_requests(output)
        parent.assert_called_with(output)
        assert runner._hidden_state_req_ids == {"later"}


@pytest.mark.parametrize("new_request", [False, True])
@pytest.mark.parametrize("entry_point", [False, True])
def test_custom_processor_reads_flushed_request_state(monkeypatch, new_request, entry_point):
    runner = _make_runner()
    runner.sampler = Sampler.__new__(Sampler)
    runner.model_config.logits_processors = [] if entry_point else ["test.CustomProcessor"]
    runner.sampler.logits_processors = [object.__new__(c) for c in (LogitBiasState, PenaltiesState, BadWordsState)]
    runner.sampler.logits_processors.append(object())
    runner.model = SimpleNamespace()
    output = SchedulerOutput.make_empty()
    if new_request:
        output.scheduled_new_reqs = [SimpleNamespace(sampling_params=None)]
    tokens = [0]
    pending: list[list[int]] = []
    observed = []

    def flush():
        if pending:
            tokens[:] = pending.pop()

    monkeypatch.setattr(runner._staged_writes, "flush", flush)

    def parent_add_requests(_runner, _output):
        # Model the upstream order: request writes, then a custom processor
        # initializes device statistics from the newly installed token row.
        if new_request:
            if runner._staged_writes.depth:
                pending.append([17])
            else:
                tokens[:] = [17]
        observed.extend(tokens)

    with patch.object(GPUModelRunner, "add_requests", parent_add_requests):
        runner.add_requests(output)
    assert observed == ([17] if new_request else [0])


@pytest.mark.parametrize("warmup_req_id", ["_warmup_0_", "_v2_mixed_warmup_decode_", "_v2_mixed_warmup_prefill_"])
def test_prepare_native_data_plane_terminal_abort_split_and_warmup_skip(warmup_req_id):
    runner = _make_runner()
    runner.model_config = object.__new__(OmniModelConfig)
    runner.model_config.async_chunk = True
    plane = SimpleNamespace(
        register_request=MagicMock(),
        register_receivers=MagicMock(),
        request_terminal=MagicMock(),
        abort_requests=MagicMock(),
    )
    runner._omni_data_plane = plane
    new_req = SimpleNamespace(req_id="r1")
    warmup_req = SimpleNamespace(req_id=warmup_req_id)
    handle = SimpleNamespace(request_id="r2", external_req_id="ext-r2")
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[new_req, warmup_req],
        pending_input_registrations=[handle],
        data_plane_terminal_req_ids={"r0"},
        finished_req_ids={"r0", "aborted"},
    )

    runner._prepare_native_data_plane(scheduler_output)

    plane.register_request.assert_called_once_with(new_req)  # warmup skipped
    plane.register_receivers.assert_called_once_with([handle])
    plane.request_terminal.assert_called_once_with({"r0"})
    plane.abort_requests.assert_called_once_with({"aborted"})


def test_full_payload_receive_is_polled_without_scheduled_tokens(mocker):
    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    runner.model_config = object.__new__(OmniModelConfig)
    runner.model_config.async_chunk = False
    plane = mocker.Mock()
    runner._omni_data_plane = plane
    scheduler_output = SchedulerOutput.make_empty()

    runner._prepare_native_data_plane(scheduler_output)

    plane.recv_full_payload_inputs.assert_called_once_with(scheduler_output)


def test_duplex_kv_reanchor_runs_after_block_table_writes():
    # Same model hook as the V1 AR runner: reanchor reads the committed block tables.
    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    order: list[str | tuple[str, object, object]] = []
    for name in ("_prepare_native_data_plane", "finish_requests", "free_states", "add_requests", "update_requests"):
        setattr(runner, name, lambda *_args: None)
    runner._sync_native_data_plane_payloads = lambda *_args: None
    runner.block_tables = SimpleNamespace(apply_staged_writes=lambda: order.append("block_tables"))
    runner.model = SimpleNamespace(
        apply_duplex_kv_reanchor=lambda r, scheduler_output: order.append(("reanchor", r, scheduler_output))
    )
    runner.aux_output_connector = None
    # Encoder payload updates are disabled in this fixture.
    runner.encoder_cache = None
    output = object()
    runner.kv_connector = SimpleNamespace(no_forward=lambda _s: output)
    runner._merge_ec_connector_no_forward = lambda _s, value: value
    runner._attach_native_data_plane_signals = lambda value: value
    scheduler_output = SchedulerOutput.make_empty()

    assert runner.execute_model(scheduler_output) is output
    assert order == ["block_tables", ("reanchor", runner, scheduler_output)]


@pytest.mark.parametrize("output_form", ["tuple", "omni"])
@pytest.mark.parametrize("profile_only", [False, True])
def test_capture_model_unwraps_multimodal_output_and_excludes_full(output_form, profile_only, monkeypatch, mocker):
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda *args, **kwargs: (0, 0))
    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    hidden = torch.ones(1, 2)

    def original_forward():
        if output_form == "tuple":
            return hidden, {"layers": {}}
        return OmniOutput(text_hidden_states=hidden, multimodal_outputs={})

    runner.model = SimpleNamespace(forward=original_forward, have_multimodal_outputs=True)
    runner._configure_cudagraph_output_contract()
    assert runner._model_has_structured_output is True
    assert runner._exclude_full_graph is True
    runner.use_aux_hidden_state_outputs = False
    piecewise = SimpleNamespace(cg_mode=CUDAGraphMode.PIECEWISE)
    full = SimpleNamespace(cg_mode=CUDAGraphMode.FULL)
    runner.cudagraph_manager = SimpleNamespace(
        _capture_descs={CUDAGraphMode.PIECEWISE: [piecewise], CUDAGraphMode.FULL: [full]},
        _candidates={(1, 0): [piecewise, full]},
        _decode_descs={},
    )
    runner.model_state = SimpleNamespace(capture_mtp_graphs=mocker.Mock(), _is_mtp_graph_runner=lambda: True)
    runner._dispatch_mtp_batch_descriptor = mocker.Mock(return_value="desc")

    def assert_unwrapped(_self, *, profile_only: bool = False):
        assert torch.equal(runner.model.forward(), hidden)  # forward unwrapped during capture
        assert profile_only is expected_profile_only
        return 3

    expected_profile_only = profile_only
    monkeypatch.setattr(GPUModelRunner, "capture_model", assert_unwrapped)
    assert runner.capture_model(profile_only=profile_only) == 3

    assert runner.model.forward is original_forward  # restored after capture
    assert runner.cudagraph_manager._capture_descs == {CUDAGraphMode.PIECEWISE: [piecewise]}
    # The MTP graphs are captured in the profiling pass too, so their pool is in the estimate.
    runner.model_state.capture_mtp_graphs.assert_called_once_with(
        runner._dispatch_mtp_batch_descriptor, restore_capturing=profile_only
    )


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL])
@pytest.mark.parametrize("supports_full", [False, True])
def test_capture_exclusion_keeps_native_decode_dispatch_consistent(mode, supports_full, monkeypatch):
    from vllm.v1.worker.gpu import cudagraph_utils

    monkeypatch.setattr(cudagraph_utils, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(cudagraph_utils.current_platform, "get_global_graph_pool", lambda: None)
    monkeypatch.setattr(cudagraph_utils, "get_offloader", lambda: SimpleNamespace(sync_prev_onload=lambda: None))
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=64),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        cache_config=SimpleNamespace(use_kda_recoverssm=False),
        uniform_decode_query_len=1,
        # The pin caps capture sizes at max_num_seqs * max_model_len
        # (upstream #67469); 64 * 64 keeps every listed size capturable.
        model_config=SimpleNamespace(max_model_len=64),
        compilation_config=SimpleNamespace(
            prefill_cudagraph_capture_token_sizes=[1, 8, 16, 64, 512, 1024],
            decode_cudagraph_capture_request_sizes=[1, 2, 8, 32, 64],
            max_cudagraph_capture_size=1024,
            max_decode_cudagraph_capture_tokens=1024,
            use_breakable_cudagraph=False,
        ),
    )
    manager = cudagraph_utils.CudaGraphManager(config, torch.device("cpu"), mode, {1: 64, 8: 64, 16: 64}, [0, 2])
    runner = _make_runner()
    runner.model = SimpleNamespace(
        _returns_tuple=True, supports_mrv2_full_graph_aux_outputs=supports_full, forward=lambda: ()
    )
    runner._configure_cudagraph_output_contract()
    runner.use_aux_hidden_state_outputs = False
    runner.cudagraph_manager = manager
    runner.model_state = SimpleNamespace()

    def capture(_self, *, profile_only=False):
        # Replace CUDA recording only; native candidate construction and
        # dispatch remain real, including the request-indexed decode tables.
        manager.graphs.update(
            {desc: SimpleNamespace(replay=lambda: None) for desc in manager._capture_descs.get(CUDAGraphMode.FULL, [])}
        )
        manager._graphs_captured = True
        return 0

    monkeypatch.setattr(GPUModelRunner, "capture_model", capture)
    runner.capture_model()
    expected = CUDAGraphMode.FULL if supports_full else mode.mixed_mode()
    if not supports_full and expected == CUDAGraphMode.FULL:
        expected = CUDAGraphMode.NONE
    # Plain decode and the MiniCPM K7/K15 ngram verification widths.
    for query_len in (1, 8, 16):
        for num_reqs in (1, 2, 5, 32, 64):
            for num_loras in (0, 1, 2):
                desc = manager.dispatch(num_reqs, num_reqs * query_len, query_len, num_loras)
                if desc.cg_mode == CUDAGraphMode.FULL:
                    # The startup sampler dummy run must never replay an
                    # excluded graph, even when decode lookup precedes tokens.
                    manager.run_fullgraph(desc)
                assert desc.cg_mode == expected
                assert desc.num_active_loras == (2 if num_loras else 0)
                if desc.cg_mode != CUDAGraphMode.NONE:
                    assert desc in manager._capture_descs[desc.cg_mode]
    mixed = manager.dispatch(2, 8, None, 0)
    expected_mixed = mode.mixed_mode()
    if not supports_full and expected_mixed == CUDAGraphMode.FULL:
        expected_mixed = CUDAGraphMode.NONE
    assert mixed.cg_mode == expected_mixed
    if not supports_full:
        assert manager._decode_descs == {}


@pytest.mark.parametrize(
    "parallel_config,match",
    [
        (dict(pipeline_parallel_size=2, prefill_context_parallel_size=1), "pipeline parallel"),
        (dict(pipeline_parallel_size=1, prefill_context_parallel_size=2), "prefill context parallelism"),
    ],
)
def test_mrv2_rejects_parallel_modes_at_startup(parallel_config, match):
    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    runner.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(**parallel_config))
    with pytest.raises(NotImplementedError, match=match):
        runner._validate_parallel_support()


def test_model_state_hook_detection_matches_upstream_contract():
    import vllm_omni.worker.omni_model_runner as omni_mr

    upstream_hook = getattr(GPUModelRunner, "_init_model_state", None)
    assert omni_mr._UPSTREAM_HAS_MODEL_STATE_HOOK is (upstream_hook is not None)
    if upstream_hook is None:
        pytest.skip("installed vLLM has no GPUModelRunner._init_model_state")
    else:
        assert list(inspect.signature(upstream_hook).parameters) == ["self"]
        # load_model must reach the hook, directly or through the runner methods it calls.
        reached, pending = set(), ["load_model"]
        while pending:
            name = pending.pop()
            method = vars(GPUModelRunner).get(name)
            if name not in reached and inspect.isfunction(method):
                reached.add(name)
                pending.extend(inspect.unwrap(method).__code__.co_names)
        assert "_init_model_state" in reached


@pytest.mark.parametrize("upstream_hook", [True, False])
def test_load_model_builds_omni_state_through_hook_or_factory_swap(monkeypatch, upstream_hook):
    import vllm.v1.worker.gpu.model_runner as mr
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    import vllm_omni.worker.omni_model_runner as omni_mr

    upstream_factory = mr.init_model_state
    model = SimpleNamespace(logits_vocab_size=7)
    omni_state = object()
    factory_seen_by_load = []
    factory_args = []

    def upstream_load_model(self, *args, **kwargs):
        self.model = model
        factory_seen_by_load.append(mr.init_model_state)
        if upstream_hook:
            self.model_state = self._init_model_state()
        else:
            self.model_state = mr.init_model_state(self.vllm_config, self.model, self.encoder_cache, self.device)
        assert self.vocab_size == self.req_states.vocab_size == 7

    def omni_factory(*args):
        factory_args.append(args)
        return omni_state

    monkeypatch.setattr(omni_mr, "_UPSTREAM_HAS_MODEL_STATE_HOOK", upstream_hook)
    monkeypatch.setattr(GPUModelRunner, "load_model", upstream_load_model)
    monkeypatch.setattr(omni_mr, "init_omni_model_state", omni_factory)
    runner = _make_runner()
    vllm_config, encoder_cache, device = object(), object(), torch.device("cpu")
    runner.vllm_config, runner.encoder_cache, runner.device = vllm_config, encoder_cache, device
    runner.vocab_size = runner.req_states.vocab_size = 10
    runner.supports_mm_inputs = False
    runner.jit_warmup_registry = JitWarmupRegistry(SimpleNamespace())

    runner.load_model()

    assert runner.model_state is omni_state
    assert factory_args == [(vllm_config, model, encoder_cache, device)]
    assert runner.vocab_size == runner.req_states.vocab_size == 7
    assert (factory_seen_by_load[0] is upstream_factory) is upstream_hook
    assert mr.init_model_state is upstream_factory


def test_load_model_factory_swap_is_restored_when_loading_fails(monkeypatch):
    import vllm.v1.worker.gpu.model_runner as mr
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    import vllm_omni.worker.omni_model_runner as omni_mr

    upstream_factory = mr.init_model_state

    def failing_load_model(self, *args, **kwargs):
        raise RuntimeError("load failed")

    monkeypatch.setattr(omni_mr, "_UPSTREAM_HAS_MODEL_STATE_HOOK", False)
    monkeypatch.setattr(GPUModelRunner, "load_model", failing_load_model)
    runner = _make_runner()
    runner.jit_warmup_registry = JitWarmupRegistry(SimpleNamespace())

    with pytest.raises(RuntimeError, match="load failed"):
        runner.load_model()
    assert mr.init_model_state is upstream_factory


@pytest.mark.parametrize(
    "flag,expect_omni",
    [(None, False), ("has_preprocess", True), ("has_postprocess", True), ("have_multimodal_outputs", True)],
)
def test_init_model_state_factory_dispatches_omni_only(monkeypatch, flag, expect_omni):
    upstream = MagicMock(return_value=object())
    monkeypatch.setattr("vllm_omni.worker.model_states._upstream_init_model_state", upstream)
    monkeypatch.setattr(OmniModelState, "__init__", lambda *args: None)
    cfg = SimpleNamespace(model_config=SimpleNamespace(architectures=["CustomModel"]))
    model = SimpleNamespace(**({flag: True} if flag else {}))
    state = init_omni_model_state(cfg, model, None, torch.device("cpu"))

    if expect_omni:
        assert isinstance(state, OmniModelState)
        upstream.assert_not_called()
    else:
        upstream.assert_called_once()
        assert state is upstream.return_value


@pytest.mark.parametrize("omni_stage", [False, True])
@pytest.mark.parametrize("specialized", [False, True])
def test_auxiliary_default_state_has_omni_lifecycle_but_preserves_upstream_states(monkeypatch, omni_stage, specialized):
    class SpecializedState(DefaultModelState):
        pass

    state_cls = SpecializedState if specialized else DefaultModelState
    upstream_state = object.__new__(state_cls)
    monkeypatch.setattr("vllm_omni.worker.model_states._upstream_init_model_state", lambda *_args: upstream_state)
    monkeypatch.setattr(OmniModelState, "__init__", lambda *_args: None)
    model_config = object.__new__(OmniModelConfig) if omni_stage else SimpleNamespace()
    state = init_omni_model_state(
        SimpleNamespace(model_config=model_config), SimpleNamespace(), None, torch.device("cpu")
    )
    if omni_stage and not specialized:
        assert isinstance(state, OmniModelState)
        assert callable(state.run_preprocess)
        assert callable(state.postprocess_model_output)
    else:
        assert state is upstream_state


@pytest.mark.parametrize("lifecycle", [False, True])
def test_hybrid_omni_stage_keeps_recurrent_state_and_omni_lifecycle(monkeypatch, lifecycle):
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    from vllm_omni.worker.model_states.omni_mamba_hybrid import OmniMambaHybridModelState

    class HybridConfig(OmniModelConfig):
        is_hybrid = True

    upstream = MagicMock(side_effect=AssertionError("hybrid Omni stage used the upstream state"))
    monkeypatch.setattr("vllm_omni.worker.model_states._upstream_init_model_state", upstream)
    monkeypatch.setattr(OmniMambaHybridModelState, "__init__", lambda *_args: None)
    model = SimpleNamespace(**({"have_multimodal_outputs": True} if lifecycle else {}))
    state = init_omni_model_state(
        SimpleNamespace(model_config=object.__new__(HybridConfig)), model, None, torch.device("cpu")
    )
    assert isinstance(state, OmniModelState) and isinstance(state, MambaHybridModelState)
    mro = type(state).__mro__
    # Omni hooks wrap the hybrid state's add_request/prepare_attn via super().
    assert mro.index(OmniModelState) < mro.index(MambaHybridModelState) < mro.index(DefaultModelState)
    assert callable(state.run_preprocess) and callable(state.postprocess_state)


def test_hybrid_model_keeps_its_mrv2_state_factory():
    """Drama 3 is hybrid and owns create_mrv2_model_state.

    The generic hybrid state has no Ascend attention metadata, so the NPU
    runner exits before it is ready. The model's factory must win.
    """
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    class HybridConfig(OmniModelConfig):
        is_hybrid = True

    class DramaState(ModelState):
        uses_ascend_attn_metadata = True

        def prepare_inputs_embeds(self, *args, **kwargs):
            raise NotImplementedError

        def prepare_inputs(self, *args, **kwargs):
            raise NotImplementedError

        def prepare_dummy_inputs(self, *args, **kwargs):
            raise NotImplementedError

        def prepare_attn(self, *args, **kwargs):
            raise NotImplementedError

    sentinel = object.__new__(DramaState)
    seen = {}

    class DramaModel:
        have_multimodal_outputs = True

        def create_mrv2_model_state(self, vllm_config, encoder_cache, device):
            seen["device"] = device
            return sentinel

    state = init_omni_model_state(
        SimpleNamespace(model_config=object.__new__(HybridConfig)),
        DramaModel(),
        None,
        torch.device("cpu"),
    )
    assert state is sentinel
    assert seen["device"] == torch.device("cpu")
    assert state.uses_ascend_attn_metadata is True


@pytest.mark.parametrize("remove_by_id", [False, True])
def test_hybrid_state_constructs_and_reuses_request_slots(remove_by_id):
    from vllm_omni.worker.model_states.omni_mamba_hybrid import OmniMambaHybridModelState

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_inputs_embeds_size=lambda: 8,
            dtype=torch.float32,
            max_model_len=32,
            enable_prompt_embeds=False,
            uses_mrope=False,
            # The pin's DefaultModelState probes multimodal admission here
            # (upstream #65996); disabled keeps mm_prefix_ranges unset.
            supports_multimodal_inputs=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=16),
        cache_config=SimpleNamespace(mamba_cache_mode="none", use_kda_recoverssm=False, enable_prefix_caching=False),
        # The pin's VllmConfig grew this top-level field; the pin's
        # MambaHybridModelState reads it unconditionally in __init__.
        use_flashinfer_replayssm=False,
        use_replayssm_trackers=False,
        # The pin's MambaHybridModelState sizes its accepted-token batch from
        # this VllmConfig property; 0 is its value without a speculative config.
        num_spec_tokens_for_verification=0,
    )
    # Exercise both real parent constructors and their lifecycle methods.
    state = OmniMambaHybridModelState(config, torch.nn.Linear(8, 8), None, torch.device("cpu"))
    for index, req_id in enumerate(("finished", "peer")):
        state.add_request(index, SimpleNamespace(req_id=req_id, mm_features=[]))
    state.num_accepted_tokens_gpu.copy_(torch.tensor([7, 3], dtype=torch.int32))
    state.intermediate_buffer.buffers[0]["old_audio"] = torch.ones(4)
    state.remove_request("finished" if remove_by_id else 0)
    assert state.intermediate_buffer.buffers[0] == {}
    assert state.intermediate_buffer.req_id_to_index == {"peer": 1}
    state.add_request(0, SimpleNamespace(req_id="replacement", mm_features=[]))
    state.apply_staged_writes()
    assert state.num_accepted_tokens_gpu.tolist() == [1, 3]
    assert state.intermediate_buffer.buffers == [{"req_id": "replacement"}, {"req_id": "peer"}]
    assert state.intermediate_buffer.req_id_to_index == {"replacement": 0, "peer": 1}


def test_encoder_only_omni_stage_keeps_encoder_state_and_omni_lifecycle(monkeypatch):
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState

    from vllm_omni.worker.model_states.omni_encoder_only import OmniEncoderOnlyModelState

    enc_layer = object.__new__(Attention)
    enc_layer.attn_type = AttentionType.ENCODER_ONLY

    class EncoderOnlyConfig(OmniModelConfig):
        is_hybrid = False
        enable_prompt_embeds = False

    model_config = object.__new__(EncoderOnlyConfig)
    vllm_config = SimpleNamespace(
        model_config=model_config,
        compilation_config=SimpleNamespace(static_forward_context={"encoder.attn": enc_layer}),
    )
    upstream = MagicMock(side_effect=AssertionError("encoder-only Omni stage used the upstream state"))
    monkeypatch.setattr("vllm_omni.worker.model_states._upstream_init_model_state", upstream)
    monkeypatch.setattr(OmniEncoderOnlyModelState, "__init__", lambda *_args: None)
    model = SimpleNamespace()
    state = init_omni_model_state(vllm_config, model, None, torch.device("cpu"))
    assert isinstance(state, OmniModelState) and isinstance(state, EncoderOnlyModelState)
    mro = type(state).__mro__
    assert mro.index(OmniModelState) < mro.index(EncoderOnlyModelState) < mro.index(DefaultModelState)
    assert callable(state.run_preprocess) and callable(state.run_postprocess)
    assert callable(state.get_additional_cg_support)
    assert state.supports_prompt_embeds is False


@pytest.mark.parametrize("remove_by_id", [False, True])
def test_encoder_only_state_constructs_and_cleans_request_state(remove_by_id):
    from vllm_omni.worker.model_states.omni_encoder_only import OmniEncoderOnlyModelState

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_inputs_embeds_size=lambda: 8,
            dtype=torch.float32,
            max_model_len=32,
            enable_prompt_embeds=False,
            uses_mrope=False,
            # The pin's DefaultModelState probes multimodal admission here
            # (upstream #65996); disabled keeps mm_prefix_ranges unset.
            supports_multimodal_inputs=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=16),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=16),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    state = OmniEncoderOnlyModelState(config, torch.nn.Linear(8, 8), None, torch.device("cpu"))
    for index, req_id in enumerate(("finished", "peer")):
        state.add_request(
            index,
            SimpleNamespace(
                req_id=req_id,
                mm_features=[],
                prompt_token_ids=[1, 2, 3, 4],
                pooling_params=SimpleNamespace(extra_kwargs={"compressed_token_type_ids": (1, 3)}),
            ),
        )
    assert set(state.token_type_ids) == {"finished", "peer"}
    state.remove_request("finished" if remove_by_id else 0)
    assert state.intermediate_buffer.buffers[0] == {}
    assert state.intermediate_buffer.req_id_to_index == {"peer": 1}
    assert set(state.token_type_ids) == {"peer"}


def test_finish_requests_notifies_model_and_cleans_only_known_slots(monkeypatch):
    runner = _make_runner()
    calls = []
    runner.model = SimpleNamespace(on_requests_finished=lambda ids: calls.append(set(ids)))
    runner.model_state = MagicMock()
    monkeypatch.setattr(GPUModelRunner, "finish_requests", lambda *args: None)
    runner.finish_requests(SimpleNamespace(finished_req_ids={"released"}, preempted_req_ids={"r1"}))
    assert calls == [{"released"}]
    assert sorted(c.args[0] for c in runner.model_state.remove_request.call_args_list) == [0]


@pytest.mark.parametrize("inherits_omni_state", [False, True])
def test_duplex_park_preserves_default_preemption_callback(mocker, monkeypatch, inherits_omni_state):
    runner = _make_runner()
    state = object.__new__(OmniModelState) if inherits_omni_state else SimpleNamespace()
    state.on_request_preempted = mocker.Mock()
    state.remove_request = mocker.Mock()
    runner.model_state = state
    monkeypatch.setattr(GPUModelRunner, "finish_requests", lambda *args: None)
    runner.finish_requests(
        SimpleNamespace(finished_req_ids=set(), preempted_req_ids={"r1"}, parked_duplex_req_ids={"r1"})
    )
    state.on_request_preempted.assert_called_once_with("r1", 0)
    state.remove_request.assert_called_once_with(0)


def test_finish_requests_passes_scheduler_decisions_before_freeing_finished_requests(monkeypatch):
    """The model reads the step's scheduler decisions while finished requests' state still exists."""
    from vllm_omni.core.sched.window_policy import WindowOperation

    runner = _make_runner()
    calls = []
    runner.model = SimpleNamespace(
        on_scheduler_output=lambda output: calls.append(("decisions", output.duplex_carry_ops)),
        on_requests_finished=lambda ids: calls.append(("finished", set(ids))),
    )
    keep = WindowOperation("keep", "s", "r")
    hand = WindowOperation("hand", "s", "next")
    runner._mm_rng_state = SimpleNamespace(discard=lambda rid: calls.append(("discard_rng", rid)))
    runner.model_state = MagicMock()
    monkeypatch.setattr(GPUModelRunner, "finish_requests", lambda *args: None)

    runner.finish_requests(SimpleNamespace(finished_req_ids={"r"}, preempted_req_ids=set(), duplex_carry_ops=[keep]))
    runner.finish_requests(SimpleNamespace(finished_req_ids=set(), preempted_req_ids=set(), duplex_carry_ops=[hand]))

    assert calls == [("decisions", [keep]), ("discard_rng", "r"), ("finished", {"r"}), ("decisions", [hand])]


def test_aux_hidden_state_contract_uses_tuple_slot_not_structured_output():
    runner = _make_runner()
    runner.model = SimpleNamespace(have_multimodal_outputs=True)
    runner.use_aux_hidden_state_outputs = True

    runner._configure_cudagraph_output_contract()

    assert runner._model_has_structured_output is True
    assert runner._model_returns_tuple is False
    assert runner._aux_hidden_state_contract_conflicts() is False

    runner.model = SimpleNamespace(_returns_tuple=True)
    runner._configure_cudagraph_output_contract()

    assert runner._model_returns_tuple is True
    assert runner._aux_hidden_state_contract_conflicts() is True


@pytest.mark.parametrize("stage,declared", [("thinker", False), ("custom_ar", True)])
def test_capture_contract_uses_model_declaration(stage, declared):
    runner = _make_runner()
    runner.model = SimpleNamespace(model_stage=stage, _returns_tuple=declared, mrv2_forward_returns_native_aux=True)
    runner._configure_cudagraph_output_contract()
    assert runner._model_has_structured_output is declared
    assert runner._exclude_full_graph is declared
    assert runner._full_graph_aux_outputs is False


@pytest.mark.parametrize(
    ("stage", "returns_aux"),
    [("llm", False), ("tts", False), ("llm", True)],
)
def test_minicpmo_capture_contract(stage, returns_aux):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import (
        MiniCPMO45OmniForConditionalGeneration,
    )

    model = MiniCPMO45OmniForConditionalGeneration.__new__(MiniCPMO45OmniForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.model_stage = stage
    model._returns_aux_hidden_states = returns_aux
    model.have_multimodal_outputs = True
    assert model.mrv2_forward_returns_tensor is (stage == "tts" or not returns_aux)
    assert model.mrv2_forward_returns_native_aux is (stage == "llm" and returns_aux)

    runner = _make_runner()
    runner.model = model
    runner._configure_cudagraph_output_contract()

    assert runner._model_has_structured_output is False
    assert runner._exclude_full_graph is False


def _make_graph_contract_model(architecture, stage):
    from vllm_omni.model_executor.models.registry import OmniModelRegistry

    model_cls = OmniModelRegistry.models[architecture].load_model_cls()
    model = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(model)
    model.have_multimodal_outputs = True
    if stage is not None:
        model.model_stage = stage
    return model


@pytest.mark.parametrize(
    ("architecture", "stage"),
    [
        ("BreezeForConditionalGeneration", None),
        ("HiggsAudioV3TalkerForConditionalGeneration", None),
        ("Ming3TTSForConditionalGeneration", "llm"),
        ("MiniMaxMusic3TalkerForConditionalGeneration", None),
        ("MossTTSDelayModel", None),
        ("MossTTSLocalModel", None),
        ("VoxtralTTSForConditionalGeneration", "audio_generation"),
    ],
)
def test_tensor_returning_model_preserves_mrv2_full_capture(architecture, stage, monkeypatch):
    model = _make_graph_contract_model(architecture, stage)

    runner = _make_runner()
    runner.model = model
    runner._configure_cudagraph_output_contract()
    assert not runner._model_has_structured_output
    assert not runner._exclude_full_graph
    full = BatchExecutionDescriptor(CUDAGraphMode.FULL, 1, 1)
    runner.cudagraph_manager = SimpleNamespace(
        _capture_descs={CUDAGraphMode.FULL: [full]},
        _candidates={(1, 0): [full]},
        _decode_descs={1: full},
    )

    def capture(self, *, profile_only):
        assert self.cudagraph_manager._capture_descs[CUDAGraphMode.FULL] == [full]
        assert self.cudagraph_manager._candidates[(1, 0)] == [full]
        assert self.cudagraph_manager._decode_descs[1] == full
        return 0

    monkeypatch.setattr(GPUModelRunner, "capture_model", capture)
    assert runner.capture_model(profile_only=True) == 0


@pytest.mark.parametrize(
    ("architecture", "stage"),
    [
        ("Ming3TTSForConditionalGeneration", "audio_vae"),
        ("VoxtralTTSForConditionalGeneration", "audio_tokenizer"),
    ],
)
def test_tensor_return_contract_excludes_structured_decoder_stages(architecture, stage):
    model = _make_graph_contract_model(architecture, stage)

    runner = _make_runner()
    runner.model = model
    runner._configure_cudagraph_output_contract()

    assert runner._exclude_full_graph


def _aux_output(num_tokens):
    hidden = torch.arange(num_tokens * 2, dtype=torch.float32).reshape(num_tokens, 2)
    return hidden, {"hidden_states": {"layers": {0: hidden + 1, 24: hidden + 2}}}


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
@pytest.mark.parametrize("consumer", ["prefix_cache", "async_output"])
def test_capture_aux_contract_preserves_payload(mode, consumer):
    from vllm_omni.data_entry_keys import flatten_payload
    from vllm_omni.worker.omni_ar_model_runner import _async_copy_mm

    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    runner.model = SimpleNamespace(_returns_tuple=True, supports_mrv2_full_graph_aux_outputs=True)
    runner._configure_cudagraph_output_contract()
    assert runner._full_graph_aux_outputs and not runner._exclude_full_graph

    calls = []

    def forward(num_tokens=3):
        calls.append(num_tokens)
        return _aux_output(num_tokens)

    runner.model.forward = forward
    original_forward = runner.model.forward
    runner.use_aux_hidden_state_outputs = False
    full = SimpleNamespace(cg_mode=CUDAGraphMode.FULL)
    runner.cudagraph_manager = SimpleNamespace(_capture_descs={CUDAGraphMode.FULL: [full]}, _candidates={})
    runner.model_state = SimpleNamespace()
    captured = {}

    def capture(_self, *, profile_only=False):
        assert runner.use_aux_hidden_state_outputs is True
        context = ForwardContext({}, {}, {}, cudagraph_runtime_mode=mode)
        with override_forward_context(context):
            captured["output"] = runner.model.forward(4)
            # Native buffers consume leaves for NONE warmup and FULL capture;
            # PIECEWISE retains its output and replays it directly.
            if mode != CUDAGraphMode.PIECEWISE:
                assert [tuple(leaf.shape) for leaf in captured["output"][1]] == [(4, 2), (4, 2)]
            runner.model.forward(2)  # smaller capture, same structure
        return 1

    with patch.object(GPUModelRunner, "capture_model", capture):
        assert runner.capture_model() == 1
    assert runner.model.forward is original_forward and runner.use_aux_hidden_state_outputs is False
    assert runner.cudagraph_manager._capture_descs == {CUDAGraphMode.FULL: [full]}  # FULL kept

    output = captured["output"]
    hidden, aux = output if mode == CUDAGraphMode.PIECEWISE else runner._split_fullgraph_output(output)
    if consumer == "async_output":
        aux = _async_copy_mm(aux, pin_memory=False)
    flat = flatten_payload(aux)
    reference_hidden, reference_aux = _aux_output(4)
    assert torch.equal(hidden, reference_hidden)
    assert set(aux["hidden_states"]["layers"]) == {0, 24}
    assert torch.equal(aux["hidden_states"]["layers"][24], reference_aux["hidden_states"]["layers"][24])
    assert torch.equal(flat["hidden_states.layer_0"], reference_aux["hidden_states"]["layers"][0])


@pytest.mark.parametrize(
    "aux",
    [
        {},  # no leaves
        {"layers": {0: torch.zeros(5, 2)}},  # leaf not on the token axis
        {"layers": {0: 1.0}},  # non-tensor leaf
    ],
)
def test_full_graph_aux_contract_rejects_invalid_outputs(aux):
    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    runner.model = SimpleNamespace(_returns_tuple=True, supports_mrv2_full_graph_aux_outputs=True)
    runner._configure_cudagraph_output_contract()
    with pytest.raises(RuntimeError, match="supports_mrv2_full_graph_aux_outputs"):
        runner._flatten_capture_aux_output((torch.zeros(3, 2), aux))


def test_full_graph_aux_contract_rejects_structure_change():
    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    runner.model = SimpleNamespace(_returns_tuple=True, supports_mrv2_full_graph_aux_outputs=True)
    runner._configure_cudagraph_output_contract()
    runner._flatten_capture_aux_output((torch.zeros(3, 2), {"layers": {0: torch.zeros(3, 2)}}))
    with pytest.raises(RuntimeError, match="structure changed"):
        runner._flatten_capture_aux_output((torch.zeros(3, 2), {"layers": {1: torch.zeros(3, 2)}}))


def test_full_graph_output_without_contract_is_hidden_only():
    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    hidden = torch.ones(2, 2)
    assert runner._split_fullgraph_output(hidden) == (hidden, None)


@pytest.mark.parametrize(
    "runner_kind,omni_aux_outputs",
    [("gpu", False), ("ar", False), ("generation", False), ("gpu", True), ("ar", True)],
)
@pytest.mark.parametrize("randomize_inputs", [False, True])
@pytest.mark.parametrize("is_profile", [False, True])
def test_dummy_forward_uses_upstream_execution_state(
    runner_kind, omni_aux_outputs, randomize_inputs, is_profile, monkeypatch
):
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import ExecuteModelState

    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner
    from vllm_omni.worker.omni_generation_model_runner import OmniGenerationModelRunner

    runner_cls = {"gpu": OmniGPUModelRunner, "ar": OmniARModelRunner, "generation": OmniGenerationModelRunner}[
        runner_kind
    ]
    runner = object.__new__(runner_cls)
    if runner_kind == "generation":
        # __new__ bypasses initialization; model an idle step before this dummy.
        runner._prev_step_idle = True
    runner._staged_writes = staged_writes.StagedWrites()
    hidden = torch.ones(1, 2)
    aux_hidden = [hidden + 1, hidden + 2] if omni_aux_outputs else None
    # These are Omni-owned tuples, not the drafter's outer target-layer tuple.
    runner.use_aux_hidden_state_outputs = False
    if runner_kind != "generation":
        runner._last_aux_output = [torch.full_like(hidden, -99)]
    runner.model = MagicMock(
        return_value=OmniOutput(text_hidden_states=hidden, multimodal_outputs={})
        if runner_kind == "generation"
        else (hidden, aux_hidden)
        if omni_aux_outputs
        else hidden
    )
    runner._dummy_hidden = hidden
    runner.model.requires_request_ids = False
    runner.model_config = SimpleNamespace()
    runner.vllm_config = SimpleNamespace()
    runner.req_states = SimpleNamespace()
    runner.model_state = MagicMock()
    runner.model_state.prepare_inputs.return_value = {}
    runner._omni_data_plane = object()
    runner.supports_mm_inputs = False
    runner.vocab_size = 32
    runner.lora_config = None
    runner.is_encoder_decoder = False
    runner.eplb = MagicMock()
    runner.kv_connector = MagicMock()
    runner.pcp_manager = None
    runner.input_buffers = object()
    runner.kv_cache_config = object()
    runner.attn_groups = []
    input_batch = SimpleNamespace(
        input_ids=torch.tensor([1]),
        positions=torch.tensor([0]),
        num_tokens=1,
        num_tokens_after_padding=1,
        is_padding=None,
    )
    runner.prepare_dummy_attn = MagicMock(return_value=((), torch.empty(0)))
    runner.gather_batch_req_state = MagicMock(return_value=(None, 1))
    batch_desc = SimpleNamespace(
        cg_mode=CUDAGraphMode.NONE, num_reqs=1, num_tokens=1, num_active_loras=0, max_query_len=1
    )
    runner._dispatch_batch_descriptor = MagicMock(return_value=(batch_desc, None))
    make_dummy = MagicMock(return_value=input_batch)
    monkeypatch.setattr(InputBatch, "make_dummy", make_dummy)
    platform_dummy = MagicMock(wraps=runner._make_dummy_input_batch)
    monkeypatch.setattr(runner, "_make_dummy_input_batch", platform_dummy)
    randomized = []

    def randomize(tensor, low, high):
        randomized.append((low, high))
        return tensor.fill_(7)

    monkeypatch.setattr(torch.Tensor, "random_", randomize)
    monkeypatch.setattr("vllm_omni.worker.omni_model_runner.build_slot_mappings_by_layer", lambda *args: {})
    platform_context = MagicMock(return_value=nullcontext())
    monkeypatch.setattr(runner, "_forward_context", platform_context)
    scheduled = SchedulerOutput.make_empty()
    scheduled.num_scheduled_tokens = {"_dummy_req_0": 1}
    scheduled.total_num_scheduled_tokens = 1

    # Upstream _dummy_run always supplies valid_dummy_state_slots, and the
    # result must use the real upstream constructor rather than a mocked state.
    assert (
        runner.execute_model(
            scheduled,
            dummy_run=True,
            valid_dummy_state_slots=True,
            randomize_inputs=randomize_inputs,
            is_profile=is_profile,
        )
        is None
    )
    platform_dummy.assert_called_once()
    platform_context.assert_called_once()
    assert make_dummy.call_args.kwargs["is_padding"] is not is_profile
    should_randomize = randomize_inputs and runner_kind != "generation"
    assert randomized == ([(0, 32)] if should_randomize else [])
    assert input_batch.input_ids.tolist() == ([7] if should_randomize else [1])
    assert isinstance(runner.execute_model_state, ExecuteModelState)
    assert runner.execute_model_state.input_batch is input_batch
    assert runner.execute_model_state.cudagraph_stats is None
    assert runner.execute_model_state.aux_hidden_states is None
    if runner_kind != "generation":
        assert runner._last_aux_output is aux_hidden
    if runner_kind == "generation":
        assert not runner._prev_step_idle
    else:
        runner.prepare_dummy_attn.assert_called_once_with(input_batch, True)
    if omni_aux_outputs:
        runner.model.return_value = hidden
        runner.execute_model(scheduled, dummy_run=True, valid_dummy_state_slots=True)
        assert runner._last_aux_output is None
        assert runner.execute_model_state.aux_hidden_states is None


@pytest.mark.parametrize("cg_mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_drafter_target_layers_reach_execute_state(cg_mode, monkeypatch):
    """Layers a drafter reads leave the forward tuple; the Omni aux slot stays empty."""
    from vllm.v1.worker.gpu.input_batch import InputBatch

    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    hidden, aux = torch.ones(1, 2), [torch.full((1, 2), 3.0)]
    runner.model = MagicMock(return_value=(hidden, aux))
    runner.cudagraph_manager = MagicMock()
    runner.cudagraph_manager.run_fullgraph.return_value = (hidden, aux)
    # This separate test enables the drafter tuple, unlike Omni-owned aux above.
    runner.use_aux_hidden_state_outputs = True
    runner.pcp_manager = None
    runner.model_config = SimpleNamespace()
    runner.vllm_config = SimpleNamespace()
    runner.req_states = SimpleNamespace()
    runner.model_state = MagicMock()
    runner.model_state.prepare_inputs.return_value = {}
    runner._omni_data_plane = object()
    runner.supports_mm_inputs = False
    runner.lora_config = None
    runner.is_encoder_decoder = False
    runner.eplb = MagicMock()
    runner.kv_connector = MagicMock()
    runner.input_buffers = object()
    runner.kv_cache_config = object()
    runner.attn_groups = []
    input_batch = SimpleNamespace(
        input_ids=torch.tensor([1]),
        positions=torch.tensor([0]),
        num_tokens=1,
        num_tokens_after_padding=1,
        is_padding=None,
    )
    monkeypatch.setattr(InputBatch, "make_dummy", MagicMock(return_value=input_batch))
    runner.prepare_dummy_attn = MagicMock(return_value=((), torch.empty(0)))
    runner.gather_batch_req_state = MagicMock(return_value=(None, 1))
    batch_desc = SimpleNamespace(cg_mode=cg_mode, num_reqs=1, num_tokens=1, num_active_loras=0, max_query_len=1)
    runner._dispatch_batch_descriptor = MagicMock(return_value=(batch_desc, None))
    monkeypatch.setattr("vllm_omni.worker.omni_model_runner.build_slot_mappings_by_layer", lambda *args: {})
    monkeypatch.setattr("vllm_omni.worker.omni_model_runner.set_forward_context", lambda *args, **kwargs: nullcontext())
    scheduled = SchedulerOutput.make_empty()
    scheduled.num_scheduled_tokens = {"_dummy_req_0": 1}
    scheduled.total_num_scheduled_tokens = 1

    runner.execute_model(scheduled, dummy_run=True, valid_dummy_state_slots=True)

    assert runner.execute_model_state.hidden_states is hidden
    assert runner.execute_model_state.aux_hidden_states is aux
    assert runner._last_aux_output is None
    if cg_mode == CUDAGraphMode.FULL:
        runner.model.assert_not_called()
    else:
        runner.cudagraph_manager.run_fullgraph.assert_not_called()

    previous_state = runner.execute_model_state
    current_aux = [aux[0] + 1]
    runner.model.return_value = (hidden, current_aux)
    runner.cudagraph_manager.run_fullgraph.return_value = (hidden, current_aux)
    runner.execute_model(scheduled, dummy_run=True, valid_dummy_state_slots=True)
    assert runner.execute_model_state.aux_hidden_states is current_aux
    assert runner._last_aux_output is None
    assert previous_state.aux_hidden_states is aux


class _StopAfterLoraActivationError(Exception):
    """Ends the step at LoRA activation; the forward after it needs a GPU."""


@pytest.mark.parametrize(("num_drafts", "expected_prompt_mapping"), [(0, (7, 0)), (1, (7, 7, 0))])
def test_real_step_activates_loras_per_token_and_logits_row(num_drafts, expected_prompt_mapping):
    """A real step builds its LoRA mappings with vLLM's LoraState signature, per token and per logits row."""
    runner = object.__new__(OmniGPUModelRunner)
    runner._staged_writes = staged_writes.StagedWrites()
    for name in ("_prepare_native_data_plane", "finish_requests", "free_states", "add_requests", "update_requests"):
        setattr(runner, name, lambda *_args: None)
    runner._sync_native_data_plane_payloads = lambda *_args: None
    runner.block_tables = MagicMock(spec=BlockTables)
    # No model hooks: no duplex re-anchor and no runner-assisted attention request.
    runner.model = object()
    runner.aux_output_connector = None
    # Encoder payload updates are disabled in this fixture.
    runner.encoder_cache = None
    runner.is_encoder_decoder = False
    runner.lora_config = MagicMock(spec=LoRAConfig)
    runner.lora_state = LoraState(max_num_reqs=4)
    adapter = LoRARequest("adapter", 7, "/unused")
    runner.lora_state.add_request("with-adapter", 0, adapter)
    runner.lora_state.add_request("base", 1, None)
    runner.gather_batch_req_state = MagicMock(return_value=(SimpleNamespace(has_prefill=True), None))
    runner._adjust_dispatch_token_count = lambda _state, num_toks, max_query_len: (num_toks, max_query_len)
    batch_desc = BatchExecutionDescriptor(
        CUDAGraphMode.NONE, num_tokens=4, num_reqs=2, max_query_len=3, num_active_loras=1
    )
    runner._dispatch_batch_descriptor = MagicMock(return_value=(batch_desc, None))
    # The first request schedules three tokens; each draft token adds a logits row.
    input_batch = MagicMock(spec=InputBatch)
    input_batch.req_ids = ["with-adapter", "base"]
    input_batch.idx_mapping_np = np.array([0, 1], dtype=np.intp)
    input_batch.num_scheduled_tokens = np.array([3, 1], dtype=np.int32)
    input_batch.cu_num_logits_np = np.cumsum([0, 1 + num_drafts, 1], dtype=np.int32)
    runner.prepare_inputs = MagicMock(return_value=input_batch)
    runner.prepare_attn = MagicMock(return_value=(None, None))
    runner.model_state = MagicMock()
    runner.kv_cache_config = None
    runner.req_states = MagicMock()
    runner._set_active_loras = MagicMock(side_effect=_StopAfterLoraActivationError)
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"with-adapter": 3, "base": 1}
    scheduler_output.total_num_scheduled_tokens = 4
    scheduler_output.scheduled_spec_decode_tokens = {"with-adapter": [11] * num_drafts} if num_drafts else {}

    with pytest.raises(_StopAfterLoraActivationError):
        runner.execute_model(scheduler_output)

    prompt_mapping, token_mapping, active = runner._set_active_loras.call_args.args
    assert tuple(int(i) for i in prompt_mapping) == expected_prompt_mapping
    assert tuple(int(i) for i in token_mapping) == (7, 7, 7, 0)
    assert active == {adapter}


class _FixedSignatureModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, input_ids, positions, inputs_embeds=None, intermediate_tensors=None):
        self.calls += 1
        return input_ids.float() + positions


class _VarKwargsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen: dict[str, Any] | None = None

    def forward(self, input_ids, positions, **kwargs):
        self.seen = kwargs
        return input_ids


def _legacy_runner(model: torch.nn.Module, *, native: bool) -> OmniGPUModelRunner:
    runner = object.__new__(OmniGPUModelRunner)
    runner.model = model
    runner.sampler = object()
    runner._omni_data_plane = object() if native else None
    return runner


def _legacy_inputs() -> tuple[dict[str, Any], SimpleNamespace]:
    batch = SimpleNamespace(logits_indices=torch.tensor([1]))
    model_inputs = {
        "input_ids": torch.tensor([2, 5]),
        "positions": torch.tensor([0, 1]),
        "inputs_embeds": None,
        "intermediate_tensors": None,
    }
    return model_inputs, batch


def test_legacy_inputs_are_filtered_before_any_dispatch_path():
    """PIECEWISE replay and the K-step loop call self.model directly.

    Both bypass _call_model, so the filter has to happen where the keys are
    injected. Feeding the assembled dict straight to the model is what
    CudaGraphManager.run_pw_graph's default path does.
    """
    model = _FixedSignatureModel()
    runner = _legacy_runner(model, native=False)
    model_inputs, batch = _legacy_inputs()

    runner._add_legacy_forward_inputs(model_inputs, batch)
    assert not ({"sampling_metadata", "logits_index", "sampler"} & set(model_inputs))

    output = model(**model_inputs)
    torch.testing.assert_close(output, torch.tensor([2.0, 6.0]))
    assert model.calls == 1


def test_legacy_inputs_are_kept_for_var_kwargs_model():
    model = _VarKwargsModel()
    runner = _legacy_runner(model, native=False)
    model_inputs, batch = _legacy_inputs()

    runner._add_legacy_forward_inputs(model_inputs, batch)
    model(**model_inputs)

    assert model.seen is not None
    assert {"sampling_metadata", "logits_index", "sampler"} <= set(model.seen)


def test_native_plane_never_injects_legacy_inputs():
    model = _VarKwargsModel()
    runner = _legacy_runner(model, native=True)
    model_inputs, batch = _legacy_inputs()

    runner._add_legacy_forward_inputs(model_inputs, batch)
    model(**model_inputs)

    assert model.seen is not None
    assert not ({"sampling_metadata", "logits_index", "sampler"} & set(model.seen))


def test_caller_supplied_inputs_are_never_filtered():
    """The filter covers only the three injected keys, not model-state inputs."""
    model = _FixedSignatureModel()
    runner = _legacy_runner(model, native=False)
    model_inputs, batch = _legacy_inputs()

    runner._add_legacy_forward_inputs(model_inputs, batch)

    assert set(model_inputs) == {"input_ids", "positions", "inputs_embeds", "intermediate_tensors"}


def test_forward_descriptor_that_raises_keeps_previous_behaviour():
    """A raising descriptor must not break the call; fall back to passing all."""

    class _RaisingForwardModel(torch.nn.Module):
        @property
        def forward(self):
            raise TypeError("forward is not inspectable here")

    model = _RaisingForwardModel()
    runner = _legacy_runner(model, native=False)
    model_inputs, batch = _legacy_inputs()

    runner._add_legacy_forward_inputs(model_inputs, batch)

    assert {"sampling_metadata", "logits_index", "sampler"} <= set(model_inputs)


@pytest.mark.parametrize("exc", [TypeError("not inspectable"), ValueError("bad sig"), RuntimeError("descriptor")])
def test_any_descriptor_failure_falls_back_instead_of_propagating(exc):
    """A probe failure must never escape and break the first forward.

    A descriptor can raise any exception type, not just the two inspect uses
    for unreadable signatures, so the fallback has to be unconditional.
    """

    class _RaisingForwardModel(torch.nn.Module):
        @property
        def forward(self):
            raise exc

    runner = _legacy_runner(_RaisingForwardModel(), native=False)
    model_inputs, batch = _legacy_inputs()

    runner._add_legacy_forward_inputs(model_inputs, batch)

    assert {"sampling_metadata", "logits_index", "sampler"} <= set(model_inputs)


def test_call_model_filters_model_state_keys_for_a_fixed_forward():
    """The model state adds keys a fixed core-style forward() cannot bind.

    ``_call_model`` is the path that hands the assembled dict to the model, so
    it has to drop anything the signature does not accept -- not only the three
    legacy keys. Otherwise model_intermediate_buffer /
    runtime_additional_information / seq_token_counts reach forward() untouched.
    """
    model = _FixedSignatureModel()
    runner = _legacy_runner(model, native=False)
    model_inputs, batch = _legacy_inputs()
    # Exactly what OmniModelState.prepare_inputs contributes.
    model_inputs.update(
        {
            "model_intermediate_buffer": object(),
            "runtime_additional_information": {},
            "seq_token_counts": torch.tensor([2]),
        }
    )

    output = runner._call_model(model_inputs, input_batch=batch, batch_desc=None)

    torch.testing.assert_close(output, torch.tensor([2.0, 6.0]))
    assert model.calls == 1


def test_call_model_passes_model_state_keys_to_a_var_kwargs_forward():
    """The mirror case: a **kwargs forward receives everything, state keys included."""
    model = _VarKwargsModel()
    runner = _legacy_runner(model, native=False)
    model_inputs, batch = _legacy_inputs()
    model_inputs["model_intermediate_buffer"] = object()
    runner._add_legacy_forward_inputs(model_inputs, batch)

    runner._call_model(model_inputs, input_batch=batch, batch_desc=None)

    assert model.seen is not None
    assert "model_intermediate_buffer" in model.seen
    assert {"sampling_metadata", "logits_index", "sampler"} <= set(model.seen)


def test_signature_probe_retries_after_a_temporary_failure(monkeypatch):
    """capture_model swaps in a *args/**kwargs wrapper and restores it afterwards.

    A probe that runs during that window must not cache "accepts everything"
    for the rest of the run, or filtering stays disabled once the real forward
    is back.
    """

    class _Swappable(torch.nn.Module):
        forward_raises = True

        def forward(self, input_ids, positions, inputs_embeds, intermediate_tensors):
            return input_ids

    model = _Swappable()
    runner = _legacy_runner(model, native=False)

    class _Property:
        def __get__(self, obj, objtype=None):
            raise RuntimeError("temporarily uninspectable")

    # Simulate the swap window: forward is uninspectable for one probe.
    with monkeypatch.context() as swap:
        swap.setattr(_Swappable, "forward", _Property())
        runner._resolve_forward_signature()
        assert runner._forward_accepts_var_kwargs is True
        assert runner._forward_signature_resolved is False

    # Restored: the next probe must re-inspect and see the fixed signature.
    runner._resolve_forward_signature()
    assert runner._forward_signature_resolved is True
    assert runner._forward_accepts_var_kwargs is False
    assert "sampling_metadata" not in runner._forward_param_names


class _ExplicitOmniInputsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen: dict[str, Any] | None = None

    def forward(
        self,
        input_ids,
        positions,
        model_intermediate_buffer,
        runtime_additional_information,
        seq_token_counts,
        inputs_embeds=None,
        intermediate_tensors=None,
        sampling_metadata=None,
        logits_index=None,
        sampler=None,
    ):
        self.seen = {
            "model_intermediate_buffer": model_intermediate_buffer,
            "runtime_additional_information": runtime_additional_information,
            "seq_token_counts": seq_token_counts,
            "sampling_metadata": sampling_metadata,
            "logits_index": logits_index,
            "sampler": sampler,
        }
        return input_ids


def _forward_input_state(monkeypatch, model):
    def default_init(self, config, model, encoder_cache, device):
        self.vllm_config = config
        self.scheduler_config = config.scheduler_config
        self.model, self.device, self.dtype = model, device, torch.float32
        self.max_num_tokens, self.supports_mm_inputs = 2, False
        self.rope_state = None
        self.prompt_embeds_state = None

    # Leave Omni initialization, the real input builders and intermediate
    # buffer intact; only avoid constructing upstream device resources.
    monkeypatch.setattr(DefaultModelState, "__init__", default_init)
    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=1))
    state = OmniModelState(config, model, None, torch.device("cpu"))
    state.intermediate_buffer.buffers[0] = {"req_id": "request", "payload": object()}
    return state


def _assembled_state_inputs(state, *, dummy):
    model_inputs, batch = _legacy_inputs()
    batch.num_reqs = 1
    batch.num_tokens_after_padding = 2
    batch.idx_mapping_np = np.array([0], dtype=np.int32)
    batch.num_scheduled_tokens = np.array([2], dtype=np.int32)
    batch.sampling_metadata = object()
    if dummy:
        model_inputs.update(state.prepare_dummy_inputs(1, 2))
    else:
        model_inputs.update(state.prepare_inputs(batch, SimpleNamespace()))
    return model_inputs, batch


@pytest.mark.parametrize("dummy", [False, True], ids=["runtime", "capture"])
@pytest.mark.parametrize("native", [False, True], ids=["legacy", "native"])
@pytest.mark.parametrize("model_cls", [_FixedSignatureModel, _ExplicitOmniInputsModel, _VarKwargsModel])
def test_model_state_inputs_reach_piecewise_dispatch(monkeypatch, model_cls, native, dummy):
    """Exercise real state assembly and the upstream PIECEWISE call boundary."""
    model = model_cls()
    state = _forward_input_state(monkeypatch, model)
    runner = _legacy_runner(model, native=native)
    model_inputs, batch = _assembled_state_inputs(state, dummy=dummy)
    # Capture constructs dummy model inputs in the graph manager, without
    # calling the runner's legacy injection or its eager _call_model filter.
    if not dummy:
        runner._add_legacy_forward_inputs(model_inputs, batch)
    manager = object.__new__(CudaGraphManager)
    manager.use_breakable_cg = False
    output = manager.run_pw_graph(model, model_inputs)

    if model_cls is _FixedSignatureModel:
        torch.testing.assert_close(output, torch.tensor([2.0, 6.0]))
        assert model.calls == 1
    else:
        torch.testing.assert_close(output, model_inputs["input_ids"])
        seen = model.seen
        assert seen is not None
        buffers = seen["model_intermediate_buffer"]
        assert seen["runtime_additional_information"] is buffers
        assert seen["seq_token_counts"] == [2]
        if dummy:
            assert buffers == [{}]
        else:
            assert buffers[0] is state.intermediate_buffer.buffers[0]
        if not dummy and not native:
            assert seen["sampling_metadata"] is batch.sampling_metadata
            assert seen["logits_index"] is batch.logits_indices
            assert seen["sampler"] is runner.sampler
    if dummy or native:
        assert not ({"sampling_metadata", "logits_index", "sampler"} & model_inputs.keys())
    # Restricting forward arguments must not discard request lifecycle data.
    assert state.intermediate_buffer.buffers[0]["req_id"] == "request"


def test_capture_wrapper_keeps_model_state_forward_contract(monkeypatch):
    model = _FixedSignatureModel()
    state = _forward_input_state(monkeypatch, model)
    original_forward = model.forward

    # OmniGPUModelRunner.capture_model temporarily installs this shape of
    # wrapper after constructing ModelState, before its first dummy inputs.
    def capture_forward(*args, **kwargs):
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward", capture_forward)
    model_inputs, _ = _assembled_state_inputs(state, dummy=True)
    manager = object.__new__(CudaGraphManager)
    manager.use_breakable_cg = False
    output = manager.run_pw_graph(model, model_inputs)
    torch.testing.assert_close(output, torch.tensor([2.0, 6.0]))
    assert model.calls == 1


@pytest.mark.parametrize("dummy", [False, True], ids=["runtime", "capture"])
def test_model_state_only_supplies_declared_omni_inputs(monkeypatch, dummy):
    class CountsModel(torch.nn.Module):
        def forward(self, input_ids, positions, *, seq_token_counts, inputs_embeds=None, intermediate_tensors=None):
            assert seq_token_counts == [2]
            return input_ids.float() + positions

    model = CountsModel()
    state = _forward_input_state(monkeypatch, model)
    model_inputs, _ = _assembled_state_inputs(state, dummy=dummy)
    torch.testing.assert_close(model(**model_inputs), torch.tensor([2.0, 6.0]))


@pytest.mark.parametrize("dummy", [False, True], ids=["runtime", "capture"])
def test_uninspectable_model_keeps_model_state_inputs(monkeypatch, dummy):
    model = _VarKwargsModel()
    original_forward = model.forward

    def forward(*args, **kwargs):
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(forward, "__signature__", object(), raising=False)
    monkeypatch.setattr(model, "forward", forward)
    state = _forward_input_state(monkeypatch, model)
    model_inputs, _ = _assembled_state_inputs(state, dummy=dummy)
    model(**model_inputs)
    assert model.seen is not None
    assert model.seen["seq_token_counts"] == [2]
    assert model.seen["runtime_additional_information"] is model.seen["model_intermediate_buffer"]


@pytest.mark.parametrize("dummy", [False, True], ids=["runtime", "capture"])
def test_model_state_keeps_upstream_inputs_outside_its_contract(monkeypatch, dummy):
    state = _forward_input_state(monkeypatch, _FixedSignatureModel())
    sentinel = object()
    method = "prepare_dummy_inputs" if dummy else "prepare_inputs"
    monkeypatch.setattr(DefaultModelState, method, lambda *args: {"upstream_only": sentinel})

    model_inputs, _ = _assembled_state_inputs(state, dummy=dummy)

    # A model-specific upstream state owns this input. The Omni metadata
    # contract must not become a blanket filter of its parent's output.
    assert model_inputs["upstream_only"] is sentinel


def test_model_state_empty_capture_keeps_empty_metadata(monkeypatch):
    model = _VarKwargsModel()
    state = _forward_input_state(monkeypatch, model)
    model_inputs = state.prepare_dummy_inputs(0, 0)

    model(input_ids=torch.empty(0, dtype=torch.long), positions=torch.empty(0), **model_inputs)

    assert model.seen is not None
    assert model.seen["seq_token_counts"] == []
    assert model.seen["model_intermediate_buffer"] == []
    assert model.seen["runtime_additional_information"] is model.seen["model_intermediate_buffer"]
