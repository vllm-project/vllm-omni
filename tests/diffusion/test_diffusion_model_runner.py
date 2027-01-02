# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import logging
import multiprocessing
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_omni.diffusion.worker.diffusion_model_runner as model_runner_module
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.cache.prompt_embed_cache import install_prompt_embed_cache
from vllm_omni.diffusion.data import (
    AttentionConfig,
    AttentionScheduleConfig,
    AttentionSpec,
    DiffusionOutput,
    OmniDiffusionConfig,
    VideoOutputTransportConfig,
)
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.diffusion_kv.model_runner_backend import DiffusionKVModelRunnerBackend
from vllm_omni.diffusion.forward_context import get_forward_context
from vllm_omni.diffusion.forward_context import set_forward_context as real_set_forward_context
from vllm_omni.diffusion.media import (
    DiffusionMediaOutput,
    VideoMediaOutput,
    VideoTensorEncoding,
    VideoTensorLayout,
    VideoTensorSpec,
    VideoValueRange,
)
from vllm_omni.diffusion.mixfusion.scheduling import MixFusionRequestInfo
from vllm_omni.diffusion.models.progress_bar import ProgressBarMixin
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput, NewRequestData
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.input_batch import InputBatch
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch, split_diffusion_output_by_request
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    OmniKVCacheConfig,
    OmniKVTransferManager,
    ReceiveRole,
    _TransferTopoConfig,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.diffusion]


def _shm_runner(scope, runner_stage=1, **connector_options):
    from vllm.config import VllmConfig

    return DiffusionModelRunner(
        Mock(spec=VllmConfig),
        OmniDiffusionConfig(
            stage_id=runner_stage,
            omni_kv_config={
                "stage_id": runner_stage,
                "connector_config": {"type": "SharedMemoryConnector", "wakeup_scope": scope, **connector_options},
            },
        ),
        torch.device("cpu"),
    )


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("stage_id", [1, 2])
@pytest.mark.parametrize(
    "local_rank,sp_rank,visible_at_startup",
    [(0, None, True), (1, None, False), (0, 0, True), (0, 1, False)],
)
def test_synchronous_diffusion_shm_startup_by_rank(
    tmp_path, monkeypatch, stage_id, local_rank, sp_rank, visible_at_startup
):
    monkeypatch.setattr(
        "vllm_omni.distributed.omni_connectors.kv_transfer_manager.get_local_tp_rank", lambda: local_rank
    )
    if sp_rank is not None:
        group = SimpleNamespace(world_size=2, rank_in_group=sp_rank)
        monkeypatch.setattr("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", lambda: group)

    scope = str(tmp_path)
    key = f"{tmp_path.name}-conditioning"
    sender = SharedMemoryConnector({"stage_id": stage_id - 1, "wakeup_scope": scope})
    runner = _shm_runner(scope, stage_id)
    manager = runner.kv_transfer_manager
    assert manager is not None
    from_stage, to_stage = str(stage_id - 1), str(stage_id)
    try:
        if not visible_at_startup:
            assert not sender.put(from_stage, to_stage, key, {"conditioning": 1})[0]
            assert manager.connector is not None
        assert sender.put(from_stage, to_stage, key, {"conditioning": 1})[0]
        assert manager.connector.get(from_stage, to_stage, key)[0] == {"conditioning": 1}
    finally:
        manager.close()
        sender.close()


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("nested_id, expected_id", [(None, 1), (0, 0), (2, 2)])
def test_synchronous_diffusion_shm_runner_stage_fallback(tmp_path, nested_id, expected_id):
    from vllm.config import VllmConfig

    scope = str(tmp_path)
    config = OmniDiffusionConfig(
        stage_id=1,
        omni_kv_config={"connector_config": {"type": "SharedMemoryConnector", "wakeup_scope": scope}},
    )
    if nested_id is not None:
        config.omni_kv_config["stage_id"] = nested_id

    runner = DiffusionModelRunner(Mock(spec=VllmConfig), config, torch.device("cpu"))
    manager = runner.kv_transfer_manager
    assert manager is not None
    src, dst = ("0" if expected_id else "1"), str(expected_id)
    sender = SharedMemoryConnector({"stage_id": int(src), "wakeup_scope": scope})
    key = f"{tmp_path.name}-first"
    try:
        assert sender.put(src, dst, key, {"conditioning": 1})[0]
        assert manager.connector.get(src, dst, key)[0] == {"conditioning": 1}
        assert manager.config.stage_id == expected_id
        if nested_id is None:
            assert manager.recv_stages == ("0", "1")
        assert config.omni_kv_config.get("stage_id") == nested_id
    finally:
        manager.close()
        sender.close()


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("failure", ["factory", "visibility"])
def test_synchronous_diffusion_shm_startup_failure(tmp_path, monkeypatch, failure):
    from vllm_omni.distributed.omni_connectors.factory import OmniConnectorFactory

    if failure == "factory":
        monkeypatch.setattr(OmniConnectorFactory, "create_connector", Mock(side_effect=OSError("unavailable")))
    else:
        invalid_dir = tmp_path / "not-a-directory"
        invalid_dir.touch()
        monkeypatch.setattr(SharedMemoryConnector, "shm_directory", str(invalid_dir))

    with pytest.raises(RuntimeError, match="SharedMemoryConnector.*stage 1"):
        _shm_runner(str(tmp_path))


@pytest.mark.core_model
@pytest.mark.cpu
def test_synchronous_diffusion_shm_native_kv_worker_shutdown(tmp_path):
    from vllm.config import KVTransferConfig, VllmConfig

    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    scope = str(tmp_path)
    config = OmniDiffusionConfig(
        stage_id=1,
        diffusion_kv_mode=DiffusionKVCacheMode.PAGED_SCHEDULER,
        diffusion_kv_max_rows_per_request=1,
        kv_transfer_config=KVTransferConfig(engine_id="dit", kv_connector="MooncakeConnector", kv_role="kv_consumer"),
        omni_kv_config={
            "stage_id": 1,
            "connector_config": {"type": "SharedMemoryConnector", "wakeup_scope": scope},
        },
    )
    worker = DiffusionWorker.__new__(DiffusionWorker)
    runner = worker.model_runner = DiffusionModelRunner(Mock(spec=VllmConfig), config, torch.device("cpu"))
    sender = SharedMemoryConnector({"stage_id": 0, "wakeup_scope": scope})
    key = f"{tmp_path.name}-native-kv"
    try:
        try:
            assert runner.kv_transfer_manager is None
            assert sender.put("0", "1", key, {"conditioning": 1})[0]
            assert runner._kv_transfer_manager.connector.get("0", "1", key)[0] == {"conditioning": 1}
        finally:
            worker._shutdown_services(owns_parallel=False)
        assert not sender.put("0", "1", f"{key}-closed", {"conditioning": 2})[0]
    finally:
        sender.close()


@pytest.mark.core_model
@pytest.mark.cpu
def test_synchronous_diffusion_shm_explicit_stage_id(tmp_path):
    scope = str(tmp_path)
    manager = _shm_runner(scope, stage_id=2).kv_transfer_manager
    sender = SharedMemoryConnector({"stage_id": 0, "wakeup_scope": scope})
    key = f"{tmp_path.name}-conditioning"
    try:
        assert not sender.put("0", "1", key, {"conditioning": 1})[0]
        assert sender.put("0", "2", key, {"conditioning": 2})[0]
        assert manager.connector.get("0", "2", key)[0] == {"conditioning": 2}
    finally:
        manager.close()
        sender.close()


def _shm_receiver(scope, key, pipe):
    manager = _shm_runner(scope).kv_transfer_manager
    try:
        pipe.send("ready")
        assert pipe.poll(30) and pipe.recv() == "sent"
        assert manager.connector.get("0", "1", key)[0] == {"conditioning": 1}
    finally:
        manager.close()
        pipe.close()


@pytest.mark.core_model
@pytest.mark.cpu
def test_synchronous_diffusion_shm_process_lifecycle(tmp_path):
    scope = str(tmp_path)
    key = f"{tmp_path.name}-conditioning"
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    receiver = ctx.Process(target=_shm_receiver, args=(scope, key, child))
    sender = SharedMemoryConnector({"stage_id": 0, "wakeup_scope": scope})
    receiver.start()
    child.close()
    try:
        assert parent.poll(120) and parent.recv() == "ready"
        assert sender.put("0", "1", key, {"conditioning": 1})[0]
        parent.send("sent")
        receiver.join(30)
        assert receiver.exitcode == 0
        assert not sender.put("0", "1", key, {"conditioning": 2})[0]
    finally:
        parent.close()
        if receiver.is_alive():
            receiver.kill()
            receiver.join(10)
        sender.close()


@contextmanager
def _noop_forward_context(*args, **kwargs):
    del args, kwargs
    yield


class _DummyPipeline:
    supports_request_batch = True

    def __init__(self, output):
        self._output = output
        self.forward_calls = 0
        self.last_req = None

    def forward(self, req):
        self.last_req = req
        self.forward_calls += 1
        return [self._output]


class _SingleRequestBatchPipeline:
    supports_request_batch = False

    def __init__(self):
        self.last_req = None

    def forward(self, req):
        self.last_req = req
        return [DiffusionOutput(output=req.prompts[0])]


class _SingleRequestDiffusionOutputPipeline:
    supports_request_batch = False

    def __init__(self):
        self.last_req = None

    def forward(self, req):
        self.last_req = req
        return DiffusionOutput(output=req.prompts[0])


class _ChunkStepPipeline:
    device = torch.device("cpu")
    supports_step_execution = True

    def __init__(self, outputs):
        self._outputs = outputs
        self.prepare_calls = 0
        self.decode_calls = 0

    def prepare_encode(self, state):
        self.prepare_calls += 1
        state.prompt_embeds = torch.zeros(1, 1, 1)
        state.latents = torch.zeros(1, 1)
        state.timesteps = torch.tensor([1.0, 0.0])
        state.step_index = 0
        state.step_in_chunk = 0
        state.chunk_num_steps = 2
        state.total_chunks = len(self._outputs)
        return state

    def denoise_step(self, input_batch, states):
        del states
        return torch.ones_like(input_batch.latents)

    def step_scheduler(self, state, noise_pred):
        state.latents = noise_pred
        state.step_index += 1
        state.step_in_chunk += 1

    def post_decode(self, state):
        output = self._outputs[self.decode_calls]
        self.decode_calls += 1
        state.chunk_index += 1
        state.step_index = 0
        state.step_in_chunk = 0
        if not state.request_denoise_completed:
            state.latents = torch.zeros(1, 1)
        return output


class _FinalOnlyStepPipeline:
    device = torch.device("cpu")
    supports_step_execution = True

    def prepare_encode(self, state):
        state.prompt_embeds = torch.zeros(1, 1, 1)
        state.latents = torch.zeros(1, 1)
        state.timesteps = torch.tensor([1.0])
        state.step_index = 0
        return state

    def denoise_step(self, input_batch, states):
        del states
        return torch.ones_like(input_batch.latents)

    def step_scheduler(self, state, noise_pred):
        state.latents = noise_pred
        state.step_index += 1

    def post_decode(self, state):
        return DiffusionOutput(output=state.latents.clone())


class _CachedPromptPipeline(_FinalOnlyStepPipeline):
    supports_request_batch = True

    def encode_prompt(self, prompt):
        return torch.zeros(1, 1, 1)

    def forward(self, batch):
        return [DiffusionOutput(output=self.encode_prompt(prompt)) for prompt in batch.prompts]

    def prepare_encode(self, state):
        super().prepare_encode(state)
        state.prompt_embeds = self.encode_prompt(state.prompt)
        return state


class _CompileTrackingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.compile_calls = []

    def compile(self, *args, **kwargs):
        self.compile_calls.append((args, kwargs))
        return self


def _make_request():
    sampling_params = OmniDiffusionSamplingParams(num_inference_steps=4)
    return SimpleNamespace(
        request_id="req-test",
        prompt="a prompt",
        sampling_params=sampling_params,
        kv_sender_info=None,
        mixfusion_info=None,
    )


def _raw_video_media(batch_size: int = 1, tensor: torch.Tensor | None = None) -> DiffusionMediaOutput:
    return DiffusionMediaOutput(
        video=VideoMediaOutput(
            tensor=tensor if tensor is not None else torch.randn(batch_size, 3, 2, 4, 5),
            spec=VideoTensorSpec(
                layout=VideoTensorLayout.BCTHW,
                encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
            ),
        )
    )


def _make_request_with_params(req_id: str, sampling_params):
    return SimpleNamespace(
        request_id=req_id,
        prompt=f"prompt-{req_id}",
        prompts=[f"prompt-{req_id}"],
        sampling_params=sampling_params,
    )


def _fake_platform_for_peak_memory():
    return SimpleNamespace(
        reset_peak_memory_stats=lambda: None,
        max_memory_reserved=lambda: 0,
        max_memory_allocated=lambda: 0,
    )


def test_request_scoped_cache_dit_lifecycle_is_pipeline_opt_in():
    events = []
    plain_pipeline = object()
    request_scoped_pipeline = SimpleNamespace(
        adopt_cache_dit_backend=lambda backend: events.append(backend),
        is_cache_dit_enabled=lambda: True,
    )
    backend = object()

    assert not model_runner_module.adopt_request_scoped_cache_dit(plain_pipeline, backend)
    assert model_runner_module.adopt_request_scoped_cache_dit(request_scoped_pipeline, backend)
    assert model_runner_module.is_request_scoped_cache_dit_enabled(request_scoped_pipeline)
    assert events == [backend]


def test_release_captured_graphs_clears_runners_and_delegates_to_the_pipeline():
    """Both halves in one place, so a pipeline that keeps captures is collected
    without the caller knowing which pipelines have one."""
    released = []
    runner = object.__new__(DiffusionModelRunner)
    runner.graph_runners = {"decode": object()}
    runner.pipeline = SimpleNamespace(release_captured_graphs=lambda: released.append(True))

    runner.release_captured_graphs()

    assert runner.graph_runners == {}
    assert released == [True]


def test_release_captured_graphs_tolerates_a_pipeline_without_captures():
    """Most pipelines keep none, and the runner may not carry `graph_runners`."""
    runner = object.__new__(DiffusionModelRunner)
    runner.pipeline = object()

    runner.release_captured_graphs()

    assert not hasattr(runner, "graph_runners")


def _make_runner(cache_backend, cache_backend_name: str | None, enable_cache_dit_summary: bool = True):
    runner = object.__new__(DiffusionModelRunner)
    runner.vllm_config = object()
    runner.device = torch.device("cpu")
    runner.pipeline = _DummyPipeline(output=DiffusionOutput(output="ok"))
    runner.cache_backend = cache_backend
    runner.offload_backend = None
    runner.state_cache = {}
    runner.prompt_embed_cache = None
    runner.od_config = SimpleNamespace(
        kv_transfer_config=None,
        cfg_kv_collect_func=None,
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        step_execution=False,
        cache_backend=cache_backend_name,
        enable_cache_dit_summary=enable_cache_dit_summary,
        diffusion_attention_schedule=None,
        parallel_config=SimpleNamespace(cfg_parallel_size=1, use_hsdp=False),
        streaming_output=False,
        video_output_transport=VideoOutputTransportConfig(),
    )
    runner.diffusion_kv_backend = DiffusionKVModelRunnerBackend(
        vllm_config=runner.vllm_config,
        od_config=runner.od_config,
        device=runner.device,
    )
    runner.kv_transfer_manager = SimpleNamespace(
        config=OmniKVCacheConfig(),
        receive_kv_cache=lambda req, target_device=None: None,
        receive_multi_kv_cache=lambda req, cfg_kv_collect_func=None, target_device=None: None,
        receive_multi_kv_cache_distributed=lambda *a, **k: None,
    )
    runner._kv_prefetch_enabled = False
    return runner


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("imported_tokens", [None, (4, 4), (4, 2)])
def test_request_forward_separates_imported_kv_and_local_hits(monkeypatch, imported_tokens):
    from contextlib import nullcontext

    from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVMetadata, DiffusionKVSequenceMetadata

    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    runner.od_config.kv_transfer_config = object() if imported_tokens else None
    request = _make_request()
    metadata = DiffusionKVMetadata(
        request_id=request.request_id,
        allocation_generation=1,
        sequences=tuple(
            DiffusionKVSequenceMetadata(
                sequence_id=i,
                prefix_len=8,
                target_len=4,
                seq_len=12,
                block_ids=([1, 2, 3],),
                cached_prefix_len=0 if imported_tokens else 4,
                num_computed_tokens=imported_tokens[i] if imported_tokens else 4,
            )
            for i in range(2)
        ),
    )
    captured = {}

    @contextmanager
    def capture_context(**kwargs):
        captured.update(kwargs)
        yield

    monkeypatch.setattr(model_runner_module, "set_forward_context", capture_context)
    runner.diffusion_kv_backend.activate_paged_attention_metadata = Mock(return_value=(object(), nullcontext()))
    runner._execute_request_list(
        [request],
        od_config=runner.od_config,
        allow_single_output=True,
        require_request_batch_support=False,
        record_name="test",
        record_output_peak_memory=False,
        diffusion_kv_metadata=[metadata],
    )
    assert captured["paged_kv_cached_prefix_len"] == (0 if imported_tokens else 4)
    assert getattr(request, "kv_computed_tokens", ()) == (imported_tokens or ())


class _ScheduleSourcePipeline:
    """Records the schedule and its source that the runner binds around the batch forward."""

    supports_request_batch = True

    def __init__(self):
        self.bound = None

    def forward(self, batch):
        context = get_forward_context()
        self.bound = (context.attention_schedule, context.attention_schedule_from_request)
        return [DiffusionOutput(output=prompt) for prompt in batch.prompts]


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("explicit", [False, True], ids=["all-inherited", "all-explicit"])
def test_request_batch_binds_whether_its_requests_sent_their_schedule(explicit, monkeypatch):
    # Batch keys keep requests that sent a schedule apart from requests that inherit one, so a batch
    # has one source; only a request's own ranges are checked against its denoise sequence.
    ranges = [{"start": 0, "end": 40, "profile": "sparse"}]
    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    runner.od_config.diffusion_attention_schedule = AttentionScheduleConfig(
        profiles={"sparse": AttentionConfig(default=AttentionSpec(backend="SDPA"))}, default=ranges
    )
    runner.pipeline = _ScheduleSourcePipeline()
    requests = []
    for req_id in ("a", "b"):
        request = _make_request()
        request.request_id = req_id
        request.sampling_params.attention_schedule = list(ranges) if explicit else None
        requests.append(request)
    monkeypatch.setattr(model_runner_module, "set_forward_context", lambda **kwargs: real_set_forward_context())

    runner._execute_request_list(
        requests,
        od_config=runner.od_config,
        allow_single_output=False,
        require_request_batch_support=True,
        record_name="test_schedule_source",
        record_output_peak_memory=False,
    )

    assert runner.pipeline.bound is not None
    schedule, from_request = runner.pipeline.bound
    assert schedule == runner.od_config.diffusion_attention_schedule.default
    assert from_request is explicit


class _ProgressBarPipeline(ProgressBarMixin):
    """Runs a 3-of-4 step denoising loop for every request in the batch."""

    supports_request_batch = True

    def forward(self, batch):
        self.set_progress_bar_config(disable=True)
        with self.progress_bar(total=4) as bar:
            for _ in range(3):
                bar.update()
        return [DiffusionOutput(output=prompt) for prompt in batch.prompts]


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("requested_steps", [4, None])
@pytest.mark.parametrize("enabled", [False, True])
def test_request_forward_attaches_counted_denoise_steps(enabled, requested_steps, monkeypatch):
    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    runner.od_config.enable_execution_summary = enabled
    runner.pipeline = _ProgressBarPipeline()
    request = _make_request()
    request.sampling_params.num_inference_steps = requested_steps
    monkeypatch.setattr(model_runner_module, "set_forward_context", lambda **kwargs: real_set_forward_context())

    result = runner._execute_request_list(
        [request],
        od_config=runner.od_config,
        allow_single_output=True,
        require_request_batch_support=False,
        record_name="test_denoise_progress",
        record_output_peak_memory=False,
    )

    output = result.get_request_output(request.request_id).result
    assert output.num_completed_steps == (3 if enabled else None)


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("stepwise", [False, True])
@pytest.mark.parametrize("cache_enabled", [False, True])
def test_execution_summary_counts_prompt_cache_calls_per_request(stepwise, cache_enabled, monkeypatch):
    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    runner.od_config.enable_execution_summary = True
    runner.od_config.step_execution = stepwise
    runner.pipeline = _CachedPromptPipeline()
    if cache_enabled:
        runner.prompt_embed_cache = install_prompt_embed_cache(runner.pipeline)
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_allocated", lambda: 0)

    prompts = ["same prompt"] * 3 + [{"prompt": "same prompt", "image": torch.zeros(1)}]
    expected_calls = ("misses", "hits", "hits", "bypassed")
    outputs = []
    for index, prompt in enumerate(prompts):
        request = _make_request()
        request.request_id = f"cache-{index}"
        request.prompt = prompt
        request.sampling_params.num_inference_steps = 1
        if stepwise:
            schedule = DiffusionSchedulerOutput(
                step_id=index,
                scheduled_new_reqs=[NewRequestData(request_id=request.request_id, req=request)],
                scheduled_cached_reqs=CachedRequestData.make_empty(),
                finished_req_ids=set(),
                num_running_reqs=1,
                num_waiting_reqs=0,
            )
            outputs.append(runner.execute_stepwise(schedule).get_request_output(request.request_id).result)
        else:
            outputs.append(runner.execute_model(request))

    for output, expected_call in zip(outputs, expected_calls, strict=True):
        assert output.execution_runtime["prompt_embed_cache"] is cache_enabled
        assert output.execution_runtime["prompt_embed_cache_stats"] == {
            call: int(cache_enabled and call == expected_call) for call in ("hits", "misses", "bypassed")
        }


@pytest.mark.core_model
@pytest.mark.cpu
def test_execution_summary_does_not_assign_unattributed_batch_cache_calls(monkeypatch):
    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    runner.od_config.enable_execution_summary = True
    runner.pipeline = _CachedPromptPipeline()
    runner.prompt_embed_cache = install_prompt_embed_cache(runner.pipeline)
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    requests = [_make_request(), _make_request()]
    requests[1].request_id = "second"

    batch = runner._execute_request_list(
        requests,
        od_config=runner.od_config,
        allow_single_output=False,
        require_request_batch_support=True,
        record_name="test_prompt_cache_stats",
        record_output_peak_memory=False,
    )

    for request in requests:
        output = batch.get_request_output(request.request_id).result
        assert output.execution_runtime["prompt_embed_cache"] is True
        assert output.execution_runtime["prompt_embed_cache_stats"] is None
    assert runner.prompt_embed_cache.stats()["hits"] == 1
    assert runner.prompt_embed_cache.stats()["misses"] == 1


def _make_compile_runner(
    model=None,
    *,
    compile_granularity: str = "regional",
    compile_dynamic: bool = True,
    use_hsdp: bool = False,
):
    runner = object.__new__(DiffusionModelRunner)
    runner.pipeline = SimpleNamespace(transformer=model or SimpleNamespace())
    runner.od_config = SimpleNamespace(
        diffusion_use_graph=False,
        diffusion_compile_granularity=compile_granularity,
        diffusion_compile_dynamic=compile_dynamic,
        parallel_config=SimpleNamespace(use_hsdp=use_hsdp),
    )
    return runner


class _EnabledCacheBackend:
    def __init__(self):
        self.refresh_calls = []

    def is_enabled(self):
        return True

    def refresh(self, pipeline, num_inference_steps, verbose=True):
        self.refresh_calls.append((pipeline, num_inference_steps, verbose))


@pytest.mark.core_model
@pytest.mark.cpu
def test_refresh_cache_prefers_request_steps_then_schedule_then_pipeline_default():
    cache_backend = _EnabledCacheBackend()
    runner = _make_runner(cache_backend=cache_backend, cache_backend_name="cache_dit")
    runner.pipeline.default_num_inference_steps = 50
    req = _make_request()

    custom_timesteps = torch.linspace(999.0, 0.0, 8)
    custom_sigmas = [0.9, 0.5, 0.1]
    cases = [
        (20, None, None),
        (30, custom_timesteps, custom_sigmas),
        (None, custom_timesteps, None),
        (None, custom_timesteps, custom_sigmas),
        (None, None, custom_sigmas),
        (None, None, None),
    ]
    for num_inference_steps, timesteps, sigmas in cases:
        req.sampling_params.num_inference_steps = num_inference_steps
        req.sampling_params.timesteps = timesteps
        req.sampling_params.sigmas = sigmas
        DiffusionModelRunner._refresh_cache_for_requests(runner, [req], od_config=runner.od_config)

    assert [steps for _, steps, _ in cache_backend.refresh_calls] == [20, 30, 8, 8, 3, 50]


@pytest.mark.core_model
@pytest.mark.cpu
def test_refresh_cache_without_request_or_pipeline_default_warns(caplog):
    # vllm_omni loggers are reparented onto the vllm logger, which does not
    # propagate to root, so the fixture's root handler never sees this warning.
    # Pin this logger itself: an earlier test on the same xdist worker can leave
    # an ancestor above WARNING, and then logger.warning() emits nothing.
    target_logger = model_runner_module.logger
    target_logger.addHandler(caplog.handler)
    previous_level = target_logger.level
    target_logger.setLevel(logging.WARNING)
    cache_backend = _EnabledCacheBackend()
    runner = _make_runner(cache_backend=cache_backend, cache_backend_name="cache_dit")
    req = _make_request()
    req.sampling_params.num_inference_steps = None
    try:
        DiffusionModelRunner._refresh_cache_for_requests(runner, [req], od_config=runner.od_config)
    finally:
        target_logger.removeHandler(caplog.handler)
        target_logger.setLevel(previous_level)

    assert cache_backend.refresh_calls == []
    assert "requires num_inference_steps to be passed explicitly" in caplog.text


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_stepwise_falls_back_to_full_forward_without_creating_step_state(monkeypatch):
    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    runner.pipeline = _SingleRequestDiffusionOutputPipeline()
    request = _make_request()
    request.request_id = "text-request"
    request.use_step_execution = False
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        finished_req_ids=set(),
        scheduled_new_reqs=[NewRequestData(request_id=request.request_id, req=request)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", _fake_platform_for_peak_memory())

    result = DiffusionModelRunner.execute_stepwise(runner, scheduler_output)
    output = result.get_request_output(request.request_id)

    assert output.finished is True
    assert output.step_index == 0
    assert output.result is not None
    assert output.result.output == request.prompt
    assert isinstance(runner.pipeline.last_req, DiffusionRequestBatch)
    assert runner.pipeline.last_req.num_reqs == 1
    assert runner.state_cache == {}


@pytest.mark.core_model
@pytest.mark.cpu
def test_non_step_fallback_cleans_finished_step_wave_state_and_paged_kv(monkeypatch):
    """A finished step request must not survive into a text fallback wave."""
    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    runner.pipeline = _SingleRequestDiffusionOutputPipeline()
    old_step_batch = InputBatch.make_batch(
        [
            StepRequestState(
                request_id="aborted-step-request",
                sampling=OmniDiffusionSamplingParams(),
                latents=torch.zeros(1, 1),
                timesteps=torch.ones(1),
            )
        ]
    )
    runner.state_cache = {"aborted-step-request": old_step_batch.states[0]}
    runner.input_batch = old_step_batch
    runner.od_config.diffusion_kv_mode = DiffusionKVCacheMode.PAGED_SCHEDULER
    runner.remove_diffusion_kv_requests = Mock()

    text_request = _make_request()
    text_request.request_id = "text-fallback-request"
    text_request.use_step_execution = False
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        finished_req_ids={"aborted-step-request"},
        scheduled_new_reqs=[NewRequestData(request_id=text_request.request_id, req=text_request)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", _fake_platform_for_peak_memory())

    result = DiffusionModelRunner.execute_stepwise(runner, scheduler_output)

    assert result.get_request_output(text_request.request_id).finished is True
    assert runner.state_cache == {}
    runner.remove_diffusion_kv_requests.assert_called_once_with(["aborted-step-request"])
    assert runner.input_batch is None


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_stepwise_rejects_mixed_step_and_full_forward_batch():
    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    non_step_request = _make_request()
    non_step_request.use_step_execution = False
    step_request = _make_request()
    step_request.request_id = "step-request"
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        finished_req_ids=set(),
        scheduled_new_reqs=[
            NewRequestData(request_id=non_step_request.request_id, req=non_step_request),
            NewRequestData(request_id=step_request.request_id, req=step_request),
        ],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_running_reqs=2,
        num_waiting_reqs=0,
    )

    with pytest.raises(ValueError, match="Cannot mix stepwise and non-step fallback"):
        DiffusionModelRunner.execute_stepwise(runner, scheduler_output)


@pytest.mark.core_model
@pytest.mark.cpu
def test_update_states_carries_prepared_layout() -> None:
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    request = _make_request()
    prepared_layout = object()
    request.prepared_layout = prepared_layout
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        finished_req_ids=set(),
        scheduled_new_reqs=[NewRequestData(request_id=request.request_id, req=request)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )

    states, new_request_ids = DiffusionModelRunner._update_states(runner, scheduler_output)

    assert new_request_ids == [request.request_id]
    assert states[0].prepared_layout is prepared_layout


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("fail", [False, True])
def test_step_runner_binds_schedule_around_mixfusion_driver(monkeypatch, fail):
    """The driver and dense denoise share the same request schedule scope."""
    from vllm_omni.diffusion.attention.schedule import AttentionScheduleRange
    from vllm_omni.diffusion.forward_context import is_forward_context_available

    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.vllm_config = None
    runner.pipeline = _FinalOnlyStepPipeline()
    request = OmniDiffusionRequest(
        request_id="scheduled-driver",
        prompt="test",
        sampling_params=OmniDiffusionSamplingParams(
            num_inference_steps=1,
            attention_schedule=[{"start": 0, "end": 1, "profile": "dense"}],
        ),
    )
    runner.od_config.diffusion_attention_schedule = AttentionScheduleConfig(
        profiles={"dense": AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA"))},
    )
    expected = (AttentionScheduleRange(0, 1, "dense"),)
    observed = []

    class Driver:
        def run(self, batch, states, denoise):
            observed.append(get_forward_context().attention_schedule)
            assert states[0].attention_schedule == expected
            if fail:
                raise RuntimeError("driver failed")
            return denoise(batch, states=states)

    monkeypatch.setattr(runner.pipeline, "mixfusion_driver", Driver(), raising=False)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "is_available", lambda: False)
    output = DiffusionSchedulerOutput(
        step_id=0,
        scheduled_new_reqs=[NewRequestData(request_id=request.request_id, req=request)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        finished_req_ids=set(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )
    if fail:
        with pytest.raises(RuntimeError, match="driver failed"):
            runner._execute_stepwise_core(output, record_output_peak_memory=False)
    else:
        result = runner._execute_stepwise_core(output, record_output_peak_memory=False)
        assert result.get_request_output(request.request_id).finished
    assert observed == [expected]
    assert not is_forward_context_available()


@pytest.mark.core_model
@pytest.mark.cpu
def test_update_states_does_not_choose_packing_from_request_flag() -> None:
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.pipeline.supports_mixfusion = True
    runner.od_config.enable_mixfusion = True
    runner.od_config.mixfusion_min_chunk_tokens = 64
    runner.od_config.mixfusion_max_chunks = 16
    request = _make_request()
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        finished_req_ids=set(),
        scheduled_new_reqs=[NewRequestData(request_id=request.request_id, req=request)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )

    states, _ = DiffusionModelRunner._update_states(runner, scheduler_output)

    assert "use_ragged_latents" not in states[0].extra

    # A pipeline without the capability never gets the ragged opt-in, even
    # when the server-level default is on.
    unsupported = _make_runner(cache_backend=None, cache_backend_name=None)
    unsupported.od_config.enable_mixfusion = True
    states, _ = DiffusionModelRunner._update_states(unsupported, scheduler_output)

    assert "use_ragged_latents" not in states[0].extra


@pytest.mark.core_model
@pytest.mark.cpu
def test_update_states_after_list_latents_releases_finished_step_requests():
    """Ragged (list-latent) batches must retire finished requests through
    ``release_step_requests`` so the pipeline sees ``release_step_request``
    and the cached batch is invalidated, matching the tensor branch."""
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    released = []
    runner.pipeline = SimpleNamespace(release_step_request=lambda state: released.append(state.request_id))

    finished_state = StepRequestState(
        request_id="finished-request",
        sampling=OmniDiffusionSamplingParams(),
        latents=torch.zeros(1, 2),
        timesteps=torch.ones(2),
        step_index=1,
        extra={"use_ragged_latents": True},
    )
    active_state = StepRequestState(
        request_id="active-request",
        sampling=OmniDiffusionSamplingParams(),
        latents=torch.zeros(1, 3),
        timesteps=torch.ones(2),
        step_index=1,
    )
    runner.state_cache = {state.request_id: state for state in (finished_state, active_state)}
    input_batch = InputBatch.make_batch([finished_state, active_state], use_mixfusion=True)
    assert isinstance(input_batch.latents, list)
    runner.input_batch = input_batch
    # step_scheduler() advanced the first request past its last timestep.
    finished_state.step_index = 2

    runner._update_states_after([finished_state, active_state], input_batch)

    assert released == ["finished-request"]
    assert runner.state_cache == {"active-request": active_state}
    # The retired request was still in the cached batch, so it must be dropped.
    assert runner.input_batch is None
    # Surviving requests keep their scattered latents.
    assert active_state.latents.shape == (1, 3)


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("need_recv_cache", "payload_available", "rank", "topology"),
    [pytest.param(False, False, 1, "tp_pp", id="receive-disabled-pp-follower")]
    + [
        (True, payload_available, rank, topology)
        for topology in ("local", "world", "tp", "tp_cfg", "tp_sp", "tp_cfg_sp", "tp_pp")
        for rank in (0, 1)
        for payload_available in (True, False)
    ],
)
def test_update_states_only_receives_configured_kv(need_recv_cache, payload_available, rank, topology):
    """Disabled receive must never reach collectives, including on PP followers."""
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    manager = OmniKVTransferManager(OmniKVCacheConfig(need_recv_cache=need_recv_cache))
    runner.kv_transfer_manager = manager
    local = topology in ("local", "tp")
    cfg_size = 2 if "cfg" in topology else 1
    sp_size = 2 if "sp" in topology else 1
    pp_size = 2 if "pp" in topology else 1
    kv = SimpleNamespace(key_cache=[torch.ones(1, 2)], value_cache=[torch.zeros(1, 2)])
    metadata = {"seq_len": 1}
    payload = {"past_key_values": kv, "sp.past_key_values": kv, "kv_metadata": metadata, "sp.kv_metadata": metadata}
    world = Mock(rank_in_group=rank)
    cfg_group = Mock(rank_in_group=rank)
    sp_group = Mock(rank_in_group=rank)
    pp_group = Mock(rank_in_group=rank)
    for group in (world, cfg_group, sp_group, pp_group):
        group.broadcast_object.return_value = payload if payload_available else None
        group.recv_object.return_value = payload if payload_available else None
    manager._topo_config = _TransferTopoConfig(
        role=ReceiveRole.LOCAL if local else (ReceiveRole.LEADER if rank == 0 else ReceiveRole.FOLLOWER),
        tp_active=topology.startswith("tp"),
        cfg_size=cfg_size,
        cfg_rank=rank if cfg_size > 1 else 0,
        cfg_group=cfg_group,
        sp_size=sp_size,
        sp_rank=rank if sp_size > 1 and cfg_size == 1 else 0,
        sp_group=sp_group,
        pp_size=pp_size,
        pp_rank=rank if pp_size > 1 else 0,
        pp_group=pp_group,
        world=world,
    )
    manager._pack_kv_payload = Mock(return_value=None)
    manager.receive_kv_cache_for_request = Mock(
        return_value=({"layer_blocks": vars(kv), "metadata": metadata}, 16) if payload_available else (None, 0)
    )
    distribute = Mock(wraps=manager.distribute_kv_cache)
    manager.distribute_kv_cache = distribute
    receive = Mock(wraps=manager.receive_multi_kv_cache_distributed)
    manager.receive_multi_kv_cache_distributed = receive
    request = _make_request()
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        finished_req_ids=set(),
        scheduled_new_reqs=[NewRequestData(request_id=request.request_id, req=request)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )

    states, new_ids = runner._update_states(scheduler_output)

    assert new_ids == [request.request_id]
    assert runner.state_cache[request.request_id] is states[0]
    assert not hasattr(request.sampling_params, "past_key_values") or request.sampling_params.past_key_values is None
    receive.assert_called_once()
    if not need_recv_cache:
        distribute.assert_not_called()
        manager.receive_kv_cache_for_request.assert_not_called()
        assert not any(group.mock_calls for group in (world, cfg_group, sp_group, pp_group))
        return

    distribute.assert_called_once()
    if payload_available:
        assert torch.equal(states[0].sampling.past_key_values.key_cache[0], kv.key_cache[0])
        assert states[0].sampling.kv_metadata == metadata
    else:
        assert getattr(states[0].sampling, "past_key_values", None) is None
    assert manager.receive_kv_cache_for_request.call_count == int(local or rank == 0)
    assert world.broadcast_object.call_count == int(topology == "world")
    assert cfg_group.send_object.call_count == int(cfg_size > 1 and rank == 0)
    assert cfg_group.recv_object.call_count == int(cfg_size > 1 and rank == 1)
    assert sp_group.broadcast_object.call_count == int(sp_size > 1)
    assert pp_group.broadcast_object.call_count == int(pp_size > 1)


@pytest.mark.core_model
@pytest.mark.cpu
def test_update_states_preserves_cfg_collection_without_primary_receive():
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    collector = Mock(return_value={"cfg_text_kv_metadata": {"seq_len": 3}})
    runner.od_config.cfg_kv_collect_func = collector
    manager = OmniKVTransferManager(OmniKVCacheConfig(need_recv_cache=False))
    manager._topo_config = _TransferTopoConfig(
        role=ReceiveRole.LOCAL,
        tp_active=False,
        cfg_size=1,
        cfg_rank=0,
        cfg_group=None,
        sp_size=1,
        sp_rank=0,
        sp_group=None,
        world=None,
    )
    runner.kv_transfer_manager = manager
    request = _make_request()
    request.sampling_params.cfg_kv_request_ids = {"cfg_text": "companion"}
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        finished_req_ids=set(),
        scheduled_new_reqs=[NewRequestData(request_id=request.request_id, req=request)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )

    states, _ = runner._update_states(scheduler_output)

    collector.assert_called_once_with(request.request_id, {"cfg_text": "companion"}, manager, runner._target_device)
    assert states[0].sampling.cfg_text_kv_metadata == {"seq_len": 3}


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("use_hsdp", [False, True])
def test_compile_transformer_regionally_compiles_blocks(monkeypatch, use_hsdp):
    runner = _make_compile_runner(use_hsdp=use_hsdp)
    compile_calls = []

    def _regionally_compile(model, *args, **kwargs):
        compile_calls.append((model, args, kwargs))
        return model

    monkeypatch.setattr(model_runner_module, "regionally_compile", _regionally_compile)

    DiffusionModelRunner._compile_transformer(runner, "transformer")

    assert compile_calls == [
        (
            runner.pipeline.transformer,
            (),
            {"dynamic": True},
        )
    ]


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("decode_graph", "denoise_graph"),
    [(True, False), (False, True)],
    ids=["decode-graph", "denoise-graph"],
)
def test_compile_transformer_scopes_inductor_cudagraphs_to_graph_layers(monkeypatch, decode_graph, denoise_graph):
    model = SimpleNamespace(enable_cuda_graph_decode=decode_graph)
    runner = _make_compile_runner(model)
    runner.od_config.diffusion_use_graph = denoise_graph
    compile_calls = []

    def _regionally_compile(target, *args, **kwargs):
        compile_calls.append(kwargs)
        return target

    monkeypatch.setattr(model_runner_module, "regionally_compile", _regionally_compile)
    import torch._inductor.config as inductor_config

    before = inductor_config.triton.cudagraphs
    DiffusionModelRunner._compile_transformer(runner, "transformer")

    assert inductor_config.triton.cudagraphs == before
    assert compile_calls == [
        {
            "dynamic": True,
            "options": {
                "triton.cudagraphs": False,
                "triton.cudagraph_trees": False,
            },
        }
    ]


@pytest.mark.core_model
@pytest.mark.cpu
def test_compile_transformer_merges_model_inductor_options(monkeypatch):
    model = SimpleNamespace(
        enable_cuda_graph_decode=True,
        inductor_compile_options={"emulate_precision_casts": True, "triton.cudagraphs": True},
    )
    runner = _make_compile_runner(model)
    compile_calls = []

    def _regionally_compile(target, *args, **kwargs):
        compile_calls.append(kwargs)
        return target

    monkeypatch.setattr(model_runner_module, "regionally_compile", _regionally_compile)

    DiffusionModelRunner._compile_transformer(runner, "transformer")

    assert compile_calls == [
        {
            "dynamic": True,
            "options": {
                "triton.cudagraphs": False,
                "triton.cudagraph_trees": False,
                "emulate_precision_casts": True,
            },
        }
    ]


@pytest.mark.core_model
@pytest.mark.cpu
def test_compile_transformer_uses_regional_dynamic_false_config(monkeypatch):
    model = _CompileTrackingModel()
    runner = _make_compile_runner(model, compile_dynamic=False)
    compiled_model = object()
    regional_calls = []

    def _regionally_compile(target, **kwargs):
        regional_calls.append((target, kwargs))
        return compiled_model

    monkeypatch.setattr(model_runner_module, "regionally_compile", _regionally_compile)

    DiffusionModelRunner._compile_transformer(runner, "transformer")

    assert regional_calls == [(model, {"dynamic": False})]
    assert model.compile_calls == []
    assert runner.pipeline.transformer is compiled_model


@pytest.mark.core_model
@pytest.mark.cpu
def test_compile_transformer_uses_full_granularity(monkeypatch):
    model = _CompileTrackingModel()
    runner = _make_compile_runner(model, compile_granularity="full", compile_dynamic=False)
    regional_calls = []

    monkeypatch.setattr(
        model_runner_module,
        "regionally_compile",
        lambda *args, **kwargs: regional_calls.append((args, kwargs)),
    )

    DiffusionModelRunner._compile_transformer(runner, "transformer")

    assert model.compile_calls == [((), {"dynamic": False})]
    assert regional_calls == []
    assert runner.pipeline.transformer is model


@pytest.mark.core_model
@pytest.mark.cpu
def test_compile_pipeline_transformers_logs_when_nothing_to_compile(monkeypatch):
    class NoCompileTargetsPipeline(torch.nn.Module):
        pass

    runner = object.__new__(DiffusionModelRunner)
    runner.pipeline = NoCompileTargetsPipeline()
    compiled: list[str] = []
    debug: list[str] = []
    monkeypatch.setattr(DiffusionModelRunner, "_compile_transformer", lambda self, name: compiled.append(name))
    monkeypatch.setattr(model_runner_module.logger, "debug", lambda msg, *args: debug.append(msg % args))

    DiffusionModelRunner._compile_pipeline_transformers(runner)

    assert compiled == []
    assert len(debug) == 1
    assert "NoCompileTargetsPipeline has no setup_compile()" in debug[0]


@pytest.mark.core_model
@pytest.mark.cpu
def test_compile_pipeline_transformers_compiles_declared_targets_without_logging(monkeypatch):
    class DitModulesPipeline(torch.nn.Module):
        _dit_modules = ("dit",)

        def __init__(self):
            super().__init__()
            self.dit = torch.nn.Linear(2, 2)

    runner = object.__new__(DiffusionModelRunner)
    runner.pipeline = DitModulesPipeline()
    compiled: list[str] = []
    debug: list[str] = []
    monkeypatch.setattr(DiffusionModelRunner, "_compile_transformer", lambda self, name: compiled.append(name))
    monkeypatch.setattr(model_runner_module.logger, "debug", lambda msg, *args: debug.append(msg % args))

    DiffusionModelRunner._compile_pipeline_transformers(runner)

    assert compiled == ["dit"]
    assert debug == []


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("granularity", ["full", "regional"])
def test_compile_strategy_respects_granularity(monkeypatch, granularity):
    from vllm_omni.diffusion.attention.strategy import AttentionStrategyRunner, ForwardStrategyPlan

    class StrategyTrackingModel(_CompileTrackingModel):
        _repeated_blocks = ["Linear"]

        def __init__(self):
            super().__init__()
            self.block = torch.nn.Linear(2, 2)
            self._attention_strategy_runner = AttentionStrategyRunner(
                self, ForwardStrategyPlan(("dense", "sparse"), None, ())
            )

        def forward_with_attention_layout(self, *args, **kwargs):
            return None

    model = StrategyTrackingModel()
    runner = _make_compile_runner(model, compile_granularity=granularity, compile_dynamic=False)
    compile_calls = []

    def compile_forward(forward, **options):
        compile_calls.append(options)
        return forward

    monkeypatch.setattr(torch, "compile", compile_forward)
    DiffusionModelRunner._compile_transformer(runner, "transformer")
    assert model._attention_strategy_runner.compiled
    assert compile_calls == [
        {
            "backend": "inductor",
            "dynamic": False,
            "fullgraph": False,
            "recompile_limit": 8,
            "isolate_recompiles": True,
        }
    ] * (2 if granularity == "full" else 1)
    assert model.compile_calls == []


@pytest.mark.core_model
@pytest.mark.cpu
def test_compile_transformer_falls_back_after_synchronous_setup_failure(monkeypatch):
    model = _CompileTrackingModel()
    runner = _make_compile_runner(model)
    warning = Mock()

    def _regionally_compile(*args, **kwargs):
        raise RuntimeError("compile setup failed")

    monkeypatch.setattr(model_runner_module, "regionally_compile", _regionally_compile)
    monkeypatch.setattr(model_runner_module.logger, "warning", warning)

    DiffusionModelRunner._compile_transformer(runner, "transformer")

    assert runner.pipeline.transformer is model
    warning.assert_called_once()
    assert "failed before activation" in warning.call_args.args[0]
    assert "lazy compilation errors" in warning.call_args.args[0]


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("summary_enabled", [False, True])
def test_execute_stepwise_streaming_returns_chunks_at_boundaries(monkeypatch, summary_enabled):
    """Step streaming returns empty step results until a chunk decode boundary."""
    chunks = [
        DiffusionOutput(output="chunk-0", finished=False, chunk_index=0, total_chunks=2),
        DiffusionOutput(output="chunk-1", finished=True, chunk_index=1, total_chunks=2),
    ]
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.pipeline = _ChunkStepPipeline(chunks)
    runner.od_config.streaming_output = True
    runner.od_config.step_execution = True
    runner.od_config.enable_execution_summary = summary_enabled
    req = _make_request()
    req.request_id = "req"
    req.external_req_id = "external-req"
    sent = []
    runner._maybe_send_stage_payload = lambda requests, outputs: sent.append((requests[0].external_req_id, outputs))

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_allocated", lambda: 0)
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        finished_req_ids=set(),
        scheduled_new_reqs=[NewRequestData(request_id="req", req=req)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )

    first = DiffusionModelRunner.execute_stepwise(runner, scheduler_output)
    assert first.get_request_output("req").result is None
    assert sent == []

    scheduler_output = DiffusionSchedulerOutput(
        step_id=1,
        finished_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(request_ids=["req"]),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )
    second = DiffusionModelRunner.execute_stepwise(runner, scheduler_output)
    assert second.get_request_output("req").result == chunks[0]
    assert second.get_request_output("req").finished is False
    assert chunks[0].num_completed_steps == (2 if summary_enabled else None)
    assert sent == []

    DiffusionModelRunner.execute_stepwise(runner, scheduler_output)
    fourth = DiffusionModelRunner.execute_stepwise(runner, scheduler_output)
    assert fourth.get_request_output("req").result == chunks[1]
    assert fourth.get_request_output("req").finished is True
    assert chunks[1].num_completed_steps == (4 if summary_enabled else None)
    assert sent == [("external-req", [chunks[1]])]


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_stepwise_empty_cache_before_final_handoff(monkeypatch):
    """Release the streaming request only on its terminal step."""
    output = DiffusionOutput(output="final")
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.pipeline = _ChunkStepPipeline([output])
    runner.od_config.streaming_output = True
    runner.od_config.step_execution = True
    runner.od_config.stage_id = 1
    runner.od_config.additional_config = {"empty_cache_before_stage_end": True}

    calls = []
    platform = _fake_platform_for_peak_memory()
    platform.is_available = lambda: False
    platform.empty_cache = lambda: calls.append("release")
    monkeypatch.setattr(model_runner_module, "current_omni_platform", platform)
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(runner, "_maybe_send_stage_payload", lambda _reqs, _outputs: calls.append("send"))

    request = OmniDiffusionRequest(
        prompt="a prompt",
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2),
        request_id="req",
    )
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        finished_req_ids=set(),
        scheduled_new_reqs=[NewRequestData(request_id=request.request_id, req=request)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )
    DiffusionModelRunner.execute_stepwise(runner, scheduler_output)
    assert calls == []

    scheduler_output.step_id = 1
    scheduler_output.scheduled_new_reqs = []
    scheduler_output.scheduled_cached_reqs = CachedRequestData(request_ids=[request.request_id])
    DiffusionModelRunner.execute_stepwise(runner, scheduler_output)
    assert calls == ["release", "send"]


@pytest.mark.core_model
@pytest.mark.cpu
def test_stepwise_cache_failure_preserves_both_completed_requests(monkeypatch):
    """Keep both terminal outputs when the optional release fails twice in one step."""
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.pipeline = _FinalOnlyStepPipeline()
    runner.od_config.step_execution = True
    runner.od_config.stage_id = 1
    runner.od_config.additional_config = {"empty_cache_before_stage_end": True}
    calls = []

    def release():
        calls.append("release")
        raise RuntimeError("allocator unavailable")

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    platform = _fake_platform_for_peak_memory()
    platform.is_available = lambda: False
    platform.empty_cache = release
    monkeypatch.setattr(model_runner_module, "current_omni_platform", platform)
    monkeypatch.setattr(runner, "_maybe_send_stage_payload", lambda reqs, outputs: calls.append(reqs[0].request_id))
    requests = [
        OmniDiffusionRequest(
            prompt="test", sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1), request_id=rid
        )
        for rid in ("a", "b")
    ]
    sched = DiffusionSchedulerOutput(
        step_id=0,
        finished_req_ids=set(),
        scheduled_new_reqs=[NewRequestData(request_id=req.request_id, req=req) for req in requests],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_running_reqs=2,
        num_waiting_reqs=0,
    )

    results = DiffusionModelRunner.execute_stepwise(runner, sched)
    assert calls == ["release", "a", "release", "b"]
    for req in requests:
        output = results.get_request_output(req.request_id)
        assert output.finished and output.result.error is None
        assert torch.equal(output.result.output, torch.ones(1, 1))


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_stepwise_prepares_typed_media(monkeypatch):
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.pipeline = _ChunkStepPipeline([DiffusionOutput(media=_raw_video_media())])
    runner.od_config.streaming_output = True
    runner.od_config.step_execution = True
    runner.od_config.video_output_transport = VideoOutputTransportConfig(enable_device_postprocess=True)
    req = OmniDiffusionRequest(
        prompt="a prompt",
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=4),
        request_id="req",
    )

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_allocated", lambda: 0)
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        scheduled_new_reqs=[NewRequestData(request_id="req", req=req)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        finished_req_ids=set(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )

    DiffusionModelRunner.execute_stepwise(runner, scheduler_output)
    scheduler_output = DiffusionSchedulerOutput(
        step_id=1,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(request_ids=["req"]),
        finished_req_ids=set(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )
    result = DiffusionModelRunner.execute_stepwise(runner, scheduler_output).get_request_output("req").result

    assert result.media.prepared_for_transport is True
    assert result.media.video.spec.encoding is VideoTensorEncoding.UINT8_FRAMES


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_stepwise_streaming_decodes_final_only_pipeline(monkeypatch):
    """Step streaming still returns a final output when no chunk boundaries exist."""
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.pipeline = _FinalOnlyStepPipeline()
    runner.od_config.streaming_output = True
    runner.od_config.step_execution = True
    req = _make_request()
    req.request_id = "req"
    req.sampling_params.num_inference_steps = 1

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_allocated", lambda: 0)
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        finished_req_ids=set(),
        scheduled_new_reqs=[NewRequestData(request_id="req", req=req)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )

    output = DiffusionModelRunner.execute_stepwise(runner, scheduler_output).get_request_output("req")

    assert output.finished is True
    assert output.result is not None
    assert torch.equal(output.result.output, torch.ones(1, 1))


@pytest.mark.core_model
@hardware_test(res={"cuda": "L4", "xpu": "B60", "rocm": "MI325"}, num_cards=1)
def test_execute_model_skips_cache_summary_without_active_cache_backend(monkeypatch):
    """Guard cache diagnostics with runtime backend state to avoid stale-config crashes."""
    runner = _make_runner(cache_backend=None, cache_backend_name="cache_dit")
    req = _make_request()

    cache_summary_calls = []

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(
        model_runner_module,
        "cache_summary",
        lambda pipeline, details: cache_summary_calls.append((pipeline, details)),
    )

    output = DiffusionModelRunner.execute_model(runner, req)

    assert output.output == "ok"
    assert cache_summary_calls == []


@pytest.mark.core_model
@hardware_test(res={"cuda": "L4", "xpu": "B60", "rocm": "MI325"}, num_cards=1)
def test_execute_model_emits_cache_summary_with_active_cache_dit_backend(monkeypatch):
    cache_backend = _EnabledCacheBackend()
    runner = _make_runner(cache_backend=cache_backend, cache_backend_name="cache_dit")
    req = _make_request()

    cache_summary_calls = []

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(
        model_runner_module,
        "cache_summary",
        lambda pipeline, details: cache_summary_calls.append((pipeline, details)),
    )

    output = DiffusionModelRunner.execute_model(runner, req)

    assert output.output == "ok"
    assert cache_summary_calls == [(runner.pipeline, True)]
    assert cache_backend.refresh_calls == [(runner.pipeline, 4, True)]


@pytest.mark.core_model
@hardware_test(res={"cuda": "L4", "xpu": "B60", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("cache_dit_enabled", [False, True])
def test_execute_model_cache_summary_follows_pipeline_owned_cache_dit_state(monkeypatch, cache_dit_enabled):
    runner = _make_runner(cache_backend=None, cache_backend_name="cache_dit")
    runner.pipeline.adopt_cache_dit_backend = lambda backend: None
    runner.pipeline.is_cache_dit_enabled = lambda: cache_dit_enabled
    req = _make_request()

    cache_summary_calls = []

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(
        model_runner_module,
        "cache_summary",
        lambda pipeline, details: cache_summary_calls.append((pipeline, details)),
    )

    output = DiffusionModelRunner.execute_model(runner, req)

    assert output.output == "ok"
    assert cache_summary_calls == ([(runner.pipeline, True)] if cache_dit_enabled else [])


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_model_passes_single_request_batch_to_non_admission_pipeline(monkeypatch):
    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    runner.pipeline = _SingleRequestBatchPipeline()
    req = _make_request()

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    peak_memory_platform = _fake_platform_for_peak_memory()
    peak_memory_platform.reset_peak_memory_stats = Mock(side_effect=AssertionError("CPU must not reset GPU stats"))
    peak_memory_platform.max_memory_reserved = Mock(side_effect=AssertionError("CPU must not sample GPU stats"))
    peak_memory_platform.max_memory_allocated = Mock(side_effect=AssertionError("CPU must not sample GPU stats"))
    monkeypatch.setattr(model_runner_module, "current_omni_platform", peak_memory_platform)

    output = DiffusionModelRunner.execute_model(runner, req)

    assert output.output == "a prompt"
    assert isinstance(runner.pipeline.last_req, DiffusionRequestBatch)
    assert runner.pipeline.last_req.num_reqs == 1
    peak_memory_platform.reset_peak_memory_stats.assert_not_called()
    peak_memory_platform.max_memory_reserved.assert_not_called()
    peak_memory_platform.max_memory_allocated.assert_not_called()


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_model_accepts_bare_diffusion_output_from_single_request_pipeline(monkeypatch):
    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    runner.pipeline = _SingleRequestDiffusionOutputPipeline()
    req = _make_request()

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", _fake_platform_for_peak_memory())

    output = DiffusionModelRunner.execute_model(runner, req)

    assert output.output == "a prompt"
    assert isinstance(runner.pipeline.last_req, DiffusionRequestBatch)
    assert runner.pipeline.last_req.num_reqs == 1


@pytest.mark.core_model
@pytest.mark.cpu
def test_profile_run_executes_forward_without_scheduler_kv_validation(monkeypatch):
    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    request = _make_request()
    runner._validate_diffusion_kv_metadata = Mock(side_effect=AssertionError("profile must bypass admission"))
    record_names = []
    original_execute = runner._execute_request_list

    def execute(*args, **kwargs):
        record_names.append(kwargs["record_name"])
        return original_execute(*args, **kwargs)

    runner._execute_request_list = execute
    forward_context_calls = []

    @contextmanager
    def record_forward_context(*args, **kwargs):
        forward_context_calls.append((args, kwargs))
        yield

    monkeypatch.setattr(model_runner_module, "set_forward_context", record_forward_context)
    reset_peak_memory_stats = Mock()
    monkeypatch.setattr(
        model_runner_module.current_omni_platform,
        "reset_peak_memory_stats",
        reset_peak_memory_stats,
    )
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_allocated", lambda: 0)
    synchronize = Mock()
    monkeypatch.setattr(model_runner_module.current_omni_platform, "synchronize", synchronize)

    runner.profile_run([request])

    assert runner.pipeline.forward_calls == 1
    assert record_names == ["pipeline_memory_profile"]
    assert len(forward_context_calls) == 1
    assert forward_context_calls[0][1]["in_diffusion_kv_memory_profile"] is True
    runner._validate_diffusion_kv_metadata.assert_not_called()
    reset_peak_memory_stats.assert_not_called()
    synchronize.assert_called_once_with()


@pytest.mark.core_model
@pytest.mark.cpu
def test_profile_run_executes_maximum_step_batch_without_resetting_peak(monkeypatch):
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.pipeline = _FinalOnlyStepPipeline()
    runner.od_config.step_execution = True
    requests = [_make_request(), _make_request()]
    requests[0].request_id = "profile-0"
    requests[1].request_id = "profile-1"
    for request in requests:
        request.sampling_params.num_inference_steps = 1

    observed_batch_rows = []
    original_denoise_step = runner.pipeline.denoise_step

    def denoise_step(input_batch, states):
        observed_batch_rows.append((len(states), int(input_batch.latents.shape[0])))
        return original_denoise_step(input_batch, states)

    monkeypatch.setattr(runner.pipeline, "denoise_step", denoise_step)
    runner._validate_diffusion_kv_metadata = Mock(side_effect=AssertionError("profile must bypass admission"))
    forward_context_calls = []

    @contextmanager
    def record_forward_context(*args, **kwargs):
        forward_context_calls.append((args, kwargs))
        yield

    monkeypatch.setattr(model_runner_module, "set_forward_context", record_forward_context)
    reset_peak_memory_stats = Mock()
    monkeypatch.setattr(
        model_runner_module.current_omni_platform,
        "reset_peak_memory_stats",
        reset_peak_memory_stats,
    )
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_allocated", lambda: 0)
    synchronize = Mock()
    monkeypatch.setattr(model_runner_module.current_omni_platform, "synchronize", synchronize)

    runner.profile_run(requests)

    assert observed_batch_rows == [(2, 2)]
    assert runner.state_cache == {}
    assert runner.input_batch is None
    assert len(forward_context_calls) == 1
    assert forward_context_calls[0][1]["in_diffusion_kv_memory_profile"] is True
    runner._validate_diffusion_kv_metadata.assert_not_called()
    reset_peak_memory_stats.assert_not_called()
    synchronize.assert_called_once_with()


class _BatchPipeline:
    """Pipeline returning a configurable list of outputs from forward()."""

    supports_request_batch = True

    def __init__(self, outputs):
        self._outputs = outputs
        self.last_batch = None

    def forward(self, batch):
        self.last_batch = batch
        return list(self._outputs)


class _SingleRequestPipeline:
    def forward(self, batch):
        del batch
        return [DiffusionOutput(output="single")]


class _BatchSingleOutputPipeline:
    supports_request_batch = True

    def forward(self, batch):
        return DiffusionOutput(output=batch.prompts[0])


def _make_batch_runner(pipeline):
    runner = object.__new__(DiffusionModelRunner)
    runner.vllm_config = object()
    runner.device = torch.device("cpu")
    runner.pipeline = pipeline
    runner.cache_backend = None
    runner.offload_backend = None
    runner.od_config = SimpleNamespace(
        cfg_kv_collect_func=None,
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        cache_backend="none",
        streaming_output=False,
        diffusion_attention_schedule=None,
        parallel_config=SimpleNamespace(use_hsdp=False),
        video_output_transport=VideoOutputTransportConfig(),
    )
    runner.kv_transfer_manager = SimpleNamespace(
        receive_multi_kv_cache_distributed=lambda req, cfg_kv_collect_func=None, target_device=None: None,
    )
    return runner


def _make_scheduler_output(num_reqs: int):
    reqs = [_make_request() for _ in range(num_reqs)]
    for i, req in enumerate(reqs):
        req.request_id = f"req-{i}"
    return SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(request_id=req.request_id, req=req, diffusion_kv_metadata=None) for req in reqs
        ],
    )


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_model_batch_rejects_output_count_mismatch(monkeypatch):
    """A pipeline returning the wrong number of outputs must fail loudly,
    not silently drop requests or IndexError on the per-request mapping."""
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", _fake_platform_for_peak_memory())
    # forward returns 1 output for 2 scheduled requests
    runner = _make_batch_runner(_BatchPipeline(outputs=[DiffusionOutput(output="only-one")]))
    sched = _make_scheduler_output(num_reqs=2)

    with pytest.raises(RuntimeError, match="returned 1 outputs for 2 requests"):
        DiffusionModelRunner.execute_model_batch(runner, sched, runner.od_config)


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_model_batch_routes_one_output_per_request(monkeypatch):
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", _fake_platform_for_peak_memory())
    outs = [DiffusionOutput(output="a"), DiffusionOutput(output="b")]
    runner = _make_batch_runner(_BatchPipeline(outputs=outs))
    sched = _make_scheduler_output(num_reqs=2)

    result = DiffusionModelRunner.execute_model_batch(runner, sched, runner.od_config)

    assert len(result.runner_outputs) == 2
    assert result.runner_outputs[0].request_id == "req-0"
    assert result.runner_outputs[0].result.output == "a"
    assert result.runner_outputs[1].request_id == "req-1"
    assert result.runner_outputs[1].result.output == "b"


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_model_batch_preserves_per_request_sampling_and_seeds_generators(monkeypatch):
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", _fake_platform_for_peak_memory())
    outputs = [DiffusionOutput(output="a"), DiffusionOutput(output="b")]
    pipeline = _BatchPipeline(outputs=outputs)
    runner = _make_batch_runner(pipeline)
    sched = _make_scheduler_output(num_reqs=2)
    sched.scheduled_new_reqs[0].req.sampling_params.seed = 111
    sched.scheduled_new_reqs[1].req.sampling_params.seed = 222

    DiffusionModelRunner.execute_model_batch(runner, sched, runner.od_config)

    assert pipeline.last_batch is not None
    assert [sp.seed for sp in pipeline.last_batch.sampling_params_list] == [111, 222]
    assert [sp.generator.initial_seed() for sp in pipeline.last_batch.sampling_params_list] == [111, 222]
    with pytest.raises(AssertionError, match="multiple requests"):
        _ = pipeline.last_batch.sampling_params


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_model_batch_rejects_pipeline_without_request_batch_support(monkeypatch):
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", _fake_platform_for_peak_memory())
    runner = _make_batch_runner(_SingleRequestPipeline())
    sched = _make_scheduler_output(num_reqs=2)

    with pytest.raises(RuntimeError, match="does not support request-batch forward"):
        DiffusionModelRunner.execute_model_batch(runner, sched, runner.od_config)


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_model_batch_rejects_single_diffusion_output(monkeypatch):
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", _fake_platform_for_peak_memory())
    runner = _make_batch_runner(_BatchSingleOutputPipeline())
    sched = _make_scheduler_output(num_reqs=1)

    with pytest.raises(RuntimeError, match="request-batch forward must return list\\[DiffusionOutput\\]"):
        DiffusionModelRunner.execute_model_batch(runner, sched, runner.od_config)


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_model_batch_uses_runner_output_helper(monkeypatch):
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", _fake_platform_for_peak_memory())
    outs = [DiffusionOutput(output="a"), DiffusionOutput(output="b")]
    runner = _make_batch_runner(_BatchPipeline(outputs=outs))
    sched = _make_scheduler_output(num_reqs=2)
    helper_calls = []
    original_from_outputs = DiffusionModelRunner._runner_output_from_outputs

    def _recording_from_outputs(self, reqs, outputs):
        helper_calls.append(([req.request_id for req in reqs], [output.output for output in outputs]))
        return original_from_outputs(self, reqs, outputs)

    monkeypatch.setattr(DiffusionModelRunner, "_runner_output_from_outputs", _recording_from_outputs)

    result = DiffusionModelRunner.execute_model_batch(runner, sched, runner.od_config)

    assert [runner_output.result.output for runner_output in result.runner_outputs] == ["a", "b"]
    assert helper_calls == [(["req-0", "req-1"], ["a", "b"])]


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("enabled", "aborted", "raises"),
    [(False, False, False), (True, False, False), (True, True, False), (True, False, True)],
)
def test_execute_model_empty_cache_before_stage_end(monkeypatch, enabled, aborted, raises):
    """Check output preparation, optional cache release and handoff in order."""
    calls = []
    warning = Mock()
    monkeypatch.setattr(model_runner_module.logger, "warning", warning)

    def release():
        calls.append("release")
        if raises:
            raise RuntimeError("allocator unavailable")

    platform = _fake_platform_for_peak_memory()
    platform.empty_cache = release
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", platform)
    output = DiffusionOutput(
        output={"payload": torch.ones(1)},
        to_cpu=True,
        aborted=aborted,
    )
    runner = _make_batch_runner(_BatchPipeline(outputs=[output]))
    runner.od_config.stage_id = 1
    if enabled:
        runner.od_config.additional_config = {"empty_cache_before_stage_end": True}

    prepare = runner._prepare_output_for_transport

    def prepare_output(*args):
        prepared = prepare(*args)
        calls.append("prepared")
        return prepared

    def send_stage_payload(_, outputs):
        assert len(outputs) == 1 and outputs[0] is output
        assert outputs[0].output["payload"].device.type == "cpu"
        calls.append("send")

    monkeypatch.setattr(runner, "_prepare_output_for_transport", prepare_output)
    monkeypatch.setattr(runner, "_maybe_send_stage_payload", send_stage_payload)
    DiffusionModelRunner.execute_model_batch(runner, _make_scheduler_output(num_reqs=1), runner.od_config)

    assert calls == (["prepared", "release", "send"] if enabled and not aborted else ["prepared", "send"])
    if raises:
        warning.assert_called_once()
        assert "allocator unavailable" in str(warning.call_args)


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("completed_count", [0, 2])
def test_stage_end_cache_release_requires_successful_real_output(monkeypatch, completed_count):
    """Ignore dummy, failed and aborted results and release at most once per batch."""
    from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID

    empty_cache = Mock()
    monkeypatch.setattr(model_runner_module.current_omni_platform, "empty_cache", empty_cache)
    runner = _make_batch_runner(_BatchPipeline(outputs=[]))
    runner.od_config.stage_id = 1
    runner.od_config.additional_config = {"empty_cache_before_stage_end": True}
    reqs = [
        OmniDiffusionRequest(prompt="test", sampling_params=OmniDiffusionSamplingParams(seed=1), request_id=request_id)
        for request_id in (DUMMY_DIFFUSION_REQUEST_ID, "failed", "aborted", "completed-0", "completed-1")
    ]
    outputs = [
        DiffusionOutput(),
        DiffusionOutput(error="generation failed"),
        DiffusionOutput(aborted=True),
        DiffusionOutput(),
        DiffusionOutput(),
    ]
    size = 3 + completed_count

    runner._maybe_empty_cache_before_stage_end(reqs[:size], outputs[:size])

    assert empty_cache.call_count == int(completed_count > 0)


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_model_batch_prepares_typed_media_before_return(monkeypatch):
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", _fake_platform_for_peak_memory())
    runner = _make_batch_runner(_BatchPipeline(outputs=[DiffusionOutput(media=_raw_video_media())]))
    runner.od_config.video_output_transport = VideoOutputTransportConfig(enable_device_postprocess=True)

    result = DiffusionModelRunner.execute_model_batch(runner, _make_scheduler_output(num_reqs=1), runner.od_config)

    prepared = result.runner_outputs[0].result.media
    assert prepared.prepared_for_transport is True
    assert prepared.video.spec.encoding is VideoTensorEncoding.UINT8_FRAMES


@pytest.mark.core_model
@pytest.mark.cpu
def test_split_diffusion_output_by_request_slices_single_and_multi_request_outputs():
    reqs = [_make_request(), _make_request()]
    reqs[0].request_id = "req-0"
    reqs[1].request_id = "req-1"
    batch = DiffusionRequestBatch(requests=reqs)
    result = DiffusionOutput(output=["img-0a", "img-0b", "img-1a", "img-1b"], stage_durations={"decode": 1.0})

    outputs = split_diffusion_output_by_request(result, batch, num_outputs_per_prompt=2)

    assert [output.output for output in outputs] == [["img-0a", "img-0b"], ["img-1a", "img-1b"]]
    assert [output.stage_durations for output in outputs] == [{"decode": 1.0}, {"decode": 1.0}]

    single = split_diffusion_output_by_request(
        result, DiffusionRequestBatch(requests=reqs[:1]), num_outputs_per_prompt=2
    )

    assert single[0].output == ["img-0a", "img-0b"]


@pytest.mark.core_model
@pytest.mark.cpu
def test_split_diffusion_output_by_request_preserves_typed_media():
    reqs = [_make_request(), _make_request()]
    batch = DiffusionRequestBatch(requests=reqs)
    source = torch.randn(4, 3, 2, 4, 5)
    result = DiffusionOutput(media=_raw_video_media(tensor=source))

    outputs = split_diffusion_output_by_request(result, batch, num_outputs_per_prompt=2)

    assert [output.media.video.tensor.shape for output in outputs] == [
        torch.Size([2, 3, 2, 4, 5]),
        torch.Size([2, 3, 2, 4, 5]),
    ]
    assert all(output.media.prepared_for_transport is False for output in outputs)
    torch.testing.assert_close(outputs[0].media.video.tensor, source[:2])
    torch.testing.assert_close(outputs[1].media.video.tensor, source[2:])


@pytest.mark.core_model
@pytest.mark.cpu
def test_split_diffusion_output_by_request_validates_media_batch_dimension():
    reqs = [_make_request(), _make_request()]
    batch = DiffusionRequestBatch(requests=reqs)
    result = DiffusionOutput(media=_raw_video_media(batch_size=3))

    with pytest.raises(ValueError, match=r"request_count \* num_outputs_per_prompt \(4\), got 3"):
        split_diffusion_output_by_request(result, batch, num_outputs_per_prompt=2)


@pytest.mark.core_model
@pytest.mark.cpu
def test_split_diffusion_output_by_request_slices_tuple_outputs():
    reqs = [_make_request(), _make_request()]
    batch = DiffusionRequestBatch(requests=reqs)
    result = DiffusionOutput(
        output=(
            ["video-0", "video-1"],
            torch.tensor([10, 20]),
        )
    )

    outputs = split_diffusion_output_by_request(result, batch, num_outputs_per_prompt=1)

    assert outputs[0].output[0] == ["video-0"]
    assert torch.equal(outputs[0].output[1], torch.tensor([10]))
    assert outputs[1].output[0] == ["video-1"]
    assert torch.equal(outputs[1].output[1], torch.tensor([20]))


@pytest.mark.core_model
@pytest.mark.cpu
def test_execute_model_runs_forward_after_kv_receive(monkeypatch):
    """execute_model runs the pipeline forward after the KV receive step."""
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.kv_transfer_manager.receive_multi_kv_cache_distributed = lambda *a, **k: True
    req = _make_request()

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "max_memory_allocated", lambda: 0)

    output = DiffusionModelRunner.execute_model(runner, req)

    assert output.output == "ok"
    assert runner.pipeline.forward_calls == 1


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("early_lora", [False, True])
def test_load_model_clears_cache_backend_for_unsupported_pipeline(monkeypatch, early_lora):
    events = []

    class _DummyLoader:
        def __init__(self, load_config, od_config=None):
            del load_config, od_config

        def load_model(self, **kwargs):
            del kwargs
            events.append("weights_finalized")
            return SimpleNamespace(transformer=torch.nn.Identity(), requires_early_lora_init=early_lora)

    class _DummyCacheBackend:
        def __init__(self):
            self.enabled = False

        def enable(self, pipeline):
            del pipeline
            self.enabled = True

    dummy_cache_backend = _DummyCacheBackend()

    runner = object.__new__(DiffusionModelRunner)
    runner.vllm_config = object()
    runner.device = torch.device("cpu")
    runner.pipeline = None
    runner.cache_backend = None
    runner.offload_backend = None
    runner.od_config = SimpleNamespace(
        step_execution=False,
        diffusion_use_graph=False,
        enable_prompt_embed_cache=False,
        prompt_embed_cache_size=32,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        cache_backend="cache_dit",
        cache_config={},
        model_class_name="NextStep11Pipeline",
        enforce_eager=True,
        streaming_output=False,
        diffusion_attention_schedule=None,
    )

    monkeypatch.setattr(model_runner_module, "LoadConfig", lambda: object())
    monkeypatch.setattr(model_runner_module, "DiffusersPipelineLoader", _DummyLoader)
    memory_profiler = Mock(side_effect=pytest.fail)
    monkeypatch.setattr(model_runner_module, "DeviceMemoryProfiler", memory_profiler)

    def offload(od_config, pipeline, device):
        events.append("offload")
        return pipeline, None

    monkeypatch.setattr(model_runner_module, "enable_offload_backend", offload)
    monkeypatch.setattr(
        model_runner_module, "get_cache_backend", lambda cache_backend, cache_config: dummy_cache_backend
    )

    DiffusionModelRunner.load_model(runner, initialize_lora=lambda: events.append("lora"))

    assert events == ["weights_finalized", *(["lora"] if early_lora else []), "offload"]
    assert runner.cache_backend is None
    assert runner.od_config.cache_backend is None
    assert dummy_cache_backend.enabled is False
    memory_profiler.assert_not_called()


@pytest.mark.core_model
@pytest.mark.cpu
def test_load_model_rejects_env_prompt_cache_before_text_encoder_allgather(monkeypatch):
    runner = object.__new__(DiffusionModelRunner)
    runner.vllm_config = object()
    runner.device = torch.device("cpu")
    runner.pipeline = None
    runner.offload_backend = None
    runner.od_config = SimpleNamespace(
        diffusion_offload_config={
            "mode": "layer",
            "components": ["text_encoder"],
            "layer_options": {"text_encoder": {"weight_transfer": "allgather"}},
        },
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=True,
        dlo_resident_layers=0,
        pin_cpu_memory=True,
        parallel_config=SimpleNamespace(data_parallel_size=2),
        enable_prompt_embed_cache=False,
        prompt_embed_cache_size=32,
        diffusion_attention_schedule=None,
    )
    monkeypatch.setenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE", "1")
    runtime_init = Mock(side_effect=pytest.fail)
    loader = Mock(side_effect=pytest.fail)
    monkeypatch.setattr(model_runner_module.current_omni_platform, "init_diffusion_model_runner_runtime", runtime_init)
    monkeypatch.setattr(model_runner_module, "DiffusersPipelineLoader", loader)
    enable_offload = Mock(side_effect=pytest.fail)
    monkeypatch.setattr(model_runner_module, "enable_offload_backend", enable_offload)

    with pytest.raises(ValueError, match="Prompt embedding cache cannot be combined"):
        DiffusionModelRunner.load_model(runner)

    runtime_init.assert_not_called()
    loader.assert_not_called()
    enable_offload.assert_not_called()


def test_set_forward_context_enters_vllm_config_contexts(monkeypatch):
    """Ensure `with set_forward_context(...):` enters vllm's context managers internally and calls desired vllm functions."""
    import vllm.config.vllm as vllm_config_module
    import vllm.ir
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig

    from vllm_omni.diffusion.forward_context import (
        get_forward_context,
        is_forward_context_available,
        set_forward_context,
    )

    vllm_config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(),
    )
    calls = []

    @contextmanager
    def _set_current_vllm_config(cfg):
        calls.append(("set_current_vllm_config", cfg))
        yield
        calls.append(("set_current_vllm_config_exit", cfg))

    @contextmanager
    def _set_priority(*args, **kwargs):
        del args, kwargs
        calls.append(("ir_op_priority", None))
        yield
        calls.append(("ir_op_priority_exit", None))

    @contextmanager
    def _enable_torch_wrap(flag):
        calls.append(("enable_torch_wrap", flag))
        yield
        calls.append(("enable_torch_wrap_exit", flag))

    monkeypatch.setattr(vllm_config_module, "set_current_vllm_config", _set_current_vllm_config)
    monkeypatch.setattr(vllm_config.kernel_config.ir_op_priority, "set_priority", _set_priority)
    monkeypatch.setattr(vllm.ir, "enable_torch_wrap", _enable_torch_wrap)

    assert not is_forward_context_available()

    with set_forward_context(vllm_config=vllm_config):
        assert is_forward_context_available()
        assert get_forward_context().vllm_config is vllm_config

    assert not is_forward_context_available()
    assert calls == [
        ("set_current_vllm_config", vllm_config),
        ("ir_op_priority", None),
        ("enable_torch_wrap", vllm_config.compilation_config.ir_enable_torch_wrap),
        ("enable_torch_wrap_exit", vllm_config.compilation_config.ir_enable_torch_wrap),
        ("ir_op_priority_exit", None),
        ("set_current_vllm_config_exit", vllm_config),
    ]


@pytest.mark.core_model
@pytest.mark.cpu
def test_vllm_set_forward_context_implementation(monkeypatch):
    """Regression test: ensure that vLLM's set_forward_context implementation has changed."""
    import vllm.forward_context as vllm_forward_context
    import vllm.ir
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig

    ERROR_MESSAGE = (
        "If this test fails, it likely means that vLLM's set_forward_context (vllm/forward_context.py) implementation has changed. "
        "In this case, we should update our forward_context (vllm_omni/diffusion/forward_context.py) as well. "
        "We should at least confirm that the `try: with (<what's inside?>): yield` part does not miss any information "
        "(typically by calling the same or similar stuff as vLLM). See #3352 for an example. "
        "Then, update this test to reflect the new implementation, and also update test_set_forward_context_enters_vllm_config_contexts."
    )

    vllm_config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(),
    )
    calls: list[tuple[str, object]] = []

    @contextmanager
    def _set_priority():
        calls.append(("ir_op_priority", None))
        yield
        calls.append(("ir_op_priority_exit", None))

    @contextmanager
    def _enable_torch_wrap(flag):
        calls.append(("enable_torch_wrap", flag))
        yield
        calls.append(("enable_torch_wrap_exit", flag))

    def _set_additional_forward_context(**kwargs):
        calls.append(("set_additional_forward_context", tuple(sorted(kwargs.keys()))))
        return {}

    monkeypatch.setattr(vllm_config.kernel_config.ir_op_priority, "set_priority", _set_priority)
    monkeypatch.setattr(vllm.ir, "enable_torch_wrap", _enable_torch_wrap)
    monkeypatch.setattr(
        vllm_forward_context.current_platform,
        "set_additional_forward_context",
        _set_additional_forward_context,
    )

    assert not vllm_forward_context.is_forward_context_available(), ERROR_MESSAGE

    with vllm_forward_context.set_forward_context(None, vllm_config):
        assert vllm_forward_context.is_forward_context_available(), ERROR_MESSAGE
        assert vllm_forward_context.get_forward_context().attn_metadata is None, ERROR_MESSAGE

    assert not vllm_forward_context.is_forward_context_available(), ERROR_MESSAGE
    assert calls == [
        (
            "set_additional_forward_context",
            (
                "attn_metadata",
                "batch_descriptor",
                "cudagraph_runtime_mode",
                "dp_metadata",
                "num_tokens",
                "num_tokens_across_dp",
                "ubatch_slices",
                "vllm_config",
            ),
        ),
    ], ERROR_MESSAGE


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("cancel_all", [False, True])
@pytest.mark.parametrize("stage_dispatch", [False, True])
@pytest.mark.parametrize("cancel_during_execution", [False, True])
def test_execute_model_batch_cancellation_preserves_live_peer(
    monkeypatch, cancel_all, stage_dispatch, cancel_during_execution
):
    from vllm_omni.diffusion.cancellation import (
        RequestCancellationRegistry,
        check_request_cancellation,
    )
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "synchronize", lambda: None)

    class CancellableBatchPipeline(_BatchPipeline):
        supports_request_cancellation = True

        def forward(self, batch):
            if cancel_during_execution:
                registry.cancel(["req-0", "req-1"] if cancel_all else ["req-0"])
            check_request_cancellation()
            return super().forward(batch)

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", _fake_platform_for_peak_memory())
    pipeline = CancellableBatchPipeline(outputs=[DiffusionOutput(output="a"), DiffusionOutput(output="b")])
    if stage_dispatch:
        stage_call = Mock(side_effect=pipeline.forward)
        forward_call = Mock(side_effect=AssertionError("Stage dispatch must not call forward"))
        monkeypatch.setattr(pipeline, "run_stage", stage_call, raising=False)
        monkeypatch.setattr(pipeline, "forward", forward_call)
    runner = _make_batch_runner(pipeline)
    sched = _make_scheduler_output(num_reqs=2)
    registry = RequestCancellationRegistry()
    try:
        for entry in sched.scheduled_new_reqs:
            entry.req.cancellation_signal = registry.create(entry.request_id)
        if not cancel_during_execution:
            registry.cancel(["req-0", "req-1"] if cancel_all else ["req-0"])
        result = runner.execute_model_batch(sched, runner.od_config)
        if stage_dispatch:
            assert stage_call.call_count == int(cancel_during_execution or not cancel_all)
            forward_call.assert_not_called()
        assert len(result.runner_outputs) == 2
        assert [output.result.aborted for output in result.runner_outputs] == [cancel_all, cancel_all]
        if not cancel_all:
            assert result.runner_outputs[1].request_id == "req-1"
            assert result.runner_outputs[1].result.output == "b"
        else:
            assert pipeline.last_batch is None
    finally:
        registry.close()


@pytest.mark.core_model
@pytest.mark.cpu
def test_non_step_fallback_keeps_client_error_status():
    """Step mode's full-forward fallback must not drop a request error's 4xx status."""
    from vllm_omni.errors import OmniClientError

    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    runner.execute_model = Mock(side_effect=OmniClientError("bad request option", status_code=400))
    request = _make_request()
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(request_id=request.request_id, req=request, diffusion_kv_metadata=None)],
        scheduled_cached_reqs=SimpleNamespace(request_ids=[]),
        kv_prefetch_job=None,
    )

    result = DiffusionModelRunner._execute_non_step_requests(runner, scheduler_output)

    output = result.get_request_output(request.request_id)
    assert output.finished is True
    assert output.result.error == "bad request option"
    assert output.result.error_status_code == 400
    assert output.result.error_type == "BadRequestError"


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("status_code", [400, 422])
def test_request_runner_preserves_client_error_before_rpc(monkeypatch, batch_size, status_code):
    error = OmniClientError("request rejected", status_code=status_code, error_type="ScheduleError")

    class RejectingPipeline:
        supports_request_batch = True

        def forward(self, batch):
            raise error

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(model_runner_module, "current_omni_platform", _fake_platform_for_peak_memory())
    runner = _make_runner(cache_backend=None, cache_backend_name="none")
    runner.pipeline = RejectingPipeline()
    sched = _make_scheduler_output(batch_size)

    if batch_size == 1:
        outputs = [runner.execute_model(sched.scheduled_new_reqs[0].req)]
    else:
        result = runner.execute_model_batch(sched, runner.od_config)
        assert [item.request_id for item in result.runner_outputs] == ["req-0", "req-1"]
        outputs = [item.result for item in result.runner_outputs]

    assert len({id(output) for output in outputs}) == batch_size
    for output in outputs:
        assert output.error == "request rejected"
        assert output.error_status_code == status_code
        assert output.error_type == "ScheduleError"
        assert output.aborted is False

    runner.pipeline = _DummyPipeline(output=DiffusionOutput(output="next request"))
    assert runner.execute_model(_make_request()).output == "next request"


@pytest.mark.core_model
@pytest.mark.cpu
def test_profile_run_preserves_prepared_packing_contract(monkeypatch):
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.od_config.step_execution = True
    requests = [_make_request(), _make_request()]
    requests[0].request_id, requests[1].request_id = "a", "b"
    requests[0].mixfusion_info = MixFusionRequestInfo(1, 8, 1, 8)
    requests[1].mixfusion_info = MixFusionRequestInfo(1, 12, 1, 8)
    captured = []

    def execute(output, **kwargs):
        captured.append(output.use_mixfusion)

    runner._execute_stepwise = execute
    monkeypatch.setattr(model_runner_module.current_omni_platform, "synchronize", lambda: None)
    runner.profile_run(requests)
    assert captured == [True]


@pytest.mark.core_model
@pytest.mark.cpu
def test_preparation_failure_recomputes_layout_for_surviving_request():
    import inspect

    from vllm_omni.diffusion.mixfusion.chunked import ChunkedJointAdapter
    from vllm_omni.diffusion.mixfusion.plan import MixFusionRoot

    runner = _make_runner(cache_backend=None, cache_backend_name=None)

    class PreparePipeline:
        def prepare_encode(self, state):
            if state.request_id == "bad":
                raise ValueError("bad input")
            state.latents = torch.zeros(1, 12, 4)
            state.timesteps = torch.tensor([1.0])

    runner.pipeline = PreparePipeline()
    states = [
        StepRequestState(
            request_id=rid,
            sampling=OmniDiffusionSamplingParams(),
            mixfusion_info=MixFusionRequestInfo(1, tokens, 1, 8),
        )
        for rid, tokens in (("bad", 8), ("good", 12))
    ]
    runner.state_cache = {s.request_id: s for s in states}
    prepared, batch, errors = runner._prepare_batch_inputs(states, ["bad", "good"], use_mixfusion=True)
    assert [s.request_id for s in prepared] == ["good"]
    assert batch.use_mixfusion and batch.request_ids == ["good"]
    assert len(batch.latents) == 1 and batch.latents[0].shape == (1, 12, 4)
    assert [e.request_id for e in errors] == ["bad"]

    class Transformer(torch.nn.Module):
        def forward(self, hidden_states, encoder_hidden_states, encoder_hidden_states_mask=None):
            return hidden_states

    transformer = Transformer()
    adapter = ChunkedJointAdapter(MixFusionRoot())
    signature = inspect.signature(transformer.forward)
    # Cached layout for an earlier full batch must not survive removal of the
    # failed request. No scheduled chunk_size is available to the adapter.
    previous = adapter.pack_inputs(
        transformer,
        signature.bind([torch.zeros(1, 8, 4), torch.zeros(1, 12, 4)], torch.zeros(2, 3, 4)),
        adapter_state=None,
    )
    actual = adapter.pack_inputs(
        transformer,
        signature.bind(batch.latents, torch.zeros(1, 3, 4)),
        adapter_state=previous.adapter_state,
    )
    assert previous.plan.chunk_size == 4
    assert actual.plan.chunk_size == 12 and actual.plan.num_chunks == 1


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("boundary", ["before_encode", "denoise", "decode"])
def test_stepwise_abort_releases_signal_and_state(monkeypatch, boundary):
    from vllm_omni.diffusion.cancellation import RequestCancellationRegistry, check_request_cancellation
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(current_omni_platform, "synchronize", lambda: None)
    monkeypatch.setattr(current_omni_platform, "is_available", lambda: False)
    registry = RequestCancellationRegistry()
    req = _make_request()

    class Pipeline(_FinalOnlyStepPipeline):
        supports_request_cancellation = True
        supports_step_cancellation = True

        def prepare_encode(self, state):
            assert boundary != "before_encode", "A cancelled admission should skip encoding"
            super().prepare_encode(state)
            state.timesteps = torch.tensor([1.0, 0.5])

        def denoise_step(self, input_batch, states):
            if states[0].step_index == 1 and boundary == "denoise":
                registry.cancel([req.request_id])
                check_request_cancellation()
            return super().denoise_step(input_batch, states)

        def post_decode(self, state):
            registry.cancel([req.request_id])
            check_request_cancellation()
            pytest.fail("Cancelled request should not decode")

    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.pipeline = Pipeline()
    runner.input_batch = None
    runner.od_config.step_execution = True
    try:
        req.cancellation_signal = registry.create(req.request_id)
        first = DiffusionSchedulerOutput(
            step_id=0,
            scheduled_new_reqs=[NewRequestData(request_id=req.request_id, req=req)],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            finished_req_ids=set(),
            num_running_reqs=1,
            num_waiting_reqs=0,
        )
        second = DiffusionSchedulerOutput(
            step_id=1,
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData(request_ids=[req.request_id]),
            finished_req_ids=set(),
            num_running_reqs=1,
            num_waiting_reqs=0,
        )
        if boundary == "before_encode":
            registry.cancel([req.request_id])
            terminal = runner.execute_stepwise(first)[req.request_id]
        else:
            assert not runner.execute_stepwise(first)[req.request_id].finished
            terminal = runner.execute_stepwise(second)[req.request_id]
        assert terminal.finished and terminal.result.aborted and not terminal.result.error
        assert runner.state_cache == {} and runner.input_batch is None
        check_request_cancellation()
    finally:
        registry.close()


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("failing_cleanup", ["release", "kv"])
def test_stepwise_abort_propagates_cleanup_failure(monkeypatch, failing_cleanup):
    from vllm_omni.diffusion.cancellation import RequestCancellationRegistry, check_request_cancellation
    from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    monkeypatch.setattr(current_omni_platform, "synchronize", lambda: None)
    monkeypatch.setattr(current_omni_platform, "is_available", lambda: False)
    registry = RequestCancellationRegistry()
    req = _make_request()
    released: list[str] = []
    removed_kv: list[list[str]] = []

    class Pipeline(_FinalOnlyStepPipeline):
        supports_request_cancellation = True
        supports_step_cancellation = True

        def denoise_step(self, input_batch, states):
            registry.cancel([req.request_id])
            check_request_cancellation()
            return super().denoise_step(input_batch, states)

        def release_step_request(self, state):
            released.append(state.request_id)
            if failing_cleanup == "release":
                raise RuntimeError("resident close failed")

    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.pipeline = Pipeline()
    runner.input_batch = None
    runner.od_config.step_execution = True
    runner.od_config.diffusion_kv_mode = DiffusionKVCacheMode.PAGED_SCHEDULER
    runner.install_diffusion_kv_metadata = lambda meta: None

    def _remove_kv(request_ids):
        removed_kv.append(list(request_ids))
        if failing_cleanup == "kv":
            raise RuntimeError("kv cleanup failed")

    runner.remove_diffusion_kv_requests = _remove_kv
    try:
        req.cancellation_signal = registry.create(req.request_id)
        sched = DiffusionSchedulerOutput(
            step_id=0,
            scheduled_new_reqs=[
                NewRequestData(
                    request_id=req.request_id,
                    req=req,
                    diffusion_kv_metadata=SimpleNamespace(request_id=req.request_id),
                )
            ],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            finished_req_ids=set(),
            num_running_reqs=1,
            num_waiting_reqs=0,
        )
        expected_error = "resident close failed" if failing_cleanup == "release" else "kv cleanup failed"
        with pytest.raises(RuntimeError, match=expected_error):
            runner.execute_stepwise(sched)
        assert released == [req.request_id]
        assert removed_kv == [[req.request_id]]
        assert runner.state_cache == {} and runner.input_batch is None
        check_request_cancellation()
    finally:
        registry.close()


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("use_hsdp,offload", [(False, False), (True, False), (False, True)])
def test_step_and_request_context_keeps_version_counters_for_sharded_weights(monkeypatch, use_hsdp, offload):
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.od_config.parallel_config.use_hsdp = use_hsdp
    from vllm_omni.diffusion.weight_management import startup

    monkeypatch.setattr(
        startup, "execution_offload_facts", lambda _: SimpleNamespace(requires_version_counters=offload)
    )
    with model_runner_module._inference_context(runner.od_config):
        assert not torch.is_grad_enabled()
        assert torch.is_inference_mode_enabled() == (not use_hsdp and not offload)


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    "backend,opt_in,capacity", [("cache_dit", False, 1), ("cache_dit", True, 2), ("tea_cache", True, 1)]
)
def test_step_cache_requires_single_request_and_explicit_dit_support(monkeypatch, backend, opt_in, capacity):
    runner = _make_runner(cache_backend=_EnabledCacheBackend(), cache_backend_name=backend)
    runner.pipeline = _FinalOnlyStepPipeline()
    monkeypatch.setattr(runner.pipeline, "supports_step_cache_dit", opt_in, raising=False)
    runner.od_config.step_execution = True
    runner.od_config.max_num_seqs = capacity
    req = _make_request()
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        scheduled_new_reqs=[NewRequestData(request_id=req.request_id, req=req)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        finished_req_ids=set(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )
    with pytest.raises(ValueError, match="cache_backend"):
        runner.execute_stepwise(scheduler_output)
    assert not runner.cache_backend.refresh_calls and not runner.state_cache


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("operation", ["prepare_encode", "denoise_step", "step_scheduler", "post_decode"])
def test_failed_tick_releases_pipeline_state_once_and_allows_id_reuse(monkeypatch, operation):
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)
    platform = _fake_platform_for_peak_memory()
    platform.is_available = lambda: False
    monkeypatch.setattr(model_runner_module, "current_omni_platform", platform)
    runner = _make_runner(cache_backend=None, cache_backend_name=None)
    runner.pipeline = _FinalOnlyStepPipeline()
    runner.od_config.step_execution = True
    runner.input_batch = None
    released = []
    monkeypatch.setattr(
        runner.pipeline, "release_step_request", lambda state: released.append(state.request_id), raising=False
    )
    req = _make_request()
    tick = DiffusionSchedulerOutput(
        step_id=0,
        scheduled_new_reqs=[NewRequestData(request_id=req.request_id, req=req)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        finished_req_ids=set(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )
    original = getattr(runner.pipeline, operation)
    setattr(runner.pipeline, operation, Mock(side_effect=RuntimeError("injected failure")))
    if operation == "denoise_step":
        with pytest.raises(RuntimeError, match="injected failure"):
            runner.execute_stepwise(tick)
    else:
        failed = runner.execute_stepwise(tick)[req.request_id]
        assert failed.finished and "injected failure" in failed.result.error
    runner.release_step_requests([req.request_id])
    assert released == [req.request_id] and not runner.state_cache and runner.input_batch is None

    setattr(runner.pipeline, operation, original)
    result = runner.execute_stepwise(tick)[req.request_id]
    assert result.finished and result.result.error is None
    assert released == [req.request_id, req.request_id]
