# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pending PP feedback must survive step completion and drain before retirement."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.distributed import pipeline_parallel as pp_module
from vllm_omni.diffusion.distributed.cfg_parallel import CFGParallelMixin
from vllm_omni.diffusion.distributed.group_coordinator import _PendingSend
from vllm_omni.diffusion.distributed.pipeline_parallel import AsyncLatents, PipelineParallelMixin
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Work:
    def __init__(self):
        self.waits = 0
        self.completed = False

    def wait(self):
        self.waits += 1
        self.completed = True

    def is_completed(self):
        return self.completed


@pytest.fixture
def pending_feedback():
    runner = object.__new__(DiffusionModelRunner)
    runner.pipeline = SimpleNamespace()
    state = StepRequestState(
        request_id="request",
        sampling=OmniDiffusionSamplingParams(),
        latents=torch.zeros(1, 4, 2),
        timesteps=torch.arange(3),
    )
    runner.state_cache = {state.request_id: state}
    runner.input_batch = None
    _, batch, _ = runner._prepare_batch_inputs([state], [])
    work = _Work()
    state.latents = AsyncLatents({"latents": torch.full((1, 4, 2), 7.0)}, [work], [])
    return runner, state, batch, work


def test_step_tail_defers_feedback_until_next_prepare(pending_feedback):
    runner, state, batch, work = pending_feedback
    runner._update_states_after([state], batch)

    assert work.waits == 0
    assert isinstance(state.latents, AsyncLatents)
    _, next_batch, _ = runner._prepare_batch_inputs([state], [])
    assert work.waits == 1
    assert isinstance(state.latents, torch.Tensor)
    torch.testing.assert_close(next_batch.latents, torch.full((1, 4, 2), 7.0))


def test_release_drains_feedback_before_model_hook(pending_feedback):
    """Mid-batch abort still drains to avoid leaking comm handles."""
    runner, state, _, work = pending_feedback
    observations = []
    runner.pipeline.release_step_request = lambda state: observations.append(work.waits)

    assert not state.request_denoise_completed

    runner.release_step_requests([state.request_id])

    assert work.waits == 1
    assert observations == [1]
    assert state.request_id not in runner.state_cache
    assert runner.input_batch is None


@pytest.mark.parametrize("failure_boundary", ["receive", "release"])
def test_release_continues_after_request_cleanup_failure(pending_feedback, monkeypatch, failure_boundary):
    runner, failed, _, work = pending_feedback
    peer_work = _Work()
    peer = StepRequestState(
        request_id="peer",
        sampling=OmniDiffusionSamplingParams(),
        latents=AsyncLatents({"latents": torch.zeros(1)}, [peer_work], []),
    )
    runner.state_cache[peer.request_id] = peer
    error = RuntimeError("request cleanup failed")
    released = []

    def fail():
        raise error

    def release(state):
        if state is failed and failure_boundary == "release":
            fail()
        released.append(state.request_id)

    if failure_boundary == "receive":
        monkeypatch.setattr(work, "wait", fail)
    runner.pipeline.release_step_request = release

    with pytest.raises(RuntimeError, match="request cleanup failed") as exc:
        runner.release_step_requests([failed.request_id, failed.request_id, peer.request_id])

    expected_released = [failed.request_id, peer.request_id] if failure_boundary == "receive" else [peer.request_id]
    assert exc.value is error
    assert peer_work.waits == 1
    assert released == expected_released
    assert not runner.state_cache
    assert runner.input_batch is None

    runner.release_step_requests([failed.request_id, peer.request_id])
    assert released == expected_released


@pytest.mark.parametrize("terminal", ["completed", "interrupted", "failed"])
def test_terminal_step_drains_feedback_before_model_hook(pending_feedback, terminal):
    """Unused feedback still owns receive storage until retirement drains it."""
    runner, state, batch, work = pending_feedback
    observations = []

    def release(released_state):
        assert released_state is state
        assert work.waits == 1
        assert isinstance(released_state.latents, torch.Tensor)
        torch.testing.assert_close(released_state.latents, torch.full((1, 4, 2), 7.0))
        observations.append(released_state.request_id)

    runner.pipeline.release_step_request = release
    if terminal == "completed":
        state.step_index = state.total_steps
        assert state.request_denoise_completed
    elif terminal == "failed":
        runner.state_cache.pop(state.request_id)
        assert batch.states[0] is state

    runner._update_states_after([state], batch, interrupted=terminal == "interrupted")

    assert work.waits == 1
    assert observations == [state.request_id]
    assert state.request_id not in runner.state_cache
    assert runner.input_batch is None

    runner.release_step_requests([state.request_id])
    assert work.waits == 1
    assert observations == [state.request_id]


def test_update_states_after_drains_and_releases_orphan_state_once(pending_feedback):
    runner, state, batch, work = pending_feedback
    observations: list[str] = []

    def release(released_state):
        assert released_state is state
        assert work.waits == 1
        assert isinstance(released_state.latents, torch.Tensor)
        observations.append(released_state.request_id)

    runner.pipeline.release_step_request = release
    runner.state_cache.pop(state.request_id)
    runner.input_batch = None

    runner._update_states_after([state], batch)

    assert work.waits == 1
    assert observations == [state.request_id]
    assert runner.state_cache == {}
    assert runner.input_batch is None


def test_update_states_after_orphan_drain_error_still_releases_other_retired_states():
    runner = object.__new__(DiffusionModelRunner)
    runner.pipeline = SimpleNamespace()
    released: list[str] = []
    runner.pipeline.release_step_request = lambda state: released.append(state.request_id)

    class _FailingWork(_Work):
        def wait(self):
            super().wait()
            raise RuntimeError("orphan receive failed")

    orphan_work = _FailingWork()
    peer_work = _Work()
    orphan = StepRequestState(
        request_id="orphan",
        sampling=OmniDiffusionSamplingParams(),
        latents=AsyncLatents({"latents": torch.full((1, 4, 2), 3.0)}, [orphan_work], []),
        timesteps=torch.arange(2),
    )
    peer = StepRequestState(
        request_id="peer",
        sampling=OmniDiffusionSamplingParams(),
        latents=torch.zeros(1, 4, 2),
        timesteps=torch.arange(2),
    )
    runner.state_cache = {peer.request_id: peer}
    runner.input_batch = None
    _, peer_only_batch, _ = runner._prepare_batch_inputs([peer], [])
    peer.step_index = peer.total_steps
    peer.latents = AsyncLatents({"latents": torch.full((1, 4, 2), 5.0)}, [peer_work], [])

    with pytest.raises(RuntimeError, match="orphan receive failed"):
        runner._update_states_after([orphan, peer], peer_only_batch)

    assert orphan_work.waits == 1
    assert peer_work.waits == 1
    assert released == ["orphan", "peer"]
    assert runner.state_cache == {}
    assert runner.input_batch is None


def test_plain_tensor_updates_refresh_cached_batch(pending_feedback):
    runner, state, batch, _ = pending_feedback
    state.latents = torch.full((1, 4, 2), 9.0)

    runner._update_states_after([state], batch)

    assert runner.input_batch is batch
    assert state.request_id in runner.state_cache
    torch.testing.assert_close(batch.latents, torch.full((1, 4, 2), 9.0))


def test_release_drains_pp_sends_after_feedback(pending_feedback):
    """Pipeline PP sends are drained by the pipeline hook, not the runner."""

    class Pipeline(PipelineParallelMixin, CFGParallelMixin):
        pass

    runner, state, _, receive_work = pending_feedback
    assert not state.request_denoise_completed

    runner.pipeline = Pipeline()
    send_work = _Work()
    runner.pipeline._pp_send_work = [send_work]

    runner.release_step_requests([state.request_id])

    assert receive_work.waits == 1
    assert send_work.waits == 1
    assert runner.pipeline._pp_send_work == []
    assert runner.input_batch is None


def test_release_clears_and_drains_remaining_pp_sends_on_error(pending_feedback, monkeypatch):
    class Pipeline(PipelineParallelMixin, CFGParallelMixin):
        pass

    runner, state, _, receive_work = pending_feedback
    runner.pipeline = Pipeline()
    failed_send = _Work()
    payload = _Work()
    trailing_send = _Work()
    send_error = RuntimeError("send failed")
    monkeypatch.setattr(failed_send, "wait", lambda: (_ for _ in ()).throw(send_error))
    runner.pipeline._pp_send_work = [_PendingSend([failed_send, payload], ()), trailing_send]

    with pytest.raises(RuntimeError, match="send failed") as exc:
        runner.release_step_requests([state.request_id])

    assert exc.value is send_error
    assert receive_work.waits == 1
    assert payload.waits == 1
    assert trailing_send.waits == 1
    assert runner.pipeline._pp_send_work == []
    assert runner.input_batch is None

    runner.release_step_requests([state.request_id])
    assert trailing_send.waits == 1


def test_last_stage_prunes_completed_feedback_and_surfaces_errors(monkeypatch):
    class Pipeline(PipelineParallelMixin, CFGParallelMixin):
        supports_step_pipeline_parallel = True

    class Scheduler:
        def step(self, noise_pred, timestep, latents, return_dict):
            return (latents + noise_pred,)

    works = []

    class LastGroup:
        is_last_rank = True

        def isend_tensor(self, tensor, dst):
            work = _Work()
            works.append(work)
            return [work]

    monkeypatch.setattr(pp_module, "get_pipeline_parallel_world_size", lambda: 2)
    monkeypatch.setattr(pp_module, "get_pp_group", LastGroup)
    pipeline = Pipeline()
    pipeline.od_config = SimpleNamespace(step_execution=True)
    for i in range(3):
        if works:
            works[-1].completed = True
        pipeline.scheduler_step_maybe_with_cfg(
            torch.ones(1), torch.tensor(1.0), torch.zeros(1), False, per_request_scheduler=Scheduler()
        )
        assert pipeline._pp_send_work == [works[-1]]
        assert works[-1].waits == 0
        assert all(work.waits == 1 for work in works[:-1])

    # A completed send that failed must surface its error while keeping the new feedback handle tracked.
    failing = works[-1]
    failing.completed = True
    monkeypatch.setattr(failing, "wait", lambda: (_ for _ in ()).throw(RuntimeError("feedback send boom")))
    with pytest.raises(RuntimeError, match="feedback send boom"):
        pipeline.scheduler_step_maybe_with_cfg(
            torch.ones(1), torch.tensor(1.0), torch.zeros(1), False, per_request_scheduler=Scheduler()
        )
    assert pipeline._pp_send_work == [works[-1]]
    assert works[-1].waits == 0


def _dit_any_rank_failed_tp_sp_gloo_worker(local_rank: int, init_method: str, result_queue) -> None:
    from vllm.distributed import get_tensor_model_parallel_world_size

    from tests.helpers.distributed import configure_cpu_collective_worker
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        get_pipeline_parallel_world_size,
        get_sequence_parallel_world_size,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.worker.diffusion_model_runner import _dit_any_rank_failed

    configure_cpu_collective_worker()
    init_distributed_environment(
        world_size=4,
        rank=local_rank,
        distributed_init_method=init_method,
        backend="gloo",
    )
    initialize_model_parallel(tensor_parallel_size=2, ulysses_degree=2, pipeline_parallel_size=1, backend="gloo")
    try:
        assert get_pipeline_parallel_world_size() == 1
        assert get_tensor_model_parallel_world_size() == 2
        assert get_sequence_parallel_world_size() == 2

        clean = _dit_any_rank_failed(False)
        fail_rank3 = _dit_any_rank_failed(local_rank == 3)
        fail_rank1 = _dit_any_rank_failed(local_rank == 1)
        result_queue.put((local_rank, clean, fail_rank3, fail_rank1))
        torch.distributed.barrier()
    finally:
        destroy_distributed_env()


def test_dit_any_rank_failed_reduces_across_active_pp_group(monkeypatch):
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.worker import diffusion_model_runner as runner_module

    seen_groups = []

    def fake_all_reduce(tensor, op, group):
        seen_groups.append(group)
        tensor.fill_(1)

    fake_cpu_group = object()
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: SimpleNamespace(world_size=2, cpu_group=fake_cpu_group))
    monkeypatch.setattr(parallel_state, "get_sp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(parallel_state, "get_cfg_group", lambda: SimpleNamespace(world_size=1))

    assert runner_module._dit_any_rank_failed(False) is True
    assert fake_cpu_group in seen_groups


def test_dit_any_rank_failed_consensus_across_tp_and_sp_with_pp1():
    import time

    from vllm.utils.network_utils import get_file_store_init_method

    from tests.helpers.distributed import collective_context

    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("Test requires Gloo")

    context = collective_context("cpu")
    world_size = 4
    with context.Manager() as manager:
        results = manager.Queue()
        workers = torch.multiprocessing.start_processes(
            _dit_any_rank_failed_tp_sp_gloo_worker,
            args=(get_file_store_init_method(), results),
            nprocs=world_size,
            start_method=context.get_start_method(),
            join=False,
        )
        try:
            deadline = time.monotonic() + 60
            while not workers.join(timeout=max(0, deadline - time.monotonic())):
                if time.monotonic() >= deadline:
                    pytest.fail("PP1 TP2×SP2 _dit_any_rank_failed consensus test timed out")
            outcomes = {rank: rest for rank, *rest in (results.get(timeout=2) for _ in range(world_size))}
        finally:
            for process in workers.processes:
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)

    assert outcomes == {rank: [False, True, True] for rank in range(world_size)}


def test_stepwise_peak_memory_rank_uses_last_pp_stage_leader(monkeypatch):
    from vllm.distributed import parallel_state as vllm_parallel_state

    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr("vllm_omni.diffusion.worker.diffusion_model_runner.is_pp_group_initialized", lambda: True)
    monkeypatch.setattr("vllm_omni.diffusion.worker.diffusion_model_runner.get_pipeline_parallel_world_size", lambda: 2)
    monkeypatch.setattr(vllm_parallel_state, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_classifier_free_guidance_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_data_parallel_rank", lambda: 0)

    monkeypatch.setattr(parallel_state, "is_pipeline_last_stage", lambda: False)
    assert DiffusionModelRunner._is_stepwise_peak_memory_rank() is False

    monkeypatch.setattr(parallel_state, "is_pipeline_last_stage", lambda: True)
    assert DiffusionModelRunner._is_stepwise_peak_memory_rank() is True


def test_worker_execute_stepwise_flashinfer_tuning_error_and_cleanup():
    from contextlib import nullcontext

    from vllm_omni.diffusion.data import DiffusionOutput
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    worker = object.__new__(DiffusionWorker)
    worker._step_lora_state = {"req-err": (None, 1.0), "req-ok": (None, 1.0), "req-abort": (None, 1.0)}
    worker.lora_manager = None
    worker._get_profiler = lambda: None
    worker._flashinfer_autotune_context = lambda *a, **k: nullcontext()
    worker._flashinfer_tuned_signatures = set()
    worker._flashinfer_pending_signatures = {
        ("sig-err",): {"req-err"},
        ("sig-ok",): {"req-ok"},
        ("sig-abort",): {"req-abort"},
    }
    worker._flashinfer_tuning_request_ids = {"req-err", "req-ok", "req-abort"}
    worker._flashinfer_step_signatures = {"req-err": "sig-err", "req-ok": "sig-ok", "req-abort": "sig-abort"}

    outputs = {
        "req-err": SimpleNamespace(finished=True, result=DiffusionOutput(error="prep failed")),
        "req-ok": SimpleNamespace(finished=True, result=None),
    }
    worker.model_runner = SimpleNamespace(
        execute_stepwise=lambda sched: SimpleNamespace(get_request_output=lambda rid: outputs.get(rid))
    )
    worker.execute_stepwise(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_request_ids=["req-err", "req-ok"],
            finished_req_ids={"req-abort"},
        )
    )
    assert worker._flashinfer_tuned_signatures == {("sig-ok",)}
    assert worker._flashinfer_pending_signatures == {}
    assert worker._flashinfer_tuning_request_ids == set()
    assert worker._step_lora_state == {}


def _make_step_runner(pipeline, *, pp_size: int) -> DiffusionModelRunner:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    runner = object.__new__(DiffusionModelRunner)
    runner.od_config = OmniDiffusionConfig(
        model="test",
        step_execution=True,
        parallel_config={"pipeline_parallel_size": pp_size},
    )
    runner.vllm_config = None
    runner.pipeline = pipeline
    runner.state_cache = {}
    runner.input_batch = None
    runner.kv_transfer_manager = None
    runner.diffusion_kv_backend = None
    runner._chunk_step_grouping = False
    runner.device = torch.device("cpu")
    return runner


def _make_step_pipeline_class(*, failing_request_ids: set[str]):
    from vllm_omni.diffusion.data import DiffusionOutput

    class _StepScheduler:
        def __init__(self, should_fail: bool):
            self._should_fail = should_fail

        def step(self, noise_pred, timestep, latents, return_dict):
            if self._should_fail:
                raise RuntimeError("scheduler step boom")
            return (latents + noise_pred,)

    class _StepPPPipeline(PipelineParallelMixin, CFGParallelMixin):
        supports_step_execution = True
        supports_step_pipeline_parallel = True

        def __init__(self, od_config):
            self.od_config = od_config

        def prepare_encode(self, state):
            steps = state.sampling.num_inference_steps or 2
            state.latents = torch.zeros(1, 2)
            state.timesteps = torch.arange(steps)
            state.scheduler = _StepScheduler(state.request_id in failing_request_ids)

        def denoise_step(self, input_batch, states=None):
            return torch.ones_like(input_batch.latents)

        def step_scheduler(self, state, noise_pred, **kwargs):
            del kwargs
            state.latents = self.scheduler_step_maybe_with_cfg(
                noise_pred,
                state.current_timestep,
                state.latents,
                False,
                per_request_scheduler=state.scheduler,
                feedback_required=state.step_index + 1 < state.total_steps,
            )
            state.step_index += 1

        def post_decode(self, state):
            return DiffusionOutput(output=state.latents)

    return _StepPPPipeline


def test_last_stage_step_scheduler_error_escalates_to_fatal_without_pp0_hang(monkeypatch):
    from vllm_omni.diffusion.data import RpcReply
    from vllm_omni.diffusion.distributed import parallel_state as ps
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput, NewRequestData
    from vllm_omni.diffusion.worker import diffusion_worker as worker_module
    from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc

    class _NeverCompletingWork:
        def wait(self):
            raise AssertionError("PP0 must not block on unpaired AsyncLatents receive")

        def is_completed(self):
            return False

    class _StageGroup:
        def __init__(self, *, is_first_rank: bool, is_last_rank: bool):
            self.world_size = 2
            self.is_first_rank = is_first_rank
            self.is_last_rank = is_last_rank
            self.sends = 0
            self.recvs = 0

        def irecv_tensor(self, tensor, src):
            self.recvs += 1
            return [_NeverCompletingWork()]

        def isend_tensor(self, tensor, dst):
            self.sends += 1
            return [_Work()]

    first_group = _StageGroup(is_first_rank=True, is_last_rank=False)
    last_group = _StageGroup(is_first_rank=False, is_last_rank=True)
    current_group = {"group": first_group}

    monkeypatch.setattr(pp_module, "get_pipeline_parallel_world_size", lambda: 2)
    monkeypatch.setattr(pp_module, "get_pp_group", lambda: current_group["group"])

    pipeline_cls = _make_step_pipeline_class(failing_request_ids={"req-fail"})
    pp0_runner = _make_step_runner(None, pp_size=2)
    pp0_runner.pipeline = pipeline_cls(pp0_runner.od_config)
    pp1_runner = _make_step_runner(None, pp_size=2)
    pp1_runner.pipeline = pipeline_cls(pp1_runner.od_config)

    req = OmniDiffusionRequest(
        request_id="req-fail",
        prompt="test",
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2),
    )
    sched_output = DiffusionSchedulerOutput(
        step_id=1,
        scheduled_new_reqs=[NewRequestData(request_id="req-fail", req=req)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        finished_req_ids=set(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )

    current_group["group"] = first_group
    pp0_out = pp0_runner.execute_stepwise(sched_output)
    assert len(pp0_out.runner_outputs) == 1
    assert first_group.recvs == 1
    assert isinstance(pp0_runner.state_cache["req-fail"].latents, AsyncLatents)

    current_group["group"] = last_group
    with pytest.raises(RuntimeError, match="scheduler step boom"):
        pp1_runner.execute_stepwise(sched_output)
    assert last_group.sends == 0
    assert "req-fail" not in pp1_runner.state_cache
    assert pp1_runner.input_batch is None

    replies: list[RpcReply] = []
    worker_proc = object.__new__(WorkerProc)
    worker_proc.gpu_id = 1
    worker_proc.od_config = pp1_runner.od_config
    worker_proc.result_mq = object()
    worker_proc._async_output_queue = None
    worker_proc._enqueue_result = replies.append
    worker_proc._is_stage_leader = lambda: True
    worker_proc.worker = SimpleNamespace(
        execute_method=lambda method, *args, **kwargs: pp1_runner.execute_stepwise(*args)
    )
    monkeypatch.setattr(ps, "get_pipeline_parallel_rank", lambda: 1)
    monkeypatch.setattr(ps, "get_pipeline_parallel_world_size", lambda: 2)
    monkeypatch.setattr(worker_module, "_cleanup_after_execution_error", lambda exc: None)

    worker_proc._execute_role_rpc(
        {
            "method": "execute_stepwise",
            "args": (sched_output,),
            "kwargs": {},
            "exec_all_ranks": True,
            "reply_roles": {"entry": "rpc-entry", "result": "rpc-result"},
        }
    )

    assert [r.rpc_id for r in replies] == ["rpc-entry", "rpc-result"]
    assert all(r.error == "scheduler step boom" for r in replies)


@pytest.mark.parametrize(("pp_size", "num_steps"), [(1, 2), (2, 1)])
def test_per_request_step_scheduler_error_stays_isolated_without_feedback_pairing(
    monkeypatch,
    pp_size: int,
    num_steps: int,
):
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput, NewRequestData

    class _LastGroup:
        world_size = pp_size
        is_first_rank = pp_size == 1
        is_last_rank = True

        def isend_tensor(self, tensor, dst):
            raise AssertionError("No feedback send expected")

    monkeypatch.setattr(pp_module, "get_pipeline_parallel_world_size", lambda: pp_size)
    monkeypatch.setattr(pp_module, "get_pp_group", _LastGroup)

    pipeline_cls = _make_step_pipeline_class(failing_request_ids={"bad"})
    runner = _make_step_runner(None, pp_size=pp_size)
    runner.pipeline = pipeline_cls(runner.od_config)

    reqs = [
        OmniDiffusionRequest(
            request_id=rid,
            prompt="test",
            sampling_params=OmniDiffusionSamplingParams(num_inference_steps=num_steps),
        )
        for rid in ("bad", "good")
    ]
    sched_output = DiffusionSchedulerOutput(
        step_id=1,
        scheduled_new_reqs=[NewRequestData(request_id=r.request_id, req=r) for r in reqs],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        finished_req_ids=set(),
        num_running_reqs=2,
        num_waiting_reqs=0,
    )

    output = runner.execute_stepwise(sched_output)
    bad_out = output.get_request_output("bad")
    good_out = output.get_request_output("good")
    assert bad_out is not None and bad_out.finished is True
    assert bad_out.result is not None and bad_out.result.error == "scheduler step boom"
    assert good_out is not None
    assert good_out.finished is (num_steps == 1)
    assert good_out.result is None or good_out.result.error is None
