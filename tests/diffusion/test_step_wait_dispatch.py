# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Main-worker wait/resume dispatch for stepwise diffusion (RFC #11195 task 2).

The scheduler already owns the deadline, the wake reason, and abort cleanup;
these tests cover what the main worker owes around it: resume once per wake
before batching (including when chunk-step grouping advances multiple steps),
let only a successful non-terminal chunk wait again, and clean up when a resume
or missing-state wake fails.

They deliberately do not import the AR-Diffusion runner: wait/resume is a main
worker capability that any step pipeline may declare.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

import vllm_omni.diffusion.worker.diffusion_model_runner as model_runner_module
from vllm_omni.diffusion.data import DiffusionKVCacheMode, DiffusionOutput
from vllm_omni.diffusion.interaction.modality_handlers.prompt import PromptSession
from vllm_omni.diffusion.models.interface import (
    step_resume_hook,
    step_wait_hook,
    supports_step_wait,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput, NewRequestData
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput, StepRequestState, StepWait
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

REQUEST_ID = "held"


@contextmanager
def _noop_forward_context(*args, **kwargs):
    del args, kwargs
    yield


class _WaitPipeline:
    """A step pipeline that declares the optional wait/resume capability."""

    def __init__(self, *, wait: StepWait | None, resume_error: Exception | None = None) -> None:
        self._wait = wait
        self._resume_error = resume_error
        self.resumed: list[tuple[StepRequestState, str]] = []
        self.waited: list[StepRequestState] = []

    def step_wait(self, state: StepRequestState) -> StepWait | None:
        self.waited.append(state)
        return self._wait

    def resume_step(self, state: StepRequestState, reason: str) -> None:
        self.resumed.append((state, reason))
        if self._resume_error is not None:
            raise self._resume_error
        state.extra["ready"] = True


class _LegacyWaitPipeline:
    """Out-of-tree pipeline declaring the deprecated AR-prefixed hook names."""

    def __init__(self, *, wait: StepWait | None) -> None:
        self._wait = wait
        self.resumed: list[tuple[StepRequestState, str]] = []
        self.waited: list[StepRequestState] = []

    def ar_diffusion_step_wait(self, state: StepRequestState) -> StepWait | None:
        self.waited.append(state)
        return self._wait

    def ar_diffusion_resume_step(self, state: StepRequestState, reason: str) -> None:
        self.resumed.append((state, reason))
        state.extra["ready"] = True


class _WaitOnlyPipeline:
    """Incomplete contract: declares ``step_wait`` without ``resume_step``."""

    def step_wait(self, state: StepRequestState) -> StepWait | None:
        del state
        return None


class _GroupedThreeStepWaitPipeline:
    """Real 3-step streaming pipeline implementing ``SupportsStepWait``."""

    supports_step_execution = True
    supports_chunk_step_grouping = True

    def __init__(self) -> None:
        self.denoise_prompt_values: list[float] = []
        self.resume_calls: list[tuple[str, int]] = []
        self.wait_calls: list[int] = []

    def prepare_encode(self, state: StepRequestState, **kwargs) -> StepRequestState:
        del kwargs
        state.timesteps = [torch.tensor(10), torch.tensor(5), torch.tensor(1)] * 2
        state.latents = torch.tensor([[0.0]])
        state.prompt_embeds = torch.full((1, 2), 1.0)
        state.interaction_sessions["prompt"] = PromptSession(version=0)
        state.chunk_num_steps = 3
        state.total_chunks = 2
        state.chunk_index = 0
        state.step_in_chunk = 0
        state.extra["held"] = False
        return state

    def denoise_step(self, input_batch, **kwargs) -> torch.Tensor:
        del kwargs
        assert input_batch.prompt_embeds is not None
        self.denoise_prompt_values.append(float(input_batch.prompt_embeds.reshape(-1)[0]))
        return torch.ones_like(input_batch.latents)

    def step_scheduler(self, state: StepRequestState, noise_pred, **kwargs) -> None:
        del noise_pred, kwargs
        state.step_in_chunk += 1
        state.step_index += 1

    def post_decode(self, state: StepRequestState, **kwargs) -> DiffusionOutput:
        del kwargs
        chunk = state.chunk_index
        state.chunk_index += 1
        state.step_in_chunk = 0
        state.extra["held"] = state.chunk_index < state.total_chunks
        return DiffusionOutput(output=torch.tensor([float(chunk)]))

    def step_wait(self, state: StepRequestState) -> StepWait | None:
        self.wait_calls.append(state.chunk_index)
        return StepWait() if state.extra.get("held") else None

    def resume_step(self, state: StepRequestState, reason: str) -> None:
        if not state.extra.get("held"):
            raise RuntimeError("Resumed a request that was not waiting")
        state.extra["held"] = False
        self.resume_calls.append((reason, state.chunk_index))
        state.prompt_embeds = torch.full((1, 2), 2.0)
        session = state.interaction_sessions["prompt"]
        assert isinstance(session, PromptSession)
        session.version += 1


def _state() -> StepRequestState:
    return StepRequestState(
        request_id=REQUEST_ID,
        sampling=OmniDiffusionSamplingParams(num_inference_steps=6),
        prompt=None,
    )


def _runner(pipeline: object, *, streaming_output: bool = False, grouping: bool = False) -> DiffusionModelRunner:
    """A runner with only what the stepwise dispatch path touches."""
    runner = object.__new__(DiffusionModelRunner)
    runner.vllm_config = None
    runner.device = torch.device("cpu")
    runner.pipeline = pipeline
    runner.cache_backend = None
    runner.offload_backend = None
    runner.state_cache = {}
    runner.input_batch = None
    runner._enable_chunk_step_grouping = grouping
    runner.od_config = SimpleNamespace(
        cache_backend=None,
        # The wave-level cleanup checks the KV mode even when nothing finished.
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        parallel_config=SimpleNamespace(data_parallel_size=1, cfg_parallel_size=1, use_hsdp=False),
        streaming_output=streaming_output,
        step_execution=True,
        diffusion_use_graph=False,
        enable_prompt_embed_cache=False,
        prompt_embed_cache_size=32,
        diffusion_attention_schedule=None,
        kv_transfer_config=None,
        cfg_kv_collect_func=None,
    )
    runner.kv_transfer_manager = SimpleNamespace(
        receive_multi_kv_cache_distributed=lambda req, cfg_kv_collect_func=None, target_device=None: None
    )
    runner.release_calls: list[list[str]] = []
    runner.install_diffusion_kv_metadata = lambda metadata: None
    runner.remove_diffusion_kv_requests = lambda ids: None

    def release_step_requests(request_ids):
        runner.release_calls.append(list(request_ids))
        for request_id in request_ids:
            runner.state_cache.pop(request_id, None)

    runner.release_step_requests = release_step_requests
    return runner


def _scheduled(
    *request_ids: str,
    step_id: int = 0,
    resumes: dict[str, str] | None = None,
) -> DiffusionSchedulerOutput:
    output = DiffusionSchedulerOutput(
        step_id=step_id,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(request_ids=list(request_ids)),
        finished_req_ids=set(),
        num_running_reqs=len(request_ids),
        num_waiting_reqs=0,
    )
    output.step_resumes.update(resumes or {})
    return output


def _scheduled_new(request_id: str = REQUEST_ID, *, num_steps: int = 6) -> DiffusionSchedulerOutput:
    req = OmniDiffusionRequest(
        prompt="initial",
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=num_steps),
        request_id=request_id,
    )
    return DiffusionSchedulerOutput(
        step_id=0,
        scheduled_new_reqs=[NewRequestData(request_id=request_id, req=req)],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        finished_req_ids=set(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )


@pytest.fixture()
def dispatch(monkeypatch):
    """Drive ``_execute_stepwise`` with the real dispatch and a stubbed core."""
    calls: list[dict] = []

    def run(runner, scheduled, *, core_result=None, core_raises=None):
        def core(self, scheduler_output, **kwargs):
            calls.append({"state": dict(self.state_cache)})
            if core_raises is not None:
                raise core_raises
            return BatchRunnerOutput.from_list(core_result or [])

        monkeypatch.setattr(DiffusionModelRunner, "_execute_stepwise_core", core)
        monkeypatch.setattr(DiffusionModelRunner, "_supports_step_mode", lambda self: True)
        return runner._execute_stepwise(
            scheduled,
            validate_kv_metadata=False,
            record_output_peak_memory=False,
        )

    return SimpleNamespace(run=run, calls=calls)


# ----------------------------------------------------------------------------
# capability detection


def test_hooks_are_found_under_both_the_neutral_and_legacy_names() -> None:
    neutral = _WaitPipeline(wait=StepWait())
    assert supports_step_wait(neutral)
    assert step_resume_hook(neutral) is not None
    assert step_wait_hook(neutral) is not None

    legacy = _LegacyWaitPipeline(wait=None)
    assert supports_step_wait(legacy)
    assert step_wait_hook(legacy) == legacy.ar_diffusion_step_wait
    assert step_resume_hook(legacy) == legacy.ar_diffusion_resume_step

    # Half a contract is not a contract: a pipeline must declare both hooks.
    assert not supports_step_wait(_WaitOnlyPipeline())
    assert not supports_step_wait(object())


def test_legacy_hook_names_dispatch_through_the_worker(dispatch) -> None:
    """Out-of-tree pipelines using the old AR-prefixed names keep working."""
    pipeline = _LegacyWaitPipeline(wait=StepWait(3))
    runner = _runner(pipeline)
    state = _state()
    runner.state_cache[REQUEST_ID] = state
    result = RunnerOutput(request_id=REQUEST_ID, result=DiffusionOutput())

    output = dispatch.run(runner, _scheduled(REQUEST_ID, resumes={REQUEST_ID: "timeout"}), core_result=[result])

    assert pipeline.resumed == [(state, "timeout")]
    assert state.extra["ready"] is True
    assert pipeline.waited == [state]
    assert output.get_request_output(REQUEST_ID).wait_for_interaction == StepWait(3)


def test_a_pipeline_without_the_capability_is_left_alone(dispatch) -> None:
    """A plain step pipeline must not gain a wait or a resume it never asked for."""
    runner = _runner(object())
    runner.state_cache[REQUEST_ID] = _state()
    plain_output = RunnerOutput(request_id=REQUEST_ID, result=DiffusionOutput())

    output = dispatch.run(runner, _scheduled(REQUEST_ID), core_result=[plain_output])

    assert output.get_request_output(REQUEST_ID).wait_for_interaction is None


# ----------------------------------------------------------------------------
# resume dispatch


@pytest.mark.parametrize("reason", ["interaction", "timeout"])
def test_resume_runs_before_the_core_builds_its_batch(dispatch, reason) -> None:
    pipeline = _WaitPipeline(wait=None)
    runner = _runner(pipeline)
    state = _state()
    runner.state_cache[REQUEST_ID] = state
    result = RunnerOutput(request_id=REQUEST_ID, result=DiffusionOutput())

    dispatch.run(runner, _scheduled(REQUEST_ID, resumes={REQUEST_ID: reason}), core_result=[result])

    # The pipeline saw the reason, and the core saw the input resume installed.
    assert pipeline.resumed == [(state, reason)]
    assert dispatch.calls[0]["state"][REQUEST_ID].extra["ready"] is True


def test_grouped_chunk_dispatches_resume_once_before_batching_and_waits_only_at_boundary(monkeypatch) -> None:
    """Through the real grouped path, a 3-step chunk resumes once before batching and waits only at the boundary."""
    pipeline = _GroupedThreeStepWaitPipeline()
    runner = _runner(pipeline, streaming_output=True, grouping=True)
    monkeypatch.setattr(model_runner_module, "set_forward_context", _noop_forward_context)

    # Chunk 0, call 1: grouped steps 0 and 1 stop before the boundary; no wait yet.
    grouped0 = runner.execute_stepwise(_scheduled_new())
    out0 = grouped0.get_request_output(REQUEST_ID)
    assert out0 is not None and out0.result is None and not out0.finished
    assert out0.wait_for_interaction is None
    assert pipeline.wait_calls == []
    assert pipeline.denoise_prompt_values == [1.0, 1.0]

    # Chunk 0, call 2: final step emits chunk 0 and latches the wait at the boundary.
    boundary0 = runner.execute_stepwise(_scheduled(REQUEST_ID, step_id=1))
    out_b0 = boundary0.get_request_output(REQUEST_ID)
    assert out_b0 is not None and out_b0.result is not None and not out_b0.finished
    assert out_b0.wait_for_interaction == StepWait()
    assert pipeline.wait_calls == [1]

    # Chunk 1, call 3: woken once; resume installs the new prompt before InputBatch caching
    # so both grouped steps see 2.0, while resume_step runs only once across the grouped call.
    grouped1 = runner.execute_stepwise(_scheduled(REQUEST_ID, step_id=2, resumes={REQUEST_ID: "interaction"}))
    out1 = grouped1.get_request_output(REQUEST_ID)
    assert out1 is not None and out1.result is None and not out1.finished
    assert out1.wait_for_interaction is None
    assert pipeline.resume_calls == [("interaction", 1)]
    assert pipeline.denoise_prompt_values == [1.0, 1.0, 1.0, 2.0, 2.0]
    assert pipeline.wait_calls == [1]

    # Chunk 1, call 4: terminal chunk finishes cleanly without consulting step_wait again.
    final = runner.execute_stepwise(_scheduled(REQUEST_ID, step_id=3))
    out_final = final.get_request_output(REQUEST_ID)
    assert out_final is not None and out_final.finished and out_final.result is not None
    assert out_final.wait_for_interaction is None
    assert pipeline.resume_calls == [("interaction", 1)]
    assert pipeline.wait_calls == [1]


def test_resume_without_cached_state_raises_and_releases_the_wave(dispatch) -> None:
    """A contract-violating wake for an uncached request fails loudly and cleans up."""
    pipeline = _WaitPipeline(wait=None)
    runner = _runner(pipeline)

    with pytest.raises(KeyError, match=REQUEST_ID):
        dispatch.run(runner, _scheduled(REQUEST_ID, resumes={REQUEST_ID: "interaction"}))

    assert pipeline.resumed == []
    assert [REQUEST_ID] in runner.release_calls
    assert dispatch.calls == []


def test_resume_without_a_pipeline_hook_is_an_error_not_a_silent_continue(dispatch) -> None:
    pipeline = _WaitOnlyPipeline()  # waits, but cannot resume
    runner = _runner(pipeline)
    runner.state_cache[REQUEST_ID] = _state()

    with pytest.raises(RuntimeError, match="no step resume hook"):
        dispatch.run(runner, _scheduled(REQUEST_ID, resumes={REQUEST_ID: "timeout"}))
    # The start-of-wave cleanup releases the (empty) finished set first; what
    # matters is that this wave's request was released after the failure.
    assert [REQUEST_ID] in runner.release_calls


# ----------------------------------------------------------------------------
# failure cleanup


def test_resume_failure_releases_the_wave_through_the_runner_boundary(dispatch) -> None:
    pipeline = _WaitPipeline(wait=None, resume_error=ValueError("fallback encoding failed"))
    runner = _runner(pipeline)
    runner.state_cache[REQUEST_ID] = _state()

    with pytest.raises(ValueError, match="fallback encoding failed"):
        dispatch.run(runner, _scheduled(REQUEST_ID, resumes={REQUEST_ID: "timeout"}))

    # The main runner's existing except path releases the wave. It needs no session
    # concept here: the AR runner overrides release_step_requests.
    # The start-of-wave cleanup releases the (empty) finished set first; what
    # matters is that this wave's request was released after the failure.
    assert [REQUEST_ID] in runner.release_calls
    assert REQUEST_ID not in runner.state_cache
    assert dispatch.calls == [], "a failed resume must not reach the core"


def test_core_failure_after_a_successful_resume_still_releases(dispatch) -> None:
    pipeline = _WaitPipeline(wait=None)
    runner = _runner(pipeline)
    runner.state_cache[REQUEST_ID] = _state()

    with pytest.raises(RuntimeError, match="denoise exploded"):
        dispatch.run(
            runner,
            _scheduled(REQUEST_ID, resumes={REQUEST_ID: "interaction"}),
            core_raises=RuntimeError("denoise exploded"),
        )

    # The resume ran, then the core failed; the wave is still released.
    assert [reason for _, reason in pipeline.resumed] == ["interaction"]
    # The start-of-wave cleanup releases the (empty) finished set first; what
    # matters is that this wave's request was released after the failure.
    assert [REQUEST_ID] in runner.release_calls
    assert REQUEST_ID not in runner.state_cache


# ----------------------------------------------------------------------------
# letting a chunk wait again


@pytest.mark.parametrize(
    ("finished", "result", "expect_wait"),
    [
        (False, DiffusionOutput(), True),  # a clean, non-terminal chunk
        (True, DiffusionOutput(), False),  # nothing left to resume
        (False, None, False),  # no chunk boundary reached
        (False, DiffusionOutput(error="boom"), False),  # already failing
    ],
)
def test_only_a_successful_nonterminal_chunk_may_wait_again(dispatch, finished, result, expect_wait) -> None:
    pipeline = _WaitPipeline(wait=StepWait(2))
    runner = _runner(pipeline)
    state = _state()
    runner.state_cache[REQUEST_ID] = state
    member = RunnerOutput(request_id=REQUEST_ID, finished=finished, result=result)

    output = dispatch.run(runner, _scheduled(REQUEST_ID), core_result=[member])

    applied = output.get_request_output(REQUEST_ID).wait_for_interaction
    if expect_wait:
        assert applied == StepWait(2)
        assert pipeline.waited == [state]
    else:
        assert applied is None
        assert pipeline.waited == []


def test_a_wait_is_never_applied_to_a_request_without_state(dispatch) -> None:
    pipeline = _WaitPipeline(wait=StepWait())
    runner = _runner(pipeline)
    member = RunnerOutput(request_id=REQUEST_ID, result=DiffusionOutput())

    output = dispatch.run(runner, _scheduled(REQUEST_ID), core_result=[member])

    assert output.get_request_output(REQUEST_ID).wait_for_interaction is None
    assert pipeline.waited == []


def test_a_chunk_that_does_not_wait_is_not_annotated(dispatch) -> None:
    pipeline = _WaitPipeline(wait=None)
    runner = _runner(pipeline)
    runner.state_cache[REQUEST_ID] = _state()
    member = RunnerOutput(request_id=REQUEST_ID, result=DiffusionOutput())

    output = dispatch.run(runner, _scheduled(REQUEST_ID), core_result=[member])

    assert output.get_request_output(REQUEST_ID).wait_for_interaction is None
    # The hook was still consulted: ``None`` is the pipeline's decision, not a skip.
    assert len(pipeline.waited) == 1
