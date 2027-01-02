# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import queue
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4

import janus
import msgspec
import pytest
import torch
from prometheus_client import REGISTRY
from pytest_mock import MockerFixture
from vllm.config import VllmConfig
from vllm.lora.request import LoRARequest
from vllm.outputs import CompletionOutput, RequestError, RequestOutput
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, EngineCoreRequest, FinishReason
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.metrics.stats import IterationStats
from vllm.v1.request import RequestStatus

from tests.helpers.full_payload import (
    QWEN2_5_THINKER_PAYLOAD_BUILDER,
    WaitingReceiver,
    make_new_request_data,
    make_shm_data_plane,
)
from tests.helpers.stage_metadata import make_stage_metadata, stage_metadata_for_client
from tests.helpers.tokenizer import make_stop_string_tokenizer
from vllm_omni.config.model import OmniModelConfig
from vllm_omni.data_entry_keys import returns_stage_payload
from vllm_omni.distributed.omni_connectors.utils.kv_utils import PER_SAMPLE_KV_COUNT_KEY
from vllm_omni.distributed.omni_coordinator import (
    ReplicaInfo,
    ReplicaList,
    ReplicaStatus,
    RoundRobinBalancer,
)
from vllm_omni.distributed.weight_sharing.runtime import SharingRuntime
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs, OmniEngineCoreRequest
from vllm_omni.engine.errors import NativeKVHandoffError
from vllm_omni.engine.messages import (
    AbortRequestMessage,
    AbortResultMessage,
    AddCompanionRequestMessage,
    CollectiveRPCRequestMessage,
    CollectiveRPCResultMessage,
    EngineQueueMessage,
    ErrorMessage,
    InteractionMessage,
    NextStageInputMessage,
    OutputMessage,
    ShutdownRequestMessage,
    StageMetricsMessage,
    StageSubmissionMessage,
)
from vllm_omni.engine.orchestrator import (
    Orchestrator,
    OrchestratorRequestState,
    StreamingSegmentState,
    _build_terminal_empty_output,
)
from vllm_omni.engine.orchestrator_monitor import OrchestratorMonitorBase
from vllm_omni.engine.serialization import deserialize_additional_information, serialize_additional_information
from vllm_omni.engine.stage_init_utils import StageMetadata
from vllm_omni.engine.stage_pool import StagePool, StageUnavailableError
from vllm_omni.entrypoints.client_request_state import ClientRequestState
from vllm_omni.entrypoints.openai.stage_params import merge_llm_sampling_params
from vllm_omni.entrypoints.utils import coerce_param_message_types
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniSamplingParams
from vllm_omni.metrics import OmniPrometheusMetrics
from vllm_omni.metrics import definitions as metric_defs
from vllm_omni.metrics.stats import StageRequestStats, StageStats
from vllm_omni.model_executor.models.covo_audio.config_covo_audio import COVO_AUDIO_TOKEN_INDEX
from vllm_omni.model_executor.stage_input_processors import (
    covo_audio,
    forced_aligner,
    qwen2_5_omni,
    qwen3_omni,
    step_audio2,
)
from vllm_omni.outputs import OmniRequestOutput, StagePostWarmupMemoryStats
from vllm_omni.outputs.output_processor import MultimodalOutputProcessor
from vllm_omni.request import OmniRequest
from vllm_omni.watermarking import AudioTensor, AudioWatermarkerBase, Watermarker
from vllm_omni.watermarking.metrics import WatermarkStatus

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# Request ids of the calls in a run chain; each call gets a fresh id.
_CALL1_REQUEST_ID = "req-run-call1"
_CALL2_REQUEST_ID = "req-run-call2"
_CALL3_REQUEST_ID = "req-run-call3"
# Tokens each stage produces, and the input the orchestrator builds for the next stage from them.
_STAGE0_OUTPUT_TOKEN_IDS = (3, 4)
_STAGE1_INPUT_TOKEN_IDS = (7, 8, 9)
_STAGE2_INPUT_TOKEN_IDS = (12, 13, 14)
_STAGE2_OUTPUT_TOKEN_IDS = (15, 16)
_COVO_CODEC_TOKEN_IDS = (COVO_AUDIO_TOKEN_INDEX + 1, COVO_AUDIO_TOKEN_INDEX + 2)
_CHAT_PROMPT_TOKEN_IDS = (151644, 872, 5, 151644, 77091)
_QWEN2_5_TALKER_PROMPT_LEN = len(_CHAT_PROMPT_TOKEN_IDS) + 2
_QWEN3_TALKER_PROMPT_LEN = 12


class FakeRunningCounter:
    def __init__(self) -> None:
        self.value = 0

    def increment(self) -> None:
        self.value += 1

    def decrement(self) -> None:
        self.value -= 1


@pytest.mark.asyncio
async def test_engine_dead_broadcasts_fatal_to_rpc_waiters(monkeypatch: pytest.MonkeyPatch) -> None:
    rpc_queue: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=rpc_queue,
        stage_pools=[],
        stage_metadata=[],
    )

    async def wait_for_requests() -> None:
        await asyncio.Event().wait()

    async def fail_outputs() -> None:
        raise EngineDeadError("stage engine died")

    monkeypatch.setattr(orchestrator, "_request_handler", wait_for_requests)
    monkeypatch.setattr(orchestrator, "_orchestration_output_handler", fail_outputs)

    await orchestrator.run()

    fatal = rpc_queue.get_nowait()
    assert isinstance(fatal, ErrorMessage)
    assert fatal.fatal is True
    assert "stage engine died" in fatal.error


@dataclass
class OrchestratorFixture:
    orchestrator: Orchestrator
    request_sync_q: Any
    output_sync_q: Any
    queues: tuple[janus.Queue, ...]
    thread: threading.Thread
    result_future: concurrent.futures.Future[None]


@dataclass
class FakePromptRequest:
    request_id: str
    prompt_token_ids: list[int]
    resumable: bool = True


class FakeStageClient:
    sample_rate: int

    def __init__(
        self,
        *,
        stage_type: str = "llm",
        final_output: bool = False,
        final_output_type: str = "text",
        next_inputs: list[dict] | None = None,
        engine_input_source: list[int] | None = None,
        is_comprehension: bool = False,
        model_stage: str | None = None,
        kv_sender_info: dict[str, Any] | None = None,
        custom_process_input_func: Callable[..., list[dict]] | None = None,
    ) -> None:
        self.stage_id = 0
        self.replica_id = 0
        self.client_addresses: dict[str, str] = {}
        self.stage_type = stage_type
        self.final_output = final_output
        self.final_output_type = final_output_type
        self.default_sampling_params = SamplingParams(max_tokens=1)
        self.requires_multimodal_data = False
        self.engine_input_source = list(engine_input_source or [0])
        self.is_comprehension = is_comprehension
        self.model_stage = model_stage
        self.next_inputs = list(next_inputs or [])
        if custom_process_input_func is None and stage_type != "diffusion":
            custom_process_input_func = self._return_next_inputs
        self.custom_process_input_func = custom_process_input_func
        self._kv_sender_info = dict(kv_sender_info) if kv_sender_info is not None else None
        self.add_request_calls: list[tuple] = []
        self.abort_calls: list[list[str]] = []
        self.collective_rpc_calls: list[tuple[str, float | None, tuple[Any, ...], dict[str, Any]]] = []
        self.shutdown_calls = 0
        self._engine_core_outputs: queue.Queue[Any] = queue.Queue()
        self._diffusion_outputs: queue.Queue[Any] = queue.Queue()

    # Orchestrator-facing interface.
    async def add_request_async(self, *args, **kwargs) -> None:
        self.add_request_calls.append(args)

    async def get_output_async(self):
        try:
            return self._engine_core_outputs.get_nowait()
        except queue.Empty:
            return OmniEngineCoreOutputs()

    def get_diffusion_output_nowait(self):
        try:
            return self._diffusion_outputs.get_nowait()
        except queue.Empty:
            return None

    def set_engine_outputs(self, outputs) -> None:
        return None

    def _return_next_inputs(self, *_args, **_kwargs) -> list[dict]:
        return list(self.next_inputs)

    async def abort_requests_async(self, request_ids: list[str]) -> None:
        self.abort_calls.append(list(request_ids))

    async def collective_rpc_async(
        self,
        *,
        method: str,
        timeout: float | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        normalized_kwargs = dict(kwargs or {})
        self.collective_rpc_calls.append((method, timeout, args, normalized_kwargs))
        return {
            "supported": False,
            "todo": True,
            "reason": f"{self.__class__.__name__}.collective_rpc_async is not implemented yet",
        }

    def get_kv_sender_info(self) -> dict[str, Any] | None:
        if self._kv_sender_info is None:
            return None
        return dict(self._kv_sender_info)

    def get_payload_sender_info(self) -> dict[str, Any] | None:
        return None

    def check_health(self) -> None:
        return None

    def shutdown(self) -> None:
        self.shutdown_calls += 1

    # Test helpers for seeding fake stage outputs.
    def push_engine_core_outputs(self, outputs) -> None:
        self._engine_core_outputs.put_nowait(outputs)

    def push_diffusion_output(self, output) -> None:
        self._diffusion_outputs.put_nowait(output)


def test_terminal_empty_audio_output_uses_stage_sample_rate() -> None:
    final_stage = FakeStageClient(final_output=True, final_output_type="audio")
    final_stage.sample_rate = 44100
    final_pool = StagePool(0, [final_stage])

    terminal_output = _build_terminal_empty_output(
        "req-1",
        final_output_type="audio",
        audio_sample_rate=final_pool._infer_audio_sample_rate(),
    )

    assert terminal_output.outputs[0].multimodal_output["sr"] == 44100


class FakeCollectiveRpcStageClient(FakeStageClient):
    def __init__(self, *args, rpc_result: Any = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.rpc_result = rpc_result

    async def collective_rpc_async(
        self,
        *,
        method: str,
        timeout: float | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        normalized_kwargs = dict(kwargs or {})
        self.collective_rpc_calls.append((method, timeout, args, normalized_kwargs))
        return self.rpc_result


class FakeOutputProcessor:
    def __init__(self, *, request_outputs: list[Any] | None = None) -> None:
        self.request_outputs = list(request_outputs or [])
        self.request_states: dict[str, object] = {}
        self.add_request_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.abort_calls: list[list[str]] = []

    def add_request(self, *args, **kwargs) -> None:
        self.add_request_calls.append((args, kwargs))
        return None

    def process_outputs(self, *_args, **_kwargs):
        return SimpleNamespace(
            request_outputs=list(self.request_outputs),
            reqs_to_abort=[],
        )

    def abort_requests(self, request_ids, internal: bool = False):
        aborted_ids, _outputs = self.abort_requests_collecting_outputs(request_ids, internal=internal)
        return aborted_ids

    def abort_requests_collecting_outputs(self, request_ids, *, internal: bool = False, commit_state: bool = True):
        """Mirror MultimodalOutputProcessor collecting for AR abort-prefix tests."""
        del internal, commit_state
        ids = list(request_ids)
        self.abort_calls.append(ids)
        outputs: list[RequestOutput] = []
        for rid in ids:
            seeded = next(
                (ro for ro in self.request_outputs if getattr(ro, "request_id", None) == rid),
                None,
            )
            token_ids = list(seeded.outputs[0].token_ids) if seeded is not None and seeded.outputs else [1, 2]
            # Intentionally stamp an internal-looking id on the RequestOutput so
            # StagePool must re-key by the orchestrator id it passed in.
            outputs.append(
                _build_request_output(
                    f"engine-internal-{rid}",
                    token_ids=token_ids,
                    finished=True,
                    finish_reason="abort",
                )
            )
        return ids, outputs

    def update_scheduler_stats(self, _scheduler_stats) -> None:
        return None


class IterationStatsOutputProcessor(FakeOutputProcessor):
    def process_outputs(self, *_args, **kwargs):
        iteration_stats = kwargs.get("iteration_stats")
        if iteration_stats is None and len(_args) >= 3:
            iteration_stats = _args[2]
        assert iteration_stats is not None
        iteration_stats.num_generation_tokens += 3
        return super().process_outputs(*_args, **kwargs)


class RecordingOutputProcessor(FakeOutputProcessor):
    def __init__(self, *, request_outputs: list[object] | None = None) -> None:
        super().__init__(request_outputs=request_outputs)
        self.process_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def process_outputs(self, *args, **kwargs):
        self.process_calls.append((args, kwargs))
        return super().process_outputs(*args, **kwargs)


class RecordingStatLogger:
    def __init__(self) -> None:
        self.records: list[tuple[Any, Any, int]] = []
        self.removed_memory_snapshots: list[int] = []

    def record(self, scheduler_stats, iteration_stats, *, engine_idx: int = 0) -> None:
        self.records.append((scheduler_stats, iteration_stats, engine_idx))

    def remove_stage_post_warmup_memory(self, *, engine_idx: int) -> None:
        self.removed_memory_snapshots.append(engine_idx)


def _sampling_params(max_tokens: int = 4) -> SamplingParams:
    return SamplingParams(max_tokens=max_tokens)


def _engine_core_outputs(tag: str, timestamp: float) -> OmniEngineCoreOutputs:
    return OmniEngineCoreOutputs(outputs=[OmniEngineCoreOutput(request_id=tag, new_token_ids=[])], timestamp=timestamp)


def _terminal_engine_core_outputs(
    request_id: str,
    timestamp: float = 1.0,
    *,
    finish_reason: FinishReason = FinishReason.STOP,
) -> EngineCoreOutputs:
    return EngineCoreOutputs(
        outputs=[
            EngineCoreOutput(
                request_id=request_id,
                new_token_ids=[],
                finish_reason=finish_reason,
            )
        ],
        timestamp=timestamp,
        finished_requests={request_id},
    )


def _error_engine_core_outputs(
    request_id: str,
    reason: str,
) -> EngineCoreOutputs:
    """Terminal ERROR output as emitted by the oversized-chunk rejection."""
    return EngineCoreOutputs(
        outputs=[
            EngineCoreOutput(
                request_id=request_id,
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                stop_reason=reason,
            )
        ],
        timestamp=1.0,
        finished_requests={request_id},
    )


def _build_request_output(
    request_id: str,
    *,
    token_ids: list[int] | None = None,
    prompt_token_ids: list[int] | None = None,
    finished: bool = True,
    text: str = "test",
    finish_reason: str | None = None,
) -> RequestOutput:
    completion = CompletionOutput(
        index=0,
        text=text,
        token_ids=list(token_ids or [1, 2]),
        cumulative_logprob=0.0,
        logprobs=None,
        finish_reason=(finish_reason if finish_reason is not None else ("stop" if finished else None)),
        stop_reason=None,
    )
    return RequestOutput(
        request_id=request_id,
        prompt="prompt",
        prompt_token_ids=list(prompt_token_ids or [10, 11]),
        prompt_logprobs=None,
        outputs=[completion],
        finished=finished,
        metrics=None,
        lora_request=None,
    )


def _build_stage_pools(
    stage_clients: list[list[FakeStageClient]],
    *,
    output_processors: list[FakeOutputProcessor | MultimodalOutputProcessor] | None = None,
    stage_vllm_configs: list[object] | None = None,
) -> list[StagePool]:
    """Build StagePool list from per-stage replica lists.

    ``stage_clients[i]`` is the list of FakeStageClient replicas for stage i.
    """
    num_stages = len(stage_clients)
    if output_processors is None:
        output_processors = [FakeOutputProcessor() for _ in stage_clients]
    if stage_vllm_configs is None:
        stage_vllm_configs = [SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)) for _ in stage_clients]

    pools: list[StagePool] = []
    for stage_id in range(num_stages):
        clients = stage_clients[stage_id]
        if clients[0].stage_type == "diffusion":
            pools.append(StagePool(stage_id, clients[0]))
        else:
            pools.append(
                StagePool(
                    stage_id,
                    clients,
                    output_processor=output_processors[stage_id],
                    stage_vllm_config=stage_vllm_configs[stage_id],
                )
            )
    return pools


def _build_harness(
    stage_clients: list[FakeStageClient],
    *,
    output_processors: list[FakeOutputProcessor | MultimodalOutputProcessor] | None = None,
    stage_vllm_configs: list[object] | None = None,
    async_chunk: bool = False,
    log_stats: bool = False,
    stage_pools: list[StagePool] | None = None,
    stage_metadata: list[StageMetadata] | None = None,
    weight_sharing: SharingRuntime | None = None,
    dit_load_aware_config: list[dict[str, Any]] | None = None,
) -> OrchestratorFixture:
    """Build an Orchestrator test harness.

    Accepts either pre-built ``stage_pools`` or flat lists of single-replica
    clients/processors. ``dit_load_aware_config`` enables the DTPS pair
    wiring at construction time (same path as production startup).
    """
    if stage_pools is None:
        # Wrap flat lists into per-stage single-replica lists.
        nested_clients = [[c] for c in stage_clients]
        stage_pools = _build_stage_pools(
            nested_clients,
            output_processors=output_processors,
            stage_vllm_configs=stage_vllm_configs,
        )

    ready_future: concurrent.futures.Future[tuple[Orchestrator, janus.Queue, janus.Queue, janus.Queue]] = (
        concurrent.futures.Future()
    )
    result_future: concurrent.futures.Future[None] = concurrent.futures.Future()

    def _runner() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def _run() -> None:
            request_queue = janus.Queue()
            output_queue = janus.Queue()
            rpc_queue = janus.Queue()
            orchestrator = Orchestrator(
                request_async_queue=request_queue.async_q,
                output_async_queue=output_queue.async_q,
                rpc_async_queue=rpc_queue.async_q,
                stage_pools=stage_pools,
                stage_metadata=stage_metadata
                or [
                    stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(stage_pools)
                ],
                async_chunk=async_chunk,
                log_stats=log_stats,
                dit_load_aware_config=dit_load_aware_config,
            )
            orchestrator.weight_sharing = weight_sharing
            ready_future.set_result((orchestrator, request_queue, output_queue, rpc_queue))
            await orchestrator.run()

        try:
            loop.run_until_complete(_run())
            result_future.set_result(None)
        except Exception as exc:
            result_future.set_exception(exc)
        finally:
            try:
                pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                asyncio.set_event_loop(None)
                loop.close()

    thread = threading.Thread(target=_runner, daemon=True, name="test-orchestrator")
    thread.start()

    orchestrator, request_queue, output_queue, rpc_queue = ready_future.result(timeout=5)
    return OrchestratorFixture(
        orchestrator=orchestrator,
        request_sync_q=request_queue.sync_q,
        output_sync_q=output_queue.sync_q,
        queues=(request_queue, output_queue, rpc_queue),
        thread=thread,
        result_future=result_future,
    )


async def _shutdown_orchestrator(orchestrator_fixture: OrchestratorFixture) -> None:
    orchestrator_fixture.request_sync_q.put_nowait(ShutdownRequestMessage())
    await asyncio.to_thread(orchestrator_fixture.thread.join, 5)
    if orchestrator_fixture.thread.is_alive():
        raise AssertionError("Timed out waiting for orchestrator thread shutdown")
    orchestrator_fixture.result_future.result(timeout=0)


async def _wait_for(predicate, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for predicate")
        await asyncio.sleep(0.01)


async def _get_output_message(orchestrator_fixture: OrchestratorFixture, *, timeout: float = 2.0) -> OutputMessage:
    deadline = time.monotonic() + timeout
    while True:
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for orchestrator output")
        try:
            msg = orchestrator_fixture.output_sync_q.get_nowait()
        except queue.Empty:
            await asyncio.sleep(0.01)
            continue
        if isinstance(msg, OutputMessage):
            return msg


def _get_messages_until_response(
    orchestrator_fixture: OrchestratorFixture, *, timeout: float = 2.0
) -> list[EngineQueueMessage]:
    """Return the emitted messages up to and including a call's response: a next stage input or an output."""
    messages: list[EngineQueueMessage] = []
    while True:
        message = orchestrator_fixture.output_sync_q.get(timeout=timeout)
        messages.append(message)
        if isinstance(message, (NextStageInputMessage, OutputMessage)):
            return messages


def _drain_messages(orchestrator_fixture: OrchestratorFixture) -> list[EngineQueueMessage]:
    messages = []
    while not orchestrator_fixture.output_sync_q.empty():
        messages.append(orchestrator_fixture.output_sync_q.get_nowait())
    return messages


async def _get_error_message(orchestrator_fixture: OrchestratorFixture, *, timeout: float = 2.0) -> ErrorMessage:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            msg = orchestrator_fixture.output_sync_q.get_nowait()
        except queue.Empty:
            await asyncio.sleep(0.01)
            continue
        if isinstance(msg, ErrorMessage):
            return msg
        if isinstance(msg, OutputMessage):
            raise AssertionError("Received OutputMessage instead of ErrorMessage")
    raise AssertionError("Timed out waiting for orchestrator error")


async def _assert_run_call_rejected(
    orchestrator_fixture: OrchestratorFixture, receiver: FakeStageClient, msg: NextStageInputMessage
) -> None:
    """Send msg as the next call and check it fails with a 400 without reaching its receiver."""
    _enqueue_downstream_call(orchestrator_fixture, msg, _CALL2_REQUEST_ID)
    error = await _get_error_message(orchestrator_fixture)
    assert (error.request_id, error.status_code) == (_CALL2_REQUEST_ID, 400)
    assert receiver.add_request_calls == []
    assert orchestrator_fixture.thread.is_alive()


async def _get_rpc_message(
    orchestrator_fixture: OrchestratorFixture,
    *,
    timeout: float = 2.0,
) -> CollectiveRPCResultMessage:
    deadline = time.monotonic() + timeout
    rpc_sync_q = orchestrator_fixture.queues[2].sync_q
    while True:
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for orchestrator rpc output")
        try:
            return rpc_sync_q.get_nowait()
        except queue.Empty:
            await asyncio.sleep(0.01)


async def _enqueue_add_request(
    orchestrator_fixture: OrchestratorFixture,
    *,
    request_id: str,
    prompt,
    original_prompt,
    sampling_params_list,
    final_stage_id: int,
    final_output_stage_ids: list[int] | None = None,
    yield_stage_id: int | None = None,
    entry_stage_id: int = 0,
    lora_request: LoRARequest | None = None,
    request_artifact_dirs: list[str] | None = None,
) -> None:
    orchestrator_fixture.request_sync_q.put_nowait(
        StageSubmissionMessage(
            type="add_request",
            request_id=request_id,
            prompt=prompt,
            original_prompt=original_prompt,
            output_prompt_text=None,
            sampling_params_list=sampling_params_list,
            final_stage_id=final_stage_id,
            final_output_stage_ids=final_output_stage_ids,
            yield_stage_id=yield_stage_id,
            preprocess_ms=0.0,
            request_timestamp=time.time(),
            enqueue_ts=time.perf_counter(),
            entry_stage_id=entry_stage_id,
            lora_request=lora_request,
            request_artifact_dirs=request_artifact_dirs,
        )
    )


async def _enqueue_abort_request(orchestrator_fixture: OrchestratorFixture, request_ids: list[str]) -> None:
    orchestrator_fixture.request_sync_q.put_nowait(AbortRequestMessage(request_ids=request_ids))


@pytest.fixture(params=["0", "1"], ids=["legacy", "event-driven"])
def orchestrator_factory(request, monkeypatch):
    # Every scenario runs on both orchestration loops, which must behave identically.
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", request.param)
    fixtures: list[OrchestratorFixture] = []

    def _factory(*args, **kwargs) -> OrchestratorFixture:
        fixture = _build_harness(*args, **kwargs)
        assert fixture.orchestrator._event_driven_orch is (request.param == "1")
        fixtures.append(fixture)
        return fixture

    yield _factory

    for fixture in fixtures:
        if fixture.thread.is_alive():
            fixture.request_sync_q.put_nowait(ShutdownRequestMessage())
            fixture.thread.join(timeout=5)
        for q in fixture.queues:
            q.close()


# ---------------------------------------------------------------------------
# Existing single-replica tests (adapted to StagePool interface)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_two_stage_llm(orchestrator_factory) -> None:
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(
        stage_type="llm",
        final_output=True,
        next_inputs=[{"prompt_token_ids": [7, 8, 9]}],
    )
    processors = [
        FakeOutputProcessor(request_outputs=[_build_request_output("req-llm", token_ids=[3, 4], finished=True)]),
        FakeOutputProcessor(request_outputs=[_build_request_output("req-llm", token_ids=[10, 11], finished=True)]),
    ]
    orchestrator_fixture = orchestrator_factory([stage0, stage1], output_processors=processors)
    request = SimpleNamespace(request_id="req-llm", prompt_token_ids=[1, 2, 3])

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-llm",
            prompt=request,
            original_prompt={"prompt": "hello"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )

        await _wait_for(lambda: len(stage0.add_request_calls) == 1)
        stage0.push_engine_core_outputs(_engine_core_outputs("stage0-raw", 1.0))

        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        stage1_request = stage1.add_request_calls[0][0]
        assert stage1_request.request_id == "req-llm"
        # v0.34 packs prompt token ids as an int32 ndarray (see
        # build_engine_core_request_from_tokens); compare in list space.
        assert stage1_request.prompt_token_ids.tolist() == [7, 8, 9]

        stage1.push_engine_core_outputs(_engine_core_outputs("stage1-raw", 2.0))

        output_msg = await _get_output_message(orchestrator_fixture)

        assert output_msg.request_id == "req-llm"
        assert output_msg.stage_id == 1
        assert output_msg.finished is True
        assert output_msg.engine_outputs.request_id == "req-llm"
        assert "req-llm" not in orchestrator_fixture.orchestrator.request_states
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


def _full_payload_stage_config(stage_id: int) -> VllmConfig:
    model_config = object.__new__(OmniModelConfig)
    model_config.stage_id = stage_id
    model_config.max_model_len = 64
    model_config.async_chunk = False
    model_config.requires_full_payload_input = stage_id > 0
    model_config.supports_native_mrv2_data_plane = True
    vllm_config = object.__new__(VllmConfig)
    vllm_config.model_config = model_config
    return vllm_config


class _SpeechStageClient(FakeStageClient):
    def __init__(self, *, late_batch: OmniEngineCoreOutputs | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.late_batch = late_batch
        self.worker_abort: Callable[[set[str]], None] | None = None
        self.released: list[str] = []

    async def abort_requests_async(self, request_ids: list[str]) -> None:
        await super().abort_requests_async(request_ids)
        if self.worker_abort is not None:
            await asyncio.to_thread(self.worker_abort, set(request_ids))
        if self.late_batch is not None:
            self.push_engine_core_outputs(self.late_batch)
            self.late_batch = None

    async def call_utility_async(self, method: str, request_ids: list[str]) -> None:
        assert method == "omni_release_request_resources"
        self.released.extend(request_ids)


class _CountingOutputProcessor(MultimodalOutputProcessor):
    handled_batches = 0

    def process_outputs(self, *args, **kwargs):
        processed = super().process_outputs(*args, **kwargs)
        self.handled_batches += 1
        return processed


def _speech_batch(
    token_ids: tuple[int, ...], finish_reason: FinishReason | None = None, *, request_id: str = _CALL1_REQUEST_ID
) -> OmniEngineCoreOutputs:
    output = OmniEngineCoreOutput(
        request_id=request_id,
        new_token_ids=list(token_ids),
        finish_reason=finish_reason,
        stop_reason="engine failure" if finish_reason == FinishReason.ERROR else None,
    )
    return OmniEngineCoreOutputs(outputs=[output], timestamp=1.0)


async def _start_qwen2_5_speech(
    orchestrator_factory: Callable[..., OrchestratorFixture],
    thinker_params: dict[str, Any],
    *,
    run: bool = False,
    late_batch: OmniEngineCoreOutputs | None = None,
    request_id: str = _CALL1_REQUEST_ID,
    talker_state: str = "local",
    forced_aligner_tail: bool = False,
    output_stage_ids: list[int] | None = None,
) -> tuple[OrchestratorFixture, list[_SpeechStageClient], list[Any]]:
    tokenizer = make_stop_string_tokenizer()
    clients = [
        _SpeechStageClient(final_output=True, late_batch=late_batch),
        _SpeechStageClient(custom_process_input_func=qwen2_5_omni.thinker2talker_token_only),
        _SpeechStageClient(
            final_output=True,
            final_output_type="audio",
            custom_process_input_func=qwen2_5_omni.talker2code2wav_token_only,
        ),
    ]
    if forced_aligner_tail:
        clients.append(
            _SpeechStageClient(
                final_output=True,
                final_output_type=forced_aligner.TIMESTAMPS_MODALITY,
                custom_process_input_func=forced_aligner.code2wav2aligner,
            )
        )
    processors = [
        _CountingOutputProcessor(tokenizer, log_stats=False),
        *(FakeOutputProcessor() for _ in clients[1:]),
    ]
    stage_configs = [_full_payload_stage_config(stage_id) for stage_id in range(len(clients))]
    orchestrator_fixture = orchestrator_factory(clients, output_processors=processors, stage_vllm_configs=stage_configs)
    talker_pool = orchestrator_fixture.orchestrator.stage_pools[1]
    if talker_state == "down":
        talker_pool.add_client("tcp://talker", clients[1], replica_id=0)
        talker_pool.attach_hub(_RoutingHub([_routing_replica("tcp://talker", ReplicaStatus.DOWN, stage_id=1)]))
        talker_pool.attach_load_balancer(RoundRobinBalancer())
    elif talker_state == "detached":
        talker_pool.evict_replica(0)
    await _add_speech_request(
        orchestrator_fixture, thinker_params, run=run, request_id=request_id, output_stage_ids=output_stage_ids
    )
    await _wait_for(lambda: len(clients[0].add_request_calls) == 1)
    return orchestrator_fixture, clients, processors


async def _add_speech_request(
    orchestrator_fixture: OrchestratorFixture,
    thinker_params: dict[str, Any],
    *,
    run: bool = False,
    request_id: str,
    output_stage_ids: list[int] | None = None,
) -> None:
    pools = orchestrator_fixture.orchestrator.stage_pools
    merged = merge_llm_sampling_params(
        SamplingParams(detokenize=True), pools[0].stage_vllm_config, thinker_params, None
    )
    params = coerce_param_message_types([merged, *(_sampling_params() for _ in pools[1:])], is_streaming=False)
    await _enqueue_add_request(
        orchestrator_fixture,
        request_id=request_id,
        prompt=msgspec.structs.replace(_processed_request(request_id, params[0]), external_req_id=request_id),
        original_prompt={"prompt": "hello"},
        sampling_params_list=params,
        final_stage_id=len(pools) - 1,
        final_output_stage_ids=output_stage_ids,
        yield_stage_id=0 if run else None,
    )


async def _finish_and_collect(
    orchestrator_fixture: OrchestratorFixture,
    processor: _CountingOutputProcessor,
    *,
    batches: int,
    request_id: str = _CALL1_REQUEST_ID,
) -> list[EngineQueueMessage]:
    await _wait_for(lambda: request_id not in orchestrator_fixture.orchestrator.request_states)
    await _wait_for(lambda: processor.handled_batches == batches)
    await _shutdown_orchestrator(orchestrator_fixture)
    return _drain_messages(orchestrator_fixture)


def _assert_reply_without_speech(messages: list[EngineQueueMessage], *, run: bool, text: str) -> None:
    expected = [(OutputMessage, 2, True)] if run else [(OutputMessage, 0, False), (OutputMessage, 2, True)]
    assert [(type(message), message.stage_id, message.finished) for message in messages] == expected
    assert messages[0].engine_outputs.outputs[0].text == text
    completion = messages[-1].engine_outputs.outputs[0]
    assert completion.multimodal_output["audio"].numel() == 0
    assert completion.multimodal_output["skip_generation"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("run", [False, True], ids=["chat", "run"])
@pytest.mark.parametrize(
    "late_finish", [None, FinishReason.LENGTH, FinishReason.ERROR], ids=["running", "late-finish", "late-error"]
)
async def test_first_token_stop_string_finishes_without_talker(orchestrator_factory, run, late_finish) -> None:
    late_batch = _speech_batch((1,), late_finish) if late_finish is not None else None
    orchestrator_fixture, clients, processors = await _start_qwen2_5_speech(
        orchestrator_factory, {"max_tokens": 8, "stop": "assist"}, run=run, late_batch=late_batch
    )
    clients[0].push_engine_core_outputs(_speech_batch((2,)))

    await _wait_for(lambda: clients[0].released == [_CALL1_REQUEST_ID])
    messages = await _finish_and_collect(orchestrator_fixture, processors[0], batches=1 if late_batch is None else 2)
    _assert_reply_without_speech(messages, run=run, text="")
    assert clients[0].abort_calls == [[_CALL1_REQUEST_ID]]
    assert clients[1].add_request_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["eos", "length"])
async def test_one_token_reply_that_keeps_its_stop_string_has_no_speech(orchestrator_factory, ending) -> None:
    eos_token_id = 7
    next_token_id, finish_reason = (eos_token_id, FinishReason.STOP) if ending == "eos" else (1, FinishReason.LENGTH)
    request_id = f"keep-{uuid4().hex}"
    orchestrator_fixture, clients, processors = await _start_qwen2_5_speech(
        orchestrator_factory,
        {"max_tokens": 2, "stop": "assist", "include_stop_str_in_output": True, "stop_token_ids": [eos_token_id]},
        request_id=request_id,
        late_batch=_speech_batch((next_token_id,), finish_reason, request_id=request_id),
    )
    thinker = make_shm_data_plane(0, QWEN2_5_THINKER_PAYLOAD_BUILDER)
    reader = WaitingReceiver(OmniRequest("reader", [0], _sampling_params(), None, external_req_id=request_id))
    rows = torch.arange(16.0).reshape(4, 4)
    try:
        thinker.register_request(make_new_request_data(clients[0].add_request_calls[0][0]))
        for token_id, hidden in ((2, rows[:3]), (next_token_id, rows[3:])):
            thinker.enqueue_outputs(
                req_ids=[request_id], inter_stage_outputs=[{"hidden": hidden}], sampled_token_ids=[[token_id]]
            )
        await asyncio.to_thread(thinker.drain_outputs)
        assert await asyncio.to_thread(thinker.request_terminal, {request_id}) == 1
        assert clients[0].abort_calls == []

        clients[0].push_engine_core_outputs(_speech_batch((2,), request_id=request_id))
        messages = await _finish_and_collect(orchestrator_fixture, processors[0], batches=2, request_id=request_id)
        assert clients[0].abort_calls == [[request_id]]
        await asyncio.to_thread(thinker.abort_requests, {request_id})

        _assert_reply_without_speech(messages, run=False, text="assist")
        assert clients[1].add_request_calls == []
        payload = await asyncio.to_thread(reader.receive)
        assert payload is not None
        assert list(payload["ids"]["output"]) == [2]
        assert torch.equal(payload["hidden_states"]["output"], rows[3:])
    finally:
        await asyncio.to_thread(thinker.close)
        await asyncio.to_thread(reader.plane.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("run", [False, True], ids=["chat", "run"])
async def test_first_token_stop_string_with_an_error_in_the_same_batch_fails(orchestrator_factory, run) -> None:
    orchestrator_fixture, clients, processors = await _start_qwen2_5_speech(
        orchestrator_factory, {"max_tokens": 8, "stop": "assist"}, run=run
    )
    clients[0].push_engine_core_outputs(_speech_batch((2,), FinishReason.ERROR))

    [message] = await _finish_and_collect(orchestrator_fixture, processors[0], batches=1)
    assert isinstance(message, ErrorMessage)
    assert message.stage_id == 0
    assert clients[1].add_request_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("run", [False, True], ids=["chat", "run"])
@pytest.mark.parametrize("detokenize", [True, False], ids=["text", "no-detokenize"])
async def test_one_token_reply_finishes_without_talker(orchestrator_factory, run, detokenize) -> None:
    orchestrator_fixture, clients, processors = await _start_qwen2_5_speech(
        orchestrator_factory, {"max_tokens": 1, "detokenize": detokenize}, run=run
    )
    clients[0].push_engine_core_outputs(_speech_batch((1,), FinishReason.LENGTH))
    await _wait_for(lambda: clients[0].released == [_CALL1_REQUEST_ID])

    messages = await _finish_and_collect(orchestrator_fixture, processors[0], batches=1)
    _assert_reply_without_speech(messages, run=run, text="hello" if detokenize else "")
    assert clients[1].add_request_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("run", [False, True], ids=["chat", "run"])
@pytest.mark.parametrize("talker_state", ["down", "detached"])
async def test_one_token_reply_needs_an_attached_talker_only_in_chat(orchestrator_factory, run, talker_state) -> None:
    orchestrator_fixture, clients, processors = await _start_qwen2_5_speech(
        orchestrator_factory, {"max_tokens": 1}, run=run, talker_state=talker_state
    )
    live = orchestrator_fixture.orchestrator.stage_pools[1].live_replica_ids()
    assert live == ([0] if talker_state == "down" else [])
    clients[0].push_engine_core_outputs(_speech_batch((1,), FinishReason.LENGTH))

    messages = await _finish_and_collect(orchestrator_fixture, processors[0], batches=1)
    if talker_state == "detached" and not run:
        text, error = messages
        assert (text.stage_id, text.engine_outputs.outputs[0].text) == (0, "hello")
        assert isinstance(error, ErrorMessage)
        assert (error.stage_id, error.fatal, error.error) == (1, True, "Stage-1 has no live replica")
    else:
        _assert_reply_without_speech(messages, run=run, text="hello")
    assert clients[1].add_request_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run", "output_stage_ids"),
    [(False, [0, 2, 3]), (False, [0, 3]), (True, [3])],
    ids=["chat", "chat-without-audio", "run"],
)
async def test_one_token_reply_completes_with_a_forced_aligner_tail(
    orchestrator_factory, run, output_stage_ids
) -> None:
    orchestrator_fixture, clients, _ = await _start_qwen2_5_speech(
        orchestrator_factory, {"max_tokens": 1}, run=run, forced_aligner_tail=True, output_stage_ids=output_stage_ids
    )
    clients[0].push_engine_core_outputs(_speech_batch((1,), FinishReason.LENGTH))
    await _wait_for(lambda: all(client.released == [_CALL1_REQUEST_ID] for client in clients))
    await _wait_for(lambda: _CALL1_REQUEST_ID not in orchestrator_fixture.orchestrator.request_states)
    messages = _drain_messages(orchestrator_fixture)
    assert [(type(message), message.stage_id) for message in messages] == [(OutputMessage, i) for i in output_stage_ids]
    assert [message.finished for message in messages] == [i == 3 for i in output_stage_ids]
    for audio in [message.engine_outputs.outputs[0] for message in messages if message.stage_id == 2]:
        assert audio.multimodal_output["audio"].numel() == 0
        assert audio.multimodal_output["skip_generation"] is True
    assert messages[0].engine_outputs.outputs[0].text == "hello"
    completion = messages[-1].engine_outputs.outputs[0]
    assert completion.text == ("hello" if run else "")
    assert not hasattr(completion, "multimodal_output")
    assert [client.add_request_calls for client in clients[1:]] == [[], [], []]

    await _add_speech_request(orchestrator_fixture, {"max_tokens": 2}, request_id=_CALL2_REQUEST_ID)
    await _wait_for(lambda: len(clients[0].add_request_calls) == 2)
    clients[0].push_engine_core_outputs(_speech_batch((1, 2), FinishReason.LENGTH, request_id=_CALL2_REQUEST_ID))
    await _wait_for(lambda: len(clients[1].add_request_calls) == 1)
    [text] = _drain_messages(orchestrator_fixture)
    assert (text.request_id, text.engine_outputs.outputs[0].text) == (_CALL2_REQUEST_ID, "hello assist")
    assert clients[1].add_request_calls[0][0].request_id == _CALL2_REQUEST_ID
    await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
@pytest.mark.parametrize("run", [False, True], ids=["chat", "run"])
@pytest.mark.parametrize("detokenize", [True, False], ids=["text", "no-detokenize"])
async def test_two_token_reply_reaches_talker(orchestrator_factory, run, detokenize) -> None:
    orchestrator_fixture, clients, processors = await _start_qwen2_5_speech(
        orchestrator_factory, {"max_tokens": 2, "detokenize": detokenize}, run=run
    )
    clients[0].push_engine_core_outputs(_speech_batch((1,)))
    clients[0].push_engine_core_outputs(_speech_batch((2,), FinishReason.LENGTH))

    if run:
        [message] = await _finish_and_collect(orchestrator_fixture, processors[0], batches=2)
        assert isinstance(message, NextStageInputMessage)
        [talker_request] = message.requests
    else:
        await _wait_for(lambda: len(clients[1].add_request_calls) == 1)
        talker_request = clients[1].add_request_calls[0][0]
    assert len(talker_request.prompt_token_ids) == 5


@pytest.mark.asyncio
async def test_frontend_abort_wakes_the_talker_while_the_worker_holds_the_last_token(
    orchestrator_factory, monkeypatch
) -> None:
    request_id = f"stop-{uuid4().hex}"
    orchestrator_fixture, clients, _ = await _start_qwen2_5_speech(
        orchestrator_factory, {"max_tokens": 8, "stop": "assist"}, request_id=request_id
    )
    thinker = make_shm_data_plane(0, QWEN2_5_THINKER_PAYLOAD_BUILDER)
    talker_plane = make_shm_data_plane(1)
    second_token_held, second_token_released = threading.Event(), threading.Event()
    complete_outputs = thinker.complete_outputs

    def complete_after_release(**batch):
        if batch["sampled_token_ids"] == [[2]]:
            second_token_held.set()
            assert second_token_released.wait(10)
        return complete_outputs(**batch)

    monkeypatch.setattr(thinker, "complete_outputs", complete_after_release)
    clients[0].worker_abort = thinker.abort_requests
    try:
        thinker.register_request(make_new_request_data(clients[0].add_request_calls[0][0]))
        for token_id, num_rows in ((1, 3), (2, 1)):
            thinker.enqueue_outputs(
                req_ids=[request_id],
                inter_stage_outputs=[{"hidden": torch.ones(num_rows, 4)}],
                sampled_token_ids=[[token_id]],
            )
        assert await asyncio.to_thread(second_token_held.wait, 5)
        assert thinker._native_requests[request_id].output_token_ids == [1]
        assert clients[0].abort_calls == []

        for token_id in (1, 2):
            clients[0].push_engine_core_outputs(_speech_batch((token_id,), request_id=request_id))
        await _wait_for(lambda: request_id not in orchestrator_fixture.orchestrator.request_states)
        assert clients[0].abort_calls == [[request_id]]
        assert clients[1].add_request_calls == []
        talker = WaitingReceiver(
            OmniRequest("reader", [0], _sampling_params(), None, external_req_id=request_id), talker_plane
        )
        second_token_released.set()
        await asyncio.to_thread(thinker.drain_outputs)
        payload = await asyncio.to_thread(talker.receive)
        assert talker.request.status == RequestStatus.WAITING
        assert payload == {"meta": {"finished": torch.tensor(True)}}
    finally:
        second_token_released.set()
        await asyncio.to_thread(thinker.close)
        await asyncio.to_thread(talker_plane.close)
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("codec_token_ids", "forced_aligner_tail"),
    [((5, 6), False), ((), False), ((), True)],
    ids=["speech", "no-codec-token", "no-codec-token-with-aligner"],
)
async def test_talker_output_decides_whether_code2wav_runs(
    orchestrator_factory, codec_token_ids, forced_aligner_tail
) -> None:
    final_stage_id = 3 if forced_aligner_tail else 2
    orchestrator_fixture, clients, processors = await _start_qwen2_5_speech(
        orchestrator_factory,
        {"max_tokens": 2},
        forced_aligner_tail=forced_aligner_tail,
        output_stage_ids=[0, 2, 3] if forced_aligner_tail else None,
    )
    clients[0].push_engine_core_outputs(_speech_batch((1, 2), FinishReason.LENGTH))
    await _wait_for(lambda: len(clients[1].add_request_calls) == 1)
    talker_token_ids = [*codec_token_ids, qwen2_5_omni.TALKER_CODEC_END_TOKEN_ID]
    talker_output = _build_request_output(_CALL1_REQUEST_ID, token_ids=talker_token_ids)
    talker_output.outputs[0].cumulative_token_ids = talker_token_ids
    processors[1].request_outputs = [talker_output]
    clients[1].push_engine_core_outputs(_speech_batch(tuple(talker_token_ids), FinishReason.STOP))

    if codec_token_ids:
        await _wait_for(lambda: len(clients[2].add_request_calls) == 1)
        assert clients[2].add_request_calls[0][0].prompt_token_ids.tolist() == [0, 0]
        return
    messages = await _finish_and_collect(orchestrator_fixture, processors[0], batches=1)
    assert [(type(message), message.stage_id) for message in messages] == [
        (OutputMessage, 0),
        (StageMetricsMessage, 1),
        (OutputMessage, final_stage_id),
    ]
    completion = messages[-1].engine_outputs.outputs[0]
    if forced_aligner_tail:
        assert not hasattr(completion, "multimodal_output")
    else:
        assert completion.multimodal_output["audio"].numel() == 0
        assert "skip_generation" not in completion.multimodal_output
    assert [client.add_request_calls for client in clients[2:]] == [[]] * len(clients[2:])


def _finished_outputs(*request_ids: str, token_ids: tuple[int, ...] = (1, 2)) -> list[RequestOutput]:
    """One finished output per request id, for a fake output processor to return."""
    return [_build_request_output(request_id, token_ids=list(token_ids), finished=True) for request_id in request_ids]


async def _enqueue_run_request(
    orchestrator_fixture: OrchestratorFixture,
    *,
    original_prompt: dict[str, str] | None = None,
    sampling_params_list: list[OmniSamplingParams] | None = None,
) -> None:
    """Enqueue the first call of a run chain: it yields at stage 0 and ends at the last stage."""
    sampling_params_list = sampling_params_list or [
        OmniDiffusionSamplingParams() if pool.stage_type == "diffusion" else _sampling_params()
        for pool in orchestrator_fixture.orchestrator.stage_pools
    ]
    await _enqueue_add_request(
        orchestrator_fixture,
        request_id=_CALL1_REQUEST_ID,
        prompt=SimpleNamespace(request_id=_CALL1_REQUEST_ID, prompt_token_ids=[1, 2, 3]),
        original_prompt=original_prompt or {"prompt": "hello"},
        sampling_params_list=sampling_params_list,
        final_stage_id=len(sampling_params_list) - 1,
        yield_stage_id=0,
    )


def _stop_string_stage_config(stage_id: int) -> VllmConfig:
    model_config = object.__new__(OmniModelConfig)
    model_config.stage_id = stage_id
    model_config.max_model_len = 64
    model_config.async_chunk = False
    model_config.requires_full_payload_input = stage_id > 0
    model_config.supports_native_mrv2_data_plane = True
    vllm_config = object.__new__(VllmConfig)
    vllm_config.model_config = model_config
    return vllm_config


class _StopStringStageClient(FakeStageClient):
    def __init__(
        self,
        *,
        late_batch: OmniEngineCoreOutputs | None = None,
        abort_gate: threading.Event | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.late_batch = late_batch
        self.abort_gate = abort_gate
        self.batches_queued_at_abort: list[int] = []
        self.aborts_sent = 0
        self.released: list[str] = []

    async def abort_requests_async(self, request_ids: list[str]) -> None:
        if self.late_batch is not None:
            self.push_engine_core_outputs(self.late_batch)
            self.late_batch = None
        self.batches_queued_at_abort.append(self._engine_core_outputs.qsize())
        await super().abort_requests_async(request_ids)
        if self.abort_gate is not None and len(self.abort_calls) == 1:
            assert await asyncio.to_thread(self.abort_gate.wait, 5)
        self.aborts_sent += 1

    async def call_utility_async(self, method: str, request_ids: list[str]) -> None:
        assert method == "omni_release_request_resources"
        self.released.extend(request_ids)


class _BatchCountingOutputProcessor(MultimodalOutputProcessor):
    handled_batches = 0

    def process_outputs(self, *args, **kwargs):
        processed = super().process_outputs(*args, **kwargs)
        self.handled_batches += 1
        return processed


def _stop_string_batch(
    token_ids: tuple[int, ...],
    finish_reason: FinishReason | None = None,
    *,
    request_id: str = _CALL1_REQUEST_ID,
) -> OmniEngineCoreOutputs:
    failed = finish_reason == FinishReason.ERROR
    outputs = [
        OmniEngineCoreOutput(
            request_id=request_id,
            new_token_ids=list(token_ids),
            finish_reason=None if failed else finish_reason,
        )
    ]
    if failed:
        outputs.extend(_error_engine_core_outputs(request_id, "engine failure").outputs)
    return OmniEngineCoreOutputs(outputs=outputs, timestamp=1.0)


async def _add_stop_string_request(
    orchestrator_fixture: OrchestratorFixture,
    *,
    request_id: str = _CALL1_REQUEST_ID,
    final_stage_id: int,
    run: bool = False,
    include_stop_str: bool = False,
    output_stage_ids: list[int] | None = None,
) -> None:
    thinker_params = SamplingParams(max_tokens=8, stop="assist", include_stop_str_in_output=include_stop_str)
    stage_count = len(orchestrator_fixture.orchestrator.stage_pools)
    await _enqueue_add_request(
        orchestrator_fixture,
        request_id=request_id,
        prompt=msgspec.structs.replace(
            _processed_request(request_id, thinker_params),
            external_req_id=request_id,
            prompt_token_ids=list(_CHAT_PROMPT_TOKEN_IDS),
        ),
        original_prompt={"prompt": "hello"},
        sampling_params_list=[thinker_params, *(_sampling_params() for _ in range(stage_count - 1))],
        final_stage_id=final_stage_id,
        final_output_stage_ids=output_stage_ids,
        yield_stage_id=0 if run else None,
    )


async def _finish_at_stop_string(
    orchestrator_factory: Callable[..., OrchestratorFixture],
    bridge: Callable[..., list],
    *,
    codec_token_ids: tuple[int, ...] = (),
    finish_reason: FinishReason | None = None,
    late_finish: FinishReason | None = None,
    final_stage_id: int = 2,
    run: bool = False,
    include_stop_str: bool = False,
    abort_gate: threading.Event | None = None,
    talker_status: ReplicaStatus | None = None,
    talker_detached: bool = False,
    forced_aligner_tail: bool = False,
    output_stage_ids: list[int] | None = None,
) -> tuple[OrchestratorFixture, list[_StopStringStageClient]]:
    clients = [
        _StopStringStageClient(
            final_output=True,
            late_batch=_stop_string_batch((1,), late_finish) if late_finish is not None else None,
            abort_gate=abort_gate,
        ),
        _StopStringStageClient(custom_process_input_func=bridge),
        _StopStringStageClient(final_output=True, final_output_type="audio"),
    ]
    if forced_aligner_tail:
        clients.append(
            _StopStringStageClient(
                final_output=True,
                final_output_type=forced_aligner.TIMESTAMPS_MODALITY,
                custom_process_input_func=forced_aligner.code2wav2aligner,
            )
        )
    orchestrator_fixture = orchestrator_factory(
        clients,
        output_processors=[
            _BatchCountingOutputProcessor(make_stop_string_tokenizer(), log_stats=False),
            *(FakeOutputProcessor() for _ in clients[1:]),
        ],
        stage_vllm_configs=[_stop_string_stage_config(stage_id) for stage_id in range(len(clients))],
    )
    if talker_status is not None:
        talker_pool = orchestrator_fixture.orchestrator.stage_pools[1]
        talker_pool.add_client("tcp://talker", clients[1], replica_id=0)
        talker_pool.attach_hub(_RoutingHub([_routing_replica("tcp://talker", talker_status, stage_id=1)]))
        talker_pool.attach_load_balancer(RoundRobinBalancer())
    if talker_detached:
        orchestrator_fixture.orchestrator.stage_pools[1].evict_replica(0)
    await _add_stop_string_request(
        orchestrator_fixture,
        final_stage_id=final_stage_id,
        run=run,
        include_stop_str=include_stop_str,
        output_stage_ids=output_stage_ids,
    )
    await _wait_for(lambda: len(clients[0].add_request_calls) == 1)
    clients[0].push_engine_core_outputs(_stop_string_batch((1, *codec_token_ids, 2), finish_reason))
    return orchestrator_fixture, clients


async def _drain_after_terminal(
    orchestrator_fixture: OrchestratorFixture, clients: list[_StopStringStageClient], *, batches: int
) -> list[EngineQueueMessage]:
    processor = orchestrator_fixture.orchestrator.stage_pools[0].output_processor
    await _wait_for(lambda: _CALL1_REQUEST_ID not in orchestrator_fixture.orchestrator.request_states)
    await _wait_for(lambda: all(client.released == [_CALL1_REQUEST_ID] for client in clients))
    await _wait_for(lambda: processor.handled_batches == batches)
    await _shutdown_orchestrator(orchestrator_fixture)
    messages = []
    while not orchestrator_fixture.output_sync_q.empty():
        messages.append(orchestrator_fixture.output_sync_q.get_nowait())
    return [message for message in messages if isinstance(message, (OutputMessage, ErrorMessage))]


_LATE_FINISHES = pytest.mark.parametrize(
    "late_finish", [None, FinishReason.LENGTH, FinishReason.ERROR], ids=["running", "late-finish", "late-error"]
)


@pytest.mark.asyncio
@_LATE_FINISHES
async def test_text_reply_is_complete_at_the_stop_string(orchestrator_factory, late_finish) -> None:
    orchestrator_fixture, clients = await _finish_at_stop_string(
        orchestrator_factory, qwen2_5_omni.thinker2talker_token_only, late_finish=late_finish, final_stage_id=0
    )
    terminal = _get_messages_until_response(orchestrator_fixture)[-1]
    assert (terminal.stage_id, terminal.finished, terminal.engine_outputs.outputs[0].text) == (0, True, "hello ")
    batches = 1 if late_finish is None else 2
    assert await _drain_after_terminal(orchestrator_fixture, clients, batches=batches) == []


@pytest.mark.asyncio
@_LATE_FINISHES
@pytest.mark.parametrize("model", [qwen2_5_omni, qwen3_omni], ids=["qwen2.5", "qwen3"])
@pytest.mark.parametrize("run", [False, True], ids=["chat", "run"])
async def test_stop_string_skips_qwen_talker(orchestrator_factory, model, run, late_finish) -> None:
    orchestrator_fixture, clients = await _finish_at_stop_string(
        orchestrator_factory, model.thinker2talker_token_only, run=run, late_finish=late_finish
    )
    messages = _get_messages_until_response(orchestrator_fixture)
    if not run:
        assert (messages[-1].stage_id, messages[-1].engine_outputs.outputs[0].text) == (0, "hello ")
        messages = _get_messages_until_response(orchestrator_fixture)
    terminal = messages[-1]
    assert (terminal.stage_id, terminal.finished) == (2, True)
    completion = terminal.engine_outputs.outputs[0]
    assert completion.text == ("hello " if run else "")
    assert completion.multimodal_output["audio"].numel() == 0
    assert completion.multimodal_output["skip_generation"] is True
    batches = 1 if late_finish is None else 2
    assert await _drain_after_terminal(orchestrator_fixture, clients, batches=batches) == []
    assert clients[0].abort_calls == [[_CALL1_REQUEST_ID]]
    assert clients[1].add_request_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [qwen2_5_omni, qwen3_omni], ids=["qwen2.5", "qwen3"])
async def test_stop_string_reply_completes_while_talker_is_down(orchestrator_factory, mocker, model) -> None:
    pick = mocker.spy(StagePool, "pick")
    orchestrator_fixture, clients = await _finish_at_stop_string(
        orchestrator_factory, model.thinker2talker_token_only, talker_status=ReplicaStatus.DOWN
    )
    text = await _get_output_message(orchestrator_fixture)
    assert (text.stage_id, text.engine_outputs.outputs[0].text) == (0, "hello ")
    terminal = await _get_output_message(orchestrator_fixture)
    assert (terminal.stage_id, terminal.finished) == (2, True)
    assert terminal.engine_outputs.outputs[0].multimodal_output["skip_generation"] is True
    assert await _drain_after_terminal(orchestrator_fixture, clients, batches=1) == []
    thinker_pool, talker_pool, _ = orchestrator_fixture.orchestrator.stage_pools
    assert talker_pool.live_replica_ids() == [0]
    assert clients[1].add_request_calls == []
    assert talker_pool not in [call.args[0] for call in pick.call_args_list]
    assert thinker_pool.get_bound_replica_id(_CALL1_REQUEST_ID) is None
    assert thinker_pool.frontend_aborted_request_ids == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [qwen2_5_omni, qwen3_omni], ids=["qwen2.5", "qwen3"])
@pytest.mark.parametrize("run", [False, True], ids=["chat", "run"])
async def test_detached_talker_fails_a_stop_string_chat_but_not_a_run_call(orchestrator_factory, run, model) -> None:
    orchestrator_fixture, clients = await _finish_at_stop_string(
        orchestrator_factory, model.thinker2talker_token_only, run=run, talker_detached=True
    )
    assert orchestrator_fixture.orchestrator.stage_pools[1].live_replica_ids() == []
    if run:
        [response] = _get_messages_until_response(orchestrator_fixture)
        assert (response.stage_id, response.finished) == (2, True)
        completion = response.engine_outputs.outputs[0]
        assert (completion.text, completion.multimodal_output["skip_generation"]) == ("hello ", True)
    else:
        text = await _get_output_message(orchestrator_fixture)
        assert (text.stage_id, text.engine_outputs.outputs[0].text) == (0, "hello ")
        error = await _get_error_message(orchestrator_fixture)
        assert (error.request_id, error.stage_id, error.fatal) == (_CALL1_REQUEST_ID, 1, True)
        assert error.error == "Stage-1 has no live replica"
    await _wait_for(lambda: _CALL1_REQUEST_ID not in orchestrator_fixture.orchestrator.request_states)
    await _shutdown_orchestrator(orchestrator_fixture)
    assert clients[1].add_request_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [qwen2_5_omni, qwen3_omni], ids=["qwen2.5", "qwen3"])
@pytest.mark.parametrize(
    ("run", "output_stage_ids"),
    [(False, [0, 2, 3]), (False, [0, 3]), (True, [3])],
    ids=["chat", "chat-without-audio", "run"],
)
async def test_stop_string_reply_completes_with_a_forced_aligner_tail(
    orchestrator_factory, run, output_stage_ids, model
) -> None:
    orchestrator_fixture, clients = await _finish_at_stop_string(
        orchestrator_factory,
        model.thinker2talker_token_only,
        final_stage_id=3,
        run=run,
        forced_aligner_tail=True,
        output_stage_ids=output_stage_ids,
    )
    await _wait_for(lambda: all(client.released == [_CALL1_REQUEST_ID] for client in clients))
    await _wait_for(lambda: _CALL1_REQUEST_ID not in orchestrator_fixture.orchestrator.request_states)
    messages = _drain_messages(orchestrator_fixture)
    assert [(type(message), message.stage_id) for message in messages] == [(OutputMessage, i) for i in output_stage_ids]
    assert [message.finished for message in messages] == [i == 3 for i in output_stage_ids]
    for audio in [message.engine_outputs.outputs[0] for message in messages if message.stage_id == 2]:
        assert audio.multimodal_output["audio"].numel() == 0
        assert audio.multimodal_output["skip_generation"] is True
    assert messages[0].engine_outputs.outputs[0].text == "hello "
    completion = messages[-1].engine_outputs.outputs[0]
    assert completion.text == ("hello " if run else "")
    assert not hasattr(completion, "multimodal_output")
    assert orchestrator_fixture.orchestrator.stage_pools[0].frontend_aborted_request_ids == set()
    assert [client.add_request_calls for client in clients[1:]] == [[], [], []]

    await _add_stop_string_request(orchestrator_fixture, request_id=_CALL2_REQUEST_ID, final_stage_id=3)
    await _wait_for(lambda: len(clients[0].add_request_calls) == 2)
    clients[0].push_engine_core_outputs(_stop_string_batch((1, 1), FinishReason.LENGTH, request_id=_CALL2_REQUEST_ID))
    await _wait_for(lambda: len(clients[1].add_request_calls) == 1)
    [text] = _drain_messages(orchestrator_fixture)
    assert (text.request_id, text.engine_outputs.outputs[0].text) == (_CALL2_REQUEST_ID, "hello hello")
    assert clients[1].add_request_calls[0][0].request_id == _CALL2_REQUEST_ID
    await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_request_cancelled_while_its_stop_string_abort_is_sent_leaves_no_id(orchestrator_factory) -> None:
    abort_gate = threading.Event()
    orchestrator_fixture, clients = await _finish_at_stop_string(
        orchestrator_factory, qwen2_5_omni.thinker2talker_token_only, abort_gate=abort_gate
    )
    await _wait_for(lambda: clients[0].abort_calls == [[_CALL1_REQUEST_ID]])
    await _enqueue_abort_request(orchestrator_fixture, [_CALL1_REQUEST_ID])
    await _wait_for(lambda: _CALL1_REQUEST_ID not in orchestrator_fixture.orchestrator.request_states)
    await _wait_for(lambda: clients[0].aborts_sent == len(clients[0].abort_calls) - 1)
    thinker_pool = orchestrator_fixture.orchestrator.stage_pools[0]
    assert thinker_pool.get_bound_replica_id(_CALL1_REQUEST_ID) is None
    abort_gate.set()
    await _wait_for(lambda: clients[0].aborts_sent == len(clients[0].abort_calls))
    outputs = await _drain_after_terminal(orchestrator_fixture, clients, batches=1)
    assert [message for message in outputs if isinstance(message, OutputMessage)] == []
    assert thinker_pool.frontend_aborted_request_ids == set()
    assert clients[1].add_request_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("late_finish", [FinishReason.STOP, FinishReason.LENGTH], ids=["eos", "length-cap"])
@pytest.mark.parametrize("model", [qwen2_5_omni, qwen3_omni], ids=["qwen2.5", "qwen3"])
async def test_engine_finish_queued_before_the_abort_still_skips_speech(
    orchestrator_factory, model, late_finish
) -> None:
    orchestrator_fixture, clients = await _finish_at_stop_string(
        orchestrator_factory, model.thinker2talker_token_only, late_finish=late_finish, include_stop_str=True
    )
    text = await _get_output_message(orchestrator_fixture)
    assert (text.stage_id, text.engine_outputs.outputs[0].text) == (0, "hello assist")
    terminal = await _get_output_message(orchestrator_fixture)
    assert terminal.engine_outputs.outputs[0].multimodal_output["skip_generation"] is True
    assert await _drain_after_terminal(orchestrator_fixture, clients, batches=2) == []
    assert clients[0].batches_queued_at_abort == [1]
    assert clients[1].add_request_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [qwen2_5_omni, qwen3_omni], ids=["qwen2.5", "qwen3"])
async def test_error_in_the_stop_string_batch_fails_the_request(orchestrator_factory, model) -> None:
    orchestrator_fixture, clients = await _finish_at_stop_string(
        orchestrator_factory, model.thinker2talker_token_only, finish_reason=FinishReason.ERROR
    )
    [error] = await _drain_after_terminal(orchestrator_fixture, clients, batches=1)
    assert isinstance(error, ErrorMessage)
    assert (error.stage_id, error.error) == (0, "engine failure")
    assert clients[1].add_request_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bridge", "codec_token_ids", "finish_reason", "prompt_len"),
    [
        (covo_audio.llm2code2wav_token_only, _COVO_CODEC_TOKEN_IDS, None, len(_COVO_CODEC_TOKEN_IDS)),
        (qwen2_5_omni.thinker2talker_token_only, (), FinishReason.LENGTH, _QWEN2_5_TALKER_PROMPT_LEN),
        (qwen3_omni.thinker2talker_token_only, (), FinishReason.LENGTH, _QWEN3_TALKER_PROMPT_LEN),
    ],
    ids=["covo-aborted", "qwen2.5-finished", "qwen3-finished"],
)
async def test_source_with_a_payload_reaches_next_stage(
    orchestrator_factory, bridge, codec_token_ids, finish_reason, prompt_len
) -> None:
    orchestrator_fixture, clients = await _finish_at_stop_string(
        orchestrator_factory, bridge, codec_token_ids=codec_token_ids, finish_reason=finish_reason
    )
    await _wait_for(lambda: len(clients[1].add_request_calls) == 1)
    assert len(clients[1].add_request_calls[0][0].prompt_token_ids) == prompt_len
    assert clients[0].abort_calls == ([] if finish_reason else [[_CALL1_REQUEST_ID]])


@pytest.mark.asyncio
@pytest.mark.parametrize("talker_status", [None, ReplicaStatus.DOWN], ids=["local", "down"])
async def test_aborted_source_without_speech_codes_is_not_skipped_speech(orchestrator_factory, talker_status) -> None:
    orchestrator_fixture, clients = await _finish_at_stop_string(
        orchestrator_factory, step_audio2.thinker2token2wav, talker_status=talker_status
    )
    assert (await _get_output_message(orchestrator_fixture)).stage_id == 0
    terminal = await _get_output_message(orchestrator_fixture)
    assert (terminal.stage_id, terminal.finished) == (2, True)
    assert terminal.engine_outputs.outputs[0].multimodal_output["audio"].numel() == 0
    assert "skip_generation" not in terminal.engine_outputs.outputs[0].multimodal_output
    assert clients[1].add_request_calls == []


def _enqueue_downstream_call(
    orchestrator_fixture: OrchestratorFixture, msg: NextStageInputMessage, request_id: str
) -> None:
    """Enqueue a yielded next stage input as the next call, under the new request id AsyncOmni normally sets."""
    orchestrator_fixture.request_sync_q.put_nowait(msgspec.structs.replace(msg, request_id=request_id))


async def _start_three_stage_run(
    orchestrator_factory,
    *,
    stage0_final_output: bool,
    stage_vllm_configs: list[object] | None = None,
    sampling_params_list: list[OmniSamplingParams] | None = None,
) -> tuple[OrchestratorFixture, FakeStageClient, FakeStageClient]:
    """Start a three-stage LLM run request that yields at stage 0 and finish stage 0."""
    stage0 = FakeStageClient(stage_type="llm", final_output=stage0_final_output)
    stage1 = FakeStageClient(
        stage_type="llm",
        final_output=False,
        next_inputs=[{"prompt_token_ids": list(_STAGE1_INPUT_TOKEN_IDS)}],
    )
    stage2 = FakeStageClient(
        stage_type="llm",
        final_output=True,
        next_inputs=[{"prompt_token_ids": list(_STAGE2_INPUT_TOKEN_IDS)}],
    )
    processors = [
        FakeOutputProcessor(request_outputs=_finished_outputs(_CALL1_REQUEST_ID, token_ids=_STAGE0_OUTPUT_TOKEN_IDS)),
        FakeOutputProcessor(request_outputs=_finished_outputs(_CALL2_REQUEST_ID)),
        FakeOutputProcessor(request_outputs=_finished_outputs(_CALL3_REQUEST_ID, token_ids=_STAGE2_OUTPUT_TOKEN_IDS)),
    ]
    orchestrator_fixture = orchestrator_factory(
        [stage0, stage1, stage2], output_processors=processors, stage_vllm_configs=stage_vllm_configs
    )
    await _enqueue_run_request(orchestrator_fixture, sampling_params_list=sampling_params_list)
    await _wait_for(lambda: len(stage0.add_request_calls) == 1)
    stage0.push_engine_core_outputs(_engine_core_outputs("stage0-raw", 1.0))
    return orchestrator_fixture, stage1, stage2


@pytest.mark.asyncio
async def test_run_chain_yields_at_each_stage_until_final_output(orchestrator_factory) -> None:
    """Ensure each call in a run chain yields at its stage and the last call returns the final output.

    Each stage runs with its params from the stage 0 call, and a resubmitted stage returns its payload
    only when it yields to a stage that takes a full payload.
    """
    default_vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=64))
    full_payload_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64, stage_id=2, requires_full_payload_input=True)
    )
    sampling_params_list = [_sampling_params(max_tokens=max_tokens) for max_tokens in (1, 2, 3)]
    orchestrator_fixture, stage1, stage2 = await _start_three_stage_run(
        orchestrator_factory,
        stage0_final_output=False,
        stage_vllm_configs=[default_vllm_config, default_vllm_config, full_payload_vllm_config],
        sampling_params_list=sampling_params_list,
    )
    request_states = orchestrator_fixture.orchestrator.request_states
    later_calls = [
        (stage1, _CALL2_REQUEST_ID, _STAGE1_INPUT_TOKEN_IDS, True),
        (stage2, _CALL3_REQUEST_ID, _STAGE2_INPUT_TOKEN_IDS, False),
    ]
    try:
        msg = _get_messages_until_response(orchestrator_fixture)[-1]
        for stage_id, (stage, request_id, input_token_ids, returns_payload) in enumerate(later_calls, start=1):
            # The previous call yielded and left no state behind.
            assert isinstance(msg, NextStageInputMessage)
            assert msg.stage_output is None
            assert msg.request_id not in request_states

            _enqueue_downstream_call(orchestrator_fixture, msg, request_id)
            await _wait_for(lambda: len(stage.add_request_calls) == 1)
            submitted = stage.add_request_calls[0][0]
            assert submitted.request_id == request_id
            assert submitted.prompt_token_ids.tolist() == list(input_token_ids)
            assert submitted.sampling_params.max_tokens == sampling_params_list[stage_id].max_tokens
            assert returns_stage_payload(submitted.additional_information) is returns_payload

            stage.push_engine_core_outputs(_engine_core_outputs(f"{request_id}-raw", 1.0))
            msg = _get_messages_until_response(orchestrator_fixture)[-1]

        assert isinstance(msg, OutputMessage)
        assert msg.request_id == _CALL3_REQUEST_ID
        assert msg.engine_outputs.outputs[0].token_ids == list(_STAGE2_OUTPUT_TOKEN_IDS)
        assert msg.finished is True
        assert _CALL3_REQUEST_ID not in request_states
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_run_yields_to_stage_without_replicas(orchestrator_factory) -> None:
    """Ensure a run call yields the next stage input when that stage has no replicas here."""
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage0_processor = FakeOutputProcessor(request_outputs=_finished_outputs(_CALL1_REQUEST_ID))
    (stage0_pool,) = _build_stage_pools([[stage0]], output_processors=[stage0_processor])
    # Stage 1 runs on another server, so its pool has no clients.
    stage1_pool = StagePool(
        1,
        clients=[],
        output_processor=FakeOutputProcessor(),
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )
    assert not stage1_pool.live_replica_ids()
    stage1_metadata = make_stage_metadata(
        stage_id=1,
        final_output=True,
        custom_process_input_func=lambda *_args, **_kwargs: [{"prompt_token_ids": list(_STAGE1_INPUT_TOKEN_IDS)}],
    )
    orchestrator_fixture = orchestrator_factory(
        [],
        stage_pools=[stage0_pool, stage1_pool],
        stage_metadata=[stage_metadata_for_client(0, stage0), stage1_metadata],
    )

    try:
        await _enqueue_run_request(orchestrator_fixture)
        await _wait_for(lambda: len(stage0.add_request_calls) == 1)
        stage0.push_engine_core_outputs(_engine_core_outputs("stage0-raw", 1.0))

        msg = _get_messages_until_response(orchestrator_fixture)[-1]
        assert isinstance(msg, NextStageInputMessage)
        assert msg.receiver_stage_id == 1
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_run_yielded_final_output_is_carried_by_later_calls(orchestrator_factory) -> None:
    """Ensure a yielded stage's final output goes into the next stage input, not out, and later yields keep it."""
    orchestrator_fixture, stage1, _ = await _start_three_stage_run(orchestrator_factory, stage0_final_output=True)
    try:
        messages = _get_messages_until_response(orchestrator_fixture)
        assert not any(isinstance(message, OutputMessage) for message in messages)
        msg = messages[-1]
        assert isinstance(msg, NextStageInputMessage)
        assert msg.stage_output.outputs[0].token_ids == list(_STAGE0_OUTPUT_TOKEN_IDS)

        _enqueue_downstream_call(orchestrator_fixture, msg, _CALL2_REQUEST_ID)
        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        stage1.push_engine_core_outputs(_engine_core_outputs(f"{_CALL2_REQUEST_ID}-raw", 1.0))
        msg = _get_messages_until_response(orchestrator_fixture)[-1]

        assert isinstance(msg, NextStageInputMessage)
        assert msg.stage_output.outputs[0].token_ids == list(_STAGE0_OUTPUT_TOKEN_IDS)
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_run_yield_waits_for_cfg_companions(orchestrator_factory) -> None:
    """Ensure a yielded stage waits for its CFG companions, forwards their ids, and leaves no state behind."""
    companion_request_id = "req-run-call1-neg"
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="diffusion", final_output=True, final_output_type="image")
    stage0_processor = FakeOutputProcessor(request_outputs=_finished_outputs(_CALL1_REQUEST_ID, companion_request_id))
    orchestrator_fixture = orchestrator_factory(
        [stage0, stage1], output_processors=[stage0_processor, FakeOutputProcessor()]
    )
    orchestrator = orchestrator_fixture.orchestrator
    original_prompt = {"prompt": "draw a fox"}
    try:
        await _enqueue_run_request(orchestrator_fixture, original_prompt=original_prompt)
        orchestrator_fixture.request_sync_q.put_nowait(
            AddCompanionRequestMessage(
                companion_id=companion_request_id,
                parent_id=_CALL1_REQUEST_ID,
                role="negative",
                prompt=SimpleNamespace(request_id=companion_request_id, prompt_token_ids=[9]),
                companion_prompt_text={"prompt": "negative"},
                sampling_params_list=[_sampling_params()],
            )
        )
        await _wait_for(lambda: len(stage0.add_request_calls) == 2)
        stage0.push_engine_core_outputs(_engine_core_outputs("stage0-raw", 1.0))

        msg = _get_messages_until_response(orchestrator_fixture)[-1]

        assert isinstance(msg, NextStageInputMessage)
        assert msg.requests == [original_prompt]
        assert stage1.add_request_calls == []
        assert _CALL1_REQUEST_ID not in orchestrator.request_states
        assert companion_request_id not in orchestrator.request_states
        assert not orchestrator._cfg_tracker.has_companions(_CALL1_REQUEST_ID)

        _enqueue_downstream_call(orchestrator_fixture, msg, _CALL2_REQUEST_ID)
        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        request_id, prompt, params = stage1.add_request_calls[0]
        assert (request_id, prompt) == (_CALL2_REQUEST_ID, original_prompt)
        assert params.cfg_kv_request_ids == {"negative": companion_request_id}
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_run_yield_waits_for_stage_finish_not_kv_ready(orchestrator_factory) -> None:
    """Ensure a yielded stage ignores an early kv_ready signal and yields with its finished output."""
    stage0 = FakeStageClient(stage_type="llm", final_output=True)
    stage1 = FakeStageClient(
        stage_type="llm",
        final_output=True,
        next_inputs=[{"prompt_token_ids": list(_STAGE1_INPUT_TOKEN_IDS)}],
    )
    stage0_processor = FakeOutputProcessor()
    orchestrator_fixture = orchestrator_factory(
        [stage0, stage1], output_processors=[stage0_processor, FakeOutputProcessor()]
    )
    try:
        await _enqueue_run_request(orchestrator_fixture)
        await _wait_for(lambda: len(stage0.add_request_calls) == 1)
        stage0.push_engine_core_outputs(
            EngineCoreOutputs(
                outputs=[
                    OmniEngineCoreOutput(
                        request_id=_CALL1_REQUEST_ID, new_token_ids=[], kv_transfer_params={"kv_ready": True}
                    )
                ]
            )
        )
        stage0_processor.request_outputs = _finished_outputs(_CALL1_REQUEST_ID, token_ids=_STAGE0_OUTPUT_TOKEN_IDS)
        stage0.push_engine_core_outputs(_engine_core_outputs("stage0-raw", 1.0))

        msg = _get_messages_until_response(orchestrator_fixture)[-1]

        assert isinstance(msg, NextStageInputMessage)
        assert msg.stage_output.outputs[0].token_ids == list(_STAGE0_OUTPUT_TOKEN_IDS)
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_run_requests_rejected_with_async_chunk(orchestrator_factory) -> None:
    """Ensure both run entry points fail with a client error when async chunk is enabled."""
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=True)
    orchestrator_fixture = orchestrator_factory([stage0, stage1], async_chunk=True)
    try:
        await _enqueue_run_request(orchestrator_fixture)
        orchestrator_fixture.request_sync_q.put_nowait(
            NextStageInputMessage(
                request_id=_CALL2_REQUEST_ID,
                source_stage_id=0,
                receiver_stage_id=1,
                requests=[_processed_request(_CALL2_REQUEST_ID, _sampling_params())],
                submit_kwargs=None,
                stage_output=None,
                prompt={"prompt": "hello"},
                sampling_params_list=[_sampling_params(), _sampling_params()],
            )
        )

        errors = [orchestrator_fixture.output_sync_q.get(timeout=2.0) for _ in range(2)]

        assert all(isinstance(error, ErrorMessage) for error in errors)
        assert [error.request_id for error in errors] == [_CALL1_REQUEST_ID, _CALL2_REQUEST_ID]
        assert errors[0].error == errors[1].error
        assert stage0.add_request_calls == []
        assert stage1.add_request_calls == []
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_run_next_stage_input_is_routed_by_class_not_type_field(orchestrator_factory) -> None:
    """Ensure a next stage input whose type field was changed still runs as a next stage input."""
    orchestrator_fixture, stage1, _ = await _start_three_stage_run(orchestrator_factory, stage0_final_output=False)
    try:
        msg = _get_messages_until_response(orchestrator_fixture)[-1]
        bad_msg = msgspec.structs.replace(msg, type="add_request")
        _enqueue_downstream_call(orchestrator_fixture, bad_msg, _CALL2_REQUEST_ID)

        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        assert stage1.add_request_calls[0][0].request_id == _CALL2_REQUEST_ID
        assert orchestrator_fixture.thread.is_alive()
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"source_stage_id": 9999},
        {"source_stage_id": 1},
        {"receiver_stage_id": 9999},
        {"receiver_stage_id": -1},
        {"receiver_stage_id": "1"},
        {"requests": []},
        {"requests": [123]},
        {"requests": "abc"},
        {"sampling_params_list": []},
        {"sampling_params_list": [{}, {}, {}]},
        {"submit_kwargs": {"kv_sender_info": None}},  # Invalid since this is an LLM stage
    ],
)
async def test_run_call_with_malformed_input_fails_with_400(orchestrator_factory, overrides) -> None:
    """Ensure a malformed next stage input fails its call instead of reaching the orchestrator loop."""
    orchestrator_fixture, stage1, _ = await _start_three_stage_run(orchestrator_factory, stage0_final_output=False)
    try:
        msg = _get_messages_until_response(orchestrator_fixture)[-1]
        await _assert_run_call_rejected(orchestrator_fixture, stage1, msgspec.structs.replace(msg, **overrides))
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"requests": [["a prompt"]]},
        {"requests": [{"prompt": "a"}, {"prompt": "b"}]},
        {"submit_kwargs": {"bogus": 1}},
    ],
)
async def test_run_call_to_diffusion_stage_with_malformed_contents_fails_with_400(
    orchestrator_factory, overrides
) -> None:
    """Ensure a next stage input for a diffusion stage fails its call unless it holds one prompt and known kwargs."""
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="diffusion", final_output=True, final_output_type="image")
    stage0_processor = FakeOutputProcessor(request_outputs=_finished_outputs(_CALL1_REQUEST_ID))
    orchestrator_fixture = orchestrator_factory([stage0, stage1], output_processors=[stage0_processor, None])
    try:
        await _enqueue_run_request(orchestrator_fixture)
        await _wait_for(lambda: len(stage0.add_request_calls) == 1)
        stage0.push_engine_core_outputs(_engine_core_outputs("stage0-raw", 1.0))
        msg = _get_messages_until_response(orchestrator_fixture)[-1]
        bad_msg = msgspec.structs.replace(msg, **overrides)
        await _assert_run_call_rejected(orchestrator_fixture, stage1, bad_msg)
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


def _processed_request(request_id: str, params) -> EngineCoreRequest:
    """What a stage input processor returns for a raw prompt in the entry-stage tests."""
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[4, 5, 6],
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


@pytest.mark.parametrize("metadata_kind", ["dict", "serialized", "none"])
@pytest.mark.parametrize("buffer", [None, {"duplex": {"perf_chunk": [0, 1]}}])
def test_processed_stage_request_preserves_metadata_forms(metadata_kind, buffer):
    orchestrator = object.__new__(Orchestrator)
    info = {"tts_language": "English"} if metadata_kind != "none" else None
    raw_info = serialize_additional_information(info) if metadata_kind == "serialized" else info
    request = _processed_request("metadata-forms", _sampling_params())
    upgraded = orchestrator._upgrade_processed_stage_request(
        request, {"additional_information": raw_info, "model_intermediate_buffer": buffer}
    )
    assert deserialize_additional_information(getattr(upgraded, "additional_information", None)) == (info or {})
    assert getattr(upgraded, "model_intermediate_buffer", None) == buffer


@pytest.mark.asyncio
async def test_add_request_bypassing_stage0_enters_at_stage1(orchestrator_factory) -> None:
    """A raw prompt with ``entry_stage_id=1`` is processed by stage 1's input processor
    (the one that also prepares prompts forwarded to it) with the request's LoRA, and
    never reaches stage 0."""
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=True)
    processors = [
        FakeOutputProcessor(request_outputs=[]),
        FakeOutputProcessor(request_outputs=[_build_request_output("req-bypass", token_ids=[10, 11], finished=True)]),
    ]
    orchestrator_fixture = orchestrator_factory([stage0, stage1], output_processors=processors)
    raw_prompt = {"prompt_token_ids": [1, 2, 3], "multi_modal_data": {"image": ["frame-0"]}}
    lora = LoRARequest("adapter", 1, "/adapters/adapter")
    processed_prompts: list[Any] = []

    def process_inputs(*, request_id, prompt, params, **kwargs):
        processed_prompts.append((prompt, kwargs.get("lora_request")))
        return _processed_request(request_id, params)

    orchestrator_fixture.orchestrator._stage_input_processors[1] = SimpleNamespace(
        process_inputs=process_inputs, renderer=SimpleNamespace(mm_processor_cache=None)
    )

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-bypass",
            prompt=raw_prompt,
            original_prompt=raw_prompt,
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
            entry_stage_id=1,
            lora_request=lora,
        )

        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        assert processed_prompts == [(raw_prompt, lora)]
        assert stage1.add_request_calls[0][0].prompt_token_ids == [4, 5, 6]
        stage1.push_engine_core_outputs(_engine_core_outputs("stage1-raw", 1.0))

        output_msg = await _get_output_message(orchestrator_fixture)
        assert (output_msg.request_id, output_msg.stage_id, output_msg.finished) == ("req-bypass", 1, True)
        assert stage0.add_request_calls == []
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_async_chunk_prewarms_after_the_entry_stage(orchestrator_factory) -> None:
    """With stage 0 bypassed, async-chunk prewarm starts after the entry stage."""
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=False)
    stage2 = FakeStageClient(stage_type="llm", final_output=True)
    orchestrator_fixture = orchestrator_factory([stage0, stage1, stage2], async_chunk=True)
    orchestrator_fixture.orchestrator._stage_input_processors[1] = SimpleNamespace(
        process_inputs=lambda *, request_id, params, **kwargs: _processed_request(request_id, params),
        renderer=SimpleNamespace(mm_processor_cache=None),
    )

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-bypass-async",
            prompt={"prompt_token_ids": [1, 2, 3]},
            original_prompt={"prompt": "hello"},
            sampling_params_list=[_sampling_params(), _sampling_params(), _sampling_params()],
            final_stage_id=2,
            entry_stage_id=1,
        )

        await _wait_for(lambda: len(stage2.add_request_calls) == 1)
        assert stage1.add_request_calls[0][0].prompt_token_ids == [4, 5, 6]
        assert all(token_id == 0 for token_id in stage2.add_request_calls[0][0].prompt_token_ids)
        assert stage0.add_request_calls == []
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_replicated_stage1_keys_mm_cache_per_receiving_replica() -> None:
    """The same image reaching a replicated stage 1 by either path is keyed per receiving
    replica; binding fails while no replica is serviceable and is skipped without a sender cache."""
    orchestrator = object.__new__(Orchestrator)
    mm_config = SimpleNamespace(mm_processor_cache_gb=4)
    orchestrator.stage_pools = [
        StagePool(0, [FakeStageClient()]),
        StagePool(
            1,
            [FakeStageClient(final_output=True), FakeStageClient(final_output=True)],
            stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(multimodal_config=mm_config)),
        ),
    ]
    seen_uuids: dict[str, str] = {}

    def process_inputs(*, request_id, prompt, params, **kwargs):
        seen_uuids[request_id] = prompt["multi_modal_uuids"]["image"][0]
        return _processed_request(request_id, params)

    orchestrator._stage_input_processors = {1: SimpleNamespace(process_inputs=process_inputs)}
    orchestrator._prompt_processing_lock = threading.RLock()
    req_state = SimpleNamespace(
        sampling_params_list=[_sampling_params(), _sampling_params()], request_timestamp=0.0, final_stage_id=1
    )
    orchestrator.request_states = {"req-bypass": req_state, "req-forwarded": req_state}
    bypass_prompt = {"prompt_token_ids": [1, 2, 3], "multi_modal_data": {"image": ["frame-0"]}}
    forwarded_prompt = {"prompt": "describe", "multi_modal_data": {"image": ["frame-0"]}}
    await orchestrator._build_entry_stage_request(
        "req-bypass",
        1,
        bypass_prompt,
        req_state,
        replica_id=orchestrator._preselect_stage_mm_cache_replica("req-bypass", 1, bypass_prompt),
    )
    await orchestrator._build_next_stage_request(
        "req-forwarded",
        1,
        forwarded_prompt,
        _sampling_params(),
        replica_id=orchestrator._preselect_stage_mm_cache_replica("req-forwarded", 1, forwarded_prompt),
    )

    stage1_pool = orchestrator.stage_pools[1]
    for req_id, uuid in seen_uuids.items():
        assert uuid.startswith(f"stage1:rep{stage1_pool.get_bound_replica_id(req_id)}:")
    assert seen_uuids["req-bypass"] != seen_uuids["req-forwarded"]
    assert seen_uuids["req-bypass"].split(":", 2)[2] == seen_uuids["req-forwarded"].split(":", 2)[2]

    # A distributed pool whose snapshot has no UP replica yet cannot bind one.
    stage1_pool.preselect_replica_id = lambda req_id: None
    with pytest.raises(StageUnavailableError):
        orchestrator._preselect_stage_mm_cache_replica("req-unbound", 1, forwarded_prompt)
    mm_config.mm_processor_cache_gb = 0
    assert orchestrator._preselect_stage_mm_cache_replica("req-unbound", 1, forwarded_prompt) is None


@pytest.mark.asyncio
async def test_run_single_stage_diffusion(orchestrator_factory) -> None:
    stage0 = FakeStageClient(stage_type="diffusion", final_output=True, final_output_type="image")
    orchestrator_fixture = orchestrator_factory([stage0])
    params = OmniDiffusionSamplingParams()

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-diff",
            prompt={"prompt": "draw a cat"},
            original_prompt={"prompt": "draw a cat"},
            sampling_params_list=[params],
            final_stage_id=0,
        )

        await _wait_for(lambda: len(stage0.add_request_calls) == 1)
        stage0.push_diffusion_output(
            OmniRequestOutput.from_diffusion(
                request_id="req-diff",
                images=[],
                final_output_type="image",
            )
        )

        output_msg = await _get_output_message(orchestrator_fixture)

        assert output_msg.request_id == "req-diff"
        assert output_msg.stage_id == 0
        assert output_msg.finished is True
        assert output_msg.engine_outputs.request_id == "req-diff"
        assert "req-diff" not in orchestrator_fixture.orchestrator.request_states
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_type", ["llm", "diffusion"])
@pytest.mark.parametrize("watermarking", [None, True, False])
async def test_request_watermarking(stage_type: str, watermarking: bool | None) -> None:
    watermarker = MagicMock()
    watermarker.watermark_output.side_effect = lambda _request_id, samples, _metadata: samples

    request = SimpleNamespace(request_id="r")
    params = SamplingParams(watermarking=watermarking)
    stage_pool_kwargs = {}

    # Build the output for the correct stage type
    if stage_type == "llm":
        processor = FakeOutputProcessor()
        processor.request_states = {"r": object()}
        stage_pool_kwargs["output_processor"] = processor
        output = OmniEngineCoreOutput(
            request_id="r",
            new_token_ids=[],
            multimodal_output={"model_outputs": torch.zeros(8), "sr": 24_000},
        )
    else:
        output = OmniRequestOutput.from_diffusion(
            request_id="r",
            images=[],
            multimodal_output={
                "audio": torch.zeros(1, 1, 8),
                "audio_sample_rate": 44_100,
            },
            final_output_type="audio",
        )

    pool = StagePool(
        0,
        [FakeStageClient(stage_type=stage_type, final_output=True, final_output_type="audio")],
        watermarkers={"audio": watermarker},
        **stage_pool_kwargs,
    )

    state = OrchestratorRequestState(request_id="r", sampling_params_list=[params], final_stage_id=0)
    await pool.submit_initial("r", state, request)

    # Call the corresponding stage processor based on the type
    if stage_type == "diffusion":
        await pool.process_diffusion_output(output)
    else:
        await pool.process_llm_raw_outputs(
            0,
            OmniEngineCoreOutputs(outputs=[output], timestamp=1.0, scheduler_stats=None, weight_version=None),
        )

    # Then ensure the watermarking behavior is as expected
    if watermarking is not False:
        watermarker.watermark_output.assert_called_once()
    else:
        watermarker.watermark_output.assert_not_called()


class _OffsetAudioWatermarker(AudioWatermarkerBase[None]):
    """A fake watermarker that just adds one to audio."""

    def _new_audio_state(self, data: AudioTensor) -> None:
        return None

    def _watermark_audio(self, data: AudioTensor, state: None) -> AudioTensor:
        return AudioTensor(data.samples + 1, data.sample_rate)

    def _is_audio_watermarked(self, data: AudioTensor) -> bool:
        raise NotImplementedError("detection is not exercised in these tests")


class _FailingAudioWatermarker(_OffsetAudioWatermarker):
    """A fake watermarker whose backend fails while fail is set."""

    def __init__(self, fail: bool = True) -> None:
        super().__init__()
        self.fail = fail

    def _watermark_audio(self, data: AudioTensor, state: None) -> AudioTensor:
        if self.fail:
            raise RuntimeError("watermarking failed")
        return super()._watermark_audio(data, state)


def _audio_stage_pool(
    client: FakeStageClient,
    *,
    output_processor: FakeOutputProcessor | MultimodalOutputProcessor | None = None,
    watermarker: Watermarker | None = None,
    strict: bool = True,
    prom_metrics: OmniPrometheusMetrics | None = None,
) -> StagePool:
    return StagePool(
        0,
        client,
        output_processor=output_processor,
        watermarkers={"audio": watermarker or _OffsetAudioWatermarker()},
        strict_watermarking=strict,
        prom_metrics=prom_metrics,
    )


def _audio_stage_client(stage_type: str) -> FakeStageClient:
    return FakeStageClient(stage_type=stage_type, final_output=True, final_output_type="audio")


def _diffusion_audio_output(request_id: str, sample_rate: int | None) -> OmniRequestOutput:
    return OmniRequestOutput.from_diffusion(
        request_id=request_id,
        images=[],
        multimodal_output={"audio": torch.zeros(1, 1, 8), "audio_sample_rate": sample_rate},
        final_output_type="audio",
    )


async def _llm_audio_pool_with_request(
    watermarker: Watermarker,
    *,
    strict: bool = True,
    req_id: str,
    prom_metrics: OmniPrometheusMetrics | None = None,
) -> StagePool:
    """Build an LLM audio stage pool with the real output processor, and submit a request to it."""
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    pool = _audio_stage_pool(
        _audio_stage_client("llm"),
        output_processor=processor,
        watermarker=watermarker,
        strict=strict,
        prom_metrics=prom_metrics,
    )
    params = SamplingParams(detokenize=False)
    request = _processed_request(req_id, params)
    request.external_req_id = req_id
    state = OrchestratorRequestState(request_id=req_id, sampling_params_list=[params], final_stage_id=0)
    await pool.submit_initial(req_id, state, request)
    return pool


def _llm_audio_chunk(*, req_id: str, finished: bool) -> OmniEngineCoreOutputs:
    """Build one audio chunk of a request, which may or may not be the last one."""
    output = OmniEngineCoreOutput(
        request_id=req_id,
        new_token_ids=[1],
        multimodal_output={"model_outputs": torch.zeros(8), "sr": 24_000},
        finish_reason=FinishReason.STOP if finished else None,
    )
    return OmniEngineCoreOutputs(outputs=[output], timestamp=1.0)


def _watermark_counts(model_name: str) -> dict[str, float]:
    """Get the non-zero audio watermark request counts for a model, by status."""
    counts = {}
    for status in WatermarkStatus:
        labels = {"model_name": model_name, "modality": "audio", "status": status.value}
        if count := REGISTRY.get_sample_value(metric_defs.WATERMARK_REQUESTS + "_total", labels):
            counts[status.value] = count
    return counts


async def _start_failing_stream(
    model_name: str,
    prom_metrics: OmniPrometheusMetrics,
    watermarker: _FailingAudioWatermarker,
    *,
    strict: bool,
    req_id: str,
) -> StagePool:
    pool = await _llm_audio_pool_with_request(watermarker, strict=strict, req_id=req_id, prom_metrics=prom_metrics)

    # The first chunk is watermarked, and nothing is counted before the request ends
    await pool.process_llm_raw_outputs(0, _llm_audio_chunk(req_id=req_id, finished=False))
    assert _watermark_counts(model_name) == {}

    # The second chunk fails. Note that the error output ends the request if strict is True
    watermarker.fail = True
    await pool.process_llm_raw_outputs(0, _llm_audio_chunk(req_id=req_id, finished=False))
    return pool


@pytest.mark.asyncio
async def test_strict_watermark_failure_replaces_llm_output_with_error() -> None:
    """Ensure strict LLM watermark failures never emit the unwatermarked output."""
    processor = FakeOutputProcessor(request_outputs=[_build_request_output("bad"), _build_request_output("good")])
    processor.request_states = {"bad": object(), "good": object()}
    pool = _audio_stage_pool(_audio_stage_client("llm"), output_processor=processor)
    for request_id in ("bad", "good"):
        state = OrchestratorRequestState(
            request_id=request_id, sampling_params_list=[SamplingParams()], final_stage_id=0
        )
        await pool.submit_initial(request_id, state, SimpleNamespace(request_id=request_id))
    raw_outputs = [
        OmniEngineCoreOutput(request_id="bad", new_token_ids=[], multimodal_output={"model_outputs": torch.zeros(8)}),
        OmniEngineCoreOutput(
            request_id="good", new_token_ids=[], multimodal_output={"model_outputs": torch.zeros(8), "sr": 24_000}
        ),
    ]

    outputs = await pool.process_llm_raw_outputs(
        0, OmniEngineCoreOutputs(outputs=raw_outputs, timestamp=1.0, scheduler_stats=None, weight_version=None)
    )

    good_output, bad_output = outputs
    assert good_output.request_id == "good"
    assert (bad_output.request_id, bad_output.error) == ("bad", "Failed to watermark output")


@pytest.mark.asyncio
async def test_strict_watermark_failure_is_request_scoped(orchestrator_factory) -> None:
    """Ensure a strict watermark failure only fails its request and the orchestrator keeps serving."""
    stage0 = _audio_stage_client("diffusion")
    orchestrator_fixture = orchestrator_factory([stage0], stage_pools=[_audio_stage_pool(stage0)])
    try:
        for request_id in ("req-bad", "req-good"):
            await _enqueue_add_request(
                orchestrator_fixture,
                request_id=request_id,
                prompt={"prompt": "a drum loop"},
                original_prompt={"prompt": "a drum loop"},
                sampling_params_list=[OmniDiffusionSamplingParams()],
                final_stage_id=0,
            )
        await _wait_for(lambda: len(stage0.add_request_calls) == 2)
        stage0.push_diffusion_output(_diffusion_audio_output("req-bad", sample_rate=None))
        stage0.push_diffusion_output(_diffusion_audio_output("req-good", sample_rate=16_000))

        # Outputs are pushed in order, so the failed request's error arrives first
        error_msg = orchestrator_fixture.output_sync_q.get(timeout=2.0)
        output_msg = orchestrator_fixture.output_sync_q.get(timeout=2.0)

        # Ensure that the bad req is sad, the other one isn't, and that the orchestrator is alive
        assert isinstance(error_msg, ErrorMessage)
        assert isinstance(output_msg, OutputMessage)
        assert (error_msg.request_id, error_msg.fatal) == ("req-bad", False)
        assert output_msg.request_id == "req-good"
        assert torch.equal(output_msg.engine_outputs.multimodal_output["audio"], torch.ones(1, 1, 8))
        assert orchestrator_fixture.thread.is_alive()
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("watermarker_cls", "watermarking", "inc_status"),
    [
        (_OffsetAudioWatermarker, None, "watermarked"),
        (_FailingAudioWatermarker, None, "skipped"),
        (_OffsetAudioWatermarker, False, "not_watermarked"),
    ],
)
async def test_finished_request_watermark_status_is_counted(
    orchestrator_factory,
    request: pytest.FixtureRequest,
    watermarker_cls: type[Watermarker],
    watermarking: bool | None,
    inc_status: str,
) -> None:
    """Ensure a finished request is counted by whether its output was watermarked."""
    # We use this tests's ID as model name to ensure Prometheus metrics don't pollute other tests
    model_name = request.node.nodeid
    stage0 = _audio_stage_client("diffusion")
    pool = _audio_stage_pool(
        stage0, watermarker=watermarker_cls(), prom_metrics=OmniPrometheusMetrics(model_name=model_name)
    )
    orchestrator_fixture = orchestrator_factory([stage0], stage_pools=[pool])
    req_id = "wm-req"
    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id=req_id,
            prompt={"prompt": "a drum loop"},
            original_prompt={"prompt": "a drum loop"},
            sampling_params_list=[OmniDiffusionSamplingParams(watermarking=watermarking)],
            final_stage_id=0,
        )
        await _wait_for(lambda: len(stage0.add_request_calls) == 1)
        stage0.push_diffusion_output(_diffusion_audio_output(req_id, sample_rate=16_000))

        orchestrator_fixture.output_sync_q.get(timeout=2.0)
        # Ensure that Audio watermarking metrics are incremented for the correct status
        assert _watermark_counts(model_name) == {inc_status: 1}
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_diffusion_engine_error_is_counted_as_no_media(request: pytest.FixtureRequest) -> None:
    """Ensure a diffusion engine error is counted as no media, since it has no output to watermark."""
    model_name = request.node.nodeid
    req_id = "error-req"
    pool = _audio_stage_pool(
        _audio_stage_client("diffusion"), prom_metrics=OmniPrometheusMetrics(model_name=model_name)
    )
    params = OmniDiffusionSamplingParams()
    state = OrchestratorRequestState(request_id=req_id, sampling_params_list=[params], final_stage_id=0)
    await pool.submit_initial(req_id, state, {"prompt": "a drum loop"})

    error_output = OmniRequestOutput.from_error(req_id, "This request failed!")
    await pool.process_diffusion_output(error_output)

    assert _watermark_counts(model_name) == {"no_media": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("audio", [None, []], ids=["no audio", "empty audio"])
async def test_diffusion_output_without_audio_is_counted_as_no_media(
    request: pytest.FixtureRequest, audio: list | None
) -> None:
    """Ensure a finished request without audio to watermark is labeled as no_media."""
    model_name = request.node.nodeid
    req_id = "no-media-req"
    pool = _audio_stage_pool(
        _audio_stage_client("diffusion"), prom_metrics=OmniPrometheusMetrics(model_name=model_name)
    )
    params = OmniDiffusionSamplingParams()
    state = OrchestratorRequestState(request_id=req_id, sampling_params_list=[params], final_stage_id=0)
    await pool.submit_initial(req_id, state, {"prompt": "a drum loop"})

    # Get a valid audio output, and patch the parametrized bad value over it
    output = _diffusion_audio_output(req_id, sample_rate=16_000)
    output.multimodal_output["audio"] = audio
    await pool.process_diffusion_output(output)

    assert _watermark_counts(model_name) == {"no_media": 1}


@pytest.mark.asyncio
async def test_stream_failure_with_strict_watermark_increments_skipped(
    request: pytest.FixtureRequest,
) -> None:
    """Ensure a stream whose watermarking fails midway is counted once, as skipped, when it ends."""
    model_name = request.node.nodeid
    prom_metrics = OmniPrometheusMetrics(model_name=model_name)
    req_id = "stream-req"
    watermarker = _FailingAudioWatermarker(fail=False)
    await _start_failing_stream(model_name, prom_metrics, watermarker, strict=True, req_id=req_id)
    assert _watermark_counts(model_name) == {"skipped": 1}


@pytest.mark.asyncio
async def test_stream_failure_with_non_strict_watermark_increments_skipped(
    request: pytest.FixtureRequest,
) -> None:
    """Ensure a stream whose watermarking fails midway is counted once, as skipped, when it ends."""
    model_name = request.node.nodeid
    prom_metrics = OmniPrometheusMetrics(model_name=model_name)
    req_id = "stream-req"
    watermarker = _FailingAudioWatermarker(fail=False)
    pool = await _start_failing_stream(model_name, prom_metrics, watermarker, strict=False, req_id=req_id)

    # Since the request is not finished, we have no counts yet
    assert _watermark_counts(model_name) == {}
    watermarker.fail = False
    # Even though the final chunk was successful, this is a skip because of earlier failures
    await pool.process_llm_raw_outputs(0, _llm_audio_chunk(req_id=req_id, finished=True))
    assert _watermark_counts(model_name) == {"skipped": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("audio_chunks", "counts"),
    [
        pytest.param(1, {"watermarked": 1}, id="audio then empty chunk"),
        pytest.param(0, {"no_media": 1}, id="only empty chunk"),
    ],
)
async def test_stream_ending_with_empty_chunk_is_counted_by_its_audio(
    request: pytest.FixtureRequest, audio_chunks: int, counts: dict[str, float]
) -> None:
    """Ensure a stream ending with an empty chunk is counted by whether any of its chunks had audio."""
    model_name = request.node.nodeid
    prom_metrics = OmniPrometheusMetrics(model_name=model_name)
    req_id = "stream-req"
    pool = await _llm_audio_pool_with_request(_OffsetAudioWatermarker(), req_id=req_id, prom_metrics=prom_metrics)
    for _ in range(audio_chunks):
        await pool.process_llm_raw_outputs(0, _llm_audio_chunk(req_id=req_id, finished=False))

    final_chunk = _llm_audio_chunk(req_id=req_id, finished=True)
    final_chunk.outputs[0].multimodal_output["model_outputs"] = []
    await pool.process_llm_raw_outputs(0, final_chunk)
    assert _watermark_counts(model_name) == counts


@pytest.mark.asyncio
async def test_request_aborted_during_watermarking_is_not_counted(request: pytest.FixtureRequest) -> None:
    """Ensure a request aborted while its output is being watermarked isn't counted as finished."""
    model_name = request.node.nodeid
    watermark_started = threading.Event()
    release_watermark = threading.Event()
    # Timeout is just to make sure this test doesn't hang the CI if it fails
    timeout_sec = 5
    req_id = "abort-req"

    def watermark_output(_request_id, samples, _metadata):
        # Runs in the watermark worker thread, and blocks until the test releases it
        watermark_started.set()
        release_watermark.wait(timeout=timeout_sec)
        return samples

    watermarker = MagicMock()
    watermarker.watermark_output.side_effect = watermark_output
    pool = await _llm_audio_pool_with_request(
        watermarker, req_id=req_id, prom_metrics=OmniPrometheusMetrics(model_name=model_name)
    )
    processing = asyncio.create_task(pool.process_llm_raw_outputs(0, _llm_audio_chunk(req_id=req_id, finished=False)))
    # Wait until processing is paused mid-watermark, holding the watermark lock, with the req still in the processor
    assert await asyncio.to_thread(watermark_started.wait, timeout_sec)

    # The abort drops the req from the output processor, but blocks on the watermark lock
    aborting = asyncio.create_task(pool.abort_requests([req_id]))
    await _wait_for(lambda: req_id not in pool.output_processor.request_states)

    # Release and ensure the req isn't counted in watermarking metrics due to abort
    release_watermark.set()
    await asyncio.gather(processing, aborting)
    assert _watermark_counts(model_name) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("watermark_failed", "late_counts"),
    [
        pytest.param(False, {}),
        pytest.param(True, {"skipped": 1}),
    ],
)
async def test_output_that_becomes_late_counts_only_watermark_failures(
    watermark_failed: bool, late_counts: dict[str, int], request: pytest.FixtureRequest
) -> None:
    """Check lateness after the watermark worker completes."""
    model_name = request.node.nodeid
    req_id = "resumable-req"
    became_late = threading.Event()

    def watermark_output(_request_id, samples, _metadata):
        # Runs in the watermark worker thread
        became_late.set()
        if watermark_failed:
            raise ValueError("watermark failed")
        return samples

    watermarker = MagicMock()
    watermarker.watermark_output.side_effect = watermark_output
    pool = await _llm_audio_pool_with_request(
        watermarker, strict=False, req_id=req_id, prom_metrics=OmniPrometheusMetrics(model_name=model_name)
    )

    await pool.process_llm_raw_outputs(
        0, _llm_audio_chunk(req_id=req_id, finished=False), late_output=lambda _output: became_late.is_set()
    )
    assert _watermark_counts(model_name) == late_counts

    pool.end_watermark_period([req_id], count_all_statuses=True)
    assert _watermark_counts(model_name) == late_counts | {"no_media": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("watermark_failed", "count_all_statuses", "first_period_counts"),
    [
        pytest.param(True, True, {"skipped": 1}, id="completed-failure"),
        pytest.param(True, False, {"skipped": 1}, id="cancelled-failure"),
        pytest.param(False, False, {}, id="cancelled-success"),
    ],
)
async def test_watermark_period_is_counted_by_its_own_chunks(
    request: pytest.FixtureRequest,
    watermark_failed: bool,
    count_all_statuses: bool,
    first_period_counts: dict[str, float],
) -> None:
    """Count failures even when a long-running request's reply is cancelled."""
    model_name = request.node.nodeid
    prom_metrics = OmniPrometheusMetrics(model_name=model_name)
    req_id = "resumable-req"
    watermarker = _FailingAudioWatermarker(fail=watermark_failed)
    pool = await _llm_audio_pool_with_request(watermarker, strict=False, req_id=req_id, prom_metrics=prom_metrics)

    await pool.process_llm_raw_outputs(0, _llm_audio_chunk(req_id=req_id, finished=False))
    pool.end_watermark_period([req_id], count_all_statuses=count_all_statuses)
    assert _watermark_counts(model_name) == first_period_counts

    # Run a successful watermarking and ensure the previous fail count doesn't carry forward too
    watermarker.fail = False
    await pool.process_llm_raw_outputs(0, _llm_audio_chunk(req_id=req_id, finished=False))
    pool.end_watermark_period([req_id], count_all_statuses=True)
    assert _watermark_counts(model_name) == first_period_counts | {"watermarked": 1}

    # A period without output (e.g., a response without audio) doesn't carry forward the previous success either
    pool.end_watermark_period([req_id], count_all_statuses=True)
    assert _watermark_counts(model_name) == first_period_counts | {"watermarked": 1, "no_media": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strict", "finished", "counts"),
    [
        pytest.param(False, True, {"watermarked": 1}),
        pytest.param(True, False, {"skipped": 1}),
    ],
)
async def test_ended_request_is_not_counted_again_at_watermark_period_end(
    request: pytest.FixtureRequest, strict: bool, finished: bool, counts: dict[str, float]
) -> None:
    """Ensure a request that ended, by finishing or failing strict watermarking, isn't counted again at its period end."""
    model_name = request.node.nodeid
    prom_metrics = OmniPrometheusMetrics(model_name=model_name)
    req_id = "resumable-req"
    # Watermarking only fails with strict set here, which ends the request
    pool = await _llm_audio_pool_with_request(
        _FailingAudioWatermarker(fail=strict), strict=strict, req_id=req_id, prom_metrics=prom_metrics
    )

    await pool.process_llm_raw_outputs(0, _llm_audio_chunk(req_id=req_id, finished=finished))
    assert _watermark_counts(model_name) == counts
    pool.end_watermark_period([req_id], count_all_statuses=True)
    assert _watermark_counts(model_name) == counts


@pytest.mark.asyncio
async def test_run_single_stage_diffusion_streaming_forwards_intermediate_chunks(orchestrator_factory) -> None:
    """Intermediate diffusion chunks (finished=False) reach the frontend before the final chunk."""
    stage0 = FakeStageClient(stage_type="diffusion", final_output=True, final_output_type="image")
    orchestrator_fixture = orchestrator_factory([stage0])
    params = OmniDiffusionSamplingParams()

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-stream",
            prompt={"prompt": "draw a cat"},
            original_prompt={"prompt": "draw a cat"},
            sampling_params_list=[params],
            final_stage_id=0,
        )

        await _wait_for(lambda: len(stage0.add_request_calls) == 1)
        stage0.push_diffusion_output(
            OmniRequestOutput.from_diffusion(
                request_id="req-stream",
                images=[],
                final_output_type="image",
                custom_output={"chunk": 0},
                finished=False,
            )
        )
        stage0.push_diffusion_output(
            OmniRequestOutput.from_diffusion(
                request_id="req-stream",
                images=[],
                final_output_type="image",
                custom_output={"chunk": 1},
                finished=True,
            )
        )

        output_msgs: list[OutputMessage] = []
        deadline = time.monotonic() + 2.0
        while not output_msgs or not output_msgs[-1].finished:
            if time.monotonic() >= deadline:
                raise AssertionError(
                    f"Timed out waiting for finished orchestrator output, got {len(output_msgs)} message(s)"
                )
            try:
                msg = orchestrator_fixture.output_sync_q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue
            if isinstance(msg, OutputMessage):
                output_msgs.append(msg)

        assert [msg.request_id for msg in output_msgs] == ["req-stream", "req-stream"]
        assert [msg.finished for msg in output_msgs] == [False, True]
        assert [msg.engine_outputs.finished for msg in output_msgs] == [False, True]
        assert [msg.engine_outputs.custom_output["chunk"] for msg in output_msgs] == [0, 1]
        await _wait_for(lambda: "req-stream" not in orchestrator_fixture.orchestrator.request_states)
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_run_llm_to_diffusion(orchestrator_factory) -> None:
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="diffusion", final_output=True, final_output_type="image")
    processors = [
        FakeOutputProcessor(request_outputs=[_build_request_output("req-img", token_ids=[3, 4], finished=True)]),
        FakeOutputProcessor(),
    ]
    orchestrator_fixture = orchestrator_factory([stage0, stage1], output_processors=processors)
    request = SimpleNamespace(request_id="req-img", prompt_token_ids=[1, 2, 3])
    params = OmniDiffusionSamplingParams()
    original_prompt = {"prompt": "draw a fox"}

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-img",
            prompt=request,
            original_prompt=original_prompt,
            sampling_params_list=[_sampling_params(), params],
            final_stage_id=1,
        )

        await _wait_for(lambda: len(stage0.add_request_calls) == 1)
        stage0.push_engine_core_outputs(_engine_core_outputs("stage0-raw", 1.0))

        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        assert stage1.add_request_calls[0] == ("req-img", original_prompt, params)

        stage1.push_diffusion_output(
            OmniRequestOutput.from_diffusion(
                request_id="req-img",
                images=[],
                final_output_type="image",
            )
        )

        output_msg = await _get_output_message(orchestrator_fixture)

        assert output_msg.request_id == "req-img"
        assert output_msg.stage_id == 1
        assert output_msg.finished is True
        assert output_msg.engine_outputs.request_id == "req-img"
        assert "req-img" not in orchestrator_fixture.orchestrator.request_states
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_run_async_chunk(orchestrator_factory) -> None:
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=True)
    processors = [
        FakeOutputProcessor(request_outputs=[_build_request_output("req-async", token_ids=[1], finished=True)]),
        FakeOutputProcessor(request_outputs=[_build_request_output("req-async", token_ids=[20, 21], finished=True)]),
    ]
    orchestrator_fixture = orchestrator_factory(
        [stage0, stage1],
        output_processors=processors,
        async_chunk=True,
    )
    request = SimpleNamespace(request_id="req-async", prompt_token_ids=[1, 2, 3, 4])

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-async",
            prompt=request,
            original_prompt={"prompt": "hello async"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )

        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        prewarmed_request = stage1.add_request_calls[0][0]
        assert prewarmed_request.request_id == "req-async"
        # ndarray prompt token ids are falsy when the single placeholder is 0.
        assert len(prewarmed_request.prompt_token_ids) > 0
        assert all(token_id == 0 for token_id in prewarmed_request.prompt_token_ids)

        stage1.push_engine_core_outputs(_engine_core_outputs("stage1-final", 3.0))

        await _wait_for(
            lambda: orchestrator_fixture.orchestrator.request_states["req-async"].pending_final_output is not None
        )
        stage0.push_engine_core_outputs(_engine_core_outputs("stage0-final", 3.1))
        output_msg = await _get_output_message(orchestrator_fixture)

        assert output_msg.request_id == "req-async"
        assert output_msg.stage_id == 1
        assert output_msg.finished is True
        assert "req-async" not in orchestrator_fixture.orchestrator.request_states
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_async_chunk_raw_terminal_without_processed_output_finishes_request(orchestrator_factory) -> None:
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=True, final_output_type="audio")
    orchestrator_fixture = orchestrator_factory(
        [stage0, stage1],
        output_processors=[FakeOutputProcessor(), FakeOutputProcessor()],
        async_chunk=True,
    )
    request = FakePromptRequest(
        request_id="req-stream-terminal",
        prompt_token_ids=[1, 2, 3, 4],
    )

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id=request.request_id,
            prompt=request,
            original_prompt={"prompt": "stream audio"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )

        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        stage1.push_engine_core_outputs(_terminal_engine_core_outputs(request.request_id))

        output_msg = await _get_output_message(orchestrator_fixture)

        assert output_msg.request_id == request.request_id
        assert output_msg.stage_id == 1
        assert output_msg.finished is True
        assert output_msg.engine_outputs.finished is True
        assert output_msg.engine_outputs.outputs[0].multimodal_output["audio"].numel() == 0
        assert output_msg.metrics is not None
        if orchestrator_fixture.orchestrator._event_driven_orch:
            assert output_msg.metrics.orchestrator_dispatch_batches == 1
            assert output_msg.metrics.orchestrator_dispatch_wait_ms >= 0.0
            assert output_msg.metrics.orchestrator_dispatch_wait_max_ms >= 0.0
        else:
            assert output_msg.metrics.orchestrator_dispatch_batches is None
            assert output_msg.metrics.orchestrator_dispatch_wait_ms is None
            assert output_msg.metrics.orchestrator_dispatch_wait_max_ms is None
        await _wait_for(lambda: request.request_id not in orchestrator_fixture.orchestrator.request_states)
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_async_chunk_data_then_raw_terminal_finishes_once(orchestrator_factory) -> None:
    request_id = "req-stream-data-terminal"
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=True, final_output_type="audio")
    final_data = _build_request_output(
        request_id,
        token_ids=[20, 21],
        finished=False,
        text="last audio chunk",
    )
    orchestrator_fixture = orchestrator_factory(
        [stage0, stage1],
        output_processors=[
            FakeOutputProcessor(),
            FakeOutputProcessor(request_outputs=[final_data]),
        ],
        async_chunk=True,
    )
    request = FakePromptRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3, 4],
    )

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id=request_id,
            prompt=request,
            original_prompt={"prompt": "stream audio"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )

        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        stage1.push_engine_core_outputs(_terminal_engine_core_outputs(request_id))

        data_msg = await _get_output_message(orchestrator_fixture)
        terminal_msg = await _get_output_message(orchestrator_fixture)

        assert data_msg.engine_outputs is final_data
        assert data_msg.finished is False
        assert terminal_msg.request_id == request_id
        assert terminal_msg.stage_id == 1
        assert terminal_msg.finished is True
        assert terminal_msg.engine_outputs.finished is True
        await _wait_for(lambda: request_id not in orchestrator_fixture.orchestrator.request_states)
        await asyncio.sleep(0.05)
        with pytest.raises(queue.Empty):
            orchestrator_fixture.output_sync_q.get_nowait()
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_async_chunk_processed_terminal_and_raw_terminal_finishes_once(orchestrator_factory) -> None:
    request_id = "req-stream-processed-terminal"
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=True, final_output_type="audio")
    processed_terminal = _build_request_output(
        request_id,
        token_ids=[20, 21],
        finished=True,
        text="last audio chunk",
    )
    orchestrator_fixture = orchestrator_factory(
        [stage0, stage1],
        output_processors=[
            FakeOutputProcessor(),
            FakeOutputProcessor(request_outputs=[processed_terminal]),
        ],
        async_chunk=True,
    )
    request = FakePromptRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3, 4],
    )

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id=request_id,
            prompt=request,
            original_prompt={"prompt": "stream audio"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )

        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        stage1.push_engine_core_outputs(_terminal_engine_core_outputs(request_id))

        terminal_msg = await _get_output_message(orchestrator_fixture)

        assert terminal_msg.engine_outputs is processed_terminal
        assert terminal_msg.finished is True
        await _wait_for(lambda: request_id not in orchestrator_fixture.orchestrator.request_states)
        await asyncio.sleep(0.05)
        with pytest.raises(queue.Empty):
            orchestrator_fixture.output_sync_q.get_nowait()
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_async_chunk_raw_terminal_error_preserved_and_finishes_once(orchestrator_factory, mocker) -> None:
    """An oversized-chunk ERROR terminal reaches the client as an error.

    The unified stage-error handler must preserve the scheduler rejection
    before normal terminal finishing can emit an empty successful output.
    """
    request_id = "req-stream-error-terminal"
    reason = "async chunk requires 65552 tokens, but max_num_scheduled_tokens is 65536"
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=True, final_output_type="audio")
    orchestrator_fixture = orchestrator_factory(
        [stage0, stage1],
        output_processors=[FakeOutputProcessor(), FakeOutputProcessor()],
        async_chunk=True,
    )
    handle_stage_error = mocker.spy(orchestrator_fixture.orchestrator, "_handle_stage_error")
    request = FakePromptRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3, 4],
    )

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id=request_id,
            prompt=request,
            original_prompt={"prompt": "stream audio"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )

        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        raw_outputs = _error_engine_core_outputs(request_id, reason)
        stage1.push_engine_core_outputs(raw_outputs)

        error_msg = await _get_error_message(orchestrator_fixture)

        assert isinstance(error_msg, ErrorMessage)
        assert (error_msg.request_id, error_msg.stage_id, error_msg.error) == (request_id, 1, reason)
        assert error_msg.fatal is False
        await _wait_for(lambda: request_id not in orchestrator_fixture.orchestrator.request_states)
        handle_stage_error.assert_awaited_once_with(1, raw_outputs.outputs[0], error=reason, request_id=request_id)
        # abort=True cleanup reached every stage holding the request.
        assert stage0.abort_calls == [[request_id]]
        assert stage1.abort_calls == [[request_id]]
        assert all(
            pool.get_bound_replica_id(request_id) is None for pool in orchestrator_fixture.orchestrator.stage_pools
        )
        await asyncio.sleep(0.05)
        with pytest.raises(queue.Empty):
            orchestrator_fixture.output_sync_q.get_nowait()
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_async_chunk_raw_terminal_error_multi_final_stage_fails_fast(orchestrator_factory) -> None:
    """A final-stage ERROR fails fast instead of waiting for the other final stage."""
    request_id = "req-stream-error-multi-final"
    reason = "async chunk requires 65552 tokens, but max_num_scheduled_tokens is 65536"
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=True, final_output_type="audio")
    stage2 = FakeStageClient(stage_type="llm", final_output=True, final_output_type="audio")
    orchestrator_fixture = orchestrator_factory(
        [stage0, stage1, stage2],
        output_processors=[
            FakeOutputProcessor(),
            FakeOutputProcessor(),
            FakeOutputProcessor(),
        ],
        async_chunk=True,
    )
    request = FakePromptRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3, 4],
    )

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id=request_id,
            prompt=request,
            original_prompt={"prompt": "stream audio"},
            sampling_params_list=[_sampling_params(), _sampling_params(), _sampling_params()],
            final_stage_id=2,
            final_output_stage_ids=[1, 2],
        )

        await _wait_for(lambda: len(stage1.add_request_calls) == 1 and len(stage2.add_request_calls) == 1)
        # Only stage-1 terminates, with ERROR; stage-2 never finishes.
        stage1.push_engine_core_outputs(_error_engine_core_outputs(request_id, reason))

        # Normal terminal finishing would wait for stage-2 forever without
        # the earlier unified error handler, and this get would time out.
        error_msg = await _get_error_message(orchestrator_fixture)

        assert isinstance(error_msg, ErrorMessage)
        assert (error_msg.request_id, error_msg.stage_id, error_msg.error) == (request_id, 1, reason)
        assert error_msg.fatal is False
        await _wait_for(lambda: request_id not in orchestrator_fixture.orchestrator.request_states)
        # The still-running final stage was aborted with the request.
        assert stage2.abort_calls == [[request_id]]
        await asyncio.sleep(0.05)
        with pytest.raises(queue.Empty):
            orchestrator_fixture.output_sync_q.get_nowait()
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_async_chunk_raw_terminal_length_keeps_empty_fallback(orchestrator_factory) -> None:
    """Non-ERROR raw terminals keep the existing empty-output fallback."""
    request_id = "req-stream-length-terminal"
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=True, final_output_type="audio")
    orchestrator_fixture = orchestrator_factory(
        [stage0, stage1],
        output_processors=[FakeOutputProcessor(), FakeOutputProcessor()],
        async_chunk=True,
    )
    request = FakePromptRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3, 4],
    )

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id=request_id,
            prompt=request,
            original_prompt={"prompt": "stream audio"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )

        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        stage1.push_engine_core_outputs(_terminal_engine_core_outputs(request_id, finish_reason=FinishReason.LENGTH))

        terminal_msg = await _get_output_message(orchestrator_fixture)

        assert terminal_msg.request_id == request_id
        assert terminal_msg.stage_id == 1
        assert terminal_msg.finished is True
        engine_output = terminal_msg.engine_outputs
        assert getattr(engine_output, "error", None) is None
        assert engine_output.outputs[0].finish_reason == "stop"
        assert engine_output.outputs[0].multimodal_output["audio"].numel() == 0
        assert engine_output.finished is True
        await _wait_for(lambda: request_id not in orchestrator_fixture.orchestrator.request_states)
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_async_chunk_non_final_stage_error_fails_request(orchestrator_factory) -> None:
    """An ERROR terminal from a non-final stage fails the whole request."""
    request_id = "req-stream-error-stage0"
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=True, final_output_type="audio")
    orchestrator_fixture = orchestrator_factory(
        [stage0, stage1],
        output_processors=[FakeOutputProcessor(), FakeOutputProcessor()],
        async_chunk=True,
    )
    request = FakePromptRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3, 4],
    )

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id=request_id,
            prompt=request,
            original_prompt={"prompt": "stream audio"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )

        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        reason = "stage 0 blew up"
        stage0.push_engine_core_outputs(_error_engine_core_outputs(request_id, reason))

        error_msg = await _get_error_message(orchestrator_fixture)

        assert isinstance(error_msg, ErrorMessage)
        assert (error_msg.request_id, error_msg.stage_id, error_msg.error) == (request_id, 0, reason)
        assert error_msg.fatal is False
        await _wait_for(lambda: request_id not in orchestrator_fixture.orchestrator.request_states)
        assert stage0.abort_calls == [[request_id]]
        assert stage1.abort_calls == [[request_id]]
        await asyncio.sleep(0.05)
        with pytest.raises(queue.Empty):
            orchestrator_fixture.output_sync_q.get_nowait()
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_run_shutdown(orchestrator_factory) -> None:
    stages = [
        FakeStageClient(stage_type="llm", final_output=False),
        FakeStageClient(stage_type="diffusion", final_output=True, final_output_type="image"),
    ]
    orchestrator_fixture = orchestrator_factory(stages)

    await _shutdown_orchestrator(orchestrator_fixture)

    assert not orchestrator_fixture.thread.is_alive()
    for stage in stages:
        assert stage.shutdown_calls == 1


@pytest.mark.asyncio
async def test_run_abort(orchestrator_factory) -> None:
    stages = [
        FakeStageClient(stage_type="llm", final_output=False),
        FakeStageClient(stage_type="llm", final_output=True),
    ]
    processors = [
        FakeOutputProcessor(request_outputs=[_build_request_output("req-abort", token_ids=[1], finished=True)]),
        FakeOutputProcessor(request_outputs=[_build_request_output("req-abort", token_ids=[2], finished=True)]),
    ]
    orchestrator_fixture = orchestrator_factory(stages, output_processors=processors)
    request = SimpleNamespace(request_id="req-abort", prompt_token_ids=[1, 2, 3])

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-abort",
            prompt=request,
            original_prompt={"prompt": "cancel me"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )
        await _wait_for(lambda: len(stages[0].add_request_calls) == 1)

        await _enqueue_abort_request(orchestrator_fixture, ["req-abort"])
        await _wait_for(lambda: bool(stages[0].abort_calls))

        assert stages[0].abort_calls == [["req-abort"]]
        assert stages[1].abort_calls == []
        assert "req-abort" not in orchestrator_fixture.orchestrator.request_states
        # Fire-and-forget abort must not emit an RPC result.
        assert orchestrator_fixture.queues[2].sync_q.empty()
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_run_abort_emits_result_when_rpc_id_set(orchestrator_factory) -> None:
    stages = [
        FakeStageClient(stage_type="llm", final_output=False),
        FakeStageClient(
            stage_type="llm",
            final_output=True,
            next_inputs=[{"prompt_token_ids": [7, 8, 9]}],
        ),
    ]
    processors = [
        FakeOutputProcessor(request_outputs=[_build_request_output("req-ack", token_ids=[1], finished=True)]),
        FakeOutputProcessor(request_outputs=[_build_request_output("req-ack", token_ids=[2], finished=True)]),
    ]
    orchestrator_fixture = orchestrator_factory(stages, output_processors=processors)
    request = SimpleNamespace(request_id="req-ack", prompt_token_ids=[1, 2, 3])

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-ack",
            prompt=request,
            original_prompt={"prompt": "cancel with ack"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )
        await _wait_for(lambda: len(stages[0].add_request_calls) == 1)
        # Abort outputs come from the final AR stage's output processor, and
        # StagePool.abort_requests only collects for requests with a live
        # replica binding. Forward off stage-0 first so stage-1 is bound.
        stages[0].push_engine_core_outputs(_engine_core_outputs("stage0-raw", 1.0))
        await _wait_for(lambda: len(stages[1].add_request_calls) == 1)

        orchestrator_fixture.request_sync_q.put_nowait(AbortRequestMessage(request_ids=["req-ack"], rpc_id="abort-1"))
        result = await _get_rpc_message(orchestrator_fixture)
        assert isinstance(result, AbortResultMessage)
        assert result.rpc_id == "abort-1"
        assert result.success is True
        assert result.error is None
        assert result.rpc_correlation_key == ("abort", "abort-1")
        assert stages[0].abort_calls == [["req-ack"]]
        assert stages[1].abort_calls == [["req-ack"]]
        assert "req-ack" not in orchestrator_fixture.orchestrator.request_states
        assert result.abort_outputs is not None
        assert len(result.abort_outputs) == 1
        abort_msg = result.abort_outputs[0]
        assert abort_msg.request_id == "req-ack"
        assert abort_msg.finished is True
        assert abort_msg.stage_id == 1
        assert list(abort_msg.engine_outputs.outputs[0].token_ids) == [2]
        assert abort_msg.engine_outputs.outputs[0].finish_reason == "abort"
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_abort_marks_only_last_final_stage_output_finished() -> None:
    """A request with two final AR stages must keep earlier abort outputs unfinished."""
    stages = [
        FakeStageClient(stage_type="llm", final_output=True),
        FakeStageClient(stage_type="llm", final_output=True),
    ]
    processors = [
        FakeOutputProcessor(request_outputs=[_build_request_output("req-two", token_ids=[1], finished=True)]),
        FakeOutputProcessor(request_outputs=[_build_request_output("req-two", token_ids=[2], finished=True)]),
    ]
    pools = _build_stage_pools([[stages[0]], [stages[1]]], output_processors=processors)
    pools[0]._request_bindings["req-two"] = 0
    pools[1]._request_bindings["req-two"] = 0

    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
    )
    orchestrator.request_states["req-two"] = OrchestratorRequestState(
        request_id="req-two",
        final_stage_id=1,
        final_output_stage_ids={0, 1},
    )

    outputs = await orchestrator._abort_request_ids(["req-two"])
    assert [(msg.stage_id, msg.finished) for msg in outputs] == [(0, False), (1, True)]
    assert list(outputs[0].engine_outputs.outputs[0].token_ids) == [1]
    assert list(outputs[1].engine_outputs.outputs[0].token_ids) == [2]


@pytest.mark.asyncio
async def test_handle_abort_emits_error_result_on_failure() -> None:
    rpc_queue: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=rpc_queue,
        stage_pools=[],
        stage_metadata=[],
    )

    async def boom(_request_ids, *, abort=False):
        del _request_ids, abort
        raise RuntimeError("cleanup exploded")

    orchestrator._cleanup_request_ids = boom  # type: ignore[method-assign]

    await orchestrator._handle_abort(AbortRequestMessage(request_ids=["req-fail"], rpc_id="abort-err"))

    result = rpc_queue.get_nowait()
    assert isinstance(result, AbortResultMessage)
    assert result.rpc_id == "abort-err"
    assert result.success is False
    assert "cleanup exploded" in (result.error or "")


# ---------------------------------------------------------------------------
# Multi-replica tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_replica_round_robin_distribution(orchestrator_factory) -> None:
    """Two replicas at stage-0, single replica at stage-1.

    Send two requests — they should land on different stage-0 replicas
    (round-robin), then both forward to the single stage-1 replica.
    """
    stage0_r0 = FakeStageClient(stage_type="llm", final_output=False)
    stage0_r1 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(
        stage_type="llm",
        final_output=True,
        next_inputs=[{"prompt_token_ids": [7, 8]}],
    )

    proc0 = FakeOutputProcessor(request_outputs=[_build_request_output("req-0", token_ids=[3], finished=True)])
    proc1 = FakeOutputProcessor(request_outputs=[_build_request_output("req-0", token_ids=[10], finished=True)])

    default_vllm_cfg = SimpleNamespace(model_config=SimpleNamespace(max_model_len=64))
    stage_pools = _build_stage_pools(
        [[stage0_r0, stage0_r1], [stage1]],
        output_processors=[proc0, proc1],
        stage_vllm_configs=[default_vllm_cfg, default_vllm_cfg],
    )

    orchestrator_fixture = orchestrator_factory([], stage_pools=stage_pools)

    try:
        # Request 0 → should land on replica 0 (RR starts at 0)
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-0",
            prompt=SimpleNamespace(request_id="req-0", prompt_token_ids=[1, 2]),
            original_prompt={"prompt": "hello 0"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )
        await _wait_for(lambda: len(stage0_r0.add_request_calls) == 1)
        assert len(stage0_r1.add_request_calls) == 0

        # Request 1 → should land on replica 1 (RR advances)
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-1",
            prompt=SimpleNamespace(request_id="req-1", prompt_token_ids=[5, 6]),
            original_prompt={"prompt": "hello 1"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )
        await _wait_for(lambda: len(stage0_r1.add_request_calls) == 1)
        assert len(stage0_r0.add_request_calls) == 1  # unchanged

        # Complete req-0 at stage-0 replica-0 → should forward to stage-1
        stage0_r0.push_engine_core_outputs(_engine_core_outputs("s0r0-raw", 1.0))
        await _wait_for(lambda: len(stage1.add_request_calls) == 1)
        assert stage1.add_request_calls[0][0].request_id == "req-0"

        # Complete req-0 at stage-1 → final output
        proc1.request_outputs = [_build_request_output("req-0", token_ids=[10], finished=True)]
        stage1.push_engine_core_outputs(_engine_core_outputs("s1-raw", 2.0))
        output_msg = await _get_output_message(orchestrator_fixture)

        assert output_msg.request_id == "req-0"
        assert output_msg.stage_id == 1
        assert output_msg.finished is True
        assert "req-0" not in orchestrator_fixture.orchestrator.request_states
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_multi_replica_abort_broadcasts_to_all_replicas(orchestrator_factory) -> None:
    """Abort must be sent to every replica across all stages."""
    stage0_r0 = FakeStageClient(stage_type="llm", final_output=False)
    stage0_r1 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=True)

    proc0 = FakeOutputProcessor()
    proc1 = FakeOutputProcessor()

    default_vllm_cfg = SimpleNamespace(model_config=SimpleNamespace(max_model_len=64))
    stage_pools = _build_stage_pools(
        [[stage0_r0, stage0_r1], [stage1]],
        output_processors=[proc0, proc1],
        stage_vllm_configs=[default_vllm_cfg, default_vllm_cfg],
    )
    orchestrator_fixture = orchestrator_factory([], stage_pools=stage_pools)

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-abort-mr",
            prompt=SimpleNamespace(request_id="req-abort-mr", prompt_token_ids=[1]),
            original_prompt={"prompt": "cancel"},
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
        )
        await _wait_for(lambda: len(stage0_r0.add_request_calls) == 1)

        await _enqueue_abort_request(orchestrator_fixture, ["req-abort-mr"])
        await _wait_for(lambda: bool(stage0_r0.abort_calls))

        assert stage0_r0.abort_calls == [["req-abort-mr"]]
        assert stage0_r1.abort_calls == []
        assert stage1.abort_calls == []
        assert "req-abort-mr" not in orchestrator_fixture.orchestrator.request_states
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_multi_replica_shutdown_all_replicas(orchestrator_factory) -> None:
    """Shutdown must shut down every replica across all stages."""
    stage0_r0 = FakeStageClient(stage_type="llm", final_output=False)
    stage0_r1 = FakeStageClient(stage_type="llm", final_output=False)
    stage1 = FakeStageClient(stage_type="llm", final_output=True)

    default_vllm_cfg = SimpleNamespace(model_config=SimpleNamespace(max_model_len=64))
    stage_pools = _build_stage_pools(
        [[stage0_r0, stage0_r1], [stage1]],
        stage_vllm_configs=[default_vllm_cfg, default_vllm_cfg],
    )
    orchestrator_fixture = orchestrator_factory([], stage_pools=stage_pools)

    await _shutdown_orchestrator(orchestrator_fixture)

    assert not orchestrator_fixture.thread.is_alive()
    for client in [stage0_r0, stage0_r1, stage1]:
        assert client.shutdown_calls == 1


@pytest.mark.asyncio
async def test_worker_identity_covers_initial_update_abort_and_release(monkeypatch):
    client = FakeStageClient(stage_type="llm", final_output=False)
    processor = FakeOutputProcessor()
    pool = StagePool(0, [client], output_processor=processor)
    released: list[str] = []
    monkeypatch.setattr(pool, "schedule_release_request_resources", released.extend)
    state = OrchestratorRequestState(request_id="session", sampling_params_list=[_sampling_params()])
    pool.bind_worker_request_id("session", "physical")
    for submit in (pool.submit_initial, pool.submit_update):
        request = SimpleNamespace(request_id="session", external_req_id="session", prompt_token_ids=[1])
        await submit("session", state, request)
        wire = client.add_request_calls[-1][0]
        assert wire.request_id == wire.external_req_id == "physical"
        assert processor.add_request_calls[-1][1]["request"].request_id == "session"
    await pool.abort_requests(["session"])
    assert processor.abort_calls == [["session"]]
    assert client.abort_calls == [["physical"]]
    pool.release_binding("session")
    assert released == ["physical"]
    assert pool._worker_request(request) is request


@pytest.mark.asyncio
async def test_stage_pool_submit_update_reuses_existing_binding() -> None:
    """A request admitted to one replica must keep using that replica on updates."""
    stage0_r0 = FakeStageClient(stage_type="llm", final_output=False)
    stage0_r1 = FakeStageClient(stage_type="llm", final_output=False)
    pool = StagePool(
        0,
        [stage0_r0, stage0_r1],
        output_processor=FakeOutputProcessor(),
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )

    req0_state = OrchestratorRequestState(
        request_id="req-0",
        sampling_params_list=[_sampling_params()],
        final_stage_id=0,
    )
    req1_state = OrchestratorRequestState(
        request_id="req-1",
        sampling_params_list=[_sampling_params()],
        final_stage_id=0,
    )

    await pool.submit_initial("req-0", req0_state, SimpleNamespace(request_id="req-0", prompt_token_ids=[1, 2]))
    await pool.submit_update("req-0", req0_state, SimpleNamespace(request_id="req-0", prompt_token_ids=[3]))
    await pool.submit_initial("req-1", req1_state, SimpleNamespace(request_id="req-1", prompt_token_ids=[4, 5]))
    await pool.submit_update("req-1", req1_state, SimpleNamespace(request_id="req-1", prompt_token_ids=[6]))

    assert pool.get_bound_replica_id("req-0") == 0
    assert pool.get_bound_replica_id("req-1") == 1
    assert len(stage0_r0.add_request_calls) == 2
    assert len(stage0_r1.add_request_calls) == 2
    assert stage0_r0.add_request_calls[0][0].request_id == "req-0"
    assert stage0_r0.add_request_calls[1][0].request_id == "req-0"
    assert stage0_r1.add_request_calls[0][0].request_id == "req-1"
    assert stage0_r1.add_request_calls[1][0].request_id == "req-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_type", ["llm", "diffusion"])
async def test_stage_pool_pinned_submit_preserves_route_and_legacy_round_robin(stage_type: str) -> None:
    clients = [FakeStageClient(stage_type=stage_type), FakeStageClient(stage_type=stage_type)]
    pool = StagePool(0, clients, output_processor=FakeOutputProcessor())
    params = OmniDiffusionSamplingParams() if stage_type == "diffusion" else _sampling_params()
    state = OrchestratorRequestState(request_id="pinned", sampling_params_list=[params], final_stage_id=0)
    request = SimpleNamespace(request_id="pinned", prompt_token_ids=[1])

    # Preprocessing and sender endpoint lookup see the same owner as submission.
    assert pool.bind_request_to_replica("pinned", 1) == 1
    assert pool.get_bound_client("pinned") is clients[1]
    assert pool.preselect_replica_id("pinned") == 1
    expected_replica_id = 1 if stage_type == "llm" else None
    assert (
        await pool.submit_initial(
            "pinned", state, request, pinned_replica_id=1, expected_replica_id=expected_replica_id
        )
        == 1
    )
    assert await pool.submit_update("pinned", state, request, pinned_replica_id=1) == 1
    assert not clients[0].add_request_calls
    assert len(clients[1].add_request_calls) == 2

    # Pins neither advance legacy round robin nor survive request cleanup.
    pool.release_binding("pinned")
    assert pool.get_bound_replica_id("pinned") is None
    for index in range(2):
        request_id = f"ordinary-{index}"
        state = OrchestratorRequestState(request_id=request_id, sampling_params_list=[params], final_stage_id=0)
        request = SimpleNamespace(request_id=request_id, prompt_token_ids=[1])
        assert await pool.submit_initial(request_id, state, request) == index
        assert await pool.submit_update(request_id, state, request) == index
    assert pool.select_replica_id("companion", affinity_request_id="ordinary-1") == 1


class _RoutingHub:
    def __init__(self, replicas: list[ReplicaInfo]) -> None:
        self.replicas = replicas

    def get_replicas_for_stage(self, stage_id: int) -> ReplicaList:
        return ReplicaList(
            replicas=[replica for replica in self.replicas if replica.stage_id == stage_id],
            timestamp=0.0,
        )


def _routing_replica(input_addr: str, status: ReplicaStatus = ReplicaStatus.UP, *, stage_id: int = 0) -> ReplicaInfo:
    return ReplicaInfo(
        input_addr=input_addr,
        output_addr=f"{input_addr}-output",
        stage_id=stage_id,
        status=status,
        queue_length=0,
        last_heartbeat=0.0,
        registered_at=0.0,
    )


def _distributed_routing_pool(
    statuses: tuple[ReplicaStatus, ...] = (ReplicaStatus.UP, ReplicaStatus.UP),
) -> tuple[StagePool, list[FakeStageClient], _RoutingHub]:
    clients = [FakeStageClient() for _ in statuses]
    addresses = [f"tcp://replica-{index}" for index in range(len(statuses))]
    for client, address in zip(clients, addresses, strict=True):
        client.client_addresses = {"input_address": address}
    pool = StagePool(0, clients, output_processor=FakeOutputProcessor())
    hub = _RoutingHub([_routing_replica(address, status) for address, status in zip(addresses, statuses, strict=True)])
    pool.attach_hub(hub)
    pool.attach_load_balancer(RoundRobinBalancer())
    return pool, clients, hub


@pytest.mark.asyncio
@pytest.mark.parametrize("requested_replica_id", [0, 1])
async def test_stage_pool_requested_replica_selects_exact_live_replica(requested_replica_id: int) -> None:
    pool, clients, _ = _distributed_routing_pool()
    request_id = f"requested-{requested_replica_id}"
    state = OrchestratorRequestState(
        request_id=request_id,
        sampling_params_list=[_sampling_params()],
        final_stage_id=0,
    )
    request = FakePromptRequest(request_id=request_id, prompt_token_ids=[1])

    assert pool.reserve_requested_replica(request_id, requested_replica_id) == requested_replica_id
    assert pool.preselect_replica_id(request_id) == requested_replica_id
    assert pool.get_bound_replica_id(request_id) is None
    assert (
        await pool.submit_initial(
            request_id,
            state,
            request,
            requested_replica_id=requested_replica_id,
        )
        == requested_replica_id
    )
    assert len(clients[requested_replica_id].add_request_calls) == 1
    assert not clients[1 - requested_replica_id].add_request_calls


@pytest.mark.parametrize("requested_replica_id", [-1, 99])
def test_stage_pool_requested_replica_rejects_unknown_id(requested_replica_id: int, caplog) -> None:
    pool, clients, _ = _distributed_routing_pool()

    with caplog.at_level(logging.DEBUG, logger="vllm_omni.engine.stage_pool"):
        with pytest.raises(
            OmniClientError,
            match=rf"replica_id {requested_replica_id} does not exist or is not available",
        ):
            pool.bind_requested_replica("requested", requested_replica_id)

    assert pool.get_bound_replica_id("requested") is None
    assert all(not client.add_request_calls for client in clients)
    assert "out of range" in caplog.text


def test_stage_pool_requested_replica_rejects_down_replica_without_fallback(caplog) -> None:
    pool, clients, _ = _distributed_routing_pool((ReplicaStatus.UP, ReplicaStatus.DOWN))

    with caplog.at_level(logging.DEBUG, logger="vllm_omni.engine.stage_pool"):
        with pytest.raises(OmniClientError, match="replica_id 1 does not exist or is not available"):
            pool.bind_requested_replica("requested", 1)

    assert pool.get_bound_replica_id("requested") is None
    assert all(not client.add_request_calls for client in clients)
    assert "not UP and serviceable" in caplog.text


def test_stage_pool_requested_replica_rejects_locally_unavailable_replica() -> None:
    pool, clients, _ = _distributed_routing_pool()
    pool.mark_replica_unavailable(1)

    with pytest.raises(OmniClientError, match="replica_id 1 does not exist or is not available"):
        pool.bind_requested_replica("requested", 1)

    assert pool.get_bound_replica_id("requested") is None
    assert all(not client.add_request_calls for client in clients)


@pytest.mark.parametrize(
    ("state", "replica_id", "expected_available"),
    [
        ("available", 0, True),
        ("out-of-range-low", -1, False),
        ("out-of-range-high", 2, False),
        ("detached", 1, False),
        ("marked-unavailable", 1, False),
    ],
)
def test_local_explicit_validation_matches_automatic_availability(
    state: str,
    replica_id: int,
    expected_available: bool,
) -> None:
    pool = StagePool(0, [FakeStageClient(), FakeStageClient()])
    if state == "detached":
        pool.clients[replica_id] = None
    elif state == "marked-unavailable":
        pool.mark_replica_unavailable(replica_id)

    automatic_available = pool.is_replica_available(replica_id)
    assert automatic_available is expected_available
    if automatic_available:
        pool._validate_requested_replica(replica_id)
    else:
        with pytest.raises(OmniClientError):
            pool._validate_requested_replica(replica_id)


def test_bind_requested_replica_validates_once(mocker: MockerFixture) -> None:
    pool, _, _ = _distributed_routing_pool()
    validate = mocker.spy(pool, "_validate_requested_replica")

    assert pool.bind_requested_replica("requested", 1) == 1

    validate.assert_called_once_with(1)


@pytest.mark.asyncio
async def test_stage_pool_automatic_routing_still_skips_down_replica() -> None:
    pool, _, _ = _distributed_routing_pool((ReplicaStatus.DOWN, ReplicaStatus.UP))

    assert await pool._pick_or_select("automatic") == 1


@pytest.mark.asyncio
async def test_stage_pool_requested_replica_down_race_does_not_fallback() -> None:
    pool, clients, hub = _distributed_routing_pool()
    assert pool.reserve_requested_replica("requested", 1) == 1

    # A pre-admission reservation is not a running affinity, so membership
    # removal must not emit a generic "replica disappeared" 500 for it.
    assert pool.invalidate_addr("tcp://replica-1") == []
    hub.replicas[1].status = ReplicaStatus.DOWN
    state = OrchestratorRequestState(
        request_id="requested",
        sampling_params_list=[_sampling_params()],
        final_stage_id=0,
    )

    with pytest.raises(OmniClientError, match="replica_id 1 does not exist or is not available"):
        await pool.submit_initial(
            "requested",
            state,
            FakePromptRequest(request_id="requested", prompt_token_ids=[1]),
            requested_replica_id=1,
        )

    assert pool.get_bound_replica_id("requested") is None
    assert all(not client.add_request_calls for client in clients)


def test_stage_pool_pinned_binding_accepts_a_replica_the_hub_reports_up() -> None:
    pool, clients, _ = _distributed_routing_pool()

    assert pool.bind_request_to_replica("pinned", 1) == 1
    assert pool.get_bound_replica_id("pinned") == 1
    assert all(not client.add_request_calls for client in clients)


def test_stage_pool_pinned_binding_rejects_a_replica_the_hub_reports_down() -> None:
    pool, _, _ = _distributed_routing_pool((ReplicaStatus.UP, ReplicaStatus.DOWN))

    with pytest.raises(StageUnavailableError, match="pinned replica 1 is unavailable"):
        pool.bind_request_to_replica("pinned", 1)

    assert pool.get_bound_replica_id("pinned") is None


@pytest.mark.asyncio
async def test_distributed_pin_down_after_binding_does_not_fallback() -> None:
    pool, clients, hub = _distributed_routing_pool()
    assert pool.bind_request_to_replica("pinned", 1) == 1
    hub.replicas[1].status = ReplicaStatus.DOWN
    pool.invalidate_addr("tcp://replica-1")

    with pytest.raises(OmniClientError, match="replica_id 1 does not exist or is not available"):
        pool.preselect_replica_id("pinned")

    state = OrchestratorRequestState(request_id="pinned", sampling_params_list=[_sampling_params()], final_stage_id=0)
    request = FakePromptRequest(request_id="pinned", prompt_token_ids=[1])
    with pytest.raises(StageUnavailableError, match="pinned replica 1 is unavailable"):
        await pool.submit_initial("pinned", state, request, pinned_replica_id=1)

    assert all(not client.add_request_calls for client in clients)


def test_invalidate_addr_returns_pinned_requests_too() -> None:
    pool, _, _ = _distributed_routing_pool()
    assert pool.bind_request_to_replica("pinned", 1) == 1

    # Pins share the distributed affinity ledger with explicit routes.
    assert pool.invalidate_addr("tcp://replica-1") == ["pinned"]

    assert pool.get_bound_replica_id("pinned") is None
    pool.release_binding("pinned")
    assert pool.get_bound_replica_id("pinned") is None


@pytest.mark.asyncio
async def test_stage_pool_pinned_submit_in_distributed_mode_uses_that_replica() -> None:
    pool, clients, _ = _distributed_routing_pool()
    state = OrchestratorRequestState(request_id="pinned", sampling_params_list=[_sampling_params()], final_stage_id=0)
    request = FakePromptRequest(request_id="pinned", prompt_token_ids=[1])

    assert await pool.submit_initial("pinned", state, request, pinned_replica_id=1) == 1
    assert len(clients[1].add_request_calls) == 1
    assert not clients[0].add_request_calls


@pytest.mark.asyncio
async def test_explicit_run_request_detached_before_admission_returns_client_error(tmp_path) -> None:
    pool, clients, hub = _distributed_routing_pool()
    request_id = "requested"
    artifact_dir = tmp_path / "request-artifacts"
    artifact_dir.mkdir()

    hub.replicas[1].status = ReplicaStatus.DOWN
    pool.remove_client("tcp://replica-1")
    output_queue: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[stage_metadata_for_client(0, pool.stage_client)],
    )
    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id=request_id,
            prompt=FakePromptRequest(request_id=request_id, prompt_token_ids=[1]),
            original_prompt={},
            output_prompt_text=None,
            sampling_params_list=[_sampling_params()],
            final_stage_id=0,
            yield_stage_id=0,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
            request_artifact_dirs=[str(artifact_dir)],
            requested_replica_id=1,
        )
    )

    error = output_queue.get_nowait()
    assert isinstance(error, ErrorMessage)
    assert error.status_code == 400
    assert error.fatal is False
    assert error.error == "stage 0 replica_id 1 does not exist or is not available"
    assert pool._requested_replica_ids == {}
    assert all(not client.add_request_calls for client in clients)
    assert not artifact_dir.exists()


@pytest.mark.asyncio
async def test_explicit_run_rejected_before_admission_releases_reservation(tmp_path) -> None:
    pool, clients, _ = _distributed_routing_pool()
    request_id = "requested"
    artifact_dir = tmp_path / "request-artifacts"
    artifact_dir.mkdir()
    output_queue: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[stage_metadata_for_client(0, pool.stage_client)],
        async_chunk=True,
    )

    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id=request_id,
            prompt=FakePromptRequest(request_id=request_id, prompt_token_ids=[1]),
            original_prompt={},
            output_prompt_text=None,
            sampling_params_list=[_sampling_params()],
            final_stage_id=0,
            yield_stage_id=0,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
            request_artifact_dirs=[str(artifact_dir)],
            requested_replica_id=1,
        )
    )

    error = output_queue.get_nowait()
    assert isinstance(error, ErrorMessage)
    assert error.status_code == 400
    assert error.fatal is False
    assert error.error == "Async chunking is not supported for individual stage processing"
    assert pool._requested_replica_ids == {}
    assert pool.get_bound_replica_id(request_id) is None
    assert all(not client.add_request_calls for client in clients)
    assert not artifact_dir.exists()


@pytest.mark.asyncio
async def test_explicit_entry_stage_replica_down_before_preselection_returns_client_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_id = "requested"
    stage0_pool = StagePool(0, [FakeStageClient()], output_processor=FakeOutputProcessor())
    stage1_clients = [FakeStageClient(final_output=True), FakeStageClient(final_output=True)]
    stage1_pool = StagePool(
        1,
        stage1_clients,
        output_processor=FakeOutputProcessor(),
        stage_vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(multimodal_config=SimpleNamespace(mm_processor_cache_gb=4))
        ),
    )
    output_queue: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[stage0_pool, stage1_pool],
        stage_metadata=[
            stage_metadata_for_client(0, stage0_pool.stage_client),
            stage_metadata_for_client(1, stage1_pool.stage_client),
        ],
    )
    # Input-cache rollback has dedicated coverage; this test isolates the
    # preselection error mapping and reservation cleanup.
    monkeypatch.setattr(orchestrator, "_stage_input_submission", lambda _stage_id: nullcontext())
    reserve_requested_replica = stage1_pool.reserve_requested_replica

    def reserve_then_drop_replica(reserved_request_id: str, replica_id: int) -> int:
        result = reserve_requested_replica(reserved_request_id, replica_id)
        stage1_pool.mark_replica_unavailable(replica_id)
        return result

    monkeypatch.setattr(stage1_pool, "reserve_requested_replica", reserve_then_drop_replica)
    prompt = {"prompt": "describe", "multi_modal_data": {"image": ["frame-0"]}}

    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id=request_id,
            prompt=prompt,
            original_prompt=prompt,
            output_prompt_text=None,
            sampling_params_list=[_sampling_params(), _sampling_params()],
            final_stage_id=1,
            entry_stage_id=1,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
            requested_replica_id=1,
        )
    )

    error = output_queue.get_nowait()
    assert isinstance(error, ErrorMessage)
    assert error.status_code == 400
    assert error.fatal is False
    assert error.error == "stage 1 replica_id 1 does not exist or is not available"
    assert request_id not in orchestrator.request_states
    assert stage1_pool._requested_replica_ids == {}
    assert stage1_pool.get_bound_replica_id(request_id) is None
    assert all(not client.add_request_calls for client in stage1_clients)


@pytest.mark.asyncio
async def test_explicit_replica_cfg_companion_inherits_parent_affinity() -> None:
    pool, clients, _ = _distributed_routing_pool()
    output_queue: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[stage_metadata_for_client(0, pool.stage_client)],
    )

    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id="parent",
            prompt=FakePromptRequest(request_id="parent", prompt_token_ids=[1]),
            original_prompt={"prompt": "parent"},
            output_prompt_text=None,
            sampling_params_list=[_sampling_params()],
            final_stage_id=0,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
            requested_replica_id=1,
        )
    )
    await orchestrator._handle_add_companion(
        AddCompanionRequestMessage(
            companion_id="parent-neg",
            parent_id="parent",
            role="negative",
            prompt=FakePromptRequest(request_id="parent-neg", prompt_token_ids=[9]),
            companion_prompt_text={"prompt": "negative"},
            sampling_params_list=[_sampling_params()],
        )
    )

    assert pool.get_bound_replica_id("parent") == 1
    assert pool.get_bound_replica_id("parent-neg") == 1
    assert not clients[0].add_request_calls
    assert [call[0].request_id for call in clients[1].add_request_calls] == ["parent", "parent-neg"]
    assert output_queue.empty()


def test_stage_pool_requested_replica_supports_sparse_stable_ids() -> None:
    client0 = FakeStageClient()
    client0.client_addresses = {"input_address": "tcp://replica-0"}
    client2 = FakeStageClient()
    client2.client_addresses = {"input_address": "tcp://replica-2"}
    pool = StagePool(0, [client0])
    pool.add_client("tcp://replica-2", client2, replica_id=2)
    pool.attach_hub(
        _RoutingHub(
            [
                _routing_replica("tcp://replica-0"),
                _routing_replica("tcp://replica-2"),
            ]
        )
    )
    pool.attach_load_balancer(RoundRobinBalancer())

    assert pool.clients[1] is None
    assert pool._replica_id_to_addr == {0: "tcp://replica-0", 2: "tcp://replica-2"}
    assert pool.bind_requested_replica("requested", 2) == 2
    assert pool.get_bound_client("requested") is client2


def test_stage_pool_replacing_replica_address_updates_both_maps() -> None:
    pool = StagePool(0, [])
    pool.add_client("tcp://old-replica", FakeStageClient(), replica_id=2)

    replacement = FakeStageClient()
    pool.add_client("tcp://new-replica", replacement, replica_id=2)

    assert pool.clients[2] is replacement
    assert pool._addr_to_replica_id == {"tcp://new-replica": 2}
    assert pool._replica_id_to_addr == {2: "tcp://new-replica"}


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["submit_initial", "submit_update"])
async def test_requested_replica_rejects_conflicting_internal_pin(operation: str) -> None:
    clients = [FakeStageClient(), FakeStageClient()]
    processor = FakeOutputProcessor()
    pool = StagePool(0, clients, output_processor=processor)
    state = OrchestratorRequestState(
        request_id="requested",
        sampling_params_list=[_sampling_params()],
        final_stage_id=0,
    )
    request = FakePromptRequest(request_id="requested", prompt_token_ids=[1])

    with pytest.raises(
        OmniClientError,
        match="requested_replica_id 1 conflicts with pinned_replica_id 0",
    ):
        await getattr(pool, operation)(
            "requested",
            state,
            request,
            requested_replica_id=1,
            pinned_replica_id=0,
        )

    assert pool._requested_replica_ids == {}
    assert pool.get_bound_replica_id("requested") is None
    assert not processor.add_request_calls
    assert all(not client.add_request_calls for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["submit_initial", "submit_update"])
async def test_requested_replica_accepts_matching_internal_pin(operation: str) -> None:
    clients = [FakeStageClient(), FakeStageClient()]
    processor = FakeOutputProcessor()
    pool = StagePool(0, clients, output_processor=processor)
    state = OrchestratorRequestState(
        request_id="requested",
        sampling_params_list=[_sampling_params()],
        final_stage_id=0,
    )
    request = FakePromptRequest(request_id="requested", prompt_token_ids=[1])

    replica_id = await getattr(pool, operation)(
        "requested",
        state,
        request,
        requested_replica_id=1,
        pinned_replica_id=1,
    )

    assert replica_id == 1
    assert pool.get_bound_replica_id("requested") == 1
    assert not clients[0].add_request_calls
    assert len(clients[1].add_request_calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["submit_initial", "submit_update"])
@pytest.mark.parametrize("failure", ["unavailable", "detached", "out_of_range", "negative", "conflict"])
async def test_stage_pool_pinned_submit_never_falls_back(operation: str, failure: str, monkeypatch) -> None:
    clients = [FakeStageClient(), FakeStageClient()]
    processor = FakeOutputProcessor()
    pool = StagePool(0, clients, output_processor=processor)
    state = OrchestratorRequestState(request_id="pinned", sampling_params_list=[_sampling_params()], final_stage_id=0)
    request = SimpleNamespace(request_id="pinned", prompt_token_ids=[1])
    pinned_replica_id = 1
    expected_binding = None
    if failure == "conflict":
        pool.bind_request_to_replica("pinned", 0)
        expected_binding = 0
    elif failure == "out_of_range":
        pinned_replica_id = 2
    elif failure == "negative":
        pinned_replica_id = -1
    else:
        pool.bind_request_to_replica("pinned", 1)
        if failure == "unavailable":
            pool.mark_replica_unavailable(1)
        else:
            pool.clients[1] = None
            expected_binding = 1

    async def fail_selection(*args, **kwargs):
        raise AssertionError("pinned dispatch must not select another replica")

    monkeypatch.setattr(pool, "_pick_or_select", fail_selection)
    with pytest.raises(StageUnavailableError, match="pinned replica"):
        await getattr(pool, operation)("pinned", state, request, pinned_replica_id=pinned_replica_id)

    assert pool.get_bound_replica_id("pinned") == expected_binding
    assert not processor.add_request_calls
    assert all(not client.add_request_calls for client in clients)


@pytest.mark.asyncio
async def test_stage_pool_pinned_submit_rejects_mismatched_cache_replica(monkeypatch) -> None:
    clients = [FakeStageClient(), FakeStageClient()]
    processor = FakeOutputProcessor()
    pool = StagePool(0, clients, output_processor=processor)
    state = OrchestratorRequestState(request_id="pinned", sampling_params_list=[_sampling_params()], final_stage_id=0)
    request = SimpleNamespace(request_id="pinned", prompt_token_ids=[1])

    async def fail_selection(*args, **kwargs):
        raise AssertionError("pinned dispatch must not select another replica")

    monkeypatch.setattr(pool, "_pick_or_select", fail_selection)
    with pytest.raises(StageUnavailableError, match="replica 0 keyed by pinned"):
        await pool.submit_initial("pinned", state, request, pinned_replica_id=1, expected_replica_id=0)

    assert pool.get_bound_replica_id("pinned") is None
    assert not processor.add_request_calls
    assert all(not client.add_request_calls for client in clients)


@pytest.mark.asyncio
async def test_stage_pool_failed_replica_releases_distributed_affinity_and_stops_polling() -> None:
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    stage0.client_addresses = {"input_address": "tcp://replica-0"}
    pool = StagePool(
        0,
        [stage0],
        output_processor=FakeOutputProcessor(),
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )
    pool.bind("distributed-request", "tcp://replica-0")
    pool._request_bindings["legacy-request"] = 0

    affected = pool.mark_replica_unavailable(0)

    assert set(affected) == {"distributed-request", "legacy-request"}
    assert pool.get_bound_replica_id("distributed-request") is None
    assert pool.get_bound_replica_id("legacy-request") is None
    assert await pool.poll_llm_raw_output(0) is None


def test_stage_pool_reattached_replica_becomes_available_again() -> None:
    failed_client = FakeStageClient(stage_type="llm", final_output=False)
    replacement_client = FakeStageClient(stage_type="llm", final_output=False)
    input_addr = "tcp://replica-0"
    failed_client.client_addresses = {"input_address": input_addr}
    pool = StagePool(
        0,
        [failed_client],
        output_processor=FakeOutputProcessor(),
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )
    pool.mark_replica_unavailable(0)
    removed = pool.remove_client(input_addr)

    replica_id = pool.add_client(input_addr, replacement_client)

    assert removed is failed_client
    assert replica_id == 0
    assert len(pool.clients) == 1
    assert pool.clients[0] is replacement_client
    assert pool._addr_to_replica_id == {input_addr: 0}
    assert pool._replica_id_to_addr == {0: input_addr}
    assert pool.available_replica_ids() == [0]


@pytest.mark.asyncio
async def test_stage_pool_submit_update_refreshes_output_processor_state() -> None:
    output_processor = FakeOutputProcessor()

    class AssertingStageClient(FakeStageClient):
        async def add_request_async(self, *args, **kwargs) -> None:
            if len(self.add_request_calls) == 1:
                prompts = [call_kwargs["prompt"] for _, call_kwargs in output_processor.add_request_calls]
                assert prompts == ["seg-1", "seg-2"]
            await super().add_request_async(*args, **kwargs)

    stage0 = AssertingStageClient(stage_type="llm", final_output=False)
    pool = StagePool(
        0,
        [stage0],
        output_processor=output_processor,
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )
    req_state = OrchestratorRequestState(
        request_id="req-0",
        sampling_params_list=[_sampling_params()],
        final_stage_id=0,
    )

    await pool.submit_initial(
        "req-0",
        req_state,
        SimpleNamespace(request_id="req-0", prompt_token_ids=[1, 2]),
        prompt_text="seg-1",
    )
    await pool.submit_update(
        "req-0",
        req_state,
        SimpleNamespace(request_id="req-0", prompt_token_ids=[3], resumable=True),
        prompt_text="seg-2",
    )

    assert len(output_processor.add_request_calls) == 2
    assert output_processor.add_request_calls[1][1]["prompt"] == "seg-2"


@pytest.mark.asyncio
async def test_handle_streaming_update_unknown_request_is_dropped() -> None:
    """A streaming update for an untracked request must not resurrect it.

    Updates always follow the first-chunk add_request through the same
    ordered submission queue, so an unknown id can only mean the request
    already finished or was aborted (e.g. the client disconnected).
    Falling back to add_request created headless sessions that kept
    cycling through the stages (issue #4271).
    """

    class RecordingPool:
        def __init__(self) -> None:
            self.calls: list[tuple[str, Any]] = []

        async def submit_update(self, request_id, req_state, request, *, prompt_text=None) -> int:
            self.calls.append((request_id, prompt_text))
            return 0

    pool = RecordingPool()
    orchestrator = object.__new__(Orchestrator)
    orchestrator.async_chunk = False
    orchestrator.request_states = {}
    orchestrator.stage_pools = [pool]
    add_request_calls: list[str] = []

    async def record_add_request(msg) -> None:
        add_request_calls.append(msg.request_id)

    orchestrator._handle_add_request = record_add_request

    await orchestrator._handle_streaming_update(
        StageSubmissionMessage(
            type="streaming_update",
            request_id="req-unknown",
            prompt=SimpleNamespace(request_id="req-unknown", prompt_token_ids=[1], resumable=True),
            original_prompt={"prompt": "segment-2"},
            output_prompt_text="segment-2",
            sampling_params_list=[_sampling_params()],
            final_stage_id=0,
            preprocess_ms=0.0,
            request_timestamp=time.time(),
            enqueue_ts=time.perf_counter(),
        )
    )

    assert pool.calls == []
    assert add_request_calls == []
    assert "req-unknown" not in orchestrator.request_states


@pytest.mark.asyncio
@pytest.mark.parametrize("native_kv", [False, True])
async def test_add_request_attaches_native_kv_ticket_before_dispatch(mocker, native_kv) -> None:
    sampling = SamplingParams(extra_args={"keep": "sampling"})
    prompt = SimpleNamespace(sampling_params=SamplingParams(extra_args={"keep": "prompt"}))
    source = StagePool(
        0,
        FakeStageClient(),
        stage_vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_role="kv_producer") if native_kv else None
        ),
    )
    target = StagePool(1, FakeStageClient(stage_type="diffusion", final_output=True))
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[source, target],
        stage_metadata=[
            stage_metadata_for_client(0, source.stage_client),
            stage_metadata_for_client(1, target.stage_client),
        ],
    )

    async def check_dispatch(request_id, req_state, request, **kwargs):
        assert req_state.native_kv_transfer_id == ("xfer-req" if native_kv else None)
        for params, preserved in ((sampling, "sampling"), (request.sampling_params, "prompt")):
            assert params.extra_args["keep"] == preserved
            if native_kv:
                assert params.extra_args["kv_transfer_params"] == {
                    "transfer_id": "xfer-req",
                    "do_remote_decode": True,
                    "do_remote_prefill": False,
                }
            else:
                assert "kv_transfer_params" not in params.extra_args
        return 0

    dispatch = mocker.patch.object(source, "submit_initial", side_effect=check_dispatch)
    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id="req",
            prompt=prompt,
            original_prompt={},
            output_prompt_text=None,
            sampling_params_list=[sampling, OmniDiffusionSamplingParams()],
            final_stage_id=1,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
        )
    )
    dispatch.assert_awaited_once()


def test_native_handoff_uses_bound_replica_and_reports_missing_binding(mocker) -> None:
    orchestrator = object.__new__(Orchestrator)
    orchestrator.stage_pools = [mocker.Mock()]
    orchestrator.stage_pools[0].get_bound_client.return_value = None
    req_state = SimpleNamespace(native_kv_transfer_id="xfer-req")
    output = SimpleNamespace(kv_transfer_params={"num_transfer_tokens": 4})

    with pytest.raises(NativeKVHandoffError, match="bound AR replica"):
        orchestrator._diffusion_submit_kwargs("req", 0, SimpleNamespace(engine_input_source=[0]), req_state, output)
    orchestrator.stage_pools[0].get_bound_client.assert_called_once_with("req")
    # The pool default points at replica 0; this request actually used replica 1.
    orchestrator.stage_pools[0].stage_vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(engine_id="ar-0")
    )
    config = SimpleNamespace(engine_id="ar-1", kv_connector_extra_config={"bootstrap_addr": "http://host:8999"})
    orchestrator.stage_pools[0].get_bound_client.return_value = SimpleNamespace(
        vllm_config=SimpleNamespace(kv_transfer_config=config)
    )
    params = orchestrator._diffusion_submit_kwargs(
        "req", 0, SimpleNamespace(engine_input_source=[0]), req_state, output
    )
    assert params["kv_transfer_params"]["remote_engine_id"] == "ar-1"
    assert params["kv_transfer_params"]["remote_bootstrap_addr"] == "http://host:8999"
    assert "remote_engine_id" not in output.kv_transfer_params


@pytest.mark.asyncio
async def test_native_handoff_failure_is_request_scoped(mocker):
    orchestrator = object.__new__(Orchestrator)
    fail = mocker.patch.object(orchestrator, "_fail_request_client_error", new_callable=mocker.AsyncMock)

    def lost_binding():
        raise NativeKVHandoffError("bound AR replica is unavailable")

    assert not await orchestrator._dispatch_or_fail_request(
        lost_binding, req_id="req", stage_id=1, operation="inter-stage forward"
    )
    fail.assert_awaited_once_with(
        "req",
        1,
        "bound AR replica is unavailable",
        status_code=502,
        error_type="NativeKVHandoffError",
        release_owners=True,
    )


async def test_handle_streaming_update_passes_prompt_text_to_stage_pool() -> None:
    class RecordingPool:
        def __init__(self) -> None:
            self.calls: list[tuple[str, Any]] = []

        async def submit_update(self, request_id, req_state, request, *, prompt_text=None) -> int:
            self.calls.append((request_id, prompt_text))
            return 0

    pool = RecordingPool()
    orchestrator = object.__new__(Orchestrator)
    orchestrator.async_chunk = False
    orchestrator.request_states = {
        "req-stream": OrchestratorRequestState(
            request_id="req-stream",
            sampling_params_list=[_sampling_params()],
            final_stage_id=0,
        )
    }
    orchestrator.stage_pools = [pool]

    await orchestrator._handle_streaming_update(
        StageSubmissionMessage(
            type="streaming_update",
            request_id="req-stream",
            prompt=SimpleNamespace(request_id="req-stream", prompt_token_ids=[1], resumable=True),
            original_prompt={"prompt": "segment-2"},
            output_prompt_text="segment-2",
            sampling_params_list=[_sampling_params()],
            final_stage_id=0,
            preprocess_ms=0.0,
            request_timestamp=time.time(),
            enqueue_ts=time.perf_counter(),
        )
    )

    assert pool.calls == [("req-stream", "segment-2")]
    assert orchestrator.request_states["req-stream"].streaming.enabled is True


@pytest.mark.asyncio
async def test_resumable_segment_boundary_builds_stage_metrics(mocker: MockerFixture) -> None:
    built_metrics = SimpleNamespace(pipeline_timings={}, scheduler_queue_wait_ms=None)

    class RecordingPool:
        def __init__(self) -> None:
            self.calls: list[list[Any]] = []

        def build_stage_metrics(self, outputs, **_kwargs):
            self.calls.append(outputs)
            return built_metrics

    pool = RecordingPool()
    orchestrator = object.__new__(Orchestrator)
    req_state = OrchestratorRequestState(
        request_id="req-stream",
        sampling_params_list=[_sampling_params()],
        final_stage_id=0,
    )
    req_state.streaming.enabled = True
    req_state.streaming.segments[0] = StreamingSegmentState(finished=True)
    req_state.stage_submit_ts[0] = time.time()
    orchestrator.request_states = {"req-stream": req_state}
    orchestrator.stage_pools = [pool]
    monitor = mocker.Mock(spec=OrchestratorMonitorBase)
    monitor.snapshot.return_value = {"dispatch_queue_high_water": 4}
    orchestrator._orch_monitor = monitor
    routed: list[Any] = []

    async def record_route(_stage_id, _replica_id, _output, _req_state, stage_metrics):
        routed.append(stage_metrics)

    orchestrator._route_output = record_route
    output = SimpleNamespace(request_id="req-stream", error=None, finished=False)
    orchestrator._record_dispatch_residence(0, [output, output], 2.5)

    await orchestrator._handle_processed_outputs(0, 0, [output])

    assert pool.calls == [[output]]
    assert routed == [built_metrics]
    assert built_metrics.orchestrator_dispatch_wait_ms == pytest.approx(2.5)
    assert built_metrics.orchestrator_dispatch_wait_max_ms == pytest.approx(2.5)
    assert built_metrics.orchestrator_dispatch_batches == 1
    assert built_metrics.orchestrator_snapshot == {"dispatch_queue_high_water": 4}
    monitor.snapshot.assert_called_once_with()
    assert req_state.dispatch_wait_total_ms == {}
    assert req_state.dispatch_wait_max_ms == {}
    assert req_state.dispatch_batches == {}


@pytest.mark.asyncio
async def test_submit_to_stage_stamps_before_submit_initial() -> None:
    """Scheduler wait starts at enqueue; stage_submit_ts must precede submit_initial."""
    seen_at_submit: list[float] = []

    class RecordingPool:
        stage_type = "diffusion"

        async def submit_initial(self, request_id, req_state, request, **_kwargs):
            seen_at_submit.append(req_state.stage_submit_ts.get(1, -1.0))
            return 0

    orchestrator = object.__new__(Orchestrator)
    orchestrator.stage_pools = [None, RecordingPool()]
    orchestrator._transfer_emitter = None
    req_state = OrchestratorRequestState(
        request_id="req-clock",
        sampling_params_list=[None, None],
        final_stage_id=1,
    )
    req_state.yield_stage_id = None

    await orchestrator._submit_to_stage(
        "req-clock",
        req_state,
        [SimpleNamespace()],
        source_stage_id=0,
        source_replica_id=0,
        receiver_stage_id=1,
        already_submitted=False,
        t_submit_start=time.perf_counter(),
    )

    assert seen_at_submit, "submit_initial was not called"
    assert seen_at_submit[0] > 0
    assert req_state.stage_submit_ts[1] == pytest.approx(seen_at_submit[0])


@pytest.mark.asyncio
async def test_submit_to_stage_refreshes_clocks_for_the_next_segment(monkeypatch) -> None:
    """A later segment on the same request id starts its own wall and monotonic clocks."""
    clock = {"wall": 1_000.0, "perf": 10.0}
    monkeypatch.setattr("vllm_omni.engine.orchestrator._time.time", lambda: clock["wall"])
    monkeypatch.setattr("vllm_omni.engine.orchestrator._time.perf_counter", lambda: clock["perf"])

    class RecordingPool:
        stage_type = "llm"

        async def submit_initial(self, request_id, req_state, request, **_kwargs):
            return 0

        async def submit_update(self, request_id, req_state, request, **_kwargs):
            return 0

    orchestrator = object.__new__(Orchestrator)
    orchestrator.stage_pools = [None, RecordingPool()]
    orchestrator._transfer_emitter = None
    req_state = OrchestratorRequestState(
        request_id="req-clock",
        sampling_params_list=[None, None],
        final_stage_id=1,
    )
    req_state.yield_stage_id = None

    await orchestrator._submit_to_stage(
        "req-clock",
        req_state,
        [SimpleNamespace()],
        source_stage_id=0,
        source_replica_id=0,
        receiver_stage_id=1,
        already_submitted=False,
        t_submit_start=time.perf_counter(),
    )
    assert req_state.stage_submit_ts[1] == pytest.approx(1_000.0)
    assert req_state.stage_submit_perf[1] == pytest.approx(10.0)

    clock["wall"] = 6_000.0
    clock["perf"] = 20.0
    await orchestrator._submit_to_stage(
        "req-clock",
        req_state,
        [SimpleNamespace()],
        source_stage_id=0,
        source_replica_id=0,
        receiver_stage_id=1,
        already_submitted=True,
        t_submit_start=time.perf_counter(),
    )
    assert req_state.stage_submit_ts[1] == pytest.approx(6_000.0)
    assert req_state.stage_submit_perf[1] == pytest.approx(20.0)


@pytest.mark.asyncio
async def test_submit_to_stage_excludes_llm_replica_wait(monkeypatch) -> None:
    """Unpinned LLM submit_initial can wait for a replica; that wait is not generation."""
    clock = {"wall": 1_000.0, "perf": 10.0}
    monkeypatch.setattr("vllm_omni.engine.orchestrator._time.time", lambda: clock["wall"])
    monkeypatch.setattr("vllm_omni.engine.orchestrator._time.perf_counter", lambda: clock["perf"])
    seen_at_submit: list[float] = []

    class DelayedLLMPool:
        stage_type = "llm"

        async def submit_initial(self, request_id, req_state, request, **_kwargs):
            seen_at_submit.append(req_state.stage_submit_ts.get(1, -1.0))
            clock["wall"] = 2_000.0
            clock["perf"] = 11.0
            return 0

    orchestrator = object.__new__(Orchestrator)
    orchestrator.stage_pools = [None, DelayedLLMPool()]
    orchestrator._transfer_emitter = None
    req_state = OrchestratorRequestState(
        request_id="req-clock",
        sampling_params_list=[None, None],
        final_stage_id=1,
    )
    req_state.yield_stage_id = None

    await orchestrator._submit_to_stage(
        "req-clock",
        req_state,
        [object()],
        source_stage_id=0,
        source_replica_id=0,
        receiver_stage_id=1,
        already_submitted=False,
        t_submit_start=time.perf_counter(),
    )

    assert seen_at_submit == [-1.0]
    assert req_state.stage_submit_ts[1] == pytest.approx(2_000.0)
    assert req_state.stage_submit_perf[1] == pytest.approx(11.0)


@pytest.mark.asyncio
async def test_disabled_stage_metrics_preserve_completion_routing() -> None:
    built_metrics = StageRequestStats(
        batch_id=1,
        batch_size=1,
        num_tokens_in=0,
        num_tokens_out=0,
        stage_gen_time_ms=0.0,
        rx_transfer_bytes=0,
        rx_decode_time_ms=0.0,
        rx_in_flight_time_ms=0.0,
        stage_stats=StageStats(),
    )

    class RecordingPool:
        def __init__(self) -> None:
            self.calls: list[list[Any]] = []

        def build_stage_metrics(self, outputs, **_kwargs):
            self.calls.append(outputs)
            return built_metrics

    pool = RecordingPool()
    orchestrator = object.__new__(Orchestrator)
    orchestrator.collect_stage_metrics = False
    req_state = OrchestratorRequestState(
        request_id="req-no-metrics",
        sampling_params_list=[_sampling_params()],
        final_stage_id=0,
    )
    req_state.stage_submit_ts[0] = time.time()
    orchestrator.request_states = {"req-no-metrics": req_state}
    orchestrator.stage_pools = [pool]
    routed: list[Any] = []

    async def record_route(_stage_id, _replica_id, _output, _req_state, stage_metrics):
        routed.append(stage_metrics)

    orchestrator._route_output = record_route
    output = OmniRequestOutput(request_id="req-no-metrics", finished=True)

    await orchestrator._handle_processed_outputs(0, 0, [output])

    assert pool.calls == [[output]]
    assert routed == [built_metrics]
    assert built_metrics.pipeline_timings is None


@pytest.mark.asyncio
async def test_disabled_stage_metrics_drain_native_cache_on_completion(mocker) -> None:
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    pool = StagePool(0, [FakeStageClient(stage_type="llm", final_output=True)], output_processor=processor)
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[stage_metadata_for_client(0, pool.stage_client)],
        log_stats=False,
        collect_stage_metrics=False,
    )
    route_output = mocker.patch.object(orchestrator, "_route_output", new_callable=mocker.AsyncMock)
    params = SamplingParams(max_tokens=10, detokenize=False)

    for count in range(1, 6):
        request_id = f"req-no-metrics-{count}"
        processor.add_request(
            EngineCoreRequest(
                request_id=request_id,
                external_req_id=request_id,
                prompt_token_ids=[1],
                mm_features=None,
                sampling_params=params,
                pooling_params=None,
                arrival_time=time.time(),
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
            ),
            prompt=None,
        )
        req_state = OrchestratorRequestState(
            request_id=request_id,
            sampling_params_list=[params],
            final_stage_id=0,
        )
        req_state.stage_submit_ts[0] = time.time()
        orchestrator.request_states[request_id] = req_state
        outputs = processor.process_outputs(
            [
                OmniEngineCoreOutput(
                    request_id=request_id,
                    new_token_ids=[42],
                    num_generation_tokens=count,
                    finish_reason=FinishReason.STOP,
                )
            ]
        ).request_outputs
        assert len(outputs) == 1
        assert outputs[0].finished
        assert processor._native_text_metrics_by_request[request_id]["num_generation_tokens"] == count

        await orchestrator._handle_processed_outputs(0, 0, outputs)

        assert processor._native_text_metrics_by_request == {}
        assert route_output.call_args.args[-1].num_tokens_out == count

    assert route_output.await_count == 5


def test_disabled_stage_metrics_preserve_native_usage_and_finish_reason(mocker) -> None:
    processor = mocker.Mock(spec=MultimodalOutputProcessor)
    processor.pop_native_text_metrics.return_value = {"num_generation_tokens": 191}
    pool = StagePool(0, [FakeStageClient(stage_type="llm", final_output=True)], output_processor=processor)
    pool.collect_stage_metrics = False
    mocker.patch.object(pool, "_collect_audio_metrics", side_effect=AssertionError("audio diagnostics collected"))
    mocker.patch("vllm_omni.engine.stage_pool._time.time", side_effect=[2.0, 3.0])
    output = OmniRequestOutput(
        request_id="req-no-metrics",
        prompt_token_ids=[1, 2],
        outputs=[
            CompletionOutput(
                index=0, text="", token_ids=[3], cumulative_logprob=None, logprobs=None, finish_reason="length"
            )
        ],
    )

    metrics = pool.build_stage_metrics([output], submit_ts=1.0, request_timestamp=1.0, replica_id=0)

    assert metrics.num_tokens_in == 2
    assert metrics.num_tokens_out == 191
    assert metrics.finish_reason == "length"
    assert metrics.stage_gen_time_ms == 1000.0
    assert metrics.batch_id == 1
    assert metrics.batch_size == 1
    assert metrics.stage_stats.total_token == 191
    assert metrics.stage_stats.total_gen_time_ms == 1000.0
    assert metrics.inter_output_latencies_ms is None
    assert metrics.scheduler_queue_wait_ms is None
    processor.pop_native_text_metrics.assert_called_once_with("req-no-metrics")

    next_metrics = pool.build_stage_metrics([output], submit_ts=1.0, request_timestamp=1.0, replica_id=0)

    assert next_metrics.batch_id == 2
    assert next_metrics.stage_gen_time_ms == 2000.0
    assert next_metrics.stage_stats.total_token == 382
    assert next_metrics.stage_stats.total_gen_time_ms == 3000.0
    assert metrics.stage_stats.total_token == 191


def test_stage_metrics_count_prompt_tokens_at_entry_stage(mocker) -> None:
    processor = mocker.Mock(spec=MultimodalOutputProcessor)
    processor.pop_native_text_metrics.return_value = {}
    pool = StagePool(1, [FakeStageClient(stage_type="llm", final_output=True)], output_processor=processor)
    pool.collect_stage_metrics = False
    output = OmniRequestOutput(
        request_id="req-entry-stage",
        prompt_token_ids=[1, 2],
        outputs=[
            CompletionOutput(
                index=0, text="", token_ids=[3, 4], cumulative_logprob=None, logprobs=None, finish_reason="length"
            ),
        ],
    )

    metrics = pool.build_stage_metrics([output], submit_ts=1.0, request_timestamp=1.0, replica_id=0, entry_stage_id=1)

    assert metrics.num_tokens_in == 2
    assert metrics.finish_reason == "length"


def test_attach_finished_stage_metrics_forwards_entry_stage_id(mocker) -> None:
    orchestrator = Orchestrator.__new__(Orchestrator)
    pool = mocker.Mock()
    built = SimpleNamespace(scheduler_queue_wait_ms=None)
    pool.build_stage_metrics.return_value = built
    orchestrator.stage_pools = [None, pool]
    orchestrator.collect_stage_metrics = False
    req_state = SimpleNamespace(
        stage_submit_ts={1: 1.0},
        stage_submit_perf={},
        request_timestamp=1.0,
        sampling_params_list=[None, None],
        entry_stage_id=1,
        pipeline_timings={},
        dispatch_batches={},
    )

    result = orchestrator._attach_finished_stage_metrics(1, 0, object(), req_state)

    assert result is built
    assert pool.build_stage_metrics.call_args.kwargs["entry_stage_id"] == 1


def test_build_stage_metrics_subtracts_scheduler_queue_wait(mocker) -> None:
    processor = mocker.Mock(spec=MultimodalOutputProcessor)
    processor.pop_native_text_metrics.return_value = {}
    pool = StagePool(
        0,
        [FakeStageClient(stage_type="diffusion", final_output=True, final_output_type="image")],
        output_processor=processor,
    )
    pool.collect_stage_metrics = False
    mocker.patch("vllm_omni.engine.stage_pool._time.time", return_value=2.0)
    output = SimpleNamespace(
        request_id="req-wait",
        metrics={"scheduler_queue_wait_ms": 400.0},
        outputs=[],
    )

    metrics = pool.build_stage_metrics([output], submit_ts=1.0, request_timestamp=1.0, replica_id=0)

    assert metrics.stage_gen_time_ms == pytest.approx(600.0)
    assert metrics.scheduler_queue_wait_ms == pytest.approx(400.0)


def test_stage_gen_ignores_backward_wall_clock(mocker) -> None:
    """Queue wait is a perf_counter duration, so a wall-clock step must not make gen negative."""
    processor = mocker.Mock(spec=MultimodalOutputProcessor)
    processor.pop_native_text_metrics.return_value = {}
    pool = StagePool(
        0,
        [FakeStageClient(stage_type="diffusion", final_output=True, final_output_type="image")],
        output_processor=processor,
    )
    pool.collect_stage_metrics = False
    mocker.patch("vllm_omni.engine.stage_pool._time.time", return_value=999.9)
    mocker.patch("vllm_omni.engine.stage_pool._time.perf_counter", return_value=15.02)
    output = SimpleNamespace(
        request_id="req-step",
        metrics={"scheduler_queue_wait_ms": 5_000.0},
        outputs=[],
    )

    metrics = pool.build_stage_metrics(
        [output],
        submit_ts=1_000.0,
        submit_perf=10.0,
        request_timestamp=1_000.0,
        replica_id=0,
    )

    assert metrics.stage_gen_time_ms == pytest.approx(20.0)


def test_stage_pool_does_not_track_output_timestamps_when_metrics_disabled() -> None:
    stage = FakeStageClient(stage_type="llm", final_output=True)
    pool = StagePool(0, [stage])
    pool.collect_stage_metrics = False

    pool.record_output_timestamps(
        [OmniRequestOutput(request_id="req-no-metrics", outputs=[])],
        output_ts=123.0,
    )

    assert pool._output_timestamps_by_request == {}
    assert pool._non_empty_first_output_timestamps_by_request == {}
    assert pool._audio_frames_by_request == {}


def test_stage_pool_tracks_scalar_pooling_output_timestamp() -> None:
    stage = FakeStageClient(stage_type="llm", final_output_type="latent")
    pool = StagePool(2, [stage])
    output = SimpleNamespace(
        request_id="req-pooling",
        outputs=SimpleNamespace(data=SimpleNamespace(shape=(2, 2))),
    )

    pool.record_output_timestamps([output], output_ts=123.0)

    assert pool._output_timestamps_by_request == {"req-pooling": [123.0]}
    assert pool._non_empty_first_output_timestamps_by_request == {"req-pooling": 123.0}


def test_stage_pool_builds_metrics_for_scalar_pooling_output(mocker) -> None:
    processor = mocker.Mock(spec=MultimodalOutputProcessor)
    processor.pop_native_text_metrics.return_value = {}
    stage = FakeStageClient(stage_type="llm", final_output_type="latent")
    pool = StagePool(2, [stage], output_processor=processor)
    pool.collect_stage_metrics = False
    mocker.patch("vllm_omni.engine.stage_pool._time.time", return_value=2.0)
    output = SimpleNamespace(
        request_id="req-pooling",
        outputs=SimpleNamespace(data=SimpleNamespace(shape=(2, 2))),
    )

    metrics = pool.build_stage_metrics(
        [output],
        submit_ts=1.0,
        request_timestamp=1.0,
        replica_id=0,
    )

    assert metrics.finish_reason is None
    assert metrics.num_tokens_out == 0
    processor.pop_native_text_metrics.assert_called_once_with("req-pooling")


def test_orchestrator_rejects_logging_without_stage_metrics() -> None:
    with pytest.raises(ValueError, match="log_stats=True requires collect_stage_metrics=True"):
        Orchestrator(
            request_async_queue=None,
            output_async_queue=None,
            rpc_async_queue=None,
            stage_pools=[],
            stage_metadata=[],
            log_stats=True,
            collect_stage_metrics=False,
        )


def test_stage_pool_metrics_use_resumable_segment_token_count() -> None:
    class SegmentMetricsOutputProcessor(FakeOutputProcessor):
        def pop_native_text_metrics(self, request_id: str) -> dict[str, Any]:
            assert request_id == "req-stream"
            return {"num_generation_tokens": 3}

    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    pool = StagePool(
        0,
        [stage0],
        output_processor=SegmentMetricsOutputProcessor(),
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )
    output = SimpleNamespace(
        request_id="req-stream",
        outputs=[
            SimpleNamespace(
                cumulative_token_ids=list(range(11)),
                finish_reason=FinishReason.LENGTH,
            )
        ],
    )

    metrics = pool.build_stage_metrics(
        [output],
        submit_ts=time.time(),
        request_timestamp=time.time(),
        replica_id=0,
    )

    assert metrics.num_tokens_out == 3
    assert metrics.output_unit_count == 3
    assert metrics.finish_reason == "length"


@pytest.mark.parametrize(
    ("native_record", "expected"),
    [
        pytest.param(
            {"vllm_queued_ms": 2.5, "vllm_prefill_ms": 30.0, "vllm_decode_ms": 0.0, "vllm_num_preemptions": 0},
            {"vllm_queued_ms": 2.5, "vllm_prefill_ms": 30.0, "vllm_decode_ms": 0.0, "vllm_num_preemptions": 0},
            id="observed",
        ),
        pytest.param(
            # An absent key is an unobserved phase and must not become 0.
            {"vllm_decode_ms": 12.0},
            {"vllm_queued_ms": None, "vllm_prefill_ms": None, "vllm_decode_ms": 12.0, "vllm_num_preemptions": None},
            id="partly_unobserved",
        ),
    ],
)
def test_stage_pool_metrics_copy_native_phase_split(native_record, expected) -> None:
    class PhaseMetricsOutputProcessor(FakeOutputProcessor):
        def pop_native_text_metrics(self, request_id: str) -> dict[str, Any]:
            assert request_id == "req-ar"
            return {"num_generation_tokens": 2, **native_record}

    pool = StagePool(0, [FakeStageClient(stage_type="llm")], output_processor=PhaseMetricsOutputProcessor())

    metrics = pool.build_stage_metrics(
        [_build_request_output("req-ar")],
        submit_ts=time.time(),
        request_timestamp=time.time(),
        replica_id=0,
    )

    assert {key: getattr(metrics, key) for key in expected} == expected


def test_stage_pool_metrics_skip_native_phase_split_when_metrics_disabled() -> None:
    popped: list[str] = []

    class PhaseMetricsOutputProcessor(FakeOutputProcessor):
        def pop_native_text_metrics(self, request_id: str) -> dict[str, Any]:
            popped.append(request_id)
            return {
                "num_generation_tokens": 2,
                "vllm_queued_ms": 2.5,
                "vllm_prefill_ms": 30.0,
                "vllm_decode_ms": 12.0,
                "vllm_num_preemptions": 1,
            }

    pool = StagePool(0, [FakeStageClient(stage_type="llm")], output_processor=PhaseMetricsOutputProcessor())
    pool.collect_stage_metrics = False

    metrics = pool.build_stage_metrics(
        [_build_request_output("req-ar")],
        submit_ts=time.time(),
        request_timestamp=time.time(),
        replica_id=0,
    )

    # The record is still popped so it does not leak, but the optional split stays unset.
    assert popped == ["req-ar"]
    assert metrics.num_tokens_out == 2
    assert metrics.vllm_queued_ms is None and metrics.vllm_prefill_ms is None
    assert metrics.vllm_decode_ms is None and metrics.vllm_num_preemptions is None


def test_image_ttfo_preserves_request_time_and_tracks_stage_time() -> None:
    stage = FakeStageClient(stage_type="diffusion", final_output=True, final_output_type="image")
    pool = StagePool(
        1,
        [stage],
        output_processor=FakeOutputProcessor(),
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )
    output = SimpleNamespace(request_id="req-image", _custom_output={"image": "non-empty"})
    pool.record_output_timestamps([output], output_ts=132.0)

    metrics = pool.build_stage_metrics(
        [output],
        submit_ts=130.0,
        request_timestamp=120.0,
        replica_id=0,
    )

    assert metrics.serving_time_to_first_output_ms == pytest.approx(12000.0)
    assert metrics.image_time_to_first_output_ms == pytest.approx(2000.0)
    # A diffusion stage has no engine-core phase split.
    assert metrics.vllm_queued_ms is None and metrics.vllm_prefill_ms is None
    assert metrics.vllm_decode_ms is None and metrics.vllm_num_preemptions is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("abort_fails", [False, True])
@pytest.mark.parametrize("pinned_replica_id", [None, 0])
async def test_stage_pool_submit_initial_rolls_back_output_processor_when_client_submit_fails(
    cancelled: bool, abort_fails: bool, pinned_replica_id: int | None
) -> None:
    submission_error = asyncio.CancelledError() if cancelled else RuntimeError("submit failed")
    abort_attempts: list[list[str]] = []

    class FailingStageClient(FakeStageClient):
        async def add_request_async(self, *args, **kwargs) -> None:
            await super().add_request_async(*args, **kwargs)
            raise submission_error

        async def abort_requests_async(self, request_ids: list[str]) -> None:
            assert pool.get_bound_replica_id("req-0") == 0
            abort_attempts.append(request_ids)
            if abort_fails:
                raise RuntimeError("abort failed")
            await super().abort_requests_async(request_ids)

    class TrackingOutputProcessor(FakeOutputProcessor):
        def __init__(self) -> None:
            super().__init__()
            self.added_request_ids: list[str] = []
            self.removed_request_ids: list[str] = []

        def add_request(self, request, *_args, **_kwargs) -> None:
            self.added_request_ids.append(request.request_id)

        def remove_request(self, request_id: str) -> None:
            self.removed_request_ids.append(request_id)

    client = FailingStageClient(stage_type="llm", final_output=False)
    output_processor = TrackingOutputProcessor()
    pool = StagePool(
        0,
        [client],
        output_processor=output_processor,
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )
    req_state = OrchestratorRequestState(
        request_id="req-0",
        sampling_params_list=[_sampling_params()],
        final_stage_id=0,
    )

    with pytest.raises(type(submission_error)) as raised:
        await pool.submit_initial(
            "req-0",
            req_state,
            SimpleNamespace(request_id="req-0", prompt_token_ids=[1, 2]),
            pinned_replica_id=pinned_replica_id,
        )

    assert raised.value is submission_error
    assert abort_attempts == [["req-0"]]
    assert output_processor.added_request_ids == ["req-0"]
    if abort_fails:
        assert output_processor.removed_request_ids == []
        assert pool.get_bound_replica_id("req-0") == 0
        abort_fails = False
        await pool.abort_requests(["req-0"])
        assert client.abort_calls == [["req-0"]]
        return
    assert client.abort_calls == [["req-0"]]
    assert output_processor.removed_request_ids == ["req-0"]
    assert pool.get_bound_replica_id("req-0") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_submission", [False, True])
async def test_stage_pool_preserves_submission_error_when_abort_is_cancelled(mocker, cancel_submission) -> None:
    submitted, aborting = asyncio.Event(), asyncio.Event()
    submission_errors: list[BaseException] = []
    retry_abort = False

    class InterruptedClient(FakeStageClient):
        async def add_request_async(self, *args, **kwargs) -> None:
            await super().add_request_async(*args, **kwargs)
            submitted.set()
            try:
                if cancel_submission:
                    await asyncio.Event().wait()
                raise RuntimeError("original submission failure")
            except (RuntimeError, asyncio.CancelledError) as error:
                submission_errors.append(error)
                raise

        async def abort_requests_async(self, request_ids: list[str]) -> None:
            assert pool.get_bound_replica_id("req-0") == 0
            if not retry_abort:
                aborting.set()
                await asyncio.Event().wait()
            await super().abort_requests_async(request_ids)

    client = InterruptedClient()
    pool = _build_stage_pools([[client]])[0]
    state = OrchestratorRequestState(request_id="req-0", sampling_params_list=[_sampling_params()], final_stage_id=0)
    warning = mocker.spy(logging.getLogger("vllm_omni.engine.stage_pool"), "warning")
    task = asyncio.create_task(pool.submit_initial("req-0", state, FakePromptRequest("req-0", [1, 2])))
    try:
        await asyncio.wait_for(submitted.wait(), timeout=2)
        if cancel_submission:
            task.cancel("original submission cancellation")
        await asyncio.wait_for(aborting.wait(), timeout=2)
        task.cancel("abort cancellation")
        with pytest.raises(type(submission_errors[0])) as raised:
            await task
        assert raised.value is submission_errors[0]
        warning.assert_called_once()
        assert isinstance(warning.call_args.args[-1], asyncio.CancelledError)
        assert pool.get_bound_replica_id("req-0") == 0
        # A cancelled abort leaves no shielded background task; the owner can
        # retry using the retained binding.
        retry_abort = True
        await pool.abort_requests(["req-0"])
        assert client.abort_calls == [["req-0"]]
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("has_survivor", [False, True])
@pytest.mark.parametrize("companion", [False, True])
async def test_submit_and_abort_engine_death_evicts_replica_and_fails_request_once(has_survivor, companion) -> None:
    class DeadClient(FakeStageClient):
        fail_submission = True

        async def add_request_async(self, *args, **kwargs) -> None:
            await super().add_request_async(*args, **kwargs)
            if self.fail_submission:
                raise EngineDeadError("engine died during submission")

        async def abort_requests_async(self, request_ids: list[str]) -> None:
            await super().abort_requests_async(request_ids)
            raise EngineDeadError("engine is still dead during abort")

    dead, survivor = DeadClient(), FakeStageClient()
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    pool = StagePool(
        0,
        [dead, survivor] if has_survivor else [dead],
        output_processor=processor,
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )
    counter = FakeRunningCounter()
    output: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[stage_metadata_for_client(0, pool.stage_client)],
        running_counter=counter,
    )

    params = SamplingParams(max_tokens=4, detokenize=False)

    def prompt(request_id):
        request = _processed_request(f"{request_id}-internal", params)
        request.external_req_id = request_id
        return request

    async def submit(request_id):
        await orchestrator._handle_add_request(
            StageSubmissionMessage(
                type="add_request",
                request_id=request_id,
                prompt=prompt(request_id),
                original_prompt={},
                output_prompt_text=None,
                sampling_params_list=[params],
                final_stage_id=0,
                preprocess_ms=0,
                request_timestamp=0,
                enqueue_ts=0,
            )
        )

    if companion:
        dead.fail_submission = False
        await submit("req-dead")
        dead.fail_submission = True
        await orchestrator._handle_add_companion(
            AddCompanionRequestMessage(
                companion_id="req-cfg",
                parent_id="req-dead",
                role="negative",
                prompt=prompt("req-cfg"),
                companion_prompt_text=None,
                sampling_params_list=[params],
            )
        )
    else:
        await submit("req-dead")
    error = output.get_nowait()
    assert isinstance(error, ErrorMessage) and error.request_id == "req-dead"
    assert error.fatal and output.empty()
    assert pool.live_replica_ids() == ([1] if has_survivor else [])
    assert dead.shutdown_calls == 1
    assert dead.abort_calls == [["req-cfg-internal" if companion else "req-dead-internal"]]
    assert pool.get_bound_replica_id("req-dead") is None
    assert pool.get_bound_replica_id("req-cfg") is None
    assert not orchestrator.request_states and counter.value == 0
    assert not processor.request_states and not processor.external_req_ids
    await submit("req-next")
    if has_survivor:
        assert pool.get_bound_replica_id("req-next") == 1
        assert len(survivor.add_request_calls) == 1
        assert output.empty() and counter.value == 1
        await orchestrator._cleanup_request_ids(["req-next"], abort=True)
        assert not processor.request_states and not processor.external_req_ids
    else:
        error = output.get_nowait()
        assert isinstance(error, ErrorMessage) and error.request_id == "req-next"
        assert output.empty() and counter.value == 0
    assert len(dead.add_request_calls) == (2 if companion else 1)


@pytest.mark.asyncio
async def test_stage_pool_abort_requests_logs_when_binding_is_missing(caplog) -> None:
    stage0 = FakeStageClient(stage_type="llm", final_output=False)
    pool = StagePool(
        0,
        [stage0],
        output_processor=FakeOutputProcessor(),
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )

    target_logger = logging.getLogger("vllm_omni.engine.stage_pool")
    target_logger.addHandler(caplog.handler)
    prev_level = target_logger.level
    target_logger.setLevel(logging.DEBUG)
    try:
        await pool.abort_requests(["missing-req"])
    finally:
        target_logger.removeHandler(caplog.handler)
        target_logger.setLevel(prev_level)

    assert not stage0.abort_calls
    assert "abort: no live binding for req=missing-req in stage-0" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("weight_method", ["reload_weights", "reset_weights"])
@pytest.mark.parametrize(
    ("targets", "codec_stage_id", "ack", "expected"),
    [
        ([2], 2, [True], [(1, "prepare"), (2, "mutate")]),
        ([1], 2, [True], [(1, "prepare"), (1, "mutate")]),
        (None, 2, [True], [(1, "prepare"), (0, "mutate"), (1, "mutate"), (2, "mutate")]),
        ([0], 2, [True], [(0, "mutate")]),
        ([0, 2], 2, {"supported": False, "error": "timeout"}, [(1, "prepare")]),
        ([2], None, None, [(2, "mutate")]),
    ],
)
async def test_weight_change_retires_first_frame_before_mutating_either_stage(
    orchestrator_factory, targets, codec_stage_id, ack, expected, weight_method
) -> None:
    expected_kwargs = {"weights_path": "/next"} if weight_method == "reload_weights" else {}
    calls = []

    class Client(FakeCollectiveRpcStageClient):
        async def collective_rpc_async(self, *, method, timeout=None, args=(), kwargs=None):
            if method == "prepare_first_frame_weight_change":
                assert args == (False,)
                calls.append((self.stage_id, "prepare"))
                return ack
            assert method == weight_method
            assert kwargs == expected_kwargs
            calls.append((self.stage_id, "mutate"))
            return [None]

    clients = [Client() for _ in range(3)]
    for stage_id, client in enumerate(clients):
        client.stage_id = stage_id
    pools = _build_stage_pools([[client] for client in clients])
    pools[1].first_frame_codec_stage_id = codec_stage_id
    fixture = orchestrator_factory([], stage_pools=pools)
    try:
        fixture.request_sync_q.put_nowait(
            CollectiveRPCRequestMessage(
                rpc_id="weights", method=weight_method, args=(), kwargs=expected_kwargs, stage_ids=targets
            )
        )
        msg = await _get_rpc_message(fixture)
        assert calls == expected
        assert msg.stage_ids == (list(range(3)) if targets is None else targets)
        if isinstance(ack, dict):
            assert all(result["supported"] is False and "timeout" in result["error"] for result in msg.results)
    finally:
        await _shutdown_orchestrator(fixture)


@pytest.mark.asyncio
@pytest.mark.parametrize("weight_method", ["reload_weights", "reset_weights"])
@pytest.mark.parametrize("targets", [[1], [2], None])
async def test_shared_talker_rejects_weight_change_from_idle_frontend(targets, mocker, weight_method):
    from vllm_omni.worker.mixins import OmniWorkerMixin

    decoder = SimpleNamespace(release=Mock())
    model = SimpleNamespace(first_frame_decoder=decoder)
    worker = SimpleNamespace(
        parallel_config=SimpleNamespace(_api_process_count=2),
        model_runner=SimpleNamespace(get_model=lambda: model),
    )
    clients = [FakeCollectiveRpcStageClient(rpc_result=[None]) for _ in range(3)]

    def talker_rpc(*, method, args, **kwargs):
        if method == "prepare_first_frame_weight_change":
            return [OmniWorkerMixin.prepare_first_frame_weight_change(worker, *args)]
        return [None]

    talker_calls = mocker.patch.object(clients[1], "collective_rpc_async", side_effect=talker_rpc)

    def frontend():
        pools = _build_stage_pools([[client] for client in clients])
        pools[1].first_frame_codec_stage_id = 2
        return Orchestrator(
            asyncio.Queue(),
            asyncio.Queue(),
            asyncio.Queue(),
            pools,
            async_chunk=True,
            stage_metadata=[
                stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)
            ],
        )

    busy, idle = frontend(), frontend()
    busy.request_states["stream"] = OrchestratorRequestState("stream", final_stage_id=2, upstream_first_audio=True)
    await idle._handle_collective_rpc(
        CollectiveRPCRequestMessage(rpc_id="weights", method=weight_method, stage_ids=targets, args=(), kwargs={})
    )

    result = await idle.rpc_async_queue.get()
    assert result.stage_ids == (list(range(3)) if targets is None else targets)
    assert all(isinstance(r, dict) and r["supported"] is False and "multiple API" in r["error"] for r in result.results)
    talker_calls.assert_awaited_once_with(
        method="prepare_first_frame_weight_change", timeout=None, args=(False,), kwargs={}
    )
    assert not clients[0].collective_rpc_calls and not clients[2].collective_rpc_calls
    assert model.first_frame_decoder is decoder
    decoder.release.assert_not_called()


@pytest.mark.asyncio
async def test_collective_rpc_ignores_invalid_stage_ids(orchestrator_factory, caplog) -> None:
    stage0 = FakeCollectiveRpcStageClient(stage_type="llm", final_output=True, rpc_result={"stage": 0})
    stage1 = FakeCollectiveRpcStageClient(stage_type="llm", final_output=True, rpc_result={"stage": 1})
    stage_pools = _build_stage_pools(
        [[stage0], [stage1]],
        output_processors=[FakeOutputProcessor(), FakeOutputProcessor()],
        stage_vllm_configs=[
            SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
            SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
        ],
    )
    orchestrator_fixture = orchestrator_factory([], stage_pools=stage_pools)

    try:
        target_logger = logging.getLogger("vllm_omni.engine.orchestrator")
        target_logger.addHandler(caplog.handler)
        prev_level = target_logger.level
        target_logger.setLevel(logging.WARNING)
        try:
            orchestrator_fixture.request_sync_q.put_nowait(
                CollectiveRPCRequestMessage(
                    rpc_id="rpc-1",
                    method="list_loras",
                    timeout=None,
                    args=(),
                    kwargs={},
                    stage_ids=[99, 1],
                )
            )

            msg = await _get_rpc_message(orchestrator_fixture)
        finally:
            target_logger.removeHandler(caplog.handler)
            target_logger.setLevel(prev_level)

        assert msg.type == "collective_rpc_result"
        assert msg.rpc_id == "rpc-1"
        assert msg.stage_ids == [1]
        assert msg.results == [{"stage": 1}]
        assert not stage0.collective_rpc_calls
        assert len(stage1.collective_rpc_calls) == 1
        assert "collective_rpc: ignoring invalid stage_id 99" in caplog.text
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_multi_replica_cfg_companion_inherits_parent_affinity(orchestrator_factory) -> None:
    """CFG companions should be routed to the same stage-0 replica as their parent."""
    stage0_r0 = FakeStageClient(stage_type="llm", final_output=False)
    stage0_r1 = FakeStageClient(stage_type="llm", final_output=False)
    default_vllm_cfg = SimpleNamespace(model_config=SimpleNamespace(max_model_len=64))
    stage_pools = _build_stage_pools(
        [[stage0_r0, stage0_r1]],
        output_processors=[FakeOutputProcessor()],
        stage_vllm_configs=[default_vllm_cfg],
    )
    orchestrator_fixture = orchestrator_factory([], stage_pools=stage_pools)

    try:
        # Consume replica-0 first so the parent request binds to replica-1.
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="warmup",
            prompt=SimpleNamespace(request_id="warmup", prompt_token_ids=[0]),
            original_prompt={"prompt": "warmup"},
            sampling_params_list=[_sampling_params()],
            final_stage_id=0,
        )
        await _wait_for(lambda: len(stage0_r0.add_request_calls) == 1)

        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="parent",
            prompt=SimpleNamespace(request_id="parent", prompt_token_ids=[1, 2]),
            original_prompt={"prompt": "parent"},
            sampling_params_list=[_sampling_params()],
            final_stage_id=0,
        )
        await _wait_for(lambda: len(stage0_r1.add_request_calls) == 1)

        orchestrator_fixture.request_sync_q.put_nowait(
            AddCompanionRequestMessage(
                companion_id="parent-neg",
                parent_id="parent",
                role="negative",
                prompt=SimpleNamespace(request_id="parent-neg", prompt_token_ids=[9]),
                companion_prompt_text={"prompt": "negative"},
                sampling_params_list=[_sampling_params()],
            )
        )
        await _wait_for(lambda: len(stage0_r1.add_request_calls) == 2)

        assert stage_pools[0].get_bound_replica_id("parent") == 1
        assert stage_pools[0].get_bound_replica_id("parent-neg") == 1
        assert len(stage0_r0.add_request_calls) == 1
        assert stage0_r1.add_request_calls[0][0].request_id == "parent"
        assert stage0_r1.add_request_calls[1][0].request_id == "parent-neg"
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_orchestrator_records_iteration_stats_without_scheduler_stats(orchestrator_factory) -> None:
    stage0 = FakeStageClient(stage_type="llm", final_output=True)
    processor = IterationStatsOutputProcessor(
        request_outputs=[_build_request_output("req-stats", token_ids=[1], finished=True)]
    )
    orchestrator_fixture = orchestrator_factory([stage0], output_processors=[processor], log_stats=True)
    stat_logger = RecordingStatLogger()
    orchestrator_fixture.orchestrator._stat_logger = stat_logger
    request = SimpleNamespace(request_id="req-stats", prompt_token_ids=[1, 2])

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-stats",
            prompt=request,
            original_prompt={"prompt": "hello"},
            sampling_params_list=[_sampling_params()],
            final_stage_id=0,
        )
        await _wait_for(lambda: len(stage0.add_request_calls) == 1)

        stage0.push_engine_core_outputs(_engine_core_outputs("raw-without-scheduler-stats", 1.0))

        await _wait_for(lambda: len(stat_logger.records) == 1)
        scheduler_stats, iteration_stats, engine_idx = stat_logger.records[0]
        assert scheduler_stats is None
        assert iteration_stats is not None
        assert iteration_stats.num_generation_tokens == 3
        assert engine_idx == 0
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_orchestrator_records_scheduler_stats_without_outputs(orchestrator_factory) -> None:
    stage0 = FakeStageClient(stage_type="llm", final_output=True)
    processor = RecordingOutputProcessor()
    orchestrator_fixture = orchestrator_factory([stage0], output_processors=[processor], log_stats=True)
    stat_logger = RecordingStatLogger()
    orchestrator_fixture.orchestrator._stat_logger = stat_logger
    scheduler_stats = SimpleNamespace(num_running_reqs=0, kv_cache_usage=0.5)

    try:
        stage0.push_engine_core_outputs(
            SimpleNamespace(
                outputs=[],
                timestamp=1.0,
                scheduler_stats=scheduler_stats,
                finished_requests=None,
                weight_version=None,
            )
        )

        await _wait_for(lambda: len(stat_logger.records) == 1)
        recorded_scheduler_stats, iteration_stats, engine_idx = stat_logger.records[0]
        assert recorded_scheduler_stats is scheduler_stats
        assert iteration_stats is None
        assert engine_idx == 0
        assert processor.process_calls[0][0][2] is None
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_orchestrator_rehydrates_mrv2_pooling_payload_before_output_processing(orchestrator_factory) -> None:
    """A dict pooling output shipped as the MR V2 bytes carrier reaches the output processor as a dict."""
    stage0 = FakeStageClient(stage_type="llm", final_output=True)
    processor = RecordingOutputProcessor()
    orchestrator_fixture = orchestrator_factory([stage0], output_processors=[processor])
    codes = torch.tensor([[1, 2, 3]])
    engine_output = OmniEngineCoreOutput(
        request_id="req-mrv2-payload",
        new_token_ids=[],
        pooling_output_payload=serialize_additional_information({"codes.audio": codes}),
    )

    try:
        stage0.push_engine_core_outputs(OmniEngineCoreOutputs(outputs=[engine_output], timestamp=1.0))

        await _wait_for(lambda: len(processor.process_calls) == 1)
        (seen,) = processor.process_calls[0][0][0]
        assert seen.pooling_output_payload is None
        assert set(seen.pooling_output) == {"codes.audio"}
        assert torch.equal(seen.pooling_output["codes.audio"], codes)
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_orchestrator_does_not_build_iteration_stats_for_finished_only_batch(orchestrator_factory) -> None:
    stage0 = FakeStageClient(stage_type="llm", final_output=True)
    processor = RecordingOutputProcessor()
    orchestrator_fixture = orchestrator_factory([stage0], output_processors=[processor], log_stats=True)
    stat_logger = RecordingStatLogger()
    orchestrator_fixture.orchestrator._stat_logger = stat_logger

    try:
        stage0.push_engine_core_outputs(
            SimpleNamespace(
                outputs=[],
                timestamp=1.0,
                scheduler_stats=None,
                finished_requests={"req-finished"},
                weight_version=None,
            )
        )

        await _wait_for(lambda: bool(processor.process_calls))
        assert processor.process_calls[0][0][2] is None
        assert stat_logger.records == []
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_orchestrator_does_not_build_iteration_stats_without_stat_logger(orchestrator_factory) -> None:
    stage0 = FakeStageClient(stage_type="llm", final_output=True)
    processor = RecordingOutputProcessor()
    orchestrator_fixture = orchestrator_factory([stage0], output_processors=[processor], log_stats=True)
    orchestrator_fixture.orchestrator._stat_logger = None

    try:
        stage0.push_engine_core_outputs(_engine_core_outputs("raw-output", 1.0))

        await _wait_for(lambda: bool(processor.process_calls))
        assert processor.process_calls[0][0][2] is None
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
async def test_stage_pool_preserves_none_iteration_stats() -> None:
    client = FakeStageClient(stage_type="llm", final_output=True)
    processor = RecordingOutputProcessor()
    pool = StagePool(
        0,
        [client],
        output_processor=processor,
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )
    raw_outputs = _engine_core_outputs("raw", timestamp=1.0)

    await pool.process_llm_raw_outputs(0, raw_outputs, iteration_stats=None)

    assert processor.process_calls[0][0][2] is None


@pytest.mark.asyncio
async def test_stage_pool_sends_a_stage_payload_only_for_requests_it_still_serves() -> None:
    """Ensure a returned stage payload becomes sender info only while its request is bound to the pool."""
    pool = StagePool(
        0,
        [FakeStageClient(stage_type="llm")],
        output_processor=FakeOutputProcessor(),
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )
    pool.select_replica_id("bound")
    # "released" stands for a request the orchestrator already cleaned up (e.g. aborted).
    raw_outputs = OmniEngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(request_id=request_id, new_token_ids=[], stage_payload=b"payload")
            for request_id in ("bound", "released")
        ]
    )

    await pool.process_llm_raw_outputs(0, raw_outputs)
    assert pool.get_payload_sender_info("bound") == b"payload"
    assert pool.get_payload_sender_info("released") is None


@pytest.mark.asyncio
async def test_stage_pool_process_llm_raw_outputs_mutates_iteration_stats() -> None:
    client = FakeStageClient(stage_type="llm", final_output=True)
    processor = IterationStatsOutputProcessor()
    pool = StagePool(
        0,
        [client],
        output_processor=processor,
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )
    raw_outputs = _engine_core_outputs("raw", timestamp=1.0)
    iteration_stats = IterationStats()

    await pool.process_llm_raw_outputs(0, raw_outputs, iteration_stats=iteration_stats)

    assert iteration_stats.num_generation_tokens == 3


@pytest.mark.asyncio
async def test_stage_pool_watermark_cancellation_waits_before_abort() -> None:
    """Ensure cancellation waits for watermark work before releasing the lock."""
    worker_started = threading.Event()
    release_worker = threading.Event()
    worker_finished = threading.Event()

    def watermark_output(_request_id, samples, _metadata):
        worker_started.set()
        try:
            release_worker.wait()
            return samples
        finally:
            worker_finished.set()

    watermarker = MagicMock()
    watermarker.watermark_output.side_effect = watermark_output
    request_output = _build_request_output("r", finished=False)
    engine_output = OmniEngineCoreOutput(
        request_id="r",
        new_token_ids=[],
        multimodal_output={"model_outputs": torch.zeros(8), "sr": 24_000},
    )
    client = FakeStageClient(stage_type="llm", final_output=True, final_output_type="audio")
    processor = FakeOutputProcessor(request_outputs=[request_output])
    processor.request_states = {"r": object()}
    pool = StagePool(
        0,
        [client],
        output_processor=processor,
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
        watermarkers={"audio": watermarker},
    )
    pool._request_bindings["r"] = 0
    pool._request_watermarking["r"] = True

    processing = asyncio.create_task(
        pool.process_llm_raw_outputs(
            0,
            SimpleNamespace(outputs=[engine_output], timestamp=1.0, scheduler_stats=None),
        )
    )
    await asyncio.wait_for(asyncio.to_thread(worker_started.wait), timeout=5)
    processing.cancel()
    aborting = asyncio.create_task(pool.abort_requests(["r"]))
    await asyncio.sleep(0)

    assert not aborting.done()
    assert not worker_finished.is_set()

    release_worker.set()
    with pytest.raises(asyncio.CancelledError):
        await processing
    assert worker_finished.is_set()
    await aborting
    watermarker.watermark_output.assert_called_once()
    watermarker.discard_request_state.assert_called_once_with("r")


@pytest.mark.asyncio
async def test_abort_retry_does_not_repeat_successful_stage_abort():
    class _Pool:
        def __init__(self, *, fail_once: bool = False) -> None:
            self.bound = {"req-a"}
            self.fail_once = fail_once
            self.physical_abort_calls = 0

        async def abort_requests(self, request_ids: list[str]) -> None:
            active = self.bound.intersection(request_ids)
            if not active:
                return
            self.physical_abort_calls += 1
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("stage abort failed")

        def release_bindings(self, request_ids: list[str]) -> None:
            self.bound.difference_update(request_ids)

    first = _Pool()
    second = _Pool(fail_once=True)
    orchestrator = object.__new__(Orchestrator)
    orchestrator.stage_pools = [first, second]

    with pytest.raises(RuntimeError, match="stage abort failed"):
        await orchestrator._abort_request_ids(["req-a"])

    assert first.bound == set()
    assert first.physical_abort_calls == 1
    assert second.bound == {"req-a"}

    await orchestrator._abort_request_ids(["req-a"])

    assert first.physical_abort_calls == 1
    assert second.physical_abort_calls == 2
    assert second.bound == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_id", [0, 1])
@pytest.mark.parametrize(
    ("reason", "expected_error"),
    [
        ("Timed out waiting for connector input after 5s", "Timed out waiting for connector input after 5s"),
        (None, "Stage request failed"),
        ("", "Stage request failed"),
        (17, "Stage request failed"),
    ],
    ids=["reason", "missing-reason", "empty-reason", "non-string-reason"],
)
async def test_raw_stage_error_reaches_caller_before_normal_terminal_routing(mocker, stage_id, reason, expected_error):
    pools = _build_stage_pools([[FakeStageClient()], [FakeStageClient()]])
    for pool in pools:
        mocker.patch.object(pool, "process_llm_raw_outputs", new_callable=mocker.AsyncMock, return_value=[])
    output_queue: asyncio.Queue[ErrorMessage] = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[],
    )
    orchestrator.stage_pools = pools
    orchestrator.request_states["stuck"] = OrchestratorRequestState(request_id="stuck", final_stage_id=1)
    mocker.patch.object(orchestrator, "_handle_kv_ready_raw_outputs", new_callable=mocker.AsyncMock)
    cleanup = mocker.patch.object(orchestrator, "_cleanup_request_ids", new_callable=mocker.AsyncMock)
    normal_terminal = mocker.patch.object(
        orchestrator, "_apply_raw_terminal_stage_finish", new_callable=mocker.AsyncMock
    )
    raw = EngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(
                request_id="stuck", new_token_ids=[], finish_reason=FinishReason.ERROR, stop_reason=reason
            )
        ]
    )
    terminal_request_ids: set[str] = set()

    await orchestrator._process_llm_stage_outputs(stage_id, 0, raw, terminal_request_ids)

    error = output_queue.get_nowait()
    assert isinstance(error, ErrorMessage)
    assert (error.request_id, error.stage_id, error.error) == ("stuck", stage_id, expected_error)
    assert error.fatal is False
    cleanup.assert_awaited_once_with(["stuck"], abort=True, release_owners=True, trace_error="stage_error")
    normal_terminal.assert_not_awaited()
    assert not terminal_request_ids
    assert output_queue.empty()


@pytest.mark.asyncio
async def test_duplex_session_request_error_finish_is_delivered_as_request_error() -> None:
    """A session-owned request the scheduler finished with FinishReason.ERROR
    (e.g. its prompt could not grow past max_model_len) must reach the
    session's consumer as a request-scoped error, not vanish: its terminal
    outputs are not processed like other requests, and the output processor
    may already have dropped the request state."""
    output_queue: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[],
    )
    duplex_state = OrchestratorRequestState(request_id="duplex-req", session_owned=True)
    plain_state = OrchestratorRequestState(request_id="plain-req")
    reason = "context_length_exceeded: streaming session prompt would grow to 8220 tokens, above max_model_len 8192"

    await orchestrator._report_duplex_session_request_error(
        0,
        0,
        OmniEngineCoreOutput(
            request_id="duplex-req", new_token_ids=[], finish_reason=FinishReason.ERROR, stop_reason=reason
        ),
        duplex_state,
    )
    error = output_queue.get_nowait()
    assert isinstance(error, ErrorMessage)
    assert error.request_id == "duplex-req"
    assert error.stage_id == 0
    assert error.fatal is False
    assert error.error == reason

    # An ordinary segment stop, a segment-finished error and a request that is
    # not session-owned produce nothing.
    await orchestrator._report_duplex_session_request_error(
        0,
        0,
        OmniEngineCoreOutput(request_id="duplex-req", new_token_ids=[], finish_reason=FinishReason.STOP),
        duplex_state,
    )
    await orchestrator._report_duplex_session_request_error(
        0,
        0,
        OmniEngineCoreOutput(
            request_id="duplex-req", new_token_ids=[], finish_reason=FinishReason.ERROR, is_segment_finished=True
        ),
        duplex_state,
    )
    await orchestrator._report_duplex_session_request_error(
        0,
        0,
        OmniEngineCoreOutput(request_id="plain-req", new_token_ids=[], finish_reason=FinishReason.ERROR),
        plain_state,
    )
    assert output_queue.empty()


_PAUSE_MESSAGE = "Generation is paused. Please retry after it resumes."


@pytest.mark.asyncio
@pytest.mark.parametrize(("session_owned", "stage_id"), [(True, 0), (False, 0), (True, 1)])
async def test_input_identity_survives_speaking_unit_decode_but_not_next_segment(mocker, session_owned, stage_id):
    pools = _build_stage_pools([[FakeStageClient()] for _ in range(stage_id + 1)])
    mocker.patch.object(pools[stage_id], "process_llm_raw_outputs", new_callable=mocker.AsyncMock, return_value=[])
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[stage_metadata_for_client(i, pool.stage_client) for i, pool in enumerate(pools)],
    )
    orchestrator.stage_pools = pools
    state = OrchestratorRequestState(request_id="speaking", session_owned=session_owned)
    state.streaming.enabled = True
    orchestrator.request_states[state.request_id] = state
    mocker.patch.object(orchestrator, "_handle_kv_ready_raw_outputs", new_callable=mocker.AsyncMock)
    mocker.patch.object(
        orchestrator, "_apply_raw_terminal_stage_finish", new_callable=mocker.AsyncMock, return_value=False
    )
    key = "meta.duplex_input_item_id_utf8"
    identity = torch.tensor(list(b"committed-input"), dtype=torch.uint8)

    async def deliver(metadata, *, finished=False, pooling=None, generation_tokens=None):
        raw = EngineCoreOutputs(
            outputs=[
                OmniEngineCoreOutput(
                    request_id=state.request_id,
                    new_token_ids=[1],
                    multimodal_output=metadata,
                    pooling_output=pooling,
                    is_segment_finished=finished,
                    num_generation_tokens=generation_tokens,
                )
            ]
        )
        await orchestrator._process_llm_stage_outputs(stage_id, 0, raw, set())
        return state.streaming.segment(stage_id).output_metadata

    prefill = await deliver({key: identity, "latent": torch.ones(16, 8)})
    if not session_owned or stage_id != 0:
        assert prefill == {}
        assert await deliver({"ordinary": 1}, finished=True, generation_tokens=7) == {"ordinary": 1}
        return
    assert set(prefill) == {key}  # Do not retain the model's activation buffer.
    assert (await deliver({}))[key] is identity
    finished = await deliver({}, finished=True, generation_tokens=7)
    assert finished[key] is identity
    assert finished["segment_output_token_count"] == 7
    assert await deliver({}, finished=True, generation_tokens=1) == {"segment_output_token_count": 1}

    # A batched step republishes this decoding row's buffer payload, which
    # may be empty or describe a later append; the unit keeps its identity.
    await deliver({key: identity})
    cleared = torch.empty(0, dtype=torch.uint8)
    later = torch.tensor(list(b"later-input"), dtype=torch.uint8)
    assert (await deliver({key: cleared}))[key] is identity
    assert (await deliver({key: later}, finished=True))[key] is identity
    # The next unit starts a new segment and may clear the identity.
    assert (await deliver({key: cleared}, finished=True))[key] is cleared

    # A placeholder can arrive before the new unit's actual prefill.
    await deliver({key: cleared})
    assert (await deliver(None, pooling={key: later}))[key] is later
    assert (await deliver({key: identity}, finished=True))[key] is later

    # An empty client-side value can also coincide with a valid MRv2 pooling ID.
    assert (await deliver({key: cleared}, pooling={key: later}, finished=True))[key] is later


@pytest.mark.asyncio
async def test_raw_stage_error_prefers_request_error_message(mocker):
    pools = _build_stage_pools([[FakeStageClient()], [FakeStageClient()]])
    for pool in pools:
        mocker.patch.object(pool, "process_llm_raw_outputs", new_callable=mocker.AsyncMock, return_value=[])
    output_queue: asyncio.Queue[ErrorMessage] = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
    )
    orchestrator.stage_pools = pools
    orchestrator.request_states["stuck"] = OrchestratorRequestState(request_id="stuck", final_stage_id=1)
    mocker.patch.object(orchestrator, "_handle_kv_ready_raw_outputs", new_callable=mocker.AsyncMock)
    mocker.patch.object(orchestrator, "_cleanup_request_ids", new_callable=mocker.AsyncMock)
    raw = EngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(
                request_id="stuck",
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                stop_reason=None,
                error=RequestError(code="engine_paused", message=_PAUSE_MESSAGE, retryable=True),
            )
        ]
    )

    await orchestrator._process_llm_stage_outputs(0, 0, raw, set())

    error = output_queue.get_nowait()
    assert error.error == _PAUSE_MESSAGE
    assert error.error_type == "engine_paused"
    assert error.request_id == "stuck"
    assert output_queue.empty()


@pytest.mark.asyncio
async def test_duplex_session_error_is_not_emitted_twice(mocker):
    pools = _build_stage_pools([[FakeStageClient()]])
    pause = OmniRequestOutput.from_error("duplex-req", _PAUSE_MESSAGE, error_type="engine_paused")
    mocker.patch.object(pools[0], "process_llm_raw_outputs", new_callable=mocker.AsyncMock, return_value=[pause])
    output_queue: asyncio.Queue[ErrorMessage] = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
    )
    orchestrator.stage_pools = pools
    orchestrator.request_states["duplex-req"] = OrchestratorRequestState(
        request_id="duplex-req",
        session_owned=True,
    )
    mocker.patch.object(orchestrator, "_handle_kv_ready_raw_outputs", new_callable=mocker.AsyncMock)
    raw = EngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(
                request_id="duplex-req",
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                error=RequestError(code="engine_paused", message=_PAUSE_MESSAGE, retryable=True),
            )
        ]
    )

    processed = await orchestrator._process_llm_stage_outputs(0, 0, raw, set())

    assert processed == []
    error = output_queue.get_nowait()
    assert error.error == _PAUSE_MESSAGE
    assert error.error_type == "engine_paused"
    assert error.request_id == "duplex-req"
    assert output_queue.empty()


@pytest.mark.asyncio
async def test_interaction_wait_does_not_block_playback_or_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=requests,
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[],
    )
    entered = asyncio.Event()
    release = asyncio.Event()
    feedback = asyncio.Event()
    aborted = asyncio.Event()
    second = asyncio.Event()
    calls = []

    async def interaction(msg):
        calls.append(msg.interaction["event_id"])
        entered.set()
        if len(calls) == 1:
            await release.wait()
        else:
            second.set()

    async def playback(msg):
        assert msg.method == "update_streaming_playback"
        feedback.set()

    async def abort(msg):
        aborted.set()

    monkeypatch.setattr(orchestrator, "_handle_interaction", interaction)
    monkeypatch.setattr(orchestrator, "_handle_collective_rpc", playback)
    monkeypatch.setattr(orchestrator, "_handle_abort", abort)
    tasks = [asyncio.create_task(coro) for coro in orchestrator._background_tasks()]
    tasks.append(asyncio.create_task(orchestrator._request_handler()))
    try:
        await requests.put(InteractionMessage(request_id="video", interaction={"event_id": "press", "event": {}}))
        await asyncio.wait_for(entered.wait(), 1)
        await requests.put(InteractionMessage(request_id="video", interaction={"event_id": "release", "event": {}}))
        await requests.put(
            CollectiveRPCRequestMessage(
                rpc_id="feedback", method="update_streaming_playback", args=(), kwargs={}, stage_ids=[0]
            )
        )
        await requests.put(AbortRequestMessage(request_ids=["video"]))
        await asyncio.wait_for(feedback.wait(), 1)
        await asyncio.wait_for(aborted.wait(), 1)
        assert calls == ["press"]
        release.set()
        await asyncio.wait_for(second.wait(), 1)
        assert calls == ["press", "release"]
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_interaction_worker_shutdown_cancels_inflight_rpc(monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[],
    )
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocked(msg):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(orchestrator, "_handle_interaction", blocked)
    task = asyncio.create_task(orchestrator._interaction_worker())
    try:
        await orchestrator._dispatch_message(InteractionMessage(request_id="video", interaction={"event": {}}))
        await asyncio.wait_for(entered.wait(), 1)
        orchestrator._shutdown_event.set()
        await asyncio.wait_for(task, 1)
        assert cancelled.is_set()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_interaction_backlog_is_bounded_without_blocking_dispatch() -> None:
    errors: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=errors,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[],
    )
    for index in range(65):
        await orchestrator._dispatch_message(
            InteractionMessage(request_id="video", interaction={"event_id": str(index), "event": {}})
        )
    error = errors.get_nowait()
    assert error.request_id == "video"
    # Request-scoped, not event-scoped, so the overloaded stream still ends.
    assert error.event_id is None
    assert error.fatal is False
    assert error.error == "Too many pending interactions"

    # fatal=False preserves the engine, not the overflowing video request.
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    consumer = object.__new__(AsyncOmni)
    consumer.request_states = {"video": ClientRequestState("video")}
    with pytest.raises(RuntimeError, match="Too many pending interactions"):
        consumer._handle_output_message(error)


@pytest.mark.asyncio
async def test_stage_pool_preserves_scheduler_stats_only_outputs():
    pool = object.__new__(StagePool)
    stats_outputs = OmniEngineCoreOutputs(scheduler_stats=SimpleNamespace())
    client = SimpleNamespace(get_output_async=AsyncMock(return_value=stats_outputs))

    assert await pool.read_llm_raw_output(client) is stats_outputs

    client.get_output_async.return_value = OmniEngineCoreOutputs()
    assert await pool.read_llm_raw_output(client) is None


@pytest.mark.asyncio
async def test_publish_stage_post_warmup_memory_records_initialized_replica():
    logger = SimpleNamespace(record_stage_post_warmup_memory=Mock())
    pool = SimpleNamespace(
        stage_id=0,
        stage_vllm_config=SimpleNamespace(),
        clients=[SimpleNamespace()],
        live_replica_ids=lambda: [0],
        collective_rpc=AsyncMock(return_value=[None, {"allocated_bytes": 11, "reserved_bytes": 13}]),
    )
    orchestrator = object.__new__(Orchestrator)
    orchestrator._stat_logger = logger
    orchestrator.stage_pools = [pool]
    orchestrator._stage_replica_to_engine_idx = {(0, 0): 4}
    orchestrator._stages_shutdown = False

    await orchestrator.publish_stage_post_warmup_memory()

    pool.collective_rpc.assert_awaited_once_with(
        replica_id=0,
        method="get_stage_post_warmup_memory_stats",
    )
    logger.record_stage_post_warmup_memory.assert_called_once_with(
        StagePostWarmupMemoryStats(allocated_bytes=11, reserved_bytes=13),
        engine_idx=4,
    )


def _parallel_sample_request(n: int) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id="req",
        external_req_id="req",
        prompt_token_ids=[1, 2],
        mm_features=None,
        sampling_params=SamplingParams(n=n, seed=7, max_tokens=4),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [1, 3])
async def test_stage_pool_fans_out_parallel_samples(n: int) -> None:
    client = FakeStageClient()
    processor = FakeOutputProcessor()
    pool = StagePool(0, client, output_processor=processor)
    request = _parallel_sample_request(n)
    state = OrchestratorRequestState(request_id="req", sampling_params_list=[request.sampling_params], final_stage_id=0)

    assert await pool.submit_initial("req", state, request) == 0

    sent = [args[0] for args in client.add_request_calls]
    registered = [kwargs for _args, kwargs in processor.add_request_calls]
    if n == 1:
        assert sent == [request]
        assert registered[0]["parent_req"] is None
        return
    assert [child.request_id for child in sent] == ["0_req", "1_req", "2_req"]
    assert [child.external_req_id for child in sent] == ["req"] * n
    assert [child.sampling_params.n for child in sent] == [1] * n
    assert [child.sampling_params.seed for child in sent] == [7, 8, 9]
    assert [kwargs["request"] for kwargs in registered] == sent
    assert [kwargs["request_index"] for kwargs in registered] == [0, 1, 2]
    parent = registered[0]["parent_req"]
    assert parent.request_id == "req" and all(kwargs["parent_req"] is parent for kwargs in registered)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("per_sample_kv", "expected"),
    [(True, ["req-sample0", "req-sample1", "req-sample2"]), (False, ["req", "req", "req"])],
)
async def test_stage_pool_gives_each_sample_its_own_global_id(per_sample_kv: bool, expected: list[str]) -> None:
    client = FakeStageClient()
    stage_config = SimpleNamespace(model_config=SimpleNamespace(omni_kv_config={"per_sample_kv": per_sample_kv}))
    pool = StagePool(0, client, output_processor=FakeOutputProcessor(), stage_vllm_config=stage_config)
    parent_info = serialize_additional_information({"global_request_id": ["req"], "omni_final_stage_id": 1})
    request = OmniEngineCoreRequest.from_request(_parallel_sample_request(3), additional_information=parent_info)
    state = OrchestratorRequestState(request_id="req", sampling_params_list=[request.sampling_params], final_stage_id=1)

    await pool.submit_initial("req", state, request)

    # The AR runner sends each sample's KV under the sample's global request id.
    sent = [deserialize_additional_information(args[0].additional_information) for args in client.add_request_calls]
    assert [info["global_request_id"] for info in sent] == [[sample_id] for sample_id in expected]
    assert all(info["omni_final_stage_id"] == 1 for info in sent)
    assert deserialize_additional_information(request.additional_information)["global_request_id"] == ["req"]


@pytest.mark.asyncio
async def test_stage_pool_aborts_parent_when_a_sample_fails_to_submit(mocker) -> None:
    class FailingSecondSendClient(FakeStageClient):
        async def add_request_async(self, *args, **kwargs) -> None:
            if self.add_request_calls:
                raise RuntimeError("engine rejected sample")
            await super().add_request_async(*args, **kwargs)

    class RollbackOutputProcessor(FakeOutputProcessor):
        def __init__(self) -> None:
            super().__init__()
            self.removed: list[str] = []

        def remove_request(self, request_id: str) -> None:
            self.removed.append(request_id)

    client = FailingSecondSendClient()
    processor = RollbackOutputProcessor()
    pool = StagePool(0, client, output_processor=processor)
    abort = mocker.patch.object(pool, "abort_requests", new_callable=mocker.AsyncMock)
    request = _parallel_sample_request(3)
    state = OrchestratorRequestState(request_id="req", sampling_params_list=[request.sampling_params], final_stage_id=0)

    with pytest.raises(RuntimeError, match="engine rejected sample"):
        await pool.submit_initial("req", state, request)

    # Every sample was registered before sending, so aborting the parent reaches the one already sent.
    assert [args[0].request_id for args in client.add_request_calls] == ["0_req"]
    abort.assert_awaited_once_with(["req"])
    assert processor.removed == ["0_req", "1_req", "2_req"]
    assert pool.get_bound_replica_id("req") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_miss", [False, True], ids=["engine-error", "mm-cache-miss"])
async def test_failed_parallel_sample_fails_its_parent_once(cache_miss: bool) -> None:
    client = FakeStageClient(final_output=True)
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    pool = StagePool(0, client, output_processor=processor)
    output_queue: asyncio.Queue[Any] = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[stage_metadata_for_client(0, pool.stage_client)],
    )
    request = _parallel_sample_request(2)
    request.sampling_params.detokenize = False
    state = OrchestratorRequestState(request_id="req", sampling_params_list=[request.sampling_params], final_stage_id=0)
    orchestrator.request_states["req"] = state
    await pool.submit_initial("req", state, request)
    raw = EngineCoreOutputs(
        outputs=[
            EngineCoreOutput(request_id="1_req", new_token_ids=[5]),
            EngineCoreOutput(
                request_id="0_req",
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                stop_reason="sample failed",
                mm_cache_miss_hashes=["missing"] if cache_miss else None,
            ),
            EngineCoreOutput(request_id="1_req", new_token_ids=[6], finish_reason=FinishReason.STOP),
        ],
        timestamp=1.0,
    )

    processed = await orchestrator._process_llm_stage_outputs(0, 0, raw, set())

    # One error, addressed to the parent; no completion; the other sample is aborted and all state is gone.
    error = output_queue.get_nowait()
    assert isinstance(error, ErrorMessage) and error.request_id == "req"
    assert error.mm_cache_miss_hashes == (["missing"] if cache_miss else None)
    assert output_queue.empty()
    assert not [output for output in processed if getattr(output, "request_id", None) == "req"]
    assert sorted(request_id for call in client.abort_calls for request_id in call) == ["0_req", "1_req"]
    assert "req" not in orchestrator.request_states
    assert processor.request_states == {}
    assert pool.get_bound_replica_id("req") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("n", "stages", "final_stage_id", "resumable", "accepted"),
    [
        (2, ["llm"], 0, False, True),
        (2, ["llm", "llm"], 0, False, True),
        (1, ["llm", "llm"], 1, False, True),
        (2, ["llm", "llm"], 1, False, False),
        (2, ["llm", "diffusion"], 1, False, False),
        (2, ["llm", "per-sample-kv diffusion"], 1, False, True),
        (2, ["llm", "per-sample-kv llm"], 1, False, False),
        (1, ["llm"], 0, True, True),
        (2, ["llm"], 0, True, False),
    ],
)
async def test_add_request_rejects_parallel_samples_beyond_the_entry_stage(
    mocker, n: int, stages: list[str], final_stage_id: int, resumable: bool, accepted: bool
) -> None:
    # "per-sample-kv <type>": the entry stage sends one KV per sample to that stage.
    pools = [StagePool(index, FakeStageClient(stage_type=kind.split()[-1])) for index, kind in enumerate(stages)]
    if any(kind.startswith("per-sample-kv") for kind in stages):
        pools[0]._stage_vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(omni_kv_config={"per_sample_kv": True})
        )
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
    )
    fail = mocker.patch.object(orchestrator, "_fail_request_client_error", new_callable=mocker.AsyncMock)
    dispatch = mocker.patch.object(pools[0], "submit_initial", new_callable=mocker.AsyncMock, return_value=0)

    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id="req",
            prompt=SimpleNamespace(sampling_params=SamplingParams(n=n), resumable=resumable),
            original_prompt={},
            output_prompt_text=None,
            sampling_params_list=[SamplingParams(n=n), *(SamplingParams() for _ in stages[1:])],
            final_stage_id=final_stage_id,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
        )
    )

    if accepted:
        fail.assert_not_awaited()
        dispatch.assert_awaited_once()
    else:
        dispatch.assert_not_awaited()
        fail.assert_awaited_once()
        assert fail.await_args.args[:2] == ("req", 0)
        expected = "not supported for streaming (resumable) input" if resumable else "n > 1 is supported only"
        assert expected in fail.await_args.args[2]
        assert "req" not in orchestrator.request_states


@pytest.mark.parametrize(("async_chunk", "feeds"), [(False, True), (True, False)])
def test_per_sample_kv_is_not_used_with_async_chunk(async_chunk: bool, feeds: bool) -> None:
    pools = [StagePool(0, FakeStageClient(stage_type="llm")), StagePool(1, FakeStageClient(stage_type="diffusion"))]
    pools[0]._stage_vllm_config = SimpleNamespace(model_config=SimpleNamespace(omni_kv_config={"per_sample_kv": True}))
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
    )
    # Async-chunk prewarm submits the diffusion stage before the sample count is set.
    orchestrator.async_chunk = async_chunk
    assert orchestrator._feeds_per_sample_kv_stage(0, 1) is feeds


@pytest.mark.asyncio
@pytest.mark.parametrize(("n", "accepted"), [(6, True), (7, False)])
async def test_add_request_bounds_per_sample_n_by_max_num_seqs(mocker, n: int, accepted: bool) -> None:
    # The diffusion stage holds every sample's KV prefix at once.
    pools = [StagePool(0, FakeStageClient(stage_type="llm")), StagePool(1, FakeStageClient(stage_type="diffusion"))]
    pools[0]._stage_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(omni_kv_config={"per_sample_kv": True}),
        scheduler_config=SimpleNamespace(max_num_seqs=6),
    )
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
    )
    fail = mocker.patch.object(orchestrator, "_fail_request_client_error", new_callable=mocker.AsyncMock)
    dispatch = mocker.patch.object(pools[0], "submit_initial", new_callable=mocker.AsyncMock, return_value=0)

    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id="req",
            prompt=SimpleNamespace(sampling_params=SamplingParams(n=n), resumable=False),
            original_prompt={},
            output_prompt_text=None,
            sampling_params_list=[SamplingParams(n=n), OmniDiffusionSamplingParams()],
            final_stage_id=1,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
        )
    )

    if accepted:
        fail.assert_not_awaited()
        dispatch.assert_awaited_once()
    else:
        dispatch.assert_not_awaited()
        assert "n=7 exceeds stage 0's max_num_seqs=6" in fail.await_args.args[2]


@pytest.mark.asyncio
async def test_add_request_drops_a_client_per_sample_kv_count(mocker) -> None:
    pools = [StagePool(0, FakeStageClient(stage_type="llm")), StagePool(1, FakeStageClient(stage_type="diffusion"))]
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
    )
    dispatch = mocker.patch.object(pools[0], "submit_initial", new_callable=mocker.AsyncMock, return_value=0)
    request = _parallel_sample_request(1)
    client_params = OmniDiffusionSamplingParams(extra_args={PER_SAMPLE_KV_COUNT_KEY: 4, "user": 1})

    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id="req",
            prompt=request,
            original_prompt={},
            output_prompt_text=None,
            sampling_params_list=[request.sampling_params, client_params],
            final_stage_id=1,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
        )
    )

    dispatch.assert_awaited_once()
    assert orchestrator.request_states["req"].sampling_params_list[1].extra_args == {"user": 1}


@pytest.mark.parametrize(("n", "per_sample_kv", "count"), [(3, True, 3), (1, True, None), (3, False, None)])
def test_diffusion_params_carry_the_sample_count(n: int, per_sample_kv: bool, count: int | None) -> None:
    pools = [StagePool(0, FakeStageClient(stage_type="llm")), StagePool(1, FakeStageClient(stage_type="diffusion"))]
    pools[0]._stage_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(omni_kv_config={"per_sample_kv": per_sample_kv})
    )
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
    )
    params = OmniDiffusionSamplingParams(extra_args={PER_SAMPLE_KV_COUNT_KEY: 9})  # a client-supplied count
    state = OrchestratorRequestState(request_id="req", sampling_params_list=[SamplingParams(n=n), params])

    sent = orchestrator._diffusion_params_for_samples(state, 0, params)

    assert sent.extra_args.get(PER_SAMPLE_KV_COUNT_KEY) == count
    assert params.extra_args == {PER_SAMPLE_KV_COUNT_KEY: 9}  # the request's params are not mutated


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resumable", "capable", "method", "final_stage_id", "async_chunk", "runner", "prefix_cache", "accepted"),
    [
        (True, True, "dflash", 1, False, "orchestrator", False, False),
        (True, True, "dflash", 1, True, "native", False, True),
        (True, True, "dflash", 1, True, "native", True, False),
        (True, True, "dflash", 1, True, "duplex", False, False),
        (True, True, "dflash", 1, True, "async-scheduling", False, False),
        (True, True, "dflash", 1, True, "no-receiver", False, False),
        (True, True, "dflash", 1, True, "undeclared-receiver", False, False),
        (True, True, "dflash", 0, False, "orchestrator", True, True),
        (False, True, "dflash", 1, False, "orchestrator", False, True),
        (True, True, None, 1, False, "orchestrator", False, True),
        (True, True, "mtp", 1, False, "orchestrator", False, True),
        (True, False, "dflash", 1, False, "orchestrator", False, True),
    ],
)
async def test_dflash_resumable_speech_admission(
    mocker,
    tmp_path,
    resumable: bool,
    capable: bool,
    method: str | None,
    final_stage_id: int,
    async_chunk: bool,
    runner: str,
    prefix_cache: bool,
    accepted: bool,
) -> None:
    artifact_dir = tmp_path / "request-artifacts"
    artifact_dir.mkdir()
    pool = StagePool(
        0,
        FakeStageClient(),
        stage_vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                supports_resumable_speech=capable,
                session_mode="duplex" if runner == "duplex" else "turn",
                supports_native_mrv2_data_plane=runner != "orchestrator",
                async_chunk=async_chunk,
            ),
            scheduler_config=SimpleNamespace(async_scheduling=runner == "async-scheduling"),
            cache_config=SimpleNamespace(enable_prefix_caching=prefix_cache),
            speculative_config=SimpleNamespace(method=method) if method else None,
        ),
    )
    downstream_config = SimpleNamespace(
        model_config=SimpleNamespace(
            supports_resumable_speech=capable and runner != "undeclared-receiver",
            supports_native_mrv2_data_plane=runner != "orchestrator",
            async_chunk=async_chunk,
        )
    )
    output_queue: asyncio.Queue = asyncio.Queue()
    pools = [pool, StagePool(1, FakeStageClient(), stage_vllm_config=downstream_config)]
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
        async_chunk=async_chunk,
    )
    mocker.patch.object(orchestrator, "_prewarm_async_chunk_stages", new_callable=mocker.AsyncMock)
    if runner == "no-receiver":
        mocker.patch.object(orchestrator, "_stage_receives_async_chunks", return_value=False)
    dispatch = mocker.patch.object(pool, "submit_initial", new_callable=mocker.AsyncMock, return_value=0)
    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id="req",
            prompt=SimpleNamespace(sampling_params=SamplingParams(), resumable=resumable),
            original_prompt={},
            output_prompt_text=None,
            sampling_params_list=[SamplingParams(), SamplingParams()],
            final_stage_id=final_stage_id,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
            request_artifact_dirs=[str(artifact_dir)],
        )
    )
    if accepted:
        assert output_queue.empty(), output_queue.get_nowait()
        dispatch.assert_awaited_once()
        assert output_queue.empty()
        assert artifact_dir.exists()
        assert orchestrator.request_states["req"].request_artifact_dirs == {str(artifact_dir)}
    else:
        dispatch.assert_not_awaited()
        error = output_queue.get_nowait()
        assert isinstance(error, ErrorMessage)
        assert error.status_code == 400 and error.fatal is False
        assert "streaming (resumable) input is not supported with DFlash" in error.error
        assert "req" not in orchestrator.request_states
        assert pool.get_bound_replica_id("req") is None
        assert not artifact_dir.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("supports_duplex_mrv2", [True, False])
async def test_resumable_admission_requires_native_streaming_receiver(
    mocker, tmp_path, supports_duplex_mrv2: bool
) -> None:
    artifact_dir = tmp_path / "request-artifacts"
    artifact_dir.mkdir()
    entry_pool = StagePool(
        0,
        FakeStageClient(),
        stage_vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="minicpmo"),
                use_v2_model_runner=True,
                supports_native_mrv2_data_plane=True,
                async_chunk=True,
            ),
            speculative_config=None,
        ),
    )
    downstream_pool = StagePool(
        1,
        FakeStageClient(),
        stage_vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="minicpmo"),
                use_v2_model_runner=True,
                supports_native_mrv2_data_plane=True,
                supports_duplex_mrv2=supports_duplex_mrv2,
                async_chunk=True,
            )
        ),
    )
    output_queue: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[entry_pool, downstream_pool],
        stage_metadata=[],
        async_chunk=True,
    )
    mocker.patch.object(orchestrator, "_prewarm_async_chunk_stages", new_callable=mocker.AsyncMock)
    dispatch = mocker.patch.object(entry_pool, "submit_initial", new_callable=mocker.AsyncMock, return_value=0)
    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id="req",
            prompt=SimpleNamespace(sampling_params=SamplingParams(), resumable=True),
            original_prompt={},
            output_prompt_text=None,
            sampling_params_list=[SamplingParams(), SamplingParams()],
            final_stage_id=1,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
            request_artifact_dirs=[str(artifact_dir)],
        )
    )
    if supports_duplex_mrv2:
        dispatch.assert_awaited_once()
        assert artifact_dir.exists()
    else:
        dispatch.assert_not_awaited()
        error = output_queue.get_nowait()
        assert isinstance(error, ErrorMessage)
        assert error.status_code == 400 and error.fatal is False
        assert "supports turn-based requests only" in error.error
        assert not artifact_dir.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(("watermarking", "accepted"), [(None, False), (False, True)])
async def test_add_request_rejects_parallel_samples_on_a_watermarking_stage(
    mocker, tmp_path, watermarking: bool | None, accepted: bool
) -> None:
    artifact_dir = tmp_path / "request-artifacts"
    artifact_dir.mkdir()
    pool = _audio_stage_pool(_audio_stage_client("llm"))
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[stage_metadata_for_client(0, pool.stage_client)],
    )
    fail = mocker.patch.object(orchestrator, "_fail_request_client_error", new_callable=mocker.AsyncMock)
    dispatch = mocker.patch.object(pool, "submit_initial", new_callable=mocker.AsyncMock, return_value=0)
    params = SamplingParams(n=2, watermarking=watermarking)

    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id="req",
            prompt=SimpleNamespace(sampling_params=params),
            original_prompt={},
            output_prompt_text=None,
            sampling_params_list=[params],
            final_stage_id=0,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
            request_artifact_dirs=[str(artifact_dir)],
        )
    )

    if accepted:
        fail.assert_not_awaited()
        dispatch.assert_awaited_once()
        assert artifact_dir.exists()
        assert orchestrator.request_states["req"].request_artifact_dirs == {str(artifact_dir)}
    else:
        dispatch.assert_not_awaited()
        fail.assert_awaited_once_with("req", 0, "n > 1 is not supported with output watermarking on stage 0")
        assert not artifact_dir.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage_n", "watermark_final", "rejected_stage"),
    [
        ([1, 2, 1], False, 1),
        ([1, 1, 2], True, 2),
        ([1, 1, 1], True, None),
    ],
    ids=["middle-stage-n2", "watermarked-final-stage-n2", "n1-everywhere"],
)
async def test_add_request_rejects_parallel_samples_on_a_later_stage_before_submission(
    mocker, tmp_path, stage_n: list[int], watermark_final: bool, rejected_stage: int | None
) -> None:
    artifact_dir = tmp_path / "request-artifacts"
    artifact_dir.mkdir()
    pools = [StagePool(0, FakeStageClient()), StagePool(1, FakeStageClient())]
    pools.append(_audio_stage_pool(_audio_stage_client("llm")) if watermark_final else StagePool(2, FakeStageClient()))
    assert pools[2].will_watermark(SamplingParams(n=2)) is watermark_final
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
    )
    fail = mocker.patch.object(orchestrator, "_fail_request_client_error", new_callable=mocker.AsyncMock)
    submits = [
        mocker.patch.object(pool, "submit_initial", new_callable=mocker.AsyncMock, return_value=0) for pool in pools
    ]

    await orchestrator._handle_add_request(
        StageSubmissionMessage(
            type="add_request",
            request_id="req",
            prompt=SimpleNamespace(sampling_params=SamplingParams()),
            original_prompt={},
            output_prompt_text=None,
            sampling_params_list=[SamplingParams(n=n) for n in stage_n],
            final_stage_id=2,
            preprocess_ms=0,
            request_timestamp=0,
            enqueue_ts=0,
            request_artifact_dirs=[str(artifact_dir)],
        )
    )

    if rejected_stage is None:
        fail.assert_not_awaited()
        submits[0].assert_awaited_once()
        assert artifact_dir.exists()
        assert orchestrator.request_states["req"].request_artifact_dirs == {str(artifact_dir)}
    else:
        fail.assert_awaited_once_with(
            "req", 0, f"n > 1 is supported only on the entry stage 0; stage {rejected_stage} has n=2"
        )
        for submit in submits:
            submit.assert_not_awaited()
        assert "req" not in orchestrator.request_states
        assert not artifact_dir.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("shared", [False, True])
async def test_complete_requests_are_serial_only_with_shared_weights(orchestrator_factory, mocker, shared):
    """A second AR request waits for DiT1 only when the shared group is enabled."""
    ar = FakeStageClient()
    dit = FakeStageClient(
        stage_type="diffusion", final_output=True, final_output_type="image", next_inputs=[{"prompt": "draw a cat"}]
    )
    processor = FakeOutputProcessor()
    group = mocker.Mock(spec=SharingRuntime, state="READY")
    group.monitor = AsyncMock(side_effect=lambda stop: stop.wait())

    # An async callback must await the stop event, not return its coroutine.
    async def monitor(stop):
        await stop.wait()

    group.monitor = AsyncMock(side_effect=monitor)
    group.close = AsyncMock()
    group.drain_requests = AsyncMock()
    harness = orchestrator_factory(
        [ar, dit], output_processors=[processor, FakeOutputProcessor()], weight_sharing=group if shared else None
    )
    try:
        for rid in ("one", "two"):
            await _enqueue_add_request(
                harness,
                request_id=rid,
                prompt=_processed_request(rid, _sampling_params()),
                original_prompt={"prompt": "cat"},
                sampling_params_list=[_sampling_params(), OmniDiffusionSamplingParams()],
                final_stage_id=1,
            )
        await _wait_for(lambda: len(ar.add_request_calls) >= 1)
        if shared:
            await _wait_for(lambda: "two" in harness.orchestrator._shared_requests.pending)
            assert len(ar.add_request_calls) == 1
        else:
            await _wait_for(lambda: len(ar.add_request_calls) == 2)
            assert harness.orchestrator._shared_requests is None

        processor.request_outputs = [_build_request_output("one", token_ids=[4], finished=True)]
        ar.push_engine_core_outputs(_engine_core_outputs("one", 1.0))
        await _wait_for(lambda: len(dit.add_request_calls) == 1)
        assert len(ar.add_request_calls) == (1 if shared else 2)
        dit.push_diffusion_output(OmniRequestOutput(request_id="one", finished=True, images=["image-one"]))
        await _wait_for(lambda: len(ar.add_request_calls) == 2)
        processor.request_outputs = [_build_request_output("two", token_ids=[5], finished=True)]
        ar.push_engine_core_outputs(_engine_core_outputs("two", 2.0))
        await _wait_for(lambda: len(dit.add_request_calls) == 2)
        dit.push_diffusion_output(OmniRequestOutput(request_id="two", finished=True, images=["image-two"]))
        await _wait_for(lambda: not harness.orchestrator.request_states)
        group.drain_requests.assert_not_called()
    finally:
        await _shutdown_orchestrator(harness)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_stage", [0, 1])
async def test_shared_cancel_drains_active_work_and_removes_queued_request(orchestrator_factory, mocker, cancel_stage):
    ar = FakeStageClient()
    dit = FakeStageClient(stage_type="diffusion", final_output=True, final_output_type="image")
    processor = FakeOutputProcessor()
    group = mocker.Mock(spec=SharingRuntime, state="READY")

    async def monitor(stop):
        await stop.wait()

    drain_entered, drain_done = threading.Event(), threading.Event()

    async def drain():
        drain_entered.set()
        assert await asyncio.to_thread(drain_done.wait, 5)

    group.monitor = AsyncMock(side_effect=monitor)
    group.close = AsyncMock()
    group.drain_requests = AsyncMock(side_effect=drain)
    harness = orchestrator_factory(
        [ar, dit], output_processors=[processor, FakeOutputProcessor()], weight_sharing=group
    )
    try:
        for rid in ("one", "two", "three"):
            await _enqueue_add_request(
                harness,
                request_id=rid,
                prompt=_processed_request(rid, _sampling_params()),
                original_prompt={"prompt": "cat"},
                sampling_params_list=[_sampling_params(), OmniDiffusionSamplingParams()],
                final_stage_id=1,
            )
        await _wait_for(
            lambda: len(ar.add_request_calls) == 1 and len(harness.orchestrator._shared_requests.pending) == 2
        )
        await _enqueue_abort_request(harness, ["two"])
        await _wait_for(lambda: "two" not in harness.orchestrator._shared_requests.pending)
        assert len(ar.add_request_calls) == 1
        group.drain_requests.assert_not_called()
        if cancel_stage == 1:
            processor.request_outputs = [_build_request_output("one", token_ids=[4], finished=True)]
            ar.push_engine_core_outputs(_engine_core_outputs("one", 1.0))
            await _wait_for(lambda: len(dit.add_request_calls) == 1)
        await _enqueue_abort_request(harness, ["one"])
        await _wait_for(drain_entered.is_set)
        assert len(ar.add_request_calls) == 1
        drain_done.set()
        await _wait_for(lambda: len(ar.add_request_calls) == 2)
        assert ar.add_request_calls[-1][0].request_id == "three"
        assert all(call[0].request_id != "two" for call in ar.add_request_calls)
    finally:
        drain_done.set()
        await _shutdown_orchestrator(harness)


@pytest.mark.asyncio
@pytest.mark.parametrize("shared", [False, True])
async def test_shared_kv_ready_waits_for_ar_terminal_output(mocker, shared):
    orch = object.__new__(Orchestrator)
    orch.async_chunk = False
    orch.weight_sharing = mocker.Mock(spec=SharingRuntime) if shared else None
    orch.request_states = {
        "one": OrchestratorRequestState(request_id="one", prompt="cat", sampling_params_list=[], final_stage_id=1)
    }
    orch._cfg_tracker = mocker.Mock()
    orch._cfg_tracker.is_companion.return_value = False
    orch._cfg_tracker.has_companions.return_value = False
    forward = mocker.patch.object(orch, "_forward_to_next_stage", new_callable=AsyncMock)
    raw = OmniEngineCoreOutput(request_id="one", new_token_ids=[], kv_transfer_params={"kv_ready": True})
    await orch._handle_kv_ready_raw_outputs(0, OmniEngineCoreOutputs(outputs=[raw]))
    assert forward.await_count == (0 if shared else 1)
    raw.finish_reason = FinishReason.STOP
    await orch._handle_kv_ready_raw_outputs(0, OmniEngineCoreOutputs(outputs=[raw]))
    assert forward.await_count == (1 if shared else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("prewarmed", [True, False])
async def test_empty_next_input_aborts_only_prewarmed_downstream(prewarmed: bool) -> None:
    """A non-judged pipeline whose bridge yields no input ends the request with an empty output.

    Stages that async-chunk prewarm already submitted can never receive input
    now, so they are aborted; without a prewarm nothing is aborted (unchanged).
    """
    clients = [FakeStageClient(final_output=index == 4) for index in range(5)]
    pools = _build_stage_pools(
        [[client] for client in clients],
        output_processors=[FakeOutputProcessor() for _ in clients],
        stage_vllm_configs=[SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)) for _ in clients],
    )
    output_queue: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
    )
    req_state = OrchestratorRequestState(
        request_id="req-empty-bridge",
        sampling_params_list=[_sampling_params() for _ in clients],
        final_stage_id=4,
    )
    submitted = [0, 1, 4] if prewarmed else [0, 1]
    for stage_id in submitted:
        # Bind the request where it actually ran (and where async-chunk prewarmed it).
        await pools[stage_id].submit_initial(
            "req-empty-bridge", req_state, SimpleNamespace(request_id="req-empty-bridge", prompt_token_ids=[1])
        )
        req_state.stage_submit_ts[stage_id] = float(stage_id)
    orchestrator.request_states["req-empty-bridge"] = req_state
    stage_output = SimpleNamespace(request_id="req-empty-bridge", finished=True, outputs=[])

    await orchestrator._forward_to_next_stage("req-empty-bridge", 1, stage_output, req_state)

    message = output_queue.get_nowait()
    assert message.finished and message.stage_id == 4
    assert "req-empty-bridge" not in orchestrator.request_states
    aborted = [index for index, client in enumerate(clients) if client.abort_calls]
    assert aborted == ([0, 1, 4] if prewarmed else [])
    assert clients[2].add_request_calls == []
