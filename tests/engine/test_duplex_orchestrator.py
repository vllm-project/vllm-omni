# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""``DuplexOrchestrator``: the template seams and the stage port around ``OrchestratorBase``."""

from __future__ import annotations

import asyncio
import json
import struct
import threading
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from vllm.config import ModelConfig
from vllm.outputs import CompletionOutput
from vllm.v1.engine import FinishReason
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.engine.input_processor import InputProcessor

from tests.engine.test_orchestrator import (
    FakeOutputProcessor,
    FakeRunningCounter,
    FakeStageClient,
    _build_stage_pools,
)
from tests.helpers.stage_metadata import stage_metadata_for_client
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.distributed.omni_coordinator import ReplicaStatus, RoundRobinBalancer
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs, token_prefix_digest
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.config import DuplexSessionConfig, DuplexSessionState
from vllm_omni.engine.duplex.contracts import (
    DuplexFence,
    DuplexInputCapacity,
    DuplexStageRequestContext,
    DuplexStageSubmission,
    duplex_resource_request_id,
)
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.messages import (
    CloseDuplexSessionMessage,
    CollectActionRecordsMessage,
    DuplexControlResultMessage,
    DuplexSessionCommandMessage,
    DuplexSessionEventMessage,
    OpenDuplexSessionMessage,
)
from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator, DuplexOrchestratorRequestState
from vllm_omni.engine.membership_controller import MembershipController
from vllm_omni.engine.messages import (
    AbortRequestMessage,
    AddCompanionRequestMessage,
    ErrorMessage,
    ShutdownRequestMessage,
)
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState, build_engine_core_request_from_tokens
from vllm_omni.engine.stage_engine_core_proc import StageEngineCoreProc
from vllm_omni.engine.stage_pool import StagePool, StageUnavailableError
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import (
    MiniCPMO45CarriedWindows,
    MiniCPMO45SchedulerWindowPolicy,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import Qwen3OmniDuplexPlugin
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SESSION_ID = "duplex-orch"


@dataclass
class _StageView:
    request_id: str
    text: str
    finished: bool = False


@dataclass
class _SamplingStub:
    pass


def _encode_audio(audio: object, sample_rate_hz: int, response_format: str, speed: float | None) -> str | None:
    del sample_rate_hz, response_format, speed
    samples = int(np.asarray(audio, dtype=np.float32).size) if audio is not None else 0
    return f"wav-{samples}" if samples > 0 else None


def _stage_configs(count: int) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=4096, use_v2_model_runner=True),
            scheduler_config=SimpleNamespace(async_scheduling=False, max_num_seqs=64, max_num_active_seqs=None),
            cache_config=SimpleNamespace(enable_prefix_caching=True),
            speculative_config=None,
        )
        for _ in range(count)
    ]


def _build(
    *,
    stages: int = 1,
    replicas: int = 1,
    running_counter: FakeRunningCounter | None = None,
    runtime_config: DuplexSessionRuntimeConfig | None = None,
    plugin=None,
    frontend_count: int = 1,
    frontend_index: int = 0,
    async_chunk: bool = False,
    stage_configs: list[SimpleNamespace] | None = None,
) -> tuple[DuplexOrchestrator, list[FakeStageClient], asyncio.Queue, asyncio.Queue]:
    clients = [FakeStageClient(stage_type="llm", final_output=index == stages - 1) for index in range(stages)]
    pools = _build_stage_pools(
        [
            [client, *[FakeStageClient(final_output=index == stages - 1) for _ in range(replicas - 1)]]
            for index, client in enumerate(clients)
        ],
        output_processors=[FakeOutputProcessor() for _ in clients],
        stage_vllm_configs=stage_configs or _stage_configs(stages),
    )
    rpc_q: asyncio.Queue = asyncio.Queue()
    output_q: asyncio.Queue = asyncio.Queue()
    orchestrator = DuplexOrchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_q,
        rpc_async_queue=rpc_q,
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
        running_counter=running_counter,
        plugin=plugin or MiniCPMO45DuplexPlugin(_encode_audio),
        duplex_session_config=runtime_config or DuplexSessionRuntimeConfig(reaper_interval_s=0.01),
        model_config=None,
        frontend_count=frontend_count,
        frontend_index=frontend_index,
        async_chunk=async_chunk,
    )
    return orchestrator, clients, rpc_q, output_q


@pytest.mark.asyncio
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("unsupported", [None, "v1", "cache_off", "no_chunks", "speculative"])
async def test_qwen_continuation_defaults_follow_engine_configuration(unsupported, async_scheduling):
    configs = _stage_configs(1)
    entry = configs[0]
    entry.model_config.use_v2_model_runner = unsupported != "v1"
    entry.scheduler_config.async_scheduling = async_scheduling
    entry.cache_config.enable_prefix_caching = unsupported != "cache_off"
    entry.speculative_config = object() if unsupported == "speculative" else None
    plugin = Qwen3OmniDuplexPlugin(_encode_audio)
    plugin.processor = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: "audio prompt")
    assert plugin.capabilities(max_sessions=1).supports_core_resumable_request
    orchestrator, _, rpc_q, _ = _build(
        plugin=plugin,
        async_chunk=unsupported != "no_chunks",
        stage_configs=configs,
    )
    try:
        assert plugin.capabilities(max_sessions=1).supports_core_resumable_request is (unsupported is None)
        assert (await _open(orchestrator, rpc_q, extra_body={"auto_response": False})).ok
        session = orchestrator.session_manager.get(SESSION_ID)
        assert session is not None
        assert session.capabilities.supports_core_resumable_request is (unsupported is None)
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sessions,per_replica,slots,active_slots,rejected",
    [
        (2, None, 1, None, True),
        (2, None, 4, 1, True),
        (2, None, 2, None, False),
        (4, 2, 2, None, False),
        (4, 3, 2, None, True),
        (1, 3, 2, None, False),
    ],
)
async def test_resident_thinker_session_capacity(sessions, per_replica, slots, active_slots, rejected):
    configs = _stage_configs(1)
    configs[0].scheduler_config.max_num_seqs = slots
    configs[0].scheduler_config.max_num_active_seqs = active_slots
    runtime = DuplexSessionRuntimeConfig(
        max_sessions=sessions,
        replica_policy="least_sessions" if per_replica is not None else "legacy",
        max_sessions_per_replica=per_replica,
    )

    def build():
        return _build(
            plugin=Qwen3OmniDuplexPlugin(_encode_audio),
            runtime_config=runtime,
            stage_configs=configs,
            async_chunk=True,
            replicas=2 if per_replica is not None else 1,
        )

    if rejected:
        with pytest.raises(ValueError, match="resident Thinker.*capacity"):
            build()
    else:
        orchestrator, *_ = build()
        await orchestrator.session_manager.shutdown()


def _open_message(
    extra_body: dict[str, object] | None = None,
    *,
    output_buffer: DuplexOutputBuffer | None = None,
    session_id: str = SESSION_ID,
    modalities: tuple[str, ...] = ("text",),
) -> OpenDuplexSessionMessage:
    return OpenDuplexSessionMessage(
        control_id=f"open-{session_id}",
        session_id=session_id,
        output_buffer=output_buffer or DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512),
        session_config=DuplexSessionConfig(
            model="openbmb/MiniCPM-o-4_5",
            modalities=list(modalities),
            instructions="public instructions",
            extra_body={"auto_response": True, **(extra_body or {})},
        ),
    )


async def _open(orchestrator: DuplexOrchestrator, rpc_q: asyncio.Queue, **kwargs: Any) -> DuplexControlResultMessage:
    await orchestrator._dispatch_message(_open_message(**kwargs))
    result = await asyncio.wait_for(rpc_q.get(), timeout=2.0)
    assert isinstance(result, DuplexControlResultMessage)
    return result


async def _close(orchestrator: DuplexOrchestrator, rpc_q: asyncio.Queue) -> DuplexControlResultMessage:
    await orchestrator._dispatch_message(
        CloseDuplexSessionMessage(control_id=f"close-{SESSION_ID}", session_id=SESSION_ID, reason="test")
    )
    result = await asyncio.wait_for(rpc_q.get(), timeout=2.0)
    await _settle(orchestrator)
    return result


def _stage0_request_id(epoch: int = 0) -> str:
    return duplex_resource_request_id(DuplexFence(SESSION_ID, epoch=epoch), "stage0")


def _append_audio(samples: int = 16000) -> commands.AppendAudio:
    return commands.AppendAudio(
        audio=struct.pack(f"<{samples}f", *([0.05] * samples)),
        format="pcm_f32le",
        sample_rate_hz=16000,
        is_speech=True,
    )


async def _submit(
    orchestrator: DuplexOrchestrator, command: commands.DuplexCommand, *, session_id: str = SESSION_ID
) -> None:
    assert await orchestrator._dispatch_message(DuplexSessionCommandMessage(session_id=session_id, command=command))
    await _settle(orchestrator, session_id=session_id)


async def _settle(orchestrator: DuplexOrchestrator, *, timeout_s: float = 3.0, session_id: str = SESSION_ID) -> None:
    """Let the session runner drain its mailbox and append tasks."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    quiet = 0
    while loop.time() < deadline:
        runner = orchestrator.session_manager.runners.get(session_id)
        busy = runner is not None and (
            not runner._mailbox.empty()
            or any(not task.done() for task in runner.tasks.append_tasks)
            or any(not task.done() for task in runner._background_tasks)
        )
        busy = busy or any(not task.done() for task in orchestrator.session_manager._dispatched_control_tasks)
        quiet = 0 if busy else quiet + 1
        if quiet >= 5:
            return
        await asyncio.sleep(0.01)


def _tts_output(request_id: str, *, samples: int = 24000, text: str = "hello") -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        finished=False,
        outputs=[SimpleNamespace(text=text, token_ids=[], multimodal_output={})],
        multimodal_output={
            "audio": np.zeros(samples, dtype=np.float32),
            "sr": 24000,
            "meta.duplex_turn_id": np.array([0], dtype=np.int32),
            "meta.duplex_epoch": np.array([0], dtype=np.int32),
        },
    )


def _audio_request_output(
    request_id: str,
    *,
    samples: int,
    finished: bool,
    text: str = "hello",
    turn_end: bool = False,
) -> OmniRequestOutput:
    multimodal: dict[str, object] = {
        "audio": np.zeros(samples, dtype=np.float32),
        "sr": 24000,
        "meta.duplex_turn_id": np.array([0], dtype=np.int32),
        "meta.duplex_epoch": np.array([0], dtype=np.int32),
    }
    if turn_end:
        multimodal["turn_end"] = True
    return OmniRequestOutput(
        request_id=request_id,
        finished=finished,
        final_output_type="audio",
        outputs=[
            CompletionOutput(
                index=0,
                text=text,
                token_ids=[],
                cumulative_logprob=0.0,
                logprobs=None,
                finish_reason="stop" if finished else None,
            )
        ],
        _multimodal_output=multimodal,
    )


async def _route_raw_codec_output(
    orchestrator: DuplexOrchestrator,
    *,
    stage_id: int,
    request_id: str,
    processed: OmniRequestOutput,
    is_segment_finished: bool,
    finish_reason: FinishReason | None = FinishReason.STOP,
) -> None:
    """Drive one codec poll through raw bookkeeping, the interceptor, and the projector.

    Session-owned requests skip ``_finish_raw_terminal_requests``. The raw
    record these tests lock is ``finished_stage_ids`` from
    ``_apply_raw_terminal_stage_finish``.
    """
    orchestrator.stage_pools[stage_id].output_processor.request_outputs = [processed]
    raw = OmniEngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(
                request_id=request_id,
                new_token_ids=[],
                finish_reason=finish_reason,
                is_segment_finished=is_segment_finished,
            )
        ]
    )
    terminal: set[str] = set()
    routed = await orchestrator._process_llm_stage_outputs(stage_id, 0, raw, terminal)
    await orchestrator._handle_processed_outputs(stage_id, 0, routed)
    await orchestrator._finish_raw_terminal_requests(stage_id, 0, terminal)
    await _settle(orchestrator)


async def _drain_events(output_buffer: DuplexOutputBuffer, output_q: asyncio.Queue) -> list[Any]:
    events = [await output_buffer.get() for _ in range(output_buffer.pending_events)]
    while not output_q.empty():
        message = output_q.get_nowait()
        event = getattr(message, "event", message)
        events.append(event)
    return events


# --------------------------------------------------------------------------- #
# Message dispatch and session lifecycle                                      #
# --------------------------------------------------------------------------- #


def test_turn_based_orchestrator_has_no_session_manager() -> None:
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[],
    )
    assert not hasattr(orchestrator, "session_manager")


@pytest.mark.asyncio
async def test_duplex_messages_are_dispatched_and_generic_ones_are_not() -> None:
    orchestrator, _, rpc_q, _ = _build()
    assert await orchestrator._dispatch_message(AbortRequestMessage(request_ids=["x"])) is False
    assert await orchestrator._dispatch_message(ShutdownRequestMessage()) is False
    assert await orchestrator._dispatch_message(_open_message()) is True
    assert (await asyncio.wait_for(rpc_q.get(), timeout=2.0)).ok is True
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_collect_action_records_on_the_request_queue_is_answered() -> None:
    """The request handler routes ``collect_action_records`` like every other control RPC.

    A control message the manager handles but does not accept falls through to
    the base handler's "Unknown message type" branch, so the caller's
    ``engine.collect_action_records`` times out every time.
    """
    orchestrator, _, rpc_q, _ = _build()
    handler = asyncio.create_task(orchestrator._request_handler())
    try:
        orchestrator.request_async_queue.put_nowait(
            CollectActionRecordsMessage(control_id="collect-1", session_id=SESSION_ID)
        )
        result = await asyncio.wait_for(rpc_q.get(), timeout=2.0)
        assert isinstance(result, DuplexControlResultMessage)
        assert (result.control_id, result.operation) == ("collect-1", "collect_action_records")
        # No session was ever opened, so the terminal cache has nothing to return.
        assert result.ok is False
        assert result.error_code == "action_capture_not_retained"
    finally:
        handler.cancel()
        await asyncio.gather(handler, return_exceptions=True)
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_open_preregisters_the_stage0_request_and_close_releases_it() -> None:
    counter = FakeRunningCounter()
    orchestrator, clients, rpc_q, _ = _build(running_counter=counter)
    result = await _open(orchestrator, rpc_q)
    assert result.ok is True
    assert result.public_session["id"] == SESSION_ID
    assert result.capabilities is not None and result.capabilities.supports_input_append

    request_id = _stage0_request_id()
    request_state = orchestrator.request_states[request_id]
    assert isinstance(request_state, DuplexOrchestratorRequestState)
    assert request_state.session_owned is True
    assert request_state.session_id == SESSION_ID
    assert request_state.fence == DuplexFence(SESSION_ID)
    # Set on submit from submission.resumable, not again at preregister.
    assert request_state.streaming.enabled is False
    # Preregistration reserves the id; nothing is running until an append submits.
    assert counter.value == 0
    assert clients[0].add_request_calls == []
    assert orchestrator.session_manager.runner_for_request_id(request_id) is not None

    closed = await _close(orchestrator, rpc_q)
    assert closed.ok is True
    assert request_id not in orchestrator.request_states
    assert orchestrator.session_manager.runner_for_request_id(request_id) is None
    assert counter.value == 0
    assert orchestrator.session_manager.active_count() == 0


@pytest.mark.asyncio
async def test_aura_ephemeral_preregister_disables_streaming() -> None:
    from vllm_omni.model_executor.models.aura_omni.duplex.plugin import AuraDuplexPlugin

    orchestrator, _, rpc_q, _ = _build(plugin=AuraDuplexPlugin(_encode_audio))
    result = await _open(orchestrator, rpc_q)
    assert result.ok is True
    request_state = next(iter(orchestrator.request_states.values()))
    assert request_state.streaming.enabled is False
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_open_failure_rolls_back_session_and_reserved_request() -> None:
    orchestrator, _, rpc_q, _ = _build()
    # Server-owned runtime keys may not come from the client.
    result = await _open(orchestrator, rpc_q, extra_body={"duplex_stage_max_tokens": {"0": 99}})

    assert result.ok is False
    assert result.error_code == "invalid_duplex_runtime_config"
    assert orchestrator.request_states == {}
    assert orchestrator.session_manager.active_count() == 0


@pytest.mark.asyncio
async def test_open_fails_cleanly_when_a_stage_has_no_live_replica() -> None:
    orchestrator, _, rpc_q, _ = _build(stages=2)
    orchestrator.stage_pools[1].evict_replica(0)

    result = await _open(orchestrator, rpc_q)

    assert result.ok is False
    assert "stage 1 has no live replica" in (result.error_message or "")
    assert orchestrator.request_states == {}
    assert orchestrator.session_manager.active_count() == 0


@pytest.mark.asyncio
async def test_bridge_state_keeps_public_and_runtime_config_separate() -> None:
    orchestrator, _, rpc_q, _ = _build()
    await _open(orchestrator, rpc_q)
    request_state = orchestrator.request_states[_stage0_request_id()]
    bridge = request_state.streaming.bridge_states["duplex"]

    assert bridge["session_id"] == SESSION_ID
    assert bridge["fence"] == DuplexFence(SESSION_ID)
    assert (bridge["epoch"], bridge["turn_id"], bridge["model_turn_id"]) == (0, 0, 0)
    assert "incarnation" not in bridge
    assert bridge["session_config"]["instructions"] == "public instructions"
    assert "duplex_stage_sampling_params" not in bridge["session_config"]
    assert bridge["runtime_config"]["instructions"] == "public instructions"
    assert bridge["runtime_config"]["duplex_stage_max_tokens"] == {"0": 20, "1": 8192}
    # The plugin's sampling policy is applied to the preregistered request.
    assert request_state.sampling_params_list[0].max_tokens == 20
    await orchestrator.session_manager.shutdown()


# --------------------------------------------------------------------------- #
# Stage port                                                                  #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_append_submits_the_resumable_stage0_request_and_counts_it_running() -> None:
    counter = FakeRunningCounter()
    orchestrator, clients, rpc_q, _ = _build(running_counter=counter)
    await _open(orchestrator, rpc_q)
    request_id = _stage0_request_id()

    await _submit(orchestrator, _append_audio())
    assert len(clients[0].add_request_calls) == 1
    submitted = clients[0].add_request_calls[0][0]
    assert submitted.request_id == request_id
    assert submitted.resumable is True
    assert submitted.sampling_params.max_tokens == 20
    request_state = orchestrator.request_states[request_id]
    assert request_state.streaming.enabled is True
    assert request_state.stage_fences[0] == DuplexFence(SESSION_ID)
    assert 0 in request_state.stage_submit_ts
    assert counter.value == 1
    session = orchestrator.session_manager.get(SESSION_ID)
    assert session is not None and session.stage_request_submitted(0, request_id)

    # Later units update the same resumable request; the counter stays at one.
    await _submit(orchestrator, _append_audio())
    assert len(clients[0].add_request_calls) == 2
    assert clients[0].add_request_calls[1][0].request_id == request_id
    assert counter.value == 1

    await _close(orchestrator, rpc_q)
    assert clients[0].abort_calls == [[request_id]]
    assert counter.value == 0


@pytest.mark.asyncio
async def test_resumable_append_refreshes_stage_submit_ts(monkeypatch) -> None:
    """A later append on the same request id must not keep the first segment's clock."""
    clock = {"now": 1_000.0}
    monkeypatch.setattr("vllm_omni.engine.orchestrator._time.time", lambda: clock["now"])
    orchestrator, _, rpc_q, _ = _build()
    await _open(orchestrator, rpc_q)
    request_id = _stage0_request_id()

    await _submit(orchestrator, _append_audio())
    request_state = orchestrator.request_states[request_id]
    assert request_state.stage_submit_ts[0] == pytest.approx(1_000.0)

    clock["now"] = 5_000.0
    await _submit(orchestrator, _append_audio())
    assert request_state.stage_submit_ts[0] == pytest.approx(5_000.0)

    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_duplex_submit_excludes_llm_send_wait(monkeypatch) -> None:
    """Duplex LLM submit() starts the stage clock after a delayed send, not before."""
    clock = {"now": 1_000.0}
    monkeypatch.setattr("vllm_omni.engine.orchestrator._time.time", lambda: clock["now"])
    seen_at_submit: list[float] = []
    orchestrator, _, rpc_q, _ = _build()
    await _open(orchestrator, rpc_q)
    request_id = _stage0_request_id()
    pool = orchestrator.stage_pools[0]
    original = pool.submit_initial

    async def delayed_submit_initial(req_id, req_state, request, **kwargs):
        seen_at_submit.append(req_state.stage_submit_ts.get(0, -1.0))
        clock["now"] = 1_500.0
        return await original(req_id, req_state, request, **kwargs)

    pool.submit_initial = delayed_submit_initial
    await _submit(orchestrator, _append_audio())
    request_state = orchestrator.request_states[request_id]
    assert seen_at_submit == [-1.0]
    assert request_state.stage_submit_ts[0] == pytest.approx(1_500.0)

    await orchestrator.session_manager.shutdown()


@pytest.fixture
def ephemeral_submissions(mocker):
    orchestrator, clients, _, _ = _build(stages=2)
    submissions = []
    for request_id in ("first", "second"):
        context = DuplexStageRequestContext(
            request_id=request_id,
            session_id=request_id,
            fence=DuplexFence(request_id),
            stage_id=0,
            final_stage_id=1,
            config_generation=0,
            sampling_params=orchestrator.sampling_defaults(),
        )
        orchestrator.ensure_request(context)
        submissions.append(
            DuplexStageSubmission(
                context=context, prompt={"prompt_token_ids": [1]}, already_submitted=False, resumable=False
            )
        )

    async def build_request(request_id, stage_id, prompt, params, *, resumable):
        return build_engine_core_request_from_tokens(request_id, prompt, params, resumable=resumable)

    builder = mocker.patch.object(orchestrator, "_build_next_stage_request", side_effect=build_request)
    return orchestrator, clients, submissions, builder


@pytest.mark.asyncio
async def test_full_prompt_resume_processes_inputs_without_propagating_resumable(ephemeral_submissions, mocker):
    from dataclasses import replace

    orchestrator, clients, submissions, builder = ephemeral_submissions
    submission = replace(submissions[0], resumable=True, resume_from_full_prompt=True)
    prewarm = mocker.patch.object(orchestrator, "_prewarm_async_chunk_stages", return_value=True)
    orchestrator.async_chunk = True
    await orchestrator.submit(submission)
    assert builder.call_args.kwargs["resumable"] is True
    first = clients[0].add_request_calls[-1][0]
    assert first.resumable and first.resume_from_full_prompt
    assert orchestrator.request_states[first.request_id].streaming.enabled
    assert prewarm.call_args.args[1].resumable is False
    # Re-enter through the ordinary processor, retaining the core request ID.
    mocker.patch.object(orchestrator.stage_pools[0].output_processor, "remove_request", create=True)
    mocker.patch.object(orchestrator.stage_pools[1].output_processor, "remove_request", create=True)
    await orchestrator.finish_turn(first.request_id)
    await orchestrator.submit(replace(submission, already_submitted=True))
    assert clients[0].add_request_calls[-1][0].request_id == first.request_id
    assert builder.call_count == 2
    assert prewarm.call_count == 2


@pytest.mark.asyncio
async def test_finish_turn_keeps_entry_request_and_releases_downstream(ephemeral_submissions, mocker):
    orchestrator, clients, submissions, _ = ephemeral_submissions
    request_id = submissions[0].context.request_id
    await orchestrator.submit(submissions[0])
    downstream = orchestrator.stage_pools[1]
    downstream.bind_request_to_replica(request_id, 0)
    remove = mocker.patch.object(downstream.output_processor, "remove_request", create=True)
    state = orchestrator.request_states[request_id]
    state.stage_submit_ts[1] = 1.0
    state.upstream_first_audio = True
    state.pending_first_audio_outputs.append((1, 0, object()))
    state.streaming.bridge_states["previous_turn"] = object()
    await orchestrator.finish_turn(request_id)
    assert clients[0].abort_calls == []
    assert clients[1].abort_calls == [[request_id]]
    remove.assert_called_once_with(request_id)
    assert orchestrator.stage_pools[0].get_bound_replica_id(request_id) == 0
    assert downstream.get_bound_replica_id(request_id) is None
    assert orchestrator.request_states[request_id] is state
    assert 0 in state.stage_submit_ts and 1 not in state.stage_submit_ts
    assert not state.upstream_first_audio
    assert not state.pending_first_audio_outputs
    assert not state.streaming.bridge_states


@pytest.mark.asyncio
async def test_resident_turn_holds_early_codec_terminal_until_thinker_stops(ephemeral_submissions, mocker):
    orchestrator, _, submissions, _ = ephemeral_submissions
    orchestrator.plugin = Qwen3OmniDuplexPlugin(_encode_audio)
    request_id = submissions[0].context.request_id
    state = orchestrator.request_states[request_id]
    state.streaming.enabled = True
    runner = mocker.Mock()
    runner.on_stage_output.return_value = False
    mocker.patch.object(orchestrator.session_manager, "runner_for_request_id", return_value=runner)
    # Talker can hit its token limit while Thinker is still decoding. Do not
    # expose response.done (and thus reopen the resident ID) at this boundary.
    terminal = _audio_request_output(request_id, samples=1, finished=True)
    assert await orchestrator._intercept_stage_output(1, 0, terminal, state, None, None)
    runner.on_stage_output.assert_not_called()
    piece = _audio_request_output(request_id, samples=0, text="old turn", finished=False)
    await orchestrator._intercept_stage_output(0, 0, piece, state, None, None)
    assert [call.args[0] for call in runner.on_stage_output.call_args_list] == [0]
    state.streaming.segment(0).finished = True
    await orchestrator._intercept_stage_output(
        0, 0, _audio_request_output(request_id, samples=0, finished=True), state, None, None
    )
    assert [call.args[0] for call in runner.on_stage_output.call_args_list] == [0, 0, 1]
    assert runner.on_stage_output.call_args.args[1] is terminal


@pytest.mark.asyncio
async def test_resident_turn_cannot_reopen_until_transfer_retirement_completes(ephemeral_submissions, mocker):
    from dataclasses import replace

    from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError

    orchestrator, _, submissions, _ = ephemeral_submissions
    submission = replace(submissions[0], resumable=True, resume_from_full_prompt=True)
    await orchestrator.submit(submission)
    request_id = submission.context.request_id
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def retire(rid):
        assert rid == request_id
        entered.set()
        await gate.wait()

    for pool in orchestrator.stage_pools:
        mocker.patch.object(pool, "finish_turn", side_effect=retire, create=True)
        mocker.patch.object(pool.output_processor, "remove_request", create=True)
    finish = asyncio.create_task(orchestrator.finish_turn(request_id))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        with pytest.raises(DuplexInputCapacityError):
            await orchestrator.submit(replace(submission, already_submitted=True))
        gate.set()
        await finish
        await orchestrator.submit(replace(submission, already_submitted=True))
        for pool in orchestrator.stage_pools:
            pool.finish_turn.assert_awaited_once_with(request_id)
    finally:
        gate.set()
        await finish


@pytest.mark.asyncio
async def test_failed_turn_retirement_closes_through_resident_failure(ephemeral_submissions, mocker):
    from dataclasses import replace

    orchestrator, _, submissions, _ = ephemeral_submissions
    submission = replace(submissions[0], resumable=True, resume_from_full_prompt=True)
    await orchestrator.submit(submission)
    request_id = submission.context.request_id
    state = orchestrator.request_states[request_id]
    failure = TimeoutError("retirement timed out")
    for pool in orchestrator.stage_pools:
        mocker.patch.object(pool.output_processor, "remove_request", create=True)
    mocker.patch.object(orchestrator.stage_pools[0], "finish_turn", side_effect=failure, create=True)
    handle = mocker.patch.object(orchestrator, "_handle_forward_failure", new_callable=mocker.AsyncMock)

    # A retirement failure must not leave a resident that rejects every later turn.
    await orchestrator.finish_turn(request_id)

    handle.assert_awaited_once_with(request_id, 0, state, failure)
    assert not state.turn_resources_released


@pytest.mark.asyncio
async def test_resident_downstream_failure_closes_the_session(mocker) -> None:
    orchestrator, _, _, _ = _build(stages=2, plugin=Qwen3OmniDuplexPlugin(_encode_audio), async_chunk=True)
    assert orchestrator.plugin.capabilities(max_sessions=1).resident_turn_entry
    request_state = DuplexOrchestratorRequestState(request_id="resident", session_owned=True)
    cleanup = mocker.patch.object(orchestrator, "_cleanup_request_ids", new_callable=mocker.AsyncMock)
    try:
        # Talker shares the resident ID; aborting it also discards Thinker KV.
        assert await orchestrator._handle_forward_failure("resident", 1, request_state, ValueError("talker"))
        cleanup.assert_awaited_once_with(["resident"], abort=True, release_owners=True, trace_error="ValueError")
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_nonzero_entry_stage_retains_direct_entry_routing(mocker):
    orchestrator, clients, _, _ = _build(stages=4)
    context = DuplexStageRequestContext(
        request_id="camera-only",
        session_id="camera",
        fence=DuplexFence("camera"),
        stage_id=1,
        final_stage_id=3,
        config_generation=0,
        sampling_params=orchestrator.sampling_defaults(),
    )
    orchestrator.ensure_request(context)
    assert orchestrator.request_states[context.request_id].entry_stage_id == 1

    async def build_request(request_id, stage_id, prompt, params, *, resumable):
        return build_engine_core_request_from_tokens(request_id, prompt, params, resumable=resumable)

    mocker.patch.object(orchestrator, "_build_next_stage_request", side_effect=build_request)
    result = await orchestrator.submit(
        DuplexStageSubmission(
            context=context, prompt={"prompt_token_ids": [1]}, already_submitted=False, resumable=False
        )
    )
    assert result.stage_id == 1
    assert not clients[0].add_request_calls and len(clients[1].add_request_calls) == 1
    await orchestrator.cleanup([context.request_id])


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
async def test_ephemeral_prewarm_does_not_hold_stage_input_lock(ephemeral_submissions, mocker, outcome):
    orchestrator, clients, submissions, _ = ephemeral_submissions
    orchestrator.async_chunk = True
    prewarming = asyncio.Event()
    release = asyncio.Event()
    clear_cache = mocker.spy(orchestrator, "_clear_stage_input_cache")

    async def prewarm(request_id, request, request_state):
        if request_id == "first":
            prewarming.set()
            await release.wait()
            return outcome != "failure"
        return True

    mocker.patch.object(orchestrator, "_prewarm_async_chunk_stages", side_effect=prewarm)
    first = asyncio.create_task(orchestrator.submit(submissions[0]))
    try:
        await asyncio.wait_for(prewarming.wait(), timeout=2)
        # A different session can finish admission while the first waits downstream.
        second = await asyncio.wait_for(orchestrator.submit(submissions[1]), timeout=2)
        assert second.request_id == "second"
        assert not first.done()
        assert [args[0].request_id for args in clients[0].add_request_calls] == ["first", "second"]
        if outcome == "cancel":
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        else:
            release.set()
            if outcome == "failure":
                with pytest.raises(RuntimeError, match="async-chunk prewarm failed"):
                    await first
            else:
                assert (await first).request_id == "first"
        # A downstream failure must not invalidate a later session's sender cache.
        clear_cache.assert_not_called()
    finally:
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)


@pytest.mark.asyncio
async def test_async_chunk_prewarm_follows_plugin_choice(ephemeral_submissions, mocker):
    orchestrator, clients, submissions, _ = ephemeral_submissions
    orchestrator.async_chunk = True
    # "first" stands for a turn that can never reach the downstream stages.
    mocker.patch.object(
        orchestrator.plugin, "prewarms_downstream_stages", side_effect=lambda request_id: request_id != "first"
    )
    prewarm = mocker.patch.object(orchestrator, "_prewarm_async_chunk_stages", return_value=True)

    assert (await orchestrator.submit(submissions[0])).request_id == "first"
    assert (await orchestrator.submit(submissions[1])).request_id == "second"

    # Stage0 still gets both requests; only the downstream prewarm is skipped.
    assert [args[0].request_id for args in clients[0].add_request_calls] == ["first", "second"]
    assert [call.args[0] for call in prewarm.call_args_list] == ["second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_send", [False, True])
async def test_ephemeral_submission_preserves_send_order_and_failure_cleanup(ephemeral_submissions, mocker, fail_send):
    orchestrator, clients, submissions, builder = ephemeral_submissions
    sending = asyncio.Event()
    release = asyncio.Event()
    add_request = clients[0].add_request_async
    clear_cache = mocker.spy(orchestrator, "_clear_stage_input_cache")

    async def send(request, **kwargs):
        if request.request_id == "first":
            sending.set()
            await release.wait()
            if fail_send:
                raise RuntimeError("send failed")
        else:
            assert clear_cache.call_count == int(fail_send)
        await add_request(request, **kwargs)

    mocker.patch.object(clients[0], "add_request_async", side_effect=send)
    first = asyncio.create_task(orchestrator.submit(submissions[0]))
    second = None
    try:
        await asyncio.wait_for(sending.wait(), timeout=2)
        second = asyncio.create_task(orchestrator.submit(submissions[1]))
        await asyncio.sleep(0)
        assert builder.await_count == 1
        assert orchestrator._stage_input_submission_locks[0].locked()
        release.set()
        if fail_send:
            with pytest.raises(RuntimeError, match="send failed"):
                await first
        else:
            await first
        await asyncio.wait_for(second, timeout=2)
        expected = ["second"] if fail_send else ["first", "second"]
        assert [args[0].request_id for args in clients[0].add_request_calls] == expected
    finally:
        tasks = [first] if second is None else [first, second]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_resumable_append_prompt_does_not_reach_prewarmed_stages() -> None:
    # A resumable append carries Stage0's duplex buffer. The async-chunk
    # prewarm copies ``request_state.prompt`` into downstream placeholders,
    # so that buffer must not end up there (#7962).
    orchestrator, clients, rpc_q, _ = _build(stages=2)
    orchestrator.async_chunk = True
    orchestrator._stage_receives_async_chunks = lambda stage_id: stage_id > 0  # type: ignore[method-assign]
    await _open(orchestrator, rpc_q)

    await _submit(orchestrator, _append_audio())

    assert clients[0].add_request_calls[0][0].model_intermediate_buffer
    assert len(clients[1].add_request_calls) == 1
    assert clients[1].add_request_calls[0][0].model_intermediate_buffer is None
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_session_update_refreshes_the_next_append_sampling_params() -> None:
    orchestrator, clients, rpc_q, _ = _build()
    await _open(orchestrator, rpc_q)
    request_state = orchestrator.request_states[_stage0_request_id()]
    assert request_state.sampling_params_list[0].max_tokens == 20

    await _submit(orchestrator, commands.UpdateSession(patch={"max_output_tokens": 7}))
    await _submit(orchestrator, _append_audio())

    assert request_state.sampling_params_list[0].max_tokens == 7
    assert clients[0].add_request_calls[-1][0].sampling_params.max_tokens == 7
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_forwarded_stage_requests_are_bound_and_input_cancel_aborts_them() -> None:
    orchestrator, clients, rpc_q, _ = _build(stages=2)
    await _open(orchestrator, rpc_q)
    request_id = _stage0_request_id()
    await _submit(orchestrator, _append_audio())
    request_state = orchestrator.request_states[request_id]
    session = orchestrator.session_manager.get(SESSION_ID)
    assert session is not None

    # The base forwards Stage0 text to the TTS stage and reports the submission.
    forwarded = SimpleNamespace(request_id=request_id, prompt_token_ids=[1, 2], resumable=True)
    replica_id = await orchestrator.stage_pools[1].submit_initial(request_id, request_state, forwarded)
    orchestrator._on_stage_submitted(1, request_id, replica_id, request_state)
    assert request_state.stage_fences[1] == DuplexFence(SESSION_ID)
    assert session.stage_request_submitted(1, request_id)

    await _submit(orchestrator, commands.CancelInput())
    assert session.epoch == 1
    assert clients[0].abort_calls == [[request_id]]
    assert clients[1].abort_calls == [[request_id]]
    assert request_id not in orchestrator.request_states
    assert session.resource_request_ids() == []
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_session_owned_outputs_reach_the_runner_and_never_the_client_queue() -> None:
    orchestrator, _, rpc_q, output_q = _build(stages=2)
    output_buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, output_buffer=output_buffer)
    request_id = _stage0_request_id()
    await _submit(orchestrator, _append_audio())
    request_state = orchestrator.request_states[request_id]
    while output_buffer.pending_events:
        await output_buffer.get()

    consumed = await orchestrator._intercept_stage_output(1, 0, _tts_output(request_id), request_state, None, None)
    await _settle(orchestrator)

    assert consumed is True
    session = orchestrator.session_manager.get(SESSION_ID)
    assert session is not None and session.active_response_id is not None
    types = [(await output_buffer.get()).type for _ in range(output_buffer.pending_events)]
    assert "response.created" in types and "response.output_audio.delta" in types
    assert output_q.empty()

    orphan = DuplexOrchestratorRequestState(
        request_id="duplex-s.b3RoZXI.e.0.r.stage0",
        prompt=None,
        sampling_params_list=[],
        final_stage_id=1,
        session_owned=True,
        session_id="other",
        fence=DuplexFence("other"),
    )
    assert await orchestrator._intercept_stage_output(1, 0, _tts_output(orphan.request_id), orphan, None, None)
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_text_continuation_uses_model_turn_snapshot_before_handoff() -> None:
    orchestrator, _, rpc_q, output_q = _build(stages=2)
    await _open(orchestrator, rpc_q)
    try:
        await _submit(orchestrator, _append_audio())
        request_id = _stage0_request_id()
        request_state = orchestrator.request_states[request_id]
        bridge = request_state.streaming.bridge_states["duplex"]
        bridge["model_turn_id"] = 1
        output = _tts_output(request_id)
        output.finished = False
        output.multimodal_output = {"duplex_text_input": True}
        assert not await orchestrator._intercept_stage_output(0, 0, output, request_state, None, None)
        # The bridge can advance immediately, before the runner mailbox drains.
        bridge["model_turn_id"] = 2
        await _settle(orchestrator)
        runner = orchestrator.session_manager.runner_for_request_id(request_id)
        assert runner is not None
        assert runner.run.partial_input_continuation_turn == (0, 1)
        assert runner.session.active_response_id is None
        assert output_q.empty()
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_streaming_segment_stop_keeps_response_open_until_real_terminal(mocker) -> None:
    """Codec segment EOS must not close the duplex response before the real stop."""
    orchestrator, _, rpc_q, output_q = _build(stages=2)
    output_buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, output_buffer=output_buffer)
    request_id = _stage0_request_id()
    await _submit(orchestrator, _append_audio())
    request_state = orchestrator.request_states[request_id]
    assert request_state.streaming.enabled is True
    session = orchestrator.session_manager.get(SESSION_ID)
    assert session is not None
    while output_buffer.pending_events:
        await output_buffer.get()
    mocker.patch.object(orchestrator, "_handle_kv_ready_raw_outputs", new_callable=mocker.AsyncMock)

    try:
        await _route_raw_codec_output(
            orchestrator,
            stage_id=1,
            request_id=request_id,
            processed=_audio_request_output(request_id, samples=2400, finished=True, text="seg"),
            is_segment_finished=True,
        )
        after_segment = await _drain_events(output_buffer, output_q)
        assert any(event.type == "response.output_audio.delta" for event in after_segment)
        assert not any(event.type == "response.done" for event in after_segment)
        assert session.active_response_id is not None
        assert request_state.streaming.segment(1).finished is True
        assert request_id in orchestrator.request_states
        assert 1 not in request_state.finished_stage_ids
        assert 1 not in request_state.finished_final_output_stage_ids

        await _route_raw_codec_output(
            orchestrator,
            stage_id=1,
            request_id=request_id,
            processed=_audio_request_output(request_id, samples=7200, finished=False, text="more"),
            is_segment_finished=False,
            finish_reason=None,
        )
        after_more = await _drain_events(output_buffer, output_q)
        assert any(event.type == "response.output_audio.delta" for event in after_more)
        assert not any(event.type == "response.done" for event in after_more)
        assert session.active_response_id is not None

        response_id = session.active_response_id
        await _route_raw_codec_output(
            orchestrator,
            stage_id=1,
            request_id=request_id,
            processed=_audio_request_output(request_id, samples=8400, finished=True, text="end", turn_end=True),
            is_segment_finished=False,
        )
        after_terminal = await _drain_events(output_buffer, output_q)
        done = [event for event in after_terminal if event.type == "response.done"]
        assert len(done) == 1
        assert done[0].response_id == response_id
        assert done[0].status == "completed"
        assert session.active_response_id is None
        assert 1 in request_state.finished_stage_ids
        assert 1 in request_state.finished_final_output_stage_ids
    finally:
        await orchestrator.session_manager.shutdown()


class _CapturePlugin(MiniCPMO45DuplexPlugin):
    """The duplex plugin with the capture capability declared for the test."""

    def capabilities(self, *, max_sessions: int):
        return replace(super().capabilities(max_sessions=max_sessions), supports_action_capture=True)

    def action_capture_stage_ids(self) -> frozenset[int]:
        return frozenset({0})


async def _open_capture(orchestrator: DuplexOrchestrator, rpc_q: asyncio.Queue) -> DuplexControlResultMessage:
    message = _open_message()
    message.session_config = replace(message.session_config, action_capture=True)
    await orchestrator._dispatch_message(message)
    result = await asyncio.wait_for(rpc_q.get(), timeout=2.0)
    assert isinstance(result, DuplexControlResultMessage)
    return result


def _capture_poll(
    request_id: str, *, payload: bytes | None, expected: bool, finished: bool = False
) -> OmniEngineCoreOutput:
    return OmniEngineCoreOutput(
        request_id=request_id,
        new_token_ids=[11] if not finished else [],
        is_segment_finished=False,
        finish_reason=FinishReason.STOP if finished else None,
        action_capture_payload=payload,
        action_capture_expected=expected,
    )


@pytest.mark.asyncio
async def test_capture_steps_reach_the_session_ahead_of_withheld_outputs(mocker) -> None:
    """Each capture-bearing poll is its own delivery to the session, whatever the output kind.

    A FINAL_ONLY stage withholds every nonfinal output
    (``OmniRequestState.make_request_output`` returns None), so a payload that
    only rode ordinary outputs would be overwritten by the next poll before
    the ledger saw it. The orchestrator queues a capture step per poll ahead
    of any processed output, and the ordinary delivery carries no payload.
    """
    orchestrator, _, rpc_q, _ = _build(stages=2, plugin=_CapturePlugin(_encode_audio))
    opened = await _open_capture(orchestrator, rpc_q)
    assert opened.ok, opened
    request_id = _stage0_request_id()
    await _submit(orchestrator, _append_audio())
    request_state = orchestrator.request_states[request_id]
    runner = orchestrator.session_manager.runner_for_request_id(request_id)
    assert runner is not None and request_state.streaming.enabled
    mocker.patch.object(orchestrator, "_handle_kv_ready_raw_outputs", new_callable=mocker.AsyncMock)

    def final_only_process(replica_id, raw_outputs, iteration_stats=None):
        # The FINAL_ONLY rule of the real output processor: no output until finished.
        return [
            _audio_request_output(eco.request_id, samples=0, finished=True)
            for eco in raw_outputs.outputs
            if eco.finish_reason is not None
        ]

    mocker.patch.object(
        orchestrator.stage_pools[0],
        "process_llm_raw_outputs",
        new_callable=mocker.AsyncMock,
        side_effect=final_only_process,
    )
    payloads = [b'{"schema_version":1,"seq":1}', b'{"schema_version":1,"seq":2}', b'{"schema_version":1,"seq":3}']
    polls = [
        _capture_poll(request_id, payload=payloads[0], expected=True),
        _capture_poll(request_id, payload=payloads[1], expected=True),
        # A park samples nothing: no payload, not unit-bearing, nothing to deliver.
        _capture_poll(request_id, payload=None, expected=False),
        _capture_poll(request_id, payload=payloads[2], expected=True, finished=True),
    ]
    submit_capture_step = mocker.patch.object(runner, "submit_capture_step")
    on_stage_output = mocker.patch.object(runner, "on_stage_output", return_value=False)
    try:
        for poll in polls:
            processed = await orchestrator._process_llm_stage_outputs(
                0, 0, OmniEngineCoreOutputs(outputs=[poll]), set()
            )
            await orchestrator._handle_processed_outputs(0, 0, processed)
        routed = [call.args[2] for call in submit_capture_step.call_args_list]
        assert [context.segment_capture_payload for context in routed] == payloads
        assert [context.segment_unit_bearing for context in routed] == [True, True, True]
        assert [context.segment_finished for context in routed] == [False, False, False]
        # FINAL_ONLY produced one ordinary output, the terminal one; it carries no payload.
        assert on_stage_output.call_count == 1
        assert on_stage_output.call_args.kwargs["context"].segment_capture_payload is None
        assert not hasattr(request_state.streaming.segment(0), "capture_payload")
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_capture_steps_ingest_through_the_session_mailbox(mocker) -> None:
    """The queued steps reach the ledger in poll order, three units for three capture-bearing polls."""
    orchestrator, _, rpc_q, _ = _build(stages=2, plugin=_CapturePlugin(_encode_audio))
    opened = await _open_capture(orchestrator, rpc_q)
    assert opened.ok, opened
    request_id = _stage0_request_id()
    await _submit(orchestrator, _append_audio())
    runner = orchestrator.session_manager.runner_for_request_id(request_id)
    assert runner is not None and runner.session.actions is not None
    mocker.patch.object(orchestrator, "_handle_kv_ready_raw_outputs", new_callable=mocker.AsyncMock)
    mocker.patch.object(
        orchestrator.stage_pools[0], "process_llm_raw_outputs", new_callable=mocker.AsyncMock, return_value=[]
    )
    mocker.patch.object(runner, "on_stage_output", return_value=False)

    def unit(seq: int) -> bytes:
        return json.dumps(
            {
                "schema_version": 1,
                "session_id": SESSION_ID,
                "stage_id": 0,
                "unit_index": seq,
                "seq": seq,
                "epoch": 0,
                "token_ids": [11],
                "logprobs": [-0.5],
                "action_kinds": ["sampled"],
                "streams": [],
                "terminators": [],
            }
        ).encode()

    try:
        for seq in (1, 2, 3):
            await orchestrator._process_llm_stage_outputs(
                0,
                0,
                OmniEngineCoreOutputs(outputs=[_capture_poll(request_id, payload=unit(seq), expected=True)]),
                set(),
            )
        for _ in range(200):
            if runner._mailbox.empty():
                break
            await asyncio.sleep(0.01)
        assert runner._mailbox.empty()
        ledger = runner.session.actions
        assert ledger is not None
        runner.session.close()
        [record_set] = ledger.take_terminal_sets()
        assert record_set.token_ids == (11, 11, 11)
        assert record_set.unit_offsets == (0, 1, 2, 3)
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_non_streaming_terminal_completes_the_response_once(mocker) -> None:
    """A finished codec stop with is_segment_finished=False still ends exactly once."""
    orchestrator, _, rpc_q, output_q = _build(stages=2)
    output_buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, output_buffer=output_buffer)
    request_id = _stage0_request_id()
    await _submit(orchestrator, _append_audio())
    request_state = orchestrator.request_states[request_id]
    session = orchestrator.session_manager.get(SESSION_ID)
    assert session is not None
    while output_buffer.pending_events:
        await output_buffer.get()
    mocker.patch.object(orchestrator, "_handle_kv_ready_raw_outputs", new_callable=mocker.AsyncMock)

    try:
        await _route_raw_codec_output(
            orchestrator,
            stage_id=1,
            request_id=request_id,
            processed=_audio_request_output(request_id, samples=2400, finished=True, text="done", turn_end=True),
            is_segment_finished=False,
        )
        events = await _drain_events(output_buffer, output_q)
        done = [event for event in events if event.type == "response.done"]
        assert any(event.type == "response.output_audio.delta" for event in events)
        assert len(done) == 1
        assert done[0].status == "completed"
        assert session.active_response_id is None
        assert request_state.streaming.segment(1).finished is False
        assert 1 in request_state.finished_stage_ids
        assert 1 in request_state.finished_final_output_stage_ids
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_id", [0, 1])
async def test_terminal_stage_error_closes_session_before_another_append(mocker, stage_id) -> None:
    orchestrator, clients, rpc_q, output_q = _build(stages=2)
    output_buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, output_buffer=output_buffer)
    request_id = _stage0_request_id()
    await _submit(orchestrator, _append_audio())
    session = orchestrator.session_manager.get(SESSION_ID)
    reason = "context_length_exceeded: streaming session prompt would grow to 3000 tokens"
    output = OmniEngineCoreOutput(
        request_id=request_id,
        finish_reason=FinishReason.ERROR,
        stop_reason=reason,
        is_segment_finished=False,
        new_token_ids=[],
    )
    mocker.patch.object(orchestrator, "_handle_kv_ready_raw_outputs", new_callable=mocker.AsyncMock)
    mocker.patch.object(
        orchestrator.stage_pools[stage_id], "process_llm_raw_outputs", new_callable=mocker.AsyncMock, return_value=[]
    )
    try:
        await orchestrator._process_llm_stage_outputs(stage_id, 0, OmniEngineCoreOutputs(outputs=[output]), set())
        await _settle(orchestrator)
        assert request_id not in orchestrator.request_states
        assert clients[0].abort_calls == [[request_id]]
        assert SESSION_ID not in orchestrator.session_manager.runners
        assert session.state == DuplexSessionState.CLOSED
        assert orchestrator.session_manager.active_count() == 0
        events = [await output_buffer.get() for _ in range(output_buffer.pending_events)]
        events.extend(output_q.get_nowait().event for _ in range(output_q.qsize()))
        types = [event.type for event in events]
        (error,) = [event for event in events if event.type == "error"]
        assert error.code == "context_length_exceeded" and error.message == reason
        assert types.index("error") < types.index("session.expired")
        assert types[-1] == "session.expired"
        # A request-local failure must release admission without evicting the replica.
        result = await _open(orchestrator, rpc_q)
        assert result.ok
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("plugin_type,close_session", [(MiniCPMO45DuplexPlugin, True), (Qwen3OmniDuplexPlugin, False)])
async def test_terminal_stage_error_preserves_plugin_cleanup_policy(mocker, plugin_type, close_session) -> None:
    orchestrator, _, _, _ = _build(plugin=plugin_type(_encode_audio))
    request_state = DuplexOrchestratorRequestState(request_id="failed-request", session_owned=True)
    output = OmniEngineCoreOutput(
        request_id=request_state.request_id,
        finish_reason=FinishReason.ERROR,
        stop_reason="context_length_exceeded",
        new_token_ids=[],
    )
    cleanup = mocker.patch.object(orchestrator, "_cleanup_request_ids", new_callable=mocker.AsyncMock)
    try:
        assert await orchestrator._report_duplex_session_request_error(0, 0, output, request_state) is True
        cleanup.assert_awaited_once_with(
            [request_state.request_id], abort=True, release_owners=close_session, trace_error="RuntimeError"
        )
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_qwen_terminal_stage_error_allows_a_subsequent_turn(mocker) -> None:
    from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens

    plugin = Qwen3OmniDuplexPlugin(_encode_audio)
    render_prompt = mocker.Mock(return_value="audio prompt")
    plugin.processor = SimpleNamespace(apply_chat_template=render_prompt)
    orchestrator, clients, rpc_q, output_q = _build(plugin=plugin)
    output_buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)

    def process_inputs(**kwargs):
        return build_engine_core_request_from_tokens(
            request_id=kwargs["request_id"],
            prompt={"prompt_token_ids": [1, 2]},
            params=kwargs["params"],
            model_config=orchestrator.stage_pools[0].stage_vllm_config.model_config,
            resumable=kwargs["resumable"],
        )

    mocker.patch.object(
        orchestrator, "_get_stage_input_processor", return_value=SimpleNamespace(process_inputs=process_inputs)
    )
    assert (await _open(orchestrator, rpc_q, extra_body={"auto_response": False}, output_buffer=output_buffer)).ok
    session = orchestrator.session_manager.get(SESSION_ID)
    try:
        await _submit(orchestrator, _append_audio())
        await _submit(orchestrator, commands.Commit(final=True, create_response=True))
        first_request = clients[0].add_request_calls[0][0]
        failed_response_id = session.active_response_id
        assert failed_response_id is not None

        await orchestrator._process_llm_stage_outputs(
            0,
            0,
            OmniEngineCoreOutputs(
                outputs=[
                    OmniEngineCoreOutput(
                        request_id=first_request.request_id,
                        finish_reason=FinishReason.ERROR,
                        stop_reason="context_length_exceeded",
                        new_token_ids=[],
                    )
                ]
            ),
            set(),
        )
        await _settle(orchestrator)
        assert clients[0].abort_calls == [[first_request.request_id]]
        assert first_request.request_id not in orchestrator.request_states
        assert session.state == DuplexSessionState.OPEN
        assert session.active_response_id is None
        assert orchestrator.session_manager.get(SESSION_ID) is session

        await _submit(orchestrator, _append_audio())
        await _submit(orchestrator, commands.Commit(final=True, create_response=True))
        assert len(clients[0].add_request_calls) == 2
        second_request = clients[0].add_request_calls[1][0]
        assert second_request.request_id != first_request.request_id
        assert second_request.resumable is False
        # Each turn rebuilds the prompt, including the session instructions.
        assert render_prompt.call_count == 2
        assert render_prompt.call_args.args[0][0] == {"role": "system", "content": "public instructions"}
        response_id = session.active_response_id
        assert response_id is not None and response_id != failed_response_id
        output = SimpleNamespace(
            request_id=second_request.request_id,
            finished=True,
            outputs=[SimpleNamespace(text="next turn succeeded", token_ids=[], multimodal_output={})],
            multimodal_output={},
        )
        assert await orchestrator._intercept_stage_output(
            0, 0, output, orchestrator.request_states[second_request.request_id], None, None
        )
        await _settle(orchestrator)
        events = [await output_buffer.get() for _ in range(output_buffer.pending_events)]
        events.extend(output_q.get_nowait().event for _ in range(output_q.qsize()))
        done = [event for event in events if event.type == "response.done"]
        assert [(event.response_id, event.status) for event in done] == [
            (failed_response_id, "failed"),
            (response_id, "completed"),
        ]
        assert any(event.type == "error" for event in events)
        assert not any(event.type in {"session.closed", "session.expired"} for event in events)
        assert session.state == DuplexSessionState.OPEN
    finally:
        await _close(orchestrator, rpc_q)


@pytest.mark.asyncio
async def test_forward_failure_closes_the_owning_session() -> None:
    orchestrator, clients, rpc_q, output_q = _build(stages=2)
    output_buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, output_buffer=output_buffer)
    request_id = _stage0_request_id()
    await _submit(orchestrator, _append_audio())
    request_state = orchestrator.request_states[request_id]
    session = orchestrator.session_manager.get(SESSION_ID)
    assert session is not None

    absorbed = await orchestrator._handle_forward_failure(request_id, 1, request_state, ValueError("bad thinker"))
    await _settle(orchestrator)

    assert absorbed is True
    assert request_id not in orchestrator.request_states
    assert clients[0].abort_calls == [[request_id]]
    assert SESSION_ID not in orchestrator.session_manager.runners
    assert session.state == DuplexSessionState.CLOSED
    assert orchestrator.session_manager.active_count() == 0
    types = [(await output_buffer.get()).type for _ in range(output_buffer.pending_events)]
    types.extend(output_q.get_nowait().event.type for _ in range(output_q.qsize()))
    # The stage failure is reported before the session expires, never after.
    assert types.index("error") < types.index("session.expired")
    assert types[-1] == "session.expired"


@pytest.mark.asyncio
async def test_aura_forward_failure_keeps_the_session() -> None:
    from vllm_omni.model_executor.models.aura_omni.duplex.plugin import AuraDuplexPlugin

    orchestrator, clients, rpc_q, output_q = _build(stages=2, plugin=AuraDuplexPlugin(_encode_audio))
    output_buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, output_buffer=output_buffer)
    request_id = next(iter(orchestrator.request_states))
    await _submit(orchestrator, _append_audio())
    request_state = orchestrator.request_states[request_id]
    session = orchestrator.session_manager.get(SESSION_ID)
    assert session is not None

    absorbed = await orchestrator._handle_forward_failure(request_id, 1, request_state, ValueError("stale talker"))
    await _settle(orchestrator)

    assert absorbed is True
    assert request_id not in orchestrator.request_states
    assert SESSION_ID in orchestrator.session_manager.runners
    assert session.state != DuplexSessionState.CLOSED
    types = [(await output_buffer.get()).type for _ in range(output_buffer.pending_events)]
    types.extend(output_q.get_nowait().event.type for _ in range(output_q.qsize()))
    assert "error" in types
    assert "session.expired" not in types
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_request_cleanup_failure_is_deferred_and_retried_by_the_reaper(monkeypatch) -> None:
    orchestrator, clients, rpc_q, _ = _build()
    await _open(orchestrator, rpc_q)
    request_id = _stage0_request_id()
    await _submit(orchestrator, _append_audio())
    manager = orchestrator.session_manager

    async def failing_abort(request_ids: list[str]) -> None:
        raise RuntimeError("stage abort failed")

    monkeypatch.setattr(clients[0], "abort_requests_async", failing_abort)
    with pytest.raises(RuntimeError, match="stage abort failed"):
        await orchestrator._cleanup_request_ids([request_id], abort=True, release_owners=True)
    await _settle(orchestrator)

    assert SESSION_ID not in manager.runners
    assert SESSION_ID in manager._closing  # admission slot retained
    assert manager._pending_request_cleanups and not manager._request_cleanups_in_progress
    assert manager.active_count() == 0 and manager._admission_count() == 1

    monkeypatch.undo()
    assert await manager.reap_expired() >= 1
    assert manager._pending_request_cleanups == {}
    assert manager._admission_count() == 0
    assert request_id not in orchestrator.request_states


@pytest.mark.asyncio
async def test_reaper_runs_as_a_background_task_and_survives_one_failure(monkeypatch) -> None:
    orchestrator, _, _, _ = _build(runtime_config=DuplexSessionRuntimeConfig(reaper_interval_s=0.01))
    calls = {"count": 0}

    async def reap_expired(now: float | None = None) -> int:
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("transient cleanup failure")
        return 0

    monkeypatch.setattr(orchestrator.session_manager, "reap_expired", reap_expired)
    tasks = orchestrator._background_tasks()
    assert len(tasks) == 1
    task = asyncio.create_task(tasks[0])
    # Wait for the second reap instead of sampling a fixed window: the first
    # failure's log.exception writes a multi-line traceback synchronously, and
    # under CI stdout backpressure that alone can stall the event loop past
    # any fixed sleep (observed: 93 ms in build 20129, killing the old 50 ms
    # window). Only a dead reaper misses the 500 ms deadline.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 0.5
    while calls["count"] < 2 and loop.time() < deadline:
        await asyncio.sleep(0.01)
    orchestrator._shutdown_event.set()
    await task
    assert calls["count"] >= 2
    await orchestrator._shutdown_extensions()


# --------------------------------------------------------------------------- #
# The hierarchy the two surfaces depend on                                    #
# --------------------------------------------------------------------------- #


def test_the_duplex_stack_extends_the_turn_based_one() -> None:
    """One engine serves a session and an ordinary request, so duplex must extend turn-based.

    Pinned because it is the kind of relationship a later tidy-up turns back
    into siblings over a shared base. If it does, a duplex server silently
    stops serving /v1/chat/completions: the chat service needs a real
    EngineClient with generate(), which only the turn-based side provides.
    """
    from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
    from vllm_omni.engine.duplex_omni_engine import DuplexOmniEngine
    from vllm_omni.engine.orchestrator import Orchestrator
    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.entrypoints.duplex_omni import DuplexOmni

    assert issubclass(DuplexOrchestrator, Orchestrator)
    assert issubclass(DuplexOmniEngine, AsyncOmniEngine)
    assert issubclass(DuplexOmni, AsyncOmni)
    # What the chat route actually needs off the engine client.
    assert hasattr(DuplexOmni, "generate")


@pytest.mark.asyncio
async def test_an_unrecognised_message_reaches_the_turn_based_handler() -> None:
    """The duplex orchestrator consumes session messages and passes the rest down.

    Without the fall-through, an ordinary add_request on a duplex engine is
    silently dropped and the chat request that sent it hangs forever.
    """
    orchestrator, _clients, _rpc_q, _output_q = _build()
    handled: list[str] = []

    async def _turn_based(msg: object) -> None:
        handled.append(getattr(msg, "type", ""))

    orchestrator._handle_add_request = _turn_based  # type: ignore[method-assign]
    msg = SimpleNamespace(type="add_request")

    assert await orchestrator._dispatch_message(msg) is True
    assert handled == ["add_request"], "an add_request must reach Orchestrator, not be dropped"


@pytest.mark.asyncio
async def test_a_dead_replica_closes_the_sessions_it_was_serving() -> None:
    """A session outlives its stage request, so replica death has to release the owner.

    ``_handle_dead_replica`` cleaned the stage request but not the runner that
    owned it: the session stayed alive holding an admission slot, and the client
    was told nothing — the request-scoped ``ErrorMessage`` it emits has no
    frontend ``request_states`` entry to land in for a session-owned request, so
    the frontend drops it. Heartbeats would then keep an unusable session
    occupying capacity.
    """
    orchestrator, clients, rpc_q, output_q = _build()
    await _open(orchestrator, rpc_q)
    request_id = _stage0_request_id()
    await _submit(orchestrator, _append_audio())
    session = orchestrator.session_manager.get(SESSION_ID)
    assert session is not None
    assert orchestrator.session_manager.active_count() == 1

    await orchestrator._handle_dead_replica(0, 0, EngineDeadError("stage 0 replica 0 died"))
    await _settle(orchestrator)

    assert request_id not in orchestrator.request_states
    assert SESSION_ID not in orchestrator.session_manager.runners
    assert session.state == DuplexSessionState.CLOSED
    assert orchestrator.session_manager.active_count() == 0, "the admission slot must come back"
    messages = [output_q.get_nowait() for _ in range(output_q.qsize())]
    types = [getattr(getattr(m, "event", None), "type", type(m).__name__) for m in messages]
    assert types[-1] in {"session.expired", "session.closed"}, f"the client needs a terminal event, got {types}"


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_error", [False, True])
@pytest.mark.parametrize("phase", ["tokenization", "multimodal"])
async def test_incremental_tokenization_cancellation_joins_worker(mocker, worker_error, phase):
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    from vllm_omni.model_executor.models.qwen3_omni.duplex.incremental_prompt import QwenIncrementalPrompt

    def pause_worker(at):
        if at != phase:
            return
        started.set()
        try:
            assert release.wait(timeout=5)
            if worker_error:
                raise ValueError("input processing failed after cancellation")
        finally:
            finished.set()

    class BlockingTokenizer(QwenIncrementalPrompt):
        def tokenize(self, text: str) -> list[int]:
            pause_worker("tokenization")
            return [1, 2]

    def process_inputs(**kwargs):
        pause_worker("multimodal")
        return None  # Cancellation discards the worker result before ledger commit.

    orchestrator, _, _, _ = _build(plugin=Qwen3OmniDuplexPlugin(_encode_audio), async_chunk=True)
    ledger = BlockingTokenizer(None)
    commit = mocker.spy(ledger, "complete_turn")
    orchestrator.request_states["r"] = DuplexOrchestratorRequestState(request_id="r", turn_prompt_tokenizer=ledger)
    mocker.patch.object(
        orchestrator,
        "_get_stage_input_processor",
        return_value=mocker.Mock(spec=InputProcessor, process_inputs=process_inputs),
    )
    task = asyncio.create_task(orchestrator._process_stage_inputs(0, request_id="r", prompt={"prompt": "hello"}))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert not finished.is_set()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
    assert finished.is_set()
    commit.assert_not_called()


@pytest.mark.asyncio
async def test_turn_delta_transport_keeps_full_frontend_context():
    from vllm.sampling_params import SamplingParams

    orchestrator, clients, _, _ = _build(plugin=Qwen3OmniDuplexPlugin(_encode_audio), async_chunk=True)
    params = SamplingParams(max_tokens=8)
    state = DuplexOrchestratorRequestState(request_id="r", sampling_params_list=[params])
    request = build_engine_core_request_from_tokens("r", {"prompt_token_ids": [10, 11, 12, 13]}, params, resumable=True)
    request.append_prefix_length = 2
    request.resume_from_full_prompt = True
    pool = orchestrator.stage_pools[0]
    await pool.submit_update("r", state, request)
    wire = clients[0].add_request_calls[0][0]
    assert list(wire.prompt_token_ids) == [12, 13]
    assert wire.append_prefix_length == 2
    # The suffix-only wire request still lets EngineCore verify prefix content.
    assert wire.append_prefix_digest == token_prefix_digest([10, 11])
    assert list(pool.output_processor.add_request_calls[0][1]["request"].prompt_token_ids) == [10, 11, 12, 13]
    assert list(request.prompt_token_ids) == [10, 11, 12, 13]


@pytest.mark.asyncio
@pytest.mark.parametrize("bypass", ["kwargs", "lowercase", "special_tokens", "ordinary", "downstream"])
async def test_incremental_tokenization_preserves_other_input_paths(monkeypatch, bypass):
    from vllm.renderers.params import TokenizeParams

    plugin = Qwen3OmniDuplexPlugin(_encode_audio)
    orchestrator, _, _, _ = _build(plugin=plugin, async_chunk=True)
    state_type = OrchestratorRequestState if bypass == "ordinary" else DuplexOrchestratorRequestState
    orchestrator.request_states["r"] = state_type(request_id="r")

    def unexpected_tokenizer(tokenizer):
        pytest.fail("incremental tokenizer must not run on this input path")

    monkeypatch.setattr(plugin, "create_turn_prompt_tokenizer", unexpected_tokenizer)
    defaults = TokenizeParams(
        max_total_tokens=4096, do_lower_case=bypass == "lowercase", add_special_tokens=bypass != "special_tokens"
    )
    processor = SimpleNamespace(tokenizer=object(), renderer=SimpleNamespace(default_cmpl_tok_params=defaults))
    monkeypatch.setattr(orchestrator, "_get_stage_input_processor", lambda stage_id: processor)
    prompt = {"prompt": "hello"}

    async def process(self, stage_id, **kwargs):
        assert kwargs["prompt"] is prompt
        return "processed"

    monkeypatch.setattr(Orchestrator, "_process_stage_inputs", process)
    assert (
        await orchestrator._process_stage_inputs(
            1 if bypass == "downstream" else 0,
            request_id="r",
            prompt=prompt,
            tokenization_kwargs={"add_special_tokens": False} if bypass == "kwargs" else None,
        )
        == "processed"
    )


@pytest.mark.asyncio
async def test_incremental_tokenization_keeps_upstream_text_length_validation(monkeypatch):
    from vllm.exceptions import VLLMValidationError
    from vllm.renderers.params import TokenizeParams

    from vllm_omni.model_executor.models.qwen3_omni.duplex.incremental_prompt import QwenIncrementalPrompt

    class UnexpectedTokenizer(QwenIncrementalPrompt):
        def tokenize(self, text: str) -> list[int]:
            raise AssertionError("overlong text must be rejected before tokenization")

    orchestrator, _, _, _ = _build(plugin=Qwen3OmniDuplexPlugin(_encode_audio), async_chunk=True)
    orchestrator.request_states["r"] = DuplexOrchestratorRequestState(
        request_id="r", turn_prompt_tokenizer=UnexpectedTokenizer(None)
    )
    processor = SimpleNamespace(
        tokenizer=SimpleNamespace(max_chars_per_token=1),
        renderer=SimpleNamespace(default_cmpl_tok_params=TokenizeParams(max_total_tokens=4)),
    )
    monkeypatch.setattr(orchestrator, "_get_stage_input_processor", lambda stage_id: processor)
    with pytest.raises(VLLMValidationError, match="characters"):
        await orchestrator._process_stage_inputs(0, request_id="r", prompt={"prompt": "too long"})


@pytest.mark.asyncio
@pytest.mark.parametrize("incremental", [False, True])
async def test_turn_plugin_processes_multimodal_prompt_before_stage_submission(monkeypatch, incremental):
    from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens
    from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import Qwen3OmniDuplexPlugin

    plugin = Qwen3OmniDuplexPlugin(_encode_audio)
    plugin.processor = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: "audio prompt")
    if incremental:
        from vllm_omni.model_executor.models.qwen3_omni.duplex.incremental_prompt import QwenIncrementalPrompt

        monkeypatch.setattr(
            plugin,
            "create_turn_prompt_tokenizer",
            lambda tokenizer: QwenIncrementalPrompt(SimpleNamespace(encode=lambda text, **kwargs: [1, 2])),
        )
    orchestrator, clients, rpc_q, _ = _build(plugin=plugin, async_chunk=True)
    seen = []

    def process_inputs(**kwargs):
        seen.append(kwargs)
        return build_engine_core_request_from_tokens(
            request_id=kwargs["request_id"],
            prompt={"prompt_token_ids": [1, 2]},
            params=kwargs["params"],
            model_config=orchestrator.stage_pools[0].stage_vllm_config.model_config,
            resumable=kwargs["resumable"],
        )

    monkeypatch.setattr(
        orchestrator,
        "_get_stage_input_processor",
        lambda stage_id: SimpleNamespace(process_inputs=process_inputs, tokenizer=object() if incremental else None),
    )
    await orchestrator._dispatch_message(
        OpenDuplexSessionMessage(
            control_id="open-qwen",
            session_id=SESSION_ID,
            session_config=DuplexSessionConfig(model="qwen", modalities=["text", "audio"]),
            output_buffer=DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512),
        )
    )
    assert (await rpc_q.get()).ok
    try:
        await _submit(orchestrator, _append_audio())
        assert not clients[0].add_request_calls
        await _submit(orchestrator, commands.Commit(final=True, create_response=True))
        assert len(seen) == 1
        assert seen[0]["prompt"]["multi_modal_data"]["audio"][0][0].shape == (16000,)
        if incremental:
            assert seen[0]["prompt"]["prompt_token_ids"] == [1, 2]
            assert "prompt" not in seen[0]["prompt"]
        submitted = clients[0].add_request_calls[0][0]
        assert submitted.resumable is True
        assert submitted.resume_from_full_prompt is True
        assert orchestrator.request_states[submitted.request_id].streaming.enabled
    finally:
        await _close(orchestrator, rpc_q)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["tokenization", "multimodal"])
@pytest.mark.parametrize("delete_history", [False, True])
async def test_turn_delta_history_fence_covers_input_processing(mocker, phase, delete_history):
    from dataclasses import replace

    from vllm_omni.engine.duplex.contracts import DUPLEX_TURN_DELTA_KEY
    from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError
    from vllm_omni.model_executor.models.qwen3_omni.duplex.incremental_prompt import QwenIncrementalPrompt

    entered = threading.Event()
    release = threading.Event()
    blocking = False

    def pause_worker(at):
        if blocking and at == phase:
            entered.set()
            assert release.wait(10), "test did not release input preprocessing"

    def encode(text, **kwargs):
        pause_worker("tokenization")
        return [11, 12]

    ledger = QwenIncrementalPrompt(SimpleNamespace(all_special_tokens=[], encode=encode))
    plugin = Qwen3OmniDuplexPlugin(_encode_audio)
    plugin.processor = SimpleNamespace()
    mocker.patch.object(plugin, "create_turn_prompt_tokenizer", return_value=ledger)
    orchestrator, clients, rpc_q, _ = _build(plugin=plugin, async_chunk=True)

    def process_inputs(**kwargs):
        pause_worker("multimodal")
        return build_engine_core_request_from_tokens(
            kwargs["request_id"], kwargs["prompt"], kwargs["params"], resumable=kwargs["resumable"]
        )

    mocker.patch.object(
        orchestrator,
        "_get_stage_input_processor",
        return_value=SimpleNamespace(tokenizer=object(), process_inputs=process_inputs),
    )
    mocker.patch.object(orchestrator.stage_pools[0].output_processor, "remove_request", create=True)
    assert (await _open(orchestrator, rpc_q, extra_body={"auto_response": False})).ok
    session = orchestrator.session_manager.get(SESSION_ID)
    assert session is not None
    await _submit(
        orchestrator,
        commands.CreateItem(
            item={
                "id": "old-user",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "old context"}],
            }
        ),
    )
    assert session.history
    context = DuplexStageRequestContext(
        request_id=_stage0_request_id(),
        session_id=SESSION_ID,
        fence=session.fence,
        stage_id=0,
        final_stage_id=0,
        config_generation=0,
        sampling_params=orchestrator.sampling_defaults(),
    )
    orchestrator.ensure_request(context)
    first = DuplexStageSubmission(
        context=context, prompt={"prompt": "first"}, already_submitted=False, resume_from_full_prompt=True
    )
    task = None
    try:
        await orchestrator.submit(first)
        ledger.record_output([31, 99], True)
        await orchestrator.finish_turn(context.request_id)
        state = orchestrator.request_states[context.request_id]
        state.turn_entry_finished = True
        old_prompt = list(ledger._prompt_ids)
        old_output = list(ledger._output_ids)
        delta = replace(
            first,
            prompt={"prompt": "delta", DUPLEX_TURN_DELTA_KEY: True},
            already_submitted=True,
            history_revision=session.history_revision,
        )
        blocking = True
        task = asyncio.create_task(orchestrator.submit(delta))
        assert await asyncio.to_thread(entered.wait, 5)
        if delete_history:
            await _submit(orchestrator, commands.DeleteItem(item_id="old-user"))
            assert session.history_revision != delta.history_revision
        release.set()
        if delete_history:
            with pytest.raises(DuplexInputCapacityError, match="Conversation changed"):
                await task
            assert len(clients[0].add_request_calls) == 1
            assert ledger._prompt_ids == old_prompt and ledger._output_ids == old_output
            assert ledger._finished
            assert state.turn_entry_finished and state.turn_resources_released
            # Rejected preprocessing must not poison the resident's next attempt.
            await orchestrator.submit(replace(first, prompt={"prompt": "rebuilt"}, already_submitted=True))
            assert len(clients[0].add_request_calls) == 2
            assert clients[0].add_request_calls[-1][0].append_prefix_length is None
        else:
            await task
            assert len(clients[0].add_request_calls) == 2
            assert clients[0].add_request_calls[-1][0].append_prefix_length == len(old_prompt) + len(old_output) - 1
    finally:
        release.set()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        await _close(orchestrator, rpc_q)


@pytest.mark.asyncio
async def test_sentence_partial_does_not_legacy_forward_the_full_stage_output() -> None:
    from vllm_omni.engine.duplex.plugin import PartialStageForward

    orchestrator, *_ = _build(stages=4)
    forwarded: list[object] = []

    async def record_forward(req_id, stage_id, output, req_state, **kwargs):
        del req_id, stage_id, req_state, kwargs
        forwarded.append(output)

    async def no_intercept(*args, **kwargs):
        del args, kwargs
        return False

    orchestrator._forward_to_next_stage = record_forward  # type: ignore[method-assign]
    orchestrator._intercept_stage_output = no_intercept  # type: ignore[method-assign]
    orchestrator.async_chunk = True
    orchestrator._stage_receives_async_chunks = lambda stage_id: False  # type: ignore[method-assign]

    full = _StageView(request_id="r", finished=True, text="FULL")
    chunk = _StageView(request_id="r", finished=True, text="CHUNK")
    req_state = DuplexOrchestratorRequestState(
        request_id="r",
        final_stage_id=3,
        session_owned=True,
        sampling_params_list=[_SamplingStub() for _ in range(4)],
    )
    orchestrator.plugin.plan_partial_stage_output = lambda *args, **kwargs: PartialStageForward(  # type: ignore[method-assign]
        output=chunk, is_final_update=True
    )
    orchestrator.plugin.partial_stage_followup = lambda *args, **kwargs: None  # type: ignore[method-assign]

    await orchestrator._route_output(1, 0, full, req_state, None)

    assert forwarded == [chunk]
    assert req_state.skip_legacy_stage_forward is False

    forwarded.clear()
    orchestrator.plugin.plan_partial_stage_output = lambda *args, **kwargs: None  # type: ignore[method-assign]
    await orchestrator._route_output(1, 0, full, req_state, None)

    assert forwarded == [full]


@pytest.mark.asyncio
async def test_cross_stage_partial_keeps_legacy_and_forwards_from_source() -> None:
    from vllm_omni.engine.duplex.plugin import PartialStageForward

    orchestrator, *_ = _build(stages=4, replicas=2)
    forwarded: list[tuple[int, object, int | None]] = []

    async def record_forward(req_id, stage_id, output, req_state, *, src_replica_id=None, **kwargs):
        del req_id, req_state, kwargs
        forwarded.append((stage_id, output, src_replica_id))

    async def no_intercept(*args, **kwargs):
        del args, kwargs
        return False

    orchestrator._forward_to_next_stage = record_forward  # type: ignore[method-assign]
    orchestrator._intercept_stage_output = no_intercept  # type: ignore[method-assign]
    orchestrator.async_chunk = True
    orchestrator._stage_receives_async_chunks = lambda stage_id: False  # type: ignore[method-assign]

    full = _StageView(request_id="r", finished=True, text="CODEC")
    chunk = _StageView(request_id="r", finished=False, text="关火。")
    close = _StageView(request_id="r", finished=True, text="")
    req_state = DuplexOrchestratorRequestState(
        request_id="r",
        final_stage_id=3,
        session_owned=True,
        sampling_params_list=[_SamplingStub() for _ in range(4)],
    )
    orchestrator.stage_pools[0].bind_request_to_replica("r", 0)
    orchestrator.stage_pools[1].bind_request_to_replica("r", 1)
    orchestrator.plugin.plan_partial_stage_output = lambda *args, **kwargs: PartialStageForward(  # type: ignore[method-assign]
        output=chunk,
        is_final_update=False,
        source_stage_id=0,
    )
    orchestrator.plugin.partial_stage_followup = lambda *args, **kwargs: PartialStageForward(  # type: ignore[method-assign]
        output=close,
        is_final_update=True,
        close_only=True,
        source_stage_id=0,
    )

    await orchestrator._route_output(1, 1, full, req_state, None)

    assert forwarded == [(1, full, 1), (0, chunk, 0), (0, close, 0)]
    assert req_state.skip_legacy_stage_forward is False


@pytest.mark.asyncio
async def test_stage_work_reaches_the_ledger_before_any_session_output() -> None:
    orchestrator, _, rpc_q, _ = _build(stages=2, runtime_config=DuplexSessionRuntimeConfig(collect_stats=True))
    try:
        assert (await _open(orchestrator, rpc_q)).ok
        ledger = orchestrator.session_manager.get(SESSION_ID).perf
        assert ledger is not None
        ledger.open_chunk(epoch=0, seq=1, turn_id=0, turn_seq=1, submitted_ns=ledger.opened_at_ns)
        state = orchestrator.request_states[_stage0_request_id()]
        start = ledger.opened_at_ns + 5
        # A step that produces no session output (e.g. a forwarded Talker step).
        orchestrator._collect_duplex_stage_work(1, SimpleNamespace(stage_work=[[0, 1, start, 10]]), state)
        (turn,) = ledger.snapshot()["turns"]
        assert turn["chunks"][0]["stage_work"] == [{"stage_id": 1, "spans": [[5, 10]]}]
        # The next session output of that stage still marks the chunk handled.
        assert orchestrator._take_perf_chunks(state, 1) == {(0, 1)}
        assert orchestrator._take_perf_chunks(state, 0) == frozenset()
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("buffer", [None, {"payload": [1]}, {"duplex": {"epoch": 0, "seq": 1}}])
async def test_stage_work_chunk_reaches_forwarded_prompts_without_a_duplex_envelope(buffer) -> None:
    from copy import deepcopy

    from vllm_omni.core.sched.duplex_stage_work import perf_chunk_from_buffer

    orchestrator, _, rpc_q, _ = _build(stages=2, runtime_config=DuplexSessionRuntimeConfig(collect_stats=True))
    try:
        assert (await _open(orchestrator, rpc_q)).ok
        state = orchestrator.request_states[_stage0_request_id()]
        state.stage_output_chunks[0] = (0, 1)
        original: dict[str, Any] = {"prompt_token_ids": [1]}
        if buffer is not None:
            original["model_intermediate_buffer"] = deepcopy(buffer)
        inputs = [deepcopy(original)]
        orchestrator._annotate_next_stage_inputs(0, state, inputs)
        assert perf_chunk_from_buffer(inputs[0].get("model_intermediate_buffer")) == (0, 1)
        if buffer is not None:
            for key, value in buffer.items():
                if key == "duplex":
                    assert inputs[0]["model_intermediate_buffer"][key].items() >= value.items()
                else:
                    assert inputs[0]["model_intermediate_buffer"][key] == value
    finally:
        await orchestrator.session_manager.shutdown()


def test_default_plugin_declares_no_draining_stages() -> None:
    plugin = MiniCPMO45DuplexPlugin(_encode_audio)
    assert plugin.draining_stage_ids(stage_count=4) == frozenset()


def _placement_config(**kwargs) -> DuplexSessionRuntimeConfig:
    return DuplexSessionRuntimeConfig(
        replica_policy="least_sessions", max_sessions=8, max_sessions_per_replica=2, **kwargs
    )


@pytest.mark.parametrize("groups", [None, [{0: 0}, {0: 1}]], ids=["implicit", "explicit"])
@pytest.mark.asyncio
async def test_least_sessions_skips_replica_that_exited_before_ready(groups) -> None:
    # StageRuntime leaves a hole for replica 0 when it exits before READY.
    survivor = FakeStageClient(final_output=True)
    pool = StagePool(
        0,
        [None, survivor],
        output_processor=FakeOutputProcessor(),
        stage_vllm_config=_stage_configs(1)[0],
    )
    orchestrator = DuplexOrchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[stage_metadata_for_client(0, pool.stage_client)],
        plugin=MiniCPMO45DuplexPlugin(_encode_audio),
        duplex_session_config=_placement_config(replica_groups=groups),
    )
    try:
        assert (await _open(orchestrator, orchestrator.rpc_async_queue)).ok
        await _submit(orchestrator, _append_audio())
        assert survivor.add_request_calls
        request = survivor.add_request_calls[0][0]
        assert request.request_id == _stage0_request_id()
        assert pool.get_bound_replica_id(request.request_id) == 1
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("groups", [None, [{0: 0, 1: 0}, {0: 1, 1: 1}]], ids=["implicit", "explicit"])
async def test_crossed_startup_failures_respect_session_groups(groups) -> None:
    pools = [StagePool(0, [None, FakeStageClient()]), StagePool(1, [FakeStageClient(final_output=True), None])]
    rpc: asyncio.Queue[DuplexControlResultMessage] = asyncio.Queue()
    orchestrator = DuplexOrchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=rpc,
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
        plugin=MiniCPMO45DuplexPlugin(_encode_audio),
        duplex_session_config=_placement_config(replica_groups=groups),
    )
    try:
        result = await _open(orchestrator, rpc)
        if groups is None:
            assert result.ok
            assert [orchestrator.replica_placement.route(SESSION_ID, stage) for stage in (0, 1)] == [1, 0]
        else:
            assert not result.ok and result.error_code == "replica_unavailable"
            assert not result.error_retryable
            snapshot = orchestrator.replica_placement.snapshot()
            assert snapshot["groups"] == groups
            assert not snapshot["sessions"]
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_payload_sender_info_binds_from_explicit_session_state(monkeypatch) -> None:
    orchestrator, _, rpc_q, _ = _build(replicas=2, runtime_config=_placement_config(replica_groups=[{0: 1}, {0: 0}]))
    pool = orchestrator.stage_pools[0]
    for replica, client in enumerate(pool.clients):
        client.get_payload_sender_info = lambda r=replica: {"replica": r}
    try:
        assert (await _open(orchestrator, rpc_q)).ok
        request_id = _stage0_request_id()
        state = orchestrator.request_states[request_id]
        assert pool.get_bound_replica_id(request_id) is None
        with monkeypatch.context() as patch:
            patch.delattr(orchestrator, "request_states")
            assert orchestrator._build_payload_sender_info(0, request_id=request_id) == {"replica": 0}
            assert pool.get_bound_replica_id(request_id) is None
            sender_info = orchestrator._build_payload_sender_info(0, request_id=request_id, req_state=state)
        assert sender_info == {"replica": 1}
        assert pool.get_bound_replica_id(request_id) == 1
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_session_group_pins_initial_update_forward_prewarm_and_new_epoch(monkeypatch) -> None:
    config = _placement_config(replica_groups=[{0: 1, 1: 0, 2: 1}, {0: 0, 1: 1, 2: 0}])
    orchestrator, _, rpc_q, _ = _build(stages=3, replicas=2, runtime_config=config)
    pools = orchestrator.stage_pools
    orchestrator.async_chunk = True
    monkeypatch.setattr(orchestrator, "_stage_receives_async_chunks", lambda stage: stage == 2)
    for stage, pool in enumerate(pools):
        for replica, client in enumerate(pool.clients):
            client.next_inputs = [{"prompt_token_ids": [1, 2]}]
            client.get_payload_sender_info = lambda s=stage, r=replica: {"stage": s, "replica": r}
    try:
        assert (await _open(orchestrator, rpc_q)).ok
        placement = orchestrator.replica_placement
        before = placement.snapshot()["reserved"]
        # Opening reserves capacity without adding session placeholders to a pool.
        assert all(not pool._request_bindings for pool in pools)
        await _submit(orchestrator, _append_audio())
        request_id = _stage0_request_id()
        state = orchestrator.request_states[request_id]
        codec_request = pools[2].clients[1].add_request_calls[0][0]
        # Stage 1 has not submitted yet, but its sender endpoint is already pinned.
        assert not pools[1].clients[0].add_request_calls
        assert codec_request.payload_sender_info == {"stage": 1, "replica": 0}
        await orchestrator._forward_to_next_stage(
            request_id, 0, SimpleNamespace(request_id=request_id), state, is_streaming_session=True
        )
        await _submit(orchestrator, _append_audio())
        assert len(pools[0].clients[1].add_request_calls) == 2
        assert pools[1].clients[0].add_request_calls
        for stage, replica in {0: 1, 1: 0, 2: 1}.items():
            assert pools[stage].get_bound_replica_id(request_id) == replica
            assert not pools[stage].clients[1 - replica].add_request_calls
        await _submit(orchestrator, commands.CancelInput())
        assert request_id not in orchestrator.request_states
        assert placement.snapshot()["reserved"] == before
        await _submit(orchestrator, _append_audio())
        new_id = _stage0_request_id(epoch=1)
        assert pools[0].get_bound_replica_id(new_id) == 1
        assert pools[2].get_bound_replica_id(new_id) == 1
        await _close(orchestrator, rpc_q)
        assert all(value == 0 for value in placement.snapshot()["reserved"].values())
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_turn_requests_keep_the_session_replica_before_prompt_processing(monkeypatch) -> None:
    from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens

    plugin = Qwen3OmniDuplexPlugin(_encode_audio)
    plugin.processor = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: "audio prompt")
    orchestrator, _, rpc_q, _ = _build(
        replicas=2,
        runtime_config=_placement_config(replica_groups=[{0: 1}, {0: 0}]),
        plugin=plugin,
    )
    pool = orchestrator.stage_pools[0]
    processed_ids = []

    def process_inputs(**kwargs):
        request_id = kwargs["request_id"]
        assert pool.get_bound_replica_id(request_id) == 1
        assert orchestrator._stage_input_submission_locks[0].locked()
        processed_ids.append(request_id)
        return build_engine_core_request_from_tokens(
            request_id=request_id,
            prompt={"prompt_token_ids": [1, 2]},
            params=kwargs["params"],
            model_config=pool.stage_vllm_config.model_config,
            resumable=False,
        )

    monkeypatch.setattr(
        orchestrator, "_get_stage_input_processor", lambda stage: SimpleNamespace(process_inputs=process_inputs)
    )
    try:
        assert (await _open(orchestrator, rpc_q, extra_body={"auto_response": False})).ok
        session = orchestrator.session_manager.get(SESSION_ID)
        for _ in range(2):
            await _submit(orchestrator, _append_audio())
            await _submit(orchestrator, commands.Commit(final=True, create_response=True))
            request_id = pool.clients[1].add_request_calls[-1][0].request_id
            state = orchestrator.request_states[request_id]
            output = SimpleNamespace(
                request_id=request_id,
                finished=True,
                outputs=[SimpleNamespace(text="done", token_ids=[], multimodal_output={})],
                multimodal_output={},
            )
            await orchestrator._intercept_stage_output(0, 1, output, state, None, None)
            await _settle(orchestrator)
            assert session.active_response_id is None
        assert len(set(processed_ids)) == 2
        assert not pool.clients[0].add_request_calls
        assert orchestrator.replica_placement.snapshot()["sessions"] == {SESSION_ID: 0}
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("preselected", [False, True])
async def test_session_replica_scopes_multimodal_cache_before_processing(monkeypatch, preselected) -> None:
    from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens

    orchestrator, _, rpc_q, _ = _build(replicas=2, runtime_config=_placement_config())
    processed = []
    scope_calls = []
    loop_thread_id = threading.get_ident()
    scope_prompt = orchestrator._scope_stage_mm_cache_to_replica

    def scope_inputs(stage_id, prompt, replica_id):
        assert threading.get_ident() != loop_thread_id
        scope_calls.append((stage_id, replica_id))
        return scope_prompt(stage_id, prompt, replica_id)

    def process_inputs(**kwargs):
        assert threading.get_ident() != loop_thread_id
        processed.append(kwargs["prompt"])
        return build_engine_core_request_from_tokens(
            request_id=kwargs["request_id"], prompt={"prompt_token_ids": [1]}, params=kwargs["params"]
        )

    monkeypatch.setattr(
        orchestrator, "_get_stage_input_processor", lambda stage: SimpleNamespace(process_inputs=process_inputs)
    )
    monkeypatch.setattr(orchestrator, "_scope_stage_mm_cache_to_replica", scope_inputs)
    prompt = {"prompt": "image", "multi_modal_data": {"image": object()}, "multi_modal_uuids": {"image": ["same"]}}
    try:
        for session_id in (SESSION_ID, "other"):
            assert (await _open(orchestrator, rpc_q, session_id=session_id)).ok
            request_id = duplex_resource_request_id(DuplexFence(session_id), "stage0")
            state = orchestrator.request_states[request_id]
            replica_id = orchestrator._session_route(0, state)
            orchestrator.stage_pools[0].bind_request_to_replica(request_id, replica_id)
            kwargs = {"replica_id": replica_id} if preselected else {}
            await orchestrator._build_next_stage_request(request_id, 0, prompt, state.sampling_params_list[0], **kwargs)
        assert scope_calls == [(0, 0), (0, 1)]
        assert [item["multi_modal_uuids"]["image"] for item in processed] == [
            ["stage0:rep0:same"],
            ["stage0:rep1:same"],
        ]
        assert prompt["multi_modal_uuids"] == {"image": ["same"]}
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_derived_companion_uses_session_pin_even_without_parent_request_binding() -> None:
    from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens

    orchestrator, _, rpc_q, _ = _build(replicas=2, runtime_config=_placement_config(replica_groups=[{0: 1}, {0: 0}]))
    try:
        assert (await _open(orchestrator, rpc_q)).ok
        parent_id = _stage0_request_id()
        state = orchestrator.request_states[parent_id]
        prompt = build_engine_core_request_from_tokens(
            request_id="companion", prompt={"prompt_token_ids": [1]}, params=state.sampling_params_list[0]
        )
        await orchestrator._handle_add_companion(
            AddCompanionRequestMessage(
                companion_id="companion",
                parent_id=parent_id,
                role="uncond",
                prompt=prompt,
                companion_prompt_text=None,
                sampling_params_list=state.sampling_params_list,
            )
        )
        pool = orchestrator.stage_pools[0]
        assert pool.get_bound_replica_id("companion") == 1
        assert not pool.clients[0].add_request_calls
        assert pool.clients[1].add_request_calls[0][0] is prompt
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_stage", [0, 1])
async def test_failed_initial_submit_evicts_session_replica_after_binding_rollback(monkeypatch, failing_stage) -> None:
    orchestrator, _, rpc_q, _ = _build(stages=2, replicas=2, runtime_config=_placement_config())
    orchestrator.async_chunk = True
    monkeypatch.setattr(orchestrator, "_stage_receives_async_chunks", lambda stage: True)

    async def fail_add(*args, **kwargs):
        raise EngineDeadError("failed initial ADD")

    monkeypatch.setattr(orchestrator.stage_pools[failing_stage].clients[0], "add_request_async", fail_add)
    try:
        for session_id in (SESSION_ID, "healthy", "idle"):
            assert (await _open(orchestrator, rpc_q, session_id=session_id)).ok
        await _submit(orchestrator, _append_audio())
        manager = orchestrator.session_manager
        await asyncio.wait_for(asyncio.gather(*tuple(manager._dispatched_control_tasks)), timeout=1)
        await asyncio.wait_for(manager.reap_expired(), timeout=1)
        assert not manager._closing
        assert orchestrator.replica_placement.snapshot()["sessions"] == {"healthy": 3}
        assert set(orchestrator.session_manager.runners) == {"healthy"}
        assert not orchestrator.stage_pools[failing_stage].is_replica_available(0)
        assert (failing_stage, 0) in orchestrator.replica_placement.snapshot()["unavailable"]
    finally:
        await orchestrator.session_manager.shutdown()


def _enable_managed_windows(orchestrator, mocker):
    pool = orchestrator.stage_pools[0]
    pool.stage_vllm_config.model_config.scheduler_window_policy = (
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv.MiniCPMO45SchedulerWindowPolicy"
    )
    for client in pool.clients:
        client.resources = SimpleNamespace(engine_manager=object())
        client.call_utility_async = mocker.AsyncMock()
    return pool


@pytest.mark.asyncio
async def test_sage_uses_its_stage0_route_without_a_window_replay_lease(mocker):
    from vllm_omni.model_executor.models.sage_interaction.duplex.plugin import SageInteractionDuplexPlugin

    orchestrator, _, rpc_q, _ = _build(stages=3, replicas=2, plugin=SageInteractionDuplexPlugin(_encode_audio))
    pool = _enable_managed_windows(orchestrator, mocker)
    try:
        assert (await _open(orchestrator, rpc_q)).ok
        await _submit(orchestrator, _append_audio())
        (submitted,) = [args[0] for client in pool.clients for args in client.add_request_calls]
        duplex = submitted.model_intermediate_buffer["duplex"]
        assert duplex["session_window_replay"] is False
        assert "session_window_owned" not in duplex
        assert SESSION_ID not in orchestrator._window_replicas
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_managed_window_follows_cancelled_epoch_and_releases_both_copies(mocker):
    orchestrator, _, rpc_q, _ = _build(stages=2, replicas=2)
    pool = _enable_managed_windows(orchestrator, mocker)
    try:
        assert (await _open(orchestrator, rpc_q)).ok
        await _submit(orchestrator, _append_audio())
        index, owner = orchestrator._window_replicas[SESSION_ID]
        first = _stage0_request_id()
        await orchestrator._intercept_stage_output(
            1, 0, _tts_output(first), orchestrator.request_states[first], None, None
        )
        await _settle(orchestrator)
        session = orchestrator.session_manager.get(SESSION_ID)
        assert session.active_response_id
        await _submit(orchestrator, commands.CancelInput())
        await _submit(orchestrator, _append_audio())
        second = _stage0_request_id(1)
        assert [args[0].request_id for args in owner.add_request_calls] == [first, second]
        assert all(
            args[0].model_intermediate_buffer["duplex"]["session_window_owned"] for args in owner.add_request_calls
        )
        assert not pool.clients[1 - index].add_request_calls

        policy = MiniCPMO45SchedulerWindowPolicy()
        policy.carry = MiniCPMO45CarriedWindows()
        policy.carry.windows.update({SESSION_ID: {}, "sibling": {}})
        helper = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
        sibling_req = duplex_resource_request_id(DuplexFence("sibling"), "stage0")
        helper._replay_sources = {SESSION_ID: first, "sibling": sibling_req}
        helper._replay_windows = {first: object(), second: object(), sibling_req: object()}
        helper._handed_window_units = {}
        helper._carried_window_units = {}
        model = MiniCPMO45OmniForConditionalGeneration.__new__(MiniCPMO45OmniForConditionalGeneration)
        model._minicpmo45_duplex_data_plane_helper = helper
        worker = SimpleNamespace(model_runner=SimpleNamespace(get_model=lambda: model))
        core = StageEngineCoreProc.__new__(StageEngineCoreProc)
        core.scheduler = SimpleNamespace(_window_policy=policy)
        core.model_executor = SimpleNamespace(collective_rpc=lambda fn, args: [fn(worker, *args)])

        # Replace transport only: dispatch the actual utility method on the core.
        def utility(method, *args):
            return getattr(core, method)(*args)

        owner.call_utility_async.side_effect = utility
        assert (await _close(orchestrator, rpc_q)).ok
        owner.call_utility_async.assert_any_await("omni_release_session_window", SESSION_ID)
        assert set(policy.carry.windows) == set(helper._replay_sources) == {"sibling"}
        assert set(helper._replay_windows) == {sibling_req}
        assert SESSION_ID not in orchestrator._window_replicas
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_dies", [False, True])
async def test_managed_window_release_timeout_and_owner_retirement(mocker, monkeypatch, owner_dies):
    orchestrator, _, rpc_q, _ = _build(replicas=2, runtime_config=_placement_config(replica_groups=[{0: 0}, {0: 1}]))
    pool = _enable_managed_windows(orchestrator, mocker)
    ack = asyncio.Event()

    async def delayed_release(method, *args):
        if method == "omni_release_session_window":
            await ack.wait()

    try:
        manager = orchestrator.session_manager
        assert (await _open(orchestrator, rpc_q)).ok
        assert (await _open(orchestrator, rpc_q, session_id="healthy")).ok
        await _submit(orchestrator, _append_audio())
        await _submit(orchestrator, _append_audio(), session_id="healthy")
        index, owner = orchestrator._window_replicas[SESSION_ID]
        owner.call_utility_async.side_effect = delayed_release
        monkeypatch.setattr(pool, "RELEASE_RPC_TIMEOUT_S", 0.02)
        assert (await _close(orchestrator, rpc_q)).ok
        assert SESSION_ID in manager._closing
        assert SESSION_ID in orchestrator.replica_placement.snapshot()["sessions"]
        pending = orchestrator._window_releases[SESSION_ID]
        if owner_dies:
            await orchestrator._handle_dead_replica(0, index, EngineDeadError("owner died during close"))
        else:
            ack.set()
        await manager.reap_expired()
        done, _ = await asyncio.wait((pending,), timeout=1)
        assert pending in done and pending.cancelled() == owner_dies
        assert SESSION_ID not in manager._closing
        assert SESSION_ID not in orchestrator._window_releases
        assert SESSION_ID not in orchestrator._window_replicas
        assert set(orchestrator.replica_placement.snapshot()["sessions"]) == {"healthy"}
        assert [call.args for call in owner.call_utility_async.await_args_list].count(
            ("omni_release_session_window", SESSION_ID)
        ) == 1
        await _submit(orchestrator, _append_audio(), session_id="healthy")
        assert "healthy" in manager.runners
    finally:
        ack.set()
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_managed_window_owner_failure_expires_only_its_session(mocker):
    # Legacy placement has no session reservation to identify the failed owner.
    orchestrator, _, rpc_q, output_q = _build(replicas=2, runtime_config=DuplexSessionRuntimeConfig(max_sessions=2))
    pool = _enable_managed_windows(orchestrator, mocker)
    buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
    try:
        assert (await _open(orchestrator, rpc_q, output_buffer=buffer)).ok
        assert (await _open(orchestrator, rpc_q, session_id="healthy")).ok
        await _submit(orchestrator, _append_audio())
        await _submit(orchestrator, _append_audio(), session_id="healthy")
        index, owner = orchestrator._window_replicas[SESSION_ID]
        healthy_owner = orchestrator._window_replicas["healthy"]
        assert healthy_owner[0] != index
        await orchestrator._handle_dead_replica(0, index, EngineDeadError("window owner failed"))
        await _settle(orchestrator)
        await orchestrator.session_manager.reap_expired()
        assert set(orchestrator.session_manager.runners) == {"healthy"}
        assert orchestrator._window_replicas == {"healthy": healthy_owner}
        assert not pool.is_replica_available(index)
        events = [await buffer.get() for _ in range(buffer.pending_events)]
        while not output_q.empty():
            message = output_q.get_nowait()
            if isinstance(message, DuplexSessionEventMessage):
                events.append(message.event)
        assert any(event.type == "error" and event.code == "replica_unavailable" for event in events)
        assert sum(event.type == "session.expired" and event.session_id == SESSION_ID for event in events) == 1
        assert ("omni_release_session_window", SESSION_ID) not in [
            call.args for call in owner.call_utility_async.await_args_list
        ]
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_replica_failure_closes_active_and_idle_owners_only() -> None:
    orchestrator, _, rpc_q, output_q = _build(stages=2, replicas=2, runtime_config=_placement_config())
    buffers = {}
    try:
        for session_id in (SESSION_ID, "healthy", "idle"):
            buffers[session_id] = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
            assert (await _open(orchestrator, rpc_q, session_id=session_id, output_buffer=buffers[session_id])).ok
        await _submit(orchestrator, _append_audio())
        # No owner has submitted anything to stage 1; request-only failure scans miss them.
        await orchestrator._handle_dead_replica(1, 0, EngineDeadError("test replica death"))
        await _settle(orchestrator)
        manager = orchestrator.session_manager
        await asyncio.wait_for(asyncio.gather(*tuple(manager._dispatched_control_tasks)), timeout=1)
        await asyncio.wait_for(manager.reap_expired(), timeout=1)
        assert not manager._closing
        assert orchestrator.replica_placement.snapshot()["sessions"] == {"healthy": 3}
        assert set(orchestrator.session_manager.runners) == {"healthy"}
        terminal_events = [output_q.get_nowait().event for _ in range(output_q.qsize())]
        for session_id in (SESSION_ID, "idle"):
            events = [await buffers[session_id].get() for _ in range(buffers[session_id].pending_events)]
            events.extend(event for event in terminal_events if event.session_id == session_id)
            errors = [event for event in events if event.type == "error"]
            assert any(event.code == "replica_unavailable" for event in errors)
            assert events[-1].type == "session.expired"
        healthy_events = [await buffers["healthy"].get() for _ in range(buffers["healthy"].pending_events)]
        assert not any(event.type in {"error", "session.expired"} for event in healthy_events)
        assert (await _open(orchestrator, rpc_q, session_id="replacement")).ok
        assert orchestrator.replica_placement.route("replacement", 1) == 1
        result = await _open(orchestrator, rpc_q, session_id="overflow")
        assert not result.ok and result.error_code == "resource_exhausted"
        assert "replica_capacity_exhausted" in result.error_message
        # Surviving sessions can still submit through their original group.
        session = orchestrator.session_manager.get("healthy")
        context = orchestrator.session_manager.ensure_stage_request(session, stage_id=0)
        state = orchestrator.request_states[context.request_id]
        assert orchestrator._session_route(0, state) == 1
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_membership_detach_closes_active_and_idle_sessions_and_preserves_healthy_routing(monkeypatch) -> None:
    orchestrator, _, rpc_q, output_q = _build(
        replicas=2, runtime_config=_placement_config(replica_groups=[{0: 0}, {0: 1}])
    )
    pool = orchestrator.stage_pools[0]
    addresses = ("tcp://replica-0", "tcp://replica-1")
    replicas = [SimpleNamespace(input_addr=address, status=ReplicaStatus.UP) for address in addresses]
    for replica_id, address in enumerate(addresses):
        pool.add_client(address, pool.clients[replica_id], replica_id=replica_id)

    hub = SimpleNamespace(
        get_replicas_for_stage=lambda _stage_id: SimpleNamespace(replicas=replicas),
        close=lambda: None,
    )
    monkeypatch.setattr("vllm_omni.engine.membership_controller.OmniCoordClientForHub", lambda _address: hub)
    controller = MembershipController(
        stage_pools=[pool],
        coordinator_pub_address="tcp://127.0.0.1:12345",
        load_balancer_factory=RoundRobinBalancer,
        remote_replica_factory=lambda _stage_id, _replica_id: FakeStageClient(),
    )

    async def cleanup(request_ids: list[str]) -> None:
        await orchestrator._cleanup_request_ids(request_ids, abort=True, trace_error="replica_removed")

    controller.install_membership_handlers(
        output_queue=output_q,
        cleanup_callback=cleanup,
        replica_removed_callback=orchestrator._handle_replica_removed,
    )
    buffers = {}
    try:
        for session_id in (SESSION_ID, "healthy", "idle"):
            buffers[session_id] = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
            assert (await _open(orchestrator, rpc_q, session_id=session_id, output_buffer=buffers[session_id])).ok
        placement = orchestrator.replica_placement
        assert placement.snapshot()["sessions"] == {SESSION_ID: 0, "healthy": 1, "idle": 0}

        await _submit(orchestrator, _append_audio())
        request_id = _stage0_request_id()
        assert pool.get_bound_replica_id(request_id) == 0
        replicas[0].status = ReplicaStatus.DOWN
        await controller.handle_unregister(0, addresses[0])
        await _settle(orchestrator)

        manager = orchestrator.session_manager
        await asyncio.wait_for(asyncio.gather(*tuple(manager._dispatched_control_tasks)), timeout=1)
        await asyncio.wait_for(manager.reap_expired(), timeout=1)
        assert placement.snapshot()["sessions"] == {"healthy": 1}
        assert placement.snapshot()["reserved"] == {(0, 0): 0, (0, 1): 1}
        assert set(manager.runners) == {"healthy"}
        assert pool.get_bound_replica_id(request_id) is None
        assert request_id not in orchestrator.request_states
        assert not pool.is_replica_available(0)

        messages = [output_q.get_nowait() for _ in range(output_q.qsize())]
        assert any(isinstance(message, ErrorMessage) and message.request_id == request_id for message in messages)
        for session_id in (SESSION_ID, "idle"):
            events = [await buffers[session_id].get() for _ in range(buffers[session_id].pending_events)]
            events.extend(
                message.event
                for message in messages
                if isinstance(message, DuplexSessionEventMessage) and message.event.session_id == session_id
            )
            assert any(event.type == "error" and event.code == "replica_unavailable" for event in events)
            assert events[-1].type == "session.expired"

        await _submit(orchestrator, _append_audio(), session_id="healthy")
        healthy_request_id = duplex_resource_request_id(DuplexFence("healthy", epoch=0), "stage0")
        assert pool.get_bound_replica_id(healthy_request_id) == 1
        assert pool.clients[1].add_request_calls
    finally:
        controller.shutdown()
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_dynamic_replica_death_is_tolerated_without_a_placement_lookup() -> None:
    """A replica attached after startup has no group; its death must not raise."""
    orchestrator, _, rpc_q, _ = _build(stages=1, replicas=1, runtime_config=_placement_config())
    try:
        assert (await _open(orchestrator, rpc_q)).ok
        await orchestrator._on_replica_removed(0, 7)
        await _settle(orchestrator)
        assert orchestrator.replica_placement.snapshot()["sessions"] == {SESSION_ID: 0}
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_legacy_session_open_keeps_request_round_robin_and_has_no_placement() -> None:
    orchestrator, _, rpc_q, _ = _build(replicas=2)
    try:
        assert orchestrator.replica_placement is None
        assert (await _open(orchestrator, rpc_q)).ok
        pool = orchestrator.stage_pools[0]
        assert not pool._request_bindings
        assert pool.select_replica_id("ordinary-first") == 0
        await _submit(orchestrator, _append_audio())
        assert pool.get_bound_replica_id(_stage0_request_id()) == 1
        assert pool.select_replica_id("ordinary-second") == 0
    finally:
        await orchestrator.session_manager.shutdown()


def _distributed_pools(*, replicas: int, hook: str):
    pools = _build_stage_pools(
        [[FakeStageClient() for _ in range(replicas)]],
        stage_vllm_configs=_stage_configs(1),
    )
    kwargs: dict[str, object] = {}
    if hook == "hub":
        pools[0].attach_hub(SimpleNamespace())
    elif hook == "lb":
        pools[0].attach_load_balancer(SimpleNamespace())
    else:
        kwargs["membership_controller"] = SimpleNamespace()
    return pools, kwargs


def _make_distributed_orchestrator(pools, kwargs, runtime_config):
    return DuplexOrchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
        plugin=MiniCPMO45DuplexPlugin(_encode_audio),
        duplex_session_config=runtime_config,
        **kwargs,
    )


@pytest.mark.parametrize("distributed_hook", ["hub", "lb", "membership"])
def test_least_sessions_accepts_distributed_single_replica_without_groups(distributed_hook) -> None:
    """One replica per stage: every id is 0, so the derived group map is stable."""
    pools, kwargs = _distributed_pools(replicas=1, hook=distributed_hook)
    orchestrator = _make_distributed_orchestrator(pools, kwargs, _placement_config())
    assert orchestrator.replica_placement is not None
    assert orchestrator.replica_placement.owned_group_count == 1


@pytest.mark.parametrize("distributed_hook", ["hub", "lb", "membership"])
def test_least_sessions_accepts_distributed_multi_replica_without_groups(distributed_hook) -> None:
    """Equal-count stages can derive groups in distributed mode too."""
    pools, kwargs = _distributed_pools(replicas=2, hook=distributed_hook)
    orchestrator = _make_distributed_orchestrator(pools, kwargs, _placement_config())
    assert orchestrator.replica_placement is not None
    assert orchestrator.replica_placement.owned_group_count == 2


@pytest.mark.parametrize("distributed_hook", ["hub", "lb", "membership"])
def test_least_sessions_accepts_distributed_multi_replica_with_groups(distributed_hook) -> None:
    pools, kwargs = _distributed_pools(replicas=2, hook=distributed_hook)
    orchestrator = _make_distributed_orchestrator(
        pools,
        kwargs,
        _placement_config(replica_groups=[{0: 0}, {0: 1}]),
    )
    assert orchestrator.replica_placement is not None
    assert orchestrator.replica_placement.owned_group_count == 2


def test_orchestrator_validates_groups_against_actual_stage_pools() -> None:
    with pytest.raises(ValueError, match="must cover every replica"):
        _build(stages=2, replicas=2, runtime_config=_placement_config(replica_groups=[{0: 0, 1: 0}]))


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend_index", range(4))
async def test_frontend_reserves_only_owned_groups_with_local_admission_budget(frontend_index) -> None:
    config = DuplexSessionRuntimeConfig(
        replica_policy="least_sessions",
        max_sessions=11,
        max_sessions_per_replica=2,
        replica_groups=[{0: replica, 1: replica} for replica in range(8)],
    )
    orchestrator, _, rpc_q, _ = _build(
        stages=2, replicas=8, runtime_config=config, frontend_count=4, frontend_index=frontend_index
    )
    owned = {frontend_index, frontend_index + 4}
    limit = 3 if frontend_index < 3 else 2
    try:
        assert orchestrator.session_manager.admission_limit == limit
        assert config.max_sessions == 11 and config.worker_max_sessions == 2
        assert all(pool.num_replicas == 8 for pool in orchestrator.stage_pools), "all replicas remain attached"
        for index in range(limit):
            session_id = f"s{index}"
            assert (await _open(orchestrator, rpc_q, session_id=session_id)).ok
            for stage in range(2):
                assert orchestrator.replica_placement.route(session_id, stage) in owned
        rejected = await _open(orchestrator, rpc_q, session_id="full")
        assert rejected.error_code == "resource_exhausted" and rejected.error_retryable
        assert f"limit={limit}" in rejected.error_message
        # Death notifications arrive on non-owner connections too.
        await orchestrator._handle_dead_replica(1, (frontend_index + 1) % 4, EngineDeadError("non-owner"))
        assert len(orchestrator.session_manager.runners) == limit
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_multi_frontend_initial_update_and_prewarm_use_owned_replica(monkeypatch) -> None:
    orchestrator, _, rpc_q, _ = _build(
        stages=2,
        replicas=4,
        runtime_config=_placement_config(replica_groups=[{0: replica, 1: replica} for replica in range(4)]),
        frontend_count=2,
        frontend_index=1,
    )
    orchestrator.async_chunk = True
    monkeypatch.setattr(orchestrator, "_stage_receives_async_chunks", lambda stage: True)
    try:
        assert (await _open(orchestrator, rpc_q)).ok
        await _submit(orchestrator, _append_audio())
        await _submit(orchestrator, _append_audio())
        for pool in orchestrator.stage_pools:
            assert pool.get_bound_replica_id(_stage0_request_id()) == 1
            assert pool.clients[1].add_request_calls
            assert all(not pool.clients[index].add_request_calls for index in (0, 2, 3))
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_frontends_emit_reserved_metrics_only_for_owned_replicas() -> None:
    gauge = {}
    writes = []

    def set_reserved(stage, replica, count):
        gauge[stage, replica] = count
        writes.append((stage, replica))

    frontends = [
        _build(
            stages=2,
            replicas=2,
            runtime_config=_placement_config(replica_groups=[{0: 0, 1: 0}, {0: 1, 1: 1}]),
            frontend_count=2,
            frontend_index=index,
        )
        for index in range(2)
    ]
    try:
        for index, (orchestrator, _, rpc_q, _) in enumerate(frontends):
            orchestrator._prom_metrics = SimpleNamespace(set_duplex_reserved_sessions=set_reserved)
            assert (await _open(orchestrator, rpc_q, session_id=f"owner-{index}")).ok
            assert writes[-2:] == [(0, index), (1, index)]
        first, _, rpc_q, _ = frontends[0]
        await first.session_manager.close(CloseDuplexSessionMessage(control_id="close", session_id="owner-0"))
        assert (await rpc_q.get()).ok
        assert gauge == {(0, 0): 0, (1, 0): 0, (0, 1): 1, (1, 1): 1}
    finally:
        for orchestrator, _, _, _ in frontends:
            await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["legacy", "least_sessions"])
async def test_single_frontend_keeps_global_admission_limit(policy) -> None:
    config = DuplexSessionRuntimeConfig(replica_policy=policy, max_sessions=11, max_sessions_per_replica=2)
    orchestrator, _, _, _ = _build(runtime_config=config)
    try:
        assert orchestrator.session_manager.admission_limit == 11
        assert config.worker_max_sessions == (2 if policy == "least_sessions" else 11)
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_session_route_query_never_changes_request_bindings() -> None:
    orchestrator, _, rpc_q, _ = _build(replicas=2, runtime_config=_placement_config(replica_groups=[{0: 1}, {0: 0}]))
    try:
        assert (await _open(orchestrator, rpc_q)).ok
        request_id = _stage0_request_id()
        state = orchestrator.request_states[request_id]
        pool = orchestrator.stage_pools[0]
        for _ in range(2):
            assert orchestrator._session_route(0, state) == 1
            assert pool.get_bound_replica_id(request_id) is None
        # Binding conflicts belong to the explicit bind, not the route query.
        pool.bind_request_to_replica(request_id, 0)
        assert orchestrator._session_route(0, state) == 1
        assert pool.get_bound_replica_id(request_id) == 0
        with pytest.raises(StageUnavailableError, match="conflicting"):
            pool.bind_request_to_replica(request_id, 1)
        pool.release_binding(request_id)
        pool.evict_replica(1)
        with pytest.raises(StageUnavailableError, match="unavailable"):
            orchestrator._session_route(0, state)
        assert not pool._request_bindings
        assert orchestrator._session_route(0, OrchestratorRequestState(request_id="ordinary")) is None
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_request_id", [None, "req-x"])
async def test_dead_replica_forwards_failed_request_id(monkeypatch, failed_request_id) -> None:
    orchestrator, _, _, _ = _build(runtime_config=_placement_config())
    error = EngineDeadError("replica died")
    reported = []

    async def record_dead(self, stage_id, replica_id, error, *, failed_request_id=None):
        reported.append((self, stage_id, replica_id, error, failed_request_id))

    monkeypatch.setattr(Orchestrator, "_handle_dead_replica", record_dead)
    try:
        kwargs = {} if failed_request_id is None else {"failed_request_id": failed_request_id}
        await orchestrator._handle_dead_replica(0, 0, error, **kwargs)
        assert reported == [(orchestrator, 0, 0, error, failed_request_id)]
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_dispatch_failure_forwards_failed_request_id_to_base(monkeypatch) -> None:
    orchestrator, clients, _, _ = _build()
    pool = orchestrator.stage_pools[0]
    request_id = "req-x"
    state = OrchestratorRequestState(request_id=request_id, sampling_params_list=list(orchestrator.sampling_defaults()))
    orchestrator.request_states[request_id] = state
    request = build_engine_core_request_from_tokens(
        request_id=request_id, prompt={"prompt_token_ids": [1]}, params=state.sampling_params_list[0]
    )
    error = EngineDeadError("replica died during ADD")
    reported = []

    async def fail_send(*args, **kwargs):
        raise error

    async def record_dead(self, stage_id, replica_id, error, *, failed_request_id=None):
        reported.append((self, stage_id, replica_id, error, failed_request_id))

    monkeypatch.setattr(clients[0], "add_request_async", fail_send)
    # A dead worker cannot acknowledge abort, so the failed submit retains its
    # binding and the dispatch handler can attribute and evict the dead replica.
    monkeypatch.setattr(clients[0], "abort_requests_async", fail_send)
    monkeypatch.setattr(Orchestrator, "_handle_dead_replica", record_dead)
    try:
        submitted = await orchestrator._dispatch_or_fail_request(
            lambda: pool.submit_initial(request_id, state, request),
            req_id=request_id,
            stage_id=0,
            operation="test ADD",
        )
        assert not submitted
        assert reported == [(orchestrator, 0, 0, error, request_id)]
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_dispatch_failure_queries_session_route_without_rebinding(monkeypatch) -> None:
    from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens

    orchestrator, _, rpc_q, _ = _build(replicas=2, runtime_config=_placement_config())
    pool = orchestrator.stage_pools[0]
    reported = []

    async def fail_add(*args, **kwargs):
        raise EngineDeadError("initial ADD failed")

    async def record_dead(stage_id, replica_id, error):
        assert not pool._request_bindings, "the error path must not recreate the rolled-back binding"
        reported.append((stage_id, replica_id))

    monkeypatch.setattr(pool.clients[0], "add_request_async", fail_add)
    monkeypatch.setattr(orchestrator, "_handle_dead_replica", record_dead)
    try:
        assert (await _open(orchestrator, rpc_q)).ok
        request_id = _stage0_request_id()
        state = orchestrator.request_states[request_id]
        request = build_engine_core_request_from_tokens(
            request_id=request_id, prompt={"prompt_token_ids": [1]}, params=state.sampling_params_list[0]
        )
        submitted = await orchestrator._dispatch_or_fail_request(
            lambda: pool.submit_initial(request_id, state, request, pinned_replica_id=0),
            req_id=request_id,
            stage_id=0,
            operation="test pinned ADD",
        )
        assert not submitted
        assert reported == [(0, 0)]
        assert not pool._request_bindings
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("repeat_during_cleanup", [True, False])
@pytest.mark.parametrize("failing_stage", [0, 1])
async def test_repeated_replica_failure_reports_session_error_and_close_once(
    monkeypatch, mocker, repeat_during_cleanup, failing_stage
) -> None:
    orchestrator, _, rpc_q, output_q = _build(stages=2, replicas=2, runtime_config=_placement_config())
    manager = orchestrator.session_manager
    placement = orchestrator.replica_placement
    dead_client = orchestrator.stage_pools[failing_stage].clients[0]
    cleanup_started = asyncio.Event()
    cleanup_gate = asyncio.Event()
    cleanup = orchestrator.cleanup
    buffers = {}
    expires = {}

    async def blocked_cleanup(request_ids, *, abort=False):
        cleanup_started.set()
        await cleanup_gate.wait()
        await cleanup(request_ids, abort=abort)

    monkeypatch.setattr(orchestrator, "cleanup", blocked_cleanup)
    try:
        for session_id in (SESSION_ID, "healthy", "idle"):
            buffers[session_id] = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
            assert (await _open(orchestrator, rpc_q, session_id=session_id, output_buffer=buffers[session_id])).ok
            expires[session_id] = mocker.spy(manager.runners[session_id], "expire")
        await _submit(orchestrator, _append_audio())
        error = EngineDeadError("replica reported dead twice")
        await orchestrator._handle_dead_replica(failing_stage, 0, error)
        await asyncio.wait_for(cleanup_started.wait(), timeout=3)
        reserved = placement.snapshot()["reserved"]
        if repeat_during_cleanup:
            await orchestrator._handle_dead_replica(failing_stage, 0, error)
            assert placement.snapshot()["reserved"] == reserved
        cleanup_gate.set()
        await asyncio.wait_for(asyncio.gather(*tuple(manager._dispatched_control_tasks)), timeout=3)
        if not repeat_during_cleanup:
            await orchestrator._handle_dead_replica(failing_stage, 0, error)
        assert dead_client.shutdown_calls == 1
        assert orchestrator.stage_pools[failing_stage].clients[0] is None
        assert not manager._closing
        assert placement.snapshot()["sessions"] == {"healthy": 3}
        assert set(placement.snapshot()["reserved"].values()) == {0, 1}
        messages = [output_q.get_nowait() for _ in range(output_q.qsize())]
        terminal_events = [message.event for message in messages if hasattr(message, "event")]
        for session_id in (SESSION_ID, "idle"):
            events = [await buffers[session_id].get() for _ in range(buffers[session_id].pending_events)]
            events.extend(event for event in terminal_events if event.session_id == session_id)
            assert [event.code for event in events if event.type == "error"] == ["replica_unavailable"]
            assert sum(event.type in {"session.closed", "session.expired"} for event in events) == 1
            assert expires[session_id].await_count == 1
        assert expires["healthy"].await_count == 0
        assert manager.get("healthy") is not None
    finally:
        cleanup_gate.set()
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("input_tokens", [15, 16])
@pytest.mark.parametrize("resident", [False, True])
async def test_capacity_validation_reuses_engine_expansion_and_recovers_after_rejection(mocker, input_tokens, resident):
    from vllm.renderers import BaseRenderer
    from vllm.renderers.params import TokenizeParams
    from vllm.sampling_params import SamplingParams

    plugin = Qwen3OmniDuplexPlugin(_encode_audio) if resident else None
    orchestrator, clients, _, _ = _build(plugin=plugin, async_chunk=resident)
    renderer = mocker.Mock(spec=BaseRenderer, mm_processor_cache=None)
    renderer.default_cmpl_tok_params = TokenizeParams(max_total_tokens=20)
    processor = mocker.Mock(
        spec=InputProcessor,
        model_config=mocker.Mock(spec=ModelConfig, is_encoder_decoder=False),
        renderer=renderer,
    )
    orchestrator._stage_input_processors[0] = processor
    clear_cache = mocker.spy(orchestrator, "_clear_stage_input_cache")
    features = object()
    expanded = {"type": "multimodal", "prompt_token_ids": [1] * input_tokens, "mm_kwargs": features}
    renderer.render_cmpl.return_value = (expanded,)

    def process_inputs(*, request_id, prompt, params, **kwargs):
        assert prompt is expanded
        assert prompt["mm_kwargs"] is features
        return build_engine_core_request_from_tokens(request_id, prompt, params, resumable=False)

    processor.process_inputs.side_effect = process_inputs

    async def submit(request_id):
        context = DuplexStageRequestContext(
            request_id=request_id,
            session_id=request_id,
            fence=DuplexFence(request_id),
            stage_id=0,
            final_stage_id=0,
            config_generation=0,
            sampling_params=(SamplingParams(max_tokens=5),),
        )
        orchestrator.ensure_request(context)
        return await orchestrator.submit(
            DuplexStageSubmission(
                context=context,
                prompt={"prompt": "raw prompt", "multi_modal_data": {"image": [features]}},
                already_submitted=False,
                resumable=resident,
                resume_from_full_prompt=resident,
                input_capacity=DuplexInputCapacity(20, 5),
            )
        )

    rejected = input_tokens > 15
    if rejected:
        with pytest.raises(DuplexInputCapacityError, match="reserved output tokens"):
            await submit("too-large")
        assert not clients[0].add_request_calls
        processor.process_inputs.assert_not_called()
        clear_cache.assert_called_once_with(0)
        assert not orchestrator._stage_input_submission_locks[0].locked()
        expanded["prompt_token_ids"] = [1] * 15
    await submit("fits")
    assert len(clients[0].add_request_calls) == 1
    assert clients[0].add_request_calls[0][0].prompt_token_ids.tolist() == [1] * 15
    assert renderer.render_cmpl.call_count == 1 + int(rejected)
    assert processor.process_inputs.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("input_tokens", [15, 16, 21, 30])
async def test_real_renderer_preserves_exact_recoverable_capacity_rejection(mocker, input_tokens):
    from vllm.renderers import BaseRenderer

    class TextTokenizer:
        max_chars_per_token = 10
        is_fast = False

        def __call__(self, text, **kwargs):
            tokens = [1] * len(text)
            if kwargs.get("truncation"):
                tokens = tokens[: kwargs["max_length"]]
            return {"input_ids": tokens}

    class CpuRenderer(BaseRenderer):
        def render_messages(self, messages, params):
            raise AssertionError("completion rendering does not use chat messages")

    renderer = object.__new__(CpuRenderer)
    renderer.model_config = mocker.Mock(spec=ModelConfig, max_model_len=20, encoder_config={}, is_encoder_decoder=False)
    renderer.mm_processor = None
    renderer.tokenizer = TextTokenizer()
    processor = mocker.Mock(spec=InputProcessor, model_config=renderer.model_config, renderer=renderer)
    orchestrator, _, _, _ = _build()
    orchestrator._stage_input_processors[0] = processor
    checks = []
    capacity = DuplexOrchestrator._input_capacity_validator(DuplexInputCapacity(20, 5))

    def validate(count):
        checks.append(count)
        capacity(count)

    async def process(size):
        return await orchestrator._process_stage_inputs(
            0, validate_input_tokens=validate, prompt={"prompt": "x" * size}, request_id="capacity"
        )

    if input_tokens > 15:
        with pytest.raises(DuplexInputCapacityError, match=f"needs {input_tokens} input tokens"):
            await process(input_tokens)
        processor.process_inputs.assert_not_called()
        assert checks == [input_tokens]
    await process(15)
    assert checks == ([15] if input_tokens == 15 else [input_tokens, 15])
    processor.process_inputs.assert_called_once()
    assert len(processor.process_inputs.call_args.kwargs["prompt"]["prompt_token_ids"]) == 15
    assert renderer.default_cmpl_tok_params.max_total_tokens == 20


@pytest.mark.asyncio
@pytest.mark.parametrize("input_tokens", [15, 16])
async def test_resumable_capacity_counts_prompt_embeddings(input_tokens):
    import torch
    from vllm.sampling_params import SamplingParams

    orchestrator, clients, _, _ = _build()
    context = DuplexStageRequestContext(
        request_id="embedded",
        session_id="embedded",
        fence=DuplexFence("embedded"),
        stage_id=0,
        final_stage_id=0,
        config_generation=0,
        sampling_params=(SamplingParams(max_tokens=5),),
    )
    orchestrator.ensure_request(context)
    embeddings = torch.zeros((input_tokens, 4), device="cpu")
    submission = DuplexStageSubmission(
        context=context,
        prompt={"prompt_token_ids": None, "prompt_embeds": embeddings},
        already_submitted=False,
        resumable=True,
        input_capacity=DuplexInputCapacity(20, 5),
    )
    if input_tokens > 15:
        with pytest.raises(DuplexInputCapacityError, match="needs 16 input tokens"):
            await orchestrator.submit(submission)
        assert not clients[0].add_request_calls
    else:
        await orchestrator.submit(submission)
        assert clients[0].add_request_calls[0][0].prompt_embeds is embeddings
