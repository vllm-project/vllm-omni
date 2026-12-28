# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import queue
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import janus
import pytest
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams

from tests.helpers.stage_metadata import make_stage_metadata, stage_metadata_for_client
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
from vllm_omni.engine.orchestrator import (
    Orchestrator,
    OrchestratorRequestState,
    StreamingSegmentState,
)
from vllm_omni.engine.stage_pool import StagePool

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class FakeStageClient:
    def __init__(
        self,
        *,
        custom_process_input_func: Callable[..., list[dict[str, Any]]] | None = None,
        final_output: bool = False,
    ) -> None:
        self.stage_id = 0
        self.replica_id = 0
        self.stage_type = "llm"
        self.final_output = final_output
        self.final_output_type = "text"
        self.default_sampling_params = SamplingParams(max_tokens=1)
        self.requires_multimodal_data = False
        self.engine_input_source = [0]
        self.is_comprehension = False
        self.model_stage = None
        self.custom_process_input_func = custom_process_input_func
        self.add_request_calls: list[tuple[Any, ...]] = []
        self._engine_core_outputs: queue.Queue[Any] = queue.Queue()

    async def add_request_async(self, *args, **_kwargs) -> None:
        self.add_request_calls.append(args)

    async def get_output_async(self):
        try:
            return self._engine_core_outputs.get_nowait()
        except queue.Empty:
            return SimpleNamespace(outputs=[])

    def get_payload_sender_info(self) -> dict[str, Any] | None:
        return None

    async def abort_requests_async(self, _request_ids: list[str]) -> None:
        return None

    def set_engine_outputs(self, _outputs) -> None:
        return None

    def check_health(self) -> None:
        return None

    def shutdown(self) -> None:
        return None


class FakeOutputProcessor:
    def __init__(self, tokenizer=None) -> None:
        self.tokenizer = tokenizer

    def add_request(self, *args, **kwargs) -> None:
        return None

    def abort_requests(self, _request_ids: list[str], *, internal: bool) -> list[str]:
        return []


class FakeInputProcessor:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.renderer = SimpleNamespace(mm_processor_cache=None)

    def process_inputs(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            request_id=kwargs["request_id"],
            prompt_token_ids=[101, 102],
            prompt_embeds=None,
            external_req_id=None,
        )


class FakePrewarmPool:
    """Single-replica pool double that binds requests only on submission."""

    stage_type = "llm"
    get_payload_sender_info = StagePool.get_payload_sender_info

    route_by_reference = False

    def select_code2wav_replica(self, request_id: str) -> int | None:
        return None

    def __init__(self, role: str) -> None:
        self.stage_client = SimpleNamespace(get_payload_sender_info=lambda: None)
        self._stage_payloads: dict[str, bytes] = {}
        self._bound_request_ids: set[str] = set()
        self.stage_vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                max_model_len=64,
                stage_connector_config={"extra": {"role": role}},
            )
        )
        self.submitted: list[Any] = []

    async def submit_initial(self, request_id, _req_state, request, prompt_text=None):
        self.submitted.append(request)
        self._bound_request_ids.add(request_id)
        return 0

    def get_bound_replica_id(self, request_id):
        return 0 if request_id in self._bound_request_ids else None

    def get_bound_client(self, request_id):
        return self.stage_client if self.get_bound_replica_id(request_id) is not None else None


def _request_output(request_id: str) -> RequestOutput:
    completion = CompletionOutput(
        index=0,
        text="transcript",
        token_ids=[11, 12],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="stop",
        stop_reason=None,
    )
    return RequestOutput(
        request_id=request_id,
        prompt="prompt",
        prompt_token_ids=[1, 2],
        prompt_logprobs=None,
        outputs=[completion],
        finished=True,
        metrics=None,
        lora_request=None,
    )


@pytest.mark.asyncio
async def test_forward_text_prompt_uses_target_stage_input_processor() -> None:
    class SourceTokenizer:
        def decode(self, token_ids, *, skip_special_tokens):
            assert skip_special_tokens is True
            return ":".join(str(token_id) for token_id in token_ids)

    decoded_source_tokens: str | None = None

    def process_input(source_outputs, prompt, requires_multimodal_data, streaming_context):
        nonlocal decoded_source_tokens
        decoded_source_tokens = streaming_context.source_token_decoder([11, 12], skip_special_tokens=True)
        return [{"prompt": "hello", "multi_modal_data": {"video": ["frame"]}}]

    stage0 = FakeStageClient(final_output=True)
    stage1 = FakeStageClient(final_output=True, custom_process_input_func=process_input)
    stage_pools = [
        StagePool(
            0,
            [stage0],
            output_processor=FakeOutputProcessor(tokenizer=SourceTokenizer()),
            stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
        ),
        StagePool(
            1,
            [stage1],
            output_processor=FakeOutputProcessor(),
            stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
        ),
    ]
    request_q = janus.Queue()
    output_q = janus.Queue()
    rpc_q = janus.Queue()
    orchestrator = Orchestrator(
        request_async_queue=request_q.async_q,
        output_async_queue=output_q.async_q,
        rpc_async_queue=rpc_q.async_q,
        stage_pools=stage_pools,
        stage_metadata=[
            stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(stage_pools)
        ],
        async_chunk=False,
    )
    input_processor = FakeInputProcessor()
    orchestrator._stage_input_processors[1] = input_processor
    req_state = OrchestratorRequestState(
        request_id="req-text",
        prompt={"prompt": "original"},
        sampling_params_list=[SamplingParams(max_tokens=1), SamplingParams(max_tokens=1)],
        final_stage_id=1,
    )
    orchestrator.request_states[req_state.request_id] = req_state

    await orchestrator._forward_to_next_stage("req-text", 0, _request_output("req-text"), req_state)

    assert input_processor.calls
    assert input_processor.calls[0]["prompt"] == {"prompt": "hello", "multi_modal_data": {"video": ["frame"]}}
    assert decoded_source_tokens == "11:12"
    assert req_state.streaming.source_token_decoder is None
    assert stage1.add_request_calls
    submitted_request = stage1.add_request_calls[0][0]
    assert submitted_request.prompt_token_ids == [101, 102]
    assert submitted_request.external_req_id == "req-text"


@pytest.mark.asyncio
@pytest.mark.parametrize("payload_sender_info", [None, {"host": "10.0.0.2", "zmq_port": 52099}])
async def test_async_prewarm_skips_outgoing_only_stage(payload_sender_info) -> None:
    import torch

    from vllm_omni.engine.serialization import deserialize_additional_information

    orchestrator = object.__new__(Orchestrator)
    stage0 = FakePrewarmPool("sender")
    stage1 = FakePrewarmPool("sender")
    stage2 = FakePrewarmPool("receiver")
    if payload_sender_info is not None:
        stage1.stage_client.get_payload_sender_info = MagicMock(return_value=payload_sender_info)
    orchestrator.stage_pools = [stage0, stage1, stage2]
    orchestrator._emit_tx_edge = lambda **_kwargs: None
    orchestrator._on_stage_submitted = MagicMock()
    max_frames = [256]
    prompt = {
        "prompt_token_ids": [1, 2],
        "additional_information": {"codes": {"ref": torch.arange(6).reshape(3, 2)}, "max_new_frames": max_frames},
    }
    req_state = OrchestratorRequestState(
        request_id="req-prewarm",
        prompt=prompt,
        sampling_params_list=[SamplingParams(max_tokens=1) for _ in range(3)],
        final_stage_id=2,
    )

    prewarmed = await orchestrator._prewarm_async_chunk_stages(
        "req-prewarm",
        SimpleNamespace(prompt_token_ids=[1, 2], resumable=True),
        req_state,
    )
    max_frames.append(512)
    info = deserialize_additional_information(stage2.submitted[0].additional_information)
    assert torch.equal(info["codes"]["ref"], torch.arange(6).reshape(3, 2))
    assert info["max_new_frames"] == [256]
    assert set(stage2.submitted[0].prompt_token_ids) == {0}
    assert prompt["prompt_token_ids"] == [1, 2]

    assert prewarmed is True
    assert stage1.submitted == []
    assert stage1.get_bound_client("req-prewarm") is None
    assert len(stage2.submitted) == 1
    assert stage2.get_bound_client("req-prewarm") is stage2.stage_client
    assert stage2.submitted[0].payload_sender_info == payload_sender_info
    if payload_sender_info is not None:
        stage1.stage_client.get_payload_sender_info.assert_called_once_with()
    assert stage2.submitted[0].external_req_id == "req-prewarm"
    assert stage2.submitted[0].resumable is True
    assert 1 not in req_state.stage_submit_ts
    assert 2 in req_state.stage_submit_ts
    orchestrator._on_stage_submitted.assert_called_once_with(
        2,
        "req-prewarm",
        0,
        req_state,
    )


@pytest.mark.asyncio
async def test_async_prewarm_skips_stage_with_custom_process_input_func() -> None:
    """AURA Stage1 has asr2aura: must not be zero-prewarmed under async_chunk.

    The custom-process-input gate lives on DuplexOrchestrator (AURA path), not
    the turn-based Orchestrator base.
    """
    orchestrator = object.__new__(DuplexOrchestrator)
    orchestrator.replica_placement = None
    stage0 = FakePrewarmPool("sender")
    stage1 = FakePrewarmPool("receiver")  # would receive chunks if role alone decided
    stage1.stage_client = SimpleNamespace(
        custom_process_input_func=lambda *a, **k: None, get_payload_sender_info=lambda: None
    )
    stage2 = FakePrewarmPool("receiver")
    orchestrator.stage_pools = [stage0, stage1, stage2]
    orchestrator._emit_tx_edge = lambda **_kwargs: None
    orchestrator._on_stage_submitted = MagicMock()
    req_state = OrchestratorRequestState(
        request_id="req-prewarm-custom",
        prompt={"prompt_token_ids": [1, 2]},
        sampling_params_list=[SamplingParams(max_tokens=1) for _ in range(3)],
        final_stage_id=2,
    )

    prewarmed = await orchestrator._prewarm_async_chunk_stages(
        "req-prewarm-custom",
        SimpleNamespace(prompt_token_ids=[1, 2], resumable=True),
        req_state,
    )

    assert prewarmed is True
    assert stage1.submitted == []
    assert len(stage2.submitted) == 1
    assert 1 not in req_state.stage_submit_ts
    assert 2 in req_state.stage_submit_ts


@pytest.mark.asyncio
async def test_async_route_forwards_to_outgoing_only_stage() -> None:
    orchestrator = object.__new__(Orchestrator)
    orchestrator.async_chunk = True
    orchestrator._pd_pair = None
    orchestrator._cfg_tracker = SimpleNamespace(
        is_companion=lambda _request_id: False,
        has_companions=lambda _request_id: False,
    )
    stage0 = SimpleNamespace(final_output=False)
    stage1 = FakePrewarmPool("sender")
    orchestrator.stage_pools = [stage0, stage1]
    orchestrator.stage_metadata = [make_stage_metadata(stage_id=stage_id) for stage_id in range(2)]
    orchestrator._forward_to_next_stage = AsyncMock()
    req_state = OrchestratorRequestState(
        request_id="req-route",
        sampling_params_list=[SamplingParams(max_tokens=1) for _ in range(2)],
        final_stage_id=1,
    )
    req_state.stage_submit_ts[0] = 1.0
    output = SimpleNamespace(request_id="req-route", finished=True)

    await orchestrator._route_output(0, 0, output, req_state, None)

    orchestrator._forward_to_next_stage.assert_awaited_once()


@pytest.mark.asyncio
async def test_streaming_segment_does_not_complete_final_output_stage() -> None:
    orchestrator = object.__new__(Orchestrator)
    orchestrator.async_chunk = True
    orchestrator._pd_pair = None
    orchestrator._cfg_tracker = SimpleNamespace(
        is_companion=lambda _request_id: False,
        has_companions=lambda _request_id: False,
        cleanup_parent=lambda _request_id: [],
    )
    orchestrator.stage_pools = [SimpleNamespace(final_output=True)]
    orchestrator.output_async_queue = asyncio.Queue()
    orchestrator._cleanup_request_ids = AsyncMock()

    req_state = OrchestratorRequestState(
        request_id="req-segment-final-output",
        sampling_params_list=[SamplingParams(max_tokens=1)],
        final_stage_id=0,
        final_output_stage_ids={0},
    )
    req_state.streaming.enabled = True
    req_state.streaming.segments[0] = StreamingSegmentState(finished=True)
    output = SimpleNamespace(
        request_id=req_state.request_id,
        finished=True,
    )

    await orchestrator._route_output(0, 0, output, req_state, None)

    assert req_state.finished_final_output_stage_ids == set()
    orchestrator._cleanup_request_ids.assert_not_awaited()
    routed = orchestrator.output_async_queue.get_nowait()
    assert routed.finished is False


def _partial_handoff_orchestrator(processor):
    orchestrator = object.__new__(Orchestrator)
    orchestrator.async_chunk = True
    orchestrator._pd_pair = None
    orchestrator._cfg_tracker = SimpleNamespace(
        is_companion=lambda _request_id: False,
        has_companions=lambda _request_id: False,
    )
    orchestrator.stage_pools = [SimpleNamespace(final_output=False), FakePrewarmPool("sender")]
    orchestrator.stage_metadata = [
        make_stage_metadata(stage_id=0),
        make_stage_metadata(stage_id=1, custom_process_input_func=processor),
    ]
    orchestrator._forward_to_next_stage = AsyncMock()
    orchestrator.request_states = {}
    return orchestrator


def _partial_handoff_request(orchestrator, output_kind=None) -> OrchestratorRequestState:
    params = SamplingParams(max_tokens=1) if output_kind is None else SamplingParams(output_kind=output_kind)
    req_state = OrchestratorRequestState(
        request_id="req-partial",
        sampling_params_list=[params, SamplingParams(max_tokens=1)],
        final_stage_id=1,
    )
    req_state.stage_submit_ts[0] = 1.0
    orchestrator.request_states[req_state.request_id] = req_state
    return req_state


def _bridge(accepts_partial: bool):
    def bridge(*_args, **_kwargs):
        return []

    if accepts_partial:
        setattr(bridge, "accepts_partial_source_outputs", True)
    return bridge


def test_partial_handoff_needs_an_opted_in_bridge_and_a_streamed_stage() -> None:
    from vllm.sampling_params import RequestOutputKind

    plain = _partial_handoff_orchestrator(_bridge(False))
    assert not plain._forwards_partial_outputs(0, _partial_handoff_request(plain))

    orchestrator = _partial_handoff_orchestrator(_bridge(True))
    assert orchestrator._forwards_partial_outputs(0, _partial_handoff_request(orchestrator))
    orchestrator.stage_pools[1].stage_client = None
    assert orchestrator._forwards_partial_outputs(0, _partial_handoff_request(orchestrator))
    final_only = _partial_handoff_request(orchestrator, RequestOutputKind.FINAL_ONLY)
    assert not orchestrator._forwards_partial_outputs(0, final_only)
    streaming = _partial_handoff_request(orchestrator)
    streaming.streaming.enabled = True
    assert not orchestrator._forwards_partial_outputs(0, streaming)
    session = _partial_handoff_request(orchestrator)
    session.session_owned = True
    assert not orchestrator._forwards_partial_outputs(0, session)
    assert not orchestrator._forwards_partial_outputs(1, _partial_handoff_request(orchestrator))
    orchestrator._stage_receives_async_chunks = lambda _stage_id: True
    assert not orchestrator._forwards_partial_outputs(0, _partial_handoff_request(orchestrator))


@pytest.mark.asyncio
async def test_partial_handoff_forwards_each_output_resumably_then_ends_the_request() -> None:
    orchestrator = _partial_handoff_orchestrator(_bridge(True))
    req_state = _partial_handoff_request(orchestrator)

    await orchestrator._route_output(0, 0, SimpleNamespace(request_id="req-partial", finished=False), req_state, None)
    req_state.stage_submit_ts[1] = 2.0
    await orchestrator._route_output(0, 0, SimpleNamespace(request_id="req-partial", finished=False), req_state, None)
    await orchestrator._route_output(0, 0, SimpleNamespace(request_id="req-partial", finished=True), req_state, None)

    calls = orchestrator._forward_to_next_stage.await_args_list
    assert [call.kwargs.get("is_streaming_session") for call in calls] == [True, True, True, True]
    assert [call.kwargs.get("is_final_update", False) for call in calls] == [False, False, False, True]


@pytest.mark.asyncio
async def test_unfinished_output_is_not_forwarded_without_the_opt_in() -> None:
    orchestrator = _partial_handoff_orchestrator(_bridge(False))
    req_state = _partial_handoff_request(orchestrator)

    await orchestrator._route_output(0, 0, SimpleNamespace(request_id="req-partial", finished=False), req_state, None)
    orchestrator._forward_to_next_stage.assert_not_awaited()

    await orchestrator._route_output(0, 0, SimpleNamespace(request_id="req-partial", finished=True), req_state, None)
    orchestrator._forward_to_next_stage.assert_awaited_once()
    assert orchestrator._forward_to_next_stage.await_args.kwargs["is_streaming_session"] is False


class ScriptedBridgeStageClient(FakeStageClient):
    """Stage-1 client double whose opted-in bridge returns one scripted input list per call."""

    def __init__(self, script: list[list[dict[str, Any]]]) -> None:
        super().__init__()
        self.script = list(script)

        def bridge(*_args, **_kwargs):
            return self.script.pop(0)

        setattr(bridge, "accepts_partial_source_outputs", True)
        self.custom_process_input_func = bridge


def _real_partial_orchestrator(stage1: FakeStageClient, monkeypatch, *, max_model_len: int = 64):
    stage0 = FakeStageClient()
    stage_pools = [
        StagePool(
            stage_id,
            [client],
            output_processor=FakeOutputProcessor(),
            stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=max_model_len)),
        )
        for stage_id, client in enumerate((stage0, stage1))
    ]
    orchestrator = Orchestrator(
        request_async_queue=janus.Queue().async_q,
        output_async_queue=janus.Queue().async_q,
        rpc_async_queue=janus.Queue().async_q,
        stage_pools=stage_pools,
        stage_metadata=[
            stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(stage_pools)
        ],
        async_chunk=False,
    )
    req_state = OrchestratorRequestState(
        request_id="req-chunked",
        prompt={"prompt_token_ids": [1, 2]},
        sampling_params_list=[SamplingParams(max_tokens=8), SamplingParams(max_tokens=8)],
        final_stage_id=1,
    )
    orchestrator.request_states[req_state.request_id] = req_state
    submits: list[tuple[str, bool]] = []
    pool = stage_pools[1]
    for name in ("submit_initial", "submit_update"):
        original = getattr(pool, name)

        async def spy(request_id, state, request, *args, _original=original, _name=name, **kwargs):
            submits.append((_name, bool(request.resumable)))
            return await _original(request_id, state, request, *args, **kwargs)

        monkeypatch.setattr(pool, name, spy)
    return orchestrator, req_state, submits


def _block(length: int) -> dict[str, Any]:
    return {"prompt_token_ids": [0] * length}


@pytest.mark.asyncio
async def test_partial_handoff_submits_a_resumable_request_and_ends_it_on_finish(monkeypatch) -> None:
    closing = _block(4)
    stage1 = ScriptedBridgeStageClient([[], [_block(11)], [_block(11)], [closing], [closing]])
    orchestrator, req_state, submits = _real_partial_orchestrator(stage1, monkeypatch)
    output = SimpleNamespace(request_id="req-chunked", finished=False)

    await orchestrator._route_output(0, 0, output, req_state, None)
    assert submits == []
    assert 1 not in req_state.stage_submit_ts

    await orchestrator._route_output(0, 0, output, req_state, None)
    first_block = (req_state.stage_submit_ts[1], req_state.stage_submit_perf[1])
    await orchestrator._route_output(0, 0, output, req_state, None)
    await orchestrator._route_output(0, 0, SimpleNamespace(request_id="req-chunked", finished=True), req_state, None)

    assert (req_state.stage_submit_ts[1], req_state.stage_submit_perf[1]) == first_block
    assert submits == [
        ("submit_initial", True),
        ("submit_update", True),
        ("submit_update", True),
        ("submit_update", False),
    ]
    assert stage1.script == []
    assert [list(call[0].prompt_token_ids) for call in stage1.add_request_calls] == [
        [0] * 11,
        [0] * 11,
        [0] * 4,
        [0] * 4,
    ]


@pytest.mark.asyncio
async def test_partial_handoff_short_reply_whose_first_forward_is_the_finish(monkeypatch) -> None:
    closing = _block(5)
    stage1 = ScriptedBridgeStageClient([[closing], [closing]])
    orchestrator, req_state, submits = _real_partial_orchestrator(stage1, monkeypatch)

    await orchestrator._route_output(0, 0, SimpleNamespace(request_id="req-chunked", finished=True), req_state, None)

    assert submits == [("submit_initial", True), ("submit_update", False)]
    assert 1 in req_state.stage_submit_ts


@pytest.mark.asyncio
async def test_partial_handoff_sends_no_terminal_update_after_a_rejected_closing_block(monkeypatch) -> None:
    from vllm_omni.engine.messages import ErrorMessage
    from vllm_omni.errors import OmniClientError

    calls = []

    def bridge(source_outputs, *_args, **_kwargs):
        calls.append(source_outputs[0].finished)
        if source_outputs[0].finished:
            raise OmniClientError("closing block rejected")
        return [_block(11)]

    setattr(bridge, "accepts_partial_source_outputs", True)
    stage1 = FakeStageClient(custom_process_input_func=bridge)
    orchestrator, req_state, submits = _real_partial_orchestrator(stage1, monkeypatch)
    orchestrator.output_async_queue = asyncio.Queue()

    for finished in (False, True):
        output = SimpleNamespace(request_id="req-chunked", finished=finished)
        await orchestrator._route_output(0, 0, output, req_state, None)

    assert calls == [False, True]
    assert submits == [("submit_initial", True)]
    assert "req-chunked" not in orchestrator.request_states
    messages = [orchestrator.output_async_queue.get_nowait() for _ in range(orchestrator.output_async_queue.qsize())]
    errors = [message for message in messages if isinstance(message, ErrorMessage)]
    assert [error.error for error in errors] == ["closing block rejected"]


@pytest.mark.asyncio
async def test_chunked_minicpmo_pipeline_hands_the_talker_its_reply_in_blocks(monkeypatch) -> None:
    import torch

    from vllm_omni.engine.stage_init_utils import _resolve_omni_metadata_hook
    from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_TURN_CHUNKED_PIPELINE

    bridge = _resolve_omni_metadata_hook(MINICPMO_4_5_TURN_CHUNKED_PIPELINE.stages[1].custom_process_input_func)
    stage1 = FakeStageClient(custom_process_input_func=bridge)
    orchestrator, req_state, submits = _real_partial_orchestrator(stage1, monkeypatch, max_model_len=4096)
    tts_bos, tts_eos = 151703, 151704
    prompt, reply = [5, 6, tts_bos], [*range(100, 125), tts_eos]
    req_state.prompt = {"prompt_token_ids": prompt}

    async def thinker_step(sampled: int) -> None:
        ids = torch.tensor((prompt + reply)[: len(prompt) + sampled - 1])
        payload = {
            "latent": ids[:, None].float().repeat(1, 2),
            "latent_input_ids": ids,
            "latent_positions": torch.arange(len(ids)),
        }
        completion = SimpleNamespace(
            token_ids=[reply[sampled - 1]], cumulative_token_ids=reply[:sampled], text="", multimodal_output=None
        )
        output = SimpleNamespace(
            request_id="req-chunked",
            finished=sampled == len(reply),
            prompt_token_ids=prompt,
            multimodal_output=payload,
            outputs=[completion],
        )
        await orchestrator._route_output(0, 0, output, req_state, None)

    submitted_after = []
    for sampled in range(1, len(reply) + 1):
        await thinker_step(sampled)
        submitted_after.append(len(submits))

    assert submits == [
        ("submit_initial", True),
        ("submit_update", True),
        ("submit_update", True),
        ("submit_update", False),
    ]
    assert [submitted_after.index(count) + 1 for count in (1, 2, 4)] == [11, 21, len(reply)]
    assert [len(call[0].prompt_token_ids) for call in stage1.add_request_calls] == [11, 11, 7, 7]
