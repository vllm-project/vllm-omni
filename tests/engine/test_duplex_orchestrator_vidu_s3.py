# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""A duplex session on a diffusion stage: one streaming request per epoch, one interaction per unit (Vidu S3)."""

from __future__ import annotations

import asyncio
import io
import struct

import numpy as np
import pybase64 as base64
import pytest
from PIL import Image

from tests.engine.test_duplex_orchestrator import _drain_events, _encode_audio, _settle
from tests.engine.test_orchestrator import FakeStageClient, _build_stage_pools
from tests.helpers.stage_metadata import stage_metadata_for_client
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.diffusion.data import DIFFUSION_REQUEST_LIFECYCLE_KEY, DIFFUSION_REQUEST_STARTED
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.messages import (
    CloseDuplexSessionMessage,
    DuplexControlResultMessage,
    DuplexSessionCommandMessage,
    OpenDuplexSessionMessage,
)
from vllm_omni.engine.duplex.plugin import validate_duplex_replica_policy
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
from vllm_omni.model_executor.models.vidu_s3.duplex.config import (
    EDITING_CHUNK_PERIOD_MS,
    UNIT_AUDIO_KEY,
    UNIT_KEY,
    UNIT_REFERENCES_KEY,
    UNIT_VIDEO_FRAMES_KEY,
)
from vllm_omni.model_executor.models.vidu_s3.duplex.input import ViduS3VideoAppendBuffer
from vllm_omni.model_executor.models.vidu_s3.duplex.plugin import ViduS3AvatarDuplexPlugin, ViduS3EditingDuplexPlugin
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SESSION_ID = "vidu-duplex"


def _jpeg(color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class _StreamingStageClient(FakeStageClient):
    """A step-execution diffusion stage: one request, then interactions on it."""

    def __init__(self) -> None:
        super().__init__(stage_type="diffusion", final_output=True)
        self.interactions: list[tuple[str, dict]] = []

    async def submit_interaction_async(self, request_id: str, interaction: dict) -> None:
        self.interactions.append((request_id, interaction["event"]))

    @property
    def prompts(self) -> list[dict]:
        """Every unit prompt in delivery order: the opening requests, then the interactions."""
        return [call[1] for call in self.add_request_calls] + [event for _, event in self.interactions]


def _build(plugin) -> tuple[DuplexOrchestrator, _StreamingStageClient, asyncio.Queue, asyncio.Queue]:
    client = _StreamingStageClient()
    pools = _build_stage_pools([[client]])
    rpc_q: asyncio.Queue = asyncio.Queue()
    output_q: asyncio.Queue = asyncio.Queue()
    orchestrator = DuplexOrchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_q,
        rpc_async_queue=rpc_q,
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(0, pools[0].stage_client)],
        plugin=plugin,
        duplex_session_config=DuplexSessionRuntimeConfig(
            reaper_interval_s=0.01, max_pending_output_bytes_per_session=16 * 1024 * 1024
        ),
        model_config=None,
    )
    return orchestrator, client, rpc_q, output_q


async def _open(orchestrator: DuplexOrchestrator, rpc_q: asyncio.Queue, buffer: DuplexOutputBuffer, **extra) -> object:
    await orchestrator._dispatch_message(
        OpenDuplexSessionMessage(
            control_id="open",
            session_id=SESSION_ID,
            output_buffer=buffer,
            session_config=DuplexSessionConfig(
                model="vidu-s3",
                modalities=["audio"],
                instructions="a person talks",
                response_format="pcm",
                extra_body={"clock": "input", **extra},
            ),
        )
    )
    result = await asyncio.wait_for(rpc_q.get(), timeout=2.0)
    assert isinstance(result, DuplexControlResultMessage)
    return result


async def _send(orchestrator: DuplexOrchestrator, command: commands.DuplexCommand) -> None:
    assert await orchestrator._dispatch_message(DuplexSessionCommandMessage(session_id=SESSION_ID, command=command))
    await _settle(orchestrator, session_id=SESSION_ID)


def _image_item(*colors: tuple[int, int, int]) -> commands.CreateItem:
    return commands.CreateItem(
        item={
            "id": f"img-{'-'.join(str(sum(c)) for c in colors)}",
            "type": "message",
            "role": "user",
            "content": [{"type": "input_image", "image_url": f"data:image/jpeg;base64,{_jpeg(c)}"} for c in colors],
        }
    )


def _speech(samples: int = 24000) -> commands.AppendAudio:
    return commands.AppendAudio(
        audio=struct.pack(f"<{samples}f", *([0.1] * samples)),
        format="pcm_f32le",
        sample_rate_hz=48000,
        is_speech=True,
    )


def _frames(count: int) -> commands.AppendAudio:
    return commands.AppendAudio(video_frames=tuple(_jpeg((10 * i, 0, 0)) for i in range(count)), format="pcm_f32le")


def _chunk_output(request_id: str, frames: int, *, audio: bool) -> OmniRequestOutput:
    multimodal: dict[str, object] = {}
    if audio:
        multimodal["audio"] = np.full((frames * 2000, 2), 0.25, dtype=np.float32)
    return OmniRequestOutput.from_diffusion(
        request_id=request_id,
        images=[np.zeros((frames, 16, 24, 3), dtype=np.uint8)],
        multimodal_output=multimodal,
        final_output_type="video",
        finished=False,
    )


def _request_id(epoch: int = 0) -> str:
    return duplex_resource_request_id(DuplexFence(SESSION_ID, epoch=epoch), "stage0")


async def _start(orchestrator: DuplexOrchestrator, *, epoch: int = 0) -> None:
    """The stage scheduled the request: it takes interactions from now on."""
    started = OmniRequestOutput.from_diffusion(request_id=_request_id(epoch), images=[], finished=False)
    started.custom_output = {DIFFUSION_REQUEST_LIFECYCLE_KEY: DIFFUSION_REQUEST_STARTED}
    await orchestrator._handle_processed_outputs(0, 0, [started])
    await _settle(orchestrator, session_id=SESSION_ID)


async def _render(orchestrator: DuplexOrchestrator, frames: int, *, audio: bool) -> None:
    await orchestrator._handle_processed_outputs(0, 0, [_chunk_output(_request_id(), frames, audio=audio)])
    await _settle(orchestrator, session_id=SESSION_ID)


def _unit(prompt: dict) -> dict:
    return prompt["multi_modal_data"][UNIT_KEY]


def _deltas(events: list) -> list[dict]:
    return [
        event for event in (getattr(e, "payload", e) for e in events) if _type(event) == "response.output_audio.delta"
    ]


def _type(event: object) -> str | None:
    if isinstance(event, dict):
        return event.get("type")
    return getattr(event, "type", None)


def _field(event: object, name: str) -> object:
    if isinstance(event, dict):
        return event.get(name)
    return getattr(event, name, None)


@pytest.mark.asyncio
async def test_avatar_units_feed_one_request_and_deltas_carry_their_frames() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))

    await _send(orchestrator, _speech(48000))  # one append, two 0.5 s units
    ((request_id, opening, params),) = [call[:3] for call in client.add_request_calls]
    assert request_id == _request_id() and opening["prompt"] == "a person talks"
    assert params.emit_request_lifecycle
    assert not client.interactions  # the worker has no state for the request yet
    await _start(orchestrator)
    ((target, event),) = client.interactions
    assert target == request_id
    assert _unit(opening)[UNIT_AUDIO_KEY].shape == _unit(event)[UNIT_AUDIO_KEY].shape == (24000,)
    # The prompt and the portrait go with the opening unit only.
    assert len(_unit(opening)[UNIT_REFERENCES_KEY]) == 1
    assert "prompt" not in event and UNIT_REFERENCES_KEY not in _unit(event)

    await _render(orchestrator, 13, audio=True)
    await _render(orchestrator, 12, audio=True)
    deltas = _deltas(await _drain_events(buffer, output_q))
    assert len(deltas) == 2
    first, second = (_field(delta, "video") for delta in deltas)
    assert (first["frame_start"], first["frame_stop"], first["audio_stop_sample"]) == (0, 13, 26000)
    assert (second["frame_start"], second["frame_stop"], second["audio_stop_sample"]) == (13, 25, 50000)
    assert len(second["frames"]) == 12 and second["codec"] == "jpeg"
    assert _field(deltas[0], "delta") == "wav-26000"
    # Chunks finish as segments: the session request stays open.
    assert request_id in orchestrator.request_states and not client.abort_calls

    await orchestrator._dispatch_message(
        CloseDuplexSessionMessage(control_id="close", session_id=SESSION_ID, reason="test")
    )
    await asyncio.wait_for(rpc_q.get(), timeout=2.0)
    await _settle(orchestrator, session_id=SESSION_ID)
    assert [request_id] in client.abort_calls
    assert not orchestrator._diffusion_streams.open_request_ids


@pytest.mark.asyncio
async def test_avatar_rejects_audio_at_another_rate() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))
    await _send(
        orchestrator,
        commands.AppendAudio(audio=struct.pack("<16000f", *([0.1] * 16000)), format="pcm_f32le", sample_rate_hz=16000),
    )
    assert not client.add_request_calls
    errors = [e for e in await _drain_events(buffer, output_q) if _type(e) == "error"]
    assert errors and "48000" in str(errors[0])
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_session_must_be_input_clocked() -> None:
    orchestrator, _, rpc_q, _ = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    result = await _open(orchestrator, rpc_q, buffer, clock="wall")
    assert "input" in str(result)
    assert orchestrator.session_manager.get(SESSION_ID) is None


@pytest.mark.asyncio
async def test_editing_locks_conditions_and_keeps_rendering_frames() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3EditingDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((0, 200, 0), (0, 0, 200)))

    await _send(orchestrator, _frames(1))
    assert len(client.prompts) == 1  # the head frame renders at once
    await _start(orchestrator)
    await _send(orchestrator, _frames(2))
    assert len(client.prompts) == 1  # then four frames make a unit
    await _send(orchestrator, _frames(2))
    opening, second = client.prompts
    assert len(_unit(opening)[UNIT_VIDEO_FRAMES_KEY]) == 1 and len(_unit(second)[UNIT_VIDEO_FRAMES_KEY]) == 4
    assert len(_unit(opening)[UNIT_REFERENCES_KEY]) == 2
    assert UNIT_REFERENCES_KEY not in _unit(second)

    await _send(orchestrator, _image_item((90, 90, 90)))
    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "make it snow"}))
    errors = _errors(await _drain_events(buffer, output_q))
    assert [_field(error, "code") for error in errors] == ["references_locked", "instructions_update_unsupported"]
    assert all("response.cancel" in str(error) for error in errors)
    await _send(orchestrator, _frames(4))
    assert len(client.prompts) == 3
    assert all("prompt" not in prompt and UNIT_REFERENCES_KEY not in _unit(prompt) for prompt in client.prompts[1:])
    assert len(client.add_request_calls) == 1

    await _render(orchestrator, 1, audio=False)
    deltas = _deltas(await _drain_events(buffer, output_q))
    assert len(deltas) == 1
    assert _field(deltas[0], "delta") == "wav-2000"  # one frame of silence keeps the audio clock
    assert _field(deltas[0], "video")["frame_stop"] == 1
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_editing_refuses_audio() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3EditingDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((0, 200, 0)))
    await _send(orchestrator, _speech())
    assert not client.add_request_calls
    errors = [e for e in await _drain_events(buffer, output_q) if _type(e) == "error"]
    assert errors
    await orchestrator.session_manager.shutdown()


def _errors(events: list) -> list[object]:
    return [event for event in events if _type(event) == "error"]


@pytest.mark.asyncio
async def test_editing_can_choose_references_before_the_first_frame() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3EditingDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    for swap in range(12):
        await _send(orchestrator, _image_item((10 * swap, 0, 0)))
    await _send(orchestrator, _frames(1))
    assert not _errors(await _drain_events(buffer, output_q))
    assert len(client.prompts) == 1
    assert _unit(client.prompts[0])[UNIT_REFERENCES_KEY] == [base64.b64decode(_jpeg((110, 0, 0)))]
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_too_many_editing_references_are_refused_and_the_session_goes_on() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3EditingDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((0, 200, 0)))
    await _send(orchestrator, _image_item((1, 1, 1), (2, 2, 2), (3, 3, 3)))
    errors = _errors(await _drain_events(buffer, output_q))
    assert len(errors) == 1 and "at most 2" in str(errors[0])
    await _send(orchestrator, _frames(1))
    assert len(_unit(client.prompts[0])[UNIT_REFERENCES_KEY]) == 1
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_a_new_portrait_is_refused_once_speech_was_sent() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))
    await _send(orchestrator, _image_item((0, 100, 50)))  # still free to change
    await _send(orchestrator, _speech())
    assert not _errors(await _drain_events(buffer, output_q))

    await _send(orchestrator, _image_item((50, 50, 250)))
    errors = _errors(await _drain_events(buffer, output_q))
    assert len(errors) == 1 and "portrait is fixed" in str(errors[0])
    await _start(orchestrator)
    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "a person smiles"}))
    await _send(orchestrator, _speech())  # the rollout goes on
    assert len(client.prompts) == 2
    assert client.prompts[1]["prompt"] == "a person smiles"
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("plugin_cls", "command"), [(ViduS3AvatarDuplexPlugin, _speech()), (ViduS3EditingDuplexPlugin, _frames(1))]
)
async def test_a_request_that_fails_to_open_leaves_no_stream_or_conditions(plugin_cls, command) -> None:
    plugin = plugin_cls(_encode_audio)
    orchestrator, client, rpc_q, _ = _build(plugin)
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))

    async def refuse(*args, **kwargs):
        assert plugin._pending_conditions
        refused.set()
        raise RuntimeError("stage refused the request")

    refused = asyncio.Event()
    client.add_request_async = refuse
    await _send(orchestrator, command)
    assert refused.is_set()
    assert not plugin._pending_conditions
    assert not orchestrator._diffusion_streams.open_request_ids
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_a_refused_interaction_ends_the_session_and_aborts_the_request() -> None:
    orchestrator, client, rpc_q, _ = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))
    await _send(orchestrator, _speech())
    await _start(orchestrator)

    async def refuse(request_id, interaction):
        raise ValueError("stage refused the unit")

    client.submit_interaction_async = refuse
    await _send(orchestrator, _speech())
    for _ in range(20):
        await asyncio.sleep(0.01)
    assert [_request_id()] in client.abort_calls
    assert not orchestrator._diffusion_streams.open_request_ids
    assert orchestrator.session_manager.get(SESSION_ID) is None
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_appends_do_not_wait_for_the_chunk_being_rendered() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))
    await _send(orchestrator, _speech())
    await _start(orchestrator)
    # The stage answers an interaction only at a chunk boundary.
    boundary = asyncio.Event()
    deliver = client.submit_interaction_async

    async def answer_at_boundary(request_id, interaction):
        await boundary.wait()
        await deliver(request_id, interaction)

    client.submit_interaction_async = answer_at_boundary
    await asyncio.wait_for(_send(orchestrator, _speech(48000)), timeout=2.0)
    assert not client.interactions
    boundary.set()
    for _ in range(5):
        await asyncio.sleep(0)
    assert len(client.interactions) == 2
    assert not _errors(await _drain_events(buffer, output_q))
    await orchestrator.session_manager.shutdown()


def test_video_buffer_cuts_one_frame_then_four_and_never_goes_back() -> None:
    buffer = ViduS3VideoAppendBuffer()
    append = buffer.prepare_append(
        {"video_frames": list("abcdef")}, operation_id="1", chunk_period_ms=EDITING_CHUNK_PERIOD_MS, allow_emit=True
    )
    assert append is not None and append.payload["video_frames"] == ["a"]
    backlog = buffer.prepare_backlog(operation_id="2", chunk_period_ms=EDITING_CHUNK_PERIOD_MS)
    assert backlog is not None and backlog.payload["video_frames"] == list("bcde")
    append.rollback()
    assert buffer.pending_byte_count == 6 and not backlog.active
    retry = buffer.prepare_backlog(operation_id="3", chunk_period_ms=EDITING_CHUNK_PERIOD_MS)
    assert retry is not None and retry.payload["video_frames"] == list("abcd")
    buffer.clear()
    assert not buffer.has_pending() and not buffer.has_ready_unit(chunk_period_ms=EDITING_CHUNK_PERIOD_MS)


@pytest.mark.parametrize(
    ("options", "accepted"),
    [
        ({"max_sessions": 1}, True),
        ({"max_sessions": 2}, False),
        ({"max_sessions": 2, "replica_policy": "least_sessions", "max_sessions_per_replica": 1}, True),
        ({"max_sessions": 2, "replica_policy": "least_sessions", "max_sessions_per_replica": 2}, False),
    ],
)
def test_a_replica_serves_one_session(options: dict, accepted: bool) -> None:
    plugin = ViduS3AvatarDuplexPlugin(_encode_audio)
    config = DuplexSessionRuntimeConfig(**options)

    def validate() -> None:
        plugin.configure_server(config)
        validate_duplex_replica_policy(plugin, config)

    if accepted:
        validate()
    else:
        with pytest.raises(ValueError, match="replica"):
            validate()


@pytest.mark.asyncio
async def test_a_cancel_restarts_the_rollout_and_frees_the_portrait() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))
    await _send(orchestrator, _speech())
    await _render(orchestrator, 13, audio=True)
    await _send(orchestrator, commands.CancelResponse())
    await _send(orchestrator, _image_item((50, 50, 250)))
    await _send(orchestrator, _speech())
    assert not _errors(await _drain_events(buffer, output_q))
    first, second = client.add_request_calls
    assert first[0] != second[0] and [first[0]] in client.abort_calls
    assert orchestrator._diffusion_streams.open_request_ids == (second[0],)
    assert _unit(first[1])[UNIT_REFERENCES_KEY] != _unit(second[1])[UNIT_REFERENCES_KEY]
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_editing_restarted_by_a_cancel_opens_with_a_whole_unit() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3EditingDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((0, 200, 0)))
    await _send(orchestrator, _frames(1))
    await _render(orchestrator, 1, audio=False)
    await _send(orchestrator, commands.CancelResponse())
    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "make it snow"}))
    await _send(orchestrator, _image_item((90, 90, 90), (0, 0, 200)))
    await _send(orchestrator, _frames(4))
    await _send(orchestrator, _frames(4))
    assert not _errors(await _drain_events(buffer, output_q))
    await _start(orchestrator, epoch=1)
    assert [len(_unit(call[1])[UNIT_VIDEO_FRAMES_KEY]) for call in client.add_request_calls] == [1, 4]
    restarted = client.add_request_calls[1][1]
    assert restarted["prompt"] == "make it snow"
    assert len(_unit(restarted)[UNIT_REFERENCES_KEY]) == 2
    ((target, event),) = client.interactions
    assert "prompt" not in event and UNIT_REFERENCES_KEY not in _unit(event)
    assert target == _request_id(1) and len(_unit(event)[UNIT_VIDEO_FRAMES_KEY]) == 4
    await orchestrator.session_manager.shutdown()
