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
from vllm_omni.diffusion.data import (
    DIFFUSION_REQUEST_LIFECYCLE_KEY,
    DIFFUSION_REQUEST_STARTED,
    STREAM_UNIT_CONDITION_KEY,
    STREAM_UNIT_PREPARED_KEY,
)
from vllm_omni.diffusion.models.vidu_s3.rollout import (
    REFERENCE_ENCODING_FAILED,
    UNIT_AUDIO_KEY,
    UNIT_KEY,
    UNIT_REFERENCES_KEY,
    UNIT_VIDEO_FRAMES_KEY,
)
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.config import DuplexConfigError, DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import (
    DuplexFence,
    DuplexStageRequestContext,
    DuplexStageSubmission,
    duplex_resource_request_id,
)
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.messages import (
    CloseDuplexSessionMessage,
    DuplexControlResultMessage,
    DuplexSessionCommandMessage,
    OpenDuplexSessionMessage,
)
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext, validate_duplex_replica_policy
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
from vllm_omni.entrypoints.duplex.audio_encoding import encode_audio
from vllm_omni.model_executor.models.vidu_s3.duplex.config import (
    EDITING_CHUNK_PERIOD_MS,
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


def _truncated_jpeg() -> str:
    """A JPEG whose header is fine and whose pixels are cut off."""
    data = base64.b64decode(_jpeg((10, 200, 30), (64, 64)))
    return base64.b64encode(data[:-40]).decode("ascii")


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


@pytest.mark.parametrize("plugin_cls", [ViduS3AvatarDuplexPlugin, ViduS3EditingDuplexPlugin])
def test_advertised_output_modalities_are_requestable(plugin_cls) -> None:
    capabilities = plugin_cls(_encode_audio).capabilities(max_sessions=1)
    advertised = sorted(capabilities.supported_output_modalities)
    assert capabilities.resolve_output_modalities(advertised) == ["audio"]


@pytest.mark.asyncio
@pytest.mark.parametrize("uses_stream", [True, False])
async def test_a_diffusion_stage_streams_only_for_a_plugin_that_asks(mocker, uses_stream: bool) -> None:
    plugin = ViduS3AvatarDuplexPlugin(_encode_audio)
    plugin.uses_diffusion_stream = uses_stream
    orchestrator, *_ = _build(plugin)
    stream_submit = mocker.patch.object(orchestrator, "_submit_diffusion_append")
    claim_outputs = mocker.patch.object(orchestrator._diffusion_streams, "claim_outputs", return_value=[])
    turn_submit = mocker.patch.object(orchestrator, "_stage_input_submission", side_effect=RuntimeError("turn path"))
    context = DuplexStageRequestContext(
        request_id=_request_id(),
        session_id=SESSION_ID,
        fence=DuplexFence(SESSION_ID),
        stage_id=0,
        final_stage_id=0,
        config_generation=0,
        sampling_params=orchestrator.sampling_defaults(),
    )
    submission = DuplexStageSubmission(context=context, prompt={}, already_submitted=False, resumable=False)

    if uses_stream:
        await orchestrator.submit(submission)
    else:
        with pytest.raises(RuntimeError, match="turn path"):
            await orchestrator.submit(submission)
    await orchestrator._handle_processed_outputs(0, 0, [_chunk_output(_request_id(), 1, audio=False)])

    assert stream_submit.await_count == claim_outputs.call_count == int(uses_stream)
    assert turn_submit.call_count == int(not uses_stream)
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_avatar_units_feed_one_request_and_deltas_carry_their_frames() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))

    assert len(client.add_request_calls) == 1  # the head can run before speech
    await _send(orchestrator, _speech(48000))  # one append, two 0.5 s units
    ((request_id, opening, params),) = [call[:3] for call in client.add_request_calls]
    assert request_id == _request_id() and opening["prompt"] == "a person talks"
    assert params.emit_request_lifecycle
    assert not client.interactions  # the worker has no state for the request yet
    await _start(orchestrator)
    ((target, first_audio), (_, event)) = client.interactions
    assert UNIT_AUDIO_KEY not in _unit(opening)
    assert target == request_id
    assert _unit(first_audio)[UNIT_AUDIO_KEY].shape == _unit(event)[UNIT_AUDIO_KEY].shape == (24000,)
    # The prompt and the portrait go with the opening unit only.
    assert len(_unit(opening)[UNIT_REFERENCES_KEY]) == 1
    assert "prompt" not in event and UNIT_REFERENCES_KEY not in _unit(event)

    prepared = OmniRequestOutput.from_diffusion(request_id=request_id, images=[], finished=False)
    prepared.custom_output = {STREAM_UNIT_PREPARED_KEY: True}
    await orchestrator._handle_processed_outputs(0, 0, [prepared])
    await _settle(orchestrator, session_id=SESSION_ID)
    events = await _drain_events(buffer, output_q)
    assert not _deltas(events) and not _errors(events)
    assert not any(_type(event) == "input_audio_buffer.processed" for event in events)
    await _render(orchestrator, 13, audio=True)
    outcome = {"type": "prompt.applied", "revision": 2, "chunk_seq": 1}
    rendered = _chunk_output(request_id, 12, audio=True)
    rendered.multimodal_output["metadata"] = {"vidu_s3": {"updates": [outcome]}}
    await orchestrator._handle_processed_outputs(0, 0, [rendered])
    await _settle(orchestrator, session_id=SESSION_ID)
    deltas = _deltas(await _drain_events(buffer, output_q))
    assert len(deltas) == 2
    first, second = (_field(delta, "video") for delta in deltas)
    assert isinstance(first, dict) and isinstance(second, dict)
    assert (first["frame_start"], first["frame_stop"], first["audio_stop_sample"]) == (0, 13, 26000)
    assert (second["frame_start"], second["frame_stop"], second["audio_stop_sample"]) == (13, 25, 50000)
    assert second["updates"] == [outcome]
    assert len(second["frames"]) == 12 and second["codec"] == "jpeg"
    assert _field(deltas[0], "delta") == "wav-26000"
    # Chunks finish as segments: the session request stays open.
    assert request_id in orchestrator.request_states and not client.abort_calls

    await orchestrator._dispatch_message(
        CloseDuplexSessionMessage(control_id="close", session_id=SESSION_ID, reason="test")
    )
    await asyncio.wait_for(rpc_q.get(), timeout=2.0)
    await _settle(orchestrator, session_id=SESSION_ID)
    assert client.abort_calls == [[request_id]]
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
    assert len(client.add_request_calls) == 1 and not client.interactions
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
async def test_editing_prepares_conditions_and_switches_in_order() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3EditingDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((0, 200, 0), (0, 0, 200)))

    await _send(orchestrator, _frames(1))
    assert len(client.prompts) == 1
    await _start(orchestrator)
    await _send(orchestrator, _frames(2))
    assert len(client.prompts) == 1
    await _send(orchestrator, _frames(2))
    opening, second = client.prompts
    assert len(_unit(opening)[UNIT_VIDEO_FRAMES_KEY]) == 1 and len(_unit(second)[UNIT_VIDEO_FRAMES_KEY]) == 4
    assert len(_unit(opening)[UNIT_REFERENCES_KEY]) == 2
    assert UNIT_REFERENCES_KEY not in _unit(second)

    await _send(orchestrator, _image_item((90, 90, 90)))
    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "make it snow"}))
    assert not _errors(await _drain_events(buffer, output_q))
    assert _unit(client.prompts[2])[UNIT_REFERENCES_KEY]
    assert _unit(client.prompts[3])["prepare"] == "make it snow"

    async def acknowledge(revision, ready):
        output = OmniRequestOutput.from_diffusion(request_id=_request_id(), images=[], finished=False)
        output.custom_output = {
            STREAM_UNIT_PREPARED_KEY: True,
            STREAM_UNIT_CONDITION_KEY: {"revision": revision, "ready": ready},
        }
        await orchestrator._handle_processed_outputs(0, 0, [output])
        await _settle(orchestrator, session_id=SESSION_ID)

    await acknowledge(1, True)
    await _send(orchestrator, _frames(4))
    await _send(orchestrator, _frames(1))
    assert len(client.prompts) == 5
    await acknowledge(2, True)
    assert len(client.prompts) == 6
    await acknowledge(2, True)  # A duplicate must not schedule another head.
    await _send(orchestrator, _frames(4))
    assert [len(_unit(p)[UNIT_VIDEO_FRAMES_KEY]) for p in client.prompts[4:]] == [4, 1, 4]
    assert _unit(client.prompts[5])["switch_revision"] == 2
    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "new"}))
    await acknowledge(3, False)
    await _send(orchestrator, _frames(4))
    assert len(_unit(client.prompts[-1])[UNIT_VIDEO_FRAMES_KEY]) == 4
    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "new"}))
    assert _unit(client.prompts[-1])["revision"] == 4
    assert len(client.add_request_calls) == 1

    await _render(orchestrator, 1, audio=False)
    deltas = _deltas(await _drain_events(buffer, output_q))
    assert len(deltas) == 1
    assert _field(deltas[0], "delta") == "wav-2000"  # one frame of silence keeps the audio clock
    video = _field(deltas[0], "video")
    assert isinstance(video, dict) and video["frame_stop"] == 1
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


async def _acknowledge(
    orchestrator: DuplexOrchestrator, revision: int, ready: bool, *, reason: str = REFERENCE_ENCODING_FAILED
) -> None:
    output = OmniRequestOutput.from_diffusion(request_id=_request_id(), images=[], finished=False)
    output.custom_output = {
        STREAM_UNIT_PREPARED_KEY: True,
        STREAM_UNIT_CONDITION_KEY: {"revision": revision, "ready": ready, **({} if ready else {"reason": reason})},
    }
    await orchestrator._handle_processed_outputs(0, 0, [output])
    await _settle(orchestrator, session_id=SESSION_ID)


async def _open_avatar_rollout():
    """An Avatar session with its first chunk rendered."""
    orchestrator, client, rpc_q, output_q = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))
    await _start(orchestrator)
    await _send(orchestrator, _speech())
    await _render(orchestrator, 13, audio=True)
    return orchestrator, client, buffer, output_q


@pytest.mark.asyncio
async def test_avatar_updates_and_reset_stay_independent_within_one_request() -> None:
    orchestrator, client, buffer, output_q = await _open_avatar_rollout()
    client.interactions.clear()

    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "a person smiles"}))
    await _send(orchestrator, _image_item((50, 50, 250)))
    await _send(orchestrator, commands.ResetKV())
    await _send(orchestrator, _speech())
    prompt, reference, reset, speech = (_unit(event) for _, event in client.interactions)

    assert prompt == {"prepare": "a person smiles", "revision": 2}
    assert reference["revision"] == 3
    assert reference[UNIT_REFERENCES_KEY] == [base64.b64decode(_jpeg((50, 50, 250)))]
    assert reset == {"prepare": "", "reset_kv": 4}
    assert set(speech) == {UNIT_AUDIO_KEY}

    # None of them is a cancel: one request, and the output timeline goes on.
    await _render(orchestrator, 13, audio=True)
    events = await _drain_events(buffer, output_q)
    assert not _errors(events)
    spans = []
    for delta in _deltas(events):
        video = _field(delta, "video")
        assert isinstance(video, dict)
        spans.append((video["chunk_index"], video["frame_start"], video["frame_stop"]))
    assert spans == [(0, 0, 13), (1, 13, 26)]
    assert len(client.add_request_calls) == 1 and not client.abort_calls
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_a_prompt_update_never_moves_the_portrait() -> None:
    orchestrator, client, *_ = await _open_avatar_rollout()
    await _send(orchestrator, _image_item((0, 0, 250)))
    await _acknowledge(orchestrator, 2, True)
    # The older portrait is now the latest one left in the history.
    await _send(orchestrator, commands.DeleteItem(item_id="img-250"))
    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "a person smiles"}))
    assert _unit(client.prompts[-1]) == {"prepare": "a person smiles", "revision": 3}
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_a_portrait_the_stage_refused_can_be_sent_again() -> None:
    orchestrator, client, *_ = await _open_avatar_rollout()
    count = len(client.prompts)
    await _send(orchestrator, _image_item((50, 50, 250)))
    await _send(orchestrator, _image_item((50, 50, 250)))  # unanswered: nothing new to send
    assert len(client.prompts) == count + 1
    await _acknowledge(orchestrator, 2, False)
    await _send(orchestrator, _image_item((200, 100, 50)))  # the portrait still on screen
    assert len(client.prompts) == count + 1
    await _send(orchestrator, _image_item((50, 50, 250)))
    assert len(client.prompts) == count + 2 and _unit(client.prompts[-1])["revision"] == 3
    await orchestrator.session_manager.shutdown()


async def _open_editing_rollout():
    """An Editing session with its first chunk rendered from a green reference."""
    orchestrator, client, rpc_q, output_q = _build(ViduS3EditingDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))
    await _start(orchestrator)
    await _send(orchestrator, _frames(1))
    await _render(orchestrator, 1, audio=False)
    return orchestrator, client, buffer, output_q


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("open_rollout", "media"), [(_open_avatar_rollout, _speech()), (_open_editing_rollout, _frames(1))]
)
async def test_an_undecodable_reference_is_refused_and_never_used(open_rollout, media) -> None:
    orchestrator, client, buffer, output_q = await open_rollout()
    good = [base64.b64decode(_jpeg((200, 100, 50)))]
    count = len(client.prompts)
    broken = {"type": "input_image", "image_url": f"data:image/jpeg;base64,{_truncated_jpeg()}"}
    await _send(
        orchestrator,
        commands.CreateItem(item={"id": "img-broken", "type": "message", "role": "user", "content": [broken]}),
    )
    (error,) = _errors(await _drain_events(buffer, output_q))
    assert _field(error, "code") == "invalid_image"
    assert len(client.prompts) == count

    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "make it snow"}))
    assert _unit(client.prompts[-1])["prepare"] == "make it snow"
    assert UNIT_REFERENCES_KEY not in _unit(client.prompts[-1])
    await _send(orchestrator, commands.CancelResponse())
    await _send(orchestrator, media)
    assert _unit(client.add_request_calls[1][1])[UNIT_REFERENCES_KEY] == good
    assert not _errors(await _drain_events(buffer, output_q))
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("open_rollout", "media"), [(_open_avatar_rollout, _speech()), (_open_editing_rollout, _frames(1))]
)
async def test_a_reference_the_stage_refused_is_not_sent_again_on_its_own(open_rollout, media) -> None:
    orchestrator, client, *_ = await open_rollout()
    good = [base64.b64decode(_jpeg((200, 100, 50)))]
    await _send(orchestrator, _image_item((0, 0, 250)))
    await _acknowledge(orchestrator, _unit(client.prompts[-1])["revision"], False)

    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "make it snow"}))
    assert _unit(client.prompts[-1])["prepare"] == "make it snow"
    assert UNIT_REFERENCES_KEY not in _unit(client.prompts[-1])
    # The client may still ask for it again.
    await _send(orchestrator, _image_item((0, 0, 250)))
    retried = _unit(client.prompts[-1])
    assert retried[UNIT_REFERENCES_KEY] == [base64.b64decode(_jpeg((0, 0, 250)))]
    await _acknowledge(orchestrator, retried["revision"], False)
    await _send(orchestrator, commands.CancelResponse())
    await _send(orchestrator, media)
    assert _unit(client.add_request_calls[1][1])[UNIT_REFERENCES_KEY] == good
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_a_failed_editing_prompt_does_not_blame_the_reference() -> None:
    orchestrator, client, *_ = await _open_editing_rollout()
    await _send(orchestrator, _image_item((0, 0, 250)))
    await _acknowledge(orchestrator, _unit(client.prompts[-1])["revision"], False, reason="prompt_encoding_failed")
    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "make it snow"}))
    assert _unit(client.prompts[-1])[UNIT_REFERENCES_KEY] == [base64.b64decode(_jpeg((0, 0, 250)))]
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_an_undecodable_camera_frame_costs_only_its_append() -> None:
    orchestrator, client, buffer, output_q = await _open_editing_rollout()
    await _drain_events(buffer, output_q)
    count = len(client.prompts)
    good = _frames(4).video_frames
    await _send(orchestrator, commands.AppendAudio(video_frames=good[:2], format="pcm_f32le"))
    await _send(orchestrator, commands.AppendAudio(video_frames=(good[2], _truncated_jpeg()), format="pcm_f32le"))
    (error,) = _errors(await _drain_events(buffer, output_q))
    assert _field(error, "code") == "bad_event"
    assert len(client.prompts) == count and orchestrator.session_manager.get(SESSION_ID) is not None
    await _send(orchestrator, commands.AppendAudio(video_frames=good[2:], format="pcm_f32le"))
    assert _unit(client.prompts[-1])[UNIT_VIDEO_FRAMES_KEY] == [base64.b64decode(frame) for frame in good]
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("plugin_cls", [ViduS3AvatarDuplexPlugin, ViduS3EditingDuplexPlugin])
async def test_a_kv_reset_without_a_rollout_is_refused_and_the_session_goes_on(plugin_cls) -> None:
    orchestrator, client, rpc_q, output_q = _build(plugin_cls(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, commands.ResetKV(event_id="reset-1"))
    (error,) = _errors(await _drain_events(buffer, output_q))
    assert "kv_reset_unavailable" in str(error) and "reset-1" in str(error)
    await _send(orchestrator, _image_item((200, 100, 50)))
    await _send(orchestrator, _speech() if plugin_cls is ViduS3AvatarDuplexPlugin else _frames(1))
    assert len(client.add_request_calls) == 1
    assert not _errors(await _drain_events(buffer, output_q))
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_an_editing_kv_reset_takes_the_next_camera_frame_as_its_head() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3EditingDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((0, 200, 0)))
    await _send(orchestrator, _frames(1))
    await _start(orchestrator)

    await _send(orchestrator, _frames(2))
    assert not client.interactions
    await _send(orchestrator, commands.ResetKV())  # a buffered frame is enough for the head
    ((_, event),) = client.interactions
    assert _unit(event)["reset_kv"] == 1 and len(_unit(event)[UNIT_VIDEO_FRAMES_KEY]) == 1

    # Preparing a new prompt leaves a reset that still waits for its frame alone.
    await _send(orchestrator, commands.ClearInput())
    await _send(orchestrator, commands.ResetKV())
    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "make it snow"}))
    await _acknowledge(orchestrator, 3, True)
    await _send(orchestrator, _frames(5))
    units = [_unit(event) for _, event in client.interactions[-2:]]
    assert [len(unit[UNIT_VIDEO_FRAMES_KEY]) for unit in units] == [1, 4]
    assert (units[0]["reset_kv"], units[0]["switch_revision"]) == (2, 3)
    assert set(units[1]) == {UNIT_VIDEO_FRAMES_KEY}
    assert not _errors(await _drain_events(buffer, output_q))
    assert len(client.add_request_calls) == 1
    await orchestrator.session_manager.shutdown()


def test_video_buffer_rollback_restores_the_reason_for_a_head() -> None:
    buffer = ViduS3VideoAppendBuffer()
    frames = [_jpeg((10 * i, 0, 0)) for i in range(2)]
    buffer.open_head("reset_kv", 7)
    append = buffer.prepare_append(
        {"video_frames": frames[:2]}, operation_id="1", chunk_period_ms=EDITING_CHUNK_PERIOD_MS, allow_emit=True
    )
    assert append is not None and append.payload["head"] == {"reset_kv": 7}
    append.rollback()
    retry = buffer.prepare_backlog(operation_id="2", chunk_period_ms=EDITING_CHUNK_PERIOD_MS)
    assert (
        retry is not None and retry.payload["head"] == {"reset_kv": 7} and retry.payload["video_frames"] == frames[:1]
    )
    assert not buffer.has_ready_unit(chunk_period_ms=EDITING_CHUNK_PERIOD_MS)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("plugin_cls", "command"), [(ViduS3AvatarDuplexPlugin, _speech()), (ViduS3EditingDuplexPlugin, _frames(1))]
)
async def test_a_request_that_fails_to_open_leaves_no_stream_or_conditions(plugin_cls, command) -> None:
    plugin = plugin_cls(_encode_audio)
    orchestrator, client, rpc_q, _ = _build(plugin)
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    if plugin.task == "editing":
        await _send(orchestrator, _image_item((200, 100, 50)))
    else:
        command = _image_item((200, 100, 50))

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
async def test_a_refused_interaction_ends_the_session_and_aborts_the_request(monkeypatch) -> None:
    orchestrator, client, rpc_q, _ = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))
    await _send(orchestrator, _speech())
    await _start(orchestrator)

    async def refuse(request_id, interaction):
        raise ValueError("stage refused the unit")

    monkeypatch.setattr(client, "submit_interaction_async", refuse)
    await _send(orchestrator, _speech())
    for _ in range(20):
        await asyncio.sleep(0.01)
    assert client.abort_calls == [[_request_id()]]
    assert not orchestrator._diffusion_streams.open_request_ids
    assert orchestrator.session_manager.get(SESSION_ID) is None
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_appends_do_not_wait_for_the_chunk_being_rendered(monkeypatch) -> None:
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

    monkeypatch.setattr(client, "submit_interaction_async", answer_at_boundary)
    await asyncio.wait_for(_send(orchestrator, _speech(48000)), timeout=2.0)
    assert len(client.interactions) == 1
    boundary.set()
    for _ in range(5):
        await asyncio.sleep(0)
    assert len(client.interactions) == 3
    assert not _errors(await _drain_events(buffer, output_q))
    await orchestrator.session_manager.shutdown()


def test_video_buffer_rollback_restores_head_cadence() -> None:
    buffer = ViduS3VideoAppendBuffer()
    frames = [_jpeg((10 * i, 0, 0)) for i in range(6)]
    append = buffer.prepare_append(
        {"video_frames": frames}, operation_id="1", chunk_period_ms=EDITING_CHUNK_PERIOD_MS, allow_emit=True
    )
    assert append is not None and append.payload["video_frames"] == frames[:1]
    backlog = buffer.prepare_backlog(operation_id="2", chunk_period_ms=EDITING_CHUNK_PERIOD_MS)
    assert backlog is not None and backlog.payload["video_frames"] == frames[1:5]
    append.rollback()
    assert buffer.pending_byte_count == sum(map(len, frames)) and not backlog.active
    retry = buffer.prepare_backlog(operation_id="3", chunk_period_ms=EDITING_CHUNK_PERIOD_MS)
    assert retry is not None and retry.payload["video_frames"] == frames[:1]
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
async def test_editing_restarted_by_a_cancel_opens_immediately() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3EditingDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((0, 200, 0)))
    await _send(orchestrator, _frames(1))
    await _render(orchestrator, 1, audio=False)
    await _send(orchestrator, _frames(2))  # discard the partial old group on cancel
    await _send(orchestrator, commands.CancelResponse())
    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "make it snow"}))
    await _send(orchestrator, _image_item((90, 90, 90), (0, 0, 200)))
    await _send(orchestrator, _frames(1))
    assert len(client.add_request_calls) == 2
    await _send(orchestrator, _frames(4))
    assert not _errors(await _drain_events(buffer, output_q))
    await _start(orchestrator, epoch=1)
    assert [len(_unit(call[1])[UNIT_VIDEO_FRAMES_KEY]) for call in client.add_request_calls] == [1, 1]
    restarted = client.add_request_calls[1][1]
    assert restarted["prompt"] == "make it snow"
    assert _unit(restarted)[UNIT_VIDEO_FRAMES_KEY] == [base64.b64decode(_jpeg((0, 0, 0)))]
    assert len(_unit(restarted)[UNIT_REFERENCES_KEY]) == 2
    ((target, event),) = client.interactions
    assert "prompt" not in event and UNIT_REFERENCES_KEY not in _unit(event)
    assert target == _request_id(1) and len(_unit(event)[UNIT_VIDEO_FRAMES_KEY]) == 4
    await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_avatar_clear_preserves_controls_and_reuses_stream():
    orch, client, rpc, output = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orch, rpc, buffer)
    await _send(orch, _image_item((10, 20, 30)))
    await _send(orch, _speech(25000))
    await _send(orch, commands.UpdateSession(patch={"instructions": "smile"}))
    await _send(orch, commands.ClearInput())
    await _start(orch)
    assert len(client.interactions) == 1
    assert _unit(client.prompts[-1])["prepare"] == "smile"
    await _send(orch, _speech(23000))
    assert len(client.interactions) == 1
    await _send(orch, _speech(1000))
    assert len(client.interactions) == 2 and len(client.add_request_calls) == 1
    await _render(orch, 13, audio=True)
    events = await _drain_events(buffer, output)
    assert not _errors(events) and len(_deltas(events)) == 1
    assert "input_cleared" in str(events)
    assert not orch.session_manager.runners[SESSION_ID]._input_clock.has_open_units()
    await orch.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("samples", [5000, 24000])
async def test_avatar_close_drains_last_unit(samples):
    orch, client, rpc, output = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orch, rpc, buffer)
    await _send(orch, _image_item((10, 20, 30)))
    await _start(orch)
    await _send(orch, _speech(samples))
    await _send(orch, commands.CloseSession())
    assert SESSION_ID in orch.session_manager.runners
    ((_, last),) = client.interactions
    pcm = _unit(last)[UNIT_AUDIO_KEY]
    assert pcm.shape == (24000,)
    np.testing.assert_allclose(pcm[:samples], 0.1)
    assert not pcm[samples:].any()
    await _render(orch, 13, audio=True)
    events = await _drain_events(buffer, output)
    assert not _errors(events) and len(_deltas(events)) == 1
    assert _type(events[-1]) == "session.closed"
    await orch.session_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("teardown", ["abort", "cleanup", "cleanup_abort"])
async def test_each_teardown_aborts_an_open_stream_once(teardown) -> None:
    orchestrator, client, rpc_q, _ = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))
    await _send(orchestrator, _speech())
    await _start(orchestrator)

    if teardown == "abort":
        await orchestrator.abort_requests([_request_id()])
    else:
        await orchestrator.cleanup([_request_id()], abort=teardown == "cleanup_abort")

    assert client.abort_calls == [[_request_id()]]
    assert not orchestrator._diffusion_streams.open_request_ids
    await orchestrator.session_manager.shutdown()


@pytest.mark.parametrize("plugin_cls", [ViduS3AvatarDuplexPlugin, ViduS3EditingDuplexPlugin])
def test_a_session_cannot_open_at_another_speed(plugin_cls) -> None:
    capabilities = plugin_cls(encode_audio).capabilities(max_sessions=1)
    for speed in (0.5, 2.0):
        with pytest.raises(DuplexConfigError) as refused:
            DuplexSessionConfig(modalities=["audio"], speed=speed).with_output_capabilities(capabilities)
        assert (refused.value.code, refused.value.param) == ("unsupported_parameter", "speed")
    for accepted in (None, 1.0):
        DuplexSessionConfig(modalities=["audio"], speed=accepted).with_output_capabilities(capabilities)


@pytest.mark.asyncio
async def test_a_speed_update_is_refused_and_the_pcm_stays_on_the_video_clock() -> None:
    plugin = ViduS3AvatarDuplexPlugin(encode_audio)
    orchestrator, _, rpc_q, output_q = _build(plugin)
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _drain_events(buffer, output_q)
    await _send(orchestrator, commands.UpdateSession(patch={"audio": {"output": {"speed": 2.0}}}))
    (error,) = _errors(await _drain_events(buffer, output_q))
    assert _field(error, "code") == "unsupported_parameter"
    session = orchestrator.session_manager.get(SESSION_ID)
    assert session.config.speed is None

    context = DuplexDataPlaneContext(response_format="pcm", modalities=("audio",), speed=session.config.speed)
    output = _chunk_output(_request_id(), 12, audio=True)
    (delta,) = plugin.data_plane.project({"data_plane_outputs": [output]}, context=context)
    samples = len(base64.b64decode(delta["audio_data"])) // 2
    video = delta["video"]
    assert samples == video["audio_stop_sample"] - video["audio_start_sample"] == 24000
    assert delta["audio_duration_ms"] == 500
    await orchestrator.session_manager.shutdown()
