# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""A duplex session on a diffusion stage: each unit is one AR-Diffusion tick request (Vidu S3)."""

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
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionTickRequest
from vllm_omni.model_executor.models.vidu_s3.duplex.plugin import (
    TICK_REFERENCES_KEY,
    TICK_VIDEO_FRAMES_KEY,
    ViduS3AvatarDuplexPlugin,
    ViduS3EditingDuplexPlugin,
)
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SESSION_ID = "vidu-duplex"


def _jpeg(color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _build(plugin) -> tuple[DuplexOrchestrator, FakeStageClient, asyncio.Queue, asyncio.Queue]:
    client = FakeStageClient(stage_type="diffusion", final_output=True)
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


def _tick_output(unit_id: str, frames: int, *, audio: bool) -> OmniRequestOutput:
    multimodal: dict[str, object] = {}
    if audio:
        multimodal["audio"] = np.full((frames * 2000, 2), 0.25, dtype=np.float32)
    return OmniRequestOutput.from_diffusion(
        request_id=unit_id,
        images=[np.zeros((frames, 16, 24, 3), dtype=np.uint8)],
        multimodal_output=multimodal,
        final_output_type="video",
    )


def _tick(call: tuple) -> tuple[str, dict, ARDiffusionTickRequest]:
    unit_id, prompt, params = call[0], call[1], call[2]
    return unit_id, prompt, ARDiffusionTickRequest.from_extra_args(params.extra_args)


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
async def test_avatar_units_run_as_ticks_and_deltas_carry_their_frames() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3AvatarDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((200, 100, 50)))

    await _send(orchestrator, _speech(48000))  # one append, two 0.5 s units
    assert len(client.add_request_calls) == 2
    request_id = duplex_resource_request_id(DuplexFence(SESSION_ID, epoch=0), "stage0")
    (unit0, prompt0, tick0), (unit1, prompt1, tick1) = map(_tick, client.add_request_calls)
    assert (tick0.chunk_index, tick0.reset, tick1.chunk_index, tick1.reset) == (0, True, 1, False)
    assert tick0.session_id == tick1.session_id and tick0.prompt == "a person talks"
    assert unit0 != unit1 and request_id not in (unit0, unit1)
    samples, rate = prompt0["multi_modal_data"]["audio"]
    assert rate == 48000 and samples.shape == (24000,)
    # The portrait goes with the first tick only.
    assert len(prompt0["multi_modal_data"][TICK_REFERENCES_KEY]) == 1
    assert TICK_REFERENCES_KEY not in prompt1["multi_modal_data"]

    await orchestrator._handle_processed_outputs(0, 0, [_tick_output(unit0, 13, audio=True)])
    await orchestrator._handle_processed_outputs(0, 0, [_tick_output(unit1, 12, audio=True)])
    await _settle(orchestrator, session_id=SESSION_ID)
    deltas = _deltas(await _drain_events(buffer, output_q))
    assert len(deltas) == 2
    first, second = (_field(delta, "video") for delta in deltas)
    assert (first["frame_start"], first["frame_stop"], first["audio_stop_sample"]) == (0, 13, 26000)
    assert (second["frame_start"], second["frame_stop"], second["audio_stop_sample"]) == (13, 25, 50000)
    assert len(second["frames"]) == 12 and second["codec"] == "jpeg"
    assert _field(deltas[0], "delta") == "wav-26000"
    # Units finish as segments: the session request stays open.
    assert request_id in orchestrator.request_states

    await orchestrator._dispatch_message(
        CloseDuplexSessionMessage(control_id="close", session_id=SESSION_ID, reason="test")
    )
    await asyncio.wait_for(rpc_q.get(), timeout=2.0)
    await _settle(orchestrator, session_id=SESSION_ID)
    rpcs = [call for call in client.collective_rpc_calls if call[0] == "close_ar_diffusion_session"]
    assert rpcs and rpcs[0][2] == (tick0.session_id,)
    assert not orchestrator._diffusion_unit_owners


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
async def test_editing_frames_and_reference_swap_ride_on_ticks() -> None:
    orchestrator, client, rpc_q, output_q = _build(ViduS3EditingDuplexPlugin(_encode_audio))
    buffer = DuplexOutputBuffer(max_bytes=16 * 1024 * 1024, max_events=512)
    await _open(orchestrator, rpc_q, buffer)
    await _send(orchestrator, _image_item((0, 200, 0), (0, 0, 200)))

    await _send(orchestrator, _frames(2))
    assert not client.add_request_calls  # four frames make a unit
    await _send(orchestrator, _frames(2))
    await _send(orchestrator, _frames(2))
    await _send(orchestrator, _frames(2))
    assert len(client.add_request_calls) == 2
    (unit0, prompt0, tick0), (unit1, prompt1, _) = map(_tick, client.add_request_calls)
    assert tick0.reset and len(prompt0["multi_modal_data"][TICK_VIDEO_FRAMES_KEY]) == 4
    assert len(prompt0["multi_modal_data"][TICK_REFERENCES_KEY]) == 2
    assert TICK_REFERENCES_KEY not in prompt1["multi_modal_data"]

    # A new image item is the new reference set; the next tick carries it.
    await _send(orchestrator, _image_item((90, 90, 90)))
    await _send(orchestrator, _frames(2))
    await _send(orchestrator, _frames(2))
    _, prompt2, tick2 = _tick(client.add_request_calls[2])
    assert tick2.chunk_index == 2 and len(prompt2["multi_modal_data"][TICK_REFERENCES_KEY]) == 1

    # A prompt update reaches the next tick.
    await _send(orchestrator, commands.UpdateSession(patch={"instructions": "make it snow"}))
    await _send(orchestrator, _frames(4))
    _, _, tick3 = _tick(client.add_request_calls[3])
    assert tick3.prompt == "make it snow"

    await orchestrator._handle_processed_outputs(0, 0, [_tick_output(unit0, 1, audio=False)])
    await _settle(orchestrator, session_id=SESSION_ID)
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
