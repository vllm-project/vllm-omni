# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Vidu S3 Duplex binary media protocol and input-driven AR-Diffusion scheduling."""

from __future__ import annotations

import asyncio

import pytest

from vllm_omni.diffusion.models.vidu_s3.duplex_plugin import (
    ViduS3DuplexSessionBridge,
    vidu_s3_duplex_capabilities,
    vidu_s3_window_spec,
)
from vllm_omni.engine.duplex.commands import (
    AppendAudio,
    AppendText,
    CloseSession,
    UpdateReferenceImage,
    command_from_realtime,
)
from vllm_omni.engine.duplex.events import VideoDelta
from vllm_omni.experimental.ar_diffusion.input_driven import (
    InputDrivenARDiffusionScheduler,
    InputDrivenState,
    MediaInputClock,
    MediaWindowSpec,
    ReadyMediaWindow,
)
from vllm_omni.protocol.duplex.binary_media import (
    BINARY_MEDIA_HEADER_SIZE,
    BinaryMediaFlags,
    BinaryMediaFrame,
    BinaryMediaTrack,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_binary_media_frame_roundtrip_and_validation():
    frame = BinaryMediaFrame(
        track=BinaryMediaTrack.VIDEO_FRAME,
        flags=BinaryMediaFlags.KEYFRAME,
        seq=42,
        pts_ms=123456,
        payload=b"\xff\xd8\xff\xe0jpeg-bytes",
    )
    encoded = frame.encode()
    assert len(encoded) == BINARY_MEDIA_HEADER_SIZE + len(frame.payload)
    decoded = BinaryMediaFrame.decode(encoded)
    assert decoded == frame

    with pytest.raises(ValueError, match="too short"):
        BinaryMediaFrame.decode(b"V1\x01")
    with pytest.raises(ValueError, match="Invalid binary media magic"):
        BinaryMediaFrame.decode(b"XX" + encoded[2:])
    with pytest.raises(ValueError, match="Unknown binary media track"):
        BinaryMediaFrame.decode(b"V1\x99" + encoded[3:])


def test_duplex_reference_image_command_and_video_delta_event():
    cmd = command_from_realtime(
        {
            "type": "input.reference_image.update",
            "event_id": "evt_ref_1",
            "images": [{"data_url": "data:image/png;base64,AAAA"}],
            "apply_policy": "next_window_boundary",
        }
    )
    assert isinstance(cmd, UpdateReferenceImage)
    assert cmd.event_id == "evt_ref_1"
    assert len(cmd.images) == 1
    assert cmd.payload()["type"] == "input.reference_image.update"

    with pytest.raises(Exception, match="1 or 2 images"):
        command_from_realtime({"type": "input.reference_image.update", "images": []})

    event = VideoDelta(
        response_id="resp_1",
        format="m4s",
        fps=24.0,
        frame_start=12,
        num_frames=4,
        chunk_index=3,
        applied_event_ids=("evt_ref_1",),
    )
    wire = event.to_realtime()
    assert wire["type"] == "response.output_video.delta"
    assert wire["frame_start"] == 12
    assert wire["num_frames"] == 4
    assert wire["applied_event_ids"] == ["evt_ref_1"]


def test_media_input_clock_avatar_and_editing_backpressure():
    # Avatar: 0.5 s stereo PCM16 = 24_000 * 2 * 2 = 96_000 bytes
    avatar_clock = MediaInputClock(vidu_s3_window_spec("avatar"))
    half = b"\x01\x02" * 24_000
    avatar_clock.push_audio(half)
    assert avatar_clock.pop_ready_window() is None
    avatar_clock.queue_prompt_update("smile and nod", event_id="p1")
    avatar_clock.push_audio(half)
    win = avatar_clock.pop_ready_window()
    assert win is not None
    assert win.window_index == 0
    assert len(win.audio_pcm) == 96_000
    assert win.prompt_update == "smile and nod"
    assert win.applied_event_ids == ("p1",)

    # Editing: first window 1 frame, steady windows 4 frames, max_lag_windows=1 -> cap 4 frames
    editing_clock = MediaInputClock(vidu_s3_window_spec("editing", max_lag_windows=1))
    editing_clock.push_video_frame(b"f0")
    first = editing_clock.pop_ready_window()
    assert first is not None
    assert first.video_frames == (b"f0",)
    # Push 6 frames when max_lag is 4 -> 2 stale frames dropped
    dropped_total = sum(editing_clock.push_video_frame(f"f{i}".encode()) for i in range(1, 7))
    assert dropped_total == 2
    editing_clock.queue_reference_update((b"ref_new",), event_id="r1")
    second = editing_clock.pop_ready_window()
    assert second is not None
    assert second.video_frames == (b"f3", b"f4", b"f5", b"f6")
    assert second.dropped_frames == 2
    assert second.reference_update == (b"ref_new",)
    assert second.applied_event_ids == ("r1",)


def test_input_driven_scheduler_unbounded_and_silence_continuation():
    async def _run():
        executed: list[ReadyMediaWindow] = []
        closed: list[str] = []

        async def _exec(window: ReadyMediaWindow) -> int:
            executed.append(window)
            return window.window_index

        async def _close(session_id: str) -> None:
            closed.append(session_id)

        spec = MediaWindowSpec(
            modality="audio",
            sample_rate_hz=48_000,
            channels=1,
            bytes_per_sample=2,
            first_audio_samples=100,
            steady_audio_samples=100,
            silence_continuation=True,
            silence_timeout_s=0.02,
        )
        scheduler = InputDrivenARDiffusionScheduler(
            "sess-1",
            MediaInputClock(spec),
            execute_window=_exec,
            on_close=_close,
        )
        # Window 0: real audio
        scheduler.push_audio(b"\x01\x00" * 100)
        assert await scheduler.step_once() == 0
        assert not executed[0].is_silence
        # Window 1: no audio arrives -> silence continuation fires
        assert await scheduler.step_once() == 1
        assert executed[1].is_silence
        assert scheduler.stats.silence_windows == 1
        assert scheduler.state == InputDrivenState.WAITING_INPUT
        await scheduler.close()
        assert scheduler.state == InputDrivenState.CLOSED
        assert closed == ["sess-1"]
        assert await scheduler.step_once() is None

    asyncio.run(_run())


def test_vidu_s3_duplex_bridge_routing_and_capabilities():
    avatar_caps = vidu_s3_duplex_capabilities("avatar")
    assert avatar_caps.supports_binary_media_frames
    assert avatar_caps.supports_unbounded_stream
    assert avatar_caps.supports_midstream_prompt_update
    assert not avatar_caps.supports_midstream_reference_update

    editing_caps = vidu_s3_duplex_capabilities("editing")
    assert editing_caps.supports_midstream_prompt_update
    assert editing_caps.supports_midstream_reference_update

    async def _run():
        seen: list[ReadyMediaWindow] = []

        async def _exec(win: ReadyMediaWindow) -> ReadyMediaWindow:
            seen.append(win)
            return win

        bridge = ViduS3DuplexSessionBridge(
            session_id="edit-1",
            task="editing",
            execute_window=_exec,
        )
        # First camera frame via binary lane + midstream prompt & reference update
        f0 = BinaryMediaFrame(track=BinaryMediaTrack.VIDEO_FRAME, seq=0, pts_ms=0, payload=b"cam0").encode()
        bridge.handle_binary_frame(f0)
        bridge.handle_command(AppendText(event_id="p1", text="cyberpunk rain"))
        bridge.handle_command(UpdateReferenceImage(event_id="r1", images=("ref1.png",)))
        out = await bridge.scheduler.step_once()
        assert out is not None
        assert out.video_frames == (b"cam0",)
        assert out.prompt_update == "cyberpunk rain"
        assert out.reference_update == ("ref1.png",)
        assert out.applied_event_ids == ("p1", "r1")

        # EOS via CloseSession stops the unbounded loop cleanly
        bridge.handle_command(AppendAudio(video_frames=("cam1",)))
        bridge.handle_command(CloseSession())
        assert await bridge.scheduler.step_once() is None
        await bridge.scheduler.close()

    asyncio.run(_run())
