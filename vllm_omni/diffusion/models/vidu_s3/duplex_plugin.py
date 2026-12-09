# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Full-duplex session bridge for Vidu S3 Avatar and Editing.

Maps the vLLM-Omni Duplex wire contract (``AppendAudio``, ``AppendText``,
``UpdateReferenceImage``, ``CloseSession``, and ``BinaryMediaFrame``) onto
:class:`~vllm_omni.experimental.ar_diffusion.input_driven.InputDrivenARDiffusionScheduler`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from vllm_omni.engine.duplex.commands import (
    AppendAudio,
    AppendText,
    CloseSession,
    DuplexCommand,
    UpdateReferenceImage,
)
from vllm_omni.engine.duplex.config import DuplexCapabilities
from vllm_omni.experimental.ar_diffusion.input_driven import (
    InputDrivenARDiffusionScheduler,
    MediaInputClock,
    MediaWindowSpec,
    ReadyMediaWindow,
)
from vllm_omni.protocol.duplex.binary_media import (
    BinaryMediaFlags,
    BinaryMediaFrame,
    BinaryMediaTrack,
)


def vidu_s3_duplex_capabilities(task: str) -> DuplexCapabilities:
    """Return the runtime ``DuplexCapabilities`` advertised for a Vidu S3 task."""
    if task == "avatar":
        return DuplexCapabilities(
            supported_output_modalities=frozenset({"video", "audio"}),
            default_output_modalities=("video", "audio"),
            required_input_modalities=frozenset({"audio"}),
            optional_input_modalities=frozenset({"text", "image"}),
            supports_input_append=True,
            supports_realtime_endpoint=True,
            supports_model_internal_state=True,
            supports_binary_media_frames=True,
            supports_unbounded_stream=True,
            supports_midstream_prompt_update=True,
            supports_midstream_reference_update=False,
        )
    if task == "editing":
        return DuplexCapabilities(
            supported_output_modalities=frozenset({"video"}),
            default_output_modalities=("video",),
            required_input_modalities=frozenset({"video"}),
            optional_input_modalities=frozenset({"text", "image"}),
            supports_input_append=True,
            supports_realtime_endpoint=True,
            supports_model_internal_state=True,
            supports_binary_media_frames=True,
            supports_unbounded_stream=True,
            supports_midstream_prompt_update=True,
            supports_midstream_reference_update=True,
        )
    raise ValueError(f"Unsupported Vidu S3 duplex task: {task!r}")


def vidu_s3_window_spec(
    task: str,
    *,
    silence_continuation: bool = True,
    silence_timeout_s: float = 0.5,
    max_lag_windows: int = 2,
) -> MediaWindowSpec:
    """Build the default :class:`MediaWindowSpec` for Avatar or Editing."""
    if task == "avatar":
        return MediaWindowSpec(
            modality="audio",
            sample_rate_hz=48_000,
            channels=2,
            bytes_per_sample=2,
            first_audio_samples=24_000,
            steady_audio_samples=24_000,
            silence_continuation=silence_continuation,
            silence_timeout_s=silence_timeout_s,
        )
    if task == "editing":
        return MediaWindowSpec(
            modality="video",
            fps=24.0,
            first_video_frames=1,
            steady_video_frames=4,
            max_lag_windows=max_lag_windows,
        )
    raise ValueError(f"Unsupported Vidu S3 duplex task: {task!r}")


class ViduS3DuplexSessionBridge:
    """Translates Duplex commands and binary media frames into input-driven AR ticks."""

    def __init__(
        self,
        *,
        session_id: str,
        task: str,
        execute_window: Callable[[ReadyMediaWindow], Awaitable[Any]],
        on_close: Callable[[str], Awaitable[None]] | None = None,
        window_spec: MediaWindowSpec | None = None,
    ) -> None:
        self.task = task
        self.capabilities = vidu_s3_duplex_capabilities(task)
        spec = window_spec or vidu_s3_window_spec(task)
        self.clock = MediaInputClock(spec)
        self.scheduler = InputDrivenARDiffusionScheduler(
            session_id=session_id,
            clock=self.clock,
            execute_window=execute_window,
            on_close=on_close,
        )

    def handle_command(self, command: DuplexCommand) -> None:
        """Route one decoded ``DuplexCommand`` into the input-driven scheduler."""
        if isinstance(command, AppendAudio):
            if self.task == "avatar":
                if command.audio:
                    self.scheduler.push_audio(command.audio)
            elif self.task == "editing":
                for frame in command.video_frames:
                    self.scheduler.push_video_frame(frame)
            return
        if isinstance(command, AppendText):
            self.scheduler.submit_prompt(command.text, event_id=command.event_id)
            return
        if isinstance(command, UpdateReferenceImage):
            if not self.capabilities.supports_midstream_reference_update:
                raise ValueError(f"Vidu S3 {self.task} does not support mid-stream reference image updates")
            self.scheduler.submit_reference_images(command.images, event_id=command.event_id)
            return
        if isinstance(command, CloseSession):
            self.scheduler.request_stop()
            return

    def handle_binary_frame(self, raw_frame: bytes | bytearray | memoryview) -> BinaryMediaFrame:
        """Decode and ingest one compact binary media frame from the WebSocket binary lane."""
        frame = BinaryMediaFrame.decode(raw_frame)
        if frame.track == BinaryMediaTrack.AUDIO_PCM:
            if self.task != "avatar":
                raise ValueError("AUDIO_PCM binary frames are only valid for Avatar sessions")
            if frame.payload:
                self.scheduler.push_audio(frame.payload)
        elif frame.track == BinaryMediaTrack.VIDEO_FRAME:
            if self.task != "editing":
                raise ValueError("VIDEO_FRAME binary frames are only valid for Editing sessions")
            if frame.payload:
                self.scheduler.push_video_frame(frame.payload)
        elif frame.track == BinaryMediaTrack.REFERENCE_IMAGE:
            if not self.capabilities.supports_midstream_reference_update:
                raise ValueError(f"Vidu S3 {self.task} does not support binary reference image updates")
            self.scheduler.submit_reference_images((frame.payload,), event_id=f"bin_ref_{frame.seq}")
        else:
            raise ValueError(f"Unexpected upstream binary track: {frame.track!r}")
        if frame.flags & BinaryMediaFlags.EOS:
            self.scheduler.request_stop()
        return frame


__all__ = [
    "ViduS3DuplexSessionBridge",
    "vidu_s3_duplex_capabilities",
    "vidu_s3_window_spec",
]
