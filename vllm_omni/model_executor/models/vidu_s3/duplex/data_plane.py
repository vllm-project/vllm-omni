# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 output projection: one rendered chunk into one ``response.output_audio.delta``.

Each chunk output carries the chunk's RGB frames and, for Avatar, the 48 kHz
driving audio that plays under them. The delta's ``audio`` is that audio
(silence of the same length for Editing, so playback stays on the audio clock)
and its ``video`` carries JPEG frames with their frame and sample bounds.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pybase64 as base64
from PIL import Image

from vllm_omni.diffusion.models.vidu_s3.rollout import (
    AUDIO_SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    VIDEO_FPS,
)
from vllm_omni.engine.duplex.contracts import duplex_resource_request_belongs_to_session
from vllm_omni.engine.duplex.plugin import DuplexDataPlane, DuplexDataPlaneContext, EncodeAudio
from vllm_omni.model_executor.common.request_outputs import audio_value, multimodal_output, unwrap_request_output
from vllm_omni.model_executor.models.vidu_s3.duplex.config import (
    OUTPUT_JPEG_QUALITY,
)


@dataclass(slots=True)
class _RequestCursor:
    chunk_index: int = 0
    frames: int = 0
    terminal: bool = False
    failed_prompt_revision: int | None = None


def encode_jpeg_frames(frames: np.ndarray, *, quality: int = OUTPUT_JPEG_QUALITY) -> list[str]:
    """Base64 JPEG of each ``[H, W, 3]`` uint8 frame of a ``[T, H, W, 3]`` array."""
    encoded = []
    for frame in frames:
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=quality)
        encoded.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
    return encoded


def chunk_frames(output: object) -> np.ndarray | None:
    """The chunk's ``[T, H, W, 3]`` uint8 frames from a diffusion stage output."""
    images = getattr(output, "images", None)
    if not isinstance(images, list) or not images:
        return None
    frames = np.asarray(images[0])
    if frames.ndim != 4 or frames.shape[-1] != 3 or not frames.shape[0]:
        return None
    return frames.astype(np.uint8, copy=False)


def chunk_audio(multimodal: dict[str, object], num_frames: int) -> np.ndarray:
    """Mono float32 audio for ``num_frames``: channel 0 of the model audio, or silence."""
    samples = num_frames * SAMPLES_PER_FRAME
    audio = audio_value(multimodal)
    if audio is None:
        return np.zeros(samples, dtype=np.float32)
    wave = np.asarray(audio, dtype=np.float32)
    if wave.ndim == 2:
        # [samples, channels]: the driving speech is mono, duplicated for the DAC.
        wave = wave[:, 0]
    wave = wave.reshape(-1)
    if wave.shape[0] != samples:
        raise ValueError(f"Vidu S3 chunk has {wave.shape[0]} audio samples for {num_frames} frames")
    return wave


class ViduS3DataPlane(DuplexDataPlane):
    """Project Vidu S3 chunk outputs into audio deltas that carry their video frames."""

    def __init__(self, encode_audio: EncodeAudio) -> None:
        self._encode_audio = encode_audio
        self._requests: dict[str, _RequestCursor] = {}

    def begin_request(self, request_id: str) -> None:
        self._requests.setdefault(request_id, _RequestCursor()).terminal = False

    def prompt_failed(self, request_id: str, revision: int | None) -> bool:
        """Only a failure for the requested revision permits an identical retry."""
        cursor = self._requests.get(request_id)
        return revision is not None and cursor is not None and cursor.failed_prompt_revision == revision

    def is_terminal(self, request_id: str | None) -> bool:
        if request_id is None:
            return False
        state = self._requests.get(request_id)
        return state is not None and state.terminal

    def mark_terminal(self, request_id: str) -> None:
        self._requests.setdefault(request_id, _RequestCursor()).terminal = True

    def close_stream(self, request_id: str) -> None:
        self._requests.pop(request_id, None)

    def close_session(self, session_id: str, *, active_request_id: str | None = None) -> None:
        if active_request_id is not None:
            self._requests.pop(active_request_id, None)
        for request_id in list(self._requests):
            if duplex_resource_request_belongs_to_session(request_id, session_id):
                self._requests.pop(request_id, None)

    def project(self, result: object, *, context: object | None = None) -> Iterator[dict[str, object]]:
        if not isinstance(result, dict):
            return
        outputs = result.get("data_plane_outputs")
        if not isinstance(outputs, list):
            return
        if not isinstance(context, DuplexDataPlaneContext):
            context = DuplexDataPlaneContext(response_format="pcm", modalities=("audio",))
        for output in outputs:
            projected = self._project_output(output, context=context)
            if projected is not None:
                yield projected

    def _project_output(self, output: object, *, context: DuplexDataPlaneContext) -> dict[str, object] | None:
        output, completion = unwrap_request_output(output)
        frames = chunk_frames(output)
        if frames is None:
            return None
        request_id = getattr(output, "request_id", None)
        if not isinstance(request_id, str) or not request_id:
            request_id = None
        state = self._requests.setdefault(request_id, _RequestCursor()) if request_id is not None else _RequestCursor()
        chunk_index, frame_start = state.chunk_index, state.frames
        state.chunk_index += 1
        state.frames += frames.shape[0]
        media = multimodal_output(output, completion)
        audio = chunk_audio(media, frames.shape[0])
        metadata = media.get("metadata", {}) if media else {}
        outcomes = metadata.get("vidu_s3", {}).get("updates", [])
        for update in outcomes:
            if update["type"] == "prompt.failed" and update.get("reason") == "prompt_encoding_failed":
                state.failed_prompt_revision = update["revision"]
        encoded = self._encode_audio(audio, AUDIO_SAMPLE_RATE, context.response_format, context.speed) or ""
        return {
            "supported": True,
            "stage_role": "video",
            "is_listen": False,
            "data_plane_request_id": request_id,
            "text": "",
            "audio_text_mark": False,
            "audio_data": encoded,
            "audio_format": context.response_format,
            "sample_rate_hz": AUDIO_SAMPLE_RATE,
            "audio_duration_ms": round(audio.shape[0] * 1000 / AUDIO_SAMPLE_RATE),
            "video": {
                "codec": "jpeg",
                "width": int(frames.shape[2]),
                "height": int(frames.shape[1]),
                "frames": encode_jpeg_frames(frames),
                "chunk_index": chunk_index,
                "frame_start": frame_start,
                "frame_stop": state.frames,
                "audio_start_sample": frame_start * SAMPLES_PER_FRAME,
                "audio_stop_sample": state.frames * SAMPLES_PER_FRAME,
                "video_time_base": [1, VIDEO_FPS],
                "audio_time_base": [1, AUDIO_SAMPLE_RATE],
                **({"updates": outcomes} if outcomes else {}),
            },
            "end_of_turn": False,
            "uses_model_runner_scheduler": True,
            "runner_kv_backed": True,
            "runtime_impl": "diffusion_stream",
            "owned_runtime": False,
        }


__all__ = ["ViduS3DataPlane", "chunk_audio", "chunk_frames", "encode_jpeg_frames"]
