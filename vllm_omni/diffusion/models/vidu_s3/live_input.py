# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session input of a unit-streamed Vidu S3 rollout (:mod:`.unit_stream`): speech or camera frames."""

from __future__ import annotations

import asyncio
import io
import math
from abc import abstractmethod
from collections import deque
from collections.abc import Callable, Mapping
from typing import ClassVar

import numpy as np
from PIL import Image, ImageOps

from vllm_omni.diffusion.data import STREAM_UNIT_CONDITION_KEY, STREAM_UNIT_PREPARED_KEY
from vllm_omni.diffusion.interaction.live_input import PROMPT, REFERENCE, RESET, LiveInput, PendingUpdate

from .rollout import (
    AUDIO_SAMPLE_RATE,
    AVATAR_CHUNK_SAMPLES,
    EDITING_FIRST_UNIT_FRAMES,
    EDITING_MAX_REFERENCE_IMAGES,
    EDITING_UNIT_FRAMES,
    UNIT_AUDIO_KEY,
    UNIT_KEY,
    UNIT_REFERENCES_KEY,
    UNIT_VIDEO_FRAMES_KEY,
    VIDEO_FPS,
)
from .utils import decode_image

MAX_BUFFERED_SPEECH_SECONDS = 120
MAX_BUFFERED_FRAMES = 10 * VIDEO_FPS
MAX_BUFFERED_FRAME_BYTES = 64 * 1024 * 1024
_BYTES_PER_SAMPLE = 2


class ViduS3LiveInput(LiveInput):
    modality = UNIT_KEY
    fps = VIDEO_FPS

    # Which kinds of update each outcome of the model answers.
    outcomes: ClassVar[Mapping[str, frozenset[str]]]

    def on_control_output(self, custom_output: Mapping[str, object]) -> bool:
        condition = custom_output.get(STREAM_UNIT_CONDITION_KEY)
        if isinstance(condition, Mapping):
            self._on_condition(int(condition["revision"]), condition)
        return STREAM_UNIT_PREPARED_KEY in custom_output

    @abstractmethod
    def _on_condition(self, revision: int, condition: Mapping[str, object]) -> None:
        """Handle the model's answer to an update it prepares ahead of the chunk that uses it."""

    def _on_updates(self, metadata: Mapping[str, object]) -> None:
        model_metadata = metadata.get("vidu_s3")
        if not isinstance(model_metadata, Mapping):
            return
        for update in model_metadata.get("updates", ()):
            subject, outcome = update["type"].split(".")
            kinds = set(self.outcomes[subject])
            if outcome != "failed":
                self._settle(kinds, update["revision"])
            elif update["reason"] != "superseded":
                self._fail(kinds, update["revision"], update["reason"])


class ViduS3AvatarInput(ViduS3LiveInput):
    """Mono PCM16 speech at 48 kHz; every 0.5 s renders one chunk."""

    max_references = 1
    media_unit = "samples"
    outcomes = {
        "prompt": frozenset({PROMPT}),
        "reference": frozenset({REFERENCE}),
        "kv": frozenset({RESET}),
    }

    def __init__(self, prompt: str, *, report_failure: Callable[[str, str], None]) -> None:
        super().__init__(prompt, report_failure=report_failure)
        self._speech = bytearray()
        self._portrait_size: tuple[int, int] | None = None

    def start_metadata(self) -> dict[str, object]:
        return {
            "type": "speech",
            "format": "pcm16",
            "channels": 1,
            "sample_rate": AUDIO_SAMPLE_RATE,
            "unit_samples": AVATAR_CHUNK_SAMPLES,
        }

    async def _buffer_media(self, data: bytes) -> None:
        if len(data) % _BYTES_PER_SAMPLE:
            raise ValueError("speech must be whole 16-bit samples")
        limit = MAX_BUFFERED_SPEECH_SECONDS * AUDIO_SAMPLE_RATE * _BYTES_PER_SAMPLE
        if len(self._speech) + len(data) > limit:
            raise ValueError(
                f"at most {MAX_BUFFERED_SPEECH_SECONDS} s of speech can be buffered; wait for output and retry"
            )
        self._speech.extend(data)

    def _buffered(self) -> int:
        return len(self._speech) // _BYTES_PER_SAMPLE

    def _drop_buffered(self) -> None:
        self._speech.clear()

    def _end_utterance(self) -> None:
        partial = self._buffered() % AVATAR_CHUNK_SAMPLES
        if partial:
            self._speech.extend(bytes((AVATAR_CHUNK_SAMPLES - partial) * _BYTES_PER_SAMPLE))

    def _take_unit(self) -> dict[str, object] | None:
        size = AVATAR_CHUNK_SAMPLES * _BYTES_PER_SAMPLE
        if len(self._speech) < size:
            return None
        samples = np.frombuffer(bytes(self._speech[:size]), dtype="<i2")
        del self._speech[:size]
        return {UNIT_AUDIO_KEY: samples.astype(np.float32) / 32768.0}

    def _opening_unit(self) -> dict[str, object] | None:
        """Prefill the portrait before any speech arrives."""
        if not self._wanted.references:
            return None
        self._revision += 1
        return {
            "prepare": self._wanted.prompt,
            "revision": self._revision,
            UNIT_REFERENCES_KEY: list(self._wanted.references),
        }

    def _submit_update(self, revision: int, update: PendingUpdate) -> None:
        if update.kind == RESET:
            self._submit({"prepare": "", "reset_kv": revision})
            return
        unit: dict[str, object] = {"prepare": update.conditions.prompt, "revision": revision}
        if update.kind == REFERENCE:
            unit[UNIT_REFERENCES_KEY] = list(update.conditions.references)
        self._submit(unit)

    async def _prepare_references(self, images: list[bytes]) -> tuple[bytes, ...]:
        portrait, size = await asyncio.to_thread(_fit_portrait, images[-1], self._portrait_size)
        self._portrait_size = self._portrait_size or size
        return (portrait,)

    def _on_condition(self, revision: int, condition: Mapping[str, object]) -> None:
        if condition["ready"]:
            self._settle({REFERENCE}, revision)
        else:
            self._fail({REFERENCE}, revision, str(condition["reason"]))


class ViduS3EditingInput(ViduS3LiveInput):
    """Encoded camera frames at 24 FPS.

    A model history opens on one frame and continues in fours. New conditions
    are prepared first, while the camera keeps rendering with the old ones, and
    then start a new history.
    """

    max_references = EDITING_MAX_REFERENCE_IMAGES
    media_unit = "frames"
    outcomes = {"editing": frozenset({PROMPT, REFERENCE}), "kv": frozenset({RESET})}

    def __init__(self, prompt: str, *, report_failure: Callable[[str, str], None]) -> None:
        super().__init__(prompt, report_failure=report_failure)
        self._frames: deque[bytes] = deque()
        self._frame_bytes = 0
        self._frame_size: tuple[int, int] | None = None
        self._pad_tail = False
        # Why the next unit opens a history, as the flags the model reads.
        self._head: dict[str, int] = {}
        self._preparing: int | None = None
        # The references of the running history, and the ones being prepared.
        self._active_references: tuple[bytes, ...] = ()
        self._prepared_references: tuple[bytes, ...] = ()

    def start_metadata(self) -> dict[str, object]:
        return {
            "type": "video",
            "format": ["jpeg", "png"],
            "fps": VIDEO_FPS,
            "first_unit_frames": EDITING_FIRST_UNIT_FRAMES,
            "unit_frames": EDITING_UNIT_FRAMES,
        }

    async def _buffer_media(self, data: bytes) -> None:
        if len(self._frames) >= MAX_BUFFERED_FRAMES or self._frame_bytes + len(data) > MAX_BUFFERED_FRAME_BYTES:
            raise ValueError(
                f"at most {MAX_BUFFERED_FRAMES} frames or {MAX_BUFFERED_FRAME_BYTES} bytes can be buffered; "
                "wait for output and retry"
            )
        size = (await asyncio.to_thread(decode_image, data)).size
        # The output is one video track, so its canvas cannot change.
        if self._frame_size is not None and size != self._frame_size:
            raise ValueError(f"camera frames must keep the size of the first one, {self._frame_size}; got {size}")
        self._frame_size = size
        self._frames.append(data)
        self._frame_bytes += len(data)
        self._pad_tail = False

    def _buffered(self) -> int:
        return len(self._frames)

    def _drop_buffered(self) -> None:
        self._frames.clear()
        self._frame_bytes = 0

    def _end_utterance(self) -> None:
        # Padded when the unit is cut: a reset or a switch before that changes its size.
        self._pad_tail = True

    def _cut_frames(self, count: int) -> list[bytes] | None:
        if not self._frames or (len(self._frames) < count and not self._pad_tail):
            return None
        frames = [self._frames.popleft() for _ in range(min(count, len(self._frames)))]
        self._frame_bytes -= sum(len(frame) for frame in frames)
        return frames + [frames[-1]] * (count - len(frames))

    def _take_unit(self) -> dict[str, object] | None:
        frames = self._cut_frames(EDITING_FIRST_UNIT_FRAMES if self._head else EDITING_UNIT_FRAMES)
        if frames is None:
            return None
        head, self._head = self._head, {}
        if "switch_revision" in head:
            self._active_references = self._prepared_references
        return {UNIT_VIDEO_FRAMES_KEY: frames, **head}

    def _opening_unit(self) -> dict[str, object] | None:
        if not self._wanted.references:
            return None
        frames = self._cut_frames(EDITING_FIRST_UNIT_FRAMES)
        if frames is None:
            return None
        self._units_submitted += 1
        self._head = {}
        self._preparing = None
        self._active_references = self._wanted.references
        return {UNIT_VIDEO_FRAMES_KEY: frames, UNIT_REFERENCES_KEY: list(self._wanted.references)}

    def _submit_update(self, revision: int, update: PendingUpdate) -> None:
        if update.kind == RESET:
            self._head["reset_kv"] = revision
            return
        # The model prepares one update at a time, so this one also carries what the replaced one changed.
        self._head.pop("switch_revision", None)
        self._preparing = revision
        self._prepared_references = update.conditions.references
        unit: dict[str, object] = {"prepare": update.conditions.prompt, "revision": revision}
        if self._prepared_references != self._active_references:
            unit[UNIT_REFERENCES_KEY] = list(self._prepared_references)
        self._submit(unit)

    async def _prepare_references(self, images: list[bytes]) -> tuple[bytes, ...]:
        for image in images:
            await asyncio.to_thread(decode_image, image)
        return tuple(images)

    def _on_condition(self, revision: int, condition: Mapping[str, object]) -> None:
        if revision != self._preparing:
            return
        self._preparing = None
        if condition["ready"]:
            self._head["switch_revision"] = revision
            self._advance()
        else:
            self._fail({PROMPT, REFERENCE}, revision, str(condition["reason"]))


def _fit_portrait(data: bytes, size: tuple[int, int] | None) -> tuple[bytes, tuple[int, int]]:
    """Crop a portrait to the aspect ratio of the opening one, which fixed the size of the output video."""
    portrait = decode_image(data)
    if size is None:
        return data, portrait.size
    width, height = size
    if portrait.width * height == portrait.height * width:
        return data, portrait.size
    gcd = math.gcd(width, height)
    aspect_w, aspect_h = width // gcd, height // gcd
    scale = max(1, min(portrait.width // aspect_w, portrait.height // aspect_h))
    fitted = ImageOps.fit(portrait, (aspect_w * scale, aspect_h * scale), method=Image.Resampling.BICUBIC)
    encoded = io.BytesIO()
    fitted.save(encoded, format="PNG")
    return encoded.getvalue(), fitted.size


def vidu_s3_live_input(model_config: Mapping[str, object]) -> type[ViduS3LiveInput]:
    if str(model_config.get("model_variant", "")).startswith("avatar-"):
        return ViduS3AvatarInput
    return ViduS3EditingInput
