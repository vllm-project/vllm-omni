# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Duplex rollouts under step execution: one chunk per client unit, with no planned length.

The first unit of a duplex session opens a streaming request and every later
unit reaches it as an interaction (:mod:`.interaction`). The request renders
with the pipeline's own backbone and refiner windows; this module holds what a
duplex rollout adds to them: the open-ended rollout, the wait for the next
unit, and the incremental encoding of its speech, camera frames and references.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from vllm_omni.diffusion.interaction.types import InteractionPayload
from vllm_omni.diffusion.worker.utils import StepRequestState, StepWait
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.vidu_s3.duplex.config import (
    AVATAR_CHUNK_SAMPLES,
    EDITING_MAX_REFERENCE_IMAGES,
    EDITING_UNIT_FRAMES,
    UNIT_AUDIO_KEY,
    UNIT_KEY,
    UNIT_REFERENCES_KEY,
    UNIT_VIDEO_FRAMES_KEY,
)

from .conditioning import (
    CHUNK_SAMPLES,
    CHUNK_TOKENS,
    HEAD_SECONDS,
    HEAD_TOKENS,
    DacAudioVAE,
    Wav2Vec2Encoder,
    canvas_size,
    editing_canvas_size,
    fit_audio,
    load_editing_reference,
    pil_to_tensor,
)
from .interaction import ViduS3UnitSession
from .rollout import AUDIO_SAMPLE_RATE, RESOLUTION_PRESETS, SAMPLES_PER_FRAME, ViduS3Rollout
from .utils import run_on_rank_zero

#: A duplex rollout has no planned length: it never reaches its last chunk or frame.
UNBOUNDED = 2**62
DUPLEX_ROLLOUT_KEY = "vidu_s3_duplex"


class StreamingAvatarAudioEncoder:
    """Encode Avatar speech one 0.5 s chunk at a time, keeping only a short tail of the past.

    The conditions approximate :func:`build_avatar_audio`, they do not match it.
    A chunk is rendered as soon as its speech arrives, so the DAC sees the
    ``overlap_tokens`` before the chunk but none of the ones after it, and
    wav2vec sees the last ``wav2vec_context_chunks`` chunks instead of the whole
    clip. Closing the gap needs lookahead, which every chunk would wait for.
    """

    def __init__(
        self,
        audio_vae: DacAudioVAE,
        wav2vec: Wav2Vec2Encoder,
        *,
        overlap_tokens: int = 5,
        wav2vec_context_chunks: int = 2,
    ) -> None:
        if getattr(audio_vae, "downsampling_ratio", None) != 960:
            raise ValueError("StreamingAvatarAudioEncoder requires the 48 kHz / 960 DAC grid")
        self.audio_vae = audio_vae
        self.wav2vec = wav2vec
        self.overlap_samples = overlap_tokens * audio_vae.downsampling_ratio
        self.wav2vec_context_samples = wav2vec_context_chunks * CHUNK_SAMPLES
        self._dac_tail = torch.zeros(1, 2, 0)
        self._w2v_tail = torch.zeros(1, 2, 0)

    def encode_head(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Emit the silent head window ``(audio_ref[1,64,8], speech_cond[1,768,8])``."""
        head = torch.zeros(1, 2, round(AUDIO_SAMPLE_RATE * HEAD_SECONDS))
        latents = self.audio_vae.encode(head)
        speech = self.wav2vec(head).transpose(1, 2)
        if latents.shape[-1] != HEAD_TOKENS or speech.shape[-1] != HEAD_TOKENS:
            raise ValueError(f"head audio condition mismatch: latents={latents.shape[-1]} speech={speech.shape[-1]}")
        self._w2v_tail = head
        return latents.to(device), speech.to(device)

    def encode_chunk(self, wave: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode one ``[1, C, 24000]`` chunk of 48 kHz speech.

        Returns ``(audio_ref[1,64,25], speech_cond[1,768,25], stereo_wave[2,24000])``.
        The kept tails change only once the chunk is encoded, so a chunk that
        runs out of memory can be encoded again.
        """
        chunk = fit_audio(wave, CHUNK_SAMPLES / AUDIO_SAMPLE_RATE)
        dropped = self._dac_tail.shape[-1] // self.audio_vae.downsampling_ratio
        latents = self.audio_vae.encode(torch.cat([self._dac_tail, chunk], dim=-1))
        latents = latents[..., dropped : dropped + CHUNK_TOKENS]

        speech_in = torch.cat([self._w2v_tail, chunk], dim=-1)
        speech = self.wav2vec(speech_in).transpose(1, 2)[..., -CHUNK_TOKENS:]

        if latents.shape[-1] != CHUNK_TOKENS or speech.shape[-1] != CHUNK_TOKENS:
            raise ValueError(f"chunk audio condition mismatch: latents={latents.shape[-1]} speech={speech.shape[-1]}")
        latents = latents.to(device)
        speech = speech.to(device)
        self._dac_tail = chunk[..., -self.overlap_samples :].clone()
        self._w2v_tail = speech_in[..., -self.wav2vec_context_samples :].clone()
        return latents, speech, chunk[0].cpu()


@dataclass
class ViduS3DuplexRollout:
    """What a duplex rollout keeps next to its :class:`ViduS3Rollout`."""

    canvas: tuple[int, int]
    side: float
    audio_encoder: StreamingAvatarAudioEncoder | None = None
    #: Conditions and soundtrack of the Avatar chunk being rendered.
    audio_ref: torch.Tensor | None = None
    soundtrack: torch.Tensor | None = None


def decode_images(encoded: object) -> list[Image.Image]:
    """RGB images from the encoded JPEG/PNG bytes a unit carries."""
    if encoded is None:
        return []
    if not isinstance(encoded, (list, tuple)) or not all(isinstance(item, bytes) for item in encoded):
        raise OmniClientError("Vidu S3 unit images must be encoded image bytes")
    images = []
    for item in encoded:
        try:
            with Image.open(io.BytesIO(item)) as image:
                images.append(ImageOps.exif_transpose(image).convert("RGB"))
        except OSError as exc:
            raise OmniClientError(f"Invalid Vidu S3 unit image: {exc}") from exc
    return images


def opening_unit(prompt: object) -> InteractionPayload | None:
    """The unit a duplex request opens with; ``None`` for a request with a planned length."""
    media = prompt.get("multi_modal_data") if isinstance(prompt, Mapping) else None
    unit = media.get(UNIT_KEY) if isinstance(media, Mapping) else None
    return unit if isinstance(unit, Mapping) else None


class ViduS3DuplexMixin:
    """Duplex side of :class:`ViduS3Pipeline`, which owns the models and the window passes."""

    def ar_diffusion_step_wait(self, state: StepRequestState) -> StepWait | None:
        """Hold a duplex request at the chunk boundary until its next unit arrives."""
        session = state.interaction_sessions.get(UNIT_KEY)
        if isinstance(session, ViduS3UnitSession) and session.current is None:
            return StepWait()
        return None

    def ar_diffusion_resume_step(self, state: StepRequestState, reason: Literal["interaction", "timeout"]) -> None:
        self.apply_interaction_at_chunk_boundary(state)
        if self.ar_diffusion_step_wait(state) is not None:
            raise RuntimeError(f"Vidu S3 was resumed by {reason} without a unit to render")
        self.prepare_next_chunk(state)

    def _open_duplex_rollout(self, state: StepRequestState, unit: InteractionPayload, group) -> ViduS3Rollout:
        """Build the open-ended rollout of a request from its first unit."""
        text = state.prompt.get("prompt")
        if not isinstance(text, str) or not text.strip():
            raise OmniClientError("A Vidu S3 duplex session needs a non-empty prompt")
        extra = state.sampling.extra_args or {}
        resolution = str(extra.get("backbone_resolution", "512"))
        if resolution not in RESOLUTION_PRESETS:
            raise OmniClientError(
                f"Unknown backbone_resolution {resolution!r}; expected one of {', '.join(RESOLUTION_PRESETS)}"
            )
        side = float(RESOLUTION_PRESETS[resolution])
        images = decode_images(unit.get(UNIT_REFERENCES_KEY))
        if not images:
            raise OmniClientError("The first Vidu S3 unit needs its reference image")
        prompt_embeds, prompt_masks = self._encode_text([text], group)
        reference = None
        references: tuple[torch.Tensor, ...] = ()
        if self.task == "avatar":
            portrait = images[-1]
            canvas = canvas_size(side, portrait.width / portrait.height)
            self._check_duplex_grid([canvas])
            w, h = canvas
            cond, reference = (
                self.vae.encode(
                    pil_to_tensor(portrait, size, resample=Image.Resampling.BICUBIC).to(self.device), image=True
                )
                for size in ((w, h), (2 * w, 2 * h))
            )
        else:
            first = decode_images(unit.get(UNIT_VIDEO_FRAMES_KEY))
            if not first:
                raise OmniClientError("An Editing unit needs camera frames")
            canvas = editing_canvas_size(side, *first[-1].size)
            self._check_duplex_grid([canvas])
            # Every unit brings its own source latent; the rollout keeps no source video.
            cond = torch.empty(0)
            references = self._encode_unit_references(unit, side)
        state.extra[DUPLEX_ROLLOUT_KEY] = ViduS3DuplexRollout(canvas=canvas, side=side)
        state.interaction_sessions[UNIT_KEY] = ViduS3UnitSession(current=unit)
        return ViduS3Rollout(
            seed=state.sampling.seed if state.sampling.seed is not None else 42,
            num_frames=UNBOUNDED,
            duration=0.0,
            cond=cond,
            prompt_embeds=prompt_embeds,
            prompt_masks=prompt_masks,
            prompt_starts=[0.0],
            output_rank=group.rank_in_group == 0,
            reference=reference,
            ref_latents=references,
        )

    def _denoise_unit(
        self, state: StepRequestState, rollout: ViduS3Rollout, live_prompt: torch.Tensor | None, group
    ) -> torch.Tensor:
        """Encode the current unit and denoise the chunk it drives."""
        session = state.interaction_sessions[UNIT_KEY]
        assert isinstance(session, ViduS3UnitSession)
        unit = session.current
        if unit is None:
            raise RuntimeError("Vidu S3 has no unit for this chunk")
        duplex: ViduS3DuplexRollout = state.extra[DUPLEX_ROLLOUT_KEY]
        index = state.chunk_index
        if self.task == "avatar":
            if index and UNIT_REFERENCES_KEY in unit:
                raise OmniClientError("The Avatar portrait is fixed for a session; start a new one to change it")
            duplex.audio_ref, speech_cond, head_audio = self._encode_unit_audio(unit, duplex, index, group)
            return self._denoise_window(
                rollout, index, live_prompt, audio=(duplex.audio_ref, speech_cond), head_audio=head_audio
            )
        live_references: tuple[torch.Tensor, ...] = ()
        if index and UNIT_REFERENCES_KEY in unit:
            live_references = self._encode_unit_references(unit, duplex.side)
        return self._denoise_window(
            rollout,
            index,
            live_prompt,
            live_references=live_references,
            source_latent=self._encode_unit_source(unit, duplex, index),
        )

    def _check_duplex_grid(self, sizes: list[tuple[int, int]]) -> None:
        if any((width // 16) * (height // 16) > self.ar_grid_tokens for width, height in sizes):
            raise OmniClientError(
                "Vidu S3 canvas exceeds the deployed ar_diffusion_max_grid_tokens; use a smaller backbone_resolution"
            )

    def _encode_unit_references(self, unit: InteractionPayload, side: float) -> tuple[torch.Tensor, ...]:
        images = decode_images(unit.get(UNIT_REFERENCES_KEY))
        if not 1 <= len(images) <= EDITING_MAX_REFERENCE_IMAGES:
            raise OmniClientError("Editing takes one or two reference images")
        sizes = [editing_canvas_size(side, *image.size) for image in images]
        self._check_duplex_grid(sizes)
        return tuple(
            self.vae.encode(load_editing_reference(image, size).to(self.device), image=True)
            for image, size in zip(images, sizes, strict=True)
        )

    def _encode_unit_audio(self, unit: InteractionPayload, duplex: ViduS3DuplexRollout, index: int, group):
        """Encode a unit's 0.5 s of speech: ``(audio_ref, speech_cond, head or None)``."""
        audio = unit.get(UNIT_AUDIO_KEY)
        if audio is None:
            raise OmniClientError("An Avatar unit needs speech")
        wave = torch.as_tensor(audio, dtype=torch.float32).reshape(1, 1, -1)
        if wave.size(-1) != AVATAR_CHUNK_SAMPLES or not torch.isfinite(wave).all():
            raise OmniClientError(f"An Avatar unit carries {AVATAR_CHUNK_SAMPLES} finite samples")

        def encode_on_stage():
            head = None
            if index == 0:
                head = tuple(value.cpu() for value in duplex.audio_encoder.encode_head(self.device))
            audio_ref, speech_cond, stereo = duplex.audio_encoder.encode_chunk(wave, self.device)
            return audio_ref.cpu(), speech_cond.cpu(), stereo, head

        def encode():
            if duplex.audio_encoder is None:
                if self.audio_vae is None or self.speech_encoder is None:
                    raise RuntimeError("Avatar audio encoders are not loaded")
                duplex.audio_encoder = StreamingAvatarAudioEncoder(self.audio_vae, self.speech_encoder)
            return self.run_audio_stage(encode_on_stage)

        audio_ref, speech_cond, stereo, head = run_on_rank_zero(group, encode, client_error=OmniClientError)
        if index == 0:
            # The first chunk's head frame is the portrait: it plays over one frame of silence.
            stereo = F.pad(stereo, (SAMPLES_PER_FRAME, 0))
        duplex.soundtrack = stereo
        if head is not None:
            head = (head[0].to(self.device), head[1].to(self.device))
        return audio_ref.to(self.device), speech_cond.to(self.device), head

    def _encode_unit_source(self, unit: InteractionPayload, duplex: ViduS3DuplexRollout, index: int) -> torch.Tensor:
        """Causally encode the unit's source chunk: one head frame first, then four."""
        frames = decode_images(unit.get(UNIT_VIDEO_FRAMES_KEY))
        if index == 0:
            # A rollout restarted mid-stream opens with a whole unit: start from its newest frame.
            frames = frames[-1:]
        elif len(frames) != EDITING_UNIT_FRAMES:
            raise OmniClientError(f"Editing chunk {index} needs {EDITING_UNIT_FRAMES} camera frames")
        pixels = [pil_to_tensor(frame, duplex.canvas, resample=Image.Resampling.BILINEAR) for frame in frames]
        return self.vae.encode_chunk(torch.cat(pixels, dim=2).to(self.device))
