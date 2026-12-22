# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit-streamed rollouts under step execution: one chunk per input unit, with no planned length.

The first unit opens a streaming request and every later unit reaches it as an
interaction (:mod:`.interaction`). The request renders with the pipeline's own
backbone and refiner windows; this module holds what a unit-streamed rollout
adds to them: the open-ended rollout, the wait for the next unit, and the
incremental encoding of its speech and camera frames.
"""

from __future__ import annotations

import io
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from vllm_omni.diffusion.data import STREAM_UNIT_CONDITION_KEY, STREAM_UNIT_PREPARED_KEY
from vllm_omni.diffusion.interaction.types import MAX_PENDING_INTERACTION_EVENTS, InteractionPayload
from vllm_omni.diffusion.worker.utils import StepRequestState, StepWait
from vllm_omni.errors import OmniClientError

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
from .rollout import (
    AUDIO_SAMPLE_RATE,
    AVATAR_CHUNK_SAMPLES,
    EDITING_MAX_REFERENCE_IMAGES,
    EDITING_UNIT_FRAMES,
    RESOLUTION_PRESETS,
    SAMPLES_PER_FRAME,
    UNIT_AUDIO_KEY,
    UNIT_KEY,
    UNIT_REFERENCES_KEY,
    UNIT_VIDEO_FRAMES_KEY,
    ViduS3Rollout,
)
from .utils import run_on_rank_zero

#: A unit-streamed rollout has no planned length: it never reaches its last chunk or frame.
UNBOUNDED = 2**62
UNIT_ROLLOUT_KEY = "vidu_s3_unit_rollout"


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
class ViduS3UnitRollout:
    """What a unit-streamed rollout keeps next to its :class:`ViduS3Rollout`."""

    canvas: tuple[int, int]
    audio_encoder: StreamingAvatarAudioEncoder | None = None
    audio_ref: torch.Tensor | None = None
    soundtrack: torch.Tensor | None = None
    head: torch.Tensor | None = None
    #: The refiner's portrait latent. ``ViduS3Rollout.reference`` moves on with every chunk; a new head needs this one.
    portrait_reference: torch.Tensor | None = None
    portrait_revision: int = 0
    prompt_cache: OrderedDict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = field(default_factory=OrderedDict)
    pending_prompt: str = ""
    prepared_text: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None
    condition_result: dict | None = None
    pending_text: Future | None = None
    pending_revision: int | None = None
    prepared_refs: tuple[torch.Tensor, ...] | None = None
    updates: list[dict] = field(default_factory=list)
    revision: int = 0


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
    """The unit a streaming request opens with; ``None`` for a request with a planned length."""
    media = prompt.get("multi_modal_data") if isinstance(prompt, Mapping) else None
    unit = media.get(UNIT_KEY) if isinstance(media, Mapping) else None
    return unit if isinstance(unit, Mapping) else None


class ViduS3UnitStreamMixin:
    """Unit-streamed side of :class:`ViduS3Pipeline`, which owns the models and the window passes."""

    _condition_executor: ThreadPoolExecutor | None = None

    def ar_diffusion_step_wait(self, state: StepRequestState) -> StepWait | None:
        """Hold a unit-streamed request at the chunk boundary until its next unit arrives."""
        session = state.interaction_sessions.get(UNIT_KEY)
        if isinstance(session, ViduS3UnitSession) and session.current is None:
            stream = state.extra[UNIT_ROLLOUT_KEY]
            if self.task == "editing" and stream.pending_revision is not None and stream.prepared_text is None:
                return StepWait(timeout_seconds=0.02)
            return StepWait()
        return None

    def ar_diffusion_resume_step(self, state: StepRequestState, reason: Literal["interaction", "timeout"]) -> None:
        self.apply_interaction_at_chunk_boundary(state)
        session = state.interaction_sessions[UNIT_KEY]
        if reason == "timeout" and session.current is None:
            session.current = {"prepare": "", "poll": True}
        if self.ar_diffusion_step_wait(state) is not None:
            raise RuntimeError(f"Vidu S3 was resumed by {reason} without a unit to render")
        self.prepare_next_chunk(state)

    def _open_stream_rollout(self, state: StepRequestState, unit: InteractionPayload, group) -> ViduS3Rollout:
        """Build the open-ended rollout of a request from its first unit."""
        text = unit.get("prepare", state.prompt.get("prompt"))
        if not isinstance(text, str) or not text.strip():
            raise OmniClientError("A Vidu S3 unit-streamed rollout needs a non-empty prompt")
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
        reference: torch.Tensor | None = None
        references: tuple[torch.Tensor, ...] = ()
        if self.task == "avatar":
            canvas, cond, reference = self._encode_portrait(images[-1], side)
        else:
            first = decode_images(unit.get(UNIT_VIDEO_FRAMES_KEY))
            if len(first) != 1:
                raise OmniClientError("An Editing rollout opens with one camera frame")
            canvas = editing_canvas_size(side, *first[0].size)
            self._check_stream_grid([canvas])
            references = self._encode_unit_references(images, side)
            cond = self._encode_unit_source(first, canvas)
        stream = ViduS3UnitRollout(canvas=canvas, portrait_reference=reference)
        if self.task == "avatar":
            stream.prompt_cache[text] = (prompt_embeds, prompt_masks)
        state.extra[UNIT_ROLLOUT_KEY] = stream
        state.interaction_sessions.setdefault(UNIT_KEY, ViduS3UnitSession(current=unit))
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

    def _encode_portrait(
        self, portrait: Image.Image, side: float, fixed_canvas: tuple[int, int] | None = None
    ) -> tuple[tuple[int, int], torch.Tensor, torch.Tensor]:
        """Encode a portrait: ``(canvas, backbone condition, refiner reference)``."""
        canvas = canvas_size(side, portrait.width / portrait.height)
        if fixed_canvas is not None and canvas != fixed_canvas:
            # The frame size cannot change once frames were sent: crop the portrait to it, never stretch the face.
            canvas = fixed_canvas
            portrait = ImageOps.fit(portrait, (2 * canvas[0], 2 * canvas[1]), method=Image.Resampling.BICUBIC)
        self._check_stream_grid([canvas])
        w, h = canvas
        cond, reference = (
            self.vae.encode(
                pil_to_tensor(portrait, size, resample=Image.Resampling.BICUBIC).to(self.device), image=True
            )
            for size in ((w, h), (2 * w, 2 * h))
        )
        return canvas, cond, reference

    def _reset_stream_history(self) -> None:
        self._bound_ar_kv.retain(())
        self.backbone.reset()
        self.refiner.reset()
        self.vae.reset_causal_state()

    def _prefill_portrait(self, stream: ViduS3UnitRollout, rollout: ViduS3Rollout, group) -> None:
        def encode():
            stream.audio_encoder = StreamingAvatarAudioEncoder(self.audio_vae, self.speech_encoder)
            return self.run_audio_stage(lambda: tuple(x.cpu() for x in stream.audio_encoder.encode_head(self.device)))

        audio, speech = run_on_rank_zero(group, encode)
        stream.head = self._denoise_window(
            rollout, 0, audio=(audio.to(self.device), speech.to(self.device)), head_only=True
        )

    @staticmethod
    def _record_update(stream: ViduS3UnitRollout, update: dict) -> None:
        """Queue the outcome of a control unit; the next rendered chunk reports it."""
        if len(stream.updates) >= MAX_PENDING_INTERACTION_EVENTS:
            stream.updates.pop(0)
        stream.updates.append(update)

    def _restart_avatar_history(self, rollout: ViduS3Rollout, stream: ViduS3UnitRollout, group) -> None:
        """Clear the model history in place and prefill a new head from the current portrait and prompt.

        The output timeline (``chunk_index``, ``emitted_frames``) keeps counting, and a
        prompt still being encoded stays pending: it applies to a later chunk as usual.
        """
        self._reset_stream_history()
        rollout.reference = stream.portrait_reference
        rollout.latent_start = 0
        self._prefill_portrait(stream, rollout, group)

    def _reset_avatar_kv(
        self,
        state: StepRequestState,
        unit: InteractionPayload,
        rollout: ViduS3Rollout,
        stream: ViduS3UnitRollout,
        group,
    ) -> None:
        self._restart_avatar_history(rollout, stream, group)
        self._record_update(stream, {"type": "kv.reset", "revision": unit["reset_kv"], "chunk_seq": state.chunk_index})

    def _switch_portrait(
        self,
        state: StepRequestState,
        unit: InteractionPayload,
        rollout: ViduS3Rollout,
        stream: ViduS3UnitRollout,
        group,
    ) -> None:
        """Replace the portrait at this chunk boundary.

        The portrait is part of the KV, so switching restarts the history. It is
        encoded first: one that cannot be used leaves the running rollout untouched.
        """
        revision = unit.get("revision")
        if not isinstance(revision, int):
            raise OmniClientError("An Avatar reference update requires a revision")
        side = float(RESOLUTION_PRESETS[str((state.sampling.extra_args or {}).get("backbone_resolution", "512"))])
        try:
            images = decode_images(unit[UNIT_REFERENCES_KEY])
            if not images:
                raise OmniClientError("An Avatar reference update needs a portrait")
            fixed_canvas = stream.canvas if state.chunk_index else None
            canvas, cond, reference = self._encode_portrait(images[-1], side, fixed_canvas)
        except (OmniClientError, ValueError):
            self._record_update(
                stream,
                {
                    "type": "reference.failed",
                    "revision": revision,
                    "fallback_revision": stream.portrait_revision,
                    "reason": "reference_encoding_failed",
                },
            )
            stream.condition_result = {"revision": revision, "ready": False}
            return
        stream.canvas = canvas
        stream.portrait_reference = reference
        rollout.cond = cond
        self._restart_avatar_history(rollout, stream, group)
        stream.portrait_revision = revision
        self._record_update(
            stream, {"type": "reference.switched", "revision": revision, "chunk_seq": state.chunk_index}
        )
        stream.condition_result = {"revision": revision, "ready": True}

    def _prepare_update(
        self, state: StepRequestState, unit: InteractionPayload, stream: ViduS3UnitRollout, group
    ) -> None:
        revision = unit.get("revision")
        text = unit.get("prepare")
        if not isinstance(revision, int) or not isinstance(text, str) or not text.strip():
            raise OmniClientError("A condition update requires a revision and a non-empty prompt")
        if stream.pending_revision is not None:
            # Consecutive Editing image and text controls form a single
            # replacement. Only separately superseded Avatar prompts fail.
            if self.task == "avatar":
                self._record_update(
                    stream, {"type": "prompt.failed", "revision": stream.pending_revision, "reason": "superseded"}
                )
            if stream.pending_text is not None:
                stream.pending_text.cancel()
        stream.pending_revision = revision
        stream.prepared_text = None
        stream.pending_prompt = text
        if text in stream.prompt_cache:
            stream.prompt_cache.move_to_end(text)
            stream.pending_text = Future()
            stream.pending_text.set_result(stream.prompt_cache[text])
        elif self.text_encoder_sharded:
            # TP uses the same collectives as denoising. Keep them ordered on
            # the step thread, still ahead of the next media unit.
            stream.pending_text = Future()
            stream.pending_text.set_result(self._encode_sharded_update(text, group))
        elif group.rank_in_group == 0:
            if self._condition_executor is None:
                self._condition_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vidu-text")
            stream.pending_text = self._condition_executor.submit(self._encode_update, text)
        if self.task == "editing":
            stream.prepared_refs = None
        if self.task == "editing" and UNIT_REFERENCES_KEY in unit:
            side = RESOLUTION_PRESETS[str((state.sampling.extra_args or {}).get("backbone_resolution", "512"))]
            try:
                stream.prepared_refs = self._encode_unit_references(decode_images(unit[UNIT_REFERENCES_KEY]), side)
            except (OmniClientError, ValueError):
                self._fail_update(stream, "reference_encoding_failed")

    def _fail_update(self, stream: ViduS3UnitRollout, reason: str) -> None:
        revision = stream.pending_revision
        self._record_update(
            stream,
            {
                "type": "prompt.failed" if self.task == "avatar" else "editing.failed",
                "revision": revision,
                "fallback_revision": stream.revision,
                "reason": reason,
            },
        )
        if self.task == "editing":
            stream.condition_result = {"revision": revision, "ready": False}
        if stream.pending_text is not None:
            stream.pending_text.cancel()
        stream.pending_text = stream.pending_revision = stream.prepared_refs = None

    @staticmethod
    def _control_result(state: StepRequestState) -> dict:
        stream = state.extra[UNIT_ROLLOUT_KEY]
        result: dict[str, object] = {STREAM_UNIT_PREPARED_KEY: True}
        if stream.condition_result is not None:
            result[STREAM_UNIT_CONDITION_KEY] = stream.condition_result
            stream.condition_result = None
        return result

    def _poll_update(
        self, stream: ViduS3UnitRollout, rollout: ViduS3Rollout, group, index: int, *, switching: bool = False
    ) -> torch.Tensor | None:
        revision = stream.pending_revision
        if revision is None or (stream.prepared_text is not None and not switching):
            return None

        def poll():
            job = stream.pending_text
            assert job is not None
            if not job.done():
                return None
            if job.exception() is not None:
                return False
            return job.result()

        # Recover only a failed encode. A failed collective must propagate to
        # the runner so no rank can continue with a different prompt.
        encoded = stream.prepared_text
        if encoded is None:
            encoded = poll() if self.text_encoder_sharded else run_on_rank_zero(group, poll)
        if encoded is False:
            self._fail_update(stream, "prompt_encoding_failed")
            return None
        if encoded is None:
            return None
        if self.task == "editing" and not switching:
            # Distribute the embeddings before acknowledging readiness so
            # the switch itself needs no T5 work or prompt broadcast.
            stream.prepared_text = encoded
            stream.pending_text = None
            stream.condition_result = {"revision": revision, "ready": True}
            return None
        if self.task == "avatar":
            stream.prompt_cache[stream.pending_prompt] = encoded
            if len(stream.prompt_cache) > 4:
                stream.prompt_cache.popitem(last=False)
        stream.prepared_text = None
        rollout.prompt_embeds, rollout.prompt_masks = encoded
        if stream.prepared_refs is not None:
            rollout.ref_latents = stream.prepared_refs
        stream.revision = revision
        stream.pending_text = stream.pending_revision = stream.prepared_refs = None
        kind = "prompt.applied" if self.task == "avatar" else "editing.switched"
        self._record_update(stream, {"type": kind, "revision": revision, "chunk_seq": index})
        return rollout.prompt_embeds[0]

    @staticmethod
    def _current_unit(state: StepRequestState) -> InteractionPayload:
        session = state.interaction_sessions[UNIT_KEY]
        assert isinstance(session, ViduS3UnitSession)
        unit = session.current
        if unit is None:
            raise RuntimeError("Vidu S3 has no unit for this chunk")
        return unit

    def _denoise_unit(
        self, state: StepRequestState, rollout: ViduS3Rollout, live_prompt: torch.Tensor | None, group
    ) -> torch.Tensor | None:
        """Encode the current unit and denoise the chunk it drives."""
        unit = self._current_unit(state)
        stream: ViduS3UnitRollout = state.extra[UNIT_ROLLOUT_KEY]
        index = state.chunk_index
        if "prepare" in unit:
            if self.task == "avatar" and "reset_kv" in unit:
                self._reset_avatar_kv(state, unit, rollout, stream, group)
            elif self.task == "avatar" and UNIT_REFERENCES_KEY in unit:
                if index or stream.head is not None:
                    self._switch_portrait(state, unit, rollout, stream, group)
                else:
                    revision = unit.get("revision")
                    if not isinstance(revision, int):
                        raise OmniClientError("Avatar preparation requires a revision")
                    self._prefill_portrait(stream, rollout, group)
                    stream.revision = stream.portrait_revision = revision
            elif not unit.get("poll"):
                self._prepare_update(state, unit, stream, group)
            if self.task == "editing":
                self._poll_update(stream, rollout, group, index)
            return None
        switching = self.task == "editing" and "switch_revision" in unit
        resetting = self.task == "editing" and "reset_kv" in unit
        if switching and (stream.prepared_text is None or unit["switch_revision"] != stream.pending_revision):
            raise OmniClientError("Editing switch requires a prepared revision")
        update = self._poll_update(stream, rollout, group, index, switching=switching)
        if stream.condition_result is not None:
            # A busy camera can keep the scheduler from ever timing out. Send
            # the acknowledgement before consuming another old four-frame unit.
            session = state.interaction_sessions[UNIT_KEY]
            session.pending.appendleft(("editing-ready", {"prepare": "", "poll": True}))
        if update is not None:
            live_prompt = update
            state.prompt_embeds = update
            state.prompt_embeds_mask = rollout.prompt_masks[0]
            state.txt_seq_lens = [update.size(-2)]
        if self.task == "avatar":
            if index and UNIT_REFERENCES_KEY in unit:
                raise OmniClientError("An Avatar speech unit cannot carry a portrait; send it as a control unit")
            opens_head = rollout.latent_start == 0
            stream.audio_ref, speech_cond, head_audio = self._encode_unit_audio(unit, stream, opens_head, group)
            result = self._denoise_window(
                rollout,
                index,
                live_prompt,
                audio=(stream.audio_ref, speech_cond),
                head_audio=head_audio,
                prepared_head=stream.head,
            )
            stream.head = None
            return result
        if switching or resetting:
            frames = decode_images(unit.get(UNIT_VIDEO_FRAMES_KEY))
            if len(frames) != 1:
                raise OmniClientError("A new Editing head requires one frame")
            if resetting:
                self._record_update(stream, {"type": "kv.reset", "revision": unit["reset_kv"], "chunk_seq": index})
            self._reset_stream_history()
            rollout.reference = None
            rollout.latent_start = 0
            rollout.cond = self._encode_unit_source(frames, stream.canvas)
            return self._denoise_window(rollout, 0)
        if index:
            if UNIT_REFERENCES_KEY in unit:
                raise OmniClientError("Editing references are fixed until the rollout ends")
            frames = decode_images(unit.get(UNIT_VIDEO_FRAMES_KEY))
            if len(frames) != EDITING_UNIT_FRAMES:
                raise OmniClientError(f"Editing chunk {index} needs {EDITING_UNIT_FRAMES} camera frames")
            rollout.cond = self._encode_unit_source(frames, stream.canvas)
        return self._denoise_window(rollout, index)

    def _check_stream_grid(self, sizes: list[tuple[int, int]]) -> None:
        if any((width // 16) * (height // 16) > self.ar_grid_tokens for width, height in sizes):
            raise OmniClientError(
                "Vidu S3 canvas exceeds the deployed ar_diffusion_max_grid_tokens; use a smaller backbone_resolution"
            )

    def _encode_unit_references(self, images: list[Image.Image], side: float) -> tuple[torch.Tensor, ...]:
        if not 1 <= len(images) <= EDITING_MAX_REFERENCE_IMAGES:
            raise OmniClientError("Editing takes one or two reference images")
        sizes = [editing_canvas_size(side, *image.size) for image in images]
        self._check_stream_grid(sizes)
        return tuple(
            self.vae.encode(load_editing_reference(image, size).to(self.device), image=True)
            for image, size in zip(images, sizes, strict=True)
        )

    def _encode_unit_audio(self, unit: InteractionPayload, stream: ViduS3UnitRollout, opens_head: bool, group):
        """Encode a unit's 0.5 s of speech: ``(audio_ref, speech_cond, head or None)``."""
        audio = unit.get(UNIT_AUDIO_KEY)
        if audio is None:
            raise OmniClientError("An Avatar unit needs speech")
        wave = torch.as_tensor(audio, dtype=torch.float32).reshape(1, 1, -1)
        if wave.size(-1) != AVATAR_CHUNK_SAMPLES or not torch.isfinite(wave).all():
            raise OmniClientError(f"An Avatar unit carries {AVATAR_CHUNK_SAMPLES} finite samples")

        def encode_on_stage():
            head = None
            if opens_head and stream.head is None:
                head = tuple(value.cpu() for value in stream.audio_encoder.encode_head(self.device))
            audio_ref, speech_cond, stereo = stream.audio_encoder.encode_chunk(wave, self.device)
            return audio_ref.cpu(), speech_cond.cpu(), stereo, head

        def encode():
            if stream.audio_encoder is None:
                if self.audio_vae is None or self.speech_encoder is None:
                    raise RuntimeError("Avatar audio encoders are not loaded")
                stream.audio_encoder = StreamingAvatarAudioEncoder(self.audio_vae, self.speech_encoder)
            return self.run_audio_stage(encode_on_stage)

        audio_ref, speech_cond, stereo, head = run_on_rank_zero(group, encode, client_error=OmniClientError)
        if opens_head:
            # A head chunk opens on the portrait: that frame plays over one frame of silence.
            stereo = F.pad(stereo, (SAMPLES_PER_FRAME, 0))
        stream.soundtrack = stereo
        if head is not None:
            head = (head[0].to(self.device), head[1].to(self.device))
        return audio_ref.to(self.device), speech_cond.to(self.device), head

    def _encode_unit_source(self, frames: list[Image.Image], canvas: tuple[int, int]) -> torch.Tensor:
        pixels = [pil_to_tensor(frame, canvas, resample=Image.Resampling.BILINEAR) for frame in frames]
        return self.vae.encode_chunk(torch.cat(pixels, dim=2).to(self.device))
