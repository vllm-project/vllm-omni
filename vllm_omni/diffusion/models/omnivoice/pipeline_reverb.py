# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reverb-TTS pipeline for the vLLM-Omni diffusion engine.

Reverb-TTS (software-mansion/Reverb-TTS) is a pruned, CFG-distilled OmniVoice
for seven languages. This pipeline keeps OmniVoice's front end (reference
audio preparation, ASR, speaker caches, long-text chunking, output
post-processing) and codec, and swaps in ``ReverbGenerator``: Reverb's
prefix-cached sampler, ported from the reference package ``reverb_tts``.

Every request needs a voice: one of the checkpoint's preset voices
(``voice``), or a reference recording (``ref_audio``, with ``ref_text`` or an
ASR transcript). The text and transcripts are verbalized with Verbalis, as in
the reference, unless ``extra_args["prepare_text"]`` is false.

Where this pipeline differs from ``reverb_tts.TTS.generate``:

- Reference audio goes through OmniVoice's preparation (silence trimming,
  loudness normalization) instead of Reverb's, and the target length follows
  the whole reference (a preset's whole recording too) rather than Reverb's
  measured speech length, so takes run longer, some by a third.
- Reference transcripts get OmniVoice's closing punctuation, and are
  verbalized in the request's language, where Reverb uses the voice's own
  language (this matters only when cloning across languages).
- Long texts are cut with OmniVoice's chunker, and takes are post-processed
  with OmniVoice's silence, fade and loudness rules (preset takes keep the
  model's own loudness; takes from precomputed reference codes skip them).
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from vllm.logger import init_logger
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.models.omnivoice.pipeline_omnivoice import (
    OmniVoicePipeline,
    _OmniVoiceChunks,
    check_reference_codes,
    get_omnivoice_post_process_func,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.omnivoice.reverb_generator import (
    ReverbGenerator,
    ReverbPrompt,
    ReverbSamplerConfig,
)
from vllm_omni.model_executor.models.omnivoice.reverb_utils import (
    LANGUAGES,
    NO_INSTRUCTIONS,
    VARIANT,
    VERBALIS_MISSING,
    VOICE_OR_REFERENCE,
    language_code,
    prepare_text,
    preset_voices,
    release_snapshot,
    verbalis_available,
)
from vllm_omni.transformers_utils.configs.omnivoice import ReverbConfig

logger = init_logger(__name__)

_PRESET_RMS = 0.1
_MAX_SEED = 2**63


@dataclass(frozen=True)
class ReverbPreset:
    """A preset voice: its reference codes [8, frames], prepared transcript and language code."""

    codes: torch.Tensor
    transcript: str
    language: str


def load_preset(path: str, num_codebooks: int, mask_id: int) -> ReverbPreset:
    """Read a preset voice file: {codes, transcript, language}, codes as row-major codebooks x frames ids."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not {"codes", "transcript", "language"} <= data.keys():
        raise ValueError(f"{path}: expected a voice with codes, transcript and language")
    try:
        codes = check_reference_codes(torch.tensor(data["codes"]).view(num_codebooks, -1), num_codebooks, mask_id)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{path}: expected codes as {num_codebooks} x frames integers below {mask_id}") from exc
    if not isinstance(data["transcript"], str) or not data["transcript"].strip():
        raise ValueError(f"{path}: expected a non-empty transcript")
    return ReverbPreset(codes, data["transcript"], language_code(data["language"]))


def _prepare_text_flag(sampling_params: OmniDiffusionSamplingParams) -> bool:
    """Whether to verbalize the request's text and transcripts: ``prepare_text``, true by default."""
    prepare = (sampling_params.extra_args or {}).get("prepare_text", True)
    if not isinstance(prepare, bool):
        raise ValueError("prepare_text must be a bool")
    return prepare


def _has_reference_audio(prompt: Mapping[str, Any]) -> bool:
    """Whether the prompt carries a reference recording, as OmniVoice reads it (an empty list is none)."""
    audio = (prompt.get("multi_modal_data") or {}).get("audio")
    if isinstance(audio, list) and not audio:
        audio = None
    return prompt.get("ref_audio") is not None or audio is not None


def _check_seed(seed: object) -> int:
    """The request's seed, or a fresh one; chunk k of a long text samples with seed + k."""
    if seed is None:
        return random.randrange(_MAX_SEED)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < _MAX_SEED:
        raise OmniClientError(f"Reverb-TTS seeds must be integers in [0, 2**63), got {seed!r}")
    return seed


@dataclass
class _PreparedReverbRequest:
    """One chunk's prompt: text token ids, reference codes and target frames, plus OmniVoice's chunk state."""

    ids: torch.Tensor
    reference: torch.Tensor
    target_len: int
    seed: int | None
    chunks: _OmniVoiceChunks | None = None
    reference_rms: float | None = None


class ReverbPipeline(OmniVoicePipeline):
    """Reverb-TTS text-to-speech: OmniVoice's front end and codec around ``ReverbGenerator``.

    It runs whole requests: the step methods it inherits drive OmniVoice's own
    generator. The release's preset voices, a few kilobytes each, are read and
    checked once at load.
    """

    supports_step_execution: ClassVar[bool] = False
    config_class: ClassVar[type[ReverbConfig]] = ReverbConfig
    generator_class: ClassVar[type[ReverbGenerator]] = ReverbGenerator

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        if od_config.parallel_config.world_size != 1:
            raise ValueError(
                f"Reverb-TTS runs on a single diffusion worker, got world size {od_config.parallel_config.world_size}"
            )
        super().__init__(od_config=od_config, prefix=prefix)
        self.presets = {
            name: load_preset(
                os.path.join(self.model_path, "voices", f"{name}.json"),
                self.config.num_audio_codebook,
                self.config.audio_mask_id,
            )
            for name in preset_voices(self.model_path)
        }
        if not verbalis_available():
            logger.warning(
                "Verbalis is not installed: Reverb-TTS requests fail unless prepare_text is false. "
                "Install it with: pip install 'vllm-omni[reverb]'"
            )

    def _resolve_checkpoint(self, model: str) -> tuple[str, str, str]:
        """The release root, the fp16 weights folder (config.json, model.safetensors) and tokenizer.json.

        Accepts a hub repo or a local copy of the release (weights under
        model/safetensors/fp16/, tokenizer under model/), or one local
        checkpoint folder holding all three files.
        """
        patterns = [f"model/safetensors/{VARIANT}/*", "model/tokenizer*", "voices/*.json"]
        root = release_snapshot(model, self.od_config.revision, patterns)
        release = os.path.join(root, "model", "safetensors", VARIANT)
        weights = next((f for f in (release, root) if os.path.isfile(os.path.join(f, "config.json"))), None)
        if weights is None:
            raise FileNotFoundError(f"No Reverb-TTS {VARIANT} weights (config.json, model.safetensors) under {root}")
        tokenizer = next(
            (f for f in (weights, os.path.join(root, "model")) if os.path.isfile(os.path.join(f, "tokenizer.json"))),
            None,
        )
        if tokenizer is None:
            raise FileNotFoundError(f"No tokenizer.json in {weights} or {os.path.join(root, 'model')}")
        return root, weights, os.path.join(tokenizer, "tokenizer.json")

    def _warmup_prompt(self) -> dict[str, str]:
        """A short request on an English preset (any preset if none is English), for the engine's warmup."""
        voice = next((name for name in sorted(self.presets) if name.startswith("en_")), min(self.presets))
        return {"input": "Hello, this is a warmup.", "voice": voice}

    def preset(self, name: str) -> ReverbPreset:
        """A preset voice by name."""
        if name not in self.presets:
            raise ValueError(
                f"Unknown Reverb-TTS voice {name!r}; expected one of: {', '.join(sorted(self.presets)) or 'none'}"
            )
        return self.presets[name]

    def _prepare_request_input(
        self,
        prompt: Any,
        sampling_params: OmniDiffusionSamplingParams,
    ) -> _PreparedReverbRequest | DiffusionOutput:
        """Resolve the voice and language, verbalize the text, then build the prompt as OmniVoice does.

        A preset's transcript is prepared already and an ASR transcript is
        prepared after transcription, so only a given ``ref_text`` is prepared
        here. Preset takes have no recording to match, so they keep the model's
        own loudness.
        """
        prompt = dict(prompt) if isinstance(prompt, Mapping) else {"input": str(prompt)}
        mm_kwargs = prompt.get("mm_processor_kwargs") or {}
        preset = None
        try:
            prepare = _prepare_text_flag(sampling_params)
            instruct = prompt.get("instruct") or mm_kwargs.get("instruct")
            if instruct and instruct != "None":
                raise ValueError(NO_INSTRUCTIONS)
            has_reference = _has_reference_audio(prompt) or prompt.get("ref_audio_codes") is not None
            voice = prompt.pop("voice", None)
            if voice is not None:
                if has_reference:
                    raise ValueError(VOICE_OR_REFERENCE)
                preset = self.preset(str(voice).lower())
                prompt["ref_audio_codes"], prompt["ref_text"] = preset.codes, preset.transcript
            elif not has_reference:
                raise ValueError(
                    "Reverb-TTS needs a voice: a preset (voice) or a reference recording (ref_audio). Presets: "
                    + (", ".join(sorted(self.presets)) or "none")
                )
            lang = prompt.get("lang") or mm_kwargs.get("lang") or (preset.language if preset else None)
            if lang is None:
                raise ValueError(f"Reverb-TTS needs a language (lang): one of {', '.join(LANGUAGES)}")
            lang = language_code(lang)
            text = prompt.get("input") or prompt.get("text") or prompt.get("prompt")
            if prepare:
                if not verbalis_available():
                    raise ValueError(VERBALIS_MISSING)
                if text:
                    text = prepare_text(str(text), lang)
                ref_text = prompt.get("ref_text") or mm_kwargs.get("ref_text")
                if preset is None and isinstance(ref_text, str) and ref_text.strip():
                    prompt["ref_text"] = prepare_text(ref_text, lang)
            if not text or not str(text).strip():
                raise ValueError("Empty text prompt: the input has nothing to speak")
        except ValueError as exc:
            return DiffusionOutput.from_exception(OmniClientError(str(exc)))

        prompt.update(input=text, lang=lang, instruct=None)
        prompt.pop("text", None)
        prompt.pop("prompt", None)
        prepared = super()._prepare_request_input(prompt, sampling_params)
        if preset is not None and isinstance(prepared, _PreparedReverbRequest):
            prepared.reference_rms = _PRESET_RMS
        return prepared

    def _prepare_asr_transcript(self, transcript: str, lang: str, sampling_params: OmniDiffusionSamplingParams) -> str:
        """Verbalize a reference's ASR transcript like request text, unless ``prepare_text`` is false."""
        return prepare_text(transcript, lang) if _prepare_text_flag(sampling_params) else transcript

    def _prepare_chunk_input(
        self,
        text: str,
        lang: str,
        instruct: str,
        ref_text: str | None,
        ref_audio_tokens: torch.Tensor | None,
        seed: int | None,
        chunks: _OmniVoiceChunks | None = None,
        *,
        reference_rms: float | None = None,
    ) -> _PreparedReverbRequest:
        """Tokenize one chunk's prompt whole, in the reference package's format."""
        if ref_audio_tokens is None or not ref_text:
            raise ValueError("Reverb-TTS needs reference codes and their transcript")
        prompt = (
            f"<|denoise|><|lang_start|>{lang}<|lang_end|><|instruct_start|>None<|instruct_end|>"
            f"<|text_start|>{ref_text} {text}<|text_end|>"
        )
        return _PreparedReverbRequest(
            ids=torch.tensor(self.tokenizer.encode(prompt).ids, dtype=torch.long),
            reference=ref_audio_tokens,
            target_len=self._estimate_target_len(text, ref_text, ref_audio_tokens),
            seed=seed,
            chunks=chunks,
            reference_rms=reference_rms,
        )

    def _decode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Decode [B, 8, T] codes, cutting ``end_cut`` seconds where the codec can leave a burst of noise."""
        audio = self.decoder(tokens)
        cut = int(self.config.end_cut * self.sample_rate)
        return audio[..., : max(audio.shape[-1] - cut, 0)]

    @torch.inference_mode()
    def forward(self, req: DiffusionRequestBatch) -> list[DiffusionOutput]:
        """Generate one chunk per active request per round, keeping output order.

        A request's chunk ``k`` samples with seed ``seed + k``, as the reference
        does for the pieces of a long text; a request without a seed draws one.
        A request that cannot be prepared fails alone, with its own error. The
        engine's startup warmup request carries no voice, so it runs on a preset.
        """
        outputs: list[DiffusionOutput | None] = [None] * len(req.requests)
        active: list[tuple[int, _PreparedReverbRequest, int]] = []
        for index, request in enumerate(req.requests):
            prompt = request.prompt or ""
            if OmniDiffusionRequest.is_dummy_run_request_id(request.request_id):
                if not self.presets:
                    outputs[index] = DiffusionOutput(output=torch.zeros(1, 1, 1))
                    continue
                prompt = self._warmup_prompt()
                extra_args = request.sampling_params.extra_args or {}
                request.sampling_params.extra_args = {**extra_args, "prepare_text": False}
            try:
                prepared = self._prepare_request_input(prompt, request.sampling_params)
                if isinstance(prepared, DiffusionOutput):
                    outputs[index] = prepared
                else:
                    active.append((index, prepared, _check_seed(prepared.seed)))
            except (RuntimeError, TypeError, ValueError) as exc:
                if not isinstance(exc, OmniClientError):
                    logger.exception("Reverb-TTS could not prepare request %s", request.request_id)
                outputs[index] = DiffusionOutput.from_exception(exc)
        if not active:
            return outputs

        steps = req.requests[0].sampling_params.num_inference_steps
        try:
            sampler = ReverbSamplerConfig.from_config(self.config, steps=steps)
        except ValueError as exc:
            for index, _, _ in active:
                outputs[index] = DiffusionOutput.from_exception(OmniClientError(str(exc)))
            return outputs

        while active:
            prompts = [
                ReverbPrompt(
                    prepared.ids,
                    prepared.reference,
                    prepared.target_len,
                    seed + (prepared.chunks.index if prepared.chunks is not None else 0),
                )
                for _, prepared, seed in active
            ]
            takes = self.generator.generate(prompts, sampler)
            next_active = []
            for (index, prepared, seed), codes in zip(active, takes):
                result, next_prepared = self._decode_chunk(prepared, codes.to(self.device).unsqueeze(0))
                outputs[index] = result
                if next_prepared is not None:
                    next_active.append((index, next_prepared, seed))
            active = next_active
        return outputs

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load as OmniVoice does, building the codec decoder in fp32 whatever the generator's dtype."""
        with set_default_torch_dtype(torch.float32):
            return super().load_weights(weights)


__all__ = ["ReverbPipeline", "get_omnivoice_post_process_func"]
