# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
OmniVoice TTS Pipeline for vLLM-Omni diffusion engine.

Single-stage pipeline that runs the full text-to-speech flow:
  text → tokenize → 32-step iterative unmasking → 8-codebook tokens → DAC decode → 24kHz audio

Supports request-mode and step-mode execution with bounded text chunks.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import torch
import torchaudio
from tokenizers import Tokenizer as HFTokenizer
from torch import nn
from vllm.logger import init_logger
from vllm.utils.platform_utils import is_pin_memory_available

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.interface import SupportAudioOutput
from vllm_omni.diffusion.models.omnivoice.audio import (
    add_reference_punctuation,
    postprocess_generated_audio,
    prepare_reference_audio,
)
from vllm_omni.diffusion.models.omnivoice.chunking import join_audio_chunks, split_text_into_chunks
from vllm_omni.diffusion.worker.input_batch import InputBatch
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.omnivoice.duration import RuleDurationEstimator
from vllm_omni.model_executor.models.omnivoice.omnivoice_decoder import (
    OmniVoiceDecoder,
    resolve_audio_tokenizer_path,
)
from vllm_omni.model_executor.models.omnivoice.omnivoice_generator import (
    OmniVoiceGenerator,
    _build_cu_seqs,
    _get_time_steps,
)
from vllm_omni.transformers_utils.configs.omnivoice import OmniVoiceConfig
from vllm_omni.utils.speaker_cache import get_speaker_cache

try:
    from transformers import HiggsAudioV2TokenizerModel
except ImportError:
    HiggsAudioV2TokenizerModel = None

try:
    from transformers import pipeline as hf_pipeline
except ImportError:
    hf_pipeline = None

logger = init_logger(__name__)

# Bound full generation passes even when clients request very small chunks.
_MAX_AUDIO_CHUNKS = 64
_ASR_MODEL_NAME = "openai/whisper-large-v3-turbo"
_INLINE_CACHE_MAX_ENTRIES = 8


def check_reference_codes(codes: object, num_codebooks: int, mask_id: int) -> torch.Tensor:
    """Precomputed reference codes as a long tensor of [num_codebooks, frames] codec ids below ``mask_id``."""
    expected = f"ref_audio_codes must be integer codes shaped [{num_codebooks}, frames]"
    try:
        codes = torch.as_tensor(codes)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{expected}, got {type(codes).__name__}") from exc
    if (
        codes.dim() != 2
        or codes.shape[0] != num_codebooks
        or codes.shape[1] == 0
        or codes.is_floating_point()
        or codes.is_complex()
    ):
        raise ValueError(f"{expected}, got {codes.dtype} {tuple(codes.shape)}")
    if int(codes.min()) < 0 or int(codes.max()) >= mask_id:
        raise ValueError(f"ref_audio_codes must lie in [0, {mask_id})")
    return codes.long()


@dataclass
class _OmniVoiceChunks:
    texts: list[str]
    lang: str
    instruct: str
    ref_text: str | None
    ref_audio_tokens: torch.Tensor | None
    index: int = 0
    audio: list[torch.Tensor] = field(default_factory=list)
    copy_stream: torch.Stream | None = None


def _parse_asr_config(additional_config: Mapping[str, object] | None) -> tuple[bool, str, str | None]:
    """Return validated OmniVoice ASR settings from the model config."""
    if additional_config is None:
        additional_config = {}
    if not isinstance(additional_config, Mapping):
        raise TypeError(f"additional_config must be a mapping or None, got {type(additional_config)!r}")

    raw_config = additional_config.get("omnivoice_asr", {})
    if not isinstance(raw_config, Mapping):
        raise TypeError(f"additional_config['omnivoice_asr'] must be a mapping, got {type(raw_config)!r}")

    load_asr_on_startup = raw_config.get("load_asr_on_startup", False)
    if not isinstance(load_asr_on_startup, bool):
        raise TypeError("additional_config['omnivoice_asr']['load_asr_on_startup'] must be a bool")

    model_name = raw_config.get("asr_model_name", _ASR_MODEL_NAME)
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("additional_config['omnivoice_asr']['asr_model_name'] must be a non-empty string")

    asr_device = raw_config.get("asr_device")
    if asr_device is not None and (not isinstance(asr_device, str) or not asr_device.strip()):
        raise ValueError("additional_config['omnivoice_asr']['asr_device'] must be a non-empty string")

    return load_asr_on_startup, model_name.strip(), asr_device.strip() if asr_device is not None else None


@dataclass
class _PreparedOmniVoiceRequest:
    input_ids: torch.Tensor
    audio_mask: torch.Tensor
    cond_len: int
    target_len: int
    seed: int | None
    chunks: _OmniVoiceChunks | None = None
    reference_rms: float | None = None


def get_omnivoice_post_process_func(od_config: OmniDiffusionConfig):
    """Post-processing: convert audio tensor to numpy for WAV encoding."""

    def post_process_func(audio: torch.Tensor, output_type: str = "np"):
        if output_type == "pt":
            return audio
        return audio.cpu().float().numpy()

    return post_process_func


def _combine_text(text, ref_text: str | None = None) -> str:
    # combine with reference text if not None
    if ref_text:
        full_text = ref_text.strip() + " " + text.strip()
    else:
        full_text = text.strip()

    # filter out newline / carriage-return characters
    full_text = re.sub(r"[\r\n]+", "", full_text)

    # replace Chinese parentheses with English ones
    full_text = full_text.replace("\uff08", "(").replace("\uff09", ")")

    # collapse consecutive spaces / tabs into a single space
    full_text = re.sub(r"[ \t]+", " ", full_text)

    # remove spaces around chinese characters
    chinese_range = r"[\u4e00-\u9fff]"
    pattern = rf"(?<={chinese_range})\s+|\s+(?={chinese_range})"
    full_text = re.sub(pattern, "", full_text)

    return full_text


_NONVERBAL_PATTERN = re.compile(
    r"\[(laughter|sigh|confirmation-en|question-en|question-ah|question-oh|"
    r"question-ei|question-yi|surprise-ah|surprise-oh|surprise-wa|"
    r"surprise-yo|dissatisfaction-hnn)\]"
)


def _tokenize_with_nonverbal_tags(text: str, tokenizer) -> list[int]:
    """Tokenize text containing non-verbal tags, handling each tag independently.

    Non-verbal tags are tokenized standalone to guarantee consistent token
    IDs regardless of surrounding language context (Chinese, English, etc.).

    Args:
        text: Full text string potentially containing non-verbal tags.
        tokenizer: HuggingFace text tokenizer instance.
    Returns:
        Token IDs list of length seq_len.
    """
    parts = []
    last_end = 0
    for m in _NONVERBAL_PATTERN.finditer(text):
        if m.start() > last_end:
            segment = text[last_end : m.start()]
            ids = tokenizer.encode(segment)
            if ids:
                parts.append(ids)
        tag_ids = tokenizer.encode(m.group())
        if tag_ids:
            parts.append(tag_ids)
        last_end = m.end()
    if last_end < len(text):
        segment = text[last_end:]
        ids = tokenizer.encode(segment)
        if ids:
            parts.append(ids)

    if not parts:
        return tokenizer.encode(text).ids
    else:
        combined = []
        for p in parts:
            combined.extend(p.ids)
    return combined


def _parse_chunking_seconds(
    name: str,
    value: object,
    *,
    allow_zero: bool,
) -> float:
    if isinstance(value, bool):
        raise OmniClientError(f"{name} must be a number")
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise OmniClientError(f"{name} must be a number") from error

    if not math.isfinite(seconds) or seconds < 0 or (seconds == 0 and not allow_zero):
        requirement = "non-negative" if allow_zero else "positive"
        raise OmniClientError(f"{name} must be a finite {requirement} number")
    return seconds


def _copy_audio_to_cpu(
    audio: torch.Tensor,
    copy_stream: torch.Stream | None,
) -> torch.Tensor:
    if audio.device.type == "cpu":
        return audio
    if copy_stream is None:
        return audio.detach().cpu()

    host_audio = torch.empty_like(audio, device="cpu", pin_memory=True)
    compute_stream = torch.accelerator.current_stream()
    copy_stream.wait_stream(compute_stream)
    torch.accelerator.set_stream(copy_stream)
    try:
        host_audio.copy_(audio, non_blocking=True)
        audio.record_stream(copy_stream)
    finally:
        torch.accelerator.set_stream(compute_stream)
    return host_audio


class OmniVoicePipeline(nn.Module, SupportAudioOutput):
    """OmniVoice text-to-speech pipeline for the diffusion engine.

    Wraps OmniVoiceGenerator (32-step iterative unmasking) and
    OmniVoiceDecoder (HiggsAudioV2 RVQ + DAC) into a single forward() call.
    """

    audio_sample_rate = 24000

    support_audio_output: ClassVar[bool] = True
    supports_request_batch: ClassVar[bool] = True
    supports_step_execution: ClassVar[bool] = True
    config_class: ClassVar[type[OmniVoiceConfig]] = OmniVoiceConfig
    generator_class: ClassVar[type[nn.Module]] = OmniVoiceGenerator

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__()
        self.od_config = od_config
        self.device = get_local_device()
        self.model_path = od_config.model
        self._initialize_asr(getattr(od_config, "additional_config", None))
        self._inline_reference_cache: OrderedDict[tuple[object, ...], dict[str, object]] = OrderedDict()

        # Resolve model path (HF hub ID → local cache)
        self.model_path, self.weights_path, tokenizer_path = self._resolve_checkpoint(self.model_path)

        # Load OmniVoice config
        with open(os.path.join(self.weights_path, "config.json")) as f:
            hf_config = json.load(f)
        self.config = self.config_class(**hf_config)

        # Build generator and decoder
        self.generator = self.generator_class(self.config, od_config)
        self.decoder = OmniVoiceDecoder(self.config)

        # Tokenizer (low-level, avoids HF tokenizer extra_special_tokens issue)
        self.tokenizer = HFTokenizer.from_file(tokenizer_path)

        # Audio tokenizer for voice cloning (requires transformers>=5.3)
        self.audio_tokenizer_path = resolve_audio_tokenizer_path(self.config, self.model_path)
        if HiggsAudioV2TokenizerModel is not None:
            self.audio_tokenizer = HiggsAudioV2TokenizerModel.from_pretrained(
                self.audio_tokenizer_path, device_map=self.device
            ).eval()
            logger.info("HiggsAudioV2 tokenizer loaded for voice cloning on %s", self.device)
        else:
            self.audio_tokenizer = None
            logger.warning("Voice cloning disabled (requires transformers>=5.3.0).")

        # Duration estimator
        self.duration_estimator = RuleDurationEstimator()

        # Speaker cache for ref_audio_tokens
        self._speaker_cache = get_speaker_cache()

        # Generation parameters
        self.num_step = self.config.num_step
        self.guidance_scale = self.config.guidance_scale
        self.t_shift = self.config.t_shift
        self.layer_penalty_factor = self.config.layer_penalty_factor
        self.position_temperature = self.config.position_temperature
        self.class_temperature = self.config.class_temperature
        self.sample_rate = self.config.sample_rate

    def _resolve_checkpoint(self, model: str) -> tuple[str, str, str]:
        """Return the checkpoint root, its generator weights folder and its tokenizer.json.

        k2-fsa/OmniVoice keeps config.json, model.safetensors and tokenizer.json at the root.
        """
        if not os.path.isdir(model):
            from vllm_omni.transformers_utils.repo_utils import hf_api

            model = hf_api().snapshot_download(model)
        return model, model, os.path.join(model, "tokenizer.json")

    def _initialize_asr(self, additional_config: Mapping[str, object] | None) -> None:
        load_asr_on_startup, self._asr_model_name, self._asr_device = _parse_asr_config(additional_config)
        self._asr_pipeline = None
        if load_asr_on_startup:
            self._load_asr_pipeline()

    def _load_asr_pipeline(self):
        """Load the configured reference-audio ASR pipeline."""
        if self._asr_pipeline is not None:
            return self._asr_pipeline
        asr_device = self._asr_device if self._asr_device is not None else self.device
        if hf_pipeline is None:
            raise RuntimeError(
                "OmniVoice automatic transcription requires the Hugging Face "
                f"ASR pipeline ({self._asr_model_name!r}) on device {asr_device}."
            )

        asr_dtype = torch.float16 if str(asr_device).lower().startswith(("cuda", "xpu")) else torch.float32
        logger.info(
            "Loading OmniVoice ASR model %s on %s",
            self._asr_model_name,
            asr_device,
        )
        try:
            asr_pipeline = hf_pipeline(
                "automatic-speech-recognition",
                model=self._asr_model_name,
                dtype=asr_dtype,
                device=asr_device,
            )
            # Transformers keeps a newly loaded pipeline model on CPU when a
            # torch.distributed process group is already initialized. vLLM
            # workers always have one, so explicitly honor the configured
            # device after construction, as other auxiliary models do here.
            target_device = torch.device(asr_device)
            asr_pipeline.model = asr_pipeline.model.to(target_device)
            asr_pipeline.device = target_device
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load OmniVoice ASR model {self._asr_model_name!r} on device {asr_device}: {exc}"
            ) from exc
        self._asr_pipeline = asr_pipeline
        logger.info("OmniVoice ASR model loaded on %s", asr_device)
        return self._asr_pipeline

    @torch.inference_mode()
    def _transcribe_ref_audio(self, ref_audio) -> str:
        """Transcribe a reference waveform with the lazily loaded ASR model."""
        waveform, sr = ref_audio
        if isinstance(waveform, torch.Tensor):
            waveform = waveform.detach().cpu().numpy()
        waveform = np.squeeze(np.array(waveform, copy=True))
        result = self._load_asr_pipeline()(
            {
                "array": waveform,
                "sampling_rate": int(sr),
            }
        )
        if not isinstance(result, dict) or "text" not in result:
            raise RuntimeError("OmniVoice ASR returned a malformed result without a 'text' field.")
        transcript = result["text"]
        if not isinstance(transcript, str):
            raise RuntimeError("OmniVoice ASR returned a malformed result: 'text' must be a string.")
        transcript = transcript.strip()
        if not transcript:
            raise ValueError("OmniVoice ASR returned an empty reference transcription.")
        return transcript

    def _resolve_ref_text(self, ref_audio, ref_text: str | None) -> str | None:
        """Resolve missing reference text only when reference audio is present."""
        if ref_audio is not None and (ref_text is None or not ref_text.strip()):
            logger.debug("Automatically transcribing OmniVoice reference audio")
            return self._transcribe_ref_audio(ref_audio)
        return ref_text

    def _prepare_asr_transcript(self, transcript: str, lang: str, sampling_params: OmniDiffusionSamplingParams) -> str:
        """Write an ASR transcript of the reference the way the model reads text; OmniVoice reads it as is.

        Runs after the speaker caches, which keep the transcript as ASR wrote it.
        """
        return transcript

    def _estimate_target_len(
        self,
        text: str,
        ref_text: str | None,
        ref_audio_tokens: torch.Tensor | None,
    ) -> int:
        """Estimate target audio tokens using resolved voice-clone conditioning."""
        if ref_audio_tokens is None or not ref_text:
            ref_text = "Nice to meet you."
            num_ref_audio_tokens = 25
        else:
            num_ref_audio_tokens = ref_audio_tokens.size(-1)

        target_len = self.duration_estimator.estimate_duration(
            text,
            ref_text,
            num_ref_audio_tokens,
        )
        return max(1, int(target_len))

    def _encode_ref_audio(self, audio_signal: torch.Tensor, sr: int) -> torch.Tensor:
        """Encode reference audio to 8-codebook tokens for voice cloning."""
        if self.audio_tokenizer is None:
            raise RuntimeError("Audio tokenizer not available for voice cloning")
        if audio_signal.dim() == 1:
            audio_signal = audio_signal.unsqueeze(0)
        # Resample to tokenizer's expected sample rate
        target_sr = self.audio_tokenizer.config.sample_rate
        if sr != target_sr:
            audio_signal = torchaudio.functional.resample(audio_signal, sr, target_sr)
        # Ensure mono [B, 1, samples]
        if audio_signal.dim() == 2:
            audio_signal = audio_signal.unsqueeze(1)
        with torch.inference_mode():
            tokens = self.audio_tokenizer.encode(
                audio_signal.to(self.audio_tokenizer.device), return_dict=False
            )  # [B, 8, T_ref]
            tokens = tokens.squeeze(0)  # [8, T_ref]
        return tokens

    @staticmethod
    def _inline_cache_key(prepared_audio, preparation_mode: str) -> tuple[object, ...]:
        waveform = np.ascontiguousarray(prepared_audio.waveform, dtype=np.float32)
        digest = hashlib.sha256(waveform.tobytes()).digest()
        return (
            preparation_mode,
            digest,
            tuple(waveform.shape),
            int(prepared_audio.sample_rate),
            float(prepared_audio.original_rms),
        )

    def _get_inline_cache(self, key: tuple[object, ...]) -> dict[str, object] | None:
        cached = self._inline_reference_cache.pop(key, None)
        if cached is not None:
            self._inline_reference_cache[key] = cached
        return cached

    def _put_inline_cache(self, key: tuple[object, ...], artifacts: dict[str, object]) -> None:
        self._inline_reference_cache[key] = artifacts
        self._inline_reference_cache.move_to_end(key)
        while len(self._inline_reference_cache) > _INLINE_CACHE_MAX_ENTRIES:
            self._inline_reference_cache.popitem(last=False)

    def _prepare_request_input(
        self,
        prompt: Any,
        sampling_params: OmniDiffusionSamplingParams,
    ) -> _PreparedOmniVoiceRequest | DiffusionOutput:
        """Build one request's conditional/unconditional model inputs."""
        ref_audio = None
        ref_codes = None
        ref_text = None
        lang = "None"
        instruct = "None"
        voice_name = None
        extra = sampling_params.extra_args or {}
        # Legacy model-owned seeds must survive the request's random default.
        seed = extra.get("seed")
        if seed is None:
            seed = sampling_params.seed
        try:
            chunk_duration = _parse_chunking_seconds(
                "audio_chunk_duration",
                extra.get("audio_chunk_duration", self.config.audio_chunk_duration),
                allow_zero=False,
            )
            chunk_threshold = _parse_chunking_seconds(
                "audio_chunk_threshold",
                extra.get("audio_chunk_threshold", self.config.audio_chunk_threshold),
                allow_zero=True,
            )
        except OmniClientError as error:
            return DiffusionOutput.from_exception(error)

        if isinstance(prompt, dict):
            text = prompt.get("input") or prompt.get("text") or prompt.get("prompt")
            ref_audio = prompt.get("ref_audio")
            ref_codes = prompt.get("ref_audio_codes")
            ref_text = prompt.get("ref_text")
            voice_name = prompt.get("voice_name")
            lang = prompt.get("lang")
            instruct = prompt.get("instruct")
            mm_data = prompt.get("multi_modal_data") or {}
            mm_kwargs = prompt.get("mm_processor_kwargs") or {}
            if ref_audio is None:
                audio_field = mm_data.get("audio")
                if isinstance(audio_field, list):
                    if len(audio_field) == 1:
                        audio_field = audio_field[0]
                    elif len(audio_field) > 1:
                        return DiffusionOutput(
                            error=f"OmniVoice voice cloning supports a single reference audio; got {len(audio_field)}"
                        )
                    else:
                        audio_field = None
                if audio_field is not None:
                    if isinstance(audio_field, tuple) and len(audio_field) == 2:
                        ref_audio = audio_field
                    else:
                        sr = mm_kwargs.get("sample_rate") or self.sample_rate
                        ref_audio = (audio_field, int(sr))
            if ref_text is None:
                ref_text = mm_kwargs.get("ref_text")
            if lang is None:
                lang = mm_kwargs.get("lang")
            if instruct is None:
                instruct = mm_kwargs.get("instruct")

            if isinstance(ref_text, str):
                ref_text = ref_text.strip() or None

            if not text:
                return DiffusionOutput(error="Empty text prompt")
            lang = lang or "None"
            instruct = instruct or "None"
        else:
            text = str(prompt)
            if not text:
                return DiffusionOutput(error="Empty text prompt")

        device = self.device

        ref_audio_tokens = None
        reference_rms = None
        if ref_codes is not None:
            if ref_audio is not None:
                return DiffusionOutput.from_exception(
                    OmniClientError("Pass either ref_audio or ref_audio_codes, not both")
                )
            if not ref_text:
                return DiffusionOutput.from_exception(
                    OmniClientError("ref_audio_codes needs ref_text, the transcript of the reference")
                )
            try:
                ref_audio_tokens = check_reference_codes(
                    ref_codes, self.config.num_audio_codebook, self.config.audio_mask_id
                ).to(self.device)
            except ValueError as exc:
                return DiffusionOutput.from_exception(OmniClientError(str(exc)))
            ref_text = add_reference_punctuation(ref_text)
        if ref_audio is not None:
            needs_asr = ref_text is None
            if self.audio_tokenizer is None:
                raise RuntimeError(
                    "Voice cloning requires transformers>=5.3.0. Try: uv pip install 'transformers>=5.3.0'"
                )
            preparation_mode = "asr" if needs_asr else "explicit"
            _cache_key = None
            if voice_name:
                _cache_key = self._speaker_cache.make_cache_key(
                    voice_name,
                    model_type=f"omnivoice_{preparation_mode}",
                    created_at=int(prompt.get("voice_created_at") or 0),
                )
                cached = self._speaker_cache.get(_cache_key)
                if cached is not None and (not needs_asr or cached.get("ref_text")):
                    ref_audio_tokens = cached["ref_audio_tokens"].to(device)
                    reference_rms = cached["reference_rms"]
                    if needs_asr:
                        ref_text = cached["ref_text"]
                    _cache_key = None  # hit → don't store again
                    logger.debug("Speaker cache HIT for OmniVoice speaker '%s'", voice_name)

            if ref_audio_tokens is None:
                audio_signal, sample_rate = ref_audio
                try:
                    prepared_audio = prepare_reference_audio(
                        audio_signal,
                        int(sample_rate),
                        target_sample_rate=self.audio_tokenizer.config.sample_rate,
                        hop_length=self.audio_tokenizer.config.hop_length,
                        trim_long=needs_asr,
                    )
                except (RuntimeError, ValueError) as exc:
                    return DiffusionOutput(error=str(exc))
                reference_rms = prepared_audio.original_rms
                reference_duration = prepared_audio.waveform.shape[-1] / prepared_audio.sample_rate
                if reference_duration > 20.0:
                    logger.warning(
                        "OmniVoice reference audio is %.1fs long (>20s); this may increase memory use "
                        "and reduce cloning quality.",
                        reference_duration,
                    )

                inline_cache_key = None
                if not voice_name:
                    inline_cache_key = self._inline_cache_key(prepared_audio, preparation_mode)
                    cached = self._get_inline_cache(inline_cache_key)
                    if cached is not None:
                        ref_audio_tokens = cached["ref_audio_tokens"].to(device)
                        reference_rms = cached["reference_rms"]
                        if needs_asr:
                            ref_text = cached["ref_text"]
                        logger.debug("Inline OmniVoice reference cache HIT")

                if ref_audio_tokens is None and needs_asr:
                    try:
                        ref_text = self._resolve_ref_text(
                            (prepared_audio.waveform, prepared_audio.sample_rate),
                            ref_text,
                        )
                    except (RuntimeError, ValueError) as exc:
                        return DiffusionOutput(error=str(exc))
            if ref_audio_tokens is None:
                ref_audio_tokens = self._encode_ref_audio(
                    torch.from_numpy(prepared_audio.waveform),
                    prepared_audio.sample_rate,
                ).to(device)

                # Store named and inline entries for the matching preparation mode.
                if _cache_key is not None:
                    self._speaker_cache.put(
                        _cache_key,
                        {
                            "ref_audio_tokens": ref_audio_tokens.cpu(),
                            "ref_text": ref_text if needs_asr else None,
                            "reference_rms": reference_rms,
                        },
                    )
                    logger.debug("Speaker cache STORE for OmniVoice speaker '%s'", voice_name)
                elif not voice_name:
                    self._put_inline_cache(
                        inline_cache_key,
                        {
                            "ref_audio_tokens": ref_audio_tokens.cpu(),
                            "ref_text": ref_text if needs_asr else None,
                            "reference_rms": reference_rms,
                        },
                    )
                    logger.debug("Inline OmniVoice reference cache STORE")

            if ref_text:
                if needs_asr:
                    ref_text = self._prepare_asr_transcript(ref_text, lang, sampling_params)
                ref_text = add_reference_punctuation(ref_text)

        target_len = self._estimate_target_len(text, ref_text, ref_audio_tokens)
        chunks = None
        if target_len > chunk_threshold * self.config.frame_rate:
            frame_budget = chunk_duration * self.config.frame_rate
            max_characters = (
                len(text) if frame_budget >= target_len else max(1, int(frame_budget * len(text) / target_len))
            )
            texts = split_text_into_chunks(text, max_characters)
            if len(texts) > _MAX_AUDIO_CHUNKS:
                return DiffusionOutput.from_exception(
                    OmniClientError(
                        f"OmniVoice requests support at most {_MAX_AUDIO_CHUNKS} audio chunks; "
                        f"the requested settings produce {len(texts)}. "
                        "Use a larger audio_chunk_duration or send less text."
                    )
                )
            chunks = _OmniVoiceChunks(texts, lang, instruct, ref_text, ref_audio_tokens)
            text = texts[0]
        return self._prepare_chunk_input(
            text, lang, instruct, ref_text, ref_audio_tokens, seed, chunks, reference_rms=reference_rms
        )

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
    ) -> _PreparedOmniVoiceRequest:
        target_len = self._estimate_target_len(text, ref_text, ref_audio_tokens)
        style_text = f"<|denoise|><|lang_start|>{lang}<|lang_end|><|instruct_start|>{instruct}<|instruct_end|>"
        full_text = _combine_text(ref_text=ref_text, text=text)
        wrapped_text = f"<|text_start|>{full_text}<|text_end|>"
        style_tokens = self.tokenizer.encode(style_text).ids
        text_tokens = _tokenize_with_nonverbal_tags(wrapped_text, self.tokenizer)
        encoding_ids = style_tokens + text_tokens
        text_tokens_tensor = torch.tensor(encoding_ids, dtype=torch.long, device=self.device)
        text_len = text_tokens_tensor.shape[0]

        num_cb = self.config.num_audio_codebook
        mask_id = self.config.audio_mask_id
        text_ids = text_tokens_tensor.unsqueeze(0).repeat(num_cb, 1)
        target_ids = torch.full((num_cb, target_len), mask_id, dtype=torch.long, device=self.device)
        cond_ids = (
            torch.cat([text_ids, ref_audio_tokens, target_ids], dim=1)
            if ref_audio_tokens is not None
            else torch.cat([text_ids, target_ids], dim=1)
        )
        cond_len = cond_ids.shape[1]
        uncond_ids = target_ids.clone()
        input_ids = torch.cat([cond_ids, uncond_ids], dim=1).transpose(0, 1).contiguous()

        max_len = input_ids.shape[0]
        audio_mask = torch.zeros(max_len, dtype=torch.bool, device=self.device)
        audio_mask[text_len:] = True

        return _PreparedOmniVoiceRequest(
            input_ids=input_ids,
            audio_mask=audio_mask,
            cond_len=cond_len,
            target_len=target_len,
            seed=seed,
            chunks=chunks,
            reference_rms=reference_rms,
        )

    def _collate_request_inputs(
        self,
        prepared_requests: Sequence[_PreparedOmniVoiceRequest],
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Pack request-major [cond, uncond] token sequences."""
        input_ids: list[torch.Tensor] = []
        audio_masks: list[torch.Tensor] = []
        cond_lens: list[int] = []

        for request in prepared_requests:
            input_id = request.input_ids
            audio_mask = request.audio_mask
            cond_len = request.cond_len
            input_ids.append(input_id)
            audio_masks.append(audio_mask)
            cond_lens.append(cond_len)

        input_ids = torch.cat(input_ids, dim=0)
        audio_masks = torch.cat(audio_masks, dim=0)

        return input_ids, audio_masks, cond_lens

    def prepare_encode(self, state: StepRequestState) -> StepRequestState:
        prompt = state.prompt if state.prompt else ""
        prepared = self._prepare_request_input(prompt, state.sampling)
        if isinstance(prepared, DiffusionOutput):
            raise OmniClientError(prepared.error or "OmniVoice request preparation failed")

        # Legacy model seeds take precedence over the shared request's random default.
        seed = prepared.seed if prepared.seed is not None else state.sampling.seed
        state.extra["generator"] = torch.Generator(device=self.device).manual_seed(
            seed if seed is not None else random.randint(0, 2**63 - 1)
        )
        return self._prepare_step_chunk(state, prepared)

    def _prepare_step_chunk(self, state: StepRequestState, prepared: _PreparedOmniVoiceRequest) -> StepRequestState:
        state.extra["prepared"] = prepared
        state.step_index = 0
        prepared_request = prepared
        cond_len = prepared_request.cond_len
        target_len = prepared_request.target_len
        input_ids = prepared_request.input_ids
        audio_mask = prepared_request.audio_mask
        device = self.device
        mask_id = self.config.audio_mask_id
        num_codebooks = self.config.num_audio_codebook
        num_step = (
            state.sampling.num_inference_steps if state.sampling.num_inference_steps is not None else self.num_step
        )

        t_shift = self.t_shift

        # Initialize all target tokens as [MASK]
        tokens = torch.full((1, num_codebooks, target_len), mask_id, dtype=torch.long, device=device)

        timesteps = _get_time_steps(0.0, 1.0, num_step + 1, t_shift)

        # Compute unmasking schedule
        schedules = []
        total_mask = target_len * num_codebooks
        rem = total_mask
        sched = []
        for step in range(num_step):
            num = (
                rem
                if step == num_step - 1
                else min(
                    math.ceil(total_mask * (timesteps[step + 1] - timesteps[step])),
                    rem,
                )
            )
            sched.append(int(num))
            rem -= int(num)
        schedules = torch.tensor(sched, dtype=torch.long, device=device)

        layer_ids = torch.arange(num_codebooks, device=device).view(1, -1, 1)

        guidance_scale = (
            state.sampling.guidance_scale if state.sampling.guidance_scale is not None else self.guidance_scale
        )
        state.latents = input_ids
        state.timesteps = schedules
        state.guidance = guidance_scale
        # Sampling needs Python counts; reading GPU scalars would synchronize every step.
        state.extra["schedules"] = sched
        state.extra["layer_ids"] = layer_ids
        state.extra["t_shift"] = t_shift
        state.extra["cond_len"] = cond_len
        state.extra["target_len"] = target_len
        state.extra["audio_mask"] = audio_mask
        state.extra["tokens"] = tokens
        return state

    def denoise_step(self, input_batch: InputBatch, *, states: Sequence[StepRequestState] | None = None, **kwargs: Any):
        input_ids = input_batch.latents
        use_cuda_graph = self.generator._cuda_graph_fwd is not None and input_ids.is_cuda
        layer_ids = states[0].extra["layer_ids"]

        audio_masks: list[torch.Tensor] = []
        target_lens: list[int] = []
        batch_tokens: list[torch.Tensor] = []
        cond_lens: list[int] = []

        steps: list[int] = []
        schedules: list[list[int]] = []
        generators: list[torch.Generator] = []
        guidance_scales: list[float] = []

        for state in states:
            audio_masks.append(state.extra.get("audio_mask", None))
            cond_lens.append(state.extra["cond_len"])
            target_lens.append(state.extra["target_len"])
            batch_tokens.append(state.extra["tokens"])
            guidance_scales.append(state.guidance)
            generators.append(state.extra.get("generator", None))
            schedules.append(state.extra["schedules"])
            steps.append(state.step_index)

        audio_masks = torch.cat(audio_masks, dim=0)

        B = len(target_lens)
        cu_seqs = _build_cu_seqs(cond_lens, target_lens, input_ids.device)

        position_temperature = self.position_temperature
        class_temperature = self.class_temperature
        layer_penalty_factor = self.layer_penalty_factor
        if use_cuda_graph:
            # Replay a fixed packed-token bucket with dynamic varlen metadata.
            batch_logits = self.generator._cuda_graph_fwd(input_ids, audio_masks, cu_seqs, B)
        else:
            # Run packed eager attention for the current active requests.
            inputs_embeds = self.generator._prepare_embeddings(input_ids, audio_masks)
            hidden_states = self.generator._transformer_forward(
                inputs_embeds,
                cu_seqs,
                max_seqlen=max(cond_lens),
            )
            # fp32 cast deferred to the per-item slices below.
            batch_logits = self.generator._get_logits(hidden_states)
        # batch_logits: [8, total_seq_len, 1025]

        target_offsets: list[int] = []
        target_offset = 0
        for target_len in target_lens:
            target_offsets.append(target_offset)
            target_offset += target_len

        sequence_offsets: list[int] = []
        sequence_offset = 0
        for cond_len, target_len in zip(cond_lens, target_lens):
            sequence_offsets.append(sequence_offset)
            sequence_offset += cond_len + target_len

        for i in range(B):
            k = schedules[i][steps[i]]
            if k <= 0:
                continue

            c_len = cond_lens[i]
            t_len = target_lens[i]

            # Extract logits for target region; upcast only the slices we actually consume.
            request_start = sequence_offsets[i]
            cond_end = request_start + c_len
            uncond_start = cond_end

            # Extract logits for target region; upcast only the slices we actually consume.
            c_logits = batch_logits[:, cond_end - t_len : cond_end, :].unsqueeze(0).to(torch.float32)
            u_logits = batch_logits[:, uncond_start : uncond_start + t_len, :].unsqueeze(0).to(torch.float32)
            sample = batch_tokens[i]
            sample_tokens = sample[..., :t_len]
            self.generator._unmask_one_request(
                c_logits,
                u_logits,
                sample_tokens,
                num_to_unmask=k,
                guidance_scale=guidance_scales[i],
                generator=generators[i],
                class_temperature=class_temperature,
                position_temperature=position_temperature,
                layer_penalty_factor=layer_penalty_factor,
                layer_ids=layer_ids,
            )

            # Mirror update into both cond and uncond input_ids halves for the next step.
            packed_sample_tokens = sample_tokens.squeeze(0).transpose(0, 1)
            input_ids[cond_end - t_len : cond_end] = packed_sample_tokens
            input_ids[uncond_start : uncond_start + t_len] = packed_sample_tokens
            states[i].extra["tokens"] = sample_tokens

        # InputBatch reuses its latents buffer across steps. Returning that
        # same storage would make the Runner persist per-request views into the
        # cached destination; the next make_batch() would then copy overlapping
        # source/destination slices. Break the alias at the lifecycle boundary.
        return input_ids.clone()

    def step_scheduler(self, state: StepRequestState, noise_pred: torch.Tensor, **kwargs: Any):
        state.latents = noise_pred
        state.step_index += 1

    def _decode_chunk(
        self, prepared: _PreparedOmniVoiceRequest, tokens: torch.Tensor
    ) -> tuple[DiffusionOutput | None, _PreparedOmniVoiceRequest | None]:
        audio = self._decode_tokens(tokens)
        chunks = prepared.chunks
        if chunks is None:
            if prepared.reference_rms is not None:
                audio = self._postprocess_audio(audio, prepared.reference_rms)
            return DiffusionOutput(output=audio), None
        if audio.device.type != "cpu" and is_pin_memory_available() and chunks.copy_stream is None:
            chunks.copy_stream = torch.Stream(device=audio.device)
        chunks.audio.append(_copy_audio_to_cpu(audio, chunks.copy_stream))
        if chunks.index == 0 and chunks.ref_audio_tokens is None:
            chunks.ref_text = chunks.texts[0]
            # Clone to avoid retaining the other requests' tokens from a packed batch.
            chunks.ref_audio_tokens = tokens[0].clone()
        chunks.index += 1
        if chunks.index == len(chunks.texts):
            if chunks.copy_stream is not None:
                chunks.copy_stream.synchronize()
            audio = join_audio_chunks(chunks.audio, self.sample_rate)
            if prepared.reference_rms is not None:
                audio = self._postprocess_audio(audio, prepared.reference_rms)
            return DiffusionOutput(output=audio), None
        next_prepared = self._prepare_chunk_input(
            chunks.texts[chunks.index],
            chunks.lang,
            chunks.instruct,
            chunks.ref_text,
            chunks.ref_audio_tokens,
            prepared.seed,
            chunks,
            reference_rms=prepared.reference_rms,
        )
        return None, next_prepared

    def _decode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Decode [B, 8, T] audio codes into [B, 1, samples] audio."""
        return self.decoder(tokens)

    def _postprocess_audio(self, audio: torch.Tensor, reference_rms: float) -> torch.Tensor:
        audio_np = audio.squeeze(0).detach().cpu().float().numpy()
        audio_np = postprocess_generated_audio(
            audio_np,
            sample_rate=self.sample_rate,
            reference_rms=reference_rms,
        )
        return torch.from_numpy(audio_np).unsqueeze(0)

    def post_decode(self, state: StepRequestState, **kwargs: Any):
        tokens = state.extra["tokens"]
        if tokens.dim() == 2:
            tokens = tokens.unsqueeze(0)
        result, next_prepared = self._decode_chunk(state.extra["prepared"], tokens)
        if next_prepared is not None:
            # The runner checks completion after post_decode. Reset for the next
            # chunk, retaining the request's generator and completed CPU audio.
            self._prepare_step_chunk(state, next_prepared)
        return result

    @torch.inference_mode()
    def forward(self, req: DiffusionRequestBatch) -> list[DiffusionOutput]:
        """Generate one chunk per active request per round, keeping output order."""
        prepared_requests: list[_PreparedOmniVoiceRequest] = []
        outputs = [None] * len(req.requests)
        prepared_indices: list[int] = []
        generators: list[torch.Generator] = []
        for i, request in enumerate(req.requests):
            prompt = request.prompt if request.prompt else ""
            prepared = self._prepare_request_input(prompt, request.sampling_params)
            if isinstance(prepared, DiffusionOutput):
                outputs[i] = prepared
                continue
            prepared_indices.append(i)
            prepared_requests.append(prepared)
            seed = prepared.seed if prepared.seed is not None else request.sampling_params.seed
            generators.append(
                torch.Generator(device=self.device).manual_seed(
                    seed if seed is not None else random.randint(0, 2**63 - 1)
                )
            )

        if not prepared_requests:
            return outputs

        sampling = req.requests[0].sampling_params
        num_step = sampling.num_inference_steps if sampling.num_inference_steps is not None else self.num_step
        guidance_scale = sampling.guidance_scale if sampling.guidance_scale is not None else self.guidance_scale
        while prepared_requests:
            target_lens = [request.target_len for request in prepared_requests]
            input_ids, audio_mask, cond_lens = self._collate_request_inputs(prepared_requests)
            tokens = self.generator(
                input_ids=input_ids,
                audio_mask=audio_mask,
                cond_lens=cond_lens,
                target_lens=target_lens,
                generators=generators,
                num_step=num_step,
                guidance_scale=guidance_scale,
                t_shift=self.t_shift,
                layer_penalty_factor=self.layer_penalty_factor,
                position_temperature=self.position_temperature,
                class_temperature=self.class_temperature,
            )
            next_requests, next_indices, next_generators = [], [], []
            offset = 0
            for prepared, index, generator in zip(prepared_requests, prepared_indices, generators):
                request_tokens = tokens[:, :, offset : offset + prepared.target_len]
                result, next_prepared = self._decode_chunk(prepared, request_tokens)
                outputs[index] = result
                if next_prepared is not None:
                    next_requests.append(next_prepared)
                    next_indices.append(index)
                    next_generators.append(generator)
                offset += prepared.target_len
            prepared_requests, prepared_indices, generators = next_requests, next_indices, next_generators
        return outputs

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load weights from model directory (not from the iterator).

        The diffusion model loader passes HF safetensors weights, but OmniVoice
        has custom weight names (llm.* → generator.*, audio_tokenizer.* → decoder.*).
        We load from model_path directly and return all param names to satisfy
        the loader's "all weights initialized" check.
        """
        # Consume the iterator (required by the loader contract)
        for _ in weights:
            pass

        device = self.device
        self.generator.load_weights(self.weights_path, device)
        self.generator = self.generator.to(device).eval()
        self.decoder.load_weights(self.audio_tokenizer_path, device)
        logger.info("OmniVoice pipeline loaded on %s", device)

        # Return all parameter names to indicate they're initialized
        return {name for name, _ in self.named_parameters()}
