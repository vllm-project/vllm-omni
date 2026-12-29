# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import math
from typing import Any

import numpy as np
import pybase64 as base64
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from vllm.inputs import TokensPrompt
from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams
from vllm.utils.async_utils import make_async

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest, RegisteredVoiceReference
from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import (
    ARTTSAdapter,
    PreparedRequest,
    SpeechServingContext,
    apply_max_new_tokens,
)
from vllm_omni.model_executor.models.breeze_tts_2.prompt import DEFAULT_INSTRUCTION, SAMPLE_RATE, build_breeze_prompt
from vllm_omni.utils.speaker_cache import SpeakerEmbeddingCache

logger = init_logger(__name__)


def _is_speaker_tag(voice: str) -> bool:
    """Whether ``voice`` is a checkpoint speaker tag, such as ``S0`` or ``[S0]``."""
    tag = voice.removeprefix("[").removesuffix("]")
    return voice in ("", "default") or (tag[:1] == "S" and tag[1:].isdecimal())


@register_tts_adapter
class BreezeTTS2Adapter(ARTTSAdapter):
    name = "breeze_tts_2"
    stage_keys = frozenset({"breeze_tts_2", "breeze_tts_2_codec"})
    model_archs = frozenset({"BreezeForConditionalGeneration"})
    detect_priority = 9
    supported_output_sample_rates = frozenset({24000})
    reports_length_truncation = True

    def __init__(self, ctx: SpeechServingContext) -> None:
        super().__init__(ctx)
        self.tokenizer: PreTrainedTokenizerBase | None = None
        self._build_async = make_async(self._build_prompt, executor=ctx.server._tts_executor)

    def _load_codec_frame_rate(self) -> float:
        # Breeze-TTS-2 uses 1,920 waveform samples per frame at 24 kHz.
        return 24000 / 1920

    async def warmup(self) -> None:
        """Prime text, depth and reference paths through the ordinary runner."""
        server = self.ctx.server
        logger.info("Warming Breeze text graphs, CFG branches, reference encoder and streaming codec")

        async def generate(text: str, request_id: str, **kwargs: Any) -> bytes:
            request = OpenAICreateSpeechRequest(
                input=text, model=server.model_name, response_format="wav", seed=42, max_new_tokens=64, **kwargs
            )
            audio, _ = await server._generate_audio_bytes(request, request_id=request_id)
            return audio

        reference_text = "Welcome to this demonstration of clear and natural speech synthesis."
        reference = await generate(reference_text, "breeze-warmup-single")
        await generate(
            "Hello.",
            "breeze-warmup-cfg",
            extra_params={"guidance_scale": 4.0, "temperature": 0.7, "top_k": 100, "top_p": 0.8},
        )
        await generate(
            "Hello again.",
            "breeze-warmup-reference",
            ref_audio="data:audio/wav;base64," + base64.b64encode(reference).decode("ascii"),
            ref_text=reference_text,
            extra_params={"guidance_scale": 4.0},
        )
        await asyncio.gather(
            generate(reference_text, "breeze-warmup-batch-a"),
            generate("Thank you for listening to this clear and natural voice demonstration.", "breeze-warmup-batch-b"),
        )
        logger.info("Breeze speech warmup complete")

    def validate(self, request: OpenAICreateSpeechRequest) -> str | None:
        if not request.input.strip():
            return "Input text cannot be empty"
        if request.speed is not None and request.speed != 1.0:
            return "Breeze does not support speed adjustment"
        if request.language is not None:
            return "Breeze infers the language from the input text; the language field is not supported"
        if request.ref_audio_2 is not None or request.speaker_embedding is not None:
            return "Breeze accepts one reference recording and its transcript"
        if error := self._bind_uploaded_voice(request):
            return error
        has_reference = request.ref_audio is not None
        if has_reference:
            reference = request.ref_audio
            if isinstance(reference, list):
                if len(reference) != 1:
                    return "Breeze supports exactly one reference recording"
                reference = reference[0]
            if not isinstance(reference, str) or not isinstance(request.ref_text, str) or not request.ref_text.strip():
                return "Breeze voice cloning requires one ref_audio URL and a non-empty ref_text transcript"
            error = self.ctx.server._validate_ref_audio_format(reference)
            if error:
                return error
        elif request.ref_text is not None:
            return "Breeze ref_text requires ref_audio"
        expected_task = "Base" if has_reference else "VoiceDesign"
        if request.task_type not in (None, "CustomVoice", expected_task):
            return f"Breeze requires task_type='{expected_task}' for this conditioning"
        if request.x_vector_only_mode:
            return "Breeze does not support x_vector_only_mode"
        extra = request.extra_params or {}
        supported = {"guidance_scale", "cfg_scale", "temperature", "top_k", "top_p", "repetition_penalty"}
        if unknown := set(extra) - supported:
            return f"Unsupported Breeze parameters: {sorted(unknown)}"
        for key, value in extra.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return f"Breeze {key} must be a finite number"
        if extra.get("guidance_scale", extra.get("cfg_scale", 1.0)) <= 0 or extra.get("repetition_penalty", 1.1) <= 0:
            return "Breeze guidance_scale and repetition_penalty must be positive"
        if extra.get("temperature", 0.9) < 0 or not 0 < extra.get("top_p", 1.0) <= 1:
            return "Breeze requires temperature >= 0 and 0 < top_p <= 1"
        top_k = extra.get("top_k", 50)
        if not isinstance(top_k, int) or top_k < -1:
            return "Breeze top_k must be -1, 0, or a positive integer"
        return None

    def _bind_uploaded_voice(self, request: OpenAICreateSpeechRequest) -> str | None:
        """Resolve ``voice`` and pin the upload it names, so a later re-upload cannot mix two recordings."""
        voice = request.voice or ""
        if request._registered_voice_reference is not None or _is_speaker_tag(voice):
            return None
        name = voice.lower()
        info = self.ctx.server.uploaded_speakers.get(name)
        if info is None:
            return (
                f"Unknown voice '{voice}'. Breeze has speaker tags (S0-S9) but no named voices. "
                f"Upload a voice first via POST /v1/audio/voices, or use ref_audio + ref_text."
            )
        if request.ref_audio is not None:
            return None
        if error := self.ctx.server._apply_uploaded_speaker(request):
            return error
        if not request.ref_text or not request.ref_text.strip():
            return f"Uploaded voice '{voice}' has no transcript; upload it with ref_text or send ref_text"
        request._registered_voice_reference = RegisteredVoiceReference(
            name=name,
            created_at=self.ctx.server._voice_created_at(name),
            file_path=info["file_path"],
            ref_text=info.get("ref_text"),
        )
        return None

    def _build_prompt(
        self,
        request: OpenAICreateSpeechRequest,
        sampling: SamplingParams,
        reference: tuple[np.ndarray, int] | None,
    ) -> TokensPrompt:
        if self.tokenizer is None:
            engine_client = self.ctx.engine_client
            if engine_client is None:
                raise RuntimeError("Breeze speech serving requires an engine client")
            model = engine_client.model_config.model
            self.tokenizer = AutoTokenizer.from_pretrained(model, config=engine_client.model_config.hf_config)
        extra = request.extra_params or {}
        uploaded = request._registered_voice_reference
        voice = request.voice or "default"
        return build_breeze_prompt(
            self.tokenizer,
            request.input,
            DEFAULT_INSTRUCTION if request.instructions is None else request.instructions,
            speaker=voice if voice != "default" and _is_speaker_tag(voice) else "S0",
            ref_audio=reference,
            ref_text=request.ref_text,
            voice_name=uploaded.name if uploaded is not None else None,
            voice_created_at=uploaded.created_at if uploaded is not None else 0,
            guidance_scale=float(extra.get("guidance_scale", extra.get("cfg_scale", 1.0))),
            temperature=float(extra.get("temperature", sampling.temperature)),
            top_k=max(int(extra.get("top_k", sampling.top_k)), 0),
            top_p=float(extra.get("top_p", sampling.top_p)),
            repetition_penalty=float(extra.get("repetition_penalty", sampling.repetition_penalty)),
        )

    @staticmethod
    def _recording_cache_key(uploaded: RegisteredVoiceReference) -> tuple[str, str, int]:
        return SpeakerEmbeddingCache.make_cache_key(uploaded.name, "breeze_tts_2_recording", uploaded.created_at)

    async def build(
        self,
        request: OpenAICreateSpeechRequest,
        sampling_params_list: list[SamplingParams],
        has_inline_ref_audio: bool,
    ) -> PreparedRequest:
        server = self.ctx.server
        uploaded = request._registered_voice_reference
        cached = None
        reference = None
        if uploaded is not None:
            cached = server._speaker_cache.get(self._recording_cache_key(uploaded))
        if cached is not None:
            reference = (cached["waveform"].numpy(), SAMPLE_RATE)
        elif request.ref_audio is not None:
            audio = request.ref_audio[0] if isinstance(request.ref_audio, list) else request.ref_audio
            waveform, sample_rate, _ = await server._resolve_ref_audio_array(audio)
            reference = (waveform, sample_rate)
        prompt = await self._build_async(request, sampling_params_list[0], reference)
        if uploaded is not None and cached is None:
            still_current = server._voice_created_at(uploaded.name) == uploaded.created_at
            if still_current:
                recording = prompt["additional_information"]["reference_waveform"]
                server._speaker_cache.put(self._recording_cache_key(uploaded), {"waveform": recording})
        return PreparedRequest(prompt=prompt, model_type=self.name)

    def apply_sampling_overrides(
        self,
        sampling_params_list: list[SamplingParams],
        request: OpenAICreateSpeechRequest,
        prompt: dict | None = None,
        request_id: str | None = None,
    ) -> list[SamplingParams]:
        params = apply_max_new_tokens(sampling_params_list, request)
        params = list(params)
        params[0] = params[0].clone()
        if params[0].top_k == 0:
            params[0].top_k = -1
        extra = request.extra_params or {}
        if "repetition_penalty" in extra:
            params[0].repetition_penalty = extra["repetition_penalty"]
        if prompt is not None:
            engine_client = self.ctx.engine_client
            if engine_client is None:
                raise RuntimeError("Breeze speech serving requires an engine client")
            model_config = engine_client.model_config
            available = model_config.max_model_len - len(prompt["prompt_token_ids"])
            if available <= 0:
                raise ValueError("Breeze conditioning fills the model context; shorten the text or reference audio")
            # Both CFG branches must stop after the same number of frames,
            # including when the conditioned prompt reaches the context limit.
            params[0].max_tokens = min(params[0].max_tokens, available)
        return params
