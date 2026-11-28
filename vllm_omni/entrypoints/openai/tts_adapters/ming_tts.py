# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ming-TTS (dense) serving adapter."""

import json
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.inputs import tokens_input
from vllm.logger import init_logger

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import ARTTSAdapter, PreparedRequest, speech_inputs
from vllm_omni.model_executor.models.ming_flash_omni.prompt_utils import DEFAULT_PROMPT as MING_DEFAULT_PROMPT
from vllm_omni.model_executor.models.ming_tts.constants import KEY_SPEAKER_AUDIO_KEYS, PATCH_SIZE, SPEAKER_EMBEDDING_DIM

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

logger = init_logger(__name__)


def _ditar_patch_size(hf_config: Any) -> int:
    ditar_cfg = getattr(hf_config, "ditar_config", None)
    return int(ditar_cfg.get("patch_size", PATCH_SIZE)) if isinstance(ditar_cfg, dict) else PATCH_SIZE


def parse_ming_instruction_fields(server, request, *, include_voice=False, plain_text_passthrough=False):
    instruction_text = request.instructions.strip() if isinstance(request.instructions, str) else None
    instruction_dict: dict[str, Any] = {}
    voice_lower = request.voice.lower() if isinstance(request.voice, str) else None
    if include_voice and request.voice and not (voice_lower and voice_lower in server.uploaded_speakers):
        instruction_dict["IP"] = request.voice
    if instruction_text:
        try:
            parsed = json.loads(instruction_text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            instruction_dict.update(parsed)
        elif instruction_dict or not plain_text_passthrough:
            instruction_dict["风格"] = instruction_text
        else:
            return instruction_text
    return instruction_dict or None


@register_tts_adapter
class MingTTSAdapter(ARTTSAdapter):
    request_constraints = speech_inputs(
        "reference_audio", "reference_text", "voice", "instructions", "speaker_embedding"
    )

    def _coerce_ming_prompt_waveform(self, wav_samples, sample_rate):
        from torchaudio.functional import resample as resample_audio

        from vllm_omni.model_executor.models.ming_tts.config_ming_tts import SAMPLE_RATE

        waveform = torch.as_tensor(wav_samples, dtype=torch.float32).reshape(1, -1)
        if int(sample_rate) != SAMPLE_RATE:
            waveform = resample_audio(waveform, int(sample_rate), SAMPLE_RATE)
        return waveform

    def _build_ming_reference_waveforms(
        self,
        ref_audio_data: tuple[list[float], int] | list[tuple[list[float], int]] | None,
    ) -> tuple[list[torch.Tensor], list[int]]:
        if ref_audio_data is None:
            return [], []
        items = ref_audio_data if isinstance(ref_audio_data, list) else [ref_audio_data]
        waveforms = [torch.as_tensor(samples, dtype=torch.float32).reshape(1, -1) for samples, _ in items]
        sample_rates = [int(sample_rate) for _, sample_rate in items]
        if any(sample_rate <= 0 for sample_rate in sample_rates):
            raise ValueError(f"Ming reference audio sample rates must be positive, got {sample_rates}")
        return waveforms, sample_rates

    def _parse_ming_instruction(self, request: "OpenAICreateSpeechRequest") -> Any:
        """Build a Ming instruction payload from OpenAI speech fields."""
        return parse_ming_instruction_fields(
            self.ctx.server,
            request,
            include_voice=True,
            plain_text_passthrough=True,
        )

    def _build_ming_dense_prompt(
        self,
        request: "OpenAICreateSpeechRequest",
        *,
        ref_audio_data: tuple[list[float], int] | list[tuple[list[float], int]] | None = None,
        voice_name: str | None = None,
        voice_created_at: int = 0,
    ) -> dict[str, Any]:
        """Build a Ming dense prompt directly from the OpenAI speech request."""
        from transformers import AutoTokenizer

        from vllm_omni.model_executor.models.ming_tts.config_ming_tts import (
            KEY_MAX_DECODE_STEPS,
            KEY_SPEAKER_SAMPLE_RATES,
            KEY_SPEAKER_WAVEFORM,
            KEY_SPEAKER_WAVEFORM_LENGTHS,
        )
        from vllm_omni.model_executor.models.ming_tts.prompt_assembly import build_ming_dense_prompt

        if self.ctx.server._tts_tokenizer is None:
            assert self.ctx.engine_client is not None
            model_name = self.ctx.engine_client.model_config.model
            trust_remote_code = bool(getattr(self.ctx.engine_client.model_config, "trust_remote_code", False))
            self.ctx.server._tts_tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=trust_remote_code
            )

        # Speaker-only mode also overrides transcripts restored from uploaded voices.
        ref_text = None if request.x_vector_only_mode else request.ref_text
        reference_waveforms, reference_sample_rates = self._build_ming_reference_waveforms(ref_audio_data)
        reference_waveform = torch.cat(reference_waveforms, dim=-1) if reference_waveforms else None
        prompt_waveforms = (
            [
                self._coerce_ming_prompt_waveform(waveform, sample_rate)
                for waveform, sample_rate in zip(reference_waveforms, reference_sample_rates, strict=True)
            ]
            if ref_text is not None
            else []
        )
        prompt_waveform = torch.cat(prompt_waveforms, dim=-1) if prompt_waveforms else None
        speaker_embedding = request.speaker_embedding
        pending_speaker_extraction = speaker_embedding is None and reference_waveform is not None
        use_zero_spk_emb = not pending_speaker_extraction and prompt_waveform is None and speaker_embedding is None

        runtime_controls = {}
        if request.max_new_tokens is not None:
            runtime_controls[KEY_MAX_DECODE_STEPS] = request.max_new_tokens

        model_config = getattr(self.ctx.engine_client, "model_config", None)
        patch_size = _ditar_patch_size(getattr(model_config, "hf_config", None))
        prompt_dict = build_ming_dense_prompt(
            self.ctx.server._tts_tokenizer,
            # bgm / music-prompt mode not supported online;
            # requires prompt_mode API extension (deferred).
            patch_size=patch_size,
            prompt=MING_DEFAULT_PROMPT,
            text=request.input,
            runtime_controls=runtime_controls or None,
            instruction=self._parse_ming_instruction(request),
            prompt_text=ref_text,
            prompt_waveform=prompt_waveform,
            speaker_embedding=speaker_embedding,
            speaker_count=len(reference_waveforms) if pending_speaker_extraction else None,
            use_zero_spk_emb=use_zero_spk_emb and patch_size != 1,
        )
        additional_information = prompt_dict["additional_information"]
        if pending_speaker_extraction:
            additional_information[KEY_SPEAKER_WAVEFORM] = reference_waveform
            additional_information[KEY_SPEAKER_WAVEFORM_LENGTHS] = torch.tensor(
                [int(waveform.shape[-1]) for waveform in reference_waveforms],
                dtype=torch.int32,
            )
            additional_information[KEY_SPEAKER_SAMPLE_RATES] = torch.tensor(
                reference_sample_rates,
                dtype=torch.int32,
            )
            if voice_name:
                additional_information["voice_name"] = voice_name
                additional_information["voice_created_at"] = int(voice_created_at)
        prompt = tokens_input(prompt_token_ids=prompt_dict["prompt_token_ids"])
        prompt["prompt"] = prompt_dict["prompt"]
        prompt["text"] = prompt_dict["text"]
        prompt["additional_information"] = prompt_dict["additional_information"]
        return prompt

    # Ming dense has no dedicated model_stage value, so both stage discovery and
    # model-type detection go through the architecture. ``ming_flash_omni_tts``
    # is the model that owns the ``ming_tts`` *stage key*, and is matched first.
    name = "ming_tts"
    # Stage-0 ignores sampling_metadata; the latent sampler reads its own
    # temperature from additional_information.
    supports_temperature = False
    model_archs = frozenset({"MingTTSForConditionalGeneration"})
    arch_identifies_entry_stage = True
    # Ming dense deploys its AR stage as the generic ``model_stage="llm"``, so
    # this is an architecture *fallback*: it must run after every adapter that
    # owns a real stage key, or it would claim stages those adapters own.
    detect_priority = 200

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        """Validate Ming TTS request parameters. Returns error message or None."""
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"

        if isinstance(request.ref_audio, list):
            return self._validate_ming_tts_podcast_request(request)
        return self._validate_ming_tts_single_speaker_request(request)

    async def build(
        self, request: "OpenAICreateSpeechRequest", sampling_params_list: list, has_inline_ref_audio: bool
    ) -> PreparedRequest:
        server = self.ctx.server
        ref_audio_source = request.ref_audio
        uploaded_audio_voice = None
        uploaded_audio_created_at = 0
        voice_lower = request.voice.lower() if isinstance(request.voice, str) else None
        if ref_audio_source is None and voice_lower in server.uploaded_speakers:
            speaker_info = server.uploaded_speakers[voice_lower]
            if speaker_info.get("embedding_source") == "direct":
                if request.speaker_embedding is None:
                    request.speaker_embedding = server._get_uploaded_speaker_embedding(request.voice)
                if request.speaker_embedding is None:
                    raise ValueError(f"Speaker embedding for uploaded voice '{request.voice}' is missing")
            else:
                ref_audio_source = server._get_uploaded_audio_data(request.voice)
                if not ref_audio_source:
                    raise ValueError(f"Audio file for uploaded voice '{request.voice}' is missing")
                if request.ref_text is None:
                    request.ref_text = speaker_info.get("ref_text")
                uploaded_audio_voice = voice_lower
                uploaded_audio_created_at = server._voice_created_at(voice_lower)
        ref_audio_data = None
        speaker_audio_key = None
        if isinstance(ref_audio_source, list):
            ref_audio_data = await server._resolve_ref_audio_many(ref_audio_source)
        elif ref_audio_source is not None and isinstance(ref_audio_source, str):
            wav_list, sr, resolved_key = await server._resolve_ref_audio(ref_audio_source)
            ref_audio_data = (wav_list, sr)
            if uploaded_audio_voice is None and request.speaker_embedding is None:
                speaker_audio_key = server._get_resolved_ref_audio_artifact_key(resolved_key)
        prompt = self._build_ming_dense_prompt(
            request,
            ref_audio_data=ref_audio_data,
            voice_name=uploaded_audio_voice,
            voice_created_at=uploaded_audio_created_at,
        )
        tts_params = prompt.get("additional_information", {})
        if speaker_audio_key is not None and speaker_audio_key.strip():
            tts_params[KEY_SPEAKER_AUDIO_KEYS] = [speaker_audio_key]
        return PreparedRequest(prompt=prompt, tts_params=tts_params, model_type="ming_tts")

    def apply_sampling_overrides(
        self,
        sampling_params_list: list,
        request: "OpenAICreateSpeechRequest",
        prompt: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> list:
        import copy

        server = self.ctx.server

        from vllm_omni.model_executor.models.ming_tts.config_ming_tts import (
            MOE_TEXT_EOS_TOKEN_ID,
            TEXT_EOS_TOKEN_ID,
        )

        hf_config = server.engine_client.model_config.hf_config
        if prompt is not None and request.seed is not None and _ditar_patch_size(hf_config) == 1:
            prompt["additional_information"]["tts_local_seed"] = int(request.seed)
        is_moe = getattr(hf_config, "model_type", "") == "bailingmm"
        stop_token_id = MOE_TEXT_EOS_TOKEN_ID if is_moe else TEXT_EOS_TOKEN_ID

        sampling_params_list = copy.deepcopy(sampling_params_list)
        sampling_params_list[0].stop_token_ids = [int(stop_token_id)]
        if request.max_new_tokens is not None:
            # Ming emits TEXT_EOS after the latent decode budget is exhausted, so
            # Stage-0 needs one extra token beyond ming_max_decode_steps.
            sampling_params_list[0].max_tokens = int(request.max_new_tokens) + 1
        return sampling_params_list

    def _validate_ming_tts_single_speaker_request(self, request: "OpenAICreateSpeechRequest") -> str | None:
        server = self.ctx.server
        if request.ref_audio is not None:
            fmt_err = server._validate_ref_audio_format(request.ref_audio)
            if fmt_err:
                return fmt_err

        if request.speaker_embedding is not None:
            if not request.speaker_embedding:
                return "'speaker_embedding' must be a non-empty list of floats"
            emb_len = len(request.speaker_embedding)
            if emb_len != SPEAKER_EMBEDDING_DIM:
                logger.warning(
                    "speaker_embedding has %d dimensions; Ming dense expects %d. "
                    "Wrong dimensions will likely fail or degrade output.",
                    emb_len,
                    SPEAKER_EMBEDDING_DIM,
                )

        voice_lower = request.voice.lower() if isinstance(request.voice, str) else None
        uploaded_voice = bool(voice_lower and voice_lower in server.uploaded_speakers)
        clone_source_present = request.ref_audio is not None or request.speaker_embedding is not None or uploaded_voice

        if request.task_type == "Base" and not clone_source_present:
            return "Base task requires 'ref_audio', 'speaker_embedding', or an uploaded voice sample"

        if request.ref_audio is not None and request.ref_text is not None and not request.ref_text.strip():
            return "'ref_text' must be non-empty when provided with 'ref_audio'"

        if request.ref_text is not None and request.ref_audio is None and not uploaded_voice:
            return "'ref_text' requires 'ref_audio' or an uploaded voice sample"

        if request.instructions and len(request.instructions) > server._max_instructions_length:
            return f"Instructions too long (max {server._max_instructions_length} characters)"

        return self._validate_max_new_tokens(request)

    def _validate_ming_tts_podcast_request(self, request: "OpenAICreateSpeechRequest") -> str | None:
        assert isinstance(request.ref_audio, list)
        server = self.ctx.server
        if len(request.ref_audio) < 2:
            return "Podcast-style Ming requests require at least two 'ref_audio' clips"

        for ref_audio in request.ref_audio:
            fmt_err = server._validate_ref_audio_format(ref_audio)
            if fmt_err:
                return fmt_err

        if not request.ref_text or not request.ref_text.strip():
            return "Podcast-style Ming requests require non-empty 'ref_text'"

        if request.speaker_embedding is not None:
            embeddings = request.speaker_embedding
            embedding_count = len(embeddings) if embeddings and isinstance(embeddings[0], list) else 1
            if embedding_count != len(request.ref_audio):
                return (
                    "Podcast-style Ming requests require one speaker embedding per ref_audio clip; "
                    f"got {embedding_count} embeddings for {len(request.ref_audio)} clips"
                )
            if embeddings and isinstance(embeddings[0], list):
                for item in cast(list[list[float]], embeddings):
                    if len(item) != SPEAKER_EMBEDDING_DIM:
                        return (
                            f"Podcast-style Ming speaker embeddings must each have {SPEAKER_EMBEDDING_DIM} dimensions"
                        )

        if request.instructions and len(request.instructions) > server._max_instructions_length:
            return f"Instructions too long (max {server._max_instructions_length} characters)"

        return self._validate_max_new_tokens(request)

    def validate_tts_embedding_dim(self, emb_dim: int) -> str | None:
        if emb_dim != SPEAKER_EMBEDDING_DIM:
            return f"Ming speaker embedding must have {SPEAKER_EMBEDDING_DIM} dims, got {emb_dim}"
        return None

    def _load_ming_tts_codec_frame_rate(self) -> float | None:
        server = self.ctx.server
        try:
            from vllm_omni.model_executor.models.ming_tts.config_ming_tts import MingTTSConfig

            hf_config = server.engine_client.model_config.hf_config
            ming_cfg = MingTTSConfig.from_hf_config(hf_config)
            patch_size = int(ming_cfg.patch_size)
            audio_frame_hop = int(ming_cfg.audio_frame_hop)
            sample_rate = int(ming_cfg.sample_rate)
            if patch_size <= 0 or audio_frame_hop <= 0 or sample_rate <= 0:
                raise ValueError(
                    "Ming config has invalid tokenizer timing values: "
                    f"patch_size={patch_size}, audio_frame_hop={audio_frame_hop}, sample_rate={sample_rate}"
                )
            rate = float(sample_rate) / float(audio_frame_hop * patch_size)
            logger.info(
                "Derived Ming codec frame rate: %.1f Hz (sample_rate=%s, audio_frame_hop=%s, patch_size=%s)",
                rate,
                sample_rate,
                audio_frame_hop,
                patch_size,
            )
            return rate
        except Exception as e:
            logger.warning(f"Failed to derive Ming codec frame rate from hf_config: {e}")
        return None

    def _load_supported_speakers(self) -> list[str]:
        return []

    def _load_codec_frame_rate(self) -> float | None:
        codec_frame_rate = self._load_ming_tts_codec_frame_rate()
        if codec_frame_rate is None:
            codec_frame_rate = super()._load_codec_frame_rate()
        return codec_frame_rate
