# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MingFlashOmniTTS serving adapter."""

from typing import TYPE_CHECKING, Any

from vllm.inputs import tokens_input
from vllm.logger import init_logger

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import ARTTSAdapter, PreparedRequest, speech_inputs
from vllm_omni.entrypoints.openai.tts_adapters.ming_tts import parse_ming_instruction_fields

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

logger = init_logger(__name__)


@register_tts_adapter
class MingFlashOmniTTSAdapter(ARTTSAdapter):
    # Ming-flash-omni drives speaker selection via the caption JSON
    # (audio_sequence[0]["说话人"]) rather than a spk_id table, so there
    # is no static speaker list to surface here.
    request_constraints = speech_inputs(
        "voice", "instructions", "speaker_embedding", unsupported=("reference_audio", "reference_text")
    )

    stage_keys = frozenset({"ming_tts"})
    name = "ming_flash_omni_tts"
    # The talker's sample() is a no-op; its temperature comes from
    # additional_information, not SamplingParams.
    supports_temperature = False

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        """Validate Ming-flash-omni standalone-talker request parameters."""
        server = self.ctx.server
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"
        if request.instructions is not None:
            if not isinstance(request.instructions, str):
                return "instructions must be a string"
            if len(request.instructions) > server._max_instructions_length:
                return f"instructions exceeds max length {server._max_instructions_length}"

        if request.task_type is not None:
            return "'task_type' is not supported for Ming-flash-omni TTS"
        if request.language is not None:
            return "'language' is not supported for Ming-flash-omni TTS (language is inferred from input text)"
        if request.x_vector_only_mode is not None:
            return "'x_vector_only_mode' is not supported for Ming-flash-omni TTS"
        if request.initial_codec_chunk_frames is not None:
            return "'initial_codec_chunk_frames' is not supported for Ming-flash-omni TTS"

        # Per-request voice cloning from raw audio is not yet wired up: Ming
        # extracts spk_emb / prompt_wav_lat / prompt_wav_emb model-side via
        # register_prompt_wav() at engine init. For ad-hoc cloning, callers
        # should pre-compute speaker_embedding and pass it directly.
        if request.ref_audio is not None:
            return (
                "'ref_audio' is not yet supported for Ming-flash-omni TTS; "
                "use a preset 'voice' or 'speaker_embedding' instead"
            )
        if request.ref_text is not None:
            return "'ref_text' is not yet supported for Ming-flash-omni TTS"

        if request.max_new_tokens is not None and request.max_new_tokens <= 0:
            return "'max_new_tokens' must be a positive integer"
        return None

    async def build(
        self, request: "OpenAICreateSpeechRequest", sampling_params_list: list, has_inline_ref_audio: bool
    ) -> PreparedRequest:
        """Build the standalone Ming Flash TTS prompt."""
        from vllm_omni.model_executor.models.ming_flash_omni.prompt_utils import (
            DEFAULT_PROMPT,
            create_instruction,
        )

        server = self.ctx.server
        # ``instructions`` accepts either plain style text or a JSON object.
        # Unknown caption keys are filtered by ``create_instruction``.
        caption_fields = parse_ming_instruction_fields(server, request) or {}
        has_spk_emb = request.speaker_embedding is not None
        # Standalone TTS uses the Ming ``instruct`` task. ``voice_name`` lets
        # the talker resolve registered presets such as DB30.
        info: dict[str, Any] = {
            "ming_task": "instruct",
            "prompt": DEFAULT_PROMPT,
            "text": request.input,
            "instruction": create_instruction(caption_fields),
            "voice_name": request.voice or None,
            "use_zero_spk_emb": not has_spk_emb,
            "max_decode_steps": request.max_new_tokens or self.max_new_tokens_max,
            "cfg": 2.0,
            "sigma": 0.25,
            "temperature": 0.0,
        }
        if request.speaker_embedding is not None:
            # Keep embeddings as plain floats for EngineCore serialization.
            info["spk_emb"] = list(request.speaker_embedding)
        prompt = tokens_input(prompt_token_ids=[0])
        prompt["additional_information"] = info
        return PreparedRequest(prompt=prompt, tts_params={}, model_type="ming_flash_omni_tts")

    def _load_supported_speakers(self) -> list[str]:
        # Speaker selection is driven by caption JSON rather than a static table.
        return []
