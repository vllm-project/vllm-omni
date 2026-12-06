# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Voxtral TTS serving adapter."""

from typing import TYPE_CHECKING, Any

from vllm.utils.async_utils import make_async

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import ARTTSAdapter, PreparedRequest, apply_max_new_tokens
from vllm_omni.entrypoints.openai.tts_adapters.capabilities import load_supported_speakers
from vllm_omni.request_capabilities import RequestConstraints, RequestSupport

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest


@register_tts_adapter
class VoxtralTTSAdapter(ARTTSAdapter):
    stage_keys = frozenset({"audio_generation"})
    name = "voxtral_tts"
    # Stage-0 logits are fixed (audio-token / EOS); acoustic frames come from
    # the flow-matching transformer, so SamplingParams.temperature has no effect.
    supports_temperature = False
    reports_length_truncation = True

    def get_request_constraints(self) -> RequestConstraints:
        from vllm_omni.request_capabilities import InputConstraint

        request = super().get_request_constraints()
        # The encoder observation is cached by build(). Discovery must never
        # issue the collective_rpc used by that inference path.
        support: RequestSupport = (
            "unknown" if self._encoder_loaded is None else "supported" if self._encoder_loaded else "unsupported"
        )
        return request.model_copy(
            update={
                "inputs": {
                    **request.inputs,
                    "voice": InputConstraint(support="supported", min_count=0, max_count=1),
                    "reference_audio": InputConstraint(
                        support=support, min_count=0, max_count=0 if support == "unsupported" else 1
                    ),
                },
                "required_any_of": (("voice", "reference_audio"),),
            }
        )

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self._build_prompt_async = make_async(self._build_prompt, executor=getattr(ctx.server, "_tts_executor", None))
        self._encoder_loaded: bool | None = None

    def _build_prompt(self, request: "OpenAICreateSpeechRequest") -> dict[str, Any]:
        """Build a Voxtral prompt for either a preset voice or inline reference audio."""
        from mistral_common.protocol.speech.request import SpeechRequest
        from vllm.inputs import tokens_input

        ref_audio = request.ref_audio
        if not request.voice and not ref_audio:
            raise ValueError("Voxtral requires either a voice name or ref_audio.")

        if ref_audio is not None and not self._encoder_loaded:
            validation_error = (
                "Voice cloning with 'ref_audio' requires the full Voxtral checkpoint "
                "with encoder weights. The open-source variant only supports "
                "preset voices via the 'voice' parameter."
            )
            raise ValueError(validation_error)

        server = self.ctx.server
        if server._tts_tokenizer is None:
            from vllm.tokenizers import cached_tokenizer_from_config

            assert self.ctx.engine_client is not None
            server._tts_tokenizer = cached_tokenizer_from_config(self.ctx.engine_client.model_config).instruct

        if isinstance(ref_audio, str) and ref_audio.startswith("data:"):
            _, _, ref_audio = ref_audio.partition(",")

        if request.voice is not None:
            tokenized = server._tts_tokenizer.encode_speech_request(
                SpeechRequest(input=request.input, voice=request.voice)
            )
            prompt = tokens_input(prompt_token_ids=tokenized.tokens)
            prompt["additional_information"] = {"voice": [request.voice]}
            return prompt

        tokenized = server._tts_tokenizer.encode_speech_request(SpeechRequest(input=request.input, ref_audio=ref_audio))
        audio = tokenized.audios[0]
        return {
            "prompt_token_ids": tokenized.tokens,
            "multi_modal_data": {"audio": [(audio.audio_array, audio.sampling_rate)]},
        }

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        """Validate Voxtral TTS request parameters. Returns error message or None."""
        server = self.ctx.server
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"

        # Voxtral TTS requires either a preset voice or ref_audio for voice cloning.
        if request.voice is None and request.ref_audio is None:
            return "Either 'voice' (preset speaker) or 'ref_audio' (voice cloning) must be provided"

        if request.ref_audio is not None:
            fmt_err = server._validate_ref_audio_format(request.ref_audio)
            if fmt_err:
                return fmt_err

        if request.voice is not None:
            request.voice = request.voice.lower()
            available_speakers = set(self.capabilities.supported_speakers)
            available_speakers.update(self.capabilities.precomputed_speakers)
            if available_speakers and request.voice not in available_speakers:
                return f"Invalid speaker '{request.voice}'. Supported: {', '.join(sorted(available_speakers))}"

        return self._validate_max_new_tokens(request)

    async def build(
        self, request: "OpenAICreateSpeechRequest", sampling_params_list: list, has_inline_ref_audio: bool
    ) -> PreparedRequest:
        # Cache encoder_loaded property to avoid RPC call on every request with ref_audio
        if self._encoder_loaded is None:
            result = await self.ctx.server.engine_client.collective_rpc("encoder_loaded")
            self._encoder_loaded = any(
                bool(x) for r in result if not isinstance(r, dict) for x in (r if isinstance(r, list) else [r])
            )

        prompt = await self._build_prompt_async(request)
        return PreparedRequest(prompt=prompt, tts_params={}, model_type="voxtral_tts")

    def _load_supported_speakers(self) -> list[str]:
        assert self.ctx.engine_client is not None
        config = self.ctx.engine_client.model_config.hf_config.audio_config
        return load_supported_speakers(self.ctx.engine_client, config)

    def apply_sampling_overrides(
        self,
        sampling_params_list: list,
        request: "OpenAICreateSpeechRequest",
        prompt: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> list:
        return apply_max_new_tokens(sampling_params_list, request)
