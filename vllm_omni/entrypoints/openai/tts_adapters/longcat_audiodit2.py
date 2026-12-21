# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Validate speech requests and prepare LongCat synthesis and cloning inputs."""

from typing import TYPE_CHECKING

import numpy as np

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import DiffusionTTSAdapter, PreparedRequest, speech_inputs
from vllm_omni.request_capabilities import ParameterConstraint

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest


@register_tts_adapter
class LongCatAudioDiT2Adapter(DiffusionTTSAdapter):
    """Serve text or a single reference waveform with its transcript."""

    name = "longcat_audiodit2"
    model_archs = frozenset({"LongCatAudioDiT"})
    supports_temperature = False
    supported_output_sample_rates = frozenset({24000})
    request_constraints = speech_inputs(
        "voice", "reference_audio", "reference_text", unsupported=("speaker_embedding",)
    ).model_copy(
        update={
            "parameters": {
                "voice": ParameterConstraint(
                    support="supported", type="string", enum=("", "default"), enum_normalization="strip_lower"
                )
            }
        }
    )

    def normalize(self, request: "OpenAICreateSpeechRequest") -> None:
        """Resolve the server's placeholder voice before validating the request."""
        request.voice = self.ctx.server._get_normalized_voice(request.voice)

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        """Reject unsupported controls before fetching any reference audio."""
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"
        if request.speaker_embedding is not None:
            return "LongCat does not support speaker_embedding. Use ref_audio and ref_text for voice cloning."
        for key in ("num_inference_steps", "guidance_scale"):
            if key in (request.extra_params or {}):
                return f"LongCat does not support extra_params.{key}"
        if (request.voice or "").strip().lower() not in ("", "default"):
            return "Use voice='default' or supply reference audio and its transcript"
        if bool(request.ref_audio) != bool((request.ref_text or "").strip()):
            return "Provide both ref_audio and ref_text for voice cloning"
        if request.ref_audio:
            return self.ctx.server._validate_ref_audio_format(request.ref_audio)
        return None

    async def build(
        self, request: "OpenAICreateSpeechRequest", sampling_params_list: list, has_inline_ref_audio: bool
    ) -> PreparedRequest:
        """Preserve the source rate so the worker can resample to the checkpoint rate."""
        prompt: dict[str, object] = {"input": request.input}
        if request.ref_audio:
            samples, sample_rate, _ = await self.ctx.server._resolve_ref_audio_array(request.ref_audio)
            prompt["ref_audio"] = (np.ascontiguousarray(samples, dtype=np.float32), sample_rate)
            prompt["ref_text"] = request.ref_text
        return PreparedRequest(prompt=prompt, tts_params={}, model_type=self.name)
