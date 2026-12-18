# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reverb-TTS adapter: OmniVoice's diffusion speech path, with preset voices and seven languages."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.logger import init_logger

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import (
    PreparedRequest,
    resolve_stage_model_path,
    resolve_stage_model_revision,
)
from vllm_omni.entrypoints.openai.tts_adapters.omnivoice import OmniVoiceAdapter
from vllm_omni.model_executor.models.omnivoice.reverb_utils import (
    LANGUAGES,
    NO_INSTRUCTIONS,
    VERBALIS_MISSING,
    VOICE_OR_REFERENCE,
    language_code,
    preset_voices,
    release_snapshot,
    verbalis_available,
)

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

logger = init_logger(__name__)


@register_tts_adapter
class ReverbAdapter(OmniVoiceAdapter):
    """Speech requests for ``ReverbPipeline``.

    ``voice`` names one of the checkpoint's preset voices, or an uploaded
    voice; ``ref_audio`` (with an optional ``ref_text``) clones a recording.
    ``language`` takes a code or a name (``en`` or ``English``) and defaults to
    the preset's.
    """

    model_archs = frozenset({"ReverbPipeline"})
    name = "reverb_tts"

    def _load_supported_speakers(self) -> list[str]:
        """The preset voices: the served release's voices/*.json files, or none when the hub is unreachable."""
        engine = self.ctx.diffusion_engine if self.ctx.diffusion_engine is not None else self.ctx.engine_client
        model = resolve_stage_model_path(engine)
        if model is None:
            return []
        try:
            return preset_voices(release_snapshot(model, resolve_stage_model_revision(engine), ["voices/*.json"]))
        except OSError as exc:
            logger.warning("Could not list Reverb-TTS preset voices for %s: %s", model, exc)
            return []

    def _load_supported_languages(self) -> frozenset[str]:
        """Reverb's languages, by code or by name."""
        return frozenset(LANGUAGES) | frozenset(LANGUAGES.values())

    def validate(self, request: OpenAICreateSpeechRequest) -> str | None:
        """Reject what Reverb cannot serve; a voice that is not an uploaded one names a preset."""
        if request.instructions:
            return NO_INSTRUCTIONS
        if request.language is not None:
            try:
                language_code(request.language)
            except ValueError as exc:
                return str(exc)
        if request.voice and request.ref_audio is not None and request.voice not in self.ctx.server.uploaded_speakers:
            return VOICE_OR_REFERENCE
        if (request.extra_params or {}).get("prepare_text", True) is not False and not verbalis_available():
            return VERBALIS_MISSING
        return super().validate(request)

    async def build(
        self, request: OpenAICreateSpeechRequest, sampling_params_list: list, has_inline_ref_audio: bool
    ) -> PreparedRequest:
        """Build OmniVoice's request; a voice still without ref_audio here is a preset, not an uploaded voice."""
        prepared = await super().build(request, sampling_params_list, has_inline_ref_audio)
        if request.voice and request.ref_audio is None:
            prepared.prompt["voice"] = request.voice
        prepared.model_type = self.name
        return prepared
