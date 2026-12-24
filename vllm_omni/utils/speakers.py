# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Speaker-name helpers shared by serving and model-side voice selection."""

from __future__ import annotations

from typing import Any

_OUTER_SPEAKERS: dict[int, tuple[Any, set[str]]] = {}


def get_supported_speakers_from_hf_config(hf_config: Any) -> set[str]:
    """Extract supported speaker names from a model hf_config."""
    config = (
        hf_config.get("talker_config") if isinstance(hf_config, dict) else getattr(hf_config, "talker_config", None)
    )
    if config is None:
        return set()

    for spk_attr in ("speaker_id", "spk_id"):
        speakers_dict = config.get(spk_attr) if isinstance(config, dict) else getattr(config, spk_attr, None)
        if speakers_dict and isinstance(speakers_dict, dict):
            return {speaker.lower() for speaker in speakers_dict}
    return set()


def get_supported_speakers(model_config: Any) -> set[str]:
    """Supported speakers for a served model config.

    vLLM unwraps omni checkpoints (Qwen2.5-Omni, Qwen3-Omni) to the bare
    thinker config, which has no ``talker_config``. Read the checkpoint's
    outer config in that case so speaker validation still applies.
    """
    speakers = get_supported_speakers_from_hf_config(model_config.hf_config)
    if speakers or getattr(model_config.hf_config, "talker_config", None) is not None:
        return speakers
    # Keep the config referenced so its id is not reused by another config.
    cached = _OUTER_SPEAKERS.get(id(model_config))
    if cached is None or cached[0] is not model_config:
        from vllm_omni.config.model import load_outer_hf_config

        cached = (model_config, get_supported_speakers_from_hf_config(load_outer_hf_config(model_config)))
        _OUTER_SPEAKERS[id(model_config)] = cached
    return cached[1]


def validate_requested_speaker(speaker: str | None, supported_speakers: set[str]) -> str | None:
    """Normalize and validate an optional speaker value.

    Returns the normalized speaker string when provided, otherwise ``None``.
    Raises ``ValueError`` when the speaker is not in the supported list.
    """
    if not isinstance(speaker, str) or not speaker.strip():
        return None

    normalized = speaker.lower().strip()
    if supported_speakers and normalized not in supported_speakers:
        raise ValueError(f"Invalid speaker '{speaker}'. Supported: {', '.join(sorted(supported_speakers))}")
    return normalized


def chat_speaker(request: Any, supported_speakers: set[str], *, model_type: str | None = None) -> str | None:
    """Use OpenAI audio.voice for named speakers, preserving explicit Omni overrides."""
    speaker = getattr(request, "voice", None) or getattr(request, "speaker", None)
    if not speaker and supported_speakers and model_type == "sherry_omni":
        audio = getattr(request, "audio", None)
        speaker = audio.get("voice") if isinstance(audio, dict) else getattr(audio, "voice", None)
    return validate_requested_speaker(speaker, supported_speakers)


def set_prompt_speaker(engine_prompt: dict[str, Any], speaker: str) -> None:
    """Record a resolved speaker on the prompt's ``additional_information``."""
    additional_information = engine_prompt.get("additional_information")
    if not isinstance(additional_information, dict):
        additional_information = {}
        engine_prompt["additional_information"] = additional_information
    additional_information["speaker"] = [speaker]
