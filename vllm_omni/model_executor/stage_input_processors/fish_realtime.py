# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fish Audio Realtime1-Mini Stage Input Processors (Thinker -> Qwen3-TTS / Drama 3).

Strips ``<think>...</think>`` reasoning and guards ``<tool_call>`` blocks via
``FishRealtimeOutputRouter`` before constructing downstream TTS stage prompts.
"""

from __future__ import annotations

from typing import Any

from vllm_omni.inputs.data import OmniTokensPrompt
from vllm_omni.model_executor.models.fish_realtime.duplex.output_router import (
    FishRealtimeOutputRouter,
)


def _extract_spoken_text(source_output: Any) -> str:
    """Extract only speakable text from a Thinker output (stripping ``<think>`` & ``<tool_call>``)."""
    outputs = getattr(source_output, "outputs", None)
    raw = ""
    if outputs:
        raw = str(getattr(outputs[0], "text", "") or "")
    elif isinstance(source_output, dict):
        raw = str(source_output.get("text", "") or "")
    if not raw:
        return ""
    router = FishRealtimeOutputRouter(starts_in_think=raw.lstrip().startswith("<think>"))
    router.feed(raw, is_final=True)
    return router.spoken_full.strip()


def _source_additional_info(source_output: Any, prompt: Any) -> dict[str, Any]:
    if isinstance(prompt, dict):
        info = prompt.get("additional_information")
        if isinstance(info, dict):
            return info
    if isinstance(prompt, list):
        req_id = getattr(source_output, "request_id", None)
        for item in prompt:
            if isinstance(item, dict):
                if req_id is None or item.get("request_id") == req_id:
                    info = item.get("additional_information")
                    if isinstance(info, dict):
                        return info
    return {}


def thinker2qwen3tts(
    source_outputs: list[Any],
    prompt: Any = None,
    requires_multimodal_data: bool = False,
) -> list[OmniTokensPrompt]:
    """Convert Thinker spoken text output into Qwen3-TTS Talker prompts."""
    del requires_multimodal_data
    next_inputs: list[OmniTokensPrompt] = []
    for source_output in source_outputs:
        spoken = _extract_spoken_text(source_output)
        if not spoken:
            continue
        info = _source_additional_info(source_output, prompt)
        task_type = str(info.get("tts_task_type", "CustomVoice"))
        language = str(info.get("tts_language", "Auto"))
        instruct = str(info.get("tts_instruct", ""))
        tts_info: dict[str, Any] = {
            "task_type": [task_type],
            "language": [language],
            "instruct": [instruct],
            "text": [spoken],
            "max_new_tokens": [int(info.get("tts_max_new_tokens", 2048))],
        }
        if task_type == "Base":
            if info.get("tts_ref_audio") is not None:
                tts_info["ref_audio"] = [info["tts_ref_audio"]]
            if info.get("tts_ref_text") is not None:
                tts_info["ref_text"] = [info["tts_ref_text"]]
            tts_info["x_vector_only_mode"] = [bool(info.get("tts_x_vector_only_mode", False))]
        else:
            tts_info["speaker"] = [str(info.get("tts_speaker", "Vivian"))]
        next_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=[0] * max(32, len(spoken) + 16),
                additional_information=tts_info,
            )
        )
    return next_inputs


def thinker2drama3(
    source_outputs: list[Any],
    prompt: Any = None,
    requires_multimodal_data: bool = False,
) -> list[OmniTokensPrompt]:
    """Convert Thinker spoken clauses into Fish Drama 3 (``fish_omni``) prompts."""
    del requires_multimodal_data
    next_inputs: list[OmniTokensPrompt] = []
    for source_output in source_outputs:
        spoken = _extract_spoken_text(source_output)
        if not spoken:
            continue
        info = _source_additional_info(source_output, prompt)
        drama_info: dict[str, Any] = {"text": [spoken]}
        for key in ("voice_name", "ref_audio", "ref_text", "reference_id"):
            if key in info:
                drama_info[key] = [info[key]]
        next_inputs.append(
            OmniTokensPrompt(
                prompt=spoken,
                additional_information=drama_info,
            )
        )
    return next_inputs


__all__ = ["thinker2drama3", "thinker2qwen3tts"]
