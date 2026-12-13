# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fish Audio Realtime1-Mini Stage Input Processors (Thinker -> Qwen3-TTS / Drama 3).

Strips ``<think>...</think>`` reasoning and guards ``<tool_call>`` blocks via
``FishRealtimeOutputRouter`` before constructing downstream TTS stage prompts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from vllm_omni.inputs.data import OmniTextPrompt, OmniTokensPrompt
from vllm_omni.model_executor.models.fish_realtime.duplex.output_router import (
    FishRealtimeOutputRouter,
)

_default_qwen3_tts_model_path: str | None = None
_qwen3_tts_prompt_len_cache: dict[str, tuple[Any, Mapping[str, int] | None, Mapping[str, object] | None]] = {}


def set_default_qwen3_tts_model_path(model_path: str | None) -> None:
    """Register the active Qwen3-TTS stage model path from pipeline configuration."""
    global _default_qwen3_tts_model_path
    _default_qwen3_tts_model_path = model_path.strip() if isinstance(model_path, str) and model_path.strip() else None


def _resolve_qwen3_tts_model_path(info: Mapping[str, Any]) -> str | None:
    for key in ("tts_tokenizer", "tts_model", "qwen3_tts_model"):
        raw = info.get(key)
        if isinstance(raw, list) and raw:
            raw = raw[0]
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return _default_qwen3_tts_model_path


def _load_qwen3_tts_prompt_len_tools(
    info: Mapping[str, Any],
) -> tuple[Any, Mapping[str, int] | None, Mapping[str, object] | None]:
    """Load real Qwen3-TTS tokenizer + talker config maps (cached by model path)."""
    tokenizer = info.get("_tts_tokenizer")
    if tokenizer is not None:
        talker_cfg = info.get("_tts_talker_config")
        codec_language_id = getattr(talker_cfg, "codec_language_id", None)
        spk_is_dialect = getattr(talker_cfg, "spk_is_dialect", None)
        return (
            tokenizer,
            codec_language_id if isinstance(codec_language_id, Mapping) else None,
            spk_is_dialect if isinstance(spk_is_dialect, Mapping) else None,
        )

    path = _resolve_qwen3_tts_model_path(info)
    if not path:
        raise RuntimeError(
            "thinker2qwen3tts requires a real Qwen3-TTS tokenizer/config to compute exact "
            "Talker prompt_token_ids length (pass '_tts_tokenizer' or 'tts_model' in "
            "additional_information, or configure the qwen3_tts stage model path)."
        )

    cached = _qwen3_tts_prompt_len_cache.get(path)
    if cached is not None:
        return cached

    from transformers import AutoConfig, AutoTokenizer

    loaded_tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, padding_side="left")
    codec_language_id_map: Mapping[str, int] | None = None
    spk_is_dialect_map: Mapping[str, object] | None = None
    cfg_path = Path(path) / "config.json"
    if cfg_path.is_file():
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        talker = raw_cfg.get("talker_config") if isinstance(raw_cfg.get("talker_config"), dict) else raw_cfg
        if isinstance(talker, dict):
            if isinstance(talker.get("codec_language_id"), Mapping):
                codec_language_id_map = talker["codec_language_id"]
            if isinstance(talker.get("spk_is_dialect"), Mapping):
                spk_is_dialect_map = talker["spk_is_dialect"]
    else:
        hf_config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        talker_cfg = getattr(hf_config, "talker_config", None) or hf_config
        raw_lang = getattr(talker_cfg, "codec_language_id", None)
        raw_dial = getattr(talker_cfg, "spk_is_dialect", None)
        if isinstance(raw_lang, Mapping):
            codec_language_id_map = raw_lang
        if isinstance(raw_dial, Mapping):
            spk_is_dialect_map = raw_dial

    tools = (loaded_tok, codec_language_id_map, spk_is_dialect_map)
    _qwen3_tts_prompt_len_cache[path] = tools
    return tools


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
        prompt_len = _estimate_qwen3_tts_prompt_len(tts_info, task_type=task_type, info=info)
        next_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=[0] * prompt_len,
                additional_information=tts_info,
            )
        )
    return next_inputs


def _estimate_qwen3_tts_prompt_len(
    tts_info: dict[str, Any],
    *,
    task_type: str,
    info: dict[str, Any],
) -> int:
    """Compute exact Qwen3-TTS Talker placeholder length using the real tokenizer & config."""
    from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
        Qwen3TTSPromptEmbedsBuilder,
    )

    tokenizer, codec_language_id, spk_is_dialect = _load_qwen3_tts_prompt_len_tools(info)
    return int(
        Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information(
            additional_information=tts_info,
            task_type=task_type,
            tokenize_prompt=lambda t: tokenizer(t, padding=False)["input_ids"],
            codec_language_id=dict(codec_language_id) if codec_language_id is not None else None,
            spk_is_dialect=dict(spk_is_dialect) if spk_is_dialect is not None else None,
        )
    )


def thinker2drama3(
    source_outputs: list[Any],
    prompt: Any = None,
    requires_multimodal_data: bool = False,
) -> list[OmniTextPrompt]:
    """Convert Thinker spoken clauses into Fish Drama 3 (``fish_omni``) prompts."""
    del requires_multimodal_data
    next_inputs: list[OmniTextPrompt] = []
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
            OmniTextPrompt(
                prompt=spoken,
                additional_information=drama_info,
            )
        )
    return next_inputs


__all__ = ["set_default_qwen3_tts_model_path", "thinker2drama3", "thinker2qwen3tts"]
