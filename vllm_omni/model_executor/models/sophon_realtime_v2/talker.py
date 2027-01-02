# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Talker prompts of Sophon-Realtime v2: the talker is Qwen3-TTS CustomVoice, entered directly at its stage.

The prompt is the one the speech API lays out for a CustomVoice request (``additional_information`` with
placeholder ids of the length the model builds), so the talker stage runs unchanged.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import regex as re

from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_TEXT_IDS_KEY,
    Qwen3TTSPromptEmbedsBuilder,
    build_assistant_text,
)
from vllm_omni.model_executor.models.sophon_realtime_v2.tools import MARKUP

TASK_TYPE = "CustomVoice"
THINK_END = "</think>"
TOOL_CALL = re.compile(r"<tool_call>.*?(</tool_call>|$)", re.S)
# Codec frames a segment may take (12.5 per second)
MAX_NEW_TOKENS = 2048
# The session's language codes, as the talker names them
LANGUAGES = {
    "en": "english",
    "zh": "chinese",
    "de": "german",
    "fr": "french",
    "es": "spanish",
    "it": "italian",
    "pt": "portuguese",
    "ru": "russian",
    "ja": "japanese",
    "ko": "korean",
}


class TalkerPrompts:
    """Lays out the talker prompt for a text, a voice (a built-in speaker) and a language code."""

    def __init__(self, tokenizer: Any, talker_config: Any) -> None:
        self.tokenizer = tokenizer
        self.talker_config = talker_config
        speakers = getattr(talker_config, "spk_id", None) or {}
        self.speakers = {str(name).lower() for name in speakers}

    def voice(self, voice: str, default: str) -> str:
        """The voice if the talker has it (in some language), else the default."""
        name = voice.lower()
        if not self.speakers or name in self.speakers or any(s.startswith(name + "_") for s in self.speakers):
            return voice
        return default

    def speaker(self, voice: str, language: str) -> str:
        """The talker's speaker for a voice: its own for the language (chelsie_en) before the plain one."""
        own = f"{voice}_{language}".lower()
        return own if own in self.speakers else voice

    def __call__(self, text: str, voice: str, language: str) -> dict[str, Any]:
        info: dict[str, Any] = {
            "text": [text],
            "task_type": [TASK_TYPE],
            "language": [LANGUAGES.get(language, "Auto")],
            "speaker": [self.speaker(voice, language)],
            "max_new_tokens": [MAX_NEW_TOKENS],
        }
        assistant_text = build_assistant_text(text)
        assistant_ids: list[list[int]] = []

        def tokenize(prompt: str) -> list[int]:
            ids = self.tokenizer(prompt, padding=False)["input_ids"]
            if prompt == assistant_text:
                assistant_ids.append(ids)
            return ids

        length = Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information(
            additional_information=info,
            task_type=TASK_TYPE,
            tokenize_prompt=tokenize,
            codec_language_id=getattr(self.talker_config, "codec_language_id", None),
            spk_is_dialect=getattr(self.talker_config, "spk_is_dialect", None),
        )
        if assistant_ids:
            info[PRECOMPUTED_TEXT_IDS_KEY] = [assistant_ids[0]]
        return {"prompt_token_ids": [1] * length, "additional_information": info}


def spoken_text(text: str) -> str:
    """What a chat reply says aloud: the text after its thought, without tool calls and without Markdown marks, as a
    realtime reply is said. The text the client receives keeps them."""
    return MARKUP.sub("", TOOL_CALL.sub("", text.rsplit(THINK_END, 1)[-1])).strip()


def written_text(completion: Any) -> str:
    """The whole reply the thinker wrote. A streamed reply arrives in deltas, and its last one may be empty or
    only punctuation: the text so far (cumulative_text) is the reply, the delta is not."""
    whole = getattr(completion, "cumulative_text", None)
    if isinstance(whole, str) and whole:
        return whole
    else:
        return str(getattr(completion, "text", "") or "")


@lru_cache(maxsize=2)
def package_talker(root: str) -> tuple[TalkerPrompts, str]:
    """The talker prompts of a package and its default voice."""
    from transformers import AutoTokenizer

    talker = Path(root) / "talker"
    config = json.loads((talker / "config.json").read_text(encoding="utf-8"))
    package = json.loads((Path(root) / "config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(talker), trust_remote_code=True, padding_side="left")
    prompts = TalkerPrompts(tokenizer, SimpleNamespace(**config.get("talker_config", {})))
    return prompts, str(package.get("default_voice") or "chelsie")


def thinker2talker(source_outputs: list[Any], prompt: Any = None, requires_multimodal_data: bool = False) -> list[Any]:
    """A chat request that asks for audio: the talker says the reply the thinker wrote."""
    del prompt, requires_multimodal_data
    from vllm_omni.inputs.data import OmniTokensPrompt
    from vllm_omni.model_executor.models.sophon_realtime_v2.checkpoint import current_package
    from vllm_omni.model_executor.models.sophon_realtime_v2.reply import language_of

    prompts, voice = package_talker(str(current_package()))
    inputs = []
    for output in source_outputs:
        completions = getattr(output, "outputs", None) or ()
        text = spoken_text(written_text(completions[0])) if completions else ""
        if text:
            talker_prompt = prompts(text, voice, language_of(text, "en"))
            inputs.append(OmniTokensPrompt(**talker_prompt))
    return inputs
