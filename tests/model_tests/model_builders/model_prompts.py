# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Model-specific formatting for a single offline request."""

from transformers import AutoTokenizer

from vllm_omni.inputs.data import OmniTextPrompt, OmniTokensPrompt
from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSConfig
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import Qwen3TTSPromptEmbedsBuilder

_OMNI_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)


def format_qwen_omni_prompt(prompt: OmniTextPrompt, model_path: str) -> OmniTextPrompt:
    text = (
        f"<|im_start|>system\n{_OMNI_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{prompt['prompt']}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return {**prompt, "prompt": text}


def format_qwen_tts_prompt(prompt: OmniTextPrompt, model_path: str) -> OmniTokensPrompt:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    config = Qwen3TTSConfig.from_pretrained(model_path).talker_config

    info = {
        "task_type": ["CustomVoice"],
        "speaker": ["Vivian"],
        "language": ["English"],
        "text": [prompt["prompt"]],
    }
    length = Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information(
        info,
        task_type="CustomVoice",
        tokenize_prompt=tokenizer.encode,
        codec_language_id=config.codec_language_id,
        spk_is_dialect=config.spk_is_dialect,
    )
    return {"prompt_token_ids": [0] * length, "additional_information": info}
