# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

import torch

from .audio_prep import (
    coerce_speaker_embeddings,
    count_prompt_latent_patches,
    count_prompt_waveform_patches,
    pad_prompt_waveform,
)
from .config_ming_tts import (
    AUDIO_FRAME_HOP,
    KEY_MAX_DECODE_STEPS,
    KEY_MIN_DECODE_STEPS,
    KEY_PROMPT_LATENTS,
    KEY_REQUEST_ID,
    KEY_SPEAKER_EMBEDDING,
    LATENT_DIM,
    PATCH_SIZE,
    SAMPLE_RATE,
    VAE_PATCH_SIZE,
)

DEFAULT_PROMPT = "Please generate speech based on the following description.\n"
BASE_CAPTION_TEMPLATE: dict[str, Any] = {
    "audio_sequence": [
        {
            "序号": 1,
            "说话人": "speaker_1",
            "方言": None,
            "风格": None,
            "语速": None,
            "基频": None,
            "音量": None,
            "情感": None,
            "BGM": {
                "Genre": None,
                "Mood": None,
                "Instrument": None,
                "Theme": None,
                "ENV": None,
                "SNR": None,
            },
            "IP": None,
        }
    ]
}
_DURATION_SECONDS_RE = re.compile(r"Duration:\s*([0-9]+(?:\.[0-9]+)?)\s*s\b", re.IGNORECASE)


def create_instruction(user_input: Any) -> str | None:
    if user_input is None:
        return None
    if isinstance(user_input, str):
        return user_input
    if not isinstance(user_input, dict):
        raise ValueError(f"Ming instruction must be str, dict, or None; got {type(user_input).__name__}")
    caption = copy.deepcopy(BASE_CAPTION_TEMPLATE)
    item = caption["audio_sequence"][0]
    for key, value in user_input.items():
        if key in item:
            item[key] = value
    return json.dumps(caption, ensure_ascii=False)


def parse_duration_seconds(text: str | None) -> float | None:
    if not isinstance(text, str):
        return None
    match = _DURATION_SECONDS_RE.search(text)
    if match is None:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    if value <= 0.0:
        return None
    return value


def estimate_decode_steps_for_duration(
    duration_seconds: float,
    *,
    sample_rate: int = SAMPLE_RATE,
    frame_hop: int = AUDIO_FRAME_HOP,
    patch_size: int = PATCH_SIZE,
    vae_patch_size: int = VAE_PATCH_SIZE,
) -> int:
    if duration_seconds <= 0.0:
        return 0
    samples_per_decode_step = int(frame_hop) * int(patch_size) * int(vae_patch_size)
    required_samples = float(duration_seconds) * float(sample_rate)
    return max(1, int(math.ceil(required_samples / float(samples_per_decode_step))))


def estimate_decode_step_window_for_duration(
    duration_seconds: float, *, patch_size: int = PATCH_SIZE
) -> tuple[int, int]:
    target_steps = estimate_decode_steps_for_duration(duration_seconds, patch_size=patch_size)
    min_steps = max(1, target_steps - 3)
    max_steps = max(min_steps, target_steps + 3)
    return min_steps, max_steps


def resolve_effective_runtime_controls(
    *,
    text: str,
    runtime_controls: dict[str, Any] | None = None,
    patch_size: int = PATCH_SIZE,
) -> dict[str, Any]:
    controls = {} if runtime_controls is None else dict(runtime_controls)
    has_explicit_min = KEY_MIN_DECODE_STEPS in controls and controls[KEY_MIN_DECODE_STEPS] is not None
    has_explicit_max = KEY_MAX_DECODE_STEPS in controls and controls[KEY_MAX_DECODE_STEPS] is not None
    if has_explicit_min or has_explicit_max:
        return controls
    duration_seconds = parse_duration_seconds(text)
    if duration_seconds is None:
        return controls
    min_decode_steps, max_decode_steps = estimate_decode_step_window_for_duration(
        duration_seconds, patch_size=patch_size
    )
    controls[KEY_MIN_DECODE_STEPS] = min_decode_steps
    controls[KEY_MAX_DECODE_STEPS] = max_decode_steps
    return controls


def build_dense_prompt_token_ids(
    tokenizer: Any,
    *,
    prompt: str,
    text: str,
    instruction: str | None = None,
    prompt_text: str | None = None,
    speaker_count: int = 0,
    prompt_patch_count: int = 0,
    instruction_eos: str = "<|endoftext|>",
) -> list[int]:
    speaker_prompt = []
    for idx in range(int(speaker_count)):
        speaker_prompt.extend(
            tokenizer.encode(f"  speaker_{idx + 1}:")
            + tokenizer.encode("<|vision_start|>")
            + tokenizer.encode("<|vision_pad|>")
            + tokenizer.encode("<|vision_end|>\n")
        )
    instruction_prompt = (
        tokenizer.encode(instruction) + tokenizer.encode(instruction_eos) if instruction is not None else []
    )
    prompt_text_tokens = (
        tokenizer.encode(prompt_text) if int(prompt_patch_count) > 0 and prompt_text is not None else []
    )
    audio_patch_token_id = tokenizer.convert_tokens_to_ids("<audioPatch>")
    if audio_patch_token_id == tokenizer.unk_token_id:
        raise ValueError("Ming tokenizer is missing required <audioPatch> token.")
    prompt_latent_tokens = [audio_patch_token_id] * int(prompt_patch_count)
    text_input_prefix = (
        []
        if all(token in text for token in ("Genre: ", "Mood: ", "Instrument: ", "Theme: ", "Duration: "))
        else tokenizer.encode(" Text input:\n")
    )
    return (
        tokenizer.encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n")
        + tokenizer.encode("<|im_start|>user\n")
        + tokenizer.encode(prompt)
        + speaker_prompt
        + text_input_prefix
        + prompt_text_tokens
        + tokenizer.encode(text)
        + tokenizer.encode("<|im_end|>\n")
        + tokenizer.encode("<|im_start|>assistant\n")
        + instruction_prompt
        + tokenizer.encode("<audio>")
        + prompt_latent_tokens
    )


def build_moe_prompt_token_ids(
    tokenizer: Any,
    *,
    prompt: str,
    text: str,
    instruction: str | None = None,
    prompt_text: str | None = None,
    speaker_count: int = 0,
    prompt_patch_count: int = 0,
) -> list[int]:
    """Stage-0 prompt for the Ming MoE (bailing_moe) variant.

    Mirrors the ``model_type != 'dense'`` branch of upstream
    ``BailingMMNativeForConditionalGeneration.prepare_input_embed``: no system
    message, ``<role>HUMAN/ASSISTANT</role>`` turns, and a ``<spk><audioPatch></spk>``
    speaker placeholder (vs. the dense ``<|vision_*|>`` placeholder).
    """
    speaker_prompt = []
    for idx in range(int(speaker_count)):
        speaker_prompt.extend(
            tokenizer.encode(f"  speaker_{idx + 1}:")
            + tokenizer.encode("<spk>")
            + tokenizer.encode("<audioPatch>")
            + tokenizer.encode("</spk>\n")
        )
    instruction_prompt = (
        tokenizer.encode(instruction) + tokenizer.encode("<|endoftext|>") if instruction is not None else []
    )
    prompt_text_tokens = (
        tokenizer.encode(prompt_text) if int(prompt_patch_count) > 0 and prompt_text is not None else []
    )
    audio_patch_token_id = tokenizer.convert_tokens_to_ids("<audioPatch>")
    if audio_patch_token_id == tokenizer.unk_token_id:
        raise ValueError("Ming tokenizer is missing required <audioPatch> token.")
    prompt_latent_tokens = [audio_patch_token_id] * int(prompt_patch_count)
    text_input_prefix = (
        []
        if all(token in text for token in ("Genre: ", "Mood: ", "Instrument: ", "Theme: ", "Duration: "))
        else tokenizer.encode(" Text input:\n")
    )
    return (
        tokenizer.encode("<role>HUMAN</role>")
        + tokenizer.encode(prompt)
        + speaker_prompt
        + text_input_prefix
        + prompt_text_tokens
        + tokenizer.encode(text)
        + tokenizer.encode("<role>ASSISTANT</role>")
        + instruction_prompt
        + tokenizer.encode("<audio>")
        + prompt_latent_tokens
    )


def build_prompt_token_ids(
    model_variant: str, tokenizer: Any, *, patch_size: int = PATCH_SIZE, **kwargs: Any
) -> list[int]:
    """Dispatch to the dense or MoE Stage-0 prompt builder by model variant."""
    if model_variant == "moe":
        return build_moe_prompt_token_ids(tokenizer, **kwargs)
    instruction_eos = "<|im_end|>" if patch_size == 1 else "<|endoftext|>"
    return build_dense_prompt_token_ids(tokenizer, instruction_eos=instruction_eos, **kwargs)


def detect_model_variant(tokenizer: Any) -> str:
    """Infer the Ming variant from the tokenizer's special tokens.

    The bailing (MoE) tokenizer carries ``<role>`` chat markers; the dense
    Qwen2 tokenizer does not. Used to pick the prompt format when the caller
    does not pass an explicit variant.
    """
    try:
        role_id = tokenizer.convert_tokens_to_ids("<role>")
    except Exception:
        return "dense"
    unk = getattr(tokenizer, "unk_token_id", None)
    if role_id is None or (unk is not None and role_id == unk):
        return "dense"
    return "moe"


def build_ming_dense_prompt(
    tokenizer: Any,
    *,
    prompt: str,
    text: str,
    runtime_controls: dict[str, Any] | None = None,
    instruction: Any = None,
    prompt_text: str | None = None,
    prompt_waveform: Any = None,
    prompt_latents: Any = None,
    speaker_embedding: Any = None,
    speaker_count: int | None = None,
    use_zero_spk_emb: bool = False,
    request_id: str | None = None,
    model_variant: str | None = None,
    patch_size: int = PATCH_SIZE,
) -> dict[str, Any]:
    if model_variant is None:
        model_variant = detect_model_variant(tokenizer)
    instruction_text = create_instruction(instruction)
    speaker_embeddings = coerce_speaker_embeddings(speaker_embedding, use_zero_spk_emb=use_zero_spk_emb)
    if speaker_count is None:
        effective_speaker_count = 0 if speaker_embeddings is None else len(speaker_embeddings)
    else:
        effective_speaker_count = int(speaker_count)
        if effective_speaker_count < 0:
            raise ValueError(f"speaker_count must be >= 0, got {effective_speaker_count}")
        if speaker_embeddings is not None and effective_speaker_count != len(speaker_embeddings):
            raise ValueError(
                f"speaker_count={effective_speaker_count} does not match "
                f"{len(speaker_embeddings)} provided speaker embeddings"
            )
    effective_runtime_controls = resolve_effective_runtime_controls(
        text=text, runtime_controls=runtime_controls, patch_size=patch_size
    )

    prompt_waveform_tensor = None
    prompt_patch_count = 0
    if prompt_waveform is not None:
        # Prepend the alignment zeros: the reference tail seeds the latent
        # history for the first decode step, matching the official
        # Ming-3.0-tts implementation. See #11647.
        prompt_waveform_tensor = pad_prompt_waveform(prompt_waveform, patch_size=patch_size, pad_side="left")
        prompt_patch_count = count_prompt_waveform_patches(prompt_waveform_tensor, patch_size=patch_size)
    if prompt_waveform_tensor is not None and prompt_latents is not None:
        raise ValueError(
            "Ming waveform cloning request provided both raw prompt_waveform and explicit prompt_latents. "
            "Choose exactly one source of truth."
        )

    prompt_latent_value = None
    if prompt_waveform_tensor is not None and prompt_text is None:
        raise ValueError(
            "Ming prompt_waveform requires prompt_text for prompt-latent conditioning. "
            "Use speaker_embedding for reference-audio-only speaker conditioning."
        )
    if prompt_latents is not None:
        prompt_latent_value = torch.as_tensor(prompt_latents)
        prompt_patch_count = count_prompt_latent_patches(
            prompt_latent_value, patch_size=patch_size, latent_dim=LATENT_DIM
        )

    prompt_token_ids = build_prompt_token_ids(
        model_variant,
        tokenizer,
        prompt=prompt,
        text=text,
        instruction=instruction_text,
        prompt_text=prompt_text if prompt_patch_count > 0 else None,
        speaker_count=effective_speaker_count,
        prompt_patch_count=prompt_patch_count,
        patch_size=patch_size,
    )

    additional_information = {}
    for key, value in effective_runtime_controls.items():
        if isinstance(value, torch.Tensor):
            additional_information[key] = value
        elif key in (KEY_MIN_DECODE_STEPS, KEY_MAX_DECODE_STEPS):
            additional_information[key] = torch.tensor(int(value), dtype=torch.int32)
        else:
            additional_information[key] = torch.tensor(float(value), dtype=torch.float32)
    if request_id is not None:
        additional_information[KEY_REQUEST_ID] = request_id
    if instruction_text is not None:
        additional_information["instruction"] = instruction_text
    if prompt_text is not None:
        additional_information["prompt_text"] = prompt_text
    if prompt_waveform_tensor is not None:
        additional_information["prompt_waveform"] = prompt_waveform_tensor
        additional_information["prompt_waveform_length"] = torch.tensor(
            [int(prompt_waveform_tensor.shape[-1])], dtype=torch.int32
        )
    if prompt_latent_value is not None:
        additional_information[KEY_PROMPT_LATENTS] = prompt_latent_value
    if speaker_embeddings is not None:
        additional_information[KEY_SPEAKER_EMBEDDING] = (
            speaker_embeddings[0] if len(speaker_embeddings) == 1 else torch.stack(speaker_embeddings, dim=0)
        )
    if use_zero_spk_emb:
        additional_information["use_zero_spk_emb"] = True
    return {
        "prompt": prompt,
        "text": text,
        "prompt_token_ids": prompt_token_ids,
        "additional_information": additional_information,
    }


__all__ = [
    "DEFAULT_PROMPT",
    "build_dense_prompt_token_ids",
    "build_ming_dense_prompt",
    "build_moe_prompt_token_ids",
    "build_prompt_token_ids",
    "create_instruction",
    "detect_model_variant",
    "estimate_decode_step_window_for_duration",
    "estimate_decode_steps_for_duration",
    "parse_duration_seconds",
    "resolve_effective_runtime_controls",
]
