# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared Fish Speech prompt construction helpers."""

from __future__ import annotations

import logging
import math
import re
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

DEFAULT_FISH_CLONE_FALLBACK_PROMPT_LEN = 2048

FISH_TEXT_ONLY_SYSTEM_PROMPT = "convert the provided text to speech"
FISH_CLONE_SYSTEM_PROMPT_PREFIX = "convert the provided text to speech reference to the following:\n\nText:\n"
FISH_CLONE_SYSTEM_PROMPT_SUFFIX = "\n\nSpeech:\n"

_LEGACY_SPEAKER_TAG_PATTERN = re.compile(r"<speaker:(\d+)>")
_CANONICAL_SPEAKER_TAG_PATTERN = re.compile(r"<\|speaker:\d+\|>")
_PHONEME_TAG_PATTERN = re.compile(r"<\|phoneme_(?:start|end)\|>")
_CONTROL_TOKEN_PATTERN = re.compile(r"<\|[^>]+\|>")


def normalize_fish_speech_text(text: str, *, add_default_speaker: bool = False) -> str:
    """Normalize supported speaker tags and reject unsafe control tokens."""
    normalized = _LEGACY_SPEAKER_TAG_PATTERN.sub(r"<|speaker:\1|>", text)

    disallowed_tokens = [
        token
        for token in _CONTROL_TOKEN_PATTERN.findall(normalized)
        if not (_CANONICAL_SPEAKER_TAG_PATTERN.fullmatch(token) or _PHONEME_TAG_PATTERN.fullmatch(token))
    ]
    if disallowed_tokens:
        disallowed_list = ", ".join(sorted(set(disallowed_tokens)))
        raise ValueError(f"Fish Speech input contains unsupported control token(s): {disallowed_list}")

    if add_default_speaker and not _CANONICAL_SPEAKER_TAG_PATTERN.search(normalized):
        normalized = f"<|speaker:0|>{normalized}"

    return normalized


def _encode_plain_text(tokenizer: Any, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def _encode_control_token(tokenizer: Any, token: str) -> list[int]:
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or token_id == getattr(tokenizer, "unk_token_id", None):
        raise ValueError(f"Fish Speech tokenizer is missing required control token: {token}")
    return [int(token_id)]


def _build_message_prefix(tokenizer: Any, role: str) -> list[int]:
    return _encode_control_token(tokenizer, "<|im_start|>") + _encode_plain_text(tokenizer, f"{role}\n")


def _build_text_only_prompt_ids_from_normalized(tokenizer: Any, normalized_text: str) -> list[int]:
    return (
        _build_message_prefix(tokenizer, "system")
        + _encode_plain_text(tokenizer, FISH_TEXT_ONLY_SYSTEM_PROMPT)
        + _encode_control_token(tokenizer, "<|im_end|>")
        + _encode_plain_text(tokenizer, "\n")
        + _build_message_prefix(tokenizer, "user")
        + _encode_plain_text(tokenizer, normalized_text)
        + _encode_control_token(tokenizer, "<|im_end|>")
        + _encode_plain_text(tokenizer, "\n")
        + _build_message_prefix(tokenizer, "assistant")
        + _encode_control_token(tokenizer, "<|voice|>")
    )


def build_fish_text_only_prompt_ids(tokenizer: Any, text: str) -> tuple[list[int], str]:
    normalized_text = normalize_fish_speech_text(text)
    return _build_text_only_prompt_ids_from_normalized(tokenizer, normalized_text), normalized_text


def _build_voice_clone_prompt_ids_from_normalized(
    tokenizer: Any,
    normalized_text: str,
    normalized_ref_text: str,
    semantic_token_ids: list[int],
) -> list[int]:
    return (
        _build_message_prefix(tokenizer, "system")
        + _encode_plain_text(
            tokenizer,
            FISH_CLONE_SYSTEM_PROMPT_PREFIX + normalized_ref_text + FISH_CLONE_SYSTEM_PROMPT_SUFFIX,
        )
        + _encode_control_token(tokenizer, "<|audio_start|>")
        + semantic_token_ids
        + _encode_control_token(tokenizer, "<|audio_end|>")
        + _encode_control_token(tokenizer, "<|im_end|>")
        + _encode_plain_text(tokenizer, "\n")
        + _build_message_prefix(tokenizer, "user")
        + _encode_plain_text(tokenizer, normalized_text)
        + _encode_control_token(tokenizer, "<|im_end|>")
        + _encode_plain_text(tokenizer, "\n")
        + _build_message_prefix(tokenizer, "assistant")
        + _encode_control_token(tokenizer, "<|voice|>")
    )


def normalize_fish_voice_clone_texts(text: str, ref_text: str) -> tuple[str, str]:
    normalized_text = normalize_fish_speech_text(text)
    normalized_ref_text = normalize_fish_speech_text(ref_text, add_default_speaker=True)
    return normalized_text, normalized_ref_text


def build_fish_voice_clone_prompt_ids(
    tokenizer: Any,
    text: str,
    ref_text: str,
    semantic_token_ids: list[int],
) -> tuple[list[int], str, str]:
    normalized_text, normalized_ref_text = normalize_fish_voice_clone_texts(text, ref_text)
    return (
        _build_voice_clone_prompt_ids_from_normalized(
            tokenizer,
            normalized_text,
            normalized_ref_text,
            semantic_token_ids,
        ),
        normalized_text,
        normalized_ref_text,
    )


def estimate_fish_voice_clone_prompt_len_from_normalized(
    tokenizer: Any,
    normalized_text: str,
    normalized_ref_text: str,
    semantic_len: int,
) -> int:
    prompt_ids = _build_voice_clone_prompt_ids_from_normalized(
        tokenizer,
        normalized_text,
        normalized_ref_text,
        [0] * semantic_len,
    )
    return len(prompt_ids)


def _reference_audio_sample_count(wav: list[float] | np.ndarray | torch.Tensor) -> int:
    shape = wav.shape if isinstance(wav, (np.ndarray, torch.Tensor)) else np.asarray(wav).shape
    if not shape or 0 in shape:
        return 0
    if len(shape) == 1:
        return int(shape[0])
    if len(shape) == 2:
        channels_first = shape[0] <= 8 and shape[1] > shape[0]
        channels_last = not channels_first and shape[-1] <= 8 and shape[0] > shape[-1]
        return int(shape[0] if channels_last else shape[1])
    return int(shape[-1])


def estimate_fish_ref_code_len(
    ref_audio_wav: list[float] | np.ndarray | torch.Tensor,
    ref_audio_sr: int,
) -> int:
    """Estimate Fish Speech DAC semantic token length from decoded reference audio."""
    from vllm_omni.model_executor.models.fish_speech.dac_utils import (
        DAC_HOP_LENGTH,
        DAC_SAMPLE_RATE,
    )

    if isinstance(ref_audio_sr, bool):
        raise ValueError("Reference audio sample rate must be a positive integer")
    sr = int(ref_audio_sr)
    n_samples = _reference_audio_sample_count(ref_audio_wav)
    if sr <= 0 or n_samples <= 0:
        raise ValueError("Reference audio must contain samples and a positive sample rate")
    resampled_len = max(1, math.ceil(n_samples * DAC_SAMPLE_RATE / sr))
    return max(1, math.ceil(resampled_len / DAC_HOP_LENGTH))


def _to_float32_wav_tensor(ref_audio_wav: list[float] | np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(ref_audio_wav, torch.Tensor):
        return ref_audio_wav.detach().to(dtype=torch.float32)
    wav_np = np.asarray(ref_audio_wav, dtype=np.float32)
    if not wav_np.flags.writeable:
        wav_np = wav_np.copy()
    return torch.from_numpy(wav_np)


def build_fish_clone_inputs(
    tokenizer: Any,
    text: str,
    ref_text: str,
    ref_audio_wav: list[float] | np.ndarray | torch.Tensor,
    ref_audio_sr: int,
    *,
    fallback_prompt_len: int | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Build placeholder token IDs and structured voice-clone metadata for Fish Speech.

    Preserves the decoded waveform's channel layout (for example, offline stereo
    arrays passed through to the DAC encoder) as a float32 tensor. When
    ``fallback_prompt_len`` is ``None``, prompt-length estimation errors
    propagate; when set, estimation failures log a warning and fall back to that
    placeholder length.
    """
    if fallback_prompt_len is not None and (isinstance(fallback_prompt_len, bool) or fallback_prompt_len <= 0):
        raise ValueError("fallback_prompt_len must be a positive integer or None")

    normalized_text, normalized_ref_text = normalize_fish_voice_clone_texts(text, ref_text)
    wav_tensor = _to_float32_wav_tensor(ref_audio_wav)

    try:
        semantic_len = estimate_fish_ref_code_len(wav_tensor, ref_audio_sr)
        prompt_len = estimate_fish_voice_clone_prompt_len_from_normalized(
            tokenizer,
            normalized_text,
            normalized_ref_text,
            semantic_len,
        )
    except Exception as exc:
        if fallback_prompt_len is None:
            raise
        logger.warning(
            "Failed to estimate Fish Speech prompt length, using fallback %d: %s",
            fallback_prompt_len,
            exc,
        )
        prompt_len = fallback_prompt_len

    additional_information: dict[str, Any] = {
        "text": normalized_text,
        "ref_text": normalized_ref_text,
        "ref_audio_wav": wav_tensor,
        "ref_audio_sr": int(ref_audio_sr),
        "fish_structured_voice_clone": True,
    }
    return [1] * prompt_len, additional_information
