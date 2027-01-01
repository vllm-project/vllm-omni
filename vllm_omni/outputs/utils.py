# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared helpers for multimodal output handling."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def audio_to_waveform(audio: Any) -> torch.Tensor:
    """Flatten a waveform or its ordered chunks into a float32 tensor on CPU."""
    chunks = audio if isinstance(audio, list) else [audio]
    waveforms = [torch.as_tensor(chunk).float().cpu().reshape(-1) for chunk in chunks if chunk is not None]
    if not waveforms:
        raise ValueError("Audio list is empty or all elements are None.")
    return torch.cat(waveforms) if len(waveforms) > 1 else waveforms[0]


def extract_audio(multimodal_output: Mapping[str, Any]) -> torch.Tensor:
    """Read a TTS waveform from model_outputs, falling back to the legacy audio key."""
    audio = multimodal_output.get("model_outputs")
    if audio is None:
        audio = multimodal_output.get("audio")
    if audio is None:
        raise ValueError(f"No audio key in multimodal_output: {list(multimodal_output.keys())}")
    return audio_to_waveform(audio)


def _to_cpu(x: Any) -> Any:
    """Move a tensor to CPU; pass through non-tensors unchanged."""
    if isinstance(x, torch.Tensor):
        try:
            if (
                type(x) is torch.Tensor
                and x.device.type == "cpu"
                and not x.requires_grad
                and x.is_contiguous()
                and torch.autograd.forward_ad.unpack_dual(x).tangent is None
            ):
                return x
            return x.detach().to("cpu", non_blocking=True).contiguous()
        except (RuntimeError, AttributeError):
            return x
    if isinstance(x, dict):
        return {str(sub_key): _to_cpu(sub_value) for sub_key, sub_value in x.items()}
    return x


def _is_tensor_list(value: Any) -> bool:
    """Return True if *value* is a non-empty list of tensors (deferred concat)."""
    return isinstance(value, list) and bool(value) and isinstance(value[0], torch.Tensor)
