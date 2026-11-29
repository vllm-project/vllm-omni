# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Audio encoding for duplex model output (entrypoint layer, injected into ``DuplexOmniEngine``)."""

from __future__ import annotations

import numpy as np
import pybase64 as base64
from vllm.logger import init_logger

logger = init_logger(__name__)


def encode_audio(
    audio_data: object,
    sample_rate_hz: int,
    response_format: str,
    speed: float | None,
) -> str | None:
    """Encode a model audio tensor/array into base64 in ``response_format``.

    Fast-paths ``pcm`` at normal speed directly via ``_float32_to_pcm16_bytes`` and
    ``pybase64`` (or zero-copy for pre-quantized ``int16``) without instantiating
    ``AudioMixin`` / ``CreateAudio`` per duplex frame.
    """
    if audio_data is None:
        return None
    try:
        import torch

        eff_speed = float(speed) if isinstance(speed, int | float) and speed > 0 else 1.0
        fmt_lower = response_format.lower() if isinstance(response_format, str) else ""

        # Zero-overhead fast path for realtime PCM streaming (bit-exact with AudioMixin._float32_to_pcm16_bytes).
        if fmt_lower == "pcm" and eff_speed == 1.0:
            if isinstance(audio_data, torch.Tensor):
                t = audio_data.detach().cpu()
                arr = t.numpy() if t.dtype == torch.int16 else t.float().numpy()
            else:
                arr = np.asarray(audio_data)
            if arr.ndim > 1:
                arr = arr.reshape(-1)
            if arr.dtype == np.int16:
                pcm_bytes = np.ascontiguousarray(arr, dtype="<i2").tobytes()
            else:
                from vllm_omni.entrypoints.openai.audio_utils_mixin import _float32_to_pcm16_bytes

                pcm_bytes = _float32_to_pcm16_bytes(arr.astype(np.float32, copy=False))
            return base64.b64encode(pcm_bytes).decode("ascii")

        from vllm_omni.entrypoints.openai.audio_utils_mixin import AudioMixin
        from vllm_omni.entrypoints.openai.protocol.audio import CreateAudio

        if isinstance(audio_data, torch.Tensor):
            if audio_data.dtype == torch.int16:
                audio_tensor = audio_data.detach().cpu().numpy().astype(np.float32) / 32768.0
            else:
                audio_tensor = audio_data.detach().cpu().float().numpy()
        else:
            arr = np.asarray(audio_data)
            audio_tensor = arr.astype(np.float32) / 32768.0 if arr.dtype == np.int16 else arr.astype(np.float32)
        if audio_tensor.ndim == 2 and (
            audio_tensor.shape[1] == 2 or (audio_tensor.shape[0] == 2 and audio_tensor.shape[1] > 1)
        ):
            pass  # Preserve 2-channel stereo [samples, 2] or [2, samples] for AudioMixin.create_audio.
        elif audio_tensor.ndim > 1:
            audio_tensor = audio_tensor.reshape(-1)
        audio_response = AudioMixin().create_audio(
            CreateAudio(
                audio_tensor=audio_tensor,
                sample_rate=sample_rate_hz,
                response_format=response_format,
                speed=eff_speed,
                stream_format="audio",
                base64_encode=True,
            )
        )
        return str(audio_response.audio_data)
    except Exception:
        logger.exception("Failed to encode duplex data-plane audio output")
        return None


__all__ = ["encode_audio"]
