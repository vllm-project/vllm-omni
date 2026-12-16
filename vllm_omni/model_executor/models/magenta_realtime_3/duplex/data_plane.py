# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Realtime audio projection for MRT3's per-frame output."""

import io
import wave

import pybase64 as base64
import torch

from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext
from vllm_omni.model_executor.common.duplex.data_plane import CumulativeAudioTextDataPlane
from vllm_omni.model_executor.common.request_outputs import audio_value, multimodal_output, unwrap_request_output

from ..constants import AUDIO_CHANNELS, SAMPLE_RATE


class MagentaRealtime3DataPlane(CumulativeAudioTextDataPlane):
    stage_role = "music"
    runner_kv_backed = False

    def _project_output(self, output: object, *, context: DuplexDataPlaneContext) -> dict[str, object] | None:
        request, completion = unwrap_request_output(output)
        audio = audio_value(multimodal_output(request, completion))
        if audio is None:
            return None
        parts = audio if isinstance(audio, (tuple, list)) else [audio]
        chunks = []
        for part in parts:
            frame = torch.as_tensor(part)
            if frame.numel() == 0:
                continue
            if frame.dtype != torch.int16 or frame.shape[-1] != AUDIO_CHANNELS:
                raise ValueError("MRT3 expects interleaved stereo PCM16")
            chunks.append(frame.numpy().astype("<i2", copy=False).tobytes())
        if not chunks:
            return None
        raw = b"".join(chunks)
        samples = len(raw) // (AUDIO_CHANNELS * 2)
        if context.response_format == "wav":
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as writer:
                writer.setparams((AUDIO_CHANNELS, 2, SAMPLE_RATE, 0, "NONE", "NONE"))
                writer.writeframes(raw)
            raw = buffer.getvalue()
        return {
            "supported": True,
            "stage_role": self.stage_role,
            "is_listen": False,
            "data_plane_request_id": getattr(request, "request_id", None),
            "text": "",
            "audio_data": base64.b64encode(raw).decode("ascii"),
            "audio_format": context.response_format,
            "sample_rate_hz": SAMPLE_RATE,
            "audio_duration_ms": round(samples * 1000 / SAMPLE_RATE),
            "end_of_turn": False,
            "uses_model_runner_scheduler": True,
            "runner_kv_backed": False,
            "runtime_impl": self.runtime_impl,
            "owned_runtime": self.owned_runtime,
        }


__all__ = ["MagentaRealtime3DataPlane"]
