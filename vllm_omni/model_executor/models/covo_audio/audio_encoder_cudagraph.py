# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Covo-Audio fixed-window audio encoder contract for the upstream graph manager."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import torch
from vllm.distributed import get_pp_group
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphPathConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

from vllm_omni.platforms import current_omni_platform

_AUDIO_PATH = "default"
_DEFAULT_MAX_AUDIO_BATCH = 8

COVO_ENCODER_CUDAGRAPH_MEMBERS = (
    "supports_encoder_cudagraph",
    "get_encoder_cudagraph_config",
    "get_input_modality",
    "get_max_frames_per_video",
    "get_encoder_cudagraph_budget_range",
    "get_encoder_cudagraph_item_specs",
    "select_encoder_cudagraph_items",
    "prepare_encoder_cudagraph_capture_inputs",
    "prepare_encoder_cudagraph_replay_buffers",
    "encoder_cudagraph_forward",
    "encoder_eager_forward",
    "postprocess_encoder_output",
)


class CovoAudioEncoderCudaGraphMixin:
    """Fixed 30-second Whisper window audio encoder graph protocol for Covo-Audio.

    Each audio item feeds one padded 30s mel tensor into the Whisper encoder and
    audio adapter, producing a fixed number of full-window tokens; per-item
    truncation to ``audio_num_tokens`` happens in ``postprocess_encoder_output``.
    """

    def _enable_audio_encoder_cudagraph(self) -> None:
        mm_config = getattr(self, "multimodal_config", None)
        if mm_config is None:
            return
        if (
            not mm_config.enable_mm_embeds
            and mm_config.get_limit_per_prompt("audio") > 0
            and current_omni_platform.supports_encoder_graph_capture(modality="audio")
            and get_pp_group().is_first_rank
        ):
            self.supports_encoder_cudagraph = True

    def _full_audio_tokens(self) -> int:
        seq = int(self.config.encoder_config.max_source_positions)
        downsample = int(self.config.adapter_downsample)
        for _ in range(downsample.bit_length() - 1):
            seq = (seq + 1) // 2
        return seq

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        full_tokens = self._full_audio_tokens()
        return EncoderCudaGraphConfig(
            modalities=["audio"],
            buffer_keys=["audio_features"],
            out_hidden_size=int(self.config.llm_config.hidden_size),
            paths={
                _AUDIO_PATH: EncoderCudaGraphPathConfig(
                    allow_zero_tokens=False,
                    min_token_budget=full_tokens,
                )
            },
        )

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        del mm_kwargs
        return "audio"

    def get_max_frames_per_video(self) -> int:
        return 1

    def get_encoder_cudagraph_budget_range(self, vllm_config) -> tuple[int, int]:
        full_tokens = self._full_audio_tokens()
        max_tokens = min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.model_config.max_model_len,
            _DEFAULT_MAX_AUDIO_BATCH * full_tokens,
        )
        max_budget_cap = getattr(
            getattr(vllm_config, "compilation_config", None),
            "encoder_cudagraph_max_token_budget",
            None,
        )
        if max_budget_cap is not None:
            max_tokens = min(max_tokens, int(max_budget_cap))
        max_items = max(1, max_tokens // full_tokens)
        return full_tokens, max_items * full_tokens

    @staticmethod
    def _stack_audio_features(audio_features: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
        if isinstance(audio_features, list):
            return torch.stack(audio_features, dim=0) if audio_features else torch.empty((0,))
        return audio_features

    @staticmethod
    def _num_tokens_list(audio_num_tokens: Any) -> list[int] | None:
        if audio_num_tokens is None:
            return None
        if isinstance(audio_num_tokens, torch.Tensor):
            return [int(x) for x in audio_num_tokens.flatten().tolist()]
        return [int(x) for x in audio_num_tokens]

    def get_encoder_cudagraph_item_specs(self, mm_kwargs: dict[str, Any]) -> list[EncoderItemSpec]:
        features = self._stack_audio_features(mm_kwargs["audio_features"])
        full_tokens = self._full_audio_tokens()
        num_tokens = self._num_tokens_list(mm_kwargs.get("audio_num_tokens"))
        specs: list[EncoderItemSpec] = []
        for idx in range(features.shape[0]):
            actual_tokens = full_tokens
            if num_tokens is not None and idx < len(num_tokens):
                actual_tokens = max(0, min(num_tokens[idx], full_tokens))
            specs.append(
                EncoderItemSpec(
                    input_size=1,
                    output_tokens=actual_tokens,
                    path_output_tokens={_AUDIO_PATH: full_tokens},
                )
            )
        return specs

    def select_encoder_cudagraph_items(self, mm_kwargs: dict[str, Any], indices: list[int]) -> dict[str, Any]:
        features = self._stack_audio_features(mm_kwargs["audio_features"])
        selected_features = features[indices] if indices else features[:0]
        result: dict[str, Any] = {"audio_features": selected_features}
        num_tokens = self._num_tokens_list(mm_kwargs.get("audio_num_tokens"))
        if num_tokens is not None:
            result["audio_num_tokens"] = torch.tensor([num_tokens[i] for i in indices], dtype=torch.int64)
        return result

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ) -> EncoderCudaGraphCaptureInputs:
        del max_batch_size, max_frames_per_batch, dtype
        if axis_keys:
            raise ValueError("Covo-Audio encoder graphs use no capture axes")
        if path != _AUDIO_PATH:
            raise ValueError(f"Unknown Covo-Audio encoder graph path: {path!r}")
        full_tokens = self._full_audio_tokens()
        if token_budget <= 0 or token_budget % full_tokens != 0:
            raise ValueError(
                f"Covo-Audio encoder graph token_budget ({token_budget}) must be a positive multiple of {full_tokens}"
            )
        batch_size = token_budget // full_tokens
        enc_cfg = self.config.encoder_config
        mel_bins = int(getattr(enc_cfg, "num_mel_bins", 128))
        mel_frames = int(enc_cfg.max_source_positions) * 2
        param = next(self.encoder.parameters())
        values = {
            "audio_features": torch.zeros((batch_size, mel_bins, mel_frames), device=device, dtype=param.dtype),
        }
        return EncoderCudaGraphCaptureInputs(values=values)

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        del max_batch_size, max_frames_per_batch, path
        features = self._stack_audio_features(mm_kwargs["audio_features"])
        param = next(self.encoder.parameters())
        return EncoderCudaGraphReplayBuffers(values={"audio_features": features.to(dtype=param.dtype)})

    def encoder_cudagraph_forward(self, inputs: dict[str, torch.Tensor], path: str = "default") -> torch.Tensor:
        del path
        feats = self.encoder(inputs["audio_features"]).last_hidden_state
        projected = self.audio_adapter(feats)
        return projected.reshape(-1, projected.shape[-1])

    def encoder_eager_forward(self, mm_kwargs: dict[str, Any], path: str = "default") -> torch.Tensor:
        del path
        features = self._stack_audio_features(mm_kwargs["audio_features"])
        param = next(self.encoder.parameters())
        feats = self.encoder(features.to(dtype=param.dtype)).last_hidden_state
        projected = self.audio_adapter(feats)
        return projected.reshape(-1, projected.shape[-1])

    def postprocess_encoder_output(
        self,
        outputs: dict[str, torch.Tensor],
        indices: list[int],
        per_item_out_tokens: list[int],
        dest: dict[int, torch.Tensor] | list[torch.Tensor | None],
        clone: bool = False,
        batch_mm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        del batch_mm_kwargs
        (output,) = outputs.values()
        full_tokens = self._full_audio_tokens()
        for pos, orig_idx in enumerate(indices):
            start = pos * full_tokens
            end = start + per_item_out_tokens[orig_idx]
            item_out = output[start:end]
            dest[orig_idx] = item_out.clone() if clone else item_out
