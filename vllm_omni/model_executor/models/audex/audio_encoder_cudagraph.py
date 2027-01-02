# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Audex audio encoder contract for the upstream encoder graph manager."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import torch
from vllm.distributed import get_pp_group
from vllm.model_executor.models.utils import scatter_output_slices
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphPathConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

from vllm_omni.model_executor.models.audex.audex_omni_processing import (
    AUDIO_ENCODER_MICRO_BATCH,
    SOUND_EMBEDDING_SIZE,
)
from vllm_omni.platforms import current_omni_platform

_AUDIO_PATH = "default"


class AudexAudioEncoderCudaGraphMixin:
    """Fixed 30-second clip audio encoder graph protocol for Audex models.

    The capability attribute is set on eligible instances after tower
    construction (not on the class) because runtime protocol checks inspect
    attribute presence.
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

    def _audio_clip_output_tokens(self) -> int:
        max_source_positions = getattr(getattr(self.audio_tower, "config", None), "max_source_positions", None)
        if isinstance(max_source_positions, int) and max_source_positions > 0:
            return max_source_positions // 2
        return SOUND_EMBEDDING_SIZE

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        clip_tokens = self._audio_clip_output_tokens()
        return EncoderCudaGraphConfig(
            modalities=["audio"],
            buffer_keys=["input_features"],
            out_hidden_size=self.config.hidden_size,
            paths={
                _AUDIO_PATH: EncoderCudaGraphPathConfig(
                    allow_zero_tokens=False,
                    min_token_budget=clip_tokens,
                )
            },
        )

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        del mm_kwargs
        return "audio"

    def get_max_frames_per_video(self) -> int:
        return 1

    def get_encoder_cudagraph_budget_range(self, vllm_config) -> tuple[int, int]:
        clip_tokens = self._audio_clip_output_tokens()
        max_tokens = min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.model_config.max_model_len,
            AUDIO_ENCODER_MICRO_BATCH * clip_tokens,
        )
        max_budget_cap = getattr(
            getattr(vllm_config, "compilation_config", None),
            "encoder_cudagraph_max_token_budget",
            None,
        )
        if max_budget_cap is not None:
            max_tokens = min(max_tokens, int(max_budget_cap))
        max_clips = max(1, max_tokens // clip_tokens)
        return clip_tokens, max_clips * clip_tokens

    @staticmethod
    def _flatten_audio_features(features: torch.Tensor) -> torch.Tensor:
        return features.flatten(0, 1) if features.ndim == 4 else features

    @classmethod
    def _num_clips_list(cls, mm_kwargs: dict[str, Any]) -> list[int]:
        audio_num_clips = mm_kwargs.get("audio_num_clips")
        if audio_num_clips is None:
            features = cls._flatten_audio_features(mm_kwargs["input_features"])
            return [features.shape[0]] if features.shape[0] > 0 else []
        if isinstance(audio_num_clips, torch.Tensor):
            return [int(x) for x in audio_num_clips.flatten().tolist()]
        return [int(x) for x in audio_num_clips]

    def get_encoder_cudagraph_item_specs(self, mm_kwargs: dict[str, Any]) -> list[EncoderItemSpec]:
        clip_tokens = self._audio_clip_output_tokens()
        specs: list[EncoderItemSpec] = []
        for n in self._num_clips_list(mm_kwargs):
            if n <= 0:
                raise ValueError(f"Invalid Audex audio_num_clips entry: {n}")
            specs.append(EncoderItemSpec(input_size=n, output_tokens=n * clip_tokens))
        return specs

    def select_encoder_cudagraph_items(self, mm_kwargs: dict[str, Any], indices: list[int]) -> dict[str, Any]:
        features = self._flatten_audio_features(mm_kwargs["input_features"])
        num_clips_list = self._num_clips_list(mm_kwargs)
        offsets = [0]
        for n in num_clips_list:
            offsets.append(offsets[-1] + n)
        selected_features = (
            torch.cat([features[offsets[i] : offsets[i + 1]] for i in indices], dim=0) if indices else features[:0]
        )
        selected_clips = torch.tensor([num_clips_list[i] for i in indices], dtype=torch.long)
        return {
            "input_features": selected_features,
            "audio_num_clips": selected_clips,
        }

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
            raise ValueError("Audex encoder graphs use no capture axes")
        if path != _AUDIO_PATH:
            raise ValueError(f"Unknown Audex encoder graph path: {path!r}")
        clip_tokens = self._audio_clip_output_tokens()
        if token_budget <= 0 or token_budget % clip_tokens != 0:
            raise ValueError(
                f"Audex encoder graph token_budget ({token_budget}) must be a positive multiple of {clip_tokens}"
            )
        num_clips = token_budget // clip_tokens
        tower_cfg = getattr(self.audio_tower, "config", None)
        mel_bins = int(getattr(tower_cfg, "num_mel_bins", 128))
        mel_frames = int(getattr(tower_cfg, "max_source_positions", 1500)) * 2
        param = next(self.audio_tower.parameters())
        values = {
            "input_features": torch.zeros((num_clips, mel_bins, mel_frames), device=device, dtype=param.dtype),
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
        features = self._flatten_audio_features(mm_kwargs["input_features"])
        param = next(self.audio_tower.parameters())
        return EncoderCudaGraphReplayBuffers(values={"input_features": features.to(dtype=param.dtype)})

    def encoder_cudagraph_forward(self, inputs: dict[str, torch.Tensor], path: str = "default") -> torch.Tensor:
        del path
        hidden = self.audio_tower(input_features=inputs["input_features"], return_dict=True).last_hidden_state
        projected = self.audio_projector(hidden)
        return projected.reshape(-1, projected.shape[-1])

    def encoder_eager_forward(self, mm_kwargs: dict[str, Any], path: str = "default") -> torch.Tensor:
        del path
        features = self._flatten_audio_features(mm_kwargs["input_features"])
        projected = self._encode_clips(features)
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
        scatter_output_slices(output, indices, per_item_out_tokens, dest, clone)
