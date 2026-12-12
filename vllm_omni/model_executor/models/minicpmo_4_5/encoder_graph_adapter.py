# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One-item encoder graph protocol for MiniCPM-o's model-owned encoders."""

from collections.abc import Callable
from copy import copy
from math import prod

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsEncoderCudaGraph
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)


class SingleItemEncoderAdapter(SupportsEncoderCudaGraph):
    """Treat one already-packed local batch as an indivisible manager item."""

    clone_outputs = False

    def __init__(
        self,
        output_shape: torch.Size,
        modalities: list[str],
        padding_logics: dict[str, Callable[[torch.Tensor, torch.Tensor], None]],
    ):
        self.tokens = prod(output_shape[:-1]) or 1
        self.out_hidden_size = output_shape[-1]
        self.modalities = modalities
        self.padding_logics = padding_logics

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        return EncoderCudaGraphConfig(
            modalities=self.modalities,
            buffer_keys=list(self.padding_logics),
            out_hidden_size=self.out_hidden_size,
            padding_logics=self.padding_logics,
        )

    def get_encoder_cudagraph_budget_range(self, vllm_config: VllmConfig) -> tuple[int, int]:
        return self.tokens, self.tokens

    def get_encoder_cudagraph_item_specs(self, mm_kwargs: dict[str, torch.Tensor]) -> list[EncoderItemSpec]:
        return [EncoderItemSpec(input_size=self.tokens, output_tokens=self.tokens)]

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, torch.Tensor], indices: list[int]
    ) -> dict[str, torch.Tensor]:
        assert indices == [0]
        return dict(mm_kwargs)

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, torch.Tensor],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        return EncoderCudaGraphReplayBuffers(mm_kwargs)

    def encoder_eager_forward(self, mm_kwargs: dict[str, torch.Tensor], path: str = "default") -> torch.Tensor:
        return self.encoder_cudagraph_forward(mm_kwargs, path)

    def postprocess_encoder_output(
        self,
        outputs: dict[str, torch.Tensor],
        indices: list[int],
        per_item_out_tokens: list[int],
        dest: dict[int, torch.Tensor] | list[torch.Tensor | None],
        clone: bool = False,
        batch_mm_kwargs: dict[str, torch.Tensor] | None = None,
    ) -> None:
        output = outputs["default"]
        # Owned outputs must survive the next write to the replay buffer.
        dest[0] = output.clone() if clone or self.clone_outputs else output


def make_single_item_encoder_manager(
    vllm_config: VllmConfig,
    device: torch.device,
    dtype: torch.dtype,
    adapter: SingleItemEncoderAdapter,
) -> EncoderCudaGraphManager:
    # Packing and placement are already done locally, so disable manager-level DP.
    config = copy(vllm_config)
    config.compilation_config = copy(config.compilation_config)
    config.compilation_config.encoder_cudagraph_token_budgets = [adapter.tokens]
    config.compilation_config.encoder_cudagraph_max_vision_items_per_batch = 1
    config.compilation_config.encoder_cudagraph_max_frames_per_batch = 0
    config.parallel_config = copy(config.parallel_config)
    config.parallel_config.tensor_parallel_size = 1
    return EncoderCudaGraphManager(config, device, dtype, adapter)
