# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Alpamayo 2 Super reasoning stage: Qwen3-VL chain-of-thought up to the trajectory.

The Qwen3-VL decoder runs natively in vLLM and generates the driving
reasoning. When it emits ``<|traj_future_start|>``, the next forward writes
that token's KV and ``compute_logits`` forces ``<|traj_future_end|>``, so the
request stops with its prefix complete. The request's KV is then handed to the
expert stage (``Alpamayo2SuperPipeline``) with the prefix length and the
trigger token's M-RoPE position as KV-transfer metadata.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
    Qwen3VLProcessor,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_omni.model_executor.models.alpamayo2_common.trajectory_stage import Alpamayo2TrajectoryStageMixin


class Alpamayo2SuperProcessingInfo(Qwen3VLProcessingInfo):
    """Resize camera frames to the pixel budget the checkpoint was trained with."""

    def get_hf_processor(self, **kwargs: object) -> Qwen3VLProcessor:
        config = self.get_hf_config()
        return self.ctx.get_hf_processor(
            Qwen3VLProcessor,
            min_pixels=config.min_pixels,
            max_pixels=config.max_pixels,
            **kwargs,
        )


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Alpamayo2SuperProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Alpamayo2SuperPolicyForConditionalGeneration(Alpamayo2TrajectoryStageMixin, Qwen3VLForConditionalGeneration):
    """Reasoning stage of the Alpamayo 2 Super policy.

    Every request is a trajectory request: it must end with
    ``<|traj_future_start|>``, so text EOS and the trajectory vocabulary are
    never sampled. The request stops on ``<|traj_future_end|>``.
    """

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        vlm_weights: list[tuple[str, torch.Tensor]] = []
        for name, weight in weights:
            if name.startswith("vlm."):
                vlm_weights.append((name.removeprefix("vlm."), weight))
            elif not name.startswith("expert."):  # the expert stage loads expert.*
                raise ValueError(f"Unexpected Alpamayo 2 Super weight {name!r}: expected a 'vlm.' or 'expert.' prefix")
        return super().load_weights(vlm_weights)
