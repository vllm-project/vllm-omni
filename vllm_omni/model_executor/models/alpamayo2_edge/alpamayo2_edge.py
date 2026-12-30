# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Alpamayo 2 Edge reasoning stage: Cosmos3-Edge chain-of-thought up to the trajectory.

The Cosmos3-Edge decoder runs natively in vLLM and generates the driving
reasoning; ``Alpamayo2TrajectoryStageMixin`` ends each request at
``<|traj_future_start|>`` and hands its KV prefix to the expert stage
(``Alpamayo2EdgePipeline``).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import regex as re
import torch
from transformers import ProcessorMixin
from vllm.model_executor.models.cosmos3_edge import (
    Cosmos3EdgeDummyInputsBuilder,
    Cosmos3EdgeForConditionalGeneration,
    Cosmos3EdgeMultiModalProcessor,
    Cosmos3EdgeProcessingInfo,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_omni.model_executor.models.alpamayo2_common.trajectory_stage import Alpamayo2TrajectoryStageMixin
from vllm_omni.model_executor.models.alpamayo2_edge.configuration_alpamayo2_edge import Alpamayo2EdgeConfig
from vllm_omni.model_executor.models.alpamayo2_edge.processing import CAMERA_PIXEL_BOUNDS


class Alpamayo2EdgeProcessingInfo(Cosmos3EdgeProcessingInfo):
    """Keep the size of frames the prompt builder resized to their camera's pixel budget."""

    def get_hf_config(self) -> Alpamayo2EdgeConfig:
        return self.ctx.get_hf_config(Alpamayo2EdgeConfig)

    def get_hf_processor(self, **kwargs: object) -> ProcessorMixin:
        processor = super().get_hf_processor(**kwargs)
        processor.image_processor.size = {
            "shortest_edge": min(low for low, _ in CAMERA_PIXEL_BOUNDS.values()),
            "longest_edge": max(high for _, high in CAMERA_PIXEL_BOUNDS.values()),
        }
        return processor


@MULTIMODAL_REGISTRY.register_processor(
    Cosmos3EdgeMultiModalProcessor,
    info=Alpamayo2EdgeProcessingInfo,
    dummy_inputs=Cosmos3EdgeDummyInputsBuilder,
)
class Alpamayo2EdgePolicyForConditionalGeneration(Alpamayo2TrajectoryStageMixin, Cosmos3EdgeForConditionalGeneration):
    """Reasoning stage of the Alpamayo 2 Edge policy."""

    hf_to_vllm_mapper = (
        WeightsMapper(
            orig_to_new_regex={
                re.compile(r"^vlm\.model\.language_model\.(layers\.\d+\.mlp\.)fc1\."): r"\1up_proj.",
                re.compile(r"^vlm\.model\.language_model\.(layers\.\d+\.mlp\.)fc2\."): r"\1down_proj.",
                re.compile(r"^vlm\.model\.language_model\."): "",
            },
            orig_to_new_prefix={
                "vlm.model.visual.": "visual.encoder.",
                "vlm.model.projector.": "visual.projector.",
                "vlm.lm_head.": "language_model.lm_head.",
            },
        )
        | Cosmos3EdgeForConditionalGeneration.hf_to_vllm_mapper
    )
    allow_patterns_overrides = ["*.safetensors"]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def vlm_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                if name.startswith("vlm."):
                    yield name, weight
                elif not name.startswith("expert."):
                    raise ValueError(
                        f"Unexpected Alpamayo 2 Edge weight {name!r}: expected a 'vlm.' or 'expert.' prefix"
                    )

        return super().load_weights(vlm_weights())
