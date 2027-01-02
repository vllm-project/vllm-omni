# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 The vLLM-Omni team.
# Copyright 2024 ANT Group and the HuggingFace Inc. team. All rights reserved.
# Adapted from Ming repository modeling_bailingmm2.py
# https://github.com/inclusionAI/Ming
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ming-flash-omni-2.0 thinker / image-gen wrapper.

This class is the multimodal-registered entry point for Ming stages that
share the thinker's backbone: comprehension / text generation (`thinker`)
and diffusion conditioning for image generation (`imagegen`, not yet
implemented).

The talker deliberately lives elsewhere. Upstream Ming hands text (not
hidden states) from the thinker to the talker, and the talker then
tokenises that string with its own Qwen2 tokenizer and runs an entirely
self-contained LLM + CFM + AudioVAE pipeline. Because it has no
multimodal inputs, it belongs in the non-MM-registered
`MingFlashOmniTalkerForConditionalGeneration` — routing it through
this wrapper would force it through vLLM's multimodal preprocess path
and trigger a hidden-size mismatch between the outer Ming config
(4096, thinker's LLM) and the talker's Qwen2 backbone (896).
"""

from collections.abc import Iterable

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import (
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.utils import (
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors

from vllm_omni.model_executor.custom_process_mixin import CustomProcessMixin
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.model_executor.models.utils import add_prefix_to_loaded_weights
from vllm_omni.transformers_utils.configs.ming_flash_omni import (
    BailingMM2Config,
    MingFlashOmniConfig,
)

from .ming_flash_omni_thinker import (
    MingFlashOmniThinkerDummyInputsBuilder,
    MingFlashOmniThinkerForConditionalGeneration,
    MingFlashOmniThinkerMultiModalProcessor,
    MingFlashOmniThinkerProcessingInfo,
)

logger = init_logger(__name__)


@MULTIMODAL_REGISTRY.register_processor(
    MingFlashOmniThinkerMultiModalProcessor,
    info=MingFlashOmniThinkerProcessingInfo,
    dummy_inputs=MingFlashOmniThinkerDummyInputsBuilder,
)
class MingFlashOmniForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    SupportsMRoPE,
    CustomProcessMixin,
):
    """Ming-flash-omni-2.0 thinker + image-gen wrapper."""

    supports_multimodal = True
    requires_raw_input_tokens: bool = True

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        return MingFlashOmniThinkerForConditionalGeneration.get_placeholder_str(modality, i)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.have_multimodal_outputs = True
        self.has_preprocess = False
        self.has_postprocess = False

        config = vllm_config.model_config.hf_config
        self.config = config
        self.model_stage = vllm_config.model_config.model_stage

        if self.model_stage == "talker":
            raise ValueError(
                "MingFlashOmniForConditionalGeneration does not support "
                "model_stage='talker'. Use "
                "model_arch='MingFlashOmniTalkerForConditionalGeneration' "
                "directly — the talker has a self-contained LLM that "
                "tokenises text itself and does not need the multimodal "
                "preprocess path. See vllm_omni/deploy/ming_flash_omni.yaml "
                "stage 1 and vllm_omni/deploy/ming_flash_omni_tts.yaml."
            )

        if self.model_stage == "thinker":
            if isinstance(config, MingFlashOmniConfig):
                thinker_config: BailingMM2Config = config.thinker_config
            else:
                thinker_config: BailingMM2Config = config

            thinker_vllm_config = vllm_config.with_hf_config(
                thinker_config, architectures=["MingFlashOmniThinkerForConditionalGeneration"]
            )
            self.thinker = init_vllm_registered_model(
                vllm_config=thinker_vllm_config,
                prefix=maybe_prefix(prefix, "thinker"),
                architectures=["MingFlashOmniThinkerForConditionalGeneration"],
            )
            self.model = self.thinker
            self.make_empty_intermediate_tensors = self.thinker.make_empty_intermediate_tensors

        elif self.model_stage == "imagegen":
            # Image generation is a separate diffusion stage; it does not run
            # through this AR wrapper. See
            # `vllm_omni/diffusion/models/ming_flash_omni/pipeline_ming_imagegen.py`
            # and `model_arch: MingImagePipeline` in the deploy YAML.
            raise NotImplementedError(
                "Image generation stage is not implemented in this AR wrapper. "
                "Use the DIFFUSION execution_type with model_arch: MingImagePipeline "
                "for the imagegen stage (see vllm_omni/deploy/ming_flash_omni_image.yaml)."
            )

        else:
            raise ValueError(
                f"Invalid model_stage: {self.model_stage!r}. Must be one of: 'thinker', 'imagegen'. "
                f"For the talker stage, use MingFlashOmniTalkerForConditionalGeneration directly. "
                f"For image generation use stage_type: diffusion with model_arch: MingImagePipeline."
            )

    def get_language_model(self) -> "nn.Module":
        """Return the language model for upstream MoE detection."""
        if hasattr(self.model, "get_language_model"):
            return self.model.get_language_model()
        return self.model

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> OmniOutput:
        return self.model.forward(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        sampling_metadata=None,
    ) -> torch.Tensor | None:
        if hasattr(self.model, "compute_logits"):
            return self.model.compute_logits(hidden_states, sampling_metadata)
        return None

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata,
    ):
        if hasattr(self.model, "sample"):
            return self.model.sample(logits, sampling_metadata)
        return None

    def get_mrope_input_positions(self, *args, **kwargs):
        if hasattr(self.model, "get_mrope_input_positions"):
            return self.model.get_mrope_input_positions(*args, **kwargs)
        raise NotImplementedError("get_mrope_input_positions not available on current stage")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded_weights: set[str] = set()
        thinker_weights: list[tuple[str, torch.Tensor]] = []

        for name, value in weights:
            if name.startswith("thinker."):
                thinker_weights.append((name, value))
            elif name.startswith("imagegen."):
                # Imagegen weights are loaded by MingImagePipeline (diffusion
                # stage) from its own checkpoint subfolders; silently drop
                # them here so the AR wrapper does not try to load them.
                continue
            elif name.startswith("talker."):
                # Talker weights are loaded by
                # MingFlashOmniTalkerForConditionalGeneration directly; drop.
                continue
            else:
                # Weights without prefix go to thinker by default
                thinker_weights.append((name, value))

        if self.model_stage == "thinker" and thinker_weights:
            stripped = ((name.removeprefix("thinker."), value) for name, value in thinker_weights)
            thinker_loaded = self.thinker.load_weights(stripped)
            thinker_loaded = add_prefix_to_loaded_weights(thinker_loaded, "thinker")
            loaded_weights.update(thinker_loaded)

            # ``query_tokens_dict.*`` parameters are pre-loaded inside
            # ``MingFlashOmniThinker.__init__`` from
            # ``<model>/mlp/model.safetensors`` (not the main shard index),
            # so vllm's default loader does not see them via the standard
            # ``load_weights`` path. Report them as loaded here to satisfy the
            # post-load completeness check.
            query_tokens_module = getattr(self.thinker, "query_tokens_dict", None)
            if query_tokens_module is not None:
                for scale_name, _param in query_tokens_module.items():
                    loaded_weights.add(f"thinker.query_tokens_dict.{scale_name}")

        return loaded_weights

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="thinker.language_model",
            connector=["thinker.linear_proj.", "thinker.linear_proj_audio."],
            tower_model=["thinker.vision.", "thinker.audio."],
        )

    @property
    def sampler(self):
        return getattr(self.model, "sampler", None)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        *,
        is_multimodal=None,
    ) -> torch.Tensor:
        return self.model.embed_input_ids(
            input_ids,
            multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def embed_multimodal(self, **kwargs):
        return self.model.embed_multimodal(**kwargs)
