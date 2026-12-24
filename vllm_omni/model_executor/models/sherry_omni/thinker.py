# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Use native Qwen4 hybrid model state for both audio and text prefill."""

from contextlib import contextmanager
from copy import copy

import torch
from vllm.config import EngramConfig, set_current_vllm_config
from vllm.model_executor.models.interfaces import SupportsMultiModal, _require_is_multimodal
from vllm.model_executor.models.utils import _merge_multimodal_embeddings
from vllm.models.qwen4_exp import Qwen4ExpForCausalLM
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState

from .acoustic import SherryAcousticTower
from .processor import AUDIO_PAD, SherryDummyInputs, SherryInfo, SherryProcessor


@contextmanager
def backbone_config(config):
    """Select Qwen4's host embedding implementation only during its construction."""
    if not getattr(config.model_config.hf_text_config, "ple_layer_ids", None):
        raise ValueError("SherryOmni requires Qwen4 PLE layers")
    nested = copy(config)
    # SherryOmni keeps the table on the host. Don't register a new core architecture
    # or change other stages' configuration. Qwen4 reads the ambient config.
    nested.engram_config = EngramConfig(cpu_offload=True, dp_shared_memory=False)
    nested.engram_config.verify_parallel_config(config.parallel_config)
    with set_current_vllm_config(nested):
        yield nested


class SherryModelState(OmniModelState, Qwen4ExpForCausalLM.get_model_state_cls()):
    """Chain Omni lifecycle hooks through Qwen4's platform-specific PLE and hybrid state."""


@MULTIMODAL_REGISTRY.register_processor(SherryProcessor, info=SherryInfo, dummy_inputs=SherryDummyInputs)
class SherryThinker(Qwen4ExpForCausalLM, SupportsMultiModal):
    @staticmethod
    def get_model_state_cls():
        return SherryModelState

    def __init__(self, *, vllm_config, prefix=""):
        with backbone_config(vllm_config) as backbone:
            super().__init__(vllm_config=backbone, prefix=prefix)
        self.acoustic = SherryAcousticTower(vllm_config.model_config.hf_config.acoustic_config)

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        *,
        model_intermediate_buffer=None,
        runtime_additional_information=None,
        seq_token_counts=None,
        **kwargs,
    ):
        # Consume Omni's per-request metadata here. Qwen4 needs the remaining
        # runner inputs, including query_start_loc and ngram_context.
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

    @classmethod
    def get_placeholder_str(cls, modality, i):
        if modality != "audio":
            raise ValueError(f"Unsupported modality: {modality}")
        return AUDIO_PAD

    def embed_multimodal(self, **kwargs):
        if "audio_features" not in kwargs:
            return []
        return self.acoustic(kwargs["audio_features"], kwargs["audio_mask"])

    def load_weights(self, weights):
        acoustic = {}

        def language_weights():
            for name, tensor in weights:
                if name.startswith(("model.", "lm_head.")):
                    yield name, tensor
                elif name.startswith(("encoder.", "projector.")):
                    acoustic[name] = tensor
                elif not name.startswith(("talker.", "code2wav.", "speech_embedding.")):
                    raise ValueError(f"Unknown Sherry weight: {name}")

        loaded = super().load_weights(language_weights())
        self.acoustic.load_state_dict(acoustic, strict=True)
        loaded.update(f"acoustic.{name}" for name, _ in self.acoustic.named_parameters())
        return loaded

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Audio pads are in-vocabulary. Preserve their raw IDs for PLE even
        # when only part of an utterance is scheduled in the current chunk.
        text = super().embed_input_ids(input_ids)
        if multimodal_embeddings is None or not len(multimodal_embeddings):
            return text
        return _merge_multimodal_embeddings(
            inputs_embeds=text,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=_require_is_multimodal(is_multimodal),
        )
