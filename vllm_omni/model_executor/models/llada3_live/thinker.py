# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Greedy LLaDA3.0-Live Thinker using the native hybrid Bailing decoder."""

from collections.abc import Iterable

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3ForCausalLM
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix

from .audio import AudioEncoder, AudioProjector
from .session import apply_audio


class LLaDA3LiveForConditionalGeneration(nn.Module, HasInnerState, IsHybrid):
    has_preprocess = True
    has_postprocess = False
    uses_native_kv_cache_only = True
    requires_full_prefix_cached_hidden_states = False
    omni_pooler_payload_include_hidden = False
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"thinker.": ""})

    @staticmethod
    def _text_config(vllm_config: VllmConfig) -> VllmConfig:
        return vllm_config.with_hf_config(
            vllm_config.model_config.hf_config.text_config, architectures=["BailingMoeV3ForCausalLM"]
        )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self._parity = vllm_config.additional_config.get("llada_hf_kernels", False)
        self._graphs = self._parity and vllm_config.additional_config.get("llada_cuda_graphs", False)
        self._capacity = vllm_config.model_config.max_model_len if self._parity else None
        self._kernels = None
        self._split = None
        if self._parity and (
            not vllm_config.model_config.enforce_eager
            or vllm_config.scheduler_config.max_num_seqs != 1
            or vllm_config.parallel_config.tensor_parallel_size != 1
        ):
            raise ValueError("HF parity kernels require eager TP1 execution with max_num_seqs=1")
        self.audio_encoder = AudioEncoder(self.config.audio_config)
        self.multi_modal_projector = AudioProjector(self.config.audio_config)
        self.language_model = BailingMoeV3ForCausalLM(
            vllm_config=self._text_config(vllm_config), prefix=maybe_prefix(prefix, "language_model")
        )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Future-only convolutions belong exclusively to bidirectional draft passes.
        ar_weights = ((name, weight) for name, weight in weights if not name.endswith("_conv1d_right.weight"))
        return AutoWeightsLoader(self).load_weights(ar_weights, mapper=self.hf_to_vllm_mapper)

    @torch.inference_mode()
    def capture_auxiliary_graphs(self):
        if not self._graphs or self.audio_encoder.graphs is not None:
            return
        from vllm_omni.platforms import current_omni_platform

        if not current_omni_platform.is_cuda() or not self.audio_encoder.conv1.weight.is_cuda:
            return
        from .hf_kernels import ParityKernels
        from .thinker_graph import AudioGraphs

        self._kernels = ParityKernels(self.language_model, self._capacity)
        self._kernels.capture()
        self.audio_encoder.graphs = AudioGraphs(self.audio_encoder)

    def release_auxiliary_graphs(self):
        self.audio_encoder.graphs = None
        self._kernels = None

    def embed_input_ids(self, input_ids, **kwargs):
        return self.language_model.embed_input_ids(input_ids)

    def preprocess(self, input_ids, input_embeds=None, **info):
        embeds = self.embed_input_ids(input_ids) if input_embeds is None else input_embeds
        self._split = 0 if "llada_audio" in info else None
        if info["_omni_is_prefill"] and "llada_audio" in info:
            if self._parity and info["_omni_num_computed_tokens"] + len(input_ids) != info["_omni_prompt_len"]:
                return input_ids, embeds, {"request_error": "HF parity requires an unsplit input block"}
            self._split = info["llada_audio"]["prefix_length"]
            audio = info["llada_audio"]
            if "offset_from_end" in audio:
                audio = dict(audio, offset=info["_omni_prompt_len"] - audio["offset_from_end"])
            elif info["_omni_prompt_len"] != audio["prompt_length"]:
                return input_ids, embeds, {"request_error": "Unexpected streaming prompt length, check im_end commit"}
            embeds = apply_audio(
                self.audio_encoder,
                self.multi_modal_projector,
                embeds,
                audio,
                info["_omni_num_computed_tokens"],
            )
        return input_ids, embeds, {}

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        split, self._split = self._split, None
        if self._parity and split is not None:
            if self._kernels is None:
                from .hf_kernels import ParityKernels

                self._kernels = ParityKernels(self.language_model, self._capacity)
            return self._kernels(inputs_embeds, positions, split)
        return self.language_model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states):
        logits = self.language_model.compute_logits(hidden_states)
        if logits is not None:
            text = self.config.text_config
            logits[..., text.mask_token_id] = -torch.inf
            logits[..., text.self_spec_config["valid_vocab_size"] :] = -torch.inf
        return logits

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return BailingMoeV3ForCausalLM.get_mamba_state_shape_from_config(cls._text_config(vllm_config))

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        return BailingMoeV3ForCausalLM.get_mamba_state_dtype_from_config(cls._text_config(vllm_config))

    @classmethod
    def get_mamba_state_copy_func(cls):
        return BailingMoeV3ForCausalLM.get_mamba_state_copy_func()
