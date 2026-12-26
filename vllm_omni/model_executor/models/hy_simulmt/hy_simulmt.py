# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Hy-SimulMT audio tower and native Hunyuan V3 decoder."""

from collections.abc import Iterable, Mapping
from typing import cast

import torch
from torch import nn
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
from vllm.config import ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.inputs import TokensPrompt
from vllm.model_executor.models.hy_v3 import HYV3ForCausalLM
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    StreamingTranscriptionPostProcessor,
    SupportsMultiModal,
    SupportsPP,
    SupportsTranscription,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.tokenizers import cached_tokenizer_from_config

from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import Qwen3OmniMoeAudioEncoder

from .audio import FrameStackAdapter, audio_token_count
from .processing import (
    AUDIO_PLACEHOLDER,
    AUDIO_SLOT,
    HySimulMTDummyInputsBuilder,
    HySimulMTMultiModalProcessor,
    HySimulMTProcessingInfo,
)

_TARGETS = {"en": "zh", "zh": "en"}
_INSTRUCTIONS = {
    "en": "把这段语音翻译成英文，要全部输出，不要分块。",
    "zh": "把这段语音翻译成中文，要全部输出，不要分块。",
}
_THINK_PREFIX = "<think></think>"


class HySimulMTStreamingPostProcessor(StreamingTranscriptionPostProcessor):
    def __init__(self) -> None:
        self.pending = ""
        self.at_start = True

    def process_delta(self, text_delta: str, finished: bool) -> str:
        if not self.at_start:
            return text_delta
        self.pending += text_delta
        if not finished and _THINK_PREFIX.startswith(self.pending):
            return ""
        self.at_start = False
        return self.pending.removeprefix(_THINK_PREFIX)


@MULTIMODAL_REGISTRY.register_processor(
    HySimulMTMultiModalProcessor, info=HySimulMTProcessingInfo, dummy_inputs=HySimulMTDummyInputsBuilder
)
class HYV3SpeechForCausalLM(nn.Module, SupportsMultiModal, SupportsPP, SupportsTranscription):
    requires_full_prefix_cached_hidden_states = False
    uses_native_kv_cache_only = True
    omni_pooler_payload_include_hidden = False

    supported_languages: Mapping[str, str] = {"en": "English", "zh": "Chinese"}

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "audio_tower.speech_encoder.": "audio_encoder.",
            "audio_tower.speech_adapter.": "audio_adapter.",
            "model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if vllm_config.quant_config is not None:
            raise ValueError("Hy-SimulMT requires the unquantized checkpoint")
        config = vllm_config.model_config.hf_config
        self.audio_config = config.audio_config
        with self._mark_tower_model(vllm_config, "audio"):
            audio = self.audio_config
            self.audio_encoder = Qwen3OmniMoeAudioEncoder(
                Qwen3OmniMoeAudioEncoderConfig(**audio),
                prefix=maybe_prefix(prefix, "audio_encoder"),
            )
            self.audio_adapter = FrameStackAdapter(audio["encoder_dim"], audio["llm_dim"], audio["fsk_size"])

        with self._mark_language_model(vllm_config):
            self.language_model = HYV3ForCausalLM(
                vllm_config=vllm_config.with_hf_config(config, architectures=["HYV3ForCausalLM"]),
                prefix=maybe_prefix(prefix, "language_model"),
            )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    @classmethod
    def get_placeholder_str(cls, modality: str, index: int) -> str:
        if modality == "audio":
            return AUDIO_PLACEHOLDER
        raise ValueError(f"Hy-SimulMT does not support {modality} inputs")

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        mels = cast(torch.Tensor | list[torch.Tensor] | None, kwargs.get("audio_mel"))
        if mels is None:
            return ()
        weight = self.audio_encoder.conv2d1.weight
        embeddings = []
        for mel in mels:
            frames = mel.shape[-1]
            metadata = self.audio_encoder.prepare_encoder_metadata([frames])
            encoded = self.audio_encoder.forward_with_encoder_metadata(mel.to(weight), metadata)
            embedding = self.audio_adapter(encoded)
            expected = audio_token_count(frames, self.audio_config)
            if embedding.shape[0] != expected:
                raise RuntimeError(f"Hy-SimulMT produced {embedding.shape[0]} audio embeddings, expected {expected}")
            embeddings.append(embedding)
        return embeddings

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.language_model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model", tower_model=["audio_encoder", "audio_adapter"]
        )

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.language_model.get_expert_mapping()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(weights, mapper=self.hf_to_vllm_mapper)

    @classmethod
    def get_speech_to_text_config(cls, model_config: ModelConfig, task_type: str) -> SpeechToTextConfig:
        audio = model_config.hf_config.audio_config
        return SpeechToTextConfig(
            sample_rate=audio["sample_rate"],
            max_audio_clip_s=audio["max_samples"] // audio["sample_rate"],
            min_energy_split_window_size=None,
        )

    @classmethod
    def validate_language(cls, language: str | None) -> str:
        if language is None or language not in _TARGETS:
            raise ValueError("Hy-SimulMT requires source language 'en' or 'zh'")
        return language

    @classmethod
    def get_generation_prompt(cls, stt_params: SpeechToTextParams) -> TokensPrompt:
        source = cls.validate_language(stt_params.language)
        target = _TARGETS[source]
        if stt_params.task_type == "translate" and target != "en":
            raise ValueError("The translation endpoint targets English. Use /v1/audio/transcriptions for language='en'")
        if stt_params.to_language and stt_params.to_language != target:
            raise ValueError(f"Hy-SimulMT translates language='{source}' to '{target}'")
        audio = stt_params.model_config.hf_config.audio_config
        if not 0 < len(stt_params.audio) <= audio["max_samples"]:
            raise ValueError(
                f"Hy-SimulMT requires nonempty audio of at most {audio['max_samples'] / audio['sample_rate']:g} seconds"
            )
        context = stt_params.request_prompt
        if AUDIO_SLOT in context:
            raise ValueError("Hy-SimulMT context cannot contain the audio placeholder")
        tokenizer = cached_tokenizer_from_config(stt_params.model_config)
        token_ids = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _INSTRUCTIONS[target] + context},
                        {"type": "audio"},
                    ],
                }
            ],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
        )
        return TokensPrompt(prompt_token_ids=token_ids, multi_modal_data={"audio": stt_params.audio})

    @classmethod
    def post_process_output(cls, text: str, model_config: ModelConfig | None = None) -> str:
        return text.removeprefix(_THINK_PREFIX)

    @classmethod
    def get_streaming_post_processor_cls(cls) -> type[StreamingTranscriptionPostProcessor]:
        return HySimulMTStreamingPostProcessor
