# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen-Audio-3.1-Jev-Tiny pooling model for vLLM-Omni.

The model runs the audio encoder and adaptor, splices the adapted audio
embeddings into the token stream, executes the Qwen3.5 dense backbone, and
applies the checkpoint's choice / noul / score decision heads to the hidden
state at the ``<decide>`` marker position. It is a pooling model
(``runner: pooling``, task ``token_classify``) that returns one logits vector
per request.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional as F
from vllm.config import VllmConfig
from vllm.model_executor.layers.pooler import Pooler
from vllm.model_executor.layers.pooler.common import PoolingParamsUpdate
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid, MultiModalEmbeddings, SupportsMultiModal
from vllm.model_executor.models.interfaces_base import default_pooling_type
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLMBase, Qwen3_5Model
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.tasks import PoolingTask
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.v1.pool.metadata import PoolingMetadata

from vllm_omni.model_executor.models.qwen_audio_jev.audio import (
    JevAudioAdaptor,
    JevTinyAudioEncoder,
)
from vllm_omni.model_executor.models.qwen_audio_jev.processing import (
    DECISION_SPEC_KEY,
    DECISION_TOKEN,
    JevDummyInputsBuilder,
    JevMultiModalProcessor,
    JevProcessingInfo,
)

_TASK_NAMES = ("choice", "noul", "score")


class JevDecisionHeads(nn.Module):
    """The checkpoint's three decision projections."""

    def __init__(self, hidden_size: int, max_choice_options: int, max_score_levels: int) -> None:
        super().__init__()
        self.choice = nn.Linear(hidden_size, max_choice_options)
        self.noul = nn.Linear(hidden_size, 1)
        self.score = nn.Linear(hidden_size, max_score_levels)


class JevDecisionPooler(Pooler):
    """Apply the decision heads at each request's ``<decide>`` marker."""

    def __init__(
        self,
        hidden_size: int,
        max_choice_options: int,
        max_score_levels: int,
        decide_token_id: int,
    ) -> None:
        super().__init__()
        self.heads = JevDecisionHeads(hidden_size, max_choice_options, max_score_levels)
        self.decide_token_id = int(decide_token_id)

    def get_supported_tasks(self) -> set[PoolingTask]:
        return {"token_classify"}

    def get_pooling_updates(self, task: PoolingTask) -> PoolingParamsUpdate:
        if task != "token_classify":
            raise ValueError(f"Qwen-Audio-3.1-Jev supports only token_classify, got {task!r}")
        return PoolingParamsUpdate(requires_token_ids=True)

    def _decision_spec(self, pooling_metadata: PoolingMetadata, index: int) -> tuple[str, int] | None:
        params = pooling_metadata.pooling_params[index]
        extra = getattr(params, "extra_kwargs", None)
        if not isinstance(extra, Mapping):
            return None
        spec = extra.get(DECISION_SPEC_KEY)
        if not isinstance(spec, Mapping):
            return None
        task = spec.get("task")
        num_options = spec.get("num_options")
        if task not in _TASK_NAMES or not isinstance(num_options, int) or isinstance(num_options, bool):
            return None
        if task == "choice":
            if not 2 <= num_options <= self.heads.choice.out_features:
                return None
        elif task == "score":
            if not 2 <= num_options <= self.heads.score.out_features:
                return None
        elif num_options != 1:
            return None
        return task, num_options

    def forward(self, hidden_states: torch.Tensor, pooling_metadata: PoolingMetadata) -> list[torch.Tensor]:
        cursor = pooling_metadata.get_pooling_cursor()
        if cursor.is_partial_prefill():
            raise RuntimeError(
                "Qwen-Audio-3.1-Jev is a single-pass pooling model: each decision prompt must run in one "
                "prefill step (enable_chunked_prefill=False and max_num_batched_tokens >= max_model_len)"
            )
        token_ids = pooling_metadata.prompt_token_ids_cpu
        if token_ids is None:
            token_ids = pooling_metadata.prompt_token_ids
        chunks = torch.split(hidden_states, cursor.num_scheduled_tokens_cpu.tolist())
        outputs: list[torch.Tensor] = []
        for index, hidden in enumerate(chunks):
            spec = self._decision_spec(pooling_metadata, index)
            if spec is None or token_ids is None:
                outputs.append(hidden.new_empty(0))
                continue
            row = token_ids[index]
            if not isinstance(row, torch.Tensor):
                row = torch.tensor(row, dtype=torch.long)
            ids = row[: hidden.shape[0]]
            markers = (ids == self.decide_token_id).nonzero(as_tuple=True)[0]
            if markers.numel() != 1:
                outputs.append(hidden.new_empty(0))
                continue
            marker = hidden[int(markers[0].item())].to(self.heads.choice.weight.dtype)
            task, num_options = spec
            if task == "choice":
                head = self.heads.choice
                logits = F.linear(marker, head.weight, head.bias)[:num_options]
            elif task == "score":
                head = self.heads.score
                logits = F.linear(marker, head.weight, head.bias)[:num_options]
            else:
                head = self.heads.noul
                logits = F.linear(marker, head.weight, head.bias)
            outputs.append(logits.to(torch.float32))
        return outputs


@default_pooling_type(tok_pooling_type="ALL")
@MULTIMODAL_REGISTRY.register_processor(
    JevMultiModalProcessor,
    info=JevProcessingInfo,
    dummy_inputs=JevDummyInputsBuilder,
)
class JevForAudioDecision(nn.Module, SupportsMultiModal, HasInnerState, IsHybrid):
    """Complete Qwen-Audio-3.1-Jev-Tiny model as a vLLM pooling model."""

    is_pooling_model: ClassVar[bool] = True
    supports_multimodal: ClassVar[Any] = True
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"jev_decision_head.": "pooler.heads."})

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        model_config = vllm_config.model_config
        config = model_config.hf_config
        if getattr(config, "model_type", None) != "qwen_audio_jev":
            model_type = getattr(config, "model_type", None)
            raise TypeError(f"JevForAudioDecision expects a qwen_audio_jev config, got model_type={model_type!r}")
        if getattr(config, "variant", "tiny") != "tiny":
            raise ValueError(
                "JevForAudioDecision only supports the Qwen-Audio-3.1-Jev-Tiny checkpoint; "
                f"got variant={getattr(config, 'variant', None)!r}"
            )
        parallel_config = vllm_config.parallel_config
        if parallel_config.tensor_parallel_size != 1 or parallel_config.pipeline_parallel_size != 1:
            raise ValueError(
                "Qwen-Audio-3.1-Jev-Tiny supports a single GPU per stage: "
                "set tensor_parallel_size=1 and pipeline_parallel_size=1"
            )
        scheduler_config = vllm_config.scheduler_config
        if scheduler_config.enable_chunked_prefill:
            raise ValueError("Qwen-Audio-3.1-Jev requires enable_chunked_prefill=False")
        if scheduler_config.max_num_batched_tokens < model_config.max_model_len:
            raise ValueError("Qwen-Audio-3.1-Jev requires max_num_batched_tokens >= max_model_len")

        self.config = config
        self.model_config = model_config
        self.audio_config = config.audio_config
        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_encoder = JevTinyAudioEncoder(config.audio_config)
            self.audio_adaptor = JevAudioAdaptor(config.audio_config, config.hidden_size)
        self.language_model = Qwen3_5Model(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model"))
        decide_token_id = self._required_token_id(vllm_config, DECISION_TOKEN)
        self.pooler = JevDecisionPooler(
            config.hidden_size,
            config.max_choice_options,
            config.max_score_levels,
            decide_token_id,
        )

    @staticmethod
    def _required_token_id(vllm_config: VllmConfig, token: str) -> int:
        tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
        token_id = tokenizer.get_vocab().get(token)
        if token_id is None:
            raise ValueError(f"The Qwen-Audio-3.1-Jev tokenizer is missing the trained token {token!r}")
        return int(token_id)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig) -> tuple[torch.dtype, ...]:
        return Qwen3_5ForCausalLMBase.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig) -> Any:
        return Qwen3_5ForCausalLMBase.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls) -> Any:
        return Qwen3_5ForCausalLMBase.get_mamba_state_copy_func()

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.embed_tokens

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self.language_model.embed_input_ids(input_ids)
        if not multimodal_embeddings:
            return inputs_embeds
        if is_multimodal is None:
            raise ValueError("Qwen-Audio-3.1-Jev needs is_multimodal to merge audio embeddings")
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    @staticmethod
    def _unpack_audio_batch(
        input_features: Any,
        feature_lengths: Any,
    ) -> tuple[list[torch.Tensor], list[int]]:
        if isinstance(input_features, torch.Tensor):
            items = [input_features[index] for index in range(input_features.shape[0])]
        elif isinstance(input_features, (list, tuple)):
            items = [torch.as_tensor(item) for item in input_features]
        else:
            raise TypeError(f"Unsupported input_features type {type(input_features).__name__}")
        if feature_lengths is None:
            lengths = [int(item.shape[0]) for item in items]
        elif isinstance(feature_lengths, torch.Tensor):
            lengths = [int(value) for value in feature_lengths.reshape(-1).tolist()]
        else:
            lengths = [int(torch.as_tensor(value).reshape(-1)[0]) for value in feature_lengths]
        if len(lengths) != len(items):
            raise ValueError(f"Got {len(lengths)} audio feature lengths for {len(items)} audio items")
        return items, lengths

    def encode_audio(self, features: torch.Tensor) -> torch.Tensor:
        """Encode ``[frames, mel_bins]`` mel features into ``[tokens, hidden]`` embeddings."""
        window_size = int(self.audio_config["window_size"])
        total_frames = int(features.shape[0])
        if total_frames < 1:
            raise ValueError("Audio item has no mel frames")
        parameter = self.audio_encoder.conv1.conv.weight
        parts: list[torch.Tensor] = []
        for start in range(0, total_frames, window_size):
            chunk = features[start : start + window_size].to(device=parameter.device, dtype=parameter.dtype)
            speech = chunk.unsqueeze(0)
            lengths = torch.tensor([speech.shape[1]], device=parameter.device, dtype=torch.long)
            encoded, encoded_lengths = self.audio_encoder(speech, lengths)
            adapted, _ = self.audio_adaptor(encoded, encoded_lengths)
            parts.append(adapted[0])
        return torch.cat(parts, dim=0)

    def embed_multimodal(self, **kwargs: object) -> tuple[torch.Tensor, ...]:
        input_features = kwargs.pop("input_features", None)
        feature_lengths = kwargs.pop("feature_lengths", None)
        kwargs.pop("audio_token_counts", None)
        if kwargs:
            raise ValueError(f"Unexpected multimodal arguments for Qwen-Audio-3.1-Jev: {sorted(kwargs)}")
        if input_features is None:
            return ()
        items, lengths = self._unpack_audio_batch(input_features, feature_lengths)
        embeddings: list[torch.Tensor] = []
        for features, length in zip(items, lengths, strict=True):
            if length < 1:
                raise ValueError("Audio item produced no mel frames")
            if length > features.shape[0]:
                raise ValueError(f"Audio feature length {length} exceeds padded frames {features.shape[0]}")
            embeddings.append(self.encode_audio(features[:length]))
        return tuple(embeddings)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        del kwargs
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Qwen-Audio-3.1-Jev needs input_ids or inputs_embeds")
            inputs_embeds = self.embed_input_ids(input_ids)
        return self.language_model(
            input_ids=None,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


__all__ = [
    "JevDecisionHeads",
    "JevDecisionPooler",
    "JevForAudioDecision",
]
