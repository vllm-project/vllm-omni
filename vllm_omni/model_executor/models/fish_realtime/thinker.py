# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fish Audio Realtime1-Mini-Thinker (``FishOmniModel``) for vLLM-Omni Model Runner V2.

Speech-in, text/tool-call-out reasoning model:
- Causal sliding-window RoPE audio encoder (``FishCausalAudioEncoder``, 32 layers,
  window ``[255, 0]``, ~13 audio tokens/s) supporting both packed offline encoding
  and 1.0 s incremental streaming via ``StreamingAudioEncoderCache`` (255-token ring KV)
- Native vLLM ``Qwen3_5MoeForCausalLM`` backbone (40 layers: 30 Gated DeltaNet +
  10 gated full GQA; 256 routed experts top-8 + 1 gated shared expert) with Drama 3's
  FlashInfer in-place GDN prefill kernel on CUDA-alike GPUs
- Optional 1-layer MTP drafter (``FishRealtimeThinkerMTP``) adapting Thinker's
  ``model.language_model.embed_tokens`` / ``lm_head`` / ``mtp.*`` (785 unfused expert
  tensors) onto upstream ``Qwen3_5MoeMTP``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MultiModalEmbeddings,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForCausalLM
from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MoeMTP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from vllm_omni.model_executor.models.fish_omni.configuration_fish_omni import FishOmniConfig

from .audio_encoder import FishCausalAudioEncoder, StreamingAudioEncoderCache
from .audio_frontend import get_feat_extract_output_lengths
from .processing import (
    FishRealtimeThinkerDummyInputsBuilder,
    FishRealtimeThinkerMultiModalProcessor,
    FishRealtimeThinkerProcessingInfo,
    get_fish_realtime_audio_placeholder,
)


def _maybe_install_flashinfer_gdn(model: nn.Module, vllm_config: VllmConfig) -> None:
    """Install FlashInfer in-place GDN prefill on CUDA-alike GPUs when compatible.

    Drama 3's in-place kernel tracks one state slot per request, so skip it when
    speculative decoding (MTP) or prefix caching is enabled and use vLLM's native
    Qwen3.5 GDN kernel instead.
    """
    if not current_platform.is_cuda_alike():
        return
    if vllm_config.speculative_config is not None or getattr(vllm_config.cache_config, "enable_prefix_caching", False):
        return
    for module in model.modules():
        if getattr(module, "enable_fused_gdn_decode", False):
            module.enable_fused_gdn_decode = False
    from vllm_omni.model_executor.models.fish_omni.gdn import install_drama3_gdn

    install_drama3_gdn(model)


def _filter_and_remap_thinker_mtp_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Map Realtime1-Mini-Thinker checkpoint weight names to ``Qwen3_5MoeMTP`` expectations.

    Thinker checkpoints store:
    - ``audio_encoder.*`` -> skip (not part of MTP drafter)
    - ``model.language_model.layers.*`` / ``model.language_model.norm.*`` -> skip
    - ``model.language_model.embed_tokens.weight`` -> ``model.embed_tokens.weight``
    - ``lm_head.weight`` -> ``lm_head.weight``
    - ``mtp.*`` (785 tensors including unfused ``mtp.layers.0.mlp.experts.{0..255}.*``) -> kept verbatim
    """
    for name, tensor in weights:
        if name.startswith("audio_encoder."):
            continue
        if name == "model.language_model.embed_tokens.weight":
            yield "model.embed_tokens.weight", tensor
        elif name == "lm_head.weight" or name.startswith("mtp."):
            yield name, tensor


class FishRealtimeThinkerMTP(Qwen3_5MoeMTP):
    """1-layer MTP drafter adapter for Fish Realtime1-Mini-Thinker checkpoints."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        hf_config = vllm_config.model_config.hf_config
        if isinstance(hf_config, FishOmniConfig):
            vllm_config = vllm_config.with_hf_config(
                hf_config.text_config,
                architectures=["Qwen3_5MoeMTP"],
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(_filter_and_remap_thinker_mtp_weights(weights))


@MULTIMODAL_REGISTRY.register_processor(
    FishRealtimeThinkerMultiModalProcessor,
    info=FishRealtimeThinkerProcessingInfo,
    dummy_inputs=FishRealtimeThinkerDummyInputsBuilder,
)
class FishRealtimeThinkerForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    HasInnerState,
    IsHybrid,
):
    """Causal audio encoder + native vLLM Qwen3.5-35B-A3B MoE thinker on MRv2."""

    requires_full_prefix_cached_hidden_states = False
    uses_native_kv_cache_only = True
    omni_pooler_payload_include_hidden = False

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "audio_encoder.": "audio_encoder.",
            "model.language_model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
            # MTP draft weights are loaded by the separate MTP draft model when enabled.
            "mtp.": None,
        }
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str:
        return get_fish_realtime_audio_placeholder(modality, i)

    @staticmethod
    def _text_vllm_config(vllm_config: VllmConfig) -> VllmConfig:
        root_config: FishOmniConfig = vllm_config.model_config.hf_config  # type: ignore[assignment]
        return vllm_config.with_hf_config(
            root_config.text_config,
            architectures=["Qwen3_5MoeForCausalLM"],
        )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        config: FishOmniConfig = vllm_config.model_config.hf_config  # type: ignore[assignment]
        if config.audio_encoder_config is None:
            raise ValueError("FishRealtimeThinkerForConditionalGeneration requires audio_encoder_config")
        self.config = config

        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_encoder = FishCausalAudioEncoder(config.audio_encoder_config)

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5MoeForCausalLM(
                vllm_config=self._text_vllm_config(vllm_config),
                prefix=maybe_prefix(prefix, "language_model"),
            )
        _maybe_install_flashinfer_gdn(self.language_model.model, vllm_config)
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors
        self._streaming_encoder_caches: OrderedDict[int, StreamingAudioEncoderCache] = OrderedDict()
        self._max_streaming_encoder_caches: int = int(
            max(16, getattr(vllm_config.scheduler_config, "max_num_seqs", 64) * 2)
        )

    def get_or_create_audio_encoder_cache(self, stream_id: int) -> StreamingAudioEncoderCache:
        """Return the per-session 255-token ring KV cache for ``stream_id`` (LRU-bounded)."""
        key = int(stream_id)
        cache = self._streaming_encoder_caches.get(key)
        if cache is not None:
            self._streaming_encoder_caches.move_to_end(key)
            return cache
        while len(self._streaming_encoder_caches) >= self._max_streaming_encoder_caches:
            self._streaming_encoder_caches.popitem(last=False)
        cache = self.audio_encoder.create_streaming_cache()
        self._streaming_encoder_caches[key] = cache
        return cache

    def reset_audio_encoder_cache(self, stream_id: int) -> None:
        """Reset an existing streaming encoder ring KV cache back to position 0."""
        cache = self._streaming_encoder_caches.get(int(stream_id))
        if cache is not None:
            cache.reset()

    def release_audio_encoder_cache(self, stream_id: int) -> None:
        """Drop the streaming encoder cache for a closed session."""
        self._streaming_encoder_caches.pop(int(stream_id), None)

    @staticmethod
    def _normalize_per_item_int_flags(raw: object, count: int, *, default: int = 0) -> list[int]:
        if raw is None:
            return [default] * count
        if isinstance(raw, int):
            return [int(raw)] * count
        if isinstance(raw, str):
            from .processing import encode_audio_stream_id

            return [encode_audio_stream_id(raw)] * count
        values = [int(v) for v in torch.as_tensor(raw).flatten().tolist()]
        if len(values) == 1 and count > 1:
            return values * count
        if len(values) != count:
            raise ValueError(f"Expected {count} streaming audio flags, got {len(values)}")
        return values

    @staticmethod
    def _normalize_audio_inputs(
        audio_feats: object,
        audio_feats_lengths: object,
    ) -> tuple[list[torch.Tensor], list[int]]:
        lengths = [int(length) for length in torch.as_tensor(audio_feats_lengths).flatten()]
        if isinstance(audio_feats, (list, tuple)):
            features = [torch.as_tensor(item) for item in audio_feats]
            features = [item.squeeze(0) if item.ndim == 3 and item.shape[0] == 1 else item for item in features]
        else:
            tensor = torch.as_tensor(audio_feats)
            if tensor.ndim == 2:
                features = [tensor]
            elif tensor.ndim == 3:
                features = [item for item in tensor]
            elif tensor.ndim == 4 and tensor.shape[1] == 1:
                features = [item.squeeze(0) for item in tensor]
            else:
                raise ValueError("audio_feats must be [time, mel], [items, time, mel], or [items, 1, time, mel]")
        if len(features) != len(lengths):
            raise ValueError(f"Received {len(features)} audio feature tensors but {len(lengths)} lengths")
        for feature, length in zip(features, lengths, strict=True):
            if feature.ndim != 2:
                raise ValueError("Each audio feature tensor must have shape [time, mel]")
            if not 0 < length <= feature.shape[0]:
                raise ValueError(f"Audio feature length {length} must be in (0, {feature.shape[0]})")
        return features, lengths

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        audio_feats = kwargs.pop("audio_feats", None)
        audio_feats_lengths = kwargs.pop("audio_feats_lengths", None)
        audio_stream_id = kwargs.pop("audio_stream_id", None)
        audio_advance_cache = kwargs.pop("audio_advance_cache", None)
        audio_reset_cache = kwargs.pop("audio_reset_cache", None)
        if audio_feats is None:
            return ()
        if audio_feats_lengths is None:
            raise ValueError("audio_feats_lengths is required with audio_feats")
        features, lengths = self._normalize_audio_inputs(audio_feats, audio_feats_lengths)
        mel_slices = [feat[:length].transpose(0, 1) for feat, length in zip(features, lengths, strict=True)]
        if audio_stream_id is None:
            packed_mel = torch.cat(mel_slices, dim=1)
            lens_tensor = torch.tensor(lengths, dtype=torch.long)
            encoded = self.audio_encoder(packed_mel, lens_tensor)
            out_lens = [int(get_feat_extract_output_lengths(length)) for length in lengths]
            return tuple(torch.split(encoded, out_lens, dim=0))

        num_items = len(mel_slices)
        stream_ids = self._normalize_per_item_int_flags(audio_stream_id, num_items, default=0)
        advance_flags = [bool(v) for v in self._normalize_per_item_int_flags(audio_advance_cache, num_items, default=1)]
        reset_flags = [bool(v) for v in self._normalize_per_item_int_flags(audio_reset_cache, num_items, default=0)]

        results: list[torch.Tensor | None] = [None] * num_items
        offline_indices: list[int] = []
        for idx, (mel_slice, length, sid, adv, rst) in enumerate(
            zip(mel_slices, lengths, stream_ids, advance_flags, reset_flags, strict=True)
        ):
            if sid == 0:
                offline_indices.append(idx)
                continue
            if rst:
                self.reset_audio_encoder_cache(sid)
            cache = self.get_or_create_audio_encoder_cache(sid)
            out_len = int(get_feat_extract_output_lengths(length))
            if cache.position + out_len > self.audio_encoder.max_source_positions:
                cache.reset()
            results[idx] = self.audio_encoder.forward_streaming(mel_slice, cache, advance_cache=adv)

        if offline_indices:
            packed_mel = torch.cat([mel_slices[i] for i in offline_indices], dim=1)
            offline_lens = [lengths[i] for i in offline_indices]
            encoded_offline = self.audio_encoder(packed_mel, torch.tensor(offline_lens, dtype=torch.long))
            out_lens = [int(get_feat_extract_output_lengths(length)) for length in offline_lens]
            for idx, emb in zip(offline_indices, torch.split(encoded_offline, out_lens, dim=0), strict=True):
                results[idx] = emb

        return tuple(emb for emb in results if emb is not None)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if not multimodal_embeddings:
            return inputs_embeds
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        del kwargs
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            tower_model=["audio_encoder."],
        )

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return Qwen3_5MoeForCausalLM.get_mamba_state_shape_from_config(cls._text_vllm_config(vllm_config))

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return Qwen3_5MoeForCausalLM.get_mamba_state_dtype_from_config(cls._text_vllm_config(vllm_config))

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[Any, ...]:
        return Qwen3_5MoeForCausalLM.get_mamba_state_copy_func()


# Backwards-compatible alias
FishOmniThinkerForConditionalGeneration = FishRealtimeThinkerForConditionalGeneration

__all__ = [
    "FishOmniThinkerForConditionalGeneration",
    "FishRealtimeThinkerForConditionalGeneration",
    "FishRealtimeThinkerMTP",
]
