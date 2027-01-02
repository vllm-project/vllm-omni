# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The thinker of Sophon-Realtime v2: DuplexJev-27B with its vision tower.

vLLM's own Qwen3.5 (the hybrid language model and the vision encoder) plus the DuplexJev audio path: a Qwen3-ASR
encoder and vLLM's Ultravox projector. The language model and the audio path are the DuplexJev weights; the vision
encoder and merger are the base model's, unchanged. Audio soft tokens sit on ``<|audio|>`` and take plain text
positions in the 3-D RoPE, as in training.

Checkpoint: the thinker folder with ``vision/`` laid over it (see ``checkpoint.py``): the DuplexJev shards, a Qwen3.5
``config.json``, ``visual.safetensors`` and ``audio/`` (the config and feature extractor of the audio path).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F
import vllm.model_executor.models.qwen3_5 as Q35
import vllm.model_executor.models.qwen3_vl as Q3VL
import vllm.model_executor.models.ultravox as U
from transformers import AutoConfig, AutoTokenizer, BatchFeature, WhisperFeatureExtractor
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.processing import PromptReplacement, PromptUpdateDetails

from vllm_omni.model_executor.models.sophon_realtime_v2.audio_encoder import (
    Qwen3ASREncoder,
    Qwen3ASREncoderConfig,
    _get_feat_extract_output_lengths,
)
from vllm_omni.model_executor.models.sophon_realtime_v2.audio_processing import (
    DuplexJevProcessor,
    audio_token_count,
)

AUDIO_TOKEN = "<|audio|>"
AUDIO_KEYS = ("audio_features", "audio_embeds", "audio_lens", "audio_token_len", "audio_num_chunks")
AUDIO_PREFIX = ("audio_tower.", "multi_modal_projector.")
SAMPLE_RATE_HZ = 16000
# Qwen3-ASR context per chunk (3000 mel frames)
CHUNK_S = 30
# The longest clip budgeted for profiling: 120 s
MAX_AUDIO_CHUNKS = 4


def register_audio_config() -> None:
    try:
        AutoConfig.register(Qwen3ASREncoderConfig.model_type, Qwen3ASREncoderConfig)
    except ValueError:
        pass  # already registered in this process


def audio_file(model: str, name: str) -> str:
    return os.path.join(model, "audio", name)


@lru_cache(maxsize=4)
def audio_config(model: str):
    """The audio path's Ultravox config (audio/config.json): the encoder config, the projector and stack_factor."""
    from vllm.transformers_utils.configs.ultravox import UltravoxConfig

    register_audio_config()
    with open(audio_file(model, "config.json"), encoding="utf-8") as f:
        values = json.load(f)
    values.pop("architectures", None)
    values.update(text_model_id=None, audio_model_id=None)
    return UltravoxConfig(**values)


@lru_cache(maxsize=4)
def audio_processor(model: str, stack_factor: int, full_length: bool, align: bool) -> DuplexJevProcessor:
    features = WhisperFeatureExtractor.from_pretrained(os.path.dirname(audio_file(model, "preprocessor_config.json")))
    tokenizer = AutoTokenizer.from_pretrained(model)
    return DuplexJevProcessor(
        features, tokenizer, stack_factor=stack_factor, encoder_ds_factor=8, full_length=full_length, align=align
    )


def tokens_per_chunk(stack_factor: int, full_length: bool = True) -> int:
    """The audio tokens of one 30 s chunk, as the audio processor counts them."""
    return audio_token_count(CHUNK_S * 100, stack_factor, 8, full_length)


class DuplexJevAudioTower(Qwen3ASREncoder):
    """The Qwen3-ASR encoder with the (features, lens) -> hidden_states call of vLLM's Ultravox."""

    def forward(self, input_features, audio_lens=None):
        hidden = super().forward(input_features, audio_len=audio_lens).last_hidden_state
        # The encoder pads its output to the longest valid clip in the call; vLLM concatenates several calls, so
        # pad every call to the length implied by the (shared) padded mel length instead.
        length = int(_get_feat_extract_output_lengths(torch.tensor(input_features.shape[-1]), self.n_window))
        if hidden.shape[1] < length:
            hidden = F.pad(hidden, (0, 0, 0, length - hidden.shape[1]))
        return hidden[:, :length]


class DuplexJevVision35ProcessingInfo(Q35.Qwen3_5ProcessingInfo):
    def model(self) -> str:
        return self.ctx.model_config.model

    def get_audio_config(self):
        return audio_config(self.model())

    def get_audio_processor(self) -> DuplexJevProcessor:
        config = self.get_audio_config()
        # DuplexJev-27B was trained on full-length, unaligned audio tokens
        return audio_processor(
            self.model(),
            int(config.stack_factor),
            bool(getattr(config, "audio_full_length", True)),
            bool(getattr(config, "audio_align", False)),
        )

    def get_audio_token_id(self) -> int:
        return int(self.get_tokenizer().convert_tokens_to_ids(AUDIO_TOKEN))

    def get_data_parser(self):
        return Q3VL.Qwen3VLMultiModalDataParser(
            self.get_hf_config().vision_config.spatial_merge_size,
            video_needs_metadata=True,
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
            target_sr=SAMPLE_RATE_HZ,
            target_channels=1,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None, "video": None, "audio": None}

    def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: Mapping[str, int]) -> Mapping[str, int]:
        tokens = dict(super().get_mm_max_tokens_per_item(seq_len, mm_counts))
        config = self.get_audio_config()
        tokens["audio"] = MAX_AUDIO_CHUNKS * tokens_per_chunk(
            int(config.stack_factor), bool(getattr(config, "audio_full_length", True))
        )
        return tokens


class DuplexJevVision35DummyInputsBuilder(Q3VL.Qwen3VLDummyInputsBuilder):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return AUDIO_TOKEN * mm_counts.get("audio", 0) + super().get_dummy_text(mm_counts)

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
        visual = {name: count for name, count in mm_counts.items() if name != "audio"}
        data = dict(super().get_dummy_mm_data(seq_len, visual, mm_options))
        count = mm_counts.get("audio", 0)
        if count:
            data["audio"] = self._get_dummy_audios(
                length=SAMPLE_RATE_HZ * CHUNK_S * MAX_AUDIO_CHUNKS,
                num_audios=count,
                overrides=mm_options.get("audio"),
            )
        return data


class DuplexJevVision35MultiModalProcessor(Q3VL.Qwen3VLMultiModalProcessor):
    """Qwen3-VL's processing for pictures and video; the DuplexJev audio processor for speech."""

    def _apply_hf_processor_main(self, mm_items, hf_kwargs) -> BatchFeature:
        counts = mm_items.get_all_counts()
        visual = {name for name, count in counts.items() if name != "audio" and count > 0}
        out = super()._apply_hf_processor_main(mm_items.select(visual), hf_kwargs) if visual else BatchFeature({})
        if counts.get("audio", 0) > 0:
            audios: list[Any] = []
            for items in mm_items.select({"audio"}).values():
                data = items.get_processor_data()
                clips = data.get("audio", data.get("audios", []))
                audios.extend(clips if isinstance(clips, (list, tuple)) else [clips])
                out.update(items.get_passthrough_data())
            if audios:
                features = self.info.get_audio_processor()(
                    audio=audios, sampling_rate=SAMPLE_RATE_HZ, include_audio_num_chunks=True, return_tensors="pt"
                )
                features["audio_features"] = features.pop("audio_values")
                features.pop("audio_batch_size", None)
                out.update(dict(features))
        return out

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs) -> Mapping[str, MultiModalFieldConfig]:
        fields = dict(super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs))
        chunks = hf_inputs.get("audio_num_chunks", torch.zeros(0))
        fields.update(
            audio_features=MultiModalFieldConfig.flat_from_sizes("audio", chunks),
            audio_token_len=MultiModalFieldConfig.flat_from_sizes("audio", chunks),
            audio_lens=MultiModalFieldConfig.flat_from_sizes("audio", chunks, keep_on_cpu=True),
            audio_num_chunks=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
            audio_embeds=MultiModalFieldConfig.batched("audio"),
        )
        return fields

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs) -> Sequence[Any]:
        updates = list(super()._get_prompt_updates(mm_items, hf_processor_mm_kwargs, out_mm_kwargs))
        if not mm_items.get_all_counts().get("audio", 0):
            return updates
        audio_id = self.info.get_audio_token_id()
        data = out_mm_kwargs.get_data()
        # A clip may be split into several 30 s chunks; starts[i] is the first chunk of clip i.
        starts = torch.cat(
            [torch.zeros(1, dtype=torch.int32), torch.cumsum(data["audio_num_chunks"], dim=0, dtype=torch.int32)]
        )

        def replacement(index: int):
            count = int(data["audio_token_len"][starts[index] : starts[index + 1]].sum())
            return PromptUpdateDetails.select_token_id([audio_id] * count, audio_id)

        updates.append(PromptReplacement(modality="audio", target=[audio_id], replacement=replacement))
        return updates


@MULTIMODAL_REGISTRY.register_processor(
    DuplexJevVision35MultiModalProcessor,
    info=DuplexJevVision35ProcessingInfo,
    dummy_inputs=DuplexJevVision35DummyInputsBuilder,
)
class DuplexJevVision35ForConditionalGeneration(Q35.Qwen3_5ForConditionalGeneration):
    # The audio path is vLLM's Ultravox, unchanged.
    _audio_features_to_embeddings = U.UltravoxModel._audio_features_to_embeddings
    _parse_and_validate_audio_input = U.UltravoxModel._parse_and_validate_audio_input
    _process_audio_input = U.UltravoxModel._process_audio_input

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return AUDIO_TOKEN
        return super().get_placeholder_str(modality, i)

    def __init__(self, *, vllm_config, prefix: str = "model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = audio_config(vllm_config.model_config.model)
        self.pad_audio_to_max_context = False
        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = DuplexJevAudioTower(config.audio_config)
            self.multi_modal_projector = U.UltravoxFeedForwardProjector(
                config, quant_config=None, prefix=maybe_prefix(prefix, "multi_modal_projector")
            )

    def get_mrope_input_positions(self, input_tokens, mm_features):
        # Audio soft tokens are ordinary text positions, as in training.
        return super().get_mrope_input_positions(
            input_tokens, [feature for feature in mm_features if feature.modality != "audio"]
        )

    def embed_multimodal(self, **kwargs: object):
        audio_kwargs = {name: kwargs.pop(name) for name in AUDIO_KEYS if name in kwargs}
        out = list(super().embed_multimodal(**kwargs) or ()) if kwargs else []
        audio_input = self._parse_and_validate_audio_input(**audio_kwargs) if audio_kwargs else None
        if audio_input is not None:
            embeddings = self._process_audio_input(audio_input)
            if self.use_deepstack:
                # No deep-stack features for audio tokens
                embeddings = [F.pad(embedding, (0, self.multiscale_dim)) for embedding in embeddings]
            out.extend(embeddings)
        return tuple(out)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        audio: set[str] = set()

        def rest():
            for name, tensor in weights:
                if name.startswith(AUDIO_PREFIX):
                    if name in params:
                        param = params[name]
                        getattr(param, "weight_loader", default_weight_loader)(param, tensor)
                        audio.add(name)
                    continue
                yield name, tensor

        loaded = set(super().load_weights(rest())) | audio
        missing = [name for name in params if name.startswith(AUDIO_PREFIX) and name not in audio]
        if missing:
            raise ValueError(f"audio weights missing from the checkpoint: {missing[:5]}")
        return loaded
