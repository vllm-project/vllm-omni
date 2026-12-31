# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 4.5 audio placeholders follow embedding length and checkpoint pooling.

Two defects made the OpenAI ``audio_embeds`` content part unusable with this model:

1. ``MiniCPMOAudioEmbeddingItems`` registered itself under ``modality="image"``
   (copy-pasted from ``MiniCPMVImageEmbeddingItems``), so every request failed with
   ``Modality 'image' not found. Available modalities: {'audio'}``.
2. ``_get_prompt_updates`` sized the placeholder from
   ``sum(map(len, single_audio_embeds))``. ``MiniCPMOAudioEmbeddingInputs`` declares
   ``TensorShape("bn", "s", "h")``, so one item is ``(s, h)`` and that expression
   iterates rows and sums the hidden size -- ``s * h`` instead of ``s``. A one-second
   slice of shape ``(10, 4096)`` asked for 40960 placeholder tokens instead of 10,
   pushing every real request past ``max_model_len``.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from vllm.multimodal.parse import MultiModalDataItems

from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMO45OmniLLMMultiModalProcessor,
    MiniCPMO45OmniLLMProcessingInfo,
    MiniCPMOAudioEmbeddingItems,
    MiniCPMOConfig,
    _minicpmo_field_config,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

POOL_STEP = 5
HIDDEN_SIZE = 4096
#: Audio embedding vectors produced per second: 100 mel -> 50 cnn -> (50-5)//5+1.
EMBEDS_PER_SECOND = 10


class _FakeProcessor:
    """Minimal processor surface used by ``get_audio_placeholder``."""

    def __init__(self) -> None:
        # The cached processor can retain the legacy pool step until configured.
        self.pool_step = 2
        self.audio_processor = SimpleNamespace(hop_length=160)
        self.image_processor = SimpleNamespace(mean=[0.0], std=[1.0])

    def get_audio_placeholder(
        self,
        audio_lens: int,
        chunk_input: bool = True,
        chunk_length: int = 1,
    ) -> str:
        del chunk_input, chunk_length
        feature_lens = math.ceil(audio_lens / self.audio_processor.hop_length)
        cnn_feature_lens = (feature_lens - 1) // 2 + 1
        output_lens = (cnn_feature_lens - self.pool_step) // self.pool_step + 1
        return "<unk>" * output_lens


class _IdentityTokenizer:
    """``_get_prompt_updates`` round-trips the image/video patterns through the
    tokenizer to detect encode/decode drift; an identity pair keeps that a no-op."""

    def encode(self, text: str, add_special_tokens: bool = True) -> str:
        del add_special_tokens
        return text

    def decode(self, tokens: str) -> str:
        return tokens

    def convert_tokens_to_ids(self, token: str) -> int:
        # vLLM 0.29 prompt updates select placeholder positions by token id,
        # so the processor resolves ``<unk>`` once; the value is irrelevant here.
        assert token == "<unk>"
        return 0


def _processing_info(processor: _FakeProcessor, pool_step: int = POOL_STEP) -> MiniCPMO45OmniLLMProcessingInfo:
    tokenizer = _IdentityTokenizer()
    info = object.__new__(MiniCPMO45OmniLLMProcessingInfo)
    info.ctx = SimpleNamespace(
        tokenizer=tokenizer,
        get_tokenizer=lambda: tokenizer,
        get_hf_config=lambda: SimpleNamespace(audio_pool_step=pool_step, hidden_size=8),
        get_hf_processor=lambda **kwargs: processor,
    )
    return info


def _audio_placeholder_for(single_audio_embeds: torch.Tensor) -> str:
    """Run the real prompt-update path and return the audio placeholder text.

    Goes through ``_get_prompt_updates`` rather than recomputing the length, so the
    ``sum(map(len, ...))`` regression is actually exercised.
    """
    info = _processing_info(_FakeProcessor())
    proc = object.__new__(MiniCPMO45OmniLLMMultiModalProcessor)
    proc.info = info

    items = MiniCPMOAudioEmbeddingItems(
        {"audio_embeds": single_audio_embeds.unsqueeze(0)},
        fields_factory=_minicpmo_field_config,
    )
    assert items.modality == "audio"
    mm_items = MultiModalDataItems({"audio": items})

    updates = proc._get_prompt_updates(mm_items, {}, {})
    audio_update = next(u for u in updates if u.modality == "audio")
    return audio_update.content(0).full


@pytest.mark.parametrize(
    ("num_seconds", "hidden_size"),
    [(1, HIDDEN_SIZE), (3, HIDDEN_SIZE), (30, HIDDEN_SIZE), (1, 8)],
)
def test_placeholder_length_matches_embedding_count(num_seconds: int, hidden_size: int) -> None:
    """An ``(s, h)`` item must yield exactly ``s`` placeholder tokens."""
    num_embeds = num_seconds * EMBEDS_PER_SECOND

    placeholder = _audio_placeholder_for(torch.zeros(num_embeds, hidden_size))

    assert placeholder.count("<unk>") == num_embeds


@pytest.mark.parametrize(
    ("configured_pool_step", "expected_placeholders"),
    [(5, 50), (2, 125)],
)
def test_audio_placeholders_follow_checkpoint_pool_step(
    configured_pool_step: int,
    expected_placeholders: int,
) -> None:
    processor = _FakeProcessor()
    info = _processing_info(processor, configured_pool_step)

    placeholder = info.get_audio_placeholder(5 * 16_000)

    assert processor.pool_step == configured_pool_step
    assert placeholder.count("<unk>") == expected_placeholders


def test_minicpmo_4_5_pool_step_defaults_to_checkpoint_value() -> None:
    assert MiniCPMOConfig().audio_pool_step == 5


@pytest.fixture
def processor_5_5(mocker):
    pytest.importorskip("vllm.model_executor.models.minicpmo5_5", exc_type=ModuleNotFoundError)
    from vllm.model_executor.models.minicpmv4_7 import MiniCPMV4_7MultiModalProcessor

    from vllm_omni.model_executor.models.minicpmo_5_5.thinker import MiniCPMO55ProcessingInfo, MiniCPMO55Processor

    mocker.patch.object(MiniCPMV4_7MultiModalProcessor, "_get_prompt_updates", return_value=[])
    info = object.__new__(MiniCPMO55ProcessingInfo)
    processor = _FakeProcessor()
    processor.pool_step = POOL_STEP
    info.ctx = _processing_info(processor).ctx
    mocker.patch.object(info, "get_hf_processor", return_value=processor)
    proc = object.__new__(MiniCPMO55Processor)
    proc.info = info
    return proc


def test_5_5_audio_embeddings_keep_checkpoint_pooling_and_row_count(processor_5_5) -> None:
    parser = processor_5_5.info.get_data_parser()
    items = parser.parse_mm_data({"audio": {"audio_embeds": torch.zeros(1, EMBEDS_PER_SECOND, 8)}})
    assert items["audio"].modality == "audio"
    (update,) = processor_5_5._get_prompt_updates(items, {}, {})
    assert update.content(0).full == "<unk>" * EMBEDS_PER_SECOND


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, "<|audio_start|>" + "<unk>" * 50 + "<|audio_end|>"),
        ({"chunk_input": False}, "<|audio_start|>" + "<unk>" * 50 + "<|audio_end|>"),
        ({"chunk_input": True}, ("<|audio_start|>" + "<unk>" * 25 + "<|audio_end|>") * 2),
        ({"chunk_input": True, "live_duplex_unit": True}, "<unk>" * 50),
    ],
    ids=["default", "whole-clip", "per-second", "live"],
)
def test_5_5_turn_audio_chunk_boundaries(processor_5_5, mocker, options, expected) -> None:
    from vllm.multimodal.parse import AudioProcessorItems

    def placeholder(audio_len, *, chunk_input):
        assert audio_len == 32_000
        chunks = 2 if chunk_input else 1
        return ("<|audio_start|>" + "<unk>" * (50 // chunks) + "<|audio_end|>") * chunks

    info = processor_5_5.info
    mocker.patch.object(info, "get_model_version", return_value=(5, 5))
    mocker.patch.object(info, "get_audio_placeholder", side_effect=placeholder)
    items = MultiModalDataItems({"audio": AudioProcessorItems([torch.zeros(32_000)])})
    (update,) = processor_5_5._get_prompt_updates(items, options, {})
    assert update.content(0).full == expected
