# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The thinker's audio token budget is counted as the audio processor counts the tokens it writes."""

import numpy as np
import pytest
from transformers import WhisperFeatureExtractor

from vllm_omni.model_executor.models.sophon_realtime_v2.audio_processing import (
    DuplexJevProcessor,
    audio_token_count,
)
from vllm_omni.model_executor.models.sophon_realtime_v2.thinker import (
    CHUNK_S,
    MAX_AUDIO_CHUNKS,
    SAMPLE_RATE_HZ,
    tokens_per_chunk,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class Tokenizer:
    eos_token = "<eos>"

    def get_vocab(self) -> dict[str, int]:
        return {"<eos>": 0}

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[1] * len(text) for text in texts]}


@pytest.mark.parametrize("full_length", [True, False])
@pytest.mark.parametrize("stack_factor", [1, 2, 4])
def test_the_dummy_audio_fits_the_reported_maximum(stack_factor: int, full_length: bool) -> None:
    processor = DuplexJevProcessor(
        WhisperFeatureExtractor(feature_size=128),
        Tokenizer(),
        stack_factor=stack_factor,
        encoder_ds_factor=8,
        full_length=full_length,
        align=False,
    )
    # The dummy input the thinker is sized with: the longest audio, as silence.
    dummy = np.zeros(SAMPLE_RATE_HZ * CHUNK_S * MAX_AUDIO_CHUNKS, np.float32)
    features = processor(text="<|audio|>", audio=[dummy], sampling_rate=SAMPLE_RATE_HZ)
    placeholders = int(features["audio_token_len"].sum())
    assert placeholders == MAX_AUDIO_CHUNKS * tokens_per_chunk(stack_factor, full_length)


def test_the_released_configuration_counts_195_tokens_a_chunk() -> None:
    # audio_full_length with stack_factor 2: 390 encoder frames a chunk, not 3000 / 16 = 188.
    assert audio_token_count(3000, 2, 8, True) == 195
    assert tokens_per_chunk(2, True) == 195
    assert tokens_per_chunk(2, False) == 188
