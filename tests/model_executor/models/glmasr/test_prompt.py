# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast, WhisperFeatureExtractor
from transformers.models.glmasr import GlmAsrProcessor
from vllm.config import ModelConfig
from vllm.model_executor.models import glmasr

from vllm_omni.model_executor.models.glmasr.prompt import build_glmasr_prompt

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("samples", "sample_rate"),
    [
        pytest.param(np.asarray([0.0], dtype=np.float32), 0, id="zero-rate"),
        pytest.param(np.asarray([0.0], dtype=np.float32), -16_000, id="negative-rate"),
        pytest.param(np.asarray(0.0, dtype=np.float32), 16_000, id="scalar"),
        pytest.param(np.asarray([[0.0, 0.0]], dtype=np.float32), 16_000, id="two-dimensional"),
        pytest.param(np.asarray([], dtype=np.float32), 16_000, id="empty"),
        pytest.param(np.asarray([float("nan")], dtype=np.float32), 16_000, id="nan"),
        pytest.param(np.asarray([float("inf")], dtype=np.float32), 16_000, id="inf"),
        pytest.param(np.asarray([0, 1000], dtype=np.int16), 16_000, id="int16"),
        pytest.param(["bad"], 16_000, id="non-numeric"),
        pytest.param(np.asarray([1e308], dtype=np.float64), 16_000, id="float32-overflow"),
    ],
)
def test_build_glmasr_prompt_rejects_invalid_audio(samples, sample_rate):
    with pytest.raises(ValueError, match="non-empty finite floating-point mono waveform and a positive sample rate"):
        build_glmasr_prompt(Mock(spec=ModelConfig), samples, sample_rate)


@pytest.mark.parametrize(
    ("sample_rate", "dtype"),
    [(16_000, np.float32), (16_000, np.float64), (24_000, np.float32)],
)
def test_build_glmasr_prompt_tokenizes_transcription_and_prepares_audio(monkeypatch, sample_rate, dtype):
    backend = Tokenizer(
        WordLevel(vocab={"[UNK]": 0, "<audio>": 1, "transcribe": 2, "<assistant>": 3}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    backend.add_special_tokens(["<audio>", "<assistant>"])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template="{{ messages[0]['content'] }}{% if add_generation_prompt %} <assistant>{% endif %}",
    )
    processor = GlmAsrProcessor(WhisperFeatureExtractor(sampling_rate=16_000), tokenizer, audio_token="<audio>")
    model_config = Mock(spec=ModelConfig)
    monkeypatch.setattr(glmasr, "cached_processor_from_config", lambda _config: processor)
    monkeypatch.setattr(glmasr, "cached_tokenizer_from_config", lambda _config: tokenizer)
    waveform = np.linspace(-0.5, 0.5, sample_rate // 10, dtype=dtype)

    prompt = build_glmasr_prompt(model_config, waveform, sample_rate)

    token_ids = prompt["prompt_token_ids"]
    assert token_ids[0] == processor.audio_token_id
    assert tokenizer.convert_tokens_to_ids("transcribe") in token_ids
    assert token_ids[-1] == tokenizer.convert_tokens_to_ids("<assistant>")
    audio = prompt["multi_modal_data"]["audio"]
    assert isinstance(audio, np.ndarray)
    assert audio.shape == (1600,)
    assert audio.dtype == np.float32
    if sample_rate == 16_000:
        np.testing.assert_array_equal(audio, waveform.astype(np.float32))
    else:
        expected = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
        np.testing.assert_allclose(audio[32:-32], expected[32:-32], atol=0.002)
