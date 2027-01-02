# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor

from vllm_omni.transformers_utils.processors.ming import MingFlashOmniProcessor, MingWhisperFeatureExtractor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(scope="module")
def processor():
    raw = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.add_tokens(["<audio>", "</audio>", "<audioPatch>"], special_tokens=True)
    return MingFlashOmniProcessor(
        image_processor=Qwen2VLImageProcessor(), audio_processor=MingWhisperFeatureExtractor(), tokenizer=tokenizer
    )


@pytest.fixture(scope="module")
def audios():
    return [(np.zeros(length, dtype=np.float32), 16000) for length in (16000, 24000)]


@pytest.mark.parametrize(
    ("text", "expected_patches"),
    [
        (["first <AUDIO>", "plain", "second <AUDIO>"], [25, 0, 38]),
        (["first <AUDIO> <AUDIO>", "plain"], [63, 0]),
        ("first <AUDIO>", [63]),
    ],
)
def test_audio_clip_lengths_follow_prompt_placeholders(processor, audios, text, expected_patches):
    batch = processor(text=text, audios=audios, text_kwargs={"padding": True})
    patch_id = processor.tokenizer.convert_tokens_to_ids("<audioPatch>")

    assert batch.encoder_feats_lengths.tolist() == [[25, 38]]
    assert (batch.input_ids == patch_id).sum(dim=1).tolist() == expected_patches


@pytest.mark.parametrize("text", [["first <AUDIO>", "second <AUDIO> <AUDIO>"], ["first <AUDIO>", "plain"]])
def test_ambiguous_audio_batch_raises(processor, audios, text):
    with pytest.raises(ValueError, match="audio clips"):
        processor(text=text, audios=audios, text_kwargs={"padding": True})
