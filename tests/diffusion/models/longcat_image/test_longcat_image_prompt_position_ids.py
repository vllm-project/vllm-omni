# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import re
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLModel

from vllm_omni.diffusion.models.longcat_image.pipeline_longcat_image import LongCatImagePipeline
from vllm_omni.diffusion.models.longcat_image.pipeline_longcat_image_edit import LongCatImageEditPipeline

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_SPECIAL_TOKENS = {"<|vision_start|>": 151652, "<|vision_end|>": 151653, "<|image_pad|>": 151655}
_PAD_ID = 0


class _CharTokenizer:
    def __call__(self, text, add_special_tokens=False):
        pieces = re.findall(r"<\|[a-z_]+\|>|.", text)
        return {"input_ids": [_SPECIAL_TOKENS[piece] if piece in _SPECIAL_TOKENS else ord(piece) for piece in pieces]}

    def convert_tokens_to_ids(self, token):
        return _SPECIAL_TOKENS[token]

    def pad(self, encoded, max_length, padding, return_attention_mask, return_tensors):
        rows = encoded["input_ids"]
        input_ids = torch.tensor([row + [_PAD_ID] * (max_length - len(row)) for row in rows])
        attention_mask = torch.tensor([[1] * len(row) + [0] * (max_length - len(row)) for row in rows])
        return SimpleNamespace(input_ids=input_ids, attention_mask=attention_mask)


class _OneImageProcessor:
    merge_size = 2

    def __call__(self, images, return_tensors):
        return {"pixel_values": torch.zeros(16, 8), "image_grid_thw": torch.tensor([[1, 4, 4]])}


class _RecordingTextEncoder:
    def __init__(self, model=None):
        self.model = model
        self.calls = []

    def __call__(self, *, input_ids, **kwargs):
        self.calls.append(kwargs)
        batch, length = input_ids.shape
        return SimpleNamespace(hidden_states=[torch.zeros(batch, length, 4)])


def _tiny_qwen2_5_vl_model() -> Qwen2_5_VLModel:
    config = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 32,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "fullatt_block_indexes": [0],
            "spatial_merge_size": 2,
        },
    )
    return Qwen2_5_VLModel(config).eval()


def _make_pipeline(pipeline_class, text_encoder, prefix, suffix, max_length):
    pipeline = object.__new__(pipeline_class)
    nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.tokenizer = _CharTokenizer()
    pipeline.text_encoder = text_encoder
    pipeline.tokenizer_max_length = max_length
    pipeline.prompt_template_encode_prefix = prefix
    pipeline.prompt_template_encode_suffix = suffix
    return pipeline


def test_edit_prompt_positions_match_transformers_4_57_with_padded_slots_at_one():
    text_encoder = _RecordingTextEncoder(_tiny_qwen2_5_vl_model())
    pipeline = _make_pipeline(
        LongCatImageEditPipeline,
        text_encoder,
        prefix="ab<|vision_start|><|image_pad|><|vision_end|>",
        suffix="yz",
        max_length=4,
    )
    pipeline.image_token = "<|image_pad|>"
    pipeline.image_processor_vl = _OneImageProcessor()

    prompt_embeds = pipeline._encode_prompt(["cd"], image=object())

    (call,) = text_encoder.calls
    expected = torch.tensor(
        [
            [[0, 1, 2, 3, 3, 3, 3, 5, 6, 7, 1, 1, 8, 9]],
            [[0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 1, 1, 8, 9]],
            [[0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 1, 1, 8, 9]],
        ]
    )
    assert torch.equal(call["position_ids"], expected)
    assert "mm_token_type_ids" not in call
    assert prompt_embeds.shape == (1, 14 - 2 - 2, 4)


def test_text_to_image_prompt_positions_match_transformers_4_57_with_padded_slots_at_one():
    text_encoder = _RecordingTextEncoder()
    pipeline = _make_pipeline(LongCatImagePipeline, text_encoder, prefix="ab", suffix="yz", max_length=4)

    prompt_embeds = pipeline._encode_prompt(["cd", "efg"])

    (call,) = text_encoder.calls
    expected = torch.tensor([[0, 1, 2, 3, 1, 1, 4, 5], [0, 1, 2, 3, 4, 1, 5, 6]]).expand(3, -1, -1)
    assert torch.equal(call["position_ids"], expected)
    assert prompt_embeds.shape == (2, 4, 4)
