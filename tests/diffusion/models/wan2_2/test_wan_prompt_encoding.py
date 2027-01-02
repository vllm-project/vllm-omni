# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.wan2_2.conditioning import encode_wan_prompt
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import Wan22Pipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _PromptEncoder:
    dtype = torch.float32

    def __call__(self, ids, mask):
        return SimpleNamespace(last_hidden_state=(ids + 1).unsqueeze(-1))


@pytest.fixture
def prompt_pipeline():
    def tokenize(texts, *, max_length, **kwargs):
        assert kwargs == {
            "padding": "max_length",
            "truncation": True,
            "add_special_tokens": True,
            "return_attention_mask": True,
            "return_tensors": "pt",
        }
        tokens = {"": [1], "two words": [2, 3, 1], "avoid": [4, 1]}
        ids = torch.tensor([(tokens[text] + [0] * max_length)[:max_length] for text in texts])
        return SimpleNamespace(input_ids=ids, attention_mask=ids.ne(0))

    return SimpleNamespace(
        tokenizer=tokenize,
        text_encoder=_PromptEncoder(),
        device=torch.device("cpu"),
        _prompt_clean=Wan22Pipeline._prompt_clean,
    )


@pytest.mark.parametrize("negative_prompt", [None, "avoid", ["", "avoid"]])
@pytest.mark.parametrize("cfg", [False, True])
def test_encode_wan_prompt_batch(prompt_pipeline, negative_prompt, cfg):
    positive, negative = encode_wan_prompt(
        prompt_pipeline, [" two  words ", ""], negative_prompt, cfg, 2, 4, None, torch.bfloat16
    )
    expected = torch.tensor([[3, 4, 2, 0], [2, 0, 0, 0]], dtype=torch.bfloat16)
    torch.testing.assert_close(positive, expected.repeat_interleave(2, dim=0).unsqueeze(-1), rtol=0, atol=0)

    if not cfg:
        assert negative is None
        return

    empty = [2, 0, 0, 0]
    avoid = [5, 2, 0, 0]
    expected_rows = {None: [empty, empty], "avoid": [avoid, avoid]}
    rows = [empty, avoid] if isinstance(negative_prompt, list) else expected_rows[negative_prompt]
    expected = torch.tensor(rows, dtype=torch.bfloat16).repeat_interleave(2, dim=0).unsqueeze(-1)
    torch.testing.assert_close(negative, expected, rtol=0, atol=0)


def test_t2v_normalizes_none_negative_prompt_entry(prompt_pipeline):
    with pytest.raises(AttributeError, match="strip"):
        encode_wan_prompt(prompt_pipeline, "two words", [None], True, 1, 4, None, None)

    _, negative = Wan22Pipeline.encode_prompt(prompt_pipeline, "two words", [None], max_sequence_length=4)
    expected = torch.tensor([[[2.0], [0.0], [0.0], [0.0]]], dtype=torch.float32)
    torch.testing.assert_close(negative, expected, rtol=0, atol=0)
