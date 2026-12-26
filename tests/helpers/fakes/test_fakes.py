# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
from transformers import PretrainedConfig

from tests.helpers.fakes import RecordingTokenizer, make_capturing_transformer
from tests.helpers.fakes.config import make_fake_config_class

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_tokenizer_isolates_special_tokens_and_encode_calls():
    class Tokenizer(RecordingTokenizer):
        SPECIAL = {"<img>": 2}

    first, second = Tokenizer(), Tokenizer()
    first.SPECIAL["<img>"] = 7
    assert first.convert_tokens_to_ids("<img>") == 7
    assert second.convert_tokens_to_ids("<img>") == Tokenizer.SPECIAL["<img>"] == 2
    assert second.convert_tokens_to_ids("unknown") == 0
    assert first.encode("hi", add_special_tokens=False) == [100, 101]
    assert first.encode_calls == ["hi"]
    assert second.encode_calls == []


def test_config_factory_returns_distinct_types():
    first = make_fake_config_class("demo", architectures=("DemoModel",))
    second = make_fake_config_class("demo")
    assert first is not second and issubclass(first, PretrainedConfig)
    assert first.model_type == second.model_type == "demo"
    assert first.architectures == ("DemoModel",)
    assert "architectures" not in vars(second)


def test_transformer_captures_are_independent():
    first: dict[str, object] = {}
    second: dict[str, object] = {}
    transformer = make_capturing_transformer(first)
    other = make_capturing_transformer(second)
    transformer(prefix="demo", quant_config=None)
    other(prefix="other")
    assert first == {"prefix": "demo", "quant_config": None}
    assert second == {"prefix": "other"}
