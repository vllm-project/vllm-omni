# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast


class PromptFormatter:
    def apply_chat_template(self, messages: list[dict[str, object]], **kwargs: object) -> str:
        return repr(messages)


def make_stop_string_tokenizer() -> PreTrainedTokenizerFast:
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "hello": 1, "assist": 2}, unk_token="<unk>")),
        unk_token="<unk>",
    )
