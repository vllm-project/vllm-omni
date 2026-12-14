# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Lightweight tokenizer fakes for tests."""

from collections.abc import Callable, Mapping


class FakeTokenizer:
    """Record encodes and resolve configured special tokens."""

    SPECIAL: Mapping[str, int] = {}
    eos_token_id: int | None = None

    def __init__(self) -> None:
        self.special = dict(type(self).SPECIAL)
        self.encode_calls: list[str] = []

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.special.get(token, 0)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        self.encode_calls.append(text)
        return list(range(100, 100 + len(text)))


def make_fake_tokenizer_class(
    special_tokens: Mapping[str, int],
    *,
    eos_token_id: int | None = None,
) -> type[FakeTokenizer]:
    """Create a concrete tokenizer fake with class-level special-token metadata."""
    attributes: dict[str, object] = {
        "__module__": __name__,
        "SPECIAL": dict(special_tokens),
        "eos_token_id": eos_token_id,
    }
    return type("FakeTokenizer", (FakeTokenizer,), attributes)


class CallableTokenizer:
    """Callable tokenizer fake for tests that only consume input_ids."""

    def __init__(self, make_input_ids: Callable[[], object]) -> None:
        self._make_input_ids = make_input_ids

    def __call__(self, *_args: object, **_kwargs: object) -> dict[str, object]:
        return {"input_ids": self._make_input_ids()}


def make_callable_tokenizer(make_input_ids: Callable[[], object]) -> CallableTokenizer:
    """Create a tokenizer fake that builds input_ids on each call."""
    return CallableTokenizer(make_input_ids)
