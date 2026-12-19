# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Reusable lightweight fakes for tests."""


class RecordingTokenizer:
    """Record encodes and return one ID per character, starting at 100."""

    SPECIAL: dict[str, int] = {}

    def __init__(self) -> None:
        self.SPECIAL = type(self).SPECIAL.copy()
        self.encode_calls: list[str] = []

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.SPECIAL.get(tok, 0)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self.encode_calls.append(text)
        return list(range(100, 100 + len(text)))


def make_capturing_transformer(captured: dict[str, object]) -> type:
    """Capture transformer constructor arguments without loading a model."""

    class FakeTransformer:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    return FakeTransformer
