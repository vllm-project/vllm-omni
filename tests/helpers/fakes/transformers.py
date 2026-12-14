# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Reusable transformer placeholders for tests."""


class CapturingTransformer:
    """Accept constructor kwargs and retain them for assertions."""

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


def make_capturing_transformer(captured: dict[str, object]) -> type[CapturingTransformer]:
    """Create a transformer placeholder that writes constructor kwargs into captured."""

    class CapturingTransformerInstance(CapturingTransformer):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(**kwargs)
            captured.update(kwargs)

    CapturingTransformerInstance.__name__ = "FakeTransformer"
    return CapturingTransformerInstance
