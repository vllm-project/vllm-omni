# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Reusable audio model placeholders for tests."""

from typing import Any


class TranscribingModel:
    """Return a fixed transcription result and optionally capture kwargs."""

    def __init__(
        self,
        text: str = "London",
        captured: dict[str, Any] | None = None,
    ) -> None:
        self.text = text
        self.captured = captured

    def transcribe(self, path: str, **kwargs: Any) -> dict[str, str]:
        del path
        if self.captured is not None:
            self.captured.update(kwargs)
        return {"text": self.text}


def make_transcribing_model(
    text: str = "London",
    captured: dict[str, Any] | None = None,
) -> TranscribingModel:
    """Create a lightweight transcription model fake."""
    return TranscribingModel(text=text, captured=captured)
