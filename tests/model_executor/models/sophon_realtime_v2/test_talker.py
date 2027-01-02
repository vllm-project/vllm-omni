# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""What the talker of a chat request says: the whole reply the thinker wrote, also when it was streamed."""

from types import SimpleNamespace

import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.talker import spoken_text, written_text

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_a_streamed_reply_is_said_whole_when_its_last_delta_is_empty() -> None:
    whole = "It is sunny in Melbourne today."
    assert written_text(SimpleNamespace(text="", cumulative_text=whole)) == whole
    assert written_text(SimpleNamespace(text=".", cumulative_text=whole)) == whole
    assert spoken_text(written_text(SimpleNamespace(text="", cumulative_text="Easy.</think>" + whole))) == whole


def test_a_reply_that_was_not_streamed_is_read_from_its_text() -> None:
    assert written_text(SimpleNamespace(text="Hello.")) == "Hello."
    assert written_text(SimpleNamespace(text="Hello.", cumulative_text=None)) == "Hello."
    assert written_text(SimpleNamespace(text=None, cumulative_text="")) == ""


def test_markdown_marks_are_not_said() -> None:
    # The talker says the marks as syllables; a realtime reply drops them before it is said, and so does a chat reply.
    assert spoken_text("2 加 3 等于 **5**。") == "2 加 3 等于 5。"
    assert spoken_text("Easy.</think>The answer is `5`, **not** 6.") == "The answer is 5, not 6."
    assert spoken_text("# Result\n\n- five") == "Result\n\n- five"
