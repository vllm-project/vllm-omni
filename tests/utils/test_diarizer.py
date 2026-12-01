# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.utils.diarizer import speaker_segments, word_spans
from vllm_omni.utils.qwen3_force_align_processor import segment_words

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "text",
    ["Hello, world! The U.S. is big.", "I can't go -- really?", "你好，世界。Hello 世界!", "'Quoted' text..."],
)
def test_word_spans_locate_segmented_words(text):
    words = segment_words(text, None)

    spans = word_spans(text, words)

    assert [text[a:b].replace(".", "") for a, b in spans] == words


def test_word_spans_reject_words_missing_from_the_text():
    assert word_spans("Hello world", ["Hello", "there"]) is None


def _words(*items):
    return [SimpleNamespace(word=w, start=s, end=e) for w, s, e in items]


def test_words_go_to_the_most_overlapping_turn_else_the_nearest():
    words = _words(("One", 0.0, 1.0), ("two", 1.1, 1.6), ("three", 3.0, 3.5))
    turns = [(0.0, 1.0, 7), (0.9, 1.5, 3), (4.0, 5.0, 7)]

    segments = speaker_segments("One, two; three.", words, turns, " ")

    # "One" overlaps speaker 7 most; "three" overlaps no turn and speaker 7's turn is nearest.
    assert [(s["speaker"], s["text"]) for s in segments] == [
        ("SPEAKER_00", "One,"),
        ("SPEAKER_01", "two;"),
        ("SPEAKER_00", "three."),
    ]


def test_segment_text_falls_back_to_words_when_spans_are_missing():
    words = _words(("Hello", 0.0, 0.5), ("there", 0.6, 1.0))

    segments = speaker_segments("Hello world", words, [(0.0, 0.55, 0), (0.55, 1.0, 1)], " ")

    assert [s["text"] for s in segments] == ["Hello", "there"]
