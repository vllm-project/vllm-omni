# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.entrypoints.openai import speech_text_splitter
from vllm_omni.entrypoints.openai.speech_text_splitter import SpeechTextSplitter, extract_complete_units

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class TestExtractCompleteUnits:
    def test_ascii_sentence_needs_whitespace_or_flush(self):
        units, remainder, _ = extract_complete_units("Hello world.", frozenset(".!?。"), flush=False)
        assert units == []
        assert remainder == "Hello world."

        units, remainder, _ = extract_complete_units("Hello world.", frozenset(".!?。"), flush=True)
        assert units == ["Hello world."]
        assert remainder == ""

    def test_ascii_sentence_with_trailing_space(self):
        units, remainder, _ = extract_complete_units("Hello world. More", frozenset(".!?"), flush=False)
        assert units == ["Hello world."]
        assert remainder == "More"

    def test_decimal_is_not_a_sentence_boundary(self):
        units, remainder, _ = extract_complete_units("It costs 3.14 dollars. ", frozenset(".!?"), flush=False)
        assert units == ["It costs 3.14 dollars."]
        assert remainder == ""

    def test_thousands_separator_is_not_a_clause_boundary(self):
        units, _, _ = extract_complete_units("It is 1,000 rupees, sir. ", frozenset(".!?,;"), flush=False)
        assert units == ["It is 1,000 rupees,", "sir."]

    def test_punctuation_run_stays_one_unit(self):
        units, _, _ = extract_complete_units("Wait... Really?! Yes.", frozenset(".!?"), flush=True)
        assert units == ["Wait...", "Really?!", "Yes."]

    def test_closing_quote_stays_with_its_sentence(self):
        units, _, _ = extract_complete_units('He said "Hello." Bye.', frozenset(".!?"), flush=True)
        assert units == ['He said "Hello."', "Bye."]

    def test_abbreviations_and_initials_do_not_split(self):
        units, _, _ = extract_complete_units("Dr. Smith, e.g. J. R. Tolkien. Next.", frozenset(".!?"), flush=True)
        assert units == ["Dr. Smith, e.g. J. R. Tolkien.", "Next."]

    def test_long_token_before_period_is_not_an_abbreviation(self):
        units, _, _ = extract_complete_units("We landed in Washington. Next.", frozenset(".!?"), flush=True)
        assert units == ["We landed in Washington.", "Next."]

    def test_abbreviation_lookback_is_bounded(self, monkeypatch):
        # One WebSocket frame can reach ~128 KiB; an unbounded lookback walked
        # the whole prefix at every `.`, quadratic in the frame size.
        checks = 0
        is_token_char = speech_text_splitter._is_token_char

        def counting_is_token_char(ch):
            nonlocal checks
            checks += 1
            return is_token_char(ch)

        monkeypatch.setattr(speech_text_splitter, "_is_token_char", counting_is_token_char)
        text = "a." * 20000
        units, _, _ = extract_complete_units(text, frozenset(".!?"), flush=True)
        assert units == [text]
        assert checks <= len(text) * (speech_text_splitter._MAX_ABBREVIATION_LEN + 1)

    def test_cjk_period_completes_once_the_next_char_is_known(self):
        # The trailing 。 waits: a closing delimiter could still follow it.
        units, remainder, _ = extract_complete_units("你好。世界。", frozenset(".!?。！？"), flush=False)
        assert units == ["你好。"]
        assert remainder == "世界。"

        units, remainder, _ = extract_complete_units("你好。世界。", frozenset(".!?。！？"), flush=True)
        assert units == ["你好。", "世界。"]
        assert remainder == ""

    def test_indic_danda_and_question_mark(self):
        units, remainder, _ = extract_complete_units("नमस्ते। कैसे हो?", frozenset(".!?।॥؟"), flush=True)
        assert units == ["नमस्ते।", "कैसे हो?"]
        assert remainder == ""

    def test_abbreviation_lookback_does_not_cross_previous_unit(self):
        # Once `。.` has been split off, the trailing `.` belongs to that unit;
        # the following `a.` is still a single-letter initial, so it must not
        # split even though the same buffer also contains the earlier `.`.
        units, remainder, _ = extract_complete_units("。.a. a", frozenset(".!?。"), flush=True)
        assert units == ["。.", "a. a"]
        assert remainder == ""

    def test_scan_cursor_skips_already_examined_text(self):
        units, remainder, scan = extract_complete_units("no terminator yet", frozenset(".!?"), flush=False)
        assert units == []
        assert remainder == "no terminator yet"
        assert scan == len(remainder)

        units, remainder, scan = extract_complete_units(
            "no terminator yet. Next", frozenset(".!?"), flush=False, scan_from=scan
        )
        assert units == ["no terminator yet."]
        assert remainder == "Next"


class TestSpeechTextSplitter:
    def test_none_buffers_until_flush(self):
        splitter = SpeechTextSplitter("none")
        assert splitter.feed("Hello world. ") == []
        assert splitter.flush() == ["Hello world."]
        assert splitter.flush() == []

    @pytest.mark.parametrize("granularity", ["sentence", "clause"])
    def test_urdu_full_stop_emits_before_flush(self, granularity):
        splitter = SpeechTextSplitter(granularity)
        assert splitter.feed("انٹرنیٹ بحال ہو گیا ہے۔ کیا") == ["انٹرنیٹ بحال ہو گیا ہے۔"]
        assert splitter.feed(" میں مدد کروں؟") == []
        assert splitter.flush() == ["کیا میں مدد کروں؟"]

    def test_urdu_full_stop_inside_initialism_or_number_does_not_split(self):
        splitter = SpeechTextSplitter("sentence")
        assert splitter.feed("وہ ایم۔اے پاس ہے، قیمت 3۔5 روپے ہے۔ ٹھیک") == ["وہ ایم۔اے پاس ہے، قیمت 3۔5 روپے ہے۔"]

    def test_urdu_full_stop_before_space_splits_even_in_initialism(self):
        # Unlike ASCII initials (`J. R.`), a spaced Urdu initialism is not
        # recognized as an abbreviation, so it splits after `۔`.
        splitter = SpeechTextSplitter("sentence")
        assert splitter.feed("ایم۔ اے") == ["ایم۔"]

    @pytest.mark.parametrize("granularity", ["sentence", "clause"])
    @pytest.mark.parametrize("terminator", ["؟", "…"])
    def test_urdu_full_stop_preserves_adjacent_terminator(self, granularity, terminator):
        splitter = SpeechTextSplitter(granularity)
        first = f"انٹرنیٹ بحال ہے۔{terminator}"
        assert splitter.feed(first) == []
        assert splitter.feed("کیا") == [first]

    def test_sentence_mode_incremental_words(self):
        splitter = SpeechTextSplitter("sentence")
        assert splitter.feed("Hello ") == []
        assert splitter.feed("world. ") == ["Hello world."]
        assert splitter.feed("How are you?") == []
        assert splitter.flush() == ["How are you?"]

    def test_sentence_mode_resumes_scan_across_feeds(self):
        splitter = SpeechTextSplitter("sentence")
        assert splitter.feed("It costs 3") == []
        assert splitter.feed(".") == []
        assert splitter.feed("14 dollars. ") == ["It costs 3.14 dollars."]

    def test_clause_mode_splits_on_comma(self):
        splitter = SpeechTextSplitter("clause")
        assert splitter.feed("Hello, world. ") == ["Hello,", "world."]

    def test_clause_mode_splits_on_arabic_semicolon(self):
        splitter = SpeechTextSplitter("clause")
        assert splitter.feed("مرحبا؛ كيف حالك") == ["مرحبا؛"]

    def test_empty_flush(self):
        splitter = SpeechTextSplitter("sentence")
        assert splitter.flush() == []

    @pytest.mark.parametrize("granularity", ["sentence", "clause"])
    @pytest.mark.parametrize("text", ["。.a. a", "。.a.。a", "你好。.e.g.测试"])
    def test_feed_chunking_does_not_change_units(self, text, granularity):
        one_shot = SpeechTextSplitter(granularity)
        expected = one_shot.feed(text) + one_shot.flush()

        for step in (1, 2, 3, 7):
            splitter = SpeechTextSplitter(granularity)
            units = []
            for start in range(0, len(text), step):
                units.extend(splitter.feed(text[start : start + step]))
            units.extend(splitter.flush())
            assert units == expected
