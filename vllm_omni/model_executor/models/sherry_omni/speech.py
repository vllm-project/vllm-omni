# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-request Qwen4 answer to Omni speech vocabulary conversion."""

from collections.abc import Callable

import regex as re

_SEGMENT = re.compile(r"[，。！？、；]|[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f]{8}")


def reasoning_parser_for_chat(tokenizer, template_kwargs, parser_cls=None):
    """Keep the same think boundary in OpenAI content and speech."""
    if template_kwargs.get("enable_thinking") is False or template_kwargs.get("reasoning_effort") in ("off", "none"):
        return None
    if parser_cls is None:
        from vllm.reasoning import ReasoningParserManager

        parser_cls = ReasoningParserManager.get_reasoning_parser("qwen3")
    return parser_cls(tokenizer, chat_template_kwargs=template_kwargs)


def visible_answer(raw: str) -> str | None:
    """Return the answer after the initial reasoning block, if it is complete."""
    text = raw.lstrip()
    if not text.startswith("<think>"):
        return text
    _, delimiter, answer = text.partition("</think>")
    return answer if delimiter else None


class SpeechPrefix:
    def __init__(self) -> None:
        self.raw = ""
        self.tokens: list[int] = []
        self.closed = False
        self._suppressed = False

    def commit(self, raw: str, encode: Callable[[str], list[int]], *, final: bool = False) -> list[int]:
        """Return newly stable Talker IDs from a cumulative answer, excluding reasoning."""
        if self.closed:
            raise ValueError("Invalid or closed speech prefix")
        text = visible_answer(raw)
        if not raw.startswith(self.raw) or (
            text is not None and any(tag in text for tag in ("<think>", "</think>", "<|"))
        ):
            self._suppressed = True
        self.raw, self.closed = raw, final
        if self._suppressed or text is None:
            return []
        normalized = " ".join(text.split())
        ids = []
        start = 0
        for match in _SEGMENT.finditer(normalized):
            ids.extend(encode(normalized[start : match.end()]))
            start = match.end()
        tail = normalized[start:]
        if not final and text and not text[-1].isspace():
            tail = tail.rpartition(" ")[0]
        if tail:
            ids.extend(encode(tail))
        if ids[: len(self.tokens)] != self.tokens:
            self._suppressed = True
            return []
        delta = ids[len(self.tokens) :]
        self.tokens = ids
        return delta
