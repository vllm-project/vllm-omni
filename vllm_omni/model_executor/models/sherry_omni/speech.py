# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-request Qwen4 answer to Omni speech vocabulary conversion."""

from collections.abc import Callable

import regex as re

# Give unspaced scripts deterministic BPE boundaries, also in full-payload mode.
_SEGMENT = re.compile(r"[，。！？、；]|[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f]{8}")


def reasoning_parser_for_chat(tokenizer, request, template_kwargs):
    """Keep the same think boundary in OpenAI content and speech."""
    if template_kwargs.get("enable_thinking") is False or template_kwargs.get("reasoning_effort") in ("off", "none"):
        return None
    from vllm.reasoning import ReasoningParserManager

    parser_cls = ReasoningParserManager.get_reasoning_parser("qwen3")
    parser = parser_cls(tokenizer, chat_template_kwargs=template_kwargs)
    # The detokenizer would otherwise remove </think> before parsing.
    parser.adjust_request(request)
    return parser


class SpeechPrefix:
    def __init__(self) -> None:
        self.raw = ""
        self.tokens: list[int] = []
        self.closed = False

    def commit(self, raw: str, encode: Callable[[str], list[int]], *, final: bool = False) -> list[int]:
        """Return newly stable Talker IDs from a cumulative answer, excluding reasoning."""
        if self.closed or not raw.startswith(self.raw):
            raise ValueError("Invalid or closed speech prefix")
        text = raw.lstrip()
        if text.startswith("<think>"):
            _, delimiter, text = text.partition("</think>")
            if not delimiter:
                self.raw, self.closed = raw, final
                return []
        if "<think>" in text or "</think>" in text or "<|" in text:
            raise ValueError("Unexpected control token in speech")
        # The last word may still be extended or merged by the speech BPE.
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
            raise ValueError("Speech tokenizer revised already emitted tokens")
        delta = ids[len(self.tokens) :]
        self.tokens, self.raw, self.closed = ids, raw, final
        return delta
