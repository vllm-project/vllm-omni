# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming output router for Fish Realtime1-Mini-Thinker -> TTS.

Handles three essential realtime voice-agent tasks on incremental Thinker deltas:
1. Strips ``<think>...</think>`` reasoning blocks completely (never sent to TTS).
2. Holds a short lookahead whenever ``<`` appears outside reasoning so
   ``<tool_call>...</tool_call>`` blocks are routed to tool execution and never
   spoken aloud.
3. Emits either raw streamed spoken text deltas (for Qwen3-TTS ``input_stream``
   + ``text_lead``) or clause/sentence chunks (for Drama 3 ``sentence_tts``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TTSStreamMode = Literal["streamed_text", "sentence"]

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_CLAUSE_PUNCT = frozenset("。！？.!?,，；;:\n")


@dataclass(frozen=True, slots=True)
class RoutedThinkerDelta:
    """Typed split of one Thinker text delta into reasoning, spoken TTS, and tool calls."""

    reasoning_delta: str = ""
    spoken_delta: str = ""
    tts_chunks: tuple[str, ...] = ()
    tool_calls: tuple[str, ...] = ()
    thinking_finished: bool = False


class FishRealtimeOutputRouter:
    """Streaming parser separating ``<think>``, ``<tool_call>``, and spoken TTS text."""

    def __init__(
        self,
        *,
        starts_in_think: bool = True,
        tts_mode: TTSStreamMode = "streamed_text",
        min_clause_chars: int = 8,
    ) -> None:
        self.tts_mode: TTSStreamMode = tts_mode
        self.min_clause_chars = max(1, int(min_clause_chars))
        self._in_think = bool(starts_in_think)
        self._in_tool = False
        self._pending = ""
        self._clause_buf = ""
        self._tool_buf = ""
        self.reasoning_full = ""
        self.spoken_full = ""
        self.tool_calls_full: list[str] = []

    def reset(self, *, starts_in_think: bool = True) -> None:
        self._in_think = bool(starts_in_think)
        self._in_tool = False
        self._pending = ""
        self._clause_buf = ""
        self._tool_buf = ""
        self.reasoning_full = ""
        self.spoken_full = ""
        self.tool_calls_full.clear()

    @staticmethod
    def _potential_tag_prefix_len(text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of ``text`` that is a strict prefix of any tag."""
        max_hold = 0
        for tag in tags:
            limit = min(len(text), len(tag) - 1)
            for k in range(limit, 0, -1):
                if text.endswith(tag[:k]):
                    if k > max_hold:
                        max_hold = k
                    break
        return max_hold

    def _drain_clauses(self, spoken_piece: str, *, flush: bool = False) -> list[str]:
        if not spoken_piece and not flush:
            return []
        if self.tts_mode == "streamed_text":
            return [spoken_piece] if spoken_piece else []
        self._clause_buf += spoken_piece
        emitted: list[str] = []
        while self._clause_buf:
            cut_idx = -1
            for idx, ch in enumerate(self._clause_buf):
                if ch in _CLAUSE_PUNCT and (idx + 1) >= self.min_clause_chars:
                    cut_idx = idx + 1
                    break
            if cut_idx < 0:
                break
            chunk = self._clause_buf[:cut_idx].strip()
            self._clause_buf = self._clause_buf[cut_idx:]
            if chunk:
                emitted.append(chunk)
        if flush:
            rem = self._clause_buf.strip()
            self._clause_buf = ""
            if rem:
                emitted.append(rem)
        return emitted

    def feed(
        self,
        text_delta: str,
        *,
        is_final: bool = False,
        fallback_unclosed_think: bool = False,
    ) -> RoutedThinkerDelta:
        """Consume one incremental Thinker delta and return routed outputs."""
        buf = self._pending + text_delta
        self._pending = ""
        reasoning_parts: list[str] = []
        spoken_parts: list[str] = []
        completed_tools: list[str] = []
        thinking_finished = False

        while buf:
            if self._in_think:
                idx = buf.find(_THINK_CLOSE)
                if idx >= 0:
                    reasoning_parts.append(buf[:idx])
                    buf = buf[idx + len(_THINK_CLOSE) :].lstrip("\n")
                    self._in_think = False
                    thinking_finished = True
                    continue
                hold = 0 if is_final else self._potential_tag_prefix_len(buf, (_THINK_CLOSE,))
                if hold > 0:
                    reasoning_parts.append(buf[:-hold])
                    self._pending = buf[-hold:]
                else:
                    reasoning_parts.append(buf)
                buf = ""
            elif self._in_tool:
                idx = buf.find(_TOOL_CLOSE)
                if idx >= 0:
                    self._tool_buf += buf[: idx + len(_TOOL_CLOSE)]
                    completed_tools.append(self._tool_buf)
                    self.tool_calls_full.append(self._tool_buf)
                    self._tool_buf = ""
                    self._in_tool = False
                    buf = buf[idx + len(_TOOL_CLOSE) :].lstrip("\n")
                    continue
                hold = 0 if is_final else self._potential_tag_prefix_len(buf, (_TOOL_CLOSE,))
                if hold > 0:
                    self._tool_buf += buf[:-hold]
                    self._pending = buf[-hold:]
                else:
                    self._tool_buf += buf
                buf = ""
            else:
                # Spoken mode: watch for <think> or <tool_call> opening tags.
                idx_tool = buf.find(_TOOL_OPEN)
                idx_think = buf.find(_THINK_OPEN)
                candidates = [(i, tag) for i, tag in ((idx_tool, _TOOL_OPEN), (idx_think, _THINK_OPEN)) if i >= 0]
                if candidates:
                    first_idx, first_tag = min(candidates, key=lambda x: x[0])
                    if first_idx > 0:
                        spoken_parts.append(buf[:first_idx])
                    if first_tag == _TOOL_OPEN:
                        self._in_tool = True
                        self._tool_buf = _TOOL_OPEN
                        buf = buf[first_idx + len(_TOOL_OPEN) :]
                    else:
                        self._in_think = True
                        buf = buf[first_idx + len(_THINK_OPEN) :]
                    continue

                hold = 0 if is_final else self._potential_tag_prefix_len(buf, (_TOOL_OPEN, _THINK_OPEN))
                if hold > 0:
                    spoken_parts.append(buf[:-hold])
                    self._pending = buf[-hold:]
                else:
                    spoken_parts.append(buf)
                buf = ""

        reasoning_delta = "".join(reasoning_parts)
        spoken_delta = "".join(spoken_parts)
        if not self.spoken_full and spoken_delta:
            spoken_delta = spoken_delta.lstrip("\n")
        self.reasoning_full += reasoning_delta
        self.spoken_full += spoken_delta

        # Some short direct replies from Qwen3.5 / Fish Thinker emit `<|im_end|>`
        # cleanly (`finish_reason == "stop"`) without ever emitting `</think>`.
        # Only on a clean stop with zero spoken/tool output do we promote the
        # buffered text so direct answers are spoken rather than silently dropped;
        # length-truncated thinking (`fallback_unclosed_think=False`) never leaks.
        if (
            is_final
            and fallback_unclosed_think
            and self._in_think
            and not self.spoken_full
            and not self.tool_calls_full
        ):
            promoted = self.reasoning_full.replace(_THINK_OPEN, "").replace(_THINK_CLOSE, "").strip()
            if promoted:
                self._in_think = False
                self.reasoning_full = ""
                spoken_delta = promoted
                self.spoken_full = promoted
                thinking_finished = True

        tts_chunks = tuple(self._drain_clauses(spoken_delta, flush=is_final))

        return RoutedThinkerDelta(
            reasoning_delta=reasoning_delta,
            spoken_delta=spoken_delta,
            tts_chunks=tts_chunks,
            tool_calls=tuple(completed_tools),
            thinking_finished=thinking_finished,
        )

    @staticmethod
    def format_clean_assistant_history_turn(spoken_text: str) -> str:
        """Render the ``<think>``-stripped assistant turn for ``C_turn`` background prefill.

        Matches ``chat_template.jinja``'s historical assistant turn format verbatim:
        ``<|im_start|>assistant\\n{spoken_text}<|im_end|>\\n``.
        """
        return f"<|im_start|>assistant\n{spoken_text.strip()}<|im_end|>\n"


__all__ = [
    "FishRealtimeOutputRouter",
    "RoutedThinkerDelta",
    "TTSStreamMode",
]
