# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Stage1-local SessionHistory for duplex AURA (import from asr2aura / aura2tts)."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock

import regex as re

# Unset Stage1 ``limit_mm_per_prompt.video`` matches the Qwen3-VL default
# 32. Crossing that stored count plus the pending clip drops the oldest
# half (16), so the prompt holds 17, not 33. An explicit 8 or 45 is the
# processor's real cap and is used as-is (pending counts toward it). Empty
# user + <|silent|> after the strip is dropped as a pair. Message-count
# trim runs on every prune (Native default 999 rounds).
_MAX_VIDEO_ROUNDS = 32
_VIDEO_ROUNDS_TO_REMOVE = 16
_MAX_CONVERSATION_ROUNDS = 999
# vLLM MultiModalConfig.get_limit_per_prompt returns this when the modality
# is unspecified; allowed_mm_limits then falls back to default_mm_limits (32).
_VLLM_UNSPECIFIED_MM_LIMIT = 999
_SILENT = "<|silent|>"
_RESPOND = "<|respond|>"
# AURA_v2 was trained with ms-swift's template, whose _add_non_thinking_prefix()
# writes this empty think block before EVERY assistant turn. The native gateway
# reproduces it with two_token_support/chat_template_aura.jinja; without it each
# stored reply is 4 tokens short of training and the model repeats itself.
_EMPTY_THINK = "<think>\n\n</think>\n\n"
# Native actor._CLEAN_PATTERN. Stage1 keeps its stop string
# (include_stop_str_in_output), and render_prefix adds the turn's own
# <|im_end|>, so an uncleaned reply would close twice.
_CLEAN_PATTERN = re.compile(
    r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|"
    r"<\|tool_call\|>|<\|tool_result\|>|<\|tool_call_end\|>|"
    r"<\|tool_response\|>|<\|tool_use\|>|<\|tool_result_end\|>|"
    r"<think>|</think>|<\|silent\|>"
)
_STORE: dict[str, SessionHistory] = {}


def _clean_assistant_text(text: str) -> str:
    """Stored assistant text as native keeps it: cleaned, one control prefix, empty when silent."""
    cleaned = _CLEAN_PATTERN.sub("", text or "").strip()
    respond = cleaned.startswith(_RESPOND)
    while cleaned.startswith(_RESPOND):
        cleaned = cleaned[len(_RESPOND) :].lstrip()
    return f"{_RESPOND}{cleaned}" if respond else cleaned


_LOCK = Lock()


@dataclass
class SessionHistory:
    """Per-session chat turns held in the Stage1 process."""

    session_id: str
    max_video_rounds: int = _MAX_VIDEO_ROUNDS
    video_rounds_to_remove: int = _VIDEO_ROUNDS_TO_REMOVE
    max_conversation_rounds: int = _MAX_CONVERSATION_ROUNDS
    messages: list[dict[str, object]] = field(default_factory=list)
    pending_user: str | None = None
    pending_video: object | None = None

    def render_prefix(self, *, think_prefix: bool = False) -> str:
        """ChatML prefix for the next Stage1 turn.

        Same as v1: stored user/assistant text is written back as-is, and a
        user turn that still has pixels gets one video placeholder. v2 spoken
        turns keep their leading ``<|respond|>`` in that stored text.
        ``think_prefix`` (AURA_v2 two-token) puts the empty think block before
        every assistant turn, as the training template and the native
        ``chat_template_aura.jinja`` do. A
        ``tool_response`` entry (``append_tool_response``) renders as the
        template's own tool-result shape: a ``user``-role turn wrapping
        ``<tool_response>``, with no pairing user message of its own.
        Consecutive results share that one user turn, as in the template.
        """
        rendered: list[str] = []
        tool_results: list[str] = []
        for message in self.messages:
            role = message.get("role")
            content = message.get("content")
            if role == "tool_response":
                if isinstance(content, str) and content:
                    tool_results.append(f"\n<tool_response>\n{content}\n</tool_response>")
                continue
            if role not in {"user", "assistant"} or not isinstance(content, str):
                continue
            if tool_results:
                rendered.append("<|im_start|>user" + "".join(tool_results) + "<|im_end|>\n")
                tool_results.clear()
            body = content
            if role == "user" and message.get("video") is not None:
                body = "<|vision_start|><|video_pad|><|vision_end|>" + content
            if think_prefix and role == "assistant" and body and not body.startswith("<think>"):
                body = _EMPTY_THINK + body
            if not body:
                continue
            rendered.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
        if tool_results:
            rendered.append("<|im_start|>user" + "".join(tool_results) + "<|im_end|>\n")
        return "".join(rendered)

    def retained_videos(self) -> list[object]:
        """Committed clips that still have pixels, in prompt order."""
        return [
            message["video"]
            for message in self.messages
            if message.get("role") == "user" and message.get("video") is not None
        ]

    def begin_user_turn(self, transcript: str, video: object | None = None) -> None:
        self.pending_user = transcript.strip()
        self.pending_video = video
        # The pending clip is the newest video. Trim before render_prefix so
        # this turn's prompt never contains the 33rd stored clip plus pending.
        self.prune()

    def append_tool_response(self, output: str) -> None:
        """Splice a tool result in after the assistant turn that called it.

        Not paired through ``pending_user``: the follow-up Stage1 turn that
        reads this back has no new user utterance of its own
        (``asr2aura`` skips ``begin_user_turn`` for that turn).
        """
        self.messages.append({"role": "tool_response", "content": output or ""})

    def commit_turn(self, assistant_text: str) -> None:
        user = self.pending_user or ""
        video = self.pending_video
        self.pending_user = None
        self.pending_video = None
        text = _clean_assistant_text(assistant_text)
        if not user and video is None:
            if not text or text == _SILENT:
                return
            self.messages.append({"role": "assistant", "content": text})
            self.prune()
            return
        user_message: dict[str, object] = {"role": "user", "content": user}
        if video is not None:
            user_message["video"] = video
        self.messages.append(user_message)
        self.messages.append({"role": "assistant", "content": text or _SILENT})
        self.prune()

    def prune(self) -> None:
        """Drop oldest silent videos on overflow, and always cap message pairs.

        Video pixels follow the Qwen3-VL cap: once stored clips plus the pending
        clip pass 32, the oldest 16 lose pixels and empty silent pairs are removed.
        The 999-round message cap applies on every prune, including text-only
        sessions that never overflow the video budget.
        """
        video_indices = [
            index
            for index, message in enumerate(self.messages)
            if message.get("role") == "user" and message.get("video") is not None
        ]
        pending_extra = 1 if self.pending_video is not None else 0
        if len(video_indices) + pending_extra > self.max_video_rounds:
            drop: set[int] = set()
            for index in video_indices[: self.video_rounds_to_remove]:
                user_message = self.messages[index]
                user_message["video"] = None
                text = user_message.get("content")
                if isinstance(text, str) and text.strip():
                    continue
                nxt = index + 1
                if nxt >= len(self.messages) or self.messages[nxt].get("role") != "assistant":
                    continue
                assistant = self.messages[nxt].get("content")
                if isinstance(assistant, str) and assistant.strip() in {_SILENT, ""}:
                    drop.add(index)
                    drop.add(nxt)
            if drop:
                self.messages = [message for index, message in enumerate(self.messages) if index not in drop]
        # No system row is stored here, so the cap is the conversation pairs
        # themselves. Native keeps ctx[0] because that row is the system prompt.
        max_messages = self.max_conversation_rounds * 2
        remove = (len(self.messages) - max_messages) // 2 * 2
        if remove > 0:
            self.messages = self.messages[remove:]


def video_rounds_for_limit(limit: object | None) -> tuple[int, int]:
    """``(max_video_rounds, video_rounds_to_remove)`` for a Stage1 video cap.

    Unset, non-positive, or vLLM's unspecified sentinel (999) stay at the
    Qwen3-VL default 32/16. A configured 8 becomes 8/4; 45 becomes 45/22
    so the pending clip cannot exceed the processor's own limit.
    """
    cap = _configured_video_count(limit)
    if cap is None:
        cap = _MAX_VIDEO_ROUNDS
    remove = _VIDEO_ROUNDS_TO_REMOVE if cap == _MAX_VIDEO_ROUNDS else max(1, cap // 2)
    return cap, remove


def _configured_video_count(value: object | None) -> int | None:
    """A real yaml/engine video cap, not vLLM's unspecified sentinel."""
    if not isinstance(value, int):
        value = getattr(value, "count", None)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value <= 0 or value == _VLLM_UNSPECIFIED_MM_LIMIT:
        return None
    return value


def _video_limit_from_model_config(model_config: object | None) -> int | None:
    if model_config is None:
        return None
    multimodal = getattr(model_config, "multimodal_config", None)
    # Prefer the explicit ``limit_per_prompt`` entry. ``get_limit_per_prompt``
    # returns 999 when that entry is missing, which is not the processor cap.
    limits = getattr(multimodal, "limit_per_prompt", None)
    if isinstance(limits, dict) and "video" in limits:
        return _configured_video_count(limits.get("video"))
    getter = getattr(multimodal, "get_limit_per_prompt", None)
    if callable(getter):
        return _configured_video_count(getter("video"))
    limits = getattr(model_config, "limit_mm_per_prompt", None)
    if isinstance(limits, dict):
        return _configured_video_count(limits.get("video"))
    return None


def _stage1_configured_video_limit() -> int | None:
    try:
        from vllm.config import get_current_vllm_config_or_none  # noqa: PLC0415
    except ImportError:
        return None
    cfg = get_current_vllm_config_or_none()
    if cfg is None:
        return None
    return _video_limit_from_model_config(getattr(cfg, "model_config", None))


def apply_stage1_video_limit(
    history: SessionHistory,
    limit: object | None = None,
    *,
    target_model_config: object | None = None,
) -> None:
    """Point this session at Stage1's video ceiling.

    ``limit`` is an explicit count. Otherwise ``target_model_config`` is the
    Stage1 config the dispatcher injects; ambient vLLM config is last resort.
    """
    configured = limit
    if configured is None:
        configured = _video_limit_from_model_config(target_model_config)
    if configured is None:
        configured = _stage1_configured_video_limit()
    cap, remove = video_rounds_for_limit(configured)
    history.max_video_rounds = cap
    history.video_rounds_to_remove = remove


def get_or_create_session_history(session_id: str) -> SessionHistory:
    with _LOCK:
        history = _STORE.get(session_id)
        if history is None:
            history = SessionHistory(session_id=session_id)
            _STORE[session_id] = history
        return history


def drop_session_history(session_id: str) -> None:
    with _LOCK:
        _STORE.pop(session_id, None)


__all__ = [
    "SessionHistory",
    "apply_stage1_video_limit",
    "drop_session_history",
    "get_or_create_session_history",
    "video_rounds_for_limit",
]
