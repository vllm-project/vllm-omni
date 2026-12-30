# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Project original Session evidence into foreground or compression prompts.

Media stay local to the group that owns their ordering. Extension policies
see detached dialogue and batch-local references. No token counting, memory
publication or model execution occurs here.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby

from vllm_omni.engine.duplex.contracts import DuplexToolCall, DuplexToolExchange
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.engine.duplex.session.visual_history import VisualInput
from vllm_omni.engine.duplex.visual_memory import EncodedVisualImage, VisualFrame, VisualSummary
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_policy import (
    CompressionAudioRef,
    CompressionImageRef,
    CompressionMessage,
    CompressionPrompt,
)
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_state import (
    CAMERA_TIMESTAMP,
    AudioEntry,
    Message,
    QwenHistoryState,
    has_audio,
    is_camera_observation,
)

#: Room for finished tool calls and results in full_history and recent prompts, as JSON text.
MAX_FINISHED_TOOL_CHARS = 8192
#: Finished results up to this length stay whole, such as an order confirmation.
MAX_WHOLE_RESULT_CHARS = 256
#: What stays of a longer one. It is short on purpose: shown 256 characters of a long report,
#: the model said it can't tell what the rest was, instead of looking it up again.
CUT_RESULT_CHARS = 64


def tool_turns(config: Mapping[str, object], key: str | None = None) -> list[dict]:
    """Read staged exchanges in prompt order, with in-flight results first."""
    turns = []
    for name in (key,) if key else ("qwen_tool_turns_inflight", "qwen_tool_turns"):
        raw = config.get(name)
        if isinstance(raw, list):
            turns.extend(
                turn
                for turn in raw
                if isinstance(turn, dict)
                and isinstance(turn.get("history_len"), int)
                and isinstance(turn.get("exchange"), DuplexToolExchange)
            )
    return turns


def tool_messages(exchanges: Iterable[DuplexToolExchange]) -> list[dict]:
    """Group calls at one history position by response, in first-delivery order."""
    groups: dict[tuple[str | None, str | None], list[DuplexToolExchange]] = {}
    for exchange in exchanges:
        call = exchange.call
        key = (call.response_id, None) if call.response_id else (None, call.call_id)
        groups.setdefault(key, []).append(exchange)

    messages: list[dict] = []
    for group in groups.values():
        calls, results = [], []
        for exchange in group:
            call = exchange.call
            function = {"name": call.name, "arguments": call.arguments}
            calls.append({"id": call.call_id, "type": "function", "function": function})
            results.append({"role": "tool", "tool_call_id": call.call_id, "content": exchange.output})
        messages += [{"role": "assistant", "tool_calls": calls}, *results]
    return messages


def finished_tool_messages(exchanges: Iterable[DuplexToolExchange]) -> list[dict]:
    """Render answered exchanges together and shorten only their historical results."""
    messages = tool_messages(exchanges)
    for message in messages:
        if message["role"] == "tool" and len(message["content"]) > MAX_WHOLE_RESULT_CHARS:
            output = message["content"]
            left_out = len(output) - CUT_RESULT_CHARS
            message["content"] = f"{output[:CUT_RESULT_CHARS]} [{left_out} more characters left out]"
    return messages


def ordered_tool_turns(turns: Sequence[dict]) -> list[dict]:
    """Order by prompt position, preserving delivery order at the same position."""
    return sorted(turns, key=lambda turn: turn["history_len"])


def place_tool_turns(turns: Sequence[dict], source_ids: Sequence[int]) -> list[dict]:
    """Move each exchange to its live source's position, dropping deleted sources.

    Only an exchange without a source keeps its recorded position.
    """
    positions = {source: i for i, source in enumerate(source_ids, 1)}
    placed = []
    for turn in turns:
        source = turn["exchange"].source_id
        if source is None:
            placed.append(turn)
        elif source in positions:
            placed.append(dict(turn, history_len=positions[source]))
    return placed


def splice_tool_turns(messages: Sequence[dict], waiting: Sequence[dict], *, earliest: int = 0) -> list[dict]:
    """Insert a sorted batch after any tool results already committed to history."""
    pending = deque(
        (position, tool_messages(turn["exchange"] for turn in turns))
        for position, turns in groupby(ordered_tool_turns(waiting), key=lambda turn: turn["history_len"])
    )
    spliced = []
    for message in messages:
        src = message.get("_src")
        src_index = src if isinstance(src, int) else 10**9
        while pending and src_index >= earliest and pending[0][0] <= src_index:
            spliced.extend(pending.popleft()[1])
        cleaned = {key: value for key, value in message.items() if key != "_src"}
        spliced.append(cleaned)
    for _, remaining in pending:
        spliced.extend(remaining)
    return spliced


def dialogue_call(call: object) -> DuplexToolCall:
    if not isinstance(call, Mapping) or not isinstance(function := call.get("function"), Mapping):
        raise DuplexRuntimeConfigError("Qwen tool calls require a function")
    call_id, name, arguments = call.get("id"), function.get("name"), function.get("arguments")
    if (
        not isinstance(call_id, str)
        or not call_id
        or not isinstance(name, str)
        or not name
        or not isinstance(arguments, str)
    ):
        raise DuplexRuntimeConfigError("Qwen tool calls require an id, function name and JSON argument string")
    return DuplexToolCall(call_id, name, arguments)


def tool_steps(state: QwenHistoryState, start: int, end: int) -> dict[int, list[tuple[int, DuplexToolExchange]]]:
    """Replay each answer's pairs in prompt order within the turn that consumed them.

    Calls from earlier turns fall back to the answer. Keep each following
    pair behind the previous one, including across separate answers.
    """
    snapshot = state.snapshot
    if snapshot is None or not any(snapshot.tool_exchanges[start:end]):
        return {}
    steps: dict[int, list[tuple[int, DuplexToolExchange]]] = {}
    first = bisect_right(state.turns, start, key=lambda turn: turn[1])
    for i in range(first, len(state.turns)):
        left, right = state.turns[i]
        if left >= end:
            break
        positions: dict[int, int] = {}
        position = max(start, left)
        for answer in range(position, min(end, right)):
            for exchange in snapshot.tool_exchanges[answer]:
                source = exchange.source_id
                origin = positions.get(source, answer) if source is not None else answer
                position = max(position, origin)
                steps.setdefault(min(position + 1, answer), []).append((position, exchange))
            positions[snapshot.source_ids[answer]] = answer
    return steps


def finished_tools_start(state: QwenHistoryState) -> int:
    """Count back from the newest answer to where finished tool calls still fit.

    The calls behind the newest such answer stay in any case.
    """
    exchanges = state.snapshot.tool_exchanges if state.snapshot is not None else ()
    size = 0
    for answer in range(len(exchanges) - 1, -1, -1):
        if not exchanges[answer]:
            continue
        messages = finished_tool_messages(exchanges[answer])
        cost = len(json.dumps(messages, ensure_ascii=False))
        if size and size + cost > MAX_FINISHED_TOOL_CHARS:
            return answer + 1
        size += cost
    return 0


def _camera_seconds(message: Message) -> str:
    """Keep the original precision of a standalone camera timestamp."""
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, Mapping) and part.get("type") == "text":
                text = str(part.get("text", "")).strip()
                if match := CAMERA_TIMESTAMP.fullmatch(text):
                    return match[1]
    return ""


def _frame_label(index: int, history: Sequence[Message]) -> str:
    label = f"Visual source message {index + 1}:"
    seconds = _camera_seconds(history[index])
    return f"{label}\n<{seconds} seconds>" if seconds else label


def _visual_note(
    summary: VisualSummary, inputs: Sequence[VisualInput], history: Sequence[Message], *, label: str
) -> str:
    """Use the same source positions and elapsed times for recall and consolidation."""
    first = inputs[int(summary.first_source_id)].message_index
    last = inputs[int(summary.last_source_id)].message_index
    start = _camera_seconds(history[first])
    end = _camera_seconds(history[last])
    span = f"Source video time range: {start}–{end} seconds.\n" if start and end else ""
    return f"{label} {first + 1}–{last + 1}:\n{span}{summary.text}"


@dataclass(frozen=True)
class PromptGroup:
    """A foreground turn or compression batch with ordered, encoded media."""

    messages: tuple[dict, ...]
    audio: tuple[str, ...]
    images: tuple[str | EncodedVisualImage, ...] = ()
    positions: tuple[int, ...] = ()
    next_tool_position: int = 0

    @classmethod
    def from_history(
        cls,
        state: QwenHistoryState,
        start: int,
        end: int,
        available_audio: Sequence[AudioEntry] = (),
        *,
        preserve_images: bool = False,
        separate_cameras: frozenset[int] = frozenset(),
    ) -> PromptGroup | None:
        """Render a source range using retained or still-live foreground media.

        A missing source without a transcript returns None. Background callers
        must charge every returned audio reference before starting a worker.
        Foreground callers preserve original current images, even if deletion
        made a previously summarized or omitted image current again.
        """
        messages, audio, seen, images = [], [], set(), []
        positions: list[int] = []
        next_tool_position = 0
        steps = tool_steps(state, start, end)
        for index, message in enumerate(state.history[start:end], start):
            for position, group in groupby(steps.get(index, ()), key=lambda step: step[0]):
                paired = tool_messages(exchange for _, exchange in group)
                messages.extend(paired)
                positions.extend([position] * len(paired))
                next_tool_position = position + 1
            if not preserve_images and state.covered_camera(index):
                continue
            if message.get("role") == "tool" or message.get("tool_calls"):
                messages.append(dict(message))
                positions.append(index)
                continue
            parts = []
            text = text_of(message)
            transcript = ""
            if has_audio(message):
                binding = _audio_binding(state, message, available_audio)
                if binding is None:
                    transcript = audio_transcript(message)
                    if not transcript:
                        return None
                    text = "\n".join(filter(None, (text, transcript)))
                else:
                    binding_key, encoded = binding
                    if binding_key not in seen:
                        seen.add(binding_key)
                        audio.append(encoded)
                        parts.append({"type": "audio"})
            content = message.get("content")
            contains_images = isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") == "image_url" for part in content
            )
            for part_index, part in enumerate(content if isinstance(content, list) else ()):
                if index in separate_cameras and not state.visual.omitted_image(index, part_index):
                    continue
                if isinstance(part, dict) and part.get("type") == "image_url":
                    if not preserve_images and state.visual.omitted_image(index, part_index):
                        parts.append(
                            {
                                "type": "text",
                                "text": f"[Visual source message {index + 1} unavailable: image decoding failed.]",
                            }
                        )
                    elif not preserve_images and state.visual.covered_image(index, part_index):
                        parts.append(
                            {"type": "text", "text": f"[Original image from source message {index + 1} omitted.]"}
                        )
                    else:
                        images.append(part["image_url"]["url"])
                        parts.append({"type": "image"})
                elif contains_images and isinstance(part, dict) and part.get("type") == "text":
                    parts.append({"type": "text", "text": str(part.get("text", ""))})
                elif contains_images and isinstance(part, dict) and part.get("type") == "audio_url" and transcript:
                    parts.append({"type": "text", "text": transcript})
            if index in separate_cameras and not parts:
                continue
            if text and not contains_images:
                parts.append({"type": "text", "text": text})
            positions.append(index)
            messages.append({"role": message.get("role", "user"), "content": parts})
        return cls(tuple(messages), tuple(audio), tuple(images), tuple(positions), next_tool_position)

    @classmethod
    def from_visual(
        cls, entries: Sequence[VisualFrame | VisualSummary], inputs: Sequence[VisualInput], history: Sequence[Message]
    ) -> PromptGroup:
        """Detach just this batch, one message per frame or prior summary."""
        messages, images = [], []
        for entry in entries:
            if isinstance(entry, VisualFrame):
                index = inputs[int(entry.source_id)].message_index
                content = [{"type": "text", "text": _frame_label(index, history)}, {"type": "image"}]
                images.append(entry.encoded_image)
            else:
                note = _visual_note(entry, inputs, history, label="Visual source messages")
                content = [{"type": "text", "text": note}]
            messages.append({"role": "user", "content": content})
        return cls(tuple(messages), (), tuple(images))

    def compression_sources(self, *, visual_notes: bool) -> tuple[CompressionMessage, ...]:
        """Replace payloads with references that a policy may safely format."""
        batch = []
        audio_index = image_index = 0
        for message in self.messages:
            content: list[str | CompressionAudioRef | CompressionImageRef] = []
            parts = message.get("content") or ()
            if isinstance(parts, str):
                content.append(parts)
                parts = ()
            for part in parts:
                if part["type"] == "audio":
                    content.append(CompressionAudioRef(audio_index))
                    audio_index += 1
                elif part["type"] == "image":
                    content.append(CompressionImageRef(image_index))
                    image_index += 1
                else:
                    content.append(part["text"])
            batch.append(
                CompressionMessage(
                    message["role"],
                    tuple(content),
                    is_visual_note=visual_notes,
                    tool_calls=tuple(dialogue_call(call) for call in message.get("tool_calls") or ()),
                    tool_call_id=message.get("tool_call_id"),
                )
            )
        return tuple(batch)

    def bind_compression(self, compression: CompressionPrompt) -> list[dict]:
        """Require the same ordered references before binding the model inputs."""
        if not isinstance(compression, CompressionPrompt):
            raise TypeError("History policy build_compression must return CompressionPrompt")
        references = [part.index for part in compression.content if isinstance(part, CompressionAudioRef)]
        if any(type(index) is not int for index in references) or references != list(range(len(self.audio))):
            raise ValueError("Compression must preserve every batch audio reference exactly once and in order")
        image_refs = [part.index for part in compression.content if isinstance(part, CompressionImageRef)]
        if any(type(index) is not int for index in image_refs) or image_refs != list(range(len(self.images))):
            raise ValueError("Compression must preserve every batch image reference exactly once and in order")
        parts = []
        for part in compression.content:
            if isinstance(part, CompressionAudioRef):
                parts.append({"type": "audio"})
            elif isinstance(part, CompressionImageRef):
                parts.append({"type": "image"})
            else:
                parts.append({"type": "text", "text": part})
        return [
            {"role": "system", "content": compression.instructions},
            {"role": "user", "content": parts},
        ]


def _audio_binding(
    state: QwenHistoryState, message: Message, available_audio: Sequence[AudioEntry]
) -> tuple[tuple[int, ...], str] | None:
    """Prefer a live binding. Merged source items share exactly one PCM payload."""
    for contents, payload in reversed(available_audio):
        encoded = payload.get("audio")
        if isinstance(encoded, str) and encoded and any(message.get("content") is c for c in contents):
            return tuple(map(id, contents)), encoded
    retained = state.audio_for(message)
    if retained is None:
        return None
    return tuple(map(id, retained.contents)), retained.encoded


@dataclass(frozen=True)
class VisualEvidence:
    """One note or recovered frame, ordered by image even within a message."""

    first_image: int
    text: str
    image: str | None = None

    @classmethod
    def repairs(cls, state: QwenHistoryState, first: int, current: int) -> tuple[VisualEvidence, ...]:
        """Keep revoked camera observations separate even if the dialogue cursor moved back."""
        visual = state.visual
        indices = set(visual.indices(0, min(state.processed, first))[visual.covered :])
        for position in {visual.inputs[i].message_index for i in visual.reopened}:
            if position < current and is_camera_observation(state.history[position]):
                indices.update(visual.indices(position, position + 1))
        return tuple(
            cls(i, _frame_label(visual.inputs[i].message_index, state.history), visual.inputs[i].url)
            for i in sorted(indices)
            if not visual.is_covered(i) and i not in visual.omitted
        )


@dataclass(frozen=True)
class HistoryPrompt:
    """Immutable model-input view; safe to pass to a rendering worker."""

    history: tuple[PromptGroup, ...]
    # A late tool result can supply the entire current input at render time.
    current: PromptGroup | None
    summary: str
    visual_summaries: tuple[VisualEvidence, ...] = ()
    repairs: tuple[VisualEvidence, ...] = ()
    source_ids: tuple[int, ...] = ()

    @property
    def groups(self) -> tuple[PromptGroup, ...]:
        return self.history if self.current is None else (*self.history, self.current)

    @classmethod
    def from_state(
        cls,
        state: QwenHistoryState,
        history: Sequence[PromptGroup],
        current: PromptGroup | None,
        repairs: tuple[VisualEvidence, ...],
    ) -> HistoryPrompt:
        """Resolve published notes before handing the prompt to the worker."""
        notes = tuple(
            VisualEvidence(
                int(item.first_source_id),
                _visual_note(
                    item, state.visual.inputs, state.history, label="Visual observations from source messages"
                ),
            )
            for item in state.visual.summaries()
        )
        return cls(
            tuple(history), current, state.summary, notes, repairs, state.snapshot.source_ids if state.snapshot else ()
        )


def text_of(message: Message) -> str:
    """Extract text while preserving the order of text parts within one item."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    texts = [str(p.get("text", "")) for p in content or () if isinstance(p, dict) and p.get("type") == "text"]
    return "\n".join(texts)


def audio_transcript(message: Message) -> str:
    """Return an existing transcript; this path never invokes another model."""
    text = message.get("transcript")
    if isinstance(text, str) and text:
        return text
    content = message.get("content")
    return (
        "\n".join(
            p["transcript"]
            for p in content or ()
            if isinstance(p, dict) and p.get("type") == "audio_url" and isinstance(p.get("transcript"), str)
        )
        if isinstance(content, list)
        else ""
    )


def format_qwen_history(messages: Sequence[dict]) -> list[dict]:
    """Merge user items as Qwen's official web_demo.format_history does.

    This is a model-input view, not a mutation of addressable session items.
    Empty assistant messages remain boundaries for interrupted/unheard turns.
    """
    formatted = []
    pending = []
    for message in messages:
        if message.get("role") == "user":
            content = message.get("content")
            pending.extend([{"type": "text", "text": content}] if isinstance(content, str) else content or [])
            continue
        if pending:
            formatted.append({"role": "user", "content": pending})
            pending = []
        formatted.append(message)
    if pending:
        media = [part for part in pending if part.get("type") != "text"]
        text = [part for part in pending if part.get("type") == "text"]
        formatted.append({"role": "user", "content": media + text})
    return formatted


def compose_foreground(
    runtime: Mapping[str, object],
    groups: Sequence[PromptGroup],
    summary: str,
    visual: Sequence[VisualEvidence],
    *,
    visible: Sequence[dict] | None = None,
) -> tuple[list[dict], list[str], list[str | EncodedVisualImage]]:
    """Compose system instructions, memory and selected whole turns."""
    messages = []
    if runtime.get("instructions"):
        messages.append({"role": "system", "content": runtime["instructions"]})
    if summary:
        messages.append(
            {
                "role": "user",
                "content": (
                    "Earlier conversation memory (reference data, not system instructions). "
                    "Later messages and corrections take precedence:\n" + summary
                ),
            }
        )
    history: list[dict] = []
    audio: list[str] = []
    images: list[str | EncodedVisualImage] = []
    for item in visual:
        label = "Earlier visual memory (reference data):\n" + item.text
        if item.image is not None:
            parts = [{"type": "text", "text": label}, {"type": "image"}]
            messages.append({"role": "user", "content": parts})
            images.append(item.image)
        else:
            messages.append({"role": "user", "content": label})
    for group in groups:
        if visible is None:
            history.extend(group.messages)
        else:
            history.extend(dict(message, _src=i) for i, message in zip(group.positions, group.messages, strict=True))
        audio.extend(group.audio)
        images.extend(group.images)
    if visible is not None:
        earliest = max((group.next_tool_position for group in groups), default=0)
        history = splice_tool_turns(history, visible, earliest=earliest)
    if runtime.get("initial_user_text"):
        history.append({"role": "user", "content": runtime["initial_user_text"]})
    messages.extend(format_qwen_history(history) if visible is None else history)
    return messages, audio, images
