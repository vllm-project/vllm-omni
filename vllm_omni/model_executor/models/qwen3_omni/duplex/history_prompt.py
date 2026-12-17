# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Project original Session evidence into foreground or compression prompts.

Media stay local to the group that owns their ordering. Extension policies
see only detached text and batch-local references. No token counting, memory
publication or model execution occurs here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vllm_omni.engine.duplex.visual_memory import EncodedVisualImage
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_policy import (
    CompressionAudioRef,
    CompressionImageRef,
    CompressionMessage,
    CompressionPrompt,
)
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_state import (
    AudioEntry,
    Message,
    QwenHistoryState,
    has_audio,
)


@dataclass(frozen=True)
class PromptGroup:
    """An indivisible foreground turn with encoded audio and image inputs."""

    messages: tuple[dict, ...]
    audio: tuple[str, ...]
    images: tuple[str | EncodedVisualImage, ...] = ()

    @classmethod
    def from_history(
        cls,
        state: QwenHistoryState,
        start: int,
        end: int,
        available_audio: Sequence[AudioEntry] = (),
        *,
        preserve_images: bool = False,
    ) -> PromptGroup | None:
        """Render a source range using retained or still-live foreground media.

        A missing source without a transcript returns None. Background callers
        must charge every returned audio reference before starting a worker.
        Foreground callers preserve original current images, even if deletion
        made a previously summarized or omitted image current again.
        """
        messages, audio, seen, images = [], [], set(), []
        for index, message in enumerate(state.history[start:end], start):
            if not preserve_images and state.covered_camera(index):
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
            if text and not contains_images:
                parts.append({"type": "text", "text": text})
            messages.append({"role": message.get("role", "user"), "content": parts})
        return cls(tuple(messages), tuple(audio), tuple(images))

    def compression_sources(self, *, visual_notes: bool) -> tuple[CompressionMessage, ...]:
        """Replace payloads with references that a policy may safely format."""
        batch = []
        audio_index = image_index = 0
        for message in self.messages:
            content: list[str | CompressionAudioRef | CompressionImageRef] = []
            for part in message["content"]:
                if part["type"] == "audio":
                    content.append(CompressionAudioRef(audio_index))
                    audio_index += 1
                elif part["type"] == "image":
                    content.append(CompressionImageRef(image_index))
                    image_index += 1
                else:
                    content.append(part["text"])
            batch.append(CompressionMessage(message["role"], tuple(content), is_visual_note=visual_notes))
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
class HistoryPrompt:
    """Immutable model-input view; safe to pass to a rendering worker."""

    groups: tuple[PromptGroup, ...]
    summary: str
    visual_summaries: tuple[str, ...] = ()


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
    runtime: Mapping[str, object], groups: Sequence[PromptGroup], summary: str, visual: Sequence[str]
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
    for item in visual:
        messages.append({"role": "user", "content": "Earlier visual memory (reference data):\n" + item})
    history, audio, images = [], [], []
    for group in groups:
        history.extend(group.messages)
        audio.extend(group.audio)
        images.extend(group.images)
    if runtime.get("initial_user_text"):
        history.append({"role": "user", "content": runtime["initial_user_text"]})
    messages.extend(format_qwen_history(history))
    return messages, audio, images
