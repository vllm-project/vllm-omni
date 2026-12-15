# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen original-history capacity checks and bounded-history request rendering."""

from __future__ import annotations

import asyncio
from binascii import Error as Base64DecodeError
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ParamSpec, TypeVar

import numpy as np
import pybase64
from PIL import Image
from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.engine.duplex.contracts import DuplexInputCapacity
from vllm_omni.engine.duplex.plugin import (
    DuplexAuxiliaryPolicy,
    DuplexAuxiliaryRequest,
    DuplexInputCapacityError,
    DuplexRuntimeConfigError,
)
from vllm_omni.engine.duplex.session.visual_history import VisualWork
from vllm_omni.engine.duplex.text_folding import fit_text_excerpt
from vllm_omni.engine.duplex.visual_memory import EncodedVisualImage, VisualFrame, VisualSummary
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_policy import (
    AudioEntry,
    CompressionAudioRef,
    CompressionImageRef,
    CompressionMessage,
    CompressionPrompt,
    CompressionRetry,
    HistoryFold,
    HistoryLimits,
    HistoryWork,
    Message,
    QwenHistoryState,
    RetainedAudio,
    audio_pressure_cutoff,
    has_audio,
    has_unanswered_user_input,
    is_camera_observation,
    load_history_policy,
    original_turn_ranges,
    turn_ranges,
)
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_visual import (
    decode_image,
    source_video_time_range,
    visual_summary_text,
)

if TYPE_CHECKING:
    from transformers import ProcessorMixin
    from vllm.config import ModelConfig

logger = init_logger(__name__)
HISTORY_PROMPT = "qwen_history_prompt"
MAX_COMPRESSION_ATTEMPTS = 8
WorkerArgs = ParamSpec("WorkerArgs")
WorkerResult = TypeVar("WorkerResult")


@dataclass(frozen=True)
class PromptGroup:
    """An indivisible foreground turn with encoded audio and image inputs."""

    messages: tuple[dict, ...]
    audio: tuple[str, ...]
    images: tuple[str | EncodedVisualImage, ...] = ()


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


class QwenHistoryRuntime:
    """Render Qwen inputs and validate policy results against effective history.

    Bind the server processor and model limits before preparing requests.
    Session state is mutated only on the runner loop; feature extraction runs
    on immutable prompt snapshots in a worker and is joined on cancellation.
    """

    def __init__(self, name: str, options: Mapping[str, object], *, summary_during_audio: bool = False) -> None:
        """Load the configured strategy and reject invalid resource limits."""
        self.summary_during_audio = summary_during_audio
        self.policy = load_history_policy(name)
        self.behavior = self.policy.behavior
        self.limits = HistoryLimits.from_options(options)
        self.processor: ProcessorMixin | None = None
        self.max_model_len = 0
        self.max_audio = self.limits.max_audio_items
        self.max_images = self.limits.max_visual_items

    def bind(self, processor: ProcessorMixin, model_config: ModelConfig | None) -> None:
        """Bind initialized processor/model capacity; reject unusable context limits."""
        self.processor = processor
        if model_config is not None:
            self.max_model_len = int(model_config.max_model_len)
            mm = getattr(model_config, "multimodal_config", None)
            if mm is not None:
                audio_limit = mm.get_limit_per_prompt("audio")
                image_limit = mm.get_limit_per_prompt("image")
                audio_cap = self.behavior.audio_cache_items
                if self.behavior.audio_retention == "bounded" and audio_cap is None:
                    audio_cap = self.limits.max_audio_items
                image_cap = self.behavior.prompt_images
                self.max_audio = audio_limit if audio_cap is None else min(audio_cap, audio_limit)
                self.max_images = image_limit if image_cap is None else min(image_cap, image_limit)
        if self.limits.max_context_tokens is not None:
            self.max_model_len = min(self.max_model_len, self.limits.max_context_tokens)
        if self.uses_history_context and self.max_model_len <= self.limits.summary_tokens:
            raise DuplexRuntimeConfigError("Qwen history policy requires a context limit larger than the summary")
        if (
            self.uses_history_context
            and self.policy.compress_visual_history
            and self.max_model_len <= self.limits.visual_summary_tokens
        ):
            raise DuplexRuntimeConfigError(
                "Qwen visual history requires visual_summary_tokens below the effective model context limit"
            )

    @property
    def uses_history_context(self) -> bool:
        """Whether rendering requires the Session's summary/source context."""
        return not self.behavior.original_messages

    def select_original(self, state: QwenHistoryState, history: Sequence[Message]) -> list[tuple[int, int]]:
        """Run original-history selection on the Session owner without copying media."""
        state.history = tuple(history)
        selected = self.policy.select(state, self.limits)
        valid, last = set(original_turn_ranges(history)), 0
        for start, end in selected:
            if (start, end) not in valid or start < last:
                raise ValueError("History policy selected invalid or unordered original groups")
            last = end
        if has_unanswered_user_input(history) and last != len(history):
            raise ValueError("History policy must preserve the current turn")
        return selected

    @staticmethod
    def validate_history(history: Sequence[Message]) -> None:
        """Reject unsupported media/tools instead of silently discarding them."""
        for message in history:
            content = message.get("content")
            if isinstance(content, list) and any(
                isinstance(p, dict) and p.get("type") in {"image", "video_url", "video"} for p in content
            ):
                raise DuplexRuntimeConfigError(
                    "Qwen history accepts text, audio and image_url; send video frames as input_image items"
                )
            if message.get("role") in {"tool", "function"} or message.get("tool_calls"):
                raise DuplexRuntimeConfigError("Experimental Qwen history policies do not support tools")

    def create_state(self) -> QwenHistoryState:
        """Install deployment limits before any history admission or planning."""
        return QwenHistoryState(limits=self.limits)

    def group(
        self,
        state: QwenHistoryState,
        start: int,
        end: int,
        available_audio: Sequence[AudioEntry] = (),
        *,
        preserve_images: bool = False,
        for_compression: bool = False,
    ) -> PromptGroup | None:
        """Render a source range using retained or still-live foreground media.

        A missing source without a transcript returns None. Background callers
        must charge every returned audio reference before starting a worker.
        Foreground callers preserve original current images, even if deletion
        made a previously summarized or omitted image current again.
        """
        messages, audio, seen, images = [], [], set(), []
        # Once a camera observation is represented by visual memory, charging
        # its timestamp and placeholder again would eventually evict dialogue.
        compact_camera = self.limits.visual_tail_tokens is not None and not preserve_images
        for index, message in enumerate(state.history[start:end], start):
            if (for_compression or compact_camera) and is_camera_observation(
                message, require_timestamp=not for_compression
            ):
                content = message["content"]
                image_parts = [i for i, part in enumerate(content) if part.get("type") == "image_url"]
                if image_parts and all(state.visual.covered_image(index, i) for i in image_parts):
                    continue
            parts = []
            text = text_of(message)
            if has_audio(message):
                binding = next(
                    (
                        (contents, payload["audio"])
                        for contents, payload in reversed(available_audio)
                        if any(message.get("content") is c for c in contents)
                        and isinstance(payload.get("audio"), str)
                        and payload["audio"]
                    ),
                    None,
                )
                retained = state.audio_for(message)
                if binding is None and retained is not None:
                    binding = retained.contents, retained.encoded
                encoded = binding[1] if binding is not None else None
                binding_key = tuple(id(content) for content in binding[0]) if binding is not None else ()
                if encoded is None:
                    transcript = audio_transcript(message)
                    if not transcript:
                        return None
                    text = "\n".join(filter(None, (text, transcript)))
                elif binding_key not in seen:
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
                elif contains_images and isinstance(part, dict) and part.get("type") == "audio_url" and encoded is None:
                    parts.append({"type": "text", "text": audio_transcript(message)})
            if text and not contains_images:
                parts.append({"type": "text", "text": text})
            messages.append({"role": message.get("role", "user"), "content": parts})
        return PromptGroup(tuple(messages), tuple(audio), tuple(images))

    def foreground(
        self, state: QwenHistoryState, payload: Mapping[str, object], available_audio: Sequence[AudioEntry] = ()
    ) -> HistoryPrompt:
        """Preserve the complete current turn or raise an explicit input error.

        The current payload need not fit the background retention pool. It is
        still subject to the actual foreground model context/audio limits.
        """
        groups = []
        last = 0
        encoded = payload.get("audio")
        turns = turn_ranges(state.history)
        unanswered = has_unanswered_user_input(state.history)
        current_contents = []
        unbound_contents = []
        current_start = turns[-1][0] if unanswered else len(state.history)
        for message in state.history[current_start:]:
            if has_audio(message):
                content = message.get("content")
                current_contents.append(content)
                if state.audio_for(message) is None and not any(
                    any(content is old for old in contents) for contents, _ in available_audio
                ):
                    unbound_contents.append(content)
        submitted = isinstance(encoded, str) and bool(encoded)
        sources = list(available_audio)
        if submitted and unbound_contents:
            # A deleted assistant can join previously distinct audio turns.
            # Preserve known bindings; this fallback only fills missing sources.
            sources.append((tuple(unbound_contents), payload))
        valid = set(turns)
        for start, end in self.policy.select(state, self.limits):
            if (start, end) not in valid or start < last:
                raise ValueError("History policy selected invalid or unordered turn ranges")
            last = end
            is_current = end == len(state.history) and unanswered
            group = self.group(
                state,
                start,
                end,
                sources,
                preserve_images=is_current,
            )
            if group is not None and not group.messages and end == len(state.history):
                # Removing later dialogue can make a covered observation
                # the only current input to a camera-only response.
                group = self.group(state, start, end, sources, preserve_images=True)
            if group is None and is_current:
                raise DuplexRuntimeConfigError("Current input contains unavailable audio without a transcript")
            if group is not None and group.messages:
                groups.append(group)
        if state.history and last != len(state.history):
            raise ValueError("History policy must preserve the current turn")
        if submitted and not current_contents:
            audio_message = {"role": "user", "content": [{"type": "audio"}]}
            if groups and unanswered:
                current = groups.pop()
                groups.append(
                    PromptGroup((*current.messages, audio_message), (*current.audio, encoded), current.images)
                )
            else:
                groups.append(PromptGroup((audio_message,), (encoded,)))
        if not groups:
            raise DuplexRuntimeConfigError("No usable current input for Qwen history policy")
        return HistoryPrompt(tuple(groups), state.summary, visual_summary_text(state.visual, state.history))

    def _render(
        self, messages: list[dict], encoded: Sequence[str], images: Sequence[str | EncodedVisualImage] = ()
    ) -> tuple[dict, int]:
        """Expand media tokens in a worker and return the exact input length."""
        assert self.processor is not None
        if len(encoded) > self.max_audio or len(images) > self.max_images:
            return {}, self.max_model_len + 1
        audios = []
        for value in encoded:
            array = np.frombuffer(pybase64.b64decode(value, validate=True), dtype="<f4").copy()
            if not array.size or not np.isfinite(array).all():
                raise ValueError("Invalid retained Qwen audio")
            audios.append(array)
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # Use the model processor's expanded audio tokens, not the single
        # placeholder token. Run in a worker: feature extraction is CPU work.
        decoded_images = [decode_image(value) if isinstance(value, str) else value.decode() for value in images]
        count = self._input_tokens(prompt, audios, decoded_images)
        mm = {}
        if audios:
            mm["audio"] = [(a, 16000) for a in audios]
        if decoded_images:
            mm["image"] = decoded_images
        return {"prompt": prompt, "multi_modal_data": mm}, count

    def _input_tokens(self, prompt: str, audio: Sequence[np.ndarray], images: Sequence[Image.Image]) -> int:
        """Count the exact rendered template and processor-expanded media."""
        assert self.processor is not None
        if images and not audio:
            count = self._image_input_tokens(prompt, images)
            if count is not None:
                return count
        if audio or images:
            media = {}
            if audio:
                media["audio"] = audio
            if images:
                media["images"] = images
            processed = self.processor(text=[prompt], **media, return_tensors="np")
            return len(processed["input_ids"][0])
        return len(self.processor.tokenizer(text=[prompt])["input_ids"][0])

    def _image_input_tokens(self, prompt: str, images: Sequence[Image.Image]) -> int | None:
        """Use native patch geometry without computing discarded pixel features."""
        assert self.processor is not None
        image_processor = getattr(self.processor, "image_processor", None)
        patches = getattr(image_processor, "get_number_of_image_patches", None)
        merge = getattr(image_processor, "merge_size", None)
        token = getattr(self.processor, "image_token", None)
        if (
            not callable(patches)
            or not isinstance(merge, int)
            or merge <= 0
            or not isinstance(token, str)
            or not token
            or getattr(image_processor, "do_resize", None) is not True
        ):
            return None
        other_tokens = (
            getattr(self.processor, "audio_token", None),
            getattr(self.processor, "video_token", None),
            "<|audio_placeholder|>",
            "<|image_placeholder|>",
            "<|video_placeholder|>",
        )
        if any(isinstance(value, str) and value and value in prompt for value in other_tokens):
            return None
        parts = prompt.split(token)
        if len(parts) != len(images) + 1:
            return None
        expanded = [parts[0]]
        merge_area = merge**2
        for image, suffix in zip(images, parts[1:]):
            count = patches(image.height, image.width)
            if count <= 0 or count % merge_area:
                return None
            expanded.extend((token * (count // merge_area), suffix))
        return len(self.processor.tokenizer(text=["".join(expanded)])["input_ids"][0])

    def input_capacity(self, *, audio_count: int, image_count: int, output_tokens: int) -> DuplexInputCapacity | None:
        """Check media counts and request one exact check after engine preprocessing.

        No feature extraction is performed here. The engine checks its expanded
        input before submission, reusing the features it will send to the model.
        """
        if self.behavior.overflow != "reject" or self.max_model_len <= 0:
            return None
        if audio_count > self.max_audio or image_count > self.max_images:
            raise DuplexInputCapacityError(
                f"Original history has {audio_count} audio inputs and {image_count} images; "
                f"request limits are {self.max_audio} audio inputs and {self.max_images} images. "
                "Delete source items or select an explicit history policy."
            )
        return DuplexInputCapacity(self.max_model_len, output_tokens)

    def build_foreground(self, context: HistoryPrompt, runtime: Mapping[str, object], output_tokens: int) -> dict:
        """Fit old turns behind current input and report clipping once per build.

        Runs in the foreground preparation worker. Only logs request-local
        counters; it never mutates the live Session or its memory state.
        """

        def render(groups: Sequence[PromptGroup], summary: str, visual: Sequence[str]) -> tuple[dict, int]:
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
            # Keep quoted memories outside the user turn. The chat template
            # concatenates adjacent text parts without a separator.
            history, audio, images = [], [], []
            for group in groups:
                history.extend(group.messages)
                audio.extend(group.audio)
                images.extend(group.images)
            if runtime.get("initial_user_text"):
                history.append({"role": "user", "content": runtime["initial_user_text"]})
            messages.extend(format_qwen_history(history))
            return self._render(messages, audio, images)

        groups = [context.groups[-1]]
        summary = context.summary
        visual = list(context.visual_summaries)
        prompt, count = render(groups, summary, visual)
        if count + output_tokens > self.max_model_len and summary:
            summary = ""
            prompt, count = render(groups, summary, visual)
        while count + output_tokens > self.max_model_len and visual:
            visual.pop(0)
            prompt, count = render(groups, summary, visual)
        if count + output_tokens > self.max_model_len:
            raise DuplexInputCapacityError("Current input and reserved output exceed Qwen context capacity")
        if len(context.groups) > 1:
            candidate, count = render(context.groups, summary, visual)
            if count + output_tokens <= self.max_model_len:
                groups = list(context.groups)
                prompt = candidate
            else:
                lower, upper = 1, len(context.groups)
                while upper - lower > 1:
                    size = (lower + upper) // 2
                    candidate, count = render(context.groups[-size:], summary, visual)
                    if count + output_tokens <= self.max_model_len:
                        lower, prompt = size, candidate
                    else:
                        upper = size
                groups = list(context.groups[-lower:])
        voice = runtime.get("voice")
        if isinstance(voice, str) and voice:
            prompt["additional_information"] = {"speaker": [voice]}
        trimmed = len(context.groups) - len(groups)
        summary_dropped = int(bool(context.summary) and not summary)
        logger.debug(
            "Qwen history foreground degraded=%d trimmed_turns=%d summary_dropped=%d",
            int(bool(trimmed or summary_dropped)),
            trimmed,
            summary_dropped,
        )
        return prompt

    def work(self, state: QwenHistoryState) -> HistoryWork | None:
        """Validate a policy-selected prefix and bind it to the current sources."""
        batch = self.policy.next_batch(state, self.limits, max_audio=self.max_audio)
        if batch is None:
            return None
        start, end = batch
        if state.partial is not None:
            end = state.partial.end
        boundaries = {b for _, b in turn_ranges(state.history)}
        if start != state.processed or not start < end <= len(state.history) or end not in boundaries:
            raise ValueError("History policy selected an invalid compression range")
        return HistoryWork(
            start, end, state.sources[:end], state.generation, state.summary, state.summary_node_id, state.partial
        )

    def _render_compression(self, group: PromptGroup, previous_memory: str) -> tuple[dict, int, float]:
        """Run the policy on detached sources, preserving media binding order.

        Called afresh for every capacity-reduced batch, in the joined CPU
        worker. Policies receive references, never retained media payloads.
        """
        batch = []
        audio_index = image_index = 0
        for message in group.messages:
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
            batch.append(CompressionMessage(message["role"], tuple(content)))
        compression = self.policy.build_compression(tuple(batch), previous_memory, self.limits)
        if not isinstance(compression, CompressionPrompt):
            raise TypeError("History policy build_compression must return CompressionPrompt")
        references = [part.index for part in compression.content if isinstance(part, CompressionAudioRef)]
        if any(type(index) is not int for index in references) or references != list(range(len(group.audio))):
            raise ValueError("Compression must preserve every batch audio reference exactly once and in order")
        image_refs = [part.index for part in compression.content if isinstance(part, CompressionImageRef)]
        if any(type(index) is not int for index in image_refs) or image_refs != list(range(len(group.images))):
            raise ValueError("Compression must preserve every batch image reference exactly once and in order")
        parts = []
        for part in compression.content:
            if isinstance(part, CompressionAudioRef):
                parts.append({"type": "audio"})
            elif isinstance(part, CompressionImageRef):
                parts.append({"type": "image"})
            else:
                parts.append({"type": "text", "text": part})
        messages = [
            {"role": "system", "content": compression.instructions},
            {"role": "user", "content": parts},
        ]
        prompt, count = self._render(messages, group.audio, group.images)
        return prompt, count, compression.temperature

    def _source_tokens(self, group: PromptGroup) -> int:
        """Count one original turn, with its template and processor-expanded media.

        Called only in a joined worker. A corrupt image needs the existing
        visual-preparation path to classify it; report pressure without claiming
        coverage or mutating the source here.
        """
        try:
            return self._render(list(group.messages), group.audio, group.images)[1]
        except (Base64DecodeError, OSError, SyntaxError):
            if not group.images:
                raise
            return self.max_model_len + 1

    async def _with_audio(
        self,
        state: QwenHistoryState,
        group: PromptGroup,
        function: Callable[WorkerArgs, WorkerResult],
        *args: WorkerArgs.args,
        **kwargs: WorkerArgs.kwargs,
    ) -> WorkerResult:
        """Charge borrowed audio during a CPU worker, including cancellation cleanup.

        The caller checks per-turn media capacity before borrowing references.
        Neither counting nor compression may hide foreground-cache fallbacks
        from the strategy's retention accounting.
        """
        held = {id(audio.encoded): audio for audio in state.audio}
        unique_audio = {id(value): value for value in group.audio}
        selected = [held.get(key) or RetainedAudio((), value, "") for key, value in unique_audio.items()]
        before = {id(audio.encoded) for audio in state.held_audio}
        state.preparing = {id(audio): audio for audio in selected}
        del held
        if before != {id(audio.encoded) for audio in state.held_audio}:
            state.media_revision += 1
            state.trim_audio(self.limits)
        try:
            return await self._joined_worker(function, *args, **kwargs)
        finally:
            before = {id(audio.encoded) for audio in state.held_audio}
            state.preparing.clear()
            if before != {id(audio.encoded) for audio in state.held_audio}:
                state.media_revision += 1

    @staticmethod
    def _cost_view(state: QwenHistoryState, start: int, end: int, group: PromptGroup) -> Hashable | None:
        """Identify the rendered media without retaining its encoded payloads.

        Public revisions cover text/URL changes. Retained audio keys cover PCM
        rebinding; visual markers cover publication/decoding failures. A live
        fallback without a retained key is counted afresh rather than cached.
        """
        audio = []
        for value in group.audio:
            keys = tuple(
                item.key
                for item in state.audio
                if item.encoded is value and any(item.belongs_to(message) for message in state.history[start:end])
            )
            if not keys:
                return None
            audio.append(keys)
        images = tuple(
            (item.source, item.part_index, "omitted", item.message_index)
            if index in state.visual.omitted
            else (item.source, item.part_index, "covered", item.message_index)
            if index < state.visual.covered
            else (item.source, item.part_index, "original")
            for index, item in enumerate(state.visual.inputs)
            if start <= item.message_index < end
        )
        return tuple(audio), images

    async def _token_work(
        self, state: QwenHistoryState, work: HistoryWork, audio_provider: Callable[[], Sequence[AudioEntry]] | None
    ) -> HistoryWork | None:
        """Fit candidate turns to independent original-token retention and batch targets.

        Turn costs include chat-template and expanded media tokens, summed over
        the unsummarized originals. Stored memory and compression instructions
        are excluded from these soft targets and included in the final hard
        request-capacity check. Source changes during counting discard the plan.
        """
        if work.previous_partial is not None:
            return work
        sources = state.sources
        media_revision = state.media_revision
        costs = []
        total_tokens = batch_tokens = 0
        batch_end, batch_ready = work.start, False
        keep = self.limits.keep_recent_dialogue_tokens
        for start, end in turn_ranges(state.history):
            if end <= work.start:
                continue
            # A later assistant item can extend an already summarized turn.
            # Count only its unprocessed suffix, never the published prefix.
            start = max(start, work.start)
            if self.limits.recent_tokens is None and end > work.end:
                break
            group = self.group(state, start, end, audio_provider() if audio_provider else ())
            count = 0
            if group is not None and group.messages:
                held = {id(audio.encoded): audio.encoded for audio in state.held_audio}
                held.update((id(value), value) for value in group.audio)
                can_count = (
                    len(held) <= self.limits.max_audio_items
                    and sum(map(len, held.values())) <= self.limits.max_audio_bytes
                )
                del held  # Counting must not pin other pool entries across the await.
                if not can_count:
                    # Count conservatively until actual compression can borrow
                    # this fallback. Estimation alone must not evict live audio.
                    count = self.max_model_len + 1
                else:
                    refs = sources[start:end]
                    view = self._cost_view(state, start, end, group)
                    cached = state.source_costs.get(refs, view) if view is not None else None
                    if cached is not None:
                        count = cached
                    else:
                        count = await self._with_audio(state, group, self._source_tokens, group)
                        if state.sources[: len(sources)] != sources or not state.matches(work, state.history):
                            return None
                        if view is not None and self._cost_view(state, start, end, group) == view:
                            state.source_costs.put(refs, view, count)
            if state.sources[: len(sources)] != sources or not state.matches(work, state.history):
                return None
            costs.append((start, end, count))
            total_tokens += count
            if not batch_ready and end <= work.end:
                if (
                    self.limits.chunk_tokens is not None
                    and batch_end > work.start
                    and batch_tokens + count > self.limits.chunk_tokens
                ):
                    batch_ready = True
                else:
                    batch_end = end
                    batch_tokens += count
                    batch_ready = end == work.end or (
                        self.limits.chunk_tokens is not None and batch_tokens >= self.limits.chunk_tokens
                    )
            if (
                keep is None
                and batch_ready
                and (self.limits.recent_tokens is None or total_tokens > self.limits.recent_tokens)
            ):
                break  # Later sources cannot change this trigger or batch.
        cutoff = work.end
        if self.limits.recent_tokens is not None:
            # Once triggered, fill the independent batch target rather than
            # summarizing only the small amount just above the recent target.
            # Media pressure can still require a prefix below the token trigger.
            if total_tokens <= self.limits.recent_tokens:
                cutoff = audio_pressure_cutoff(state, self.limits, self.max_audio)
            elif keep is not None:
                # A camera run has its own retention target. Walk the dialogue
                # backwards and keep the largest suffix of whole turns that fits.
                # A zero-length prefix still signals the visual trigger to prepare().
                cutoff = audio_pressure_cutoff(state, self.limits, self.max_audio)
                for start, stop, count in reversed(costs):
                    if stop == start + 1 and is_camera_observation(state.history[start], require_timestamp=True):
                        continue
                    if count > keep:
                        cutoff = max(cutoff, min(stop, work.end))
                        break
                    keep -= count
                if cutoff == work.start:
                    return replace(work, end=work.start, sources=state.sources[: work.start], source_tokens=0)
        end, batch_tokens = work.start, 0
        for start, stop, count in costs:
            if start >= cutoff or stop > work.end:
                break
            if (
                self.limits.chunk_tokens is not None
                and end > work.start
                and batch_tokens + count > self.limits.chunk_tokens
            ):
                break
            end = stop
            batch_tokens += count
            if self.limits.chunk_tokens is not None and batch_tokens >= self.limits.chunk_tokens:
                break
        return (
            replace(
                work,
                end=end,
                sources=state.sources[:end],
                source_tokens=batch_tokens if state.media_revision == media_revision else None,
            )
            if end > work.start
            else None
        )

    def _prepare_compression(
        self, group: PromptGroup, work: HistoryWork, *, allow_fold: bool
    ) -> tuple[dict, int, float, HistoryWork]:
        """Fit an indivisible text turn by privately folding labeled excerpts."""
        previous = work.previous_partial.text if work.previous_partial else work.previous_summary
        prompt, count, temperature = {}, self.max_model_len + 1, 0.0
        if work.previous_partial is None:
            source_fits = (
                self.limits.chunk_tokens is None
                or bool(group.audio or group.images)
                or (work.source_tokens if work.source_tokens is not None else self._source_tokens(group))
                <= self.limits.chunk_tokens
            )
            if source_fits:
                prompt, count, temperature = self._render_compression(group, previous)
                if count + self.limits.summary_tokens <= self.max_model_len:
                    return prompt, count, temperature, work
        if not allow_fold or group.audio or group.images:
            return prompt, count, temperature, work
        lines, spans = [], []
        offset = 0
        for index, message in enumerate(group.messages, work.start + 1):
            text = "\n".join(part["text"] for part in message["content"] if part["type"] == "text")
            if not text:
                continue
            label = f"[{index}] {message['role']}: "
            line = label + text
            spans.append((offset, offset + len(label), offset + len(line), label))
            lines.append(line)
            offset += len(line) + 1
        transcript = "\n".join(lines)

        def render(excerpt: str) -> tuple[dict, int, float, int]:
            quoted = PromptGroup(({"role": "user", "content": [{"type": "text", "text": excerpt}]},), ())
            source_tokens = self._source_tokens(quoted) if self.limits.chunk_tokens is not None else 0
            if self.limits.chunk_tokens is not None and source_tokens > self.limits.chunk_tokens:
                return {}, self.max_model_len + 1, 0.0, source_tokens
            prompt, count, temperature = self._render_compression(quoted, previous)
            return prompt, count, temperature, source_tokens

        fitted = fit_text_excerpt(
            transcript,
            spans,
            offset=work.previous_partial.offset if work.previous_partial else 0,
            max_chars=None,
            render=render,
            fits=lambda result: (
                result[1] + self.limits.summary_tokens <= self.max_model_len
                and (self.limits.chunk_tokens is None or result[3] <= self.limits.chunk_tokens)
            ),
        )
        if fitted is None:
            # An already partial turn must remain pending when even one source
            # character no longer fits; it must never publish partial coverage.
            if self.limits.chunk_tokens is not None:
                logger.warning(
                    "Qwen history cannot fit a labeled excerpt with chunk_tokens=%d and context=%d; "
                    "sources remain pending",
                    self.limits.chunk_tokens,
                    self.max_model_len,
                )
            return {}, self.max_model_len + 1, temperature, work
        (prompt, count, temperature, _), stop = fitted
        return prompt, count, temperature, replace(work, end_offset=stop, complete=stop == len(transcript))

    async def _recent_visual_end(self, state: QwenHistoryState, work: HistoryWork) -> int | None:
        """Keep a suffix of original images instead of compressing the entire trigger.

        The dialogue chunk target does not define visual eligibility. Count the
        original visual suffix independently, including images beyond a fitted
        dialogue batch. Cache only source references and numeric costs.
        """
        remaining = self.limits.visual_tail_tokens or self.limits.recent_tokens
        if remaining is None:
            return work.end
        end, seen = work.end, set()
        for item in reversed(state.visual.inputs[state.visual.covered :]):
            index = item.message_index
            if index in seen:
                continue
            seen.add(index)
            group = self.group(state, index, index + 1, preserve_images=True)
            if group is None:
                break
            refs = state.sources[index : index + 1]
            view = ("original_visual_tail", self._cost_view(state, index, index + 1, group))
            count = state.source_costs.get(refs, view)
            if count is None:
                count = await self._with_audio(state, group, self._source_tokens, group)
                if not state.matches(work, state.history):
                    return None
                state.source_costs.put(refs, view, count)
            if count > remaining:
                break
            remaining -= count
            end = min(end, index)
        return end

    def _visual_work(
        self, state: QwenHistoryState, work: HistoryWork | None, *, recent_end: int | None = None
    ) -> VisualWork | None:
        if not self.policy.compress_visual_history or self.max_images <= 0:
            return None
        completed_end = len(state.history)
        if has_unanswered_user_input(state.history):
            completed_end = turn_ranges(state.history)[-1][0]
        if recent_end is not None:
            uncovered = state.visual.inputs[state.visual.covered :]
            pressure_end = (
                uncovered[len(uncovered) - self.max_images].message_index + 1
                if len(uncovered) >= self.max_images
                else 0
            )
            completed_end = min(completed_end, max(recent_end, pressure_end))
        return state.visual.plan(
            required_end=work.end
            if work
            else (
                0 if self.limits.recent_tokens is not None else max(0, len(state.history) - self.limits.recent_messages)
            ),
            completed_end=completed_end,
            max_images=self.max_images,
        )

    @staticmethod
    def _source_key(work: HistoryWork | VisualWork) -> Hashable:
        if isinstance(work, VisualWork):
            # Source URLs remain in model state; avoid making the runtime's
            # scheduling key another owner of the whole visual history.
            return ("visual", work.generation, work.source, work.start, work.end)
        return (work.start, work.end, work.sources, work.generation)

    def _planning_key(self, state: QwenHistoryState, work: HistoryWork | VisualWork) -> Hashable:
        """Include every source whose growth can change an unmeasured token trigger."""
        key = self._source_key(work)
        if self.limits.recent_tokens is not None and isinstance(work, HistoryWork):
            # The message batch may stay unchanged while later originals push
            # the total over the token trigger. A completed no-op must wake again.
            # An all-corrupt visual admission can also finish without a model
            # request, leaving dialogue eligible under the same source versions.
            visual_progress = (state.visual.admitted, state.visual.covered, state.visual.memory.generation)
            return ("token_budget", key, state.sources[work.end :], visual_progress)
        return key

    def _token_plan(self, state: QwenHistoryState) -> tuple[Hashable, HistoryWork | VisualWork] | None:
        """Reuse a fitted request's identity across retries and unrelated appends.

        The proposal identifies the scheduling attempt; only the fitted work
        identifies summary evidence. They retire together when that work changes.
        """
        if state.token_plan is not None and self.source_matches(state, state.token_plan[1]):
            fitted = state.token_plan[1]
            if isinstance(fitted, VisualWork):
                return state.token_plan
            proposed = self.work(state)
            if proposed is not None and proposed.end >= fitted.end:
                return state.token_plan[0], replace(fitted, source_tokens=None)
        state.token_plan = None
        return None

    def policy_for(
        self, state: QwenHistoryState, history: Sequence[Message], history_revision: int | None = None
    ) -> DuplexAuxiliaryPolicy | None:
        """Cache unchanged plans; complete pending visual evidence before text."""
        key = (self, history_revision, state.generation, state.media_revision, bool(state.preparing))
        if history_revision is not None and state.policy_cache_key == key:
            source = state.cached_source_key
            return (
                None
                if source is None
                else DuplexAuxiliaryPolicy(
                    source_key=source,
                    allow_during_response=self.summary_during_audio,
                    after_interaction_stage=0 if self.summary_during_audio else None,
                )
            )
        self.validate_history(history)
        state.reconcile(history)
        plan = self._token_plan(state)
        if plan is not None:
            source = plan[0]
            selected = plan[1]
        else:
            text_work = self.work(state)
            # Token eligibility is measured off-loop during prepare(). Do not
            # use unmeasured candidates to compress images before the trigger.
            work = self._visual_work(state, None if self.limits.recent_tokens is not None else text_work) or text_work
            source = None if work is None else self._planning_key(state, work)
            selected = work
        retry = state.compression_retry
        if selected is not None and retry is not None and retry.source_key == self._retry_key(selected):
            source = (source, "compression_retry", retry.attempts, retry.visual_items)
            if retry.attempts >= MAX_COMPRESSION_ATTEMPTS:
                source = None
        state.cached_source_key = source
        state.policy_cache_key = (
            (self, history_revision, state.generation, state.media_revision, bool(state.preparing))
            if history_revision is not None
            else None
        )
        return (
            None
            if source is None
            else DuplexAuxiliaryPolicy(
                source_key=source,
                allow_during_response=self.summary_during_audio,
                after_interaction_stage=0 if self.summary_during_audio else None,
            )
        )

    @staticmethod
    async def _joined_worker(
        function: Callable[WorkerArgs, WorkerResult], *args: WorkerArgs.args, **kwargs: WorkerArgs.kwargs
    ) -> WorkerResult:
        """A cancelled preparation retains its materials until the thread exits."""
        worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
            if not worker.cancelled():
                worker.exception()
            raise

    def _decode_visual_batch(self, work: VisualWork) -> tuple[EncodedVisualImage | None, ...]:
        images = []
        encoded_bytes = pixel_bytes = 0
        for item in work.inputs[work.start : work.end]:
            # Realtime input_image admission requires JPEG/PNG data URLs;
            # a non-data URL here is an internal contract violation.
            try:
                image = decode_image(item.url)
            except (Base64DecodeError, OSError, SyntaxError):
                # An admitted image can have valid magic bytes but a corrupt
                # body. Record only source failure; resource/programming errors
                # must still fail the request rather than silently lose evidence.
                images.append(None)
                continue
            encoded = EncodedVisualImage.from_image(image)
            encoded_bytes += len(encoded.data)
            pixel_bytes += encoded.width * encoded.height * 3
            if encoded_bytes > self.limits.max_visual_bytes or pixel_bytes > self.limits.max_visual_pixel_bytes:
                break
            images.append(encoded)
        return tuple(images)

    def _render_visual(
        self, work: VisualWork, entries: tuple[VisualFrame | VisualSummary, ...], source_text: tuple[str, ...] = ()
    ) -> tuple[dict, int, float, VisualWork] | None:
        assert work.source is not None
        while entries:
            messages, images = [], []
            for entry in entries:
                if isinstance(entry, VisualFrame):
                    content = [
                        {
                            "type": "text",
                            "text": f"Visual source message {work.inputs[int(entry.source_id)].message_index + 1}:"
                            + (f"\n{source_text[int(entry.source_id)]}" if source_text else ""),
                        },
                        {"type": "image"},
                    ]
                    images.append(entry.encoded_image)
                else:
                    content = [
                        {
                            "type": "text",
                            "text": "Visual source messages "
                            f"{work.inputs[int(entry.first_source_id)].message_index + 1}–"
                            f"{work.inputs[int(entry.last_source_id)].message_index + 1}:\n"
                            + (
                                source_video_time_range(
                                    source_text[int(entry.first_source_id)], source_text[int(entry.last_source_id)]
                                )
                                if source_text
                                else ""
                            )
                            + entry.text,
                        }
                    ]
                messages.append({"role": "user", "content": content})
            group = PromptGroup(tuple(messages), (), tuple(images))
            prompt, count, temperature = self._render_compression(group, "")
            if count + self.limits.visual_summary_tokens <= self.max_model_len:
                source = replace(work.source, covered_ids=work.source.covered_ids[: len(entries)])
                return prompt, count, temperature, replace(work, source=source)
            entries = entries[:-1]
        return None

    async def _prepare_visual(self, state: QwenHistoryState, work: VisualWork) -> DuplexAuxiliaryRequest | None:
        if self._retry_exhausted(state, work):
            return None
        visual = state.visual
        if work.source is None:
            images = await self._joined_worker(self._decode_visual_batch, work)
            if not images or not visual.matches(work):
                return None
            visual.memory.check_capacity([image for image in images if image is not None])
            for index, image in enumerate(images, work.start):
                if image is None:
                    visual.omitted.add(index)
                    state.counts["visual_omissions"] += 1
                    logger.warning(
                        "Skipping undecodable Qwen visual history source_id=%d", work.inputs[index].source.source_id
                    )
                else:
                    visual.memory.append(source_id=str(index), image=image, token_count=0)
            visual.admitted += len(images)
            state.media_revision += 1
            if not visual.memory.pending:
                return None  # The next wake can select later images or dialogue.
            work = VisualWork(
                visual.memory.generation,
                visual.inputs[: visual.admitted],
                visual.memory.frame_source(min(self.max_images, visual.memory.chunk_frames)),
            )
        assert work.source is not None
        retry = state.compression_retry
        if retry is not None and retry.source_key == self._retry_key(work) and retry.visual_items is not None:
            work = replace(work, source=replace(work.source, covered_ids=work.source.covered_ids[: retry.visual_items]))
        count = len(work.source.covered_ids)
        entries = tuple(
            visual.memory.pending[:count]
            if work.source.kind == "frames"
            else visual.resolved(visual.memory.mid_term[:count])
        )
        source_text = tuple(text_of(state.history[item.message_index]) for item in work.inputs)
        result = await self._joined_worker(self._render_visual, work, entries, source_text)
        if result is None:
            return None
        prompt, count, temperature, work = result
        if not visual.matches(work):
            return None
        state.counts["planned_visual_requests"] += 1
        state.counts["planned_input_tokens"] += count
        return DuplexAuxiliaryRequest(
            stage_id=0,
            prompt=prompt,
            sampling_params=SamplingParams(
                temperature=temperature,
                max_tokens=self.limits.visual_summary_tokens,
                repetition_penalty=self._retry_penalty(state, work, self.limits.visual_summary_repetition_penalty),
                output_kind=RequestOutputKind.FINAL_ONLY,
                detokenize=True,
            ),
            history_length=0,
            history_digest="",  # Qwen validates public source refs in model_source, not the base text digest.
            model_source=work,
            timeout_s=300.0,
            retry_delays_s=(1.0, 5.0, 30.0),
            retry_cooldown_s=60.0,
        )

    @staticmethod
    def source_matches(state: QwenHistoryState, work: object) -> bool:
        if isinstance(work, VisualWork):
            return state.visual.matches(work)
        return isinstance(work, HistoryWork) and state.matches(work, state.history)

    @staticmethod
    def _retry_key(work: HistoryWork | VisualWork) -> Hashable:
        if isinstance(work, VisualWork):
            if work.source is None:
                return ("visual_admission", work.generation, work.start, work.end)
            return ("visual", work.generation, work.source.kind, work.source.covered_ids[:1])
        return ("dialogue", work.generation, work.start, work.sources[work.start : work.start + 1])

    def _retry_penalty(self, state: QwenHistoryState, work: HistoryWork | VisualWork, base: float) -> float:
        retry = state.compression_retry
        if retry is not None and retry.source_key == self._retry_key(work):
            return max(base, 1.0) + min(retry.attempts, 8) * 0.05
        return base

    def _retry_exhausted(self, state: QwenHistoryState, work: HistoryWork | VisualWork) -> bool:
        retry = state.compression_retry
        return (
            retry is not None
            and retry.source_key == self._retry_key(work)
            and retry.attempts >= MAX_COMPRESSION_ATTEMPTS
        )

    def _reject_truncated(self, state: QwenHistoryState, work: HistoryWork | VisualWork) -> None:
        key = self._retry_key(work)
        previous = state.compression_retry
        attempts = previous.attempts + 1 if previous is not None and previous.source_key == key else 1
        items = max(1, len(work.source.covered_ids) // 2) if isinstance(work, VisualWork) else None
        if isinstance(work, VisualWork) and work.source.kind != "frames" and len(work.source.covered_ids) > 1:
            items = max(2, items)
        state.compression_retry = CompressionRetry(
            key, attempts, items, sources=work.sources if isinstance(work, HistoryWork) else ()
        )
        if attempts == MAX_COMPRESSION_ATTEMPTS:
            state.counts["stalled_summaries"] += 1
            logger.warning(
                "Qwen history summary stalled after %d length rejections; "
                "original sources and prior memory remain available until the source changes",
                attempts,
            )

    async def prepare(
        self, state: QwenHistoryState, audio_provider: Callable[[], Sequence[AudioEntry]] | None = None
    ) -> DuplexAuxiliaryRequest | None:
        """Prepare one private Thinker request; join feature extraction on cancel.

        Still-live foreground sources are usable even after strategy eviction.
        They must fit the strategy's media limits before a worker holds them.
        Missing and oversized sources have distinct omission reasons.
        Read the cache just in time: retaining its entire old list across an
        await would keep evicted, uncharged sources alive during a new input.
        """
        # A missing source must not park all subsequent batches. Limit local
        # progress per wake; normal batches retain the runtime's retry budget.
        for _ in range(self.limits.chunk_messages):
            plan = self._token_plan(state)
            if plan is not None and isinstance(plan[1], VisualWork):
                return await self._prepare_visual(state, plan[1])
            work = plan[1] if plan is not None else self.work(state)
            assert work is None or isinstance(work, HistoryWork)
            if work is not None and self._retry_exhausted(state, work):
                return None
            token_targets = self.limits.recent_tokens is not None or self.limits.chunk_tokens is not None
            proposal_key = plan[0] if plan is not None else None
            if token_targets and plan is None:
                proposal = self._visual_work(state, None if self.limits.recent_tokens is not None else work) or work
                if proposal is not None:
                    proposal_key = self._planning_key(state, proposal)
            visual_candidate = work
            if work is not None and plan is None and token_targets:
                work = await self._token_work(state, work, audio_provider)
            # A short dialogue batch may end before the first camera frame.
            # Once triggered, try to reclaim visual tokens before folding the
            # earlier conversation. Never use the smaller tail as a trigger.
            prefer_visual = (
                self.limits.visual_tail_tokens is not None
                and work is not None
                and work.previous_partial is None
                and audio_pressure_cutoff(state, self.limits, self.max_audio) == state.processed
            )
            visual_work = self._visual_work(state, visual_candidate if prefer_visual else work)
            if visual_work is not None and visual_candidate is not None:
                visual_end = await self._recent_visual_end(state, visual_candidate)
                if visual_end is None:
                    return None
                if self.limits.visual_tail_tokens is not None and visual_work.source is None:
                    # A dialogue batch containing an original image must wait
                    # for visual evidence. Permit progress even if that image
                    # alone fits the tail. A camera-only request still needs
                    # its latest observation, even with a tiny soft target.
                    oldest = visual_work.inputs[visual_work.start].message_index
                    if work is not None and oldest < work.end:
                        visual_end = max(visual_end, oldest + 1)
                    if is_camera_observation(state.history[-1], require_timestamp=True):
                        visual_end = min(visual_end, len(state.history) - 1)
                visual_work = self._visual_work(state, replace(visual_candidate, end=visual_end), recent_end=visual_end)
            if visual_work is not None:
                request = await self._prepare_visual(state, visual_work)
                if request is not None and token_targets:
                    assert isinstance(request.model_source, VisualWork)
                    state.token_plan = (
                        proposal_key if proposal_key is not None else self._planning_key(state, visual_work),
                        request.model_source,
                    )
                return request
            if work is None or work.end <= work.start:
                return None
            boundaries = [b for a, b in turn_ranges(state.history) if work.start <= a < work.end]
            while boundaries:
                end = boundaries[-1]
                candidate = HistoryWork(
                    work.start,
                    end,
                    state.sources[:end],
                    work.generation,
                    work.previous_summary,
                    work.previous_node_id,
                    work.previous_partial,
                    source_tokens=work.source_tokens if end == work.end else None,
                )
                if (
                    self.limits.batch_by_messages
                    and candidate.end - candidate.start > self.limits.chunk_messages
                    and len(boundaries) > 1
                ):
                    boundaries.pop()
                    continue
                group = self.group(
                    state,
                    candidate.start,
                    candidate.end,
                    audio_provider() if audio_provider else (),
                    for_compression=True,
                )
                if group is not None and group.images:
                    # Visual evidence has not completed its independent fold.
                    # Keep the dialogue source until that memory is published.
                    return None
                if group is None:
                    if len(boundaries) > 1:
                        boundaries.pop()
                        continue
                    state.advance(candidate, omission="source_unavailable")
                    break
                if not group.messages:
                    state.advance(candidate)
                    break
                # Check the model limit before any capacity-omission path.
                # Deleting replies can join many separately answered inputs.
                if len(group.audio) > self.max_audio:
                    if len(boundaries) > 1:
                        boundaries.pop()
                        continue
                    logger.warning(
                        "Qwen history turn [%d, %d) remains pending: %d audio payloads exceed request limit %d",
                        candidate.start,
                        candidate.end,
                        len(group.audio),
                        self.max_audio,
                    )
                    raise RuntimeError(
                        f"Qwen history turn [{candidate.start}, {candidate.end}) has {len(group.audio)} "
                        f"audio payloads exceeding request limit {self.max_audio}; "
                        "history remains pending until the turn fits"
                    )
                unique_audio = {id(value): value for value in group.audio}
                if (
                    len(unique_audio) > self.limits.max_audio_items
                    or sum(map(len, unique_audio.values())) > self.limits.max_audio_bytes
                ):
                    if len(boundaries) > 1:
                        boundaries.pop()
                        continue
                    state.advance(candidate, omission="summary_capacity")
                    break
                prompt, count, temperature, candidate = await self._with_audio(
                    state, group, self._prepare_compression, group, candidate, allow_fold=len(boundaries) == 1
                )
                if not state.matches(candidate, state.history):
                    return None
                if count + self.limits.summary_tokens <= self.max_model_len:
                    if token_targets:
                        state.token_plan = (
                            proposal_key if proposal_key is not None else self._planning_key(state, candidate),
                            candidate,
                        )
                    state.counts["planned_requests"] += 1
                    state.counts["planned_input_tokens"] += count
                    logger.debug(
                        "Qwen history planned summary source=%s input_tokens=%d",
                        (candidate.start, candidate.end),
                        count,
                    )
                    return DuplexAuxiliaryRequest(
                        stage_id=0,
                        prompt=prompt,
                        sampling_params=SamplingParams(
                            temperature=temperature,
                            max_tokens=self.limits.summary_tokens,
                            repetition_penalty=self._retry_penalty(state, candidate, 1.0),
                            output_kind=RequestOutputKind.FINAL_ONLY,
                            detokenize=True,
                        ),
                        history_length=candidate.end,
                        history_digest="",  # Qwen overrides the base digest check with public source refs.
                        model_source=candidate,
                        retry_delays_s=(1.0, 3.0),
                    )
                if len(boundaries) > 1:
                    boundaries.pop()
                else:
                    if not group.audio:
                        return None  # Retain a text turn until it can be folded.
                    state.advance(candidate, omission="summary_capacity")
                    break
        return None

    def apply(self, state: QwenHistoryState, request: DuplexAuxiliaryRequest, output: object) -> bool:
        """Commit a complete bounded summary; reject empty, truncated or stale output."""
        assert self.processor is not None
        # Custom policies can use rejection counters to change retry selection.
        state.policy_cache_key = None
        work = request.model_source
        if not self.source_matches(state, work):
            return False
        summary_limit = (
            self.limits.visual_summary_tokens if isinstance(work, VisualWork) else self.limits.summary_tokens
        )
        completion = next(iter(getattr(output, "outputs", ()) or ()), None)
        text = (getattr(completion, "text", "") or "").strip()
        if not text or getattr(completion, "finish_reason", None) == "length":
            state.counts["rejected_summaries"] += 1
            if getattr(completion, "finish_reason", None) == "length":
                self._reject_truncated(state, work)
            return False
        if len(self.processor.tokenizer(text=[text])["input_ids"][0]) > summary_limit:
            state.counts["rejected_summaries"] += 1
            return False
        try:
            memory = self.policy.parse_compression(text)
        except ValueError:
            state.counts["rejected_summaries"] += 1
            return False
        if memory is not None and not isinstance(memory, str):
            logger.warning("History policy parse_compression must return text or None; got %s", type(memory).__name__)
            state.counts["rejected_summaries"] += 1
            return False
        memory = (memory or "").strip()
        tokens = len(self.processor.tokenizer(text=[memory])["input_ids"][0]) if memory else 0
        if not memory or tokens > summary_limit:
            state.counts["rejected_summaries"] += 1
            return False
        if isinstance(work, VisualWork):
            applied = state.visual.apply(work, text=memory, token_count=tokens)
            if applied:
                state.compression_retry = None
                state.media_revision += 1
                state.counts["visual_summaries"] += 1
            return applied
        assert isinstance(work, HistoryWork)
        if not work.complete:
            assert work.end_offset is not None
            state.partial = HistoryFold(work.end, work.sources, work.end_offset, memory)
            state.generation += 1
            state.counts["partial_summaries"] += 1
            state.compression_retry = None
            return True
        state.advance(work, summary=memory)
        state.compression_retry = None
        logger.debug("Qwen history memory counts=%s retained_audio_bytes=%d", dict(state.counts), state.audio_bytes)
        return True
