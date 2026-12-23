# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare and validate Qwen foreground requests and asynchronous summaries."""

from __future__ import annotations

import asyncio
from binascii import Error as Base64DecodeError
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import fields, replace
from enum import Enum, auto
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
from vllm_omni.engine.duplex.visual_memory import EncodedVisualImage
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_policy import (
    HISTORY_MIGRATION_GUIDE,
    INCREMENTAL_DEFAULTS,
    INCREMENTAL_WINDOW_KEYS,
    HistoryLimits,
    TokenWindow,
    audio_pressure_cutoff,
    load_history_policy,
    original_turn_ranges,
    visual_metadata_only,
)
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_prompt import (
    HistoryPrompt,
    PromptGroup,
    VisualEvidence,
    compose_foreground,
    dialogue_call,
    tool_turns,
)
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_state import (
    AudioEntry,
    CompressionRetry,
    HistoryPlan,
    HistoryWork,
    Message,
    QwenHistoryState,
    RetainedAudio,
    has_audio,
    has_unanswered_user_input,
    is_camera_observation,
)
from vllm_omni.model_executor.models.qwen3_omni.duplex.input import decode_image

if TYPE_CHECKING:
    from transformers import ProcessorMixin
    from vllm.config import ModelConfig

logger = init_logger(__name__)
HISTORY_PROMPT = "qwen_history_prompt"
MAX_COMPRESSION_ATTEMPTS = 8
# Bound owner-loop work when unavailable or already covered inputs require
# no model request. This is independent of the requested dialogue batch size.
MAX_LOCAL_ADVANCES = 8
WorkerArgs = ParamSpec("WorkerArgs")
WorkerResult = TypeVar("WorkerResult")


class PreparationOutcome(Enum):
    """A preparation without a model request. Only ADVANCED retries on this wake."""

    ADVANCED = auto()
    DEFERRED = auto()
    STALE = auto()


class QwenHistoryRuntime:
    """Render Qwen inputs and validate policy results against effective history.

    Bind the server processor and model limits before preparing requests.
    Session state is mutated only on the runner loop; feature extraction runs
    on immutable prompt snapshots in a worker and is joined on cancellation.
    """

    def __init__(
        self,
        name: str,
        options: Mapping[str, object],
        *,
        summary_during_audio: bool = False,
        camera_timestamps: bool = False,
    ) -> None:
        """Load the configured strategy and reject invalid resource limits."""
        self.summary_during_audio = summary_during_audio
        self.camera_timestamps = camera_timestamps
        self.policy = load_history_policy(name)
        self.behavior = self.policy.behavior
        unknown = options.keys() - {field.name for field in fields(HistoryLimits)}
        if unknown:
            raise DuplexRuntimeConfigError(
                f"Unknown Qwen history_limits keys {', '.join(sorted(map(repr, unknown)))}. "
                f"Update the deployment overlay using {HISTORY_MIGRATION_GUIDE}."
            )
        self._small_context_options = None
        if name == "incremental" and INCREMENTAL_WINDOW_KEYS.isdisjoint(options):
            self._small_context_options = dict(options)
            # An explicit dialogue cap keeps its proportional prompt target.
            if "max_dialogue_summary_tokens" in options and "summary_target_tokens" not in options:
                options = dict(options, summary_target_tokens=None)
            self._configured_limits = replace(INCREMENTAL_DEFAULTS, **options)
        else:
            self._configured_limits = HistoryLimits(**options)
        self.limits = self._configured_limits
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
        if not self.uses_budgeted_renderer:
            return
        # Keep the message window on small deployments where an implicit
        # token trigger could never fire before the foreground context fills.
        self.limits = self._configured_limits
        trigger = self.limits.compression_trigger_tokens
        if trigger is not None and trigger >= self.max_model_len:
            if self._small_context_options is not None:
                self.limits = HistoryLimits(**self._small_context_options)
            else:
                logger.warning(
                    "Qwen compression_trigger_tokens=%d reaches or exceeds stage 0 max_model_len=%d. "
                    "Foreground requests may omit earlier turns before compression starts. "
                    "Leave room for memory, the current input and generated output.",
                    trigger,
                    self.max_model_len,
                )
        if self.max_model_len <= self.limits.max_dialogue_summary_tokens:
            raise DuplexRuntimeConfigError(
                "Qwen history requires max_dialogue_summary_tokens below stage 0 max_model_len"
            )
        if (
            self.policy.compress_visual_history
            and self.max_images > 0
            and self.max_model_len <= self.limits.max_visual_summary_tokens
        ):
            raise DuplexRuntimeConfigError(
                "Qwen visual history requires max_visual_summary_tokens below stage 0 max_model_len"
            )

    @property
    def uses_budgeted_renderer(self) -> bool:
        """Whether foreground fitting and media binding use the budgeted renderer."""
        return not self.behavior.original_messages

    def select_original(self, state: QwenHistoryState, history: Sequence[Message]) -> list[tuple[int, int]]:
        """Run original-history selection on the Session owner without copying media."""
        state.history = tuple(history)
        state.turns = original_turn_ranges(history)
        valid, last = set(state.turns), 0
        selected = self.policy.select(state, self.limits)
        for start, end in selected:
            if (start, end) not in valid or start < last:
                raise ValueError("History policy selected invalid or unordered original groups")
            last = end
        if last != len(history) and has_unanswered_user_input(history):
            raise ValueError("History policy must preserve the current turn")
        return selected

    @staticmethod
    def validate_history(history: Sequence[Message]) -> None:
        """Check media and structured tool fields before scheduling a worker."""
        for message in history:
            content = message.get("content")
            if isinstance(content, list) and any(
                isinstance(p, dict) and p.get("type") in {"image", "video_url", "video"} for p in content
            ):
                raise DuplexRuntimeConfigError(
                    "Qwen history accepts text, audio and image_url; send video frames as input_image items"
                )
            if message.get("role") == "function":
                raise DuplexRuntimeConfigError("Qwen history expects tool messages with a tool_call_id")
            call_id = message.get("tool_call_id")
            if message.get("role") == "tool" and (not isinstance(call_id, str) or not call_id):
                raise DuplexRuntimeConfigError("Qwen tool results require a tool_call_id")
            if calls := message.get("tool_calls"):
                if message.get("role") != "assistant" or not isinstance(calls, list):
                    raise DuplexRuntimeConfigError("Qwen expects an assistant message with a list of tool calls")
                for call in calls:
                    dialogue_call(call)

    def create_state(self) -> QwenHistoryState:
        """Install deployment limits before any history admission or planning."""
        return QwenHistoryState(limits=self.limits, camera_timestamps=self.camera_timestamps)

    def foreground(
        self,
        state: QwenHistoryState,
        payload: Mapping[str, object],
        available_audio: Sequence[AudioEntry] = (),
        *,
        tool_followup: bool = False,
    ) -> HistoryPrompt:
        """Preserve the complete current turn or raise an explicit input error.

        The current payload need not fit the background retention pool. It is
        still subject to the actual foreground model context/audio limits.
        """
        groups = []
        last = 0
        encoded = payload.get("audio")
        turns = state.turns
        current_contents = []
        unbound_contents = []
        current_start = state.foreground_start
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
        if current_start < len(state.history):
            valid.add((current_start, len(state.history)))
        valid.update((state.processed, end) for start, end in turns if start < state.processed < end)
        selected = self.policy.select(state, self.limits)
        first = selected[0][0] if selected else current_start
        repairs = VisualEvidence.repairs(state, first, current_start)
        separate_cameras = frozenset(state.visual.inputs[item.first_image].message_index for item in repairs)
        for start, end in selected:
            if (start, end) not in valid or start < last:
                raise ValueError("History policy selected invalid or unordered turn ranges")
            last = end
            is_current = end == len(state.history) and start >= current_start
            group = PromptGroup.from_history(
                state,
                start,
                end,
                sources,
                preserve_images=is_current,
                separate_cameras=separate_cameras,
            )
            if group is None and is_current:
                raise DuplexRuntimeConfigError("Current input contains unavailable audio without a transcript")
            if group is not None and group.messages:
                groups.append(group)
        only_tools = tool_followup and current_start == len(state.history)
        if state.history and last != len(state.history) and not only_tools:
            raise ValueError("History policy must preserve the current turn")
        if submitted and not current_contents:
            audio_message = {"role": "user", "content": [{"type": "audio"}]}
            if groups and current_start < len(state.history):
                current = groups.pop()
                groups.append(
                    replace(
                        current,
                        messages=(*current.messages, audio_message),
                        audio=(*current.audio, encoded),
                        positions=(*current.positions, len(state.history)),
                    )
                )
            else:
                groups.append(PromptGroup((audio_message,), (encoded,), positions=(len(state.history),)))
        if only_tools and not submitted:
            return HistoryPrompt.from_state(state, groups, None, repairs)
        if not groups:
            raise DuplexRuntimeConfigError("No usable current input for Qwen history policy")
        return HistoryPrompt.from_state(state, groups[:-1], groups[-1], repairs)

    @staticmethod
    def _decode_image(value: str | EncodedVisualImage | Image.Image) -> Image.Image:
        if isinstance(value, Image.Image):
            return value
        return decode_image(value) if isinstance(value, str) else value.decode()

    def _render(
        self,
        messages: list[dict],
        encoded: Sequence[str],
        images: Sequence[str | EncodedVisualImage | Image.Image] = (),
        *,
        tools: list[dict[str, object]] | None = None,
        probe: bool = False,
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
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **({"tools": tools} if tools else {})
        )
        # Use the model processor's expanded audio tokens, not the single
        # placeholder token. Run in a worker: feature extraction is CPU work.
        try:
            decoded_images = [self._decode_image(value) for value in images]
        except (Base64DecodeError, OSError, SyntaxError):
            if not probe:
                raise
            return {}, self.max_model_len + 1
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

        from .tools_utils import chat_template_tools

        tools = chat_template_tools(runtime.get("qwen_tools"))
        active = tool_turns(runtime)

        groups = context.groups
        if active:
            positions = {source: i for i, source in enumerate(context.source_ids, 1)}
            active = [
                dict(turn, history_len=positions.get(source_id, 0))
                if (source_id := turn["exchange"].source_id) is not None
                else turn
                for turn in active
            ]

        summary = context.summary
        notes = list(context.visual_summaries)
        repairs = context.repairs
        optional_count = len(repairs) + len(context.history)

        def render(trim: int) -> tuple[dict, int]:
            selected = groups[max(0, trim - len(repairs)) :]
            visual = notes
            if trim < len(repairs):
                visual = sorted((*notes, *repairs[trim:]), key=lambda item: item.first_image)
            visible = None
            if active:
                sources = {position for group in selected for position in group.positions}
                visible = []
                inflight = []
                for turn in active:
                    # Compression can hide a message while its Session source
                    # remains valid. Legacy calls have only a message position.
                    exchange = turn["exchange"]
                    if exchange.source_id is not None:
                        present = exchange.source_id in positions
                    else:
                        present = turn["history_len"] - 1 in sources
                    if present:
                        visible.append(turn)
                    if present or turn.get("response_id"):
                        inflight.append(turn)
            prompt, count = self._render(
                *compose_foreground(runtime, selected, summary, visual, visible=visible),
                tools=tools,
                probe=trim < optional_count,
            )
            if active:
                prompt["_qwen_tool_turns_inflight"] = inflight
            return prompt, count

        # Fit mandatory input first. Tool exchanges are spliced by render()
        # even when there are no mandatory original messages.
        trimmed = optional_count
        prompt, count = render(trimmed)
        if count + output_tokens > self.max_model_len and summary:
            summary = ""
            prompt, count = render(trimmed)
        while count + output_tokens > self.max_model_len and notes:
            notes.pop(0)
            prompt, count = render(trimmed)
        if count + output_tokens > self.max_model_len:
            raise DuplexInputCapacityError("Current input and reserved output exceed Qwen context capacity")
        if trimmed:
            candidate, count = render(0)
            if count + output_tokens <= self.max_model_len:
                trimmed, prompt = 0, candidate
            else:
                # Find the shortest prefix of optional turns to discard.
                lower = 0
                while trimmed - lower > 1:
                    start = (lower + trimmed) // 2
                    candidate, count = render(start)
                    if count + output_tokens <= self.max_model_len:
                        trimmed, prompt = start, candidate
                    else:
                        lower = start
        voice = runtime.get("voice")
        if isinstance(voice, str) and voice:
            prompt["additional_information"] = {"speaker": [voice]}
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
        if start != state.processed or not start < end <= len(state.history) or not state.is_turn_end(end):
            raise ValueError("History policy selected an invalid compression range")
        return HistoryWork(
            start, end, state.sources[:end], state.generation, state.summary, state.summary_node_id, state.partial
        )

    def _render_compression(
        self,
        group: PromptGroup,
        previous_memory: str,
        *,
        visual_notes: bool = False,
        decoded: Sequence[Image.Image] = (),
    ) -> tuple[dict, int, float]:
        """Run the policy on detached sources, preserving media binding order.

        Called afresh for every capacity-reduced batch, in the joined CPU
        worker. Policies receive references, never retained media payloads.
        """
        batch = group.compression_sources(visual_notes=visual_notes)
        compression = self.policy.build_compression(batch, previous_memory, self.limits)
        messages = group.bind_compression(compression)
        prompt, count = self._render(messages, group.audio, decoded or group.images)
        return prompt, count, compression.temperature

    def _source_tokens(self, group: PromptGroup) -> int:
        """Count one original turn, with its template and processor-expanded media.

        Called only in a joined worker. A corrupt image needs the existing
        visual-preparation path to classify it; report pressure without claiming
        coverage or mutating the source here.
        """
        return self._render(list(group.messages), group.audio, group.images, probe=True)[1]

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
    def _cost_view(state: QwenHistoryState, start: int, end: int, audio_values: Sequence[str]) -> Hashable | None:
        """Identify the rendered media without retaining its encoded payloads.

        Public revisions cover text/URL changes. Retained audio keys cover PCM
        rebinding; visual markers cover publication/decoding failures. A live
        fallback without a retained key is counted afresh rather than cached.
        """
        audio = []
        for value in audio_values:
            keys = tuple(
                item.key
                for item in state.audio
                if item.encoded is value and any(item.belongs_to(message) for message in state.history[start:end])
            )
            if not keys:
                return None
            audio.append(keys)
        images = []
        for index in state.visual.indices(start, end):
            item = state.visual.inputs[index]
            if index in state.visual.omitted:
                images.append((item.source, item.part_index, "omitted", item.message_index))
            elif state.visual.is_covered(index):
                images.append((item.source, item.part_index, "covered", item.message_index))
            else:
                images.append((item.source, item.part_index, "original", None))
        return tuple(audio), tuple(images)

    async def _turn_cost(self, state: QwenHistoryState, start: int, end: int, group: PromptGroup) -> int:
        """Estimate without evicting live audio or caching a changed source."""
        held = {id(audio.encoded): audio.encoded for audio in state.held_audio}
        held.update((id(value), value) for value in group.audio)
        if len(held) > self.limits.max_audio_items or sum(map(len, held.values())) > self.limits.max_audio_bytes:
            return self.max_model_len + 1
        del held  # Do not pin other pool entries across the await.
        refs = state.sources[start:end]
        view = self._cost_view(state, start, end, group.audio)
        if view is not None and (cached := state.source_costs.get(refs, view)) is not None:
            return cached
        count = await self._with_audio(state, group, self._source_tokens, group)
        if (
            view is not None
            and state.sources[start:end] == refs
            and self._cost_view(state, start, end, group.audio) == view
        ):
            state.source_costs.put(refs, view, count)
        return count

    async def _measure_window(
        self, state: QwenHistoryState, work: HistoryWork, audio_provider: Callable[[], Sequence[AudioEntry]] | None
    ) -> TokenWindow | None:
        """Measure original turns off-loop. Discard the decision on source changes."""
        sources = state.sources
        window = TokenWindow(self.limits, work)
        for start, end in state.remaining_turns():
            if self.limits.compression_trigger_tokens is None and end > work.end:
                break
            if end == start + 1 and state.covered_camera(start):
                if window.add(start, end, 0):
                    break
                continue
            group = PromptGroup.from_history(state, start, end, audio_provider() if audio_provider else ())
            count = await self._turn_cost(state, start, end, group) if group is not None and group.messages else 0
            if state.sources[: len(sources)] != sources or not state.matches(work, state.history):
                return None
            if window.add(start, end, count):
                break
        return window

    def _prepare_compression(
        self, group: PromptGroup, work: HistoryWork, *, allow_fold: bool
    ) -> tuple[dict, int, float, HistoryWork]:
        """Fit an indivisible text turn by privately folding labeled excerpts."""
        input_target = self.limits.dialogue_input_tokens_per_summary
        previous = work.previous_partial.text if work.previous_partial else work.previous_summary
        prompt, count, temperature = {}, self.max_model_len + 1, 0.0
        if work.previous_partial is None:
            source_fits = (
                input_target is None
                or bool(group.audio or group.images)
                or (work.source_tokens if work.source_tokens is not None else self._source_tokens(group))
                <= input_target
            )
            if source_fits:
                prompt, count, temperature = self._render_compression(group, previous)
                if count + self.limits.max_dialogue_summary_tokens <= self.max_model_len:
                    return prompt, count, temperature, work
        if not allow_fold or group.audio or group.images:
            return prompt, count, temperature, work
        lines, spans = [], []
        offset = 0
        for index, message in enumerate(group.compression_sources(visual_notes=False), work.start + 1):
            text = "\n".join(part for part in message.quoted_content() if isinstance(part, str))
            if not text:
                continue
            label = f"[{index}] {message.role}: "
            line = label + text
            spans.append((offset, offset + len(label), offset + len(line), label))
            lines.append(line)
            offset += len(line) + 1
        transcript = "\n".join(lines)

        def render(excerpt: str) -> tuple[dict, int, float, int]:
            quoted = PromptGroup(({"role": "user", "content": [{"type": "text", "text": excerpt}]},), ())
            source_tokens = self._source_tokens(quoted) if input_target is not None else 0
            if input_target is not None and source_tokens > input_target:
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
                result[1] + self.limits.max_dialogue_summary_tokens <= self.max_model_len
                and (input_target is None or result[3] <= input_target)
            ),
        )
        if fitted is None:
            # An already partial turn must remain pending when even one source
            # character no longer fits; it must never publish partial coverage.
            if input_target is not None:
                logger.warning(
                    "Qwen history cannot fit a labeled excerpt with dialogue_input_tokens_per_summary=%d "
                    "and context=%d. Sources remain pending.",
                    input_target,
                    self.max_model_len,
                )
            return {}, self.max_model_len + 1, temperature, work
        (prompt, count, temperature, _), stop = fitted
        return prompt, count, temperature, replace(work, end_offset=stop, complete=stop == len(transcript))

    async def _recent_visual_end(self, state: QwenHistoryState, work: HistoryWork, end: int) -> int | None:
        """Keep a suffix of original images instead of compressing the entire trigger.

        The dialogue chunk target does not define visual eligibility. Count the
        original visual suffix independently, including images beyond a fitted
        dialogue batch. Cache only source references and numeric costs.
        """
        remaining = self.limits.image_retention_tokens
        if remaining is None:
            return end
        seen = set()
        for item in reversed(state.visual.uncovered_inputs()):
            index = item.message_index
            if index in seen:
                continue
            seen.add(index)
            group = PromptGroup.from_history(state, index, index + 1, preserve_images=True)
            if group is None:
                break
            refs = state.sources[index : index + 1]
            view = self._cost_view(state, index, index + 1, group.audio)
            if any(state.visual.is_covered(i) for i in state.visual.indices(index, index + 1)):
                view = ("original_visual_tail", view)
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
        self, state: QwenHistoryState, required_end: int, *, recent_end: int | None = None
    ) -> VisualWork | None:
        if not self.policy.compress_visual_history or self.max_images <= 0:
            return None
        completed_end = state.completed_end
        if recent_end is not None:
            uncovered = state.visual.uncovered_inputs()
            pressure_end = (
                uncovered[len(uncovered) - self.max_images].message_index + 1
                if len(uncovered) >= self.max_images
                else 0
            )
            completed_end = min(completed_end, max(recent_end, pressure_end, state.processed))
        # Revoked notes can expose frames earlier than the dialogue cursor.
        return state.visual.plan(
            required_end=max(required_end, state.processed),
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
        if self.limits.compression_trigger_tokens is not None and isinstance(work, HistoryWork):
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

    def _below_trigger(self, state: QwenHistoryState, dialogue: HistoryWork) -> bool:
        """Avoid a worker when the remaining originals already have exact costs.

        Check newest first so a new observation usually needs one lookup.
        Live audio can be rebound outside the retained pool. Leave that decision
        and all uncached rendering to the joined worker.
        """
        limit = self.limits.compression_trigger_tokens
        if limit is None or dialogue.previous_partial is not None or not state.source_costs:
            return False
        has_original = False
        for start, end in reversed(state.turns):
            if end <= dialogue.start:
                break
            start = max(start, dialogue.start)
            if end == start + 1 and state.covered_camera(start):
                continue
            if any(has_audio(message) for message in state.history[start:end]):
                return False
            view = self._cost_view(state, start, end, ())
            count = state.source_costs.get(state.sources[start:end], view)
            if count is None or count > limit:
                return False
            limit -= count
            has_original = True
        return has_original

    @staticmethod
    def _independent_dialogue(state: QwenHistoryState, work: HistoryWork) -> HistoryWork | None:
        """Stop before the first whole turn that still needs an image."""
        for index in state.visual.indices(work.start, work.end):
            if state.visual.is_covered(index) or index in state.visual.omitted:
                continue
            image = state.visual.inputs[index].message_index
            end = next(start for start, stop in state.turns if start <= image < stop)
            if end <= work.start or work.previous_partial is not None:
                return None
            return replace(work, end=end, sources=work.sources[:end], source_tokens=None)
        return work

    def _frame_limit_key(self, state: QwenHistoryState, work: VisualWork) -> Hashable:
        """Before admission, byte limits depend only on the original image part."""
        if work.source is None:
            return work.inputs[work.start].identity, self.limits.max_visual_bytes, self.limits.max_visual_pixel_bytes
        frame = state.visual.memory.pending[0]
        position = state.visual.inputs[int(frame.source_id)].message_index
        return frame.id, position, self.max_model_len - self.limits.max_visual_summary_tokens

    def _block_frame(self, state: QwenHistoryState, work: VisualWork) -> PreparationOutcome:
        state.oversized_frame = self._frame_limit_key(state, work)
        state.media_revision += 1
        state.token_plan = None
        return PreparationOutcome.ADVANCED

    def _visual_blocked(self, state: QwenHistoryState, work: VisualWork) -> bool:
        return self._retry_exhausted(state, work) or (
            state.oversized_frame is not None
            and (work.source is None or work.source.kind == "frames")
            and state.oversized_frame == self._frame_limit_key(state, work)
        )

    def _propose(self, state: QwenHistoryState) -> HistoryPlan | None:
        """Use the same pre-measurement decision for scheduling and preparation."""
        fitted = self._token_plan(state)
        if fitted is not None:
            key, selected = fitted
            return HistoryPlan(key, selected, selected if isinstance(selected, HistoryWork) else None, fitted=True)
        dialogue = self.work(state)
        stalled = dialogue is not None and self._retry_exhausted(state, dialogue)
        required_end = 0
        if self.limits.compression_trigger_tokens is None:
            if stalled:
                dialogue = None
            required_end = dialogue.end if dialogue else self.limits.message_cutoff(len(state.history))
        visual = self._visual_work(state, required_end)
        if visual is not None and self._visual_blocked(state, visual):
            if dialogue is None or stalled:
                return None
            visual = None
            dialogue = self._independent_dialogue(state, dialogue)
        if visual is None and dialogue is not None:
            if self._below_trigger(state, dialogue):
                return None
            if stalled:
                # The token trigger can make images beyond a stalled batch eligible.
                end = len(state.history) - int(is_camera_observation(state.history[-1]))
                visual = self._visual_work(state, end)
                if visual is None:
                    return None
                return HistoryPlan(self._planning_key(state, dialogue), visual, dialogue)
        selected = visual or dialogue
        if selected is None:
            return None
        return HistoryPlan(self._planning_key(state, selected), selected, dialogue)

    def _plan_key(self, state: QwenHistoryState, revision: int) -> tuple[object, int, int, int, bool, int]:
        return self, revision, state.generation, state.media_revision, bool(state.preparing), self.max_model_len

    def _plan(self, state: QwenHistoryState) -> HistoryPlan | None:
        """Share selection between the scheduler and preparation for one snapshot."""
        key = state.policy_cache_key
        if key is not None and key == self._plan_key(state, key[1]):
            return state.cached_plan
        return self._propose(state)

    def policy_for(
        self, state: QwenHistoryState, history: Sequence[Message], history_revision: int | None = None
    ) -> DuplexAuxiliaryPolicy | None:
        """Cache an unchanged scheduling decision, including a decision to wait."""
        if history_revision is None or state.policy_cache_key != self._plan_key(state, history_revision):
            self.validate_history(history)
            state.reconcile(history)
            state.cached_plan = self._plan(state)
            if history_revision is not None:
                state.policy_cache_key = self._plan_key(state, history_revision)
        plan = state.cached_plan
        if plan is None:
            return None
        source = plan.key
        retry = self._retry_for(state, plan.selected)
        if retry is not None:
            source = (source, "compression_retry", retry.attempts, retry.visual_items)
        return DuplexAuxiliaryPolicy(
            source_key=source,
            allow_during_response=self.summary_during_audio,
            after_interaction_stage=0 if self.summary_during_audio else None,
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

    def _render_visual(self, work: VisualWork, group: PromptGroup) -> tuple[dict, int, float, VisualWork] | None:
        """Fit a detached batch without rebuilding labels or touching Session history."""
        assert work.source is not None
        decoded = [self._decode_image(image) for image in group.images]
        while group.messages:
            prompt, count, temperature = self._render_compression(
                group, "", visual_notes=work.source.kind == "long", decoded=decoded[: len(group.images)]
            )
            remaining = self.max_model_len - count
            single_note = work.source.kind == "long" and len(group.messages) == 1
            if remaining >= self.limits.max_visual_summary_tokens or (single_note and remaining > 0):
                source = replace(work.source, covered_ids=work.source.covered_ids[: len(group.messages)])
                return prompt, count, temperature, replace(work, source=source)
            group = replace(group, messages=group.messages[:-1], images=group.images[:-1])
        return None

    @staticmethod
    def _promote_visual_note(state: QwenHistoryState, work: VisualWork) -> bool:
        """Retain the oldest complete note when even a singleton merge cannot finish."""
        if work.source is None or work.source.kind != "long" or not state.visual.matches(work):
            return False
        source = replace(work.source, covered_ids=work.source.covered_ids[:1])
        (note,) = state.visual.resolved(state.visual.memory.mid_term[:1])
        return state.publish(replace(work, source=source), note.text, note.token_count)

    async def _prepare_visual(
        self, state: QwenHistoryState, work: VisualWork
    ) -> DuplexAuxiliaryRequest | PreparationOutcome:
        visual = state.visual
        if work.source is None:
            images = await self._joined_worker(self._decode_visual_batch, work)
            omitted = visual.commit_batch(work, images)
            if omitted is None:
                return PreparationOutcome.STALE
            if not images:
                return self._block_frame(state, work)
            state.media_revision += 1
            for index in omitted:
                state.counts["visual_omissions"] += 1
                logger.warning(
                    "Skipping undecodable Qwen visual history source_id=%d", work.inputs[index].source.source_id
                )
            if not visual.memory.pending:
                return PreparationOutcome.DEFERRED  # The next wake can select later images or dialogue.
            work = VisualWork(
                visual.memory.generation,
                visual.inputs[: visual.admitted],
                visual.memory.frame_source(min(self.max_images, visual.memory.chunk_frames)),
            )
        source = work.source
        assert source is not None
        retry = self._retry_for(state, work)
        if retry is not None and retry.visual_items is not None:
            source = replace(source, covered_ids=source.covered_ids[: retry.visual_items])
            work = replace(work, source=source)
        count = len(source.covered_ids)
        entries = tuple(
            visual.memory.pending[:count]
            if source.kind == "frames"
            else visual.resolved(visual.memory.mid_term[:count])
        )
        group = PromptGroup.from_visual(entries, work.inputs, state.history)
        result = await self._joined_worker(self._render_visual, work, group)
        if not visual.matches(work):
            return PreparationOutcome.STALE
        if result is None:
            if source.kind == "frames":
                return self._block_frame(state, work)
            if self._promote_visual_note(state, work):
                return PreparationOutcome.ADVANCED
            return PreparationOutcome.DEFERRED
        prompt, count, temperature, work = result
        return self._summary_request(state, work, prompt, count, temperature)

    def _summary_request(
        self, state: QwenHistoryState, work: HistoryWork | VisualWork, prompt: dict, count: int, temperature: float
    ) -> DuplexAuxiliaryRequest:
        """Apply the generation budget for the evidence actually sent to Thinker."""
        visual = isinstance(work, VisualWork)
        state.counts["planned_visual_requests" if visual else "planned_requests"] += 1
        state.counts["planned_input_tokens"] += count
        penalty = self.limits.visual_summary_repetition_penalty if visual else 1.0
        output_limit = self.limits.max_visual_summary_tokens if visual else self.limits.max_dialogue_summary_tokens
        return DuplexAuxiliaryRequest(
            stage_id=0,
            prompt=prompt,
            sampling_params=SamplingParams(
                temperature=temperature,
                max_tokens=min(output_limit, self.max_model_len - count),
                repetition_penalty=self._retry_penalty(state, work, penalty),
                output_kind=RequestOutputKind.FINAL_ONLY,
                detokenize=True,
            ),
            history_length=0 if visual else work.end,
            history_digest="",  # Qwen validates source revisions rather than a text digest.
            model_source=work,
            timeout_s=300.0 if visual else 30.0,
            retry_delays_s=(1.0, 5.0, 30.0) if visual else (1.0, 3.0),
            retry_cooldown_s=60.0 if visual else None,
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

    def _retry_for(self, state: QwenHistoryState, work: HistoryWork | VisualWork) -> CompressionRetry | None:
        retry = state.visual_retry if isinstance(work, VisualWork) else state.compression_retry
        return retry if retry is not None and retry.source_key == self._retry_key(work) else None

    def _retry_penalty(self, state: QwenHistoryState, work: HistoryWork | VisualWork, base: float) -> float:
        retry = self._retry_for(state, work)
        if retry is not None:
            return max(base, 1.0) + min(retry.attempts, MAX_COMPRESSION_ATTEMPTS) * 0.05
        return base

    def _retry_exhausted(self, state: QwenHistoryState, work: HistoryWork | VisualWork) -> bool:
        retry = self._retry_for(state, work)
        return retry is not None and retry.attempts >= MAX_COMPRESSION_ATTEMPTS

    def _record_retry(self, state: QwenHistoryState, work: HistoryWork | VisualWork) -> None:
        key = self._retry_key(work)
        previous = self._retry_for(state, work)
        attempts = previous.attempts + 1 if previous is not None else 1
        if isinstance(work, VisualWork):
            assert work.source is not None
            count = len(work.source.covered_ids)
            state.visual_retry = CompressionRetry(key, attempts, max(1, count // 2))
        else:
            state.compression_retry = CompressionRetry(key, attempts, sources=work.sources)
        if attempts == MAX_COMPRESSION_ATTEMPTS:
            state.token_plan = None
            if isinstance(work, VisualWork) and self._promote_visual_note(state, work):
                return
            state.counts["stalled_summaries"] += 1
            logger.warning(
                "Qwen history summary stalled after %d rejected attempts; "
                "original sources and prior memory remain available until the source changes",
                attempts,
            )

    async def _resolve(
        self, state: QwenHistoryState, proposal: HistoryPlan, audio_provider: Callable[[], Sequence[AudioEntry]] | None
    ) -> HistoryWork | VisualWork | None:
        """Select visual evidence first, preserving audio pressure and partial folds."""
        candidate = proposal.dialogue
        if candidate is None:
            return proposal.selected
        if isinstance(proposal.selected, VisualWork) and proposal.selected.source is not None:
            return proposal.selected
        stalled = self._retry_exhausted(state, candidate)
        dialogue: HistoryWork | None = None if stalled else candidate
        visual_end = candidate.end
        if self.limits.uses_token_targets and not proposal.fitted and (stalled or candidate.previous_partial is None):
            revision = state.media_revision
            window = await self._measure_window(state, candidate, audio_provider)
            if window is None:
                return None
            if stalled:
                visual_end = len(state.history) if window.triggered else 0
                return await self._fit_visual(state, candidate, visual_end, None)
            audio_end = audio_pressure_cutoff(state, self.limits, self.max_audio)
            end, tokens = window.select(state.history, audio_end)
            # A completed camera prefix needs no dialogue summary. Its cost is
            # zero, so waiting for another trigger could park the cursor forever.
            if (
                end == candidate.start
                and not window.total
                and all(state.covered_camera(i) for i in range(candidate.start, candidate.end))
            ):
                return candidate
            first = state.visual.covered
            images = state.visual.inputs
            if (
                not window.triggered
                or audio_end > state.processed
                or (first < len(images) and images[first].message_index >= window.measured_end)
            ):
                # A ready dialogue batch must not read unrelated later media.
                visual_end = end
            dialogue = (
                replace(
                    candidate,
                    end=end,
                    sources=state.sources[:end],
                    source_tokens=tokens if state.media_revision == revision else None,
                )
                if end > candidate.start
                else None
            )

        return await self._fit_visual(state, candidate, visual_end, dialogue)

    async def _fit_visual(
        self, state: QwenHistoryState, candidate: HistoryWork, visual_end: int, dialogue: HistoryWork | None
    ) -> HistoryWork | VisualWork | None:
        """Apply image retention without parking a ready dialogue behind an old frame."""
        visual = self._visual_work(state, visual_end)
        if visual is None:
            return dialogue
        if self._visual_blocked(state, visual):
            return self._independent_dialogue(state, dialogue) if dialogue is not None else None
        if visual.source is not None:
            return visual  # Pending images and note merges already own their evidence.
        recent_end = await self._recent_visual_end(state, candidate, max(candidate.end, visual_end))
        if recent_end is None:
            return None
        oldest = visual.inputs[visual.start].message_index
        if dialogue is not None and oldest < dialogue.end:
            # One retained image can block a required dialogue prefix indefinitely.
            recent_end = max(recent_end, oldest + 1)
        if is_camera_observation(state.history[-1]):
            recent_end = min(recent_end, len(state.history) - 1)
        return self._visual_work(state, recent_end, recent_end=recent_end) or dialogue

    async def prepare(
        self, state: QwenHistoryState, audio_provider: Callable[[], Sequence[AudioEntry]] | None = None
    ) -> DuplexAuxiliaryRequest | None:
        """Prepare at most one private request. Retry locally only on actual progress."""
        for _ in range(MAX_LOCAL_ADVANCES):
            proposal = self._plan(state)
            if proposal is None:
                return None
            work = await self._resolve(state, proposal, audio_provider)
            if work is None:
                if state.cached_plan is proposal:
                    state.cached_plan = None
                return None
            if isinstance(work, VisualWork):
                request = await self._prepare_visual(state, work)
            else:
                request = await self._prepare_dialogue(state, work, audio_provider)
            if request is PreparationOutcome.ADVANCED:
                continue
            if isinstance(request, PreparationOutcome):
                return None
            if self.limits.uses_token_targets:
                assert isinstance(request.model_source, (VisualWork, HistoryWork))
                state.token_plan = (proposal.key, request.model_source)
            return request
        return None

    async def _prepare_dialogue(
        self, state: QwenHistoryState, work: HistoryWork, audio_provider: Callable[[], Sequence[AudioEntry]] | None
    ) -> DuplexAuxiliaryRequest | PreparationOutcome:
        """Try smaller whole prefixes before folding an indivisible turn.

        Re-read live audio before each attempt so an await cannot pin an entire
        evicted cache. Only an irrecoverable omission advances without a summary.
        """
        boundaries = [end for _, end in state.turns if work.start < end <= work.end]
        for end in reversed(boundaries):
            single = end == boundaries[0]
            if not single and self.limits.exceeds_message_batch(end - work.start):
                continue
            candidate = (
                work if end == work.end else replace(work, end=end, sources=work.sources[:end], source_tokens=None)
            )
            group = PromptGroup.from_history(state, work.start, end, audio_provider() if audio_provider else ())
            if group is None:
                if not single:
                    continue
                state.advance(candidate, omission="source_unavailable")
                return PreparationOutcome.ADVANCED
            if group.images:
                return PreparationOutcome.DEFERRED
            if not group.messages:
                state.advance(candidate)
                return PreparationOutcome.ADVANCED
            if len(group.audio) > self.max_audio:
                if not single:
                    continue
                raise RuntimeError(
                    f"Qwen history turn [{work.start}, {end}) has {len(group.audio)} "
                    f"audio payloads exceeding request limit {self.max_audio}; "
                    "history remains pending until the turn fits"
                )
            unique_audio = {id(value): value for value in group.audio}
            if (
                len(unique_audio) <= self.limits.max_audio_items
                and sum(map(len, unique_audio.values())) <= self.limits.max_audio_bytes
            ):
                prompt, count, temperature, candidate = await self._with_audio(
                    state, group, self._prepare_compression, group, candidate, allow_fold=single
                )
                if not state.matches(candidate, state.history):
                    return PreparationOutcome.STALE
                if count + self.limits.max_dialogue_summary_tokens <= self.max_model_len:
                    return self._summary_request(state, candidate, prompt, count, temperature)
            if single and group.audio:
                state.advance(candidate, omission="summary_capacity")
                return PreparationOutcome.ADVANCED
        return PreparationOutcome.DEFERRED

    def _validated_summary(self, text: str, work: HistoryWork | VisualWork) -> tuple[str, int] | None:
        """Bound both the generated text and any replacement produced by a custom parser."""
        assert self.processor is not None
        limit = (
            self.limits.max_visual_summary_tokens
            if isinstance(work, VisualWork)
            else self.limits.max_dialogue_summary_tokens
        )
        if not text:
            return None
        tokens = len(self.processor.tokenizer(text=[text])["input_ids"][0])
        if tokens > limit:
            return None
        try:
            parsed = self.policy.parse_compression(text)
        except ValueError:
            return None
        if parsed is not None and not isinstance(parsed, str):
            logger.warning("History policy parse_compression must return text or None; got %s", type(parsed).__name__)
            return None
        memory = (parsed or "").strip()
        if not memory or (isinstance(work, VisualWork) and visual_metadata_only(memory)):
            return None
        if memory != text:
            tokens = len(self.processor.tokenizer(text=[memory])["input_ids"][0])
        return (memory, tokens) if tokens <= limit else None

    def apply(self, state: QwenHistoryState, request: DuplexAuxiliaryRequest, output: object) -> bool:
        """Only complete summaries of current sources can change published memory."""
        # A custom policy may change selection after a rejection.
        state.policy_cache_key = None
        work = request.model_source
        if not isinstance(work, (VisualWork, HistoryWork)) or not self.source_matches(state, work):
            return False
        completion = next(iter(getattr(output, "outputs", ()) or ()), None)
        truncated = getattr(completion, "finish_reason", None) == "length"
        if not truncated:
            result = self._validated_summary((getattr(completion, "text", "") or "").strip(), work)
            if result is not None:
                published = state.publish(work, *result)
                if published and isinstance(work, HistoryWork) and work.complete:
                    logger.info("Qwen history committed summary processed=%d", state.processed)
                return published
        if truncated or (isinstance(work, VisualWork) and work.source is not None):
            self._record_retry(state, work)
        state.counts["rejected_summaries"] += 1
        return False
