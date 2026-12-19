# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session-owned Qwen history, immutable work snapshots and source validity.

Only the Session loop changes these records. A worker receives detached prompt
material and work identified by source revisions, never the mutable state.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections import Counter, deque
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pybase64 as base64
import regex as re

from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError
from vllm_omni.engine.duplex.session.context_ledger import DuplexContextLedger, DuplexSourceRef, source_refs
from vllm_omni.engine.duplex.session.history_snapshot import DuplexHistorySnapshot
from vllm_omni.engine.duplex.session.source_costs import SourceTokenCache
from vllm_omni.engine.duplex.session.visual_history import SessionVisualHistory, VisualWork
from vllm_omni.engine.duplex.visual_memory import VisualMemory

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.qwen3_omni.duplex.history_policy import HistoryLimits

Message = Mapping[str, object]
AudioEntry = tuple[tuple[object, ...], Mapping[str, object]]


def select_committed_audio_sources(
    payload: Mapping[str, object], item_ids: set[str]
) -> tuple[Mapping[str, object], tuple[str, ...]] | None:
    """Select committed PCM segments by engine-owned item provenance.

    None means provenance is absent. A known but deleted input returns no
    sources, so it must never be appended again as anonymous current audio.
    """
    segments = payload.get("committed_audio_segments")
    if segments is None:
        item_id = payload.get("realtime_item_id")
        if not isinstance(item_id, str):
            return None
        return (payload, (item_id,)) if item_id in item_ids else ({}, ())
    if (
        not isinstance(segments, list)
        or not segments
        or any(
            not isinstance(segment, dict)
            or not isinstance(segment.get("item_id"), str)
            or type(segment.get("byte_count")) is not int
            or segment["byte_count"] <= 0
            or segment["byte_count"] % 4
            for segment in segments
        )
    ):
        raise DuplexInputCapacityError("Submitted audio has invalid committed-source boundaries")
    kept = [segment for segment in segments if segment["item_id"] in item_ids]
    if not kept:
        return {}, ()
    source_ids = tuple(dict.fromkeys(segment["item_id"] for segment in kept))
    if len(kept) == len(segments):
        return payload, source_ids
    raw = base64.b64decode(payload["audio"], validate=True)
    if sum(segment["byte_count"] for segment in segments) != len(raw):
        raise DuplexInputCapacityError("Submitted audio does not match its committed-source boundaries")
    chunks, offset = [], 0
    for segment in segments:
        end = offset + segment["byte_count"]
        if segment["item_id"] in item_ids:
            chunks.append(raw[offset:end])
        offset = end
    return {
        **payload,
        "audio": base64.b64encode(b"".join(chunks)).decode("ascii"),
        "committed_audio_segments": kept,
        "realtime_item_id": source_ids[-1],
    }, source_ids


def live_audio_bindings(
    entries: Sequence[AudioEntry], history: Sequence[Message], item_ids: Sequence[str | None]
) -> list[AudioEntry]:
    """Keep only live source PCM, including inside a partially deleted merge."""
    live = {id(message.get("content")) for message in history}
    by_item = {
        item_id: message["content"]
        for message, item_id in zip(history, item_ids)
        if isinstance(item_id, str) and has_audio(message)
    }
    retained = []
    for keys, value in entries:
        surviving = tuple(key for key in keys if id(key) in live)
        if not surviving:
            continue
        if len(surviving) != len(keys):
            allowed = {item_id for item_id, content in by_item.items() if any(content is key for key in surviving)}
            selected = select_committed_audio_sources(value, allowed)
            if selected is None or not selected[1]:
                raise DuplexInputCapacityError("Cannot separate a deleted audio source without commit provenance")
            value, ids = selected
            surviving = tuple(by_item[item_id] for item_id in ids)
        retained.append((surviving, value))
    return retained


CAMERA_SECONDS = r"[0-9]+(?:\.[0-9]+)?"
CAMERA_TIMESTAMP = re.compile(rf"<({CAMERA_SECONDS}) seconds>")


def has_audio(message: Message) -> bool:
    """Identify an effective Session message containing a user audio source."""
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") == "audio_url" for part in content
    )


def is_camera_observation(message: Message) -> bool:
    """Recognize image observations without consuming a pending user question.

    Session snapshots use text/image_url while admission uses input_text/
    input_image. Only an exact source timestamp is noninteractive text.
    """
    content = message.get("content")
    if message.get("role") != "user" or not isinstance(content, list) or not content:
        return False
    image = False
    for part in content:
        if not isinstance(part, Mapping):
            return False
        if part.get("type") in {"image_url", "input_image"}:
            image = True
        elif part.get("type") in {"text", "input_text"} and CAMERA_TIMESTAMP.fullmatch(
            str(part.get("text", "")).strip()
        ):
            continue
        else:
            return False
    return image


def _awaits_answer(message: Message) -> bool:
    role = message.get("role")
    return role == "tool" or bool(message.get("tool_calls")) or (role == "user" and not is_camera_observation(message))


def has_unanswered_user_input(history: Sequence[Message]) -> bool:
    """Check original-history policies without building a compression index."""
    for message in reversed(history):
        if _awaits_answer(message):
            return True
        if message.get("role") == "assistant":
            return False
    return False


def _include_preceding_camera(history: Sequence[Message], start: int) -> int:
    """Extend a question or a bare response request back to its latest frame."""
    for index in range(start - 1, -1, -1):
        if history[index].get("role") != "system":
            return index if is_camera_observation(history[index]) else start
    return start


@dataclass(frozen=True)
class RetainedAudio:
    """One encoded payload bound to its effective Session content objects."""

    # Content objects are retained only within the bounded media pool; keeping
    # them also prevents Python object-id reuse from attaching different audio.
    contents: tuple[object, ...]
    encoded: str
    key: str
    payload: Mapping[str, object] = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def from_payload(cls, contents: tuple[object, ...], payload: Mapping[str, object]) -> RetainedAudio:
        encoded = payload["audio"]
        assert isinstance(encoded, str)
        key = hashlib.sha256(encoded.encode("ascii")).hexdigest() + ":" + ",".join(str(id(c)) for c in contents)
        # The runner can mutate queued payload dictionaries after an idle delete.
        return cls(contents, encoded, key, dict(payload))

    def belongs_to(self, message: Message) -> bool:
        """Match identity, never PCM equality between distinct user turns."""
        return any(message.get("content") is content for content in self.contents)


@dataclass(frozen=True)
class HistoryFold:
    """Unpublished memory for a source prefix that still needs more excerpts."""

    end: int
    sources: tuple[DuplexSourceRef, ...]
    offset: int
    text: str


@dataclass(frozen=True)
class HistoryWork:
    """Source range and memory generation that must still match at commit."""

    start: int
    end: int
    sources: tuple[DuplexSourceRef, ...]
    generation: int
    previous_summary: str
    previous_node_id: int | None
    previous_partial: HistoryFold | None = None
    end_offset: int | None = None
    complete: bool = True
    # A preparation optimization, excluded from source/scheduling identity.
    source_tokens: int | None = field(default=None, compare=False)


@dataclass(frozen=True)
class HistoryPlan:
    """One scheduler identity, retained even if fitting narrows the actual batch."""

    key: Hashable
    selected: HistoryWork | VisualWork
    dialogue: HistoryWork | None
    fitted: bool = False


@dataclass(frozen=True)
class CompressionRetry:
    """Failure feedback without retaining image URLs, audio, or old messages."""

    source_key: Hashable
    attempts: int
    visual_items: int | None = None
    sources: tuple[DuplexSourceRef, ...] = ()


@dataclass
class QwenHistoryState:
    """Runner-owned memory; source records are borrowed and never edited here.

    Only the session loop mutates this object. Worker inputs are immutable
    snapshots. ``preparing`` charges encoded sources until a CPU worker joins,
    including on cancellation; it must not be cleared while that worker runs.
    """

    summary_node_id: int | None = None
    snapshot: DuplexHistorySnapshot | None = None
    ledger: DuplexContextLedger | None = None
    sources: tuple[DuplexSourceRef, ...] = ()
    # A scan cursor can pass standalone frames and omitted turns. Only the
    # ledger node identifies the evidence incorporated in dialogue memory.
    scanned: tuple[DuplexSourceRef, ...] = ()
    generation: int = 0
    audio: list[RetainedAudio] = field(default_factory=list)
    # A borrowed Session view, not another accumulated transcript.
    history: tuple[Message, ...] = ()
    turns: tuple[tuple[int, int], ...] = field(default=(), init=False)
    completed_end: int = field(default=0, init=False)
    foreground_start: int = field(default=0, init=False)
    _indexed_snapshot: DuplexHistorySnapshot | None = field(default=None, init=False, repr=False)
    omissions: deque[tuple[int, int, str]] = field(default_factory=lambda: deque(maxlen=64))
    counts: Counter[str] = field(default_factory=Counter)
    preparing: dict[int, RetainedAudio] = field(default_factory=dict)
    media_revision: int = 0
    policy_cache_key: tuple[object, int, int, int, bool, int] | None = None
    cached_plan: HistoryPlan | None = None
    # Keep scheduling identity stable when token fitting narrows the proposal.
    token_plan: tuple[Hashable, HistoryWork | VisualWork] | None = None
    partial: HistoryFold | None = None
    compression_retry: CompressionRetry | None = None
    visual_retry: CompressionRetry | None = None
    oversized_frame: tuple[int, int, int] | None = None
    source_costs: SourceTokenCache = field(default_factory=SourceTokenCache)
    limits: HistoryLimits = field(kw_only=True)
    camera_timestamps: bool = field(default=False, kw_only=True)
    visual: SessionVisualHistory = field(init=False)

    def __post_init__(self) -> None:
        limits = self.limits
        self.visual = SessionVisualHistory(
            memory=VisualMemory(
                chunk_frames=limits.max_images_per_summary,
                mid_group=limits.visual_summaries_per_merge,
                max_long=limits.max_long_term_visual_summaries,
                max_pending=limits.max_visual_items,
                max_encoded_bytes=limits.max_visual_bytes,
                max_pixel_bytes=limits.max_visual_pixel_bytes,
                mid_max_tokens=limits.max_visual_summary_tokens,
                long_max_tokens=limits.max_visual_summary_tokens,
            )
        )

    @property
    def processed(self) -> int:
        """Dialogue progress in Session positions, independent of image admission."""
        return len(self.scanned)

    def _index_turns(self) -> None:
        """A bare camera frame can be compressed but remains mandatory for a response."""
        starts = []
        unanswered = False
        for i, message in enumerate(self.history):
            role = message.get("role")
            if not starts or (role in {"user", "system"} and not unanswered):
                starts.append(i)
            if _awaits_answer(message):
                unanswered = True
            elif role == "assistant":
                unanswered = False
        end = len(self.history)
        self.turns = tuple(zip(starts, [*starts[1:], end]))
        self.foreground_start = _include_preceding_camera(self.history, starts[-1] if unanswered else end)
        self.completed_end = self.foreground_start if unanswered else end

    def foreground_turns(self, processed: int = 0) -> list[tuple[int, int]]:
        """Keep the pending input together even if compression already passed it."""
        start, end = self.foreground_start, len(self.history)
        groups = [(max(begin, processed), stop) for begin, stop in self.turns if processed < stop <= start]
        if start < end:
            groups.append((start, end))
        return groups

    def remaining_turns(self) -> list[tuple[int, int]]:
        """A late reply can extend the last processed camera turn."""
        start = self.processed
        return [(max(begin, start), end) for begin, end in self.turns if end > start]

    @property
    def summary(self) -> str:
        """Read published memory from Session authority, never a second store."""
        node = self.ledger.get(self.summary_node_id) if self.ledger and self.summary_node_id is not None else None
        return str(node.message["content"]) if node is not None else ""

    def bind_context(self, snapshot: DuplexHistorySnapshot, ledger: DuplexContextLedger) -> None:
        """Bind authority refreshed by the Session owner before plugin hooks."""
        if self.ledger is not None and self.ledger is not ledger:
            raise ValueError("Qwen history state cannot move between Session ledgers")
        if self.snapshot is None or self.snapshot.history_revision != snapshot.history_revision:
            self.sources = source_refs(snapshot, *snapshot.source_ids)
        self.snapshot, self.ledger = snapshot, ledger
        if (self.summary_node_id is not None and not ledger.valid(self.summary_node_id)) or any(
            not ledger.valid(note.node_id) for note in self.visual.nodes.values()
        ):
            self.policy_cache_key = None
            self._indexed_snapshot = None

    def timed_history(self, history: Sequence[Message]) -> tuple[Message, ...]:
        """Decorate standalone camera items only in the Qwen model view.

        Preserve client timestamps and the content identity of audio and mixed
        requests. Session item IDs and arrival times have independent lifetimes.
        """
        times = self.snapshot.source_times_s if self.snapshot is not None else ()
        if not self.camera_timestamps or not times:
            return tuple(history)
        result = []
        for message, offset in zip(history, times, strict=True):
            content = message.get("content")
            if (
                message.get("role") == "user"
                and isinstance(content, list)
                and content
                and all(isinstance(part, dict) and part.get("type") == "image_url" for part in content)
            ):
                stamp = {"type": "text", "text": f"<{offset:.6f} seconds>"}
                message = {**message, "content": [stamp, *content]}
            result.append(message)
        return tuple(result)

    def _restore_progress(self) -> None:
        """Rebuild the cursor from surviving dialogue evidence after a prefix change."""
        assert self.ledger is not None
        node = self.ledger.get(self.summary_node_id) if self.summary_node_id is not None else None
        self.generation += 1
        self.partial = None
        self.omissions.clear()
        if node is not None:
            evidence = set(node.sources)
            end = max(i + 1 for i, ref in enumerate(self.sources) if ref in evidence)
            # A new dialogue item inside the published prefix needs a fresh
            # fold. Independent camera edits are repaired by visual memory.
            previous = set(self.scanned)
            if all(
                ref in previous or is_camera_observation(self.history[i]) for i, ref in enumerate(self.sources[:end])
            ):
                self.scanned = self.sources[:end]
                return
            self.ledger.remove(node.node_id)
        self.summary_node_id = None
        self.scanned = ()
        self.counts["invalidations"] += 1

    def is_turn_end(self, end: int) -> bool:
        """An appended answer can extend a turn without revising any existing message."""
        index = bisect_left(self.turns, end, key=lambda turn: turn[1])
        return index < len(self.turns) and self.turns[index][1] == end

    def _matches_dialogue_prefix(self, end: int, sources: tuple[DuplexSourceRef, ...]) -> bool:
        return self.is_turn_end(end) and self.sources[:end] == sources

    def reconcile(self, history: Sequence[Message]) -> None:
        """Update Qwen progress using public source IDs and revisions.

        The separate shallow message view preserves retained PCM bindings.
        Source validity comes from the snapshot bound on the same owner loop.
        """
        if self.snapshot is None or self.ledger is None or len(history) != len(self.sources):
            raise RuntimeError("Bind the current Session history context before Qwen history hooks")
        self.policy_cache_key = None
        self.cached_plan = None
        if self._indexed_snapshot is self.snapshot:
            return
        self.history = self.timed_history(history)
        if self._indexed_snapshot is None or self._indexed_snapshot.history_revision != self.snapshot.history_revision:
            self._index_turns()
            self._reconcile_sources()
        if self.audio:
            previous = {id(audio.payload): audio for audio in self.audio}
            entries = live_audio_bindings(
                [(a.contents, a.payload) for a in self.audio], history, self.snapshot.item_ids
            )
            self.audio = [
                previous.get(id(payload)) or RetainedAudio.from_payload(contents, payload)
                for contents, payload in entries
            ]
            self.trim_audio(self.limits)
        self._indexed_snapshot = self.snapshot

    def _reconcile_sources(self) -> None:
        assert self.ledger is not None
        retry = self.compression_retry
        if retry is not None and retry.sources and not self._matches_dialogue_prefix(len(retry.sources), retry.sources):
            self.compression_retry = None
        changed = self.sources[: self.processed] != self.scanned
        invalid = self.summary_node_id is not None and not self.ledger.valid(self.summary_node_id)
        if changed or invalid:
            self._restore_progress()
        if self.partial is not None and not self._matches_dialogue_prefix(self.partial.end, self.partial.sources):
            self.partial = None
            self.generation += 1
            self.counts["partial_invalidations"] += 1
        self.visual.reconcile(self.history, self.sources, self.ledger)
        self.prune_source_costs()

    def covered_camera(self, index: int) -> bool:
        """Only a fully summarized standalone observation can disappear as a unit."""
        message = self.history[index]
        if not is_camera_observation(message):
            return False
        parts = [i for i, part in enumerate(message["content"]) if part.get("type") == "image_url"]
        return bool(parts) and all(self.visual.covered_image(index, i) for i in parts)

    def prune_source_costs(self) -> None:
        """Drop costs for processed, revised or regrouped turns."""
        if self.source_costs:
            self.source_costs.retain(self.sources[start:end] for start, end in self.remaining_turns())

    def retain(self, entries: Sequence[AudioEntry], limits: HistoryLimits) -> None:
        """Retain eligible sources, evicting the oldest by Session order.

        Re-reading a foreground cache entry must not make an old source newer.
        Rebinding replaces the association, but in-flight references stay charged.
        """
        self.media_revision += 1
        if self.snapshot is not None:
            entries = live_audio_bindings(entries, self.history, self.snapshot.item_ids)
        for contents, payload in entries:
            encoded = payload.get("audio")
            if not isinstance(encoded, str) or not encoded:
                continue
            if self.processed and not any(
                message.get("content") is content for message in self.history[self.processed :] for content in contents
            ):
                continue
            if any(
                a.encoded is encoded
                and len(a.contents) == len(contents)
                and all(x is y for x, y in zip(a.contents, contents))
                for a in self.audio
            ):
                continue
            # A merged commit replaces its previous binding, never other turns.
            self.audio = [a for a in self.audio if not any(c is old for c in contents for old in a.contents)]
            if len(encoded) > limits.max_audio_bytes:
                self.counts["oversize_audio"] += 1
                continue
            self.audio.append(RetainedAudio.from_payload(contents, payload))
        positions = {id(m.get("content")): i for i, m in enumerate(self.history)}
        self.audio.sort(
            key=lambda a: min((positions.get(id(c), len(self.history)) for c in a.contents), default=len(self.history))
        )
        self.trim_audio(limits)

    def trim_audio(self, limits: HistoryLimits) -> None:
        """Evict oldest idle references; preparing sources have already been admitted."""
        while len(self.held_audio) > limits.max_audio_items or self.audio_bytes > limits.max_audio_bytes:
            victim = next((a for a in self.audio if id(a) not in self.preparing), None)
            if victim is None:
                break  # The preparing batch was already admitted within limits.
            self.audio.remove(victim)
            self.counts["audio_evictions"] += 1
        self.counts["peak_audio_bytes"] = max(self.counts["peak_audio_bytes"], self.audio_bytes)

    @property
    def held_audio(self) -> tuple[RetainedAudio, ...]:
        """Unique encoded allocations charged to this strategy, including workers."""
        # A binding may be replaced while feature extraction still owns its
        # original payload. Charge both until the worker releases its source.
        return tuple({id(a.encoded): a for a in [*self.audio, *self.preparing.values()]}.values())

    @property
    def audio_bytes(self) -> int:
        """Encoded bytes only; decoded features and Session records are separate."""
        return sum(len(a.encoded) for a in self.held_audio)

    def audio_for(self, message: Message) -> RetainedAudio | None:
        """Return the currently retained binding, or None after eviction/rebinding."""
        return next((a for a in self.audio if a.belongs_to(message)), None)

    def matches(self, work: HistoryWork, history: Sequence[Message]) -> bool:
        """Check progress and source content before applying an asynchronous result."""
        return (
            work.generation == self.generation
            and work.start == self.processed
            and work.previous_node_id == self.summary_node_id
            and work.previous_summary == self.summary
            and work.previous_partial == self.partial
            and len(history) >= work.end
            and self._matches_dialogue_prefix(work.end, work.sources)
        )

    def advance(self, work: HistoryWork, *, summary: str | None = None, omission: str | None = None) -> None:
        """Commit a summary or explicit omission and release completed sources.

        Raises ValueError for stale work. Omissions advance progress without
        claiming that the missing source was included in the summary.
        """
        if not self.matches(work, self.history):
            raise ValueError("History source changed before commit")
        if summary is not None:
            assert self.ledger is not None and self.snapshot is not None
            node = self.ledger.replace_summary(
                self.snapshot,
                sources=tuple(work.sources[i] for i in range(work.start, work.end) if not self.covered_camera(i)),
                replaces=() if work.previous_node_id is None else (work.previous_node_id,),
                message={"role": "system", "content": summary},
            )
            self.summary_node_id = node.node_id
            self.counts["summaries"] += 1
        if omission is not None:
            self.omissions.append((work.start, work.end, omission))
            self.counts["omissions"] += 1
        self.partial = None
        self.scanned = work.sources
        self.prune_source_costs()
        self.generation += 1
        self.policy_cache_key = None
        self.cached_plan = None
        needed = {id(m.get("content")) for m in self.history[self.processed :] if has_audio(m)}
        self.audio = [a for a in self.audio if id(a) in self.preparing or any(id(c) in needed for c in a.contents)]
        # This releases only the strategy's references, never Session records
        # or the independent foreground cache.

    def publish(self, work: HistoryWork | VisualWork, memory: str, tokens: int) -> bool:
        """Commit validated output on the owner loop. Partial text stays private."""
        if isinstance(work, VisualWork):
            assert self.snapshot is not None
            if not self.visual.apply(work, self.snapshot, text=memory, token_count=tokens):
                return False
            self.visual_retry = None
            self.oversized_frame = None
            self.media_revision += 1
            self.counts["visual_summaries"] += 1
        else:
            if work.complete:
                self.advance(work, summary=memory)
            else:
                assert work.end_offset is not None
                self.partial = HistoryFold(work.end, work.sources, work.end_offset, memory)
                self.generation += 1
                self.counts["partial_summaries"] += 1
            self.compression_retry = None
        self.token_plan = None
        return True
