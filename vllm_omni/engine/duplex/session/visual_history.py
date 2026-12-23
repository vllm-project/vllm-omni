# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ledger-backed visual source admission and summary lifecycle for Session.

Models supply decoded batches, token budgets and prompt formatting. Published
visual evidence depends on public source IDs/revisions, not history positions.
"""

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from operator import attrgetter

from vllm_omni.engine.duplex.session.context_ledger import (
    DuplexContextLedger,
    DuplexContextNodeRejectedError,
    DuplexSourceRef,
)
from vllm_omni.engine.duplex.session.history_snapshot import DuplexHistorySnapshot
from vllm_omni.engine.duplex.visual_memory import EncodedVisualImage, VisualMemory, VisualMemorySource, VisualSummary

_IMAGE_POSITION = attrgetter("message_index", "part_index")


@dataclass(frozen=True)
class VisualInput:
    message_index: int
    part_index: int
    url: str
    source: DuplexSourceRef

    @property
    def identity(self) -> tuple[DuplexSourceRef, int]:
        return self.source, self.part_index


@dataclass(frozen=True)
class VisualNote:
    """Ledger authority and exact image parts, independent of prompt positions."""

    node_id: int
    members: tuple[tuple[DuplexSourceRef, int], ...]


@dataclass(frozen=True)
class VisualWork:
    """Either load the next source batch or compress already admitted evidence."""

    generation: int
    inputs: tuple[VisualInput, ...]
    source: VisualMemorySource | None = None
    start: int = 0
    end: int = 0


@dataclass
class SessionVisualHistory:
    """Bind tiered visual memory to Session sources and authoritative summaries."""

    memory: VisualMemory = field(default_factory=VisualMemory)
    inputs: tuple[VisualInput, ...] = ()
    admitted: int = 0
    covered: int = 0
    omitted: set[int] = field(default_factory=set)
    retained: set[int] = field(default_factory=set)
    reopened: set[int] = field(default_factory=set)
    # VisualMemory holds frame/batch metadata. Text is read
    # exclusively from these Session ledger nodes, keyed by last frame ID.
    nodes: dict[int, VisualNote] = field(default_factory=dict)
    ledger: DuplexContextLedger | None = None

    def reconcile(
        self,
        history: Sequence[Mapping[str, object]],
        refs: Sequence[DuplexSourceRef],
        ledger: DuplexContextLedger,
    ) -> None:
        self.ledger = ledger
        inputs = tuple(
            VisualInput(index, part_index, part["image_url"]["url"], refs[index])
            for index, message in enumerate(history)
            if isinstance(content := message.get("content"), list)
            for part_index, part in enumerate(content)
            if isinstance(part, dict) and part.get("type") == "image_url"
        )
        # A reply placeholder is invisible until generation/playback materializes
        # it. That can move unchanged camera sources to later history positions.
        # Published memory depends on source identity/revision, not list offsets.
        # DuplexSourceRef equality checks both the source ID and revision.
        sources_changed = len(inputs) < len(self.inputs) or any(
            old.identity != new.identity or old.url != new.url for old, new in zip(self.inputs, inputs)
        )
        if sources_changed or any(not ledger.valid(note.node_id) for note in self.nodes.values()):
            self._rebase(inputs, ledger)
        self.inputs = inputs

    def _rebase(self, inputs: tuple[VisualInput, ...], ledger: DuplexContextLedger) -> None:
        """Keep retired images covered until their source changes, even after the note is gone."""
        positions = {item.identity: i for i, item in enumerate(inputs)}
        covered = {item.identity for i, item in enumerate(self.inputs) if self.is_covered(i)}
        reopened_sources = {self.inputs[i].source.source_id for i in self.reopened}
        reopened_sources.update(source.source_id for source, _ in covered.difference(positions))
        for tier in (self.memory.long_term, self.memory.mid_term):
            kept = []
            for note in tier:
                record = self.nodes[note.last_id]
                if not ledger.valid(record.node_id) or any(key not in positions for key in record.members):
                    reopened_sources.update(source.source_id for source, _ in record.members)
                    covered.difference_update(record.members)
                    ledger.remove(self.nodes.pop(note.last_id).node_id)
                    continue
                indices = [positions[key] for key in record.members]
                kept.append(replace(note, first_source_id=str(min(indices)), last_source_id=str(max(indices))))
            tier[:] = kept
        self.memory.generation += 1
        self.memory.pending.clear()
        omitted = {self.inputs[i].identity for i in self.omitted}
        self.omitted = {positions[key] for key in omitted if key in positions}
        self.retained = {positions[key] for key in covered if key in positions} | self.omitted
        self.reopened = {
            i for i, item in enumerate(inputs) if i not in self.retained and item.source.source_id in reopened_sources
        }
        self.covered = self.admitted = 0
        self.advance_retained()

    def advance_retained(self) -> None:
        """Rejoin an already processed span without decoding it or submitting a request."""
        if self.reopened:
            self.reopened = {i for i in self.reopened if i >= self.covered and i not in self.omitted}
        if self.memory.pending:
            return
        while self.admitted in self.retained:
            self.retained.remove(self.admitted)
            self.admitted += 1
            self.covered = self.admitted

    def uncovered_inputs(self) -> tuple[VisualInput, ...]:
        if not self.retained:
            return self.inputs[self.covered :]
        return tuple(item for i, item in enumerate(self.inputs) if i >= self.covered and i not in self.retained)

    def indices(self, start: int, end: int) -> range:
        """Image indices in the half-open message range."""
        return range(
            bisect_left(self.inputs, (start, 0), key=_IMAGE_POSITION),
            bisect_left(self.inputs, (end, 0), key=_IMAGE_POSITION),
        )

    def is_covered(self, index: int) -> bool:
        return (index < self.covered or index in self.retained) and index not in self.omitted

    def omitted_image(self, message_index: int, part_index: int) -> bool:
        return any(
            self.inputs[index].message_index == message_index and self.inputs[index].part_index == part_index
            for index in self.omitted
        )

    def covered_image(self, message_index: int, part_index: int) -> bool:
        position = (message_index, part_index)
        index = bisect_left(self.inputs, position, key=_IMAGE_POSITION)
        return self.is_covered(index) and _IMAGE_POSITION(self.inputs[index]) == position

    def _merge_last_index(self, count: int) -> int:
        return max(int(note.last_source_id) for note in self.memory.mid_term[:count])

    def plan(self, *, required_end: int, completed_end: int, max_images: int) -> VisualWork | None:
        memory = self.memory
        source = None
        if len(memory.mid_term) >= memory.mid_group:
            source = memory.long_source()
        elif memory.pending:
            source = memory.frame_source(min(max_images, memory.chunk_frames))
        if source is not None:
            end = self.admitted
            if source.kind == "long":
                end = max(end, self._merge_last_index(len(source.covered_ids)) + 1)
            return VisualWork(memory.generation, self.inputs[:end], source)
        eligible = self.admitted
        pressure = len(self.inputs) - self.covered - len(self.retained) >= max_images
        for index in range(self.admitted, len(self.inputs)):
            if index in self.retained:
                break
            item = self.inputs[index]
            if item.message_index >= completed_end or (item.message_index >= required_end and not pressure):
                break
            eligible = index + 1
            if eligible - self.admitted >= min(max_images, memory.chunk_frames, memory.max_pending):
                break
        if eligible > self.admitted:
            return VisualWork(memory.generation, self.inputs[:eligible], start=self.admitted, end=eligible)
        return None

    def matches(self, work: VisualWork) -> bool:
        return (
            self.ledger is not None
            and all(self.ledger.valid(note.node_id) for note in self.nodes.values())
            and work.generation == self.memory.generation
            and self.inputs[: len(work.inputs)] == work.inputs
            and (self.memory.matches(work.source) if work.source is not None else self.admitted == work.start)
        )

    def commit_batch(self, work: VisualWork, images: Sequence[EncodedVisualImage | None]) -> tuple[int, ...] | None:
        """Admit a decoded prefix and return omitted indices, or None for stale work."""
        if not self.matches(work):
            return None
        if work.source is not None or len(images) > work.end - work.start:
            raise ValueError("Decoded frames exceed the planned admission range")
        if not images:
            return ()
        # append_batch checks the entire batch before mutating the queue or frame IDs.
        self.memory.append_batch(
            [(str(i), image, 0) for i, image in enumerate(images, work.start) if image is not None]
        )
        omitted = tuple(i for i, image in enumerate(images, work.start) if image is None)
        self.omitted.update(omitted)
        self.admitted += len(images)
        self.advance_retained()
        return omitted

    def resolved(self, items: Sequence[VisualSummary]) -> tuple[VisualSummary, ...]:
        """Detach ledger text for one worker; the visual store holds metadata."""
        assert self.ledger is not None
        result = []
        for item in items:
            node = self.ledger.get(self.nodes[item.last_id].node_id)
            if node is None:
                raise ValueError("Visual summary was invalidated before rendering")
            result.append(replace(item, text=str(node.message["content"])))
        return tuple(result)

    def summaries(self) -> tuple[VisualSummary, ...]:
        """Resolve current evidence; models decide how it appears in a prompt."""
        notes = [*self.memory.long_term, *self.memory.mid_term]
        return self.resolved(sorted(notes, key=lambda note: int(note.first_source_id)))

    def apply(self, work: VisualWork, snapshot: DuplexHistorySnapshot, *, text: str, token_count: int) -> bool:
        if work.source is None or not self.matches(work):
            return False
        assert self.ledger is not None
        count = len(work.source.covered_ids)
        covered = self.covered
        sources: tuple[DuplexSourceRef, ...] = ()
        replaces: tuple[int, ...] = ()
        if work.source.kind == "frames":
            frames = self.memory.pending[:count]
            members = tuple(self.inputs[int(frame.source_id)].identity for frame in frames)
            sources = tuple(dict.fromkeys(source for source, _ in members))
            covered = int(frames[-1].source_id) + 1
        else:
            notes = [self.nodes[item.last_id] for item in self.memory.mid_term[:count]]
            replaces = tuple(note.node_id for note in notes)
            members = tuple(key for note in notes for key in note.members)
        # Stage only list/cursor changes; immutable frames keep the same encoded
        # payloads. Either owner's validation can reject without retiring evidence.
        candidate = replace(
            self.memory,
            pending=list(self.memory.pending),
            mid_term=list(self.memory.mid_term),
            long_term=[] if replaces else list(self.memory.long_term),
        )
        if not candidate.apply(work.source, text=text, token_count=token_count):
            return False
        try:
            node = self.ledger.replace_summary(
                snapshot, sources=sources, replaces=replaces, message={"role": "system", "content": text}
            )
        except DuplexContextNodeRejectedError:
            return False
        # No yield between successful ledger publication and adopting the staged
        # visual state. The original store remains intact on either rejection.
        target = candidate.long_term if replaces else candidate.mid_term
        published = target[-1]
        last = str(self._merge_last_index(count)) if replaces else published.last_source_id
        target[-1] = replace(published, text="", last_source_id=last)
        if replaces:
            target.extend(self.memory.long_term)
        target.sort(key=lambda note: int(note.first_source_id))
        del candidate.long_term[: max(0, len(candidate.long_term) - candidate.max_long)]
        self.memory = candidate
        self.nodes[published.last_id] = VisualNote(node.node_id, members)
        live = {item.last_id for item in [*candidate.mid_term, *candidate.long_term]}
        self.ledger.remove(*(self.nodes.pop(last_id).node_id for last_id in self.nodes.keys() - live))
        self.covered = covered
        self.advance_retained()
        return True
