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
    source_refs,
)
from vllm_omni.engine.duplex.session.history_snapshot import DuplexHistorySnapshot
from vllm_omni.engine.duplex.visual_memory import VisualMemory, VisualMemorySource, VisualSummary

_IMAGE_POSITION = attrgetter("message_index", "part_index")


@dataclass(frozen=True)
class VisualInput:
    message_index: int
    part_index: int
    url: str
    source: DuplexSourceRef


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
    # Outside an edit, coverage is a contiguous prefix. Keep only the positions
    # of surviving notes beyond a gap until the prefix catches up with them.
    retained: set[int] = field(default_factory=set)
    # VisualMemory holds frame/batch metadata. Text is read
    # exclusively from these Session ledger nodes, keyed by last frame ID.
    nodes: dict[int, int] = field(default_factory=dict)
    snapshot: DuplexHistorySnapshot | None = None
    ledger: DuplexContextLedger | None = None

    def reconcile(
        self, history: Sequence[Mapping[str, object]], snapshot: DuplexHistorySnapshot, ledger: DuplexContextLedger
    ) -> None:
        self.snapshot, self.ledger = snapshot, ledger
        refs = source_refs(snapshot, *snapshot.source_ids)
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
            old.source != new.source or old.part_index != new.part_index or old.url != new.url
            for old, new in zip(self.inputs, inputs)
        )
        if sources_changed or any(not ledger.valid(node) for node in self.nodes.values()):
            self._rebase(inputs, ledger)
        self.inputs = inputs

    def _rebase(self, inputs: tuple[VisualInput, ...], ledger: DuplexContextLedger) -> None:
        """Drop stale work and remap surviving notes by source revision and image part."""
        positions = {(item.source, item.part_index): i for i, item in enumerate(inputs)}

        def remap(note: VisualSummary) -> list[int]:
            node = ledger.get(self.nodes[note.last_id])
            if node is None:
                return []
            # Consolidated notes inherit the sources of the replaced notes.
            # A message with several image parts can span multiple notes.
            refs = set(node.sources)
            result = []
            for i in range(int(note.first_source_id), int(note.last_source_id) + 1):
                item = self.inputs[i]
                if item.source not in refs or not self.is_covered(i):
                    continue
                position = positions.get((item.source, item.part_index))
                if position is None or inputs[position].url != item.url:
                    return []
                result.append(position)
            return result

        retained = set()
        for tier in (self.memory.long_term, self.memory.mid_term):
            kept = []
            for note in tier:
                indices = remap(note)
                if not indices:
                    ledger.remove(self.nodes.pop(note.last_id))
                    continue
                kept.append(replace(note, first_source_id=str(indices[0]), last_source_id=str(indices[-1])))
                retained.update(indices)
            tier[:] = kept
        self.memory.generation += 1
        self.memory.pending.clear()
        self.retained = retained
        self.omitted.clear()
        self.covered = self.admitted = 0
        self.advance_retained()

    def advance_retained(self) -> None:
        """Rejoin an already published span without decoding it or submitting a request."""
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
                # Surviving notes may lie beyond an earlier unfilled gap.
                end = max(end, *(int(note.last_source_id) + 1 for note in memory.mid_term[: memory.mid_group]))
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
            and all(self.ledger.valid(node) for node in self.nodes.values())
            and work.generation == self.memory.generation
            and self.inputs[: len(work.inputs)] == work.inputs
            and (self.memory.matches(work.source) if work.source is not None else self.admitted == work.start)
        )

    def resolved(self, items: Sequence[VisualSummary]) -> tuple[VisualSummary, ...]:
        """Detach ledger text for one worker; the visual store holds metadata."""
        assert self.ledger is not None
        result = []
        for item in items:
            node = self.ledger.get(self.nodes[item.last_id])
            if node is None:
                raise ValueError("Visual summary was invalidated before rendering")
            result.append(replace(item, text=str(node.message["content"])))
        return tuple(result)

    def summaries(self) -> tuple[VisualSummary, ...]:
        """Resolve current evidence; models decide how it appears in a prompt."""
        notes = [*self.memory.long_term, *self.memory.mid_term]
        return self.resolved(sorted(notes, key=lambda note: int(note.first_source_id)))

    def apply(self, work: VisualWork, *, text: str, token_count: int) -> bool:
        if work.source is None or not self.matches(work):
            return False
        assert self.ledger is not None and self.snapshot is not None
        count = len(work.source.covered_ids)
        covered = self.covered
        sources: tuple[DuplexSourceRef, ...] = ()
        replaces: tuple[int, ...] = ()
        if work.source.kind == "frames":
            frames = self.memory.pending[:count]
            sources = tuple(dict.fromkeys(self.inputs[int(frame.source_id)].source for frame in frames))
            covered = int(frames[-1].source_id) + 1
        else:
            replaces = tuple(self.nodes[item.last_id] for item in self.memory.mid_term[:count])
        # Stage only list/cursor changes; immutable frames keep the same encoded
        # payloads. Either owner's validation can reject without retiring evidence.
        candidate = replace(
            self.memory,
            pending=list(self.memory.pending),
            mid_term=list(self.memory.mid_term),
            # An older repair can arrive after newer long-term notes.
            # Apply the cap only once the staged note is in source order.
            long_term=[] if replaces else list(self.memory.long_term),
        )
        if not candidate.apply(work.source, text=text, token_count=token_count):
            return False
        try:
            node = self.ledger.replace_summary(
                self.snapshot, sources=sources, replaces=replaces, message={"role": "system", "content": text}
            )
        except DuplexContextNodeRejectedError:
            return False
        # No yield between successful ledger publication and adopting the staged
        # visual state. The original store remains intact on either rejection.
        target = candidate.long_term if replaces else candidate.mid_term
        published = target[-1]
        target[-1] = replace(published, text="")
        if replaces:
            target.extend(self.memory.long_term)
        target.sort(key=lambda note: int(note.first_source_id))
        del candidate.long_term[: max(0, len(candidate.long_term) - candidate.max_long)]
        self.memory = candidate
        self.nodes[published.last_id] = node.node_id
        # A repaired note may itself fall outside the retained window.
        live = {item.last_id for item in [*candidate.mid_term, *candidate.long_term]}
        self.ledger.remove(*(self.nodes.pop(last_id) for last_id in self.nodes.keys() - live))
        self.covered = covered
        self.advance_retained()
        return True
