# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session side of a rollout whose input arrives while it renders.

The realtime video endpoint owns one :class:`LiveInput` per session. It buffers
the client's media, cuts it into units of one chunk each, and hands them to the
engine with at most ``MAX_UNITS_IN_FLIGHT`` on their way. The engine cannot take
a submitted unit back, so this bound is what makes ``clear`` act quickly and
lets a condition update or a reset overtake media that is still buffered.

A session is a sequence of :class:`LiveRollout`, one streaming engine request
each: ``cancel`` ends the running one and the next opens from the latest
conditions. All methods run on the event loop.
"""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import ClassVar, cast

from vllm_omni.inputs.data import OmniInteractionEvent, OmniInteractionPrompt

# One unit renders while the next one waits at the engine, so chunks follow without a gap.
MAX_UNITS_IN_FLIGHT = 2
MAX_PENDING_UPDATES = 64

PROMPT = "prompt"
REFERENCE = "reference"
RESET = "reset"


@dataclass(frozen=True)
class Conditions:
    """What a rollout renders with besides its media; images are encoded bytes."""

    prompt: str
    references: tuple[bytes, ...] = ()


@dataclass(frozen=True)
class PendingUpdate:
    """A client update the engine has not confirmed yet."""

    kind: str
    event_id: str
    conditions: Conditions


@dataclass
class LiveRollout:
    """One engine request of a session and the units still to be sent to it."""

    opening: OmniInteractionEvent
    outbox: asyncio.Queue[OmniInteractionPrompt] = field(default_factory=asyncio.Queue)
    ended: asyncio.Event = field(default_factory=asyncio.Event)
    started: bool = False
    error: str | None = None

    def fail(self, error: str) -> None:
        self.error = error
        self.ended.set()


class LiveInput(ABC):
    """Input of one session. Subclasses frame the media and speak the model's unit format."""

    modality: ClassVar[str]
    fps: ClassVar[int]
    max_references: ClassVar[int]
    media_unit: ClassVar[str]
    max_sessions_per_replica: ClassVar[int] = 1

    def __init__(self, prompt: str, *, report_failure: Callable[[str, str], None]) -> None:
        self._report_failure = report_failure
        self._wanted = Conditions(prompt)
        self._confirmed = self._wanted
        self._pending: dict[int, PendingUpdate] = {}
        self._revision = 0
        self._settled: list[tuple[str, str]] = []
        self._coalesced_event_ids: list[str] = []
        self._rollout: LiveRollout | None = None
        self._changed = asyncio.Event()
        # session.start and session.input.reference can prepare images at the same time.
        self._references_lock = asyncio.Lock()
        self._units_submitted = 0
        self._units_rendered = 0
        self._finishing = False

    # ---- what a model defines ----

    @abstractmethod
    def start_metadata(self) -> dict[str, object]:
        """The media format, as announced in ``video.start``."""

    @abstractmethod
    async def _buffer_media(self, data: bytes) -> None:
        """Validate and buffer one media message, or raise ``ValueError``."""

    @abstractmethod
    def _buffered(self) -> int:
        """Buffered samples or frames."""

    @abstractmethod
    def _drop_buffered(self) -> None: ...

    @abstractmethod
    def _end_utterance(self) -> None:
        """Let a last partial unit render."""

    @abstractmethod
    def _take_unit(self) -> dict[str, object] | None:
        """Cut the next unit, or return ``None`` while there is not enough media for one."""

    @abstractmethod
    def _opening_unit(self) -> dict[str, object] | None:
        """The unit that opens a rollout, or ``None`` while something it needs is missing."""

    @abstractmethod
    def _submit_update(self, revision: int, update: PendingUpdate) -> None: ...

    @abstractmethod
    async def _prepare_references(self, images: list[bytes]) -> tuple[bytes, ...]:
        """Validate reference images, or raise ``ValueError``."""

    @abstractmethod
    def on_control_output(self, custom_output: Mapping[str, object]) -> bool:
        """Handle an engine output that carries no media; return whether it was one."""

    @abstractmethod
    def _on_updates(self, metadata: Mapping[str, object]) -> None:
        """Handle the update outcomes that come with a rendered chunk."""

    # ---- client messages ----

    async def open_with(self, images: list[bytes]) -> None:
        """Use the images of ``session.start``, unless the client already sent others."""
        async with self._references_lock:
            references = await self._prepare_references(images)
        if not self._wanted.references:
            self._wanted = replace(self._wanted, references=references)
            self._advance()

    async def append(self, data: bytes) -> dict[str, object]:
        self._require_open_input()
        await self._buffer_media(data)
        self._advance()
        return {"type": "session.input.appended", **self._buffered_metadata("buffered")}

    def commit(self) -> dict[str, object]:
        """End an utterance: its last partial unit renders now."""
        self._require_open_input()
        self._end_utterance()
        self._advance()
        return {"type": "session.input.committed", **self._buffered_metadata("buffered")}

    def clear(self) -> dict[str, object]:
        """Drop all media not yet submitted. Media appended from now on starts at ``next_chunk_index``."""
        self._require_open_input()
        discarded = self._buffered_metadata("discarded")
        self._drop_buffered()
        return {"type": "session.input.cleared", **discarded, "next_chunk_index": self._units_submitted}

    def abort_rollout(self) -> None:
        """Signal the running rollout to stop immediately without advancing session state yet."""
        self._require_open_input()
        if self._rollout is not None:
            self._rollout.ended.set()

    def is_active_rollout(self, rollout: LiveRollout) -> bool:
        return self._rollout is rollout and not rollout.ended.is_set()

    def cancel(self) -> dict[str, object]:
        """End the running rollout with its unfinished chunks; the next one opens from the latest conditions."""
        self._require_open_input()
        discarded = self._buffered_metadata("discarded")
        self._drop_buffered()
        if self._rollout is not None:
            self._rollout.ended.set()
            self._rollout = None
        # The next rollout opens with these updates, on a new history.
        self._settle({PROMPT, REFERENCE, RESET}, self._revision)
        self._units_submitted = self._units_rendered
        self._advance()
        return {"type": "session.input.cancelled", **discarded, "next_chunk_index": self._units_submitted}

    def reset(self, event_id: str) -> dict[str, object]:
        """Restart the model history before the next unit submitted. Buffered media is kept."""
        self._require_open_input()
        self._update(RESET, event_id, self._wanted)
        return {"type": "session.input.reset.queued", "next_chunk_index": self._units_submitted}

    async def set_references(self, event_id: str, images: list[bytes]) -> dict[str, object]:
        self._require_open_input()
        async with self._references_lock:
            references = await self._prepare_references(images)
        self._update(REFERENCE, event_id, replace(self._wanted, references=references))
        return {"type": "session.input.reference.queued"}

    def set_prompt(self, event_id: str, prompt: str) -> None:
        self._require_open_input()
        self._update(PROMPT, event_id, replace(self._wanted, prompt=prompt))

    def finish(self) -> dict[str, object]:
        """Take no more input; the session ends once everything buffered is rendered."""
        self._require_open_input()
        if self._buffered() and not self._wanted.references:
            raise ValueError("the buffered input needs a reference image before it can render")
        self._end_utterance()
        self._finishing = True
        self._advance()
        return {"type": "session.input.finish.queued", **self._buffered_metadata("buffered")}

    # ---- engine side ----

    async def next_rollout(self) -> LiveRollout | None:
        """Wait until a rollout can open and return it, or ``None`` when the session has finished."""
        while True:
            self._changed.clear()
            if self._drained():
                return None
            unit = self._opening_unit()
            if unit is not None:
                self._confirmed = self._wanted
                self._rollout = LiveRollout(self._event(unit, prompt=self._wanted.prompt))
                return self._rollout
            await self._changed.wait()

    def on_started(self) -> None:
        """The engine answered the opening unit, so it takes further ones."""
        assert self._rollout is not None
        self._rollout.started = True
        self._advance()

    def on_chunk(self, metadata: Mapping[str, object]) -> dict[str, object]:
        """Account for one rendered chunk and return the stream metadata the client sees."""
        self._on_updates(metadata)
        event_ids = [event_id for _, event_id in self._settled]
        self._settled = []
        coalesced, self._coalesced_event_ids = self._coalesced_event_ids, []
        index = self._units_rendered
        self._units_rendered += 1
        self._advance()
        return {
            "generation_chunk_index": index,
            "started_event_ids": event_ids,
            "active_event_ids": [],
            "completed_event_ids": list(event_ids),
            "coalesced_event_ids": coalesced,
        }

    # ---- shared bookkeeping ----

    def _require_open_input(self) -> None:
        if self._finishing:
            raise ValueError("the session input is finished")

    def _buffered_metadata(self, prefix: str) -> dict[str, object]:
        return {f"{prefix}_{self.media_unit}": self._buffered()}

    def _drained(self) -> bool:
        return self._finishing and not self._buffered() and self._units_submitted == self._units_rendered

    def _event(self, unit: dict[str, object], *, prompt: str | None = None) -> OmniInteractionEvent:
        event: dict[str, object] = {"multi_modal_data": {self.modality: unit}}
        if prompt is not None:
            event["prompt"] = prompt
        return cast(OmniInteractionEvent, event)

    def _submit(self, unit: dict[str, object]) -> None:
        assert self._rollout is not None
        self._revision += 1
        self._rollout.outbox.put_nowait({"event_id": f"live-input-{self._revision}", "event": self._event(unit)})

    def _record_settled(self, kind: str, event_id: str) -> None:
        if kind != RESET:
            kept: list[tuple[str, str]] = []
            for old_kind, old_event_id in self._settled:
                if old_kind == kind:
                    self._coalesced_event_ids.append(old_event_id)
                else:
                    kept.append((old_kind, old_event_id))
            self._settled = kept
        self._settled.append((kind, event_id))

    def _update(self, kind: str, event_id: str, conditions: Conditions) -> None:
        if len(self._pending) >= MAX_PENDING_UPDATES:
            raise ValueError("too many pending updates; wait for the next chunk")
        self._wanted = conditions
        if self._rollout is None:
            # Nothing runs yet: the rollout opens with the update.
            self._record_settled(kind, event_id)
        else:
            self._revision += 1
            update = PendingUpdate(kind, event_id, conditions)
            self._pending[self._revision] = update
            self._submit_update(self._revision, update)
        self._advance()

    def _take_pending(self, kinds: set[str], revision: int) -> list[PendingUpdate]:
        taken = [key for key, update in self._pending.items() if key <= revision and update.kind in kinds]
        return [self._pending.pop(key) for key in taken]

    def _settle(self, kinds: set[str], revision: int) -> None:
        """Report the updates up to ``revision`` with the next chunk, as applied or as replaced by a later one."""
        updates = self._take_pending(kinds, revision)
        latest = {update.kind: update for update in updates}
        for update in updates:
            if update.kind == RESET or latest[update.kind] is update:
                self._record_settled(update.kind, update.event_id)
            else:
                self._coalesced_event_ids.append(update.event_id)
            if update.kind == PROMPT:
                self._confirmed = replace(self._confirmed, prompt=update.conditions.prompt)
            elif update.kind == REFERENCE:
                self._confirmed = replace(self._confirmed, references=update.conditions.references)

    def _fail(self, kinds: set[str], revision: int, reason: str) -> None:
        """Report the updates up to ``revision`` as failed and go back to the conditions still in use."""
        for update in self._take_pending(kinds, revision):
            self._report_failure(update.event_id, f"The {update.kind} update failed: {reason}")
        waiting = {update.kind for update in self._pending.values()}
        if PROMPT in kinds and PROMPT not in waiting:
            self._wanted = replace(self._wanted, prompt=self._confirmed.prompt)
        if REFERENCE in kinds and REFERENCE not in waiting:
            self._wanted = replace(self._wanted, references=self._confirmed.references)

    def _advance(self) -> None:
        """Submit the units that fit and wake whoever waits for the session to move on."""
        rollout = self._rollout
        while (
            rollout is not None
            and rollout.started
            and self._units_submitted - self._units_rendered < MAX_UNITS_IN_FLIGHT
            and (unit := self._take_unit()) is not None
        ):
            self._units_submitted += 1
            self._submit(unit)
        if rollout is not None and self._drained():
            rollout.ended.set()
        self._changed.set()
