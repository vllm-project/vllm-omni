# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded coordinator for worker-resident duplex model sessions."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)
DEFAULT_RPC_TIMEOUT_S, DEFAULT_DRAIN_DEADLINE_S, DEFAULT_MAX_ATTEMPTS = 30.0, 30.0, 5
DEFAULT_BACKOFF_DELAYS_S: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)


class ModelSessionLeaseState(str, Enum):
    ABSENT = "absent"
    OPENING = "opening"
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    QUARANTINED = "quarantined"


class ModelSessionError(RuntimeError): ...


class ModelSessionCapacityError(ModelSessionError): ...


class ModelSessionQuarantinedError(ModelSessionError): ...


class ModelSessionRpcError(ModelSessionError): ...


@dataclass
class ModelSessionEntry:
    session_key: str
    stage_id: int
    client_gen: int
    client: Any
    incarnation: int
    expected_ranks: int = 1
    aggregate_ack: bool = False
    state: ModelSessionLeaseState = ModelSessionLeaseState.OPENING
    open_task: asyncio.Task[None] | None = None
    close_task: asyncio.Task[BaseException | None] | None = None
    sleep_task: asyncio.Future[Any] | None = None
    first_close_done: asyncio.Event | None = None
    attempts: int = 0
    last_error: BaseException | None = None


@dataclass
class _SessionSlot:
    session_key: str
    incarnation: int
    stages: dict[int, ModelSessionEntry] = field(default_factory=dict)
    retiring: bool = False


@dataclass(frozen=True)
class ModelSessionDrainReport:
    closed_count: int
    unresolved: tuple[ModelSessionEntry, ...]
    quarantined: tuple[ModelSessionEntry, ...]

    @property
    def ok(self) -> bool:
        return not self.unresolved and not self.quarantined


def uses_aggregate_ack(client: Any) -> bool:
    """True when client's collective RPC reduces all-rank bool status into ``[True]``."""
    if type(flag := getattr(client, "aggregates_collective_rpc", None)) is bool:
        return flag
    eng = getattr(client, "_engine", None)
    return (
        type(client).__name__ == "InlineStageDiffusionClient"
        or type(getattr(eng, "executor", None)).__name__ == "MultiprocDiffusionExecutor"
    )


def _validate_ack(res: Any, *, ranks: int, agg: bool, method: str, key: str) -> None:
    ok_seq = isinstance(res, (list, tuple)) and bool(res) and all(r is True for r in res)
    if (ok_seq and (len(res) == ranks or (agg and len(res) == 1))) or (res is True and (ranks == 1 or agg)):
        return
    raise ModelSessionRpcError(f"{method} invalid reply {res!r} for {key} (ranks={ranks}, agg={agg})")


def _cancel_tasks(ls: ModelSessionEntry) -> list[asyncio.Future[Any]]:
    out = []
    for t in (ls.open_task, ls.sleep_task, ls.close_task):
        if t is not None and not t.done():
            t.cancel()
            t.add_done_callback(lambda f: None if f.cancelled() else f.exception())
            out.append(t)
    return out


def _open_error(ls: ModelSessionEntry, key: str) -> BaseException:
    err = ls.last_error
    return (
        ModelSessionRpcError(f"Open interrupted for {key}")
        if err is None or isinstance(err, asyncio.CancelledError)
        else err
    )


class DuplexModelSessionCoordinator:
    """Authoritative ``sessions[session_key] -> stages[stage_id]`` lifecycle manager."""

    def __init__(
        self,
        *,
        max_sessions: int | None = None,
        rpc_timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
        backoff_delays_s: tuple[float, ...] = DEFAULT_BACKOFF_DELAYS_S,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        bad_max = max_sessions is not None and (type(max_sessions) is not int or max_sessions < 0)
        if bad_max or type(max_attempts) is not int or max_attempts < 1 or rpc_timeout_s <= 0:
            raise ValueError("Invalid coordinator limits")
        self.max_sessions, self.rpc_timeout_s, self.max_attempts = max_sessions, float(rpc_timeout_s), max_attempts
        self.backoff_delays_s = tuple(float(d) for d in backoff_delays_s) if backoff_delays_s else (1.0,)
        self._clock, self._sleep = clock, sleep
        self._slots: dict[str, _SessionSlot] = {}
        self._quarantined: set[int] = set()
        self._unavailable: set[int] = set()
        self._inc, self._stopped, self._draining = 0, False, False

    def _leases(self) -> list[tuple[_SessionSlot, ModelSessionEntry]]:
        return [(s, ls) for s in list(self._slots.values()) for ls in list(s.stages.values())]

    @property
    def active_slot_count(self) -> int:
        return len(self._slots)

    @property
    def quarantined_client_gens(self) -> frozenset[int]:
        return frozenset(self._quarantined)

    def get_state(self, session_key: str, stage_id: int, client_gen: int | None = None) -> ModelSessionLeaseState:
        ls = s.stages.get(stage_id) if (s := self._slots.get(session_key)) is not None else None
        return (
            ModelSessionLeaseState.ABSENT
            if ls is None or (client_gen is not None and ls.client_gen != client_gen)
            else ls.state
        )

    def stop_admission(self) -> None:
        self._stopped = True

    def mark_generation_unavailable(self, client_gen: int) -> None:
        self._unavailable.add(client_gen)

    async def _rpc(self, ls: ModelSessionEntry, method: str) -> None:
        try:
            coro = ls.client.collective_rpc_async(method=method, args=(ls.session_key,), timeout=self.rpc_timeout_s)
            res = await asyncio.wait_for(coro, timeout=self.rpc_timeout_s)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise ModelSessionRpcError(f"{method} failed for {ls.session_key}: {exc}") from exc
        _validate_ack(res, ranks=ls.expected_ranks, agg=ls.aggregate_ack, method=method, key=ls.session_key)

    def _release(self, slot: _SessionSlot, ls: ModelSessionEntry) -> bool:
        if self._slots.get(slot.session_key) is not slot or slot.stages.get(ls.stage_id) is not ls:
            return False
        slot.stages.pop(ls.stage_id, None)
        ls.state = ModelSessionLeaseState.CLOSED
        if not slot.stages:
            self._slots.pop(slot.session_key, None)
        return True

    async def open(
        self,
        *,
        session_key: str,
        stage_id: int,
        client: Any,
        client_gen: int | None = None,
        expected_ranks: int = 1,
        aggregate_ack: bool | None = None,
        incarnation: int | None = None,
    ) -> ModelSessionEntry:
        S, gen = ModelSessionLeaseState, id(client) if client_gen is None else client_gen
        agg = uses_aggregate_ack(client) if aggregate_ack is None else aggregate_ack
        if self._stopped:
            raise ModelSessionError("Model session coordinator admission is stopped")
        ok_k = (
            isinstance(session_key, str) and bool(session_key) and type(expected_ranks) is int and expected_ranks >= 1
        )
        if not (ok_k and type(agg) is bool):
            raise ValueError("Invalid model session key, rank count, or aggregate_ack")
        if gen in self._quarantined:
            raise ModelSessionQuarantinedError(f"Replica generation {gen} is quarantined")
        if gen in self._unavailable:
            raise ModelSessionRpcError(f"Replica generation {gen} is unavailable")
        if (slot := self._slots.get(session_key)) is None:
            if self.max_sessions is not None and len(self._slots) >= self.max_sessions:
                raise ModelSessionCapacityError(f"Capacity exhausted ({len(self._slots)}/{self.max_sessions})")
            self._inc += incarnation is None
            inc = self._inc if incarnation is None else incarnation
            slot = self._slots[session_key] = _SessionSlot(session_key, inc)
        elif (incarnation is not None and slot.incarnation != incarnation) or slot.retiring:
            raise ModelSessionRpcError(f"Slot {session_key} cannot accept open")
        if (ls := slot.stages.get(stage_id)) is None:
            ls = ModelSessionEntry(session_key, stage_id, gen, client, slot.incarnation, expected_ranks, agg)
            slot.stages[stage_id] = ls

            async def _do_open() -> None:
                try:
                    await self._rpc(ls, "reset_ar_diffusion_session")
                    if gen in self._unavailable or gen in self._quarantined:
                        raise ModelSessionRpcError(f"Replica generation {gen} unavailable after reset")
                except BaseException as exc:
                    is_c = isinstance(exc, asyncio.CancelledError)
                    if not is_c:
                        ls.last_error = ls.last_error or exc
                    if slot.stages.get(stage_id) is ls and ls.state == S.OPENING:
                        if self._start_close(slot, ls, wait_open=False) and not is_c and ls.first_close_done:
                            await asyncio.shield(ls.first_close_done.wait())
                    raise
                if slot.stages.get(stage_id) is ls and ls.state == S.OPENING and not slot.retiring:
                    ls.state = S.OPEN

            ls.open_task = asyncio.create_task(_do_open())
        else:
            if (ls.client_gen, ls.expected_ranks, ls.aggregate_ack) != (gen, expected_ranks, agg):
                raise ModelSessionRpcError(f"Immutable stage-{stage_id} lease contract mismatch for {session_key}")
            if ls.state == S.OPEN:
                return ls
            if ls.state != S.OPENING or ls.open_task is None:
                cls = ModelSessionQuarantinedError if ls.state == S.QUARANTINED else ModelSessionRpcError
                raise cls(f"{session_key} stage-{stage_id} is {ls.state.value}")
        try:
            await asyncio.shield(ls.open_task)
        except asyncio.CancelledError:
            if (cur := asyncio.current_task()) is not None and getattr(cur, "cancelling", lambda: False)():
                raise
            raise _open_error(ls, session_key) from None
        if ls.state != S.OPEN or slot.retiring or slot.stages.get(stage_id) is not ls:
            raise _open_error(ls, session_key)
        return ls

    def _start_close(self, slot: _SessionSlot, ls: ModelSessionEntry, *, wait_open: bool | None = None):
        S = ModelSessionLeaseState
        if slot.stages.get(ls.stage_id) is not ls or ls.state == S.QUARANTINED:
            return None
        if ls.state == S.CLOSING and ls.close_task is not None and not ls.close_task.done():
            return ls.close_task
        wo = (ls.state == S.OPENING) if wait_open is None else wait_open
        ls.state, ls.first_close_done = S.CLOSING, asyncio.Event()
        ls.close_task = asyncio.create_task(self._retire_lease(slot, ls, wait_open=wo))
        return ls.close_task

    async def _retire_lease(self, slot: _SessionSlot, ls: ModelSessionEntry, *, wait_open: bool):
        S, cur, done_ev = ModelSessionLeaseState, asyncio.current_task(), ls.first_close_done
        try:
            if wait_open and ls.open_task is not None:
                await asyncio.gather(asyncio.shield(ls.open_task), return_exceptions=True)
            while slot.stages.get(ls.stage_id) is ls and ls.attempts < self.max_attempts:
                ls.attempts += 1
                try:
                    await self._rpc(ls, "close_ar_diffusion_session")
                except Exception as exc:
                    ls.last_error = exc
                    if done_ev is not None:
                        done_ev.set()
                    if slot.stages.get(ls.stage_id) is not ls:
                        return None
                    if ls.attempts >= self.max_attempts:
                        ls.state = S.QUARANTINED
                        self._quarantined.add(ls.client_gen)
                        logger.error(
                            "Close exhausted (%s s%d g%d): %s", ls.session_key, ls.stage_id, ls.client_gen, exc
                        )
                        return exc
                    if not self._draining:
                        delay = self.backoff_delays_s[min(ls.attempts - 1, len(self.backoff_delays_s) - 1)]
                        ls.sleep_task = asyncio.ensure_future(self._sleep(delay))
                        try:
                            await ls.sleep_task
                        except asyncio.CancelledError:
                            if not self._draining:
                                raise
                        finally:
                            ls.sleep_task = None
                else:
                    ls.last_error = None
                    self._release(slot, ls)
                    return None
            return ls.last_error
        finally:
            if done_ev is not None:
                done_ev.set()
            if ls.close_task is cur:
                ls.close_task = None

    async def retire(self, *, session_key: str, incarnation: int | None = None) -> None:
        S, slot = ModelSessionLeaseState, self._slots.get(session_key)
        if slot is None or (incarnation is not None and slot.incarnation != incarnation):
            return
        slot.retiring, waiters, err = True, [], None
        for ls in list(slot.stages.values()):
            if ls.state == S.QUARANTINED:
                err = err or ls.last_error or ModelSessionQuarantinedError(f"{session_key} quarantined")
            else:
                self._start_close(slot, ls)
                if ls.first_close_done is not None:
                    waiters.append((ls, ls.first_close_done))
        if waiters:
            await asyncio.gather(*(asyncio.shield(ev.wait()) for _, ev in waiters))
            err = err or next((ls.last_error for ls, _ in waiters if ls.last_error is not None), None)
        if err is not None:
            raise err

    async def mark_worker_destroyed(self, client_gen: int) -> int:
        self._quarantined.discard(client_gen)
        self._unavailable.discard(client_gen)
        released = 0
        for slot, ls in self._leases():
            if ls.client_gen == client_gen:
                if ls.first_close_done is not None:
                    ls.first_close_done.set()
                released += self._release(slot, ls)
                _cancel_tasks(ls)
        return released

    async def drain(self, *, deadline_s: float = DEFAULT_DRAIN_DEADLINE_S) -> ModelSessionDrainReport:
        S, self._stopped, self._draining = ModelSessionLeaseState, True, True
        budget = max(0.0, float(deadline_s))
        wall_dl, clock_dl = time.monotonic() + budget, self._clock() + budget
        tracked = []
        for slot, ls in self._leases():
            slot.retiring = True
            if ls.sleep_task is not None and not ls.sleep_task.done():
                ls.sleep_task.cancel()
            if (task := self._start_close(slot, ls)) is not None:
                tracked.append((ls, task))
        rem = lambda: max(0.0, min(wall_dl - time.monotonic(), clock_dl - self._clock()))  # noqa: E731
        if tracked and (r := rem()) > 0.0:
            await asyncio.wait([t for _, t in tracked], timeout=r)
        closed = sum(ls.state == S.CLOSED for ls, _ in tracked)
        unresolved: list[ModelSessionEntry] = []
        quarantined: list[ModelSessionEntry] = []
        owned: list[asyncio.Future[Any]] = []
        for _, ls in self._leases():
            (quarantined if ls.state == S.QUARANTINED else unresolved).append(ls)
            owned.extend(_cancel_tasks(ls))
        if owned:
            await asyncio.wait(owned, timeout=rem())
        return ModelSessionDrainReport(closed, tuple(unresolved), tuple(quarantined))
