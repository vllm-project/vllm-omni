# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure-CPU tests for DuplexModelSessionCoordinator and TP4 aggregate ACK contracts."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from types import SimpleNamespace as Ns
from typing import Any

import pytest

from vllm_omni.engine.duplex import model_sessions as ms
from vllm_omni.engine.duplex.model_sessions import ModelSessionLeaseState as S

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class VirtualClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = float(start)
        self._w: list[tuple[float, asyncio.Event]] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        ev = asyncio.Event()
        self._w.append((self.now + float(delay), ev))
        await ev.wait()

    def advance(self, dt: float) -> None:
        self.now += float(dt)
        due, self._w = [ev for t, ev in self._w if t <= self.now], [(t, ev) for t, ev in self._w if t > self.now]
        for ev in due:
            ev.set()


class FakeClient:
    def __init__(self, ranks: int = 1, *, aggregate: bool = False) -> None:
        self.ranks, self.aggregates_collective_rpc = ranks, aggregate
        self.calls: list[tuple[str, str]] = []
        self.outcomes: dict[str, deque[Any]] = {}
        self.gates: dict[str, tuple[asyncio.Event, asyncio.Event]] = {}
        self.od_config = Ns(parallel_config=Ns(world_size=ranks))

    def enqueue(self, m: str, *items: Any) -> None:
        self.outcomes.setdefault(m, deque()).extend(items)

    def block(self, m: str) -> tuple[asyncio.Event, asyncio.Event]:
        self.gates[m] = (asyncio.Event(), asyncio.Event())
        return self.gates[m]

    def count(self, m: str) -> int:
        return sum(x == m for x, _ in self.calls)

    async def collective_rpc_async(self, method: str, args: tuple[Any, ...] = (), **_: Any) -> Any:
        key = args[0] if args else ""
        self.calls.append((method, key))
        if method in self.gates:
            self.gates[method][0].set()
            await self.gates[method][1].wait()
        default = [True] if self.aggregates_collective_rpc else [True] * self.ranks
        out = q.popleft() if (q := self.outcomes.get(method)) else default
        if isinstance(out, BaseException):
            raise out
        return (await r if asyncio.iscoroutine(r := out(method, key)) else r) if callable(out) else out


def _open(coord: ms.DuplexModelSessionCoordinator, k: str, sid: int, c: Any, gen: int, **kw: Any) -> Any:
    return coord.open(session_key=k, stage_id=sid, client=c, client_gen=gen, **kw)


@pytest.mark.asyncio
async def test_coalesced_open_tp4_aggregate_and_immutable_binding() -> None:
    coord, tp4, c2 = ms.DuplexModelSessionCoordinator(max_sessions=2), FakeClient(4, aggregate=True), FakeClient(1)
    assert ms.uses_aggregate_ack(tp4) and not ms.uses_aggregate_ack(c2)
    e, g = tp4.block("reset_ar_diffusion_session")
    t1 = asyncio.create_task(_open(coord, "s/0", 1, tp4, 1, expected_ranks=4))
    await e.wait()
    t2 = asyncio.create_task(_open(coord, "s/0", 1, tp4, 1, expected_ranks=4))
    await asyncio.sleep(0)
    assert tp4.count("reset_ar_diffusion_session") == 1
    g.set()
    e1, e2 = await asyncio.gather(t1, t2)
    assert e1 is e2 and e1.state == S.OPEN
    for cli, gen, rk in ((FakeClient(4, aggregate=True), 99, 4), (tp4, 1, 2)):
        with pytest.raises(ms.ModelSessionRpcError):
            await _open(coord, "s/0", 1, cli, gen, expected_ranks=rk)
    await _open(coord, "s/0", 2, c2, 2)
    await coord.retire(session_key="s/0")
    await coord.retire(session_key="s/0")
    assert coord.active_slot_count == 0
    with pytest.raises(ms.ModelSessionCapacityError):
        await _open(ms.DuplexModelSessionCoordinator(max_sessions=0), "z/0", 1, c2, 2)


_BAD_ACKS = [([1], 1, False), ([True], 2, False), (TimeoutError(), 1, False), ([False], 4, True), ([], 4, True)]


@pytest.mark.asyncio
@pytest.mark.parametrize(("bad", "ranks", "agg"), _BAD_ACKS)
async def test_strict_ack_rejection_and_compensating_close(bad: Any, ranks: int, agg: bool) -> None:
    coord, bc = ms.DuplexModelSessionCoordinator(max_sessions=2), FakeClient(ranks, aggregate=agg)
    bc.enqueue("reset_ar_diffusion_session", bad)
    with pytest.raises(ms.ModelSessionRpcError):
        await _open(coord, "b/0", 1, bc, 9, expected_ranks=ranks)
    assert bc.count("close_ar_diffusion_session") == 1 and coord.active_slot_count == 0
    assert (await _open(coord, "b/0", 1, bc, 9, expected_ranks=ranks)).state == S.OPEN


@pytest.mark.asyncio
async def test_cancel_retry_quarantine_and_bounded_drain() -> None:
    coord, c1, order = ms.DuplexModelSessionCoordinator(max_sessions=2), FakeClient(), []
    e, g = c1.block("reset_ar_diffusion_session")

    def _rec(tag: str) -> Any:
        def _fn(m: str, _: str) -> list[bool]:
            order.append(f"{tag}:{m}")
            return [True]

        return _fn

    c1.enqueue("reset_ar_diffusion_session", _rec("end"))
    c1.enqueue("close_ar_diffusion_session", _rec("run"))
    open_task = asyncio.create_task(_open(coord, "o/0", 1, c1, 1))
    await e.wait()
    open_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await open_task
    rt = asyncio.create_task(coord.retire(session_key="o/0"))
    await asyncio.sleep(0)
    assert c1.count("close_ar_diffusion_session") == 0
    g.set()
    await rt
    assert order == ["end:reset_ar_diffusion_session", "run:close_ar_diffusion_session"] and not coord.active_slot_count

    clock = VirtualClock(10.0)
    cr = ms.DuplexModelSessionCoordinator(max_sessions=1, clock=clock, sleep=clock.sleep)
    bad, fresh = FakeClient(2), FakeClient()
    await _open(cr, "q/0", 1, bad, 77, expected_ranks=2)
    bad.enqueue("close_ar_diffusion_session", *[RuntimeError("dead") for _ in range(5)])
    with pytest.raises(ms.ModelSessionRpcError):
        await cr.retire(session_key="q/0")
    for dt in (0.5, 0.5, 2.0, 4.0, 8.0):
        clock.advance(dt)
        for _ in range(5):
            await asyncio.sleep(0)
    assert cr.get_state("q/0", 1, 77) == S.QUARANTINED and 77 in cr.quarantined_client_gens
    with pytest.raises(ms.ModelSessionQuarantinedError):
        await _open(cr, "q/1", 1, bad, 77)
    with pytest.raises(ms.ModelSessionCapacityError):
        await _open(cr, "q/1", 1, fresh, 88)
    assert await cr.mark_worker_destroyed(77) == 1 and (await _open(cr, "q/1", 1, fresh, 88)).state == S.OPEN

    sticky, cd = FakeClient(), ms.DuplexModelSessionCoordinator(max_sessions=2)
    await _open(cd, "st/0", 1, sticky, 6, incarnation=1)

    async def _sticky(_m: str, _k: str) -> list[bool]:
        try:
            await asyncio.sleep(0.12)
        except asyncio.CancelledError:
            await asyncio.sleep(0.12)
        return [True]

    sticky.enqueue("close_ar_diffusion_session", _sticky)
    t0 = time.monotonic()
    rep = await cd.drain(deadline_s=0.01)
    assert time.monotonic() - t0 < 0.06 and not rep.ok and len(rep.unresolved) == 1
    with pytest.raises(RuntimeError, match="stopped"):
        await _open(cd, "st/1", 1, sticky, 6)

    c_ch, f1 = ms.DuplexModelSessionCoordinator(max_sessions=4), FakeClient(4, aggregate=True)
    await _open(c_ch, "r/0", 1, f1, 1, expected_ranks=4, incarnation=2)
    await c_ch.retire(session_key="r/0", incarnation=1)
    assert c_ch.get_state("r/0", 1, 1) == S.OPEN
    await c_ch.retire(session_key="r/0", incarnation=2)
    assert c_ch.active_slot_count == 0


@pytest.mark.asyncio
async def test_worker_destruction_and_unavailable_races() -> None:
    c1, cli1 = ms.DuplexModelSessionCoordinator(max_sessions=2), FakeClient()
    await _open(c1, "d1/0", 1, cli1, 10)
    rt1 = asyncio.create_task(c1.retire(session_key="d1/0"))
    await c1.mark_worker_destroyed(10)
    await asyncio.wait_for(rt1, timeout=0.2)
    assert c1.active_slot_count == 0

    for mode, gen in (("destroy", 20), ("unavail", 30), ("retire_destroy", 40), ("drain0", 50)):
        c, cli = ms.DuplexModelSessionCoordinator(max_sessions=2), FakeClient()
        e, g = cli.block("reset_ar_diffusion_session")
        t = asyncio.create_task(_open(c, f"d/{gen}", 1, cli, gen))
        await e.wait()
        if mode == "destroy":
            await c.mark_worker_destroyed(gen)
        elif mode == "unavail":
            c.mark_generation_unavailable(gen)
            g.set()
        elif mode == "retire_destroy":
            rt = asyncio.create_task(c.retire(session_key=f"d/{gen}"))
            await asyncio.sleep(0)
            await c.mark_worker_destroyed(gen)
            await asyncio.wait_for(rt, timeout=0.2)
        else:
            await c.drain(deadline_s=0.0)
        with pytest.raises(ms.ModelSessionRpcError):
            await asyncio.wait_for(t, timeout=0.2)
        assert c.get_state(f"d/{gen}", 1, gen) != S.OPEN
