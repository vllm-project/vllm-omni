# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""``_omni_control.drive`` against ``while (aw := driver.advance(host, r)) is not None:
r = await aw``: results, suspension, exceptions, cancellation, contextvars, the
generator protocol, invalid awaitables and reference cleanup."""

import asyncio
import collections.abc
import contextvars
import gc
import inspect
import types
import weakref

import pytest

from tests.rust._extension import native as _omni_control

pytestmark = [pytest.mark.local_model, pytest.mark.cpu]

drive = _omni_control.drive


class Script:
    """Driver returning ``steps[i](result)`` on call ``i`` and ``None`` after the last step."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.results = []

    def advance(self, host, result):
        self.results.append(result)
        if len(self.results) > len(self.steps):
            return None
        return self.steps[len(self.results) - 1](result)


class Host:
    drive: collections.abc.Generator[object, None, None]


async def ready(value):
    return value


@types.coroutine
def legacy(value):
    yield
    return value


@types.coroutine
def legacy_ready(value):
    yield from ()
    return value


def finish(d):
    with pytest.raises(StopIteration) as info:
        d.send(None)
    return info.value.value


def test_awaitable_protocol_shape():
    d = drive(Script(), None)
    assert type(d).__name__ == "Drive"
    assert inspect.isawaitable(d)
    assert isinstance(d, collections.abc.Coroutine)
    assert d.__await__() is d
    assert isinstance(d, collections.abc.Iterator)
    assert iter(d) is d
    assert finish(d) is None


def test_driver_must_provide_callable_advance():
    with pytest.raises(AttributeError):
        drive(object(), None)
    with pytest.raises(TypeError, match="callable"):
        drive(types.SimpleNamespace(advance=1), None)


def test_immediate_completions_chain_without_yielding():
    script = Script(lambda r: ready(1), lambda r: ready(r + 1), lambda r: legacy_ready(r))
    assert finish(drive(script, Host())) is None
    assert script.results == [None, 1, 2, 2]


def test_many_immediate_steps_do_not_recurse():
    count = 100_000

    class Counter:
        def advance(self, host, result):
            return None if result == count else ready((result or 0) + 1)

    assert finish(drive(Counter(), None)) is None


def test_bare_yield_is_a_value_not_stop_iteration():
    script = Script(lambda r: asyncio.sleep(0), lambda r: legacy("v"))
    d = drive(script, None)
    assert next(d) is None
    assert script.results == [None]
    assert d.send(None) is None
    assert script.results == [None, None]
    assert finish(d) is None
    assert script.results == [None, None, "v"]


def test_sleep_zero_yields_to_other_tasks():
    order = []

    class Driver:
        def advance(self, host, result):
            order.append("advance")
            return asyncio.sleep(0) if order.count("advance") < 3 else None

    async def other():
        for _ in range(2):
            order.append("other")
            await asyncio.sleep(0)

    async def main():
        await asyncio.gather(drive(Driver(), None), other())

    asyncio.run(main())
    assert order == ["advance", "other", "advance", "other", "advance"]


def test_queue_get_and_future_results_pass_through():
    async def main():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str] = asyncio.Queue()
        fut = loop.create_future()
        script = Script(
            lambda r: queue.get(),
            lambda r: queue.get(),
            lambda r: fut,
            lambda r: Box(fut),
        )

        async def producer():
            for item in ("a", "b"):
                await asyncio.sleep(0)
                queue.put_nowait(item)
            loop.call_soon(fut.set_result, "f")

        result = await asyncio.gather(drive(script, Host()), producer())
        return script.results, result

    results, gathered = asyncio.run(main())
    assert results == [None, "a", "b", "f", "f"]
    assert gathered == [None, None]


class Box:
    """Custom awaitable whose ``__await__`` is a generator."""

    def __init__(self, inner):
        self.inner = inner

    def __await__(self):
        return (yield from self.inner.__await__())


def test_escaping_exception_ends_drive_without_advance():
    async def main():
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        loop.call_soon(fut.set_exception, KeyError("lost"))
        script = Script(lambda r: fut)
        d = drive(script, Host())
        with pytest.raises(KeyError, match="lost"):
            await d
        return script, d

    script, d = asyncio.run(main())
    assert script.results == [None]
    with pytest.raises(RuntimeError, match="reuse"):
        d.send(None)


def test_effect_adapter_reports_exception_as_value():
    async def effect(fut):
        try:
            return await fut
        except KeyError as exc:
            return ("error", exc.args[0])

    async def main():
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        loop.call_soon(fut.set_exception, KeyError("k"))
        script = Script(lambda r: effect(fut))
        await drive(script, Host())
        return script.results

    assert asyncio.run(main()) == [None, ("error", "k")]


def test_advance_exception_propagates():
    def boom(result):
        raise LookupError("advance")

    script = Script(boom)
    d = drive(script, None)
    with pytest.raises(LookupError, match="advance"):
        next(d)
    with pytest.raises(RuntimeError, match="reuse"):
        next(d)
    assert script.results == [None]


def test_stop_iteration_from_advance_becomes_runtime_error():
    def stop(result):
        raise StopIteration("hidden")

    d = drive(Script(stop), None)
    with pytest.raises(RuntimeError, match="StopIteration") as info:
        next(d)
    assert isinstance(info.value.__cause__, StopIteration)


@pytest.mark.parametrize("pending", ["future", "coroutine"])
def test_cancellation_propagates_and_stops_advancing(pending):
    cleaned = []

    async def main():
        fut = asyncio.get_running_loop().create_future()

        async def waiter():
            try:
                await fut
            finally:
                cleaned.append(True)

        script = Script(lambda r: fut if pending == "future" else waiter())

        async def run():
            await drive(script, Host())

        task = asyncio.create_task(run())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return script, fut

    script, fut = asyncio.run(main())
    assert script.results == [None]
    assert fut.cancelled()
    assert cleaned == ([True] if pending == "coroutine" else [])


def test_cancellation_handled_by_effect_continues_like_await():
    async def bounded(fut):
        try:
            return await asyncio.wait_for(fut, 0.01)
        except asyncio.TimeoutError:
            return "timeout"

    async def main():
        fut = asyncio.get_running_loop().create_future()
        script = Script(lambda r: bounded(fut))
        await drive(script, Host())
        return script.results

    assert asyncio.run(main()) == [None, "timeout"]


def test_drive_can_be_scheduled_as_task():
    async def main():
        script = Script(lambda r: asyncio.sleep(0, "x"))
        assert await asyncio.create_task(drive(script, Host())) is None
        return script.results

    assert asyncio.run(main()) == [None, "x"]


def test_cancel_before_first_step_never_advances():
    async def main():
        script = Script(lambda r: asyncio.sleep(0))
        task = asyncio.create_task(drive(script, Host()))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return script.results

    assert asyncio.run(main()) == []


def test_contextvars_follow_the_awaiting_task():
    var = contextvars.ContextVar("var", default="unset")
    seen = []

    async def setter():
        await asyncio.sleep(0)
        var.set("child")
        return var.get()

    class Driver:
        def advance(self, host, result):
            seen.append((result, var.get()))
            return setter() if result is None else None

    async def run(label):
        var.set(label)
        await drive(Driver(), None)
        return var.get()

    async def main():
        mine = await asyncio.create_task(run("task"))
        return mine, var.get()

    assert asyncio.run(main()) == ("child", "unset")
    assert seen == [(None, "task"), ("child", "child")]


def test_reentry_is_rejected_without_corrupting_state():
    host = Host()
    errors = []

    class Driver:
        def advance(self, h, result):
            for call in (lambda: h.drive.send(None), h.drive.close, h.drive.__await__):
                with pytest.raises(ValueError, match="already executing") as info:
                    call()
                errors.append(info.type)
            return None if result == "done" else legacy("done")

    host.drive = drive(Driver(), host)
    assert next(host.drive) is None
    assert finish(host.drive) is None
    assert errors == [ValueError] * 6


def test_awaiting_itself_or_twice_is_rejected():
    host = Host()
    host.drive = drive(Script(lambda r: host.drive), host)
    with pytest.raises(ValueError, match="already executing"):
        next(host.drive)

    d = drive(Script(), None)
    d.__await__()
    with pytest.raises(RuntimeError, match="reuse"):
        d.__await__()

    async def main():
        d = drive(Script(), None)
        await d
        with pytest.raises(RuntimeError, match="reuse"):
            await d

    asyncio.run(main())


def test_send_non_none_before_start():
    script = Script()
    d = drive(script, None)
    with pytest.raises(TypeError, match="just-started"):
        d.send(1)
    assert finish(d) is None
    assert script.results == [None]


class NotIterator:
    def __await__(self):
        return 1


class AwaitsCoroutine:
    def __init__(self):
        self.coro = ready(1)

    def __await__(self):
        return self.coro


class AwaitNone:
    __await__ = None


def plain_generator():
    yield


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda: 1, "can't be used in 'await' expression"),
        (object, "can't be used in 'await' expression"),
        (AwaitNone, "can't be used in 'await' expression"),
        (plain_generator, "can't be used in 'await' expression"),
        (NotIterator, "non-iterator"),
        (AwaitsCoroutine, "non-iterator of type .coroutine."),
    ],
)
def test_invalid_awaitables_raise_type_error(make, message):
    made = []

    def step(result):
        made.append(make())
        return made[-1]

    script = Script(step)
    d = drive(script, None)
    with pytest.raises(TypeError, match=message):
        next(d)
    assert script.results == [None]
    for obj in made:
        if isinstance(obj, AwaitsCoroutine):
            obj.coro.close()


@types.coroutine
def recovering(log):
    try:
        yield "a"
    except KeyError:
        log.append("caught")
        yield "b"
    return "c"


def test_throw_is_forwarded_and_child_may_continue():
    log: list[str] = []
    script = Script(lambda r: recovering(log))
    d = drive(script, None)
    assert d.send(None) == "a"
    assert d.throw(KeyError) == "b"
    assert finish(d) is None
    assert log == ["caught"]
    assert script.results == [None, "c"]


@types.coroutine
def returning_on_error():
    try:
        yield "a"
    except KeyError as exc:
        return ("handled", exc.args)


def test_throw_handled_by_child_returns_to_advance():
    script = Script(lambda r: returning_on_error())
    d = drive(script, None)
    assert d.send(None) == "a"
    with pytest.raises(StopIteration):
        d.throw(KeyError, "k")
    assert script.results == [None, ("handled", ("k",))]


class NoThrow:
    def __await__(self):
        return iter(["x"])


def test_throw_into_child_without_throw_raises():
    script = Script(lambda r: NoThrow())
    d = drive(script, None)
    assert d.send(None) == "x"
    with pytest.raises(KeyError):
        d.throw(KeyError("k"))
    assert script.results == [None]
    with pytest.raises(RuntimeError, match="reuse"):
        d.send(None)


def test_throw_argument_forms():
    d = drive(Script(), None)
    with pytest.raises(TypeError, match="deriving from BaseException"):
        d.throw(1)
    with pytest.raises(TypeError, match="separate value"):
        d.throw(KeyError("k"), "v")
    with pytest.raises(ValueError) as info:
        d.throw(ValueError, ("a", "b"))
    assert info.value.args == ("a", "b")
    with pytest.raises(KeyError):
        d.throw(KeyError)

    try:
        raise LookupError("tb")
    except LookupError as exc:
        tb = exc.__traceback__
    d = drive(Script(), None)
    with pytest.raises(LookupError) as info:
        d.throw(LookupError, LookupError("x"), tb)
    assert info.value.args == ("x",)
    assert info.value.__traceback__ is not None


def test_throw_stop_iteration_into_pending_becomes_runtime_error():
    d = drive(Script(), None)
    with pytest.raises(RuntimeError, match="StopIteration"):
        d.throw(StopIteration)


@types.coroutine
def tracked(log):
    try:
        yield "pending"
    finally:
        log.append("closed")


@pytest.mark.parametrize("how", ["close", "generator_exit"])
def test_close_closes_pending_child(how):
    log: list[str] = []
    script = Script(lambda r: tracked(log))
    d = drive(script, None)
    assert d.send(None) == "pending"
    if how == "close":
        assert d.close() is None
    else:
        with pytest.raises(GeneratorExit):
            d.throw(GeneratorExit)
    assert log == ["closed"]
    assert script.results == [None]
    with pytest.raises(RuntimeError, match="reuse"):
        d.send(None)
    assert d.close() is None


def test_owning_coroutine_close_closes_child():
    log: list[str] = []
    script = Script(lambda r: tracked(log))

    async def owner():
        await drive(script, None)

    coro = owner()
    assert coro.send(None) == "pending"
    coro.close()
    assert log == ["closed"]
    assert script.results == [None]


def test_finished_and_failed_drives_release_references():
    boxes: weakref.WeakSet[Box] = weakref.WeakSet()

    def boxed(result):
        box = Box(asyncio.sleep(0))
        boxes.add(box)
        return box

    host = Host()
    driver = Script(boxed, lambda r: ready(r))
    refs = (weakref.ref(host), weakref.ref(driver))
    d = drive(driver, host)
    while True:
        try:
            d.send(None)
        except StopIteration:
            break
    del host, driver
    assert [ref() for ref in refs] == [None, None]
    assert len(boxes) == 0

    def boom(result):
        raise KeyError

    host, driver = Host(), Script(boom)
    refs = (weakref.ref(host), weakref.ref(driver))
    d = drive(driver, host)
    with pytest.raises(KeyError):
        next(d)
    del host, driver
    assert [ref() for ref in refs] == [None, None]
    assert d is not None


def test_suspended_cycle_is_collected():
    log: list[str] = []
    host = Host()
    host.drive = drive(Script(lambda r: tracked(log)), host)
    assert host.drive.send(None) == "pending"
    ref = weakref.ref(host)
    del host
    gc.collect()
    assert ref() is None
    assert log == ["closed"]
