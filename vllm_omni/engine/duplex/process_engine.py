# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Process-owned native duplex runtime and its session-only engine client.

Only a privately inherited socketpair connects the frontend and worker. Typed
commands/events are encoded as MessagePack data, never executable objects.
The native engine retains its orchestrator thread and owns all stage clients.
"""

from __future__ import annotations

import asyncio
import itertools
import multiprocessing
import os
import signal
import socket
import threading
import traceback
import uuid
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Protocol, TypeGuard

import anyio
import msgpack
import msgspec
import uvloop
from anyio.abc import TaskGroup
from vllm.logger import init_logger
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.config.endpoint_policy import EndpointRestriction, OmniServingCapability
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import commands, events
from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer, DuplexOutputOverflowError
from vllm_omni.engine.duplex.events import AudioDelta, ResponseDone, SessionClosed, error_event
from vllm_omni.engine.duplex.messages import (
    CloseDuplexSessionMessage,
    DuplexControlResultMessage,
    DuplexSessionCommandMessage,
    DuplexSessionError,
    DuplexSessionEventMessage,
    OpenDuplexSessionMessage,
    ResumeDuplexSessionMessage,
    TouchDuplexSessionMessage,
)
from vllm_omni.tracing import capture_trace_headers

logger = init_logger(__name__)
_QUEUE_SIZE = 2048
_QUEUE_BYTES = 16 * 1024 * 1024
_MAX_MESSAGE_BYTES = 64 * 1024 * 1024
_READ_BYTES = 512 * 1024
_SOCKET_BUF_BYTES = 4 * 1024 * 1024
_WRITE_BATCH_BYTES = 512 * 1024
_WRITE_BATCH_MAX_ITEMS = 64
_PRIORITY_OPERATIONS = frozenset({"open_session_async", "check_health"})
_REF_AUDIO_INTERN_SLOTS = 64
_REF_AUDIO_INTERN_MIN_BYTES = 1024
_REF_AUDIO_INTERN_MAX_BYTES = 2 * 1024 * 1024
_REF_AUDIO_STORE_KEY = "_ipc_ref_audio_store"
_REF_AUDIO_LOAD_KEY = "_ipc_ref_audio_load"


def _internable_ref_audio(uri: object) -> TypeGuard[str]:
    """Limit the intern table to plain ASCII data URIs within the byte budget."""
    return (
        type(uri) is str
        and _REF_AUDIO_INTERN_MIN_BYTES <= len(uri) <= _REF_AUDIO_INTERN_MAX_BYTES
        and uri.startswith("data:")
        and uri.isascii()
    )


def _tune_ipc_socket(sock: socket.socket) -> None:
    """Best-effort raise Unix socket buffers so 32-session burst opens do not stall."""
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        with suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, opt, _SOCKET_BUF_BYTES)


_COMMAND_TYPES = {
    value.__name__: value
    for value in vars(commands).values()
    if isinstance(value, type) and issubclass(value, commands.DuplexCommand)
}
_EVENT_TYPES = {
    value.__name__: value
    for value in vars(events).values()
    if isinstance(value, type) and issubclass(value, events.DuplexEvent)
}
_CONTROLS = frozenset({"open_session_async", "close_session_async", "resume_session_async", "touch_session_async"})


class WorkerRuntime(Protocol):
    """Factory result; the process module has no entrypoint/model imports."""

    model: str
    engine: Any  # Native engine or the lightweight engine used by spawn tests.
    process_warmup_audio: dict[str, object]
    process_warmup_turn: dict[str, object]

    async def check_health(self) -> None: ...

    def shutdown(self) -> None: ...


EngineFactory = Callable[[str, dict[str, Any]], WorkerRuntime]


@dataclass(frozen=True)
class ProcessDuplexStageMetadata:
    """Small deployment snapshot; stage clients and processors stay in the worker."""

    stage_id: int
    stage_type: str
    engine_args: dict[str, int | None]


@dataclass(frozen=True)
class ProcessDuplexMetadata:
    """Serializable startup facts needed by the frontend without stage clients."""

    model: str
    num_stages: int
    stage_configs: list[ProcessDuplexStageMetadata]
    config_path: str | None
    duplex_session_config: DuplexSessionRuntimeConfig
    duplex_capabilities: DuplexCapabilities
    frontend_group_count: int
    frontend_max_sessions: int
    warmup_audio: dict[str, object]
    endpoint_restrictions: list[tuple[str, str]]
    warmup_turn: dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_runtime(cls, runtime: WorkerRuntime) -> ProcessDuplexMetadata:
        """Snapshot deployment facts after the native runtime has initialized."""
        engine = runtime.engine
        stages = []
        for stage, vllm_config in zip(engine.stage_configs, engine.stage_vllm_configs):
            model_config = getattr(vllm_config, "model_config", None)
            max_model_len = getattr(model_config, "max_model_len", None)
            stages.append(
                ProcessDuplexStageMetadata(
                    stage_id=stage.stage_id,
                    stage_type=getattr(stage.stage_type, "value", stage.stage_type),
                    engine_args={
                        "max_model_len": max_model_len
                        if max_model_len is not None
                        else stage.engine_args.get("max_model_len")
                    },
                )
            )
        return cls(
            model=runtime.model,
            num_stages=engine.num_stages,
            stage_configs=stages,
            config_path=engine.config_path,
            duplex_session_config=engine.duplex_session_config,
            duplex_capabilities=engine.duplex_capabilities,
            frontend_group_count=engine.duplex_frontend_group_count,
            frontend_max_sessions=engine.duplex_frontend_max_sessions,
            warmup_audio=runtime.process_warmup_audio,
            warmup_turn=dict(runtime.process_warmup_turn),
            endpoint_restrictions=[(r.capability.name, r.reason) for r in engine.endpoint_restrictions],
        )


class _MessageSocket:
    """Bounded FIFO with control-priority lane, coalesced batch writer, and streaming MessagePack reader."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        unpacker: msgpack.Unpacker | None = None,
    ) -> None:
        self.reader, self.writer = reader, writer
        self.unpacker = unpacker if unpacker is not None else _new_unpacker()
        self.priority_queue: deque[bytes] = deque()
        self.queue: deque[bytes] = deque()
        self._through_barrier = 0
        self.pending_bytes = 0
        self._has_data = asyncio.Event()
        self._space = asyncio.Event()
        self._failure: str | None = None

    @staticmethod
    def entry(message: tuple[Any, ...]) -> bytes:
        """Encode one message and reject payloads exceeding the queue byte budget."""
        payload = msgspec.msgpack.encode(message)
        if len(payload) > _QUEUE_BYTES:
            raise ValueError("Duplex IPC message exceeds the 16 MiB queue budget")
        return payload

    def put_nowait(self, entry: bytes, *, priority: bool = False, barrier: bool = False) -> None:
        """Admit encoded data without waiting; raise QueueFull or engine_dead."""
        if self._failure is not None:
            raise DuplexSessionError(self._failure, code="engine_dead")
        if len(self.priority_queue) + len(self.queue) >= _QUEUE_SIZE:
            raise asyncio.QueueFull
        if self.pending_bytes + len(entry) > _QUEUE_BYTES:
            raise asyncio.QueueFull
        if priority and not barrier and not self._through_barrier:
            self.priority_queue.append(entry)
        else:
            self.queue.append(entry)
            # A priority message queued behind a close must also stay ahead
            # of later opens if a drain splits this ordinary batch.
            if barrier or priority:
                self._through_barrier = len(self.queue)
        self.pending_bytes += len(entry)
        self._has_data.set()

    async def send(
        self, message: tuple[Any, ...], *, timeout: float | None = None, priority: bool = False, barrier: bool = False
    ) -> None:
        """Wait for queue admission, not peer delivery.

        A barrier keeps later priority messages behind it until it is written.
        The optional timeout bounds capacity waits and reports retryable
        backpressure. Cancellation before admission leaves no queued message.
        """
        entry = self.entry(message)
        try:
            self.put_nowait(entry, priority=priority, barrier=barrier)
        except asyncio.QueueFull:
            try:
                await asyncio.wait_for(self.send_entry(entry, priority=priority, barrier=barrier), timeout)
            except (TimeoutError, asyncio.TimeoutError) as exc:
                raise DuplexSessionError(
                    "Duplex IPC queue is full", code="engine_backpressure", retryable=True
                ) from exc

    async def send_entry(
        self,
        entry: bytes,
        *,
        priority: bool = False,
        barrier: bool = False,
        valid: Callable[[], bool] | None = None,
    ) -> None:
        """Recheck held audio after each capacity wait, immediately before admission."""
        while valid is None or valid():
            try:
                self.put_nowait(entry, priority=priority, barrier=barrier)
                return
            except asyncio.QueueFull:
                self._space.clear()
                await self._space.wait()

    async def write(self) -> None:
        """Drain priority then ordinary messages, preserving FIFO within each lane.

        Only the owning loop admits or removes entries. Release queue capacity
        before draining the transport, including for a single oversized batch item.
        """
        try:
            coalesce_writes = isinstance(self.writer, asyncio.StreamWriter)
            while self._failure is None:
                if not self.priority_queue and not self.queue:
                    self._has_data.clear()
                    await self._has_data.wait()
                    continue
                batch_bytes = 0
                chunks: list[bytes] = []
                for _ in range(_WRITE_BATCH_MAX_ITEMS):
                    lane = self.priority_queue or self.queue
                    if not lane or (batch_bytes and batch_bytes + len(lane[0]) > _WRITE_BATCH_BYTES):
                        break
                    payload = lane.popleft()
                    if lane is self.queue and self._through_barrier:
                        self._through_barrier -= 1
                    self.pending_bytes -= len(payload)
                    batch_bytes += len(payload)
                    if coalesce_writes:
                        chunks.append(payload)
                    else:
                        self.writer.write(payload)
                if coalesce_writes and chunks:
                    self.writer.write(chunks[0] if len(chunks) == 1 else b"".join(chunks))
                self._space.set()
                await self.writer.drain()
        finally:
            self.close()

    async def receive(self) -> Any:
        """Decode the next value, retaining partial and trailing data across reads."""
        unpacker = self.unpacker
        while True:
            try:
                return next(unpacker)
            except StopIteration:
                pass
            chunk = await self.reader.read(_READ_BYTES)
            if not chunk:
                raise EOFError("Duplex IPC connection closed")
            unpacker.feed(chunk)

    def close(self, detail: str = "Duplex IPC connection closed") -> None:
        """Reject new sends, wake capacity waiters, and close the socket transport."""
        if self._failure is not None:
            return
        self._failure = detail
        self.priority_queue.clear()
        self.queue.clear()
        self._through_barrier = 0
        self.pending_bytes = 0
        self._space.set()
        self._has_data.set()
        self.writer.close()


def _new_unpacker() -> msgpack.Unpacker:
    return msgpack.Unpacker(raw=False, strict_map_key=False, timestamp=3, max_buffer_size=_MAX_MESSAGE_BYTES)


def _error(exc: Exception) -> dict[str, Any]:
    return {
        "message": str(exc),
        "code": getattr(exc, "code", "engine_error"),
        "retryable": getattr(exc, "retryable", False),
        "session_id": getattr(exc, "session_id", None),
    }


def _worker(sock: socket.socket, model: str, options: dict[str, Any], factory: EngineFactory) -> None:
    """Create a process group for the runtime and its children, then start its loop."""
    os.setsid()
    uvloop.run(_serve_worker(sock, model, options, factory))


async def _serve_worker_socket(
    sock: socket.socket,
    runtime: WorkerRuntime,
    *,
    orchestrator: Any | None = None,
) -> None:
    """Attach the already-initialized runtime to ``sock`` and serve until shutdown."""
    channel = None
    try:
        sock.setblocking(False)
        reader, writer = await asyncio.open_connection(sock=sock)
        channel = _MessageSocket(reader, writer)
        if orchestrator is not None:
            await _DirectDuplexProcessWorker(runtime, channel, orchestrator).run()
        else:
            await _DuplexProcessWorker(runtime, channel).run()
    finally:
        if channel is not None:
            channel.close()
            # A disconnected or stalled frontend must not keep the orchestrator
            # in loop teardown waiting for a transport flush.
            try:
                async with asyncio.timeout(1):  # type: ignore[attr-defined]
                    await channel.writer.wait_closed()
            except TimeoutError:
                channel.writer.transport.abort()
            except ConnectionError:
                pass


async def _serve_worker(sock: socket.socket, model: str, options: dict[str, Any], factory: EngineFactory) -> None:
    """Initialize the runtime, send its startup result, and serve until shutdown.

    Startup uses the blocking socket before handing it to asyncio. This scope
    owns native runtime cleanup after the worker tasks have stopped.
    """
    runtime = None
    ready = False
    stopping = False
    active_task: asyncio.Task[None] | None = None
    previous = {}

    def request_stop(*_: Any) -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        # Never raise through the factory. The runtime must be assigned before
        # we unwind, even if the signal arrives just as construction completes.
        task = active_task
        if task is not None:
            with suppress(RuntimeError):
                task.get_loop().call_soon_threadsafe(task.cancel)

    async def serve(orchestrator: Any = None) -> None:
        nonlocal active_task
        active_task = asyncio.current_task()
        if stopping:
            return
        assert runtime is not None
        try:
            await _serve_worker_socket(sock, runtime, orchestrator=orchestrator)
        except asyncio.CancelledError:
            if not stopping:
                raise

    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            # Embedded workers on a non-main thread cannot own process signals.
            with suppress(ValueError):
                # A native handler reported as None cannot be restored by Python.
                if signal.getsignal(sig) is not None:
                    previous[sig] = signal.signal(sig, request_stop)
        if stopping:
            return
        runtime = factory(model, options)
        if stopping:
            return
        payload = msgspec.msgpack.encode((True, ProcessDuplexMetadata.from_runtime(runtime)))
        if len(payload) > _MAX_MESSAGE_BYTES:
            raise ValueError("Oversized duplex startup metadata")
        sock.sendall(payload)
        ready = True
        direct_getter = getattr(runtime.engine, "direct_orchestrator_transport", None)
        transport = direct_getter() if callable(direct_getter) else None
        if transport is None:
            await asyncio.create_task(serve())
        else:
            loop, orchestrator = transport
            ipc = serve(orchestrator)
            try:
                submitted = asyncio.run_coroutine_threadsafe(ipc, loop)
            except RuntimeError:
                ipc.close()
                raise
            # Cancelling the concurrent future completes it *before* the IPC
            # coroutine unwinds. Cancel the task on its own loop and wait for
            # its transport and buffers to close before stopping the runtime.
            worker = asyncio.wrap_future(submitted)
            try:
                while not worker.done():
                    await asyncio.wait((worker,), timeout=0.5)
                    if not worker.done() and not loop.is_running():
                        raise RuntimeError("Duplex orchestrator stopped during IPC")
                if worker.cancelled():
                    raise RuntimeError("Duplex orchestrator cancelled IPC")
                await worker
            except asyncio.CancelledError:
                request_stop()
                if loop.is_running():
                    await asyncio.wait((worker,), timeout=2)
                raise
            finally:
                if not submitted.done():
                    submitted.cancel()
    except Exception:
        logger.exception("Duplex engine process failed")
        if not ready:
            with suppress(OSError):
                sock.sendall(msgspec.msgpack.encode((False, traceback.format_exc())))
    finally:
        # Keep the same handlers installed and inert throughout shutdown.
        stopping = True
        try:
            if runtime is not None:
                runtime.shutdown()
        finally:
            try:
                sock.close()
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)


class _ProcessOutputBuffer(DuplexOutputBuffer):
    """Native session buffer that forwards invalidations over the process boundary."""

    def __init__(self, limits: DuplexSessionRuntimeConfig, notify: Callable[[str, int], None]) -> None:
        super().__init__(
            max_bytes=limits.max_pending_output_bytes_per_session,
            max_events=limits.max_pending_output_events_per_session,
        )
        self._notify_invalidation = notify

    def invalidate(self, response_id: str, through_epoch: int) -> None:
        super().invalidate(response_id, through_epoch)
        self._notify_invalidation(response_id, through_epoch)


class _DirectProcessOutputBuffer(DuplexOutputBuffer):
    """Single-loop session buffer that writes directly to ``_MessageSocket`` when uncongested.

    Runs on the orchestrator's event loop, eliminating per-session ``pump_session``
    tasks, cross-thread ``call_soon_threadsafe`` wakeups, and redundant
    ``to_realtime()``/``json_byte_len()`` work on the uncongested hot path. Under
    channel backpressure it falls back to bounded ``DuplexOutputBuffer`` queueing
    and a lazy FIFO drain task, preserving overflow and invalidation contracts.
    """

    def __init__(
        self,
        limits: DuplexSessionRuntimeConfig,
        session_id: str,
        channel: _MessageSocket,
        *,
        on_start_drain: Callable[[_DirectProcessOutputBuffer], None],
        on_retired: Callable[[str, _DirectProcessOutputBuffer], None],
    ) -> None:
        super().__init__(
            max_bytes=limits.max_pending_output_bytes_per_session,
            max_events=limits.max_pending_output_events_per_session,
        )
        self._session_id = session_id
        self._channel = channel
        self._on_start_drain = on_start_drain
        self._on_retired = on_retired
        self._draining = False

    def _start_drain(self) -> None:
        if not self._draining:
            self._draining = True
            self._on_start_drain(self)

    def put(self, event: events.DuplexEvent) -> bool:
        if isinstance(event, SessionClosed):
            self.close(event)
            return True
        if self._closed:
            return False
        try:
            entry = self._channel.entry(("event", self._session_id, type(event).__name__, event))
        except ValueError as exc:
            # The shared socket cannot carry this event, even after draining.
            raise DuplexOutputOverflowError(str(exc)) from exc
        if not self._draining and not self._pending and len(entry) <= self._max_bytes:
            try:
                self._channel.put_nowait(entry, priority=isinstance(event, events.SessionCreated))
                return True
            except DuplexSessionError:
                return False
            except asyncio.QueueFull:
                pass
        ok = super().put(event)
        if ok:
            self._start_drain()
        return ok

    def invalidate(self, response_id: str, through_epoch: int) -> None:
        if self._pending or self._held is not None:
            super().invalidate(response_id, through_epoch)
        entry = self._channel.entry(("invalidate", self._session_id, response_id, through_epoch))
        try:
            self._channel.put_nowait(entry)
        except DuplexSessionError:
            return
        except asyncio.QueueFull:
            logger.error("Duplex IPC invalidation queue overflow")
            self._channel.close("Duplex IPC invalidation queue overflow")

    def close(self, event: SessionClosed | None = None) -> None:
        if self._closed:
            return
        # Let the shared buffer enforce its independent terminal size limit.
        super().close(event)
        if self._draining:
            return
        if self._terminal is not None:
            terminal = self._terminal
            try:
                self._channel.put_nowait(
                    self._channel.entry(("event", self._session_id, type(terminal).__name__, terminal))
                )
            except asyncio.QueueFull:
                self._start_drain()
                return
            except DuplexSessionError:
                pass
            self._terminal = None
        self._on_retired(self._session_id, self)

    async def drain(self) -> None:
        """One owner through the last capacity wait, including a concurrent close."""
        try:
            while self._pending or self._terminal is not None:
                event = await self.get()
                if event is None:
                    break
                await self._channel.send_entry(
                    self._channel.entry(("event", self._session_id, type(event).__name__, event)),
                    priority=isinstance(event, events.SessionCreated),
                    valid=partial(self.is_valid, event),
                )
        finally:
            # There is no yield between observing an empty queue and retiring.
            # Cancellation or channel failure must never spawn a replacement.
            self._held = None
            self._draining = False
            if self._closed:
                self._on_retired(self._session_id, self)


class _DuplexProcessWorker:
    """Child-side session forwarding; owns buffers and supervised runtime tasks."""

    def __init__(self, runtime: WorkerRuntime, channel: _MessageSocket) -> None:
        self.runtime, self.engine, self.channel = runtime, runtime.engine, channel
        self.loop = asyncio.get_running_loop()
        self.buffers: dict[str, DuplexOutputBuffer] = {}
        self._ref_audio_intern_slots: dict[int, str] = {}
        self.tasks: TaskGroup

    async def run(self) -> None:
        """Supervise worker tasks, cancelling siblings on failure or disconnect."""
        async with anyio.create_task_group() as self.tasks:
            self.tasks.start_soon(self.read_requests)
            self.tasks.start_soon(self.pump_engine)
            with suppress(ConnectionError):
                await self.channel.write()
            self.tasks.cancel_scope.cancel()

    def notify_invalidation(self, session_id: str, response_id: str, through_epoch: int) -> None:
        """Schedule an invalidation from the orchestrator thread onto the IPC loop.

        Overflow closes the channel: losing an invalidation could let stale
        audio reach the frontend.
        """
        entry = self.channel.entry(("invalidate", session_id, response_id, through_epoch))

        def enqueue() -> None:
            try:
                self.channel.put_nowait(entry)
            except DuplexSessionError:
                return  # The channel closed before this callback ran.
            except asyncio.QueueFull:
                logger.error("Duplex IPC invalidation queue overflow")
                self.channel.close("Duplex IPC invalidation queue overflow")

        self.loop.call_soon_threadsafe(enqueue)

    async def send_event(self, session_id: str, event: events.DuplexEvent) -> None:
        await self.channel.send(
            ("event", session_id, type(event).__name__, event),
            priority=isinstance(event, events.SessionCreated),
        )

    async def pump_session(self, session_id: str, buffer: DuplexOutputBuffer) -> None:
        """Forward valid buffered events until closure, then retire the buffer."""
        try:
            while (event := await buffer.get()) is not None:
                if buffer.is_valid(event):
                    await self.send_event(session_id, event)
        finally:
            if self.buffers.get(session_id) is buffer:
                self.buffers.pop(session_id)

    async def pump_engine(self) -> None:
        """Forward engine events, routing session closure through its output buffer."""
        while True:
            for message in await self.engine.get_outputs_async():
                if not isinstance(message, DuplexSessionEventMessage):
                    raise RuntimeError(f"Unexpected session-only engine output: {message!r}")
                buffer = self.buffers.get(message.session_id)
                if isinstance(message.event, SessionClosed) and buffer is not None:
                    buffer.close(message.event)
                else:
                    await self.send_event(message.session_id, message.event)

    async def control(self, request_id: int, operation: str, args: list[Any], kwargs: dict[str, Any]) -> None:
        """Keep close, resume and touch replies behind already queued events and invalidations."""
        priority = operation in _PRIORITY_OPERATIONS
        try:
            if operation == "open_session_async":
                session_id = args[0]
                args[1] = msgspec.convert(args[1], type=DuplexSessionConfig)
                buffer = _ProcessOutputBuffer(
                    self.engine.duplex_session_config, partial(self.notify_invalidation, session_id)
                )
                self.buffers[session_id] = buffer
                self.tasks.start_soon(self.pump_session, session_id, buffer)
                try:
                    result = await self.engine.open_session_async(*args, output_buffer=buffer, **kwargs)
                    if not result.ok:
                        buffer.close()
                except BaseException:
                    buffer.close()
                    raise
            elif operation == "check_health":
                await self.runtime.check_health()
                result = None
            else:
                result = await getattr(self.engine, operation)(*args, **kwargs)
            await self.channel.send(("result", request_id, True, result), priority=priority)
        except Exception as exc:
            await self.channel.send(("result", request_id, False, _error(exc)), priority=priority)

    def _resolve_interned_ref_audio(self, args: list[Any], kwargs: dict[str, Any]) -> None:
        """Maintain the FIFO-ordered inline ``data:`` ``ref_audio`` intern table on receive."""
        if not isinstance(kwargs, dict) or not isinstance(args, list):
            raise ValueError("Invalid duplex open arguments")
        storing = _REF_AUDIO_STORE_KEY in kwargs
        if not storing and _REF_AUDIO_LOAD_KEY not in kwargs:
            return
        if (storing and _REF_AUDIO_LOAD_KEY in kwargs) or len(args) < 2 or not isinstance(args[1], dict):
            raise ValueError("Invalid interned ref_audio request")
        slot = kwargs.pop(_REF_AUDIO_STORE_KEY if storing else _REF_AUDIO_LOAD_KEY)
        if type(slot) is not int or not 0 <= slot < _REF_AUDIO_INTERN_SLOTS:
            raise ValueError("Unknown interned ref_audio slot")
        slots = getattr(self, "_ref_audio_intern_slots", None)
        if slots is None:
            slots = {}
            self._ref_audio_intern_slots = slots
        raw_ref = args[1].get("ref_audio")
        if storing:
            if not _internable_ref_audio(raw_ref):
                raise ValueError("Invalid interned ref_audio value")
            slots[slot] = raw_ref
        elif raw_ref is not None:
            raise ValueError("Cannot load an interned ref_audio slot with an inline value")
        elif slot not in slots:
            raise ValueError(f"Unknown interned ref_audio slot: {slot}")
        else:
            args[1]["ref_audio"] = slots[slot]

    async def _submit_command(self, session_id: str, command: commands.DuplexCommand) -> None:
        await self.engine.submit_command_async(session_id, command)

    async def read_requests(self) -> None:
        """Dispatch commands in receive order and run control RPCs concurrently."""
        scheduled_controls = False
        with suppress(EOFError, ConnectionError):
            while True:
                request_id, operation, args, kwargs = await self.channel.receive()
                if operation == "shutdown":
                    break
                if operation == "submit_command_async":
                    if scheduled_controls:
                        # A coalesced read can return immediately. Give earlier
                        # controls a chance to dispatch before an inline command.
                        await asyncio.sleep(0)
                        scheduled_controls = False
                    session_id, name, data = args
                    command: commands.DuplexCommand = msgspec.convert(data, type=_COMMAND_TYPES[name])
                    try:
                        await self._submit_command(session_id, command)
                    except Exception as exc:
                        await self.send_event(
                            session_id,
                            error_event(
                                getattr(exc, "code", "engine_error"),
                                str(exc),
                                event_id=getattr(command, "event_id", None),
                            ),
                        )
                elif operation in _CONTROLS or operation == "check_health":
                    if operation == "open_session_async":
                        try:
                            self._resolve_interned_ref_audio(args, kwargs)
                        except ValueError as exc:
                            await self.channel.send(("result", request_id, False, _error(exc)), priority=True)
                            continue
                    self.tasks.start_soon(self.control, request_id, operation, args, kwargs)
                    scheduled_controls = True
                else:
                    raise ValueError(f"Unsupported duplex IPC operation: {operation}")
        self.tasks.cancel_scope.cancel()


class _DirectDuplexProcessWorker(_DuplexProcessWorker):
    """Same-loop worker running directly on ``DuplexOrchestrator``'s uvloop.

    Eliminates the cross-thread ``janus.Queue`` hop, the ``RpcResultRouter``
    thread wakeup, and per-session ``pump_session`` tasks on the hot path.
    """

    def __init__(self, runtime: WorkerRuntime, channel: _MessageSocket, orchestrator: Any) -> None:
        super().__init__(runtime, channel)
        self._manager = orchestrator.session_manager

    async def run(self) -> None:
        try:
            await super().run()
        finally:
            # The manager may still emit while the native runtime is shutting
            # down. Stop further writes to the retired task group.
            for buffer in tuple(self.buffers.values()):
                buffer.close()
            self.buffers.clear()

    def _retire_direct_buffer(self, session_id: str, buffer: _DirectProcessOutputBuffer) -> None:
        if self.buffers.get(session_id) is buffer:
            self.buffers.pop(session_id, None)

    def _start_direct_drain(self, buffer: _DirectProcessOutputBuffer) -> None:
        self.tasks.start_soon(buffer.drain)

    async def control(self, request_id: int, operation: str, args: list[Any], kwargs: dict[str, Any]) -> None:
        """Execute duplex controls directly against ``DuplexSessionManager`` on this loop."""
        priority = operation in _PRIORITY_OPERATIONS
        try:
            if operation == "open_session_async":
                session_id = args[0]
                if session_id in self.buffers:
                    raise DuplexSessionError(
                        "Duplex session already exists", code="session_exists", session_id=session_id
                    )
                config = msgspec.convert(args[1], type=DuplexSessionConfig)
                timeout = kwargs.get("timeout", 60.0)
                buffer = _DirectProcessOutputBuffer(
                    self.engine.duplex_session_config,
                    session_id,
                    self.channel,
                    on_start_drain=self._start_direct_drain,
                    on_retired=self._retire_direct_buffer,
                )
                self.buffers[session_id] = buffer
                try:
                    open_msg = OpenDuplexSessionMessage(
                        control_id=uuid.uuid4().hex,
                        session_id=session_id,
                        session_config=config,
                        output_buffer=buffer,
                        trace_headers=capture_trace_headers(),
                    )
                    result = await self._manager.execute_control_direct(open_msg, operation="open", timeout=timeout)
                    if not result.ok:
                        buffer.close()
                except BaseException:
                    buffer.close()
                    raise
            elif operation == "close_session_async":
                close_msg = CloseDuplexSessionMessage(
                    control_id=uuid.uuid4().hex,
                    session_id=args[0],
                    reason=kwargs.get("reason", "client_close"),
                )
                result = await self._manager.execute_control_direct(
                    close_msg, operation="close", timeout=kwargs.get("timeout", 10.0)
                )
            elif operation == "resume_session_async":
                resume_msg = ResumeDuplexSessionMessage(
                    control_id=kwargs.get("control_id") or uuid.uuid4().hex,
                    session_id=args[0],
                    expected_lease_generation=kwargs["expected_lease_generation"],
                )
                result = await self._manager.execute_control_direct(
                    resume_msg, operation="resume", timeout=kwargs.get("timeout", 10.0)
                )
            elif operation == "touch_session_async":
                touch_msg = TouchDuplexSessionMessage(
                    control_id=uuid.uuid4().hex,
                    session_id=args[0],
                    activity=kwargs["activity"],
                    expected_lease_generation=kwargs.get("expected_lease_generation"),
                )
                result = await self._manager.execute_control_direct(
                    touch_msg, operation="touch", timeout=kwargs.get("timeout", 10.0)
                )
            elif operation == "check_health":
                await self.runtime.check_health()
                result = None
            else:
                result = await getattr(self.engine, operation)(*args, **kwargs)
            await self.channel.send(("result", request_id, True, result), priority=priority)
        except Exception as exc:
            await self.channel.send(("result", request_id, False, _error(exc)), priority=priority)

    async def _submit_command(self, session_id: str, command: commands.DuplexCommand) -> None:
        self._manager.dispatch(DuplexSessionCommandMessage(session_id=session_id, command=command))


class ProcessDuplexEngineClient:
    """Session engine client; owns IPC and local delivery buffers, never handles.

    Invalidation is applied before later events on the IPC stream. It cannot
    revoke a frontend send already committed before the notification arrives.
    """

    supported_tasks: tuple[str, ...] = ()
    input_processor = None

    def __init__(self, model: str, options: dict[str, Any], *, factory: EngineFactory) -> None:
        """Spawn the runtime and synchronously wait for startup metadata or failure."""
        from vllm.v1.metrics.prometheus import setup_multiprocess_prometheus

        if os.name != "posix":
            raise ValueError("The process duplex backend requires a POSIX host")
        if "PROMETHEUS_MULTIPROC_DIR" not in os.environ:
            setup_multiprocess_prometheus()
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._ids = itertools.count()
        self._buffers: dict[str, DuplexOutputBuffer] = {}
        # False during open, True once admitted, absent after any command or control.
        self._awaiting_first_command: dict[str, bool] = {}
        self._send_lock = asyncio.Lock()
        self._ref_audio_intern_slots: dict[str, int] = {}
        self._ref_audio_intern_ring: list[str | None] = [None] * _REF_AUDIO_INTERN_SLOTS
        self._ref_audio_intern_next = 0
        self._invalidated: dict[str, dict[str, int]] = {}
        self._outputs: asyncio.Queue[DuplexSessionEventMessage] = asyncio.Queue()
        self._failure: str | None = None
        self._channel: _MessageSocket | None = None
        self._start_task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._cleanup_tasks: set[asyncio.Task[Any]] = set()
        self._lifecycle_lock = threading.RLock()
        self._join_thread: threading.Thread | None = None
        self._closed = False
        self._graceful_shutdown_attempted = False
        self._unpacker = _new_unpacker()
        self._socket, child = socket.socketpair()
        _tune_ipc_socket(self._socket)
        _tune_ipc_socket(child)
        self._socket.settimeout(float(options.get("init_timeout", 600)) + 30)
        self._process = multiprocessing.get_context("spawn").Process(
            target=_worker, args=(child, model, options, factory), name="duplex-engine"
        )
        try:
            self._process.start()
            child.close()
            ok, facts = self._read_startup()
            if not ok:
                raise RuntimeError(f"Duplex engine process startup failed:\n{facts}")
            self.metadata = msgspec.convert(facts, type=ProcessDuplexMetadata)
            self.config_path = self.metadata.config_path
            self.stage_configs = self.metadata.stage_configs
            self.endpoint_restrictions = tuple(
                EndpointRestriction(OmniServingCapability[name], reason)
                for name, reason in self.metadata.endpoint_restrictions
            )
            self.duplex_session_config = self.metadata.duplex_session_config
            self.duplex_capabilities = self.metadata.duplex_capabilities
            self.num_stages = self.metadata.num_stages
            self.duplex_frontend_group_count = self.metadata.frontend_group_count
            self.duplex_frontend_max_sessions = self.metadata.frontend_max_sessions
            self._socket.setblocking(False)
            logger.info("Duplex process ready: frontend PID=%d engine PID=%d", os.getpid(), self._process.pid)
        except BaseException:
            child.close()
            self.shutdown()
            raise

    def get_frontend_vllm_config(self) -> None:
        """The worker owns stage configurations and generation processors."""
        return None

    def get_frontend_diffusion_od_config(self) -> None:
        return None

    def _read_startup(self) -> Any:
        """Read the blocking startup reply, preserving trailing data for async reads."""
        while True:
            for message in self._unpacker:
                return message
            chunk = self._socket.recv(_READ_BYTES)
            if not chunk:
                raise RuntimeError("Duplex engine process exited during startup")
            self._unpacker.feed(chunk)

    def start(self) -> None:
        """Lazily attach IPC tasks to the caller's running event loop."""
        with self._lifecycle_lock:
            if self._closed:
                raise EngineDeadError("Duplex engine is shutting down")
            if self._start_task is None:
                self._loop = asyncio.get_running_loop()
                self._start_task = asyncio.create_task(self._connect())

    async def _connect(self) -> None:
        # open_connection transfers fd ownership to the loop. Keep our own
        # descriptor for SHUT_RDWR, even if uvloop detaches the transport fd.
        with self._lifecycle_lock:
            if self._closed:
                return
            transport_socket = self._socket.dup()
        reader, writer = await asyncio.open_connection(sock=transport_socket)
        if self._closed:
            writer.close()
            return
        self._channel = _MessageSocket(reader, writer, self._unpacker)
        self._tasks = [asyncio.create_task(self._channel.write()), asyncio.create_task(self._read())]
        for task in self._tasks:
            task.add_done_callback(self._transport_done)

    def _transport_done(self, task: asyncio.Task[None]) -> None:
        """Fan out transport failure and cancel the other IPC task."""
        exc = None if task.cancelled() else task.exception()
        with self._lifecycle_lock:
            if self._closed:
                return
            with suppress(OSError):
                self._socket.shutdown(socket.SHUT_RDWR)
        self._fail(str(exc or "IPC connection closed"))
        for other in self._tasks:
            if other is not task:
                other.cancel()

    def _fail(self, detail: str) -> None:
        """Fail pending controls and close local buffers, waking their consumers."""
        self._failure = detail
        if self._channel is not None:
            with suppress(RuntimeError):
                self._channel.close(detail)
        for future in self._pending.values():
            if not future.done():
                future.set_exception(DuplexSessionError(detail, code="engine_dead"))
        for buffer in self._buffers.values():
            buffer.close()
        self._buffers.clear()
        self._awaiting_first_command.clear()
        slots = getattr(self, "_ref_audio_intern_slots", None)
        if slots is not None:
            slots.clear()
            self._ref_audio_intern_ring = [None] * _REF_AUDIO_INTERN_SLOTS
            self._ref_audio_intern_next = 0
        self._invalidated.clear()

    def _forget_session(self, session_id: str) -> None:
        self._buffers.pop(session_id, None)
        self._awaiting_first_command.pop(session_id, None)
        self._invalidated.pop(session_id, None)

    def _prepare_open_ref_audio(self, message: tuple[Any, ...]) -> tuple[tuple[Any, ...], tuple[int, str] | None]:
        """Deduplicate immutable inline ``data:`` ``ref_audio`` URIs across FIFO open RPCs."""
        if len(message) != 4 or message[1] != "open_session_async":
            return message, None
        request_id, operation, args, kwargs = message
        if _REF_AUDIO_STORE_KEY in kwargs or _REF_AUDIO_LOAD_KEY in kwargs:
            raise ValueError("Interned ref_audio keys are reserved for duplex IPC")
        if not isinstance(args, tuple) or len(args) < 2 or not isinstance(args[1], DuplexSessionConfig):
            return message, None
        config = args[1]
        uri = config.ref_audio
        if not _internable_ref_audio(uri):
            return message, None
        slots = getattr(self, "_ref_audio_intern_slots", None)
        if slots is None:
            slots = {}
            self._ref_audio_intern_slots = slots
            self._ref_audio_intern_ring = [None] * _REF_AUDIO_INTERN_SLOTS
            self._ref_audio_intern_next = 0
        slot = slots.get(uri)
        if slot is not None:
            compact_args = (args[0], replace(config, ref_audio=None), *args[2:])
            return (request_id, operation, compact_args, {**kwargs, _REF_AUDIO_LOAD_KEY: slot}), None
        slot = self._ref_audio_intern_next
        return (request_id, operation, args, {**kwargs, _REF_AUDIO_STORE_KEY: slot}), (slot, uri)

    def _commit_interned_ref_audio(self, slot: int, uri: str) -> None:
        evicted = self._ref_audio_intern_ring[slot]
        if evicted is not None:
            self._ref_audio_intern_slots.pop(evicted, None)
        self._ref_audio_intern_ring[slot] = uri
        self._ref_audio_intern_slots[uri] = slot
        self._ref_audio_intern_next = (slot + 1) % _REF_AUDIO_INTERN_SLOTS

    async def _send(self, message: tuple[Any, ...], *, priority: bool = False) -> None:
        """Order admission through startup and capacity waits, never holding the lock for a reply."""
        if self._closed or self._failure:
            raise DuplexSessionError(self._failure or "engine closed", code="engine_dead")
        operation = message[1]
        is_priority = priority or operation in _PRIORITY_OPERATIONS
        is_barrier = operation in ("close_session_async", "shutdown")
        entry = None if operation == "open_session_async" else _MessageSocket.entry(message)
        if self._channel is None:
            self.start()
        try:
            # Lock.locked() is false during handoff to an older waiter. Always
            # acquire to preserve FIFO, even when put_nowait would succeed.
            async with asyncio.timeout(30), self._send_lock:  # type: ignore[attr-defined]
                if self._channel is None:
                    assert self._start_task is not None
                    await asyncio.shield(self._start_task)
                if self._closed:
                    raise DuplexSessionError("engine closed", code="engine_dead")
                assert self._channel is not None
                pending_store = None
                if entry is None:
                    wire_message, pending_store = self._prepare_open_ref_audio(message)
                    entry = _MessageSocket.entry(wire_message)
                await self._channel.send_entry(entry, priority=is_priority, barrier=is_barrier)
                if pending_store is not None:
                    self._commit_interned_ref_audio(*pending_store)
        except TimeoutError as exc:
            raise DuplexSessionError("Duplex IPC queue is full", code="engine_backpressure", retryable=True) from exc

    async def _rpc(self, operation: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """Correlate a control reply with a bounded wait and retire its future.

        A timeout or caller cancellation does not cancel work in the child;
        late replies are ignored after the pending entry is removed.
        """
        request_id = next(self._ids)
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            await self._send((request_id, operation, args, kwargs))
            try:
                async with asyncio.timeout(kwargs.get("timeout", 10)):  # type: ignore[attr-defined]
                    return await future
            except TimeoutError as exc:
                raise DuplexSessionError(f"{operation} IPC timeout", code="timeout", retryable=True) from exc
        finally:
            self._pending.pop(request_id, None)
            if not future.done():
                future.cancel()
            elif not future.cancelled():
                future.exception()

    async def open_session_async(
        self,
        session_id: str,
        config: DuplexSessionConfig,
        *,
        output_buffer: DuplexOutputBuffer,
        timeout: float | None = 60,
    ) -> DuplexControlResultMessage:
        """Register local output delivery before asking the worker to open a session."""
        if session_id in self._buffers:
            raise DuplexSessionError("Duplex session already exists", code="session_exists", session_id=session_id)
        self._buffers[session_id] = output_buffer
        self._awaiting_first_command[session_id] = False
        admitted = False
        try:
            result = await self._rpc("open_session_async", (session_id, config), {"timeout": timeout})
            if self._closed or self._failure is not None:
                raise DuplexSessionError(self._failure or "engine closed", code="engine_dead", session_id=session_id)
            admitted = result.ok
            return result
        finally:
            if self._buffers.get(session_id) is output_buffer:
                if not admitted:
                    self._forget_session(session_id)
                    output_buffer.close()
                elif session_id in self._awaiting_first_command:
                    self._awaiting_first_command[session_id] = True

    async def close_session_async(
        self, session_id: str, *, reason: str = "client_close", timeout: float | None = 10
    ) -> DuplexControlResultMessage:
        self._awaiting_first_command.pop(session_id, None)
        return await self._rpc("close_session_async", (session_id,), {"reason": reason, "timeout": timeout})

    async def resume_session_async(
        self,
        session_id: str,
        *,
        expected_lease_generation: int,
        control_id: str | None = None,
        timeout: float | None = 10,
    ) -> DuplexControlResultMessage:
        self._awaiting_first_command.pop(session_id, None)
        return await self._rpc(
            "resume_session_async",
            (session_id,),
            {"expected_lease_generation": expected_lease_generation, "control_id": control_id, "timeout": timeout},
        )

    async def touch_session_async(
        self,
        session_id: str,
        *,
        activity: str,
        expected_lease_generation: int | None = None,
        timeout: float | None = 10,
    ) -> DuplexControlResultMessage:
        self._awaiting_first_command.pop(session_id, None)
        return await self._rpc(
            "touch_session_async",
            (session_id,),
            {"activity": activity, "expected_lease_generation": expected_lease_generation, "timeout": timeout},
        )

    async def submit_command_async(self, session_id: str, command: commands.DuplexCommand) -> None:
        """Queue a command; worker-side rejection arrives as a session error event."""
        first_append = self._awaiting_first_command.pop(session_id, False) and isinstance(command, commands.AppendAudio)
        await self._send(
            (None, "submit_command_async", (session_id, type(command).__name__, command), {}),
            priority=first_append,
        )

    async def check_health_async(self) -> None:
        """Check native runtime health over IPC, beyond child-process liveness."""
        if not self.is_alive():
            raise EngineDeadError(self._failure or "Duplex engine process is not alive")
        try:
            await self._rpc("check_health", (), {})
        except DuplexSessionError as exc:
            raise EngineDeadError(str(exc)) from exc

    def is_alive(self) -> bool:
        with self._lifecycle_lock:
            return not self._closed and self._failure is None and self._process.is_alive()

    async def get_outputs_async(self, timeout: float = 0.1) -> list[DuplexSessionEventMessage]:
        """Poll lifecycle events for the frontend pump; session data uses local buffers."""
        self.start()
        assert self._start_task is not None
        await asyncio.shield(self._start_task)
        if not self.is_alive():
            raise EngineDeadError(self._failure or "Duplex engine process exited")
        try:
            first = await asyncio.wait_for(self._outputs.get(), timeout)
        except (TimeoutError, asyncio.TimeoutError):
            return []
        batch = [first]
        while len(batch) < 256:
            try:
                batch.append(self._outputs.get_nowait())
            except asyncio.QueueEmpty:
                break
        return batch

    async def _read(self) -> None:
        """Resolve RPCs and apply invalidations and events in wire order.

        Stale audio is discarded before local delivery. Session closure goes
        through the frontend output pump; other events enter session buffers.
        """
        assert self._channel is not None
        while True:
            message = await self._channel.receive()
            kind, *body = message
            if kind == "result":
                request_id, ok, value = body
                future = self._pending.get(request_id)
                if future is not None and not future.done():
                    if not ok:
                        future.set_exception(DuplexSessionError(value.pop("message"), **value))
                    else:
                        if value is not None:
                            value = msgspec.convert(value, type=DuplexControlResultMessage)
                        future.set_result(value)
            elif kind == "invalidate":
                session_id, response_id, epoch = body
                if (buffer := self._buffers.get(session_id)) is not None:
                    epochs = self._invalidated.setdefault(session_id, {})
                    epochs[response_id] = max(epoch, epochs.get(response_id, -1))
                    buffer.invalidate(response_id, epoch)
            elif kind == "event":
                session_id, name, data = body
                event: events.DuplexEvent = msgspec.convert(data, type=_EVENT_TYPES[name])
                buffer = self._buffers.get(session_id)
                if isinstance(event, AudioDelta) and event.epoch is not None and event.response_id is not None:
                    if event.epoch <= self._invalidated.get(session_id, {}).get(event.response_id, -1):
                        continue
                if isinstance(event, SessionClosed):
                    self._forget_session(session_id)
                    if buffer is not None:
                        self._outputs.put_nowait(DuplexSessionEventMessage(session_id=session_id, event=event))
                elif buffer is not None:
                    try:
                        buffer.put(event)
                    except DuplexOutputOverflowError:
                        self._overflow_session(session_id, buffer)
                    if isinstance(event, ResponseDone) and event.response_id is not None:
                        self._invalidated.get(session_id, {}).pop(event.response_id, None)
            else:
                raise RuntimeError(f"Unknown duplex IPC message: {kind}")

    def _overflow_session(self, session_id: str, buffer: DuplexOutputBuffer) -> None:
        """Close the overflowing frontend session and asynchronously release it in the worker."""
        self._forget_session(session_id)
        with suppress(DuplexOutputOverflowError):
            buffer.put(error_event("server_error", "Frontend pending output limit exceeded"))
        self._outputs.put_nowait(
            DuplexSessionEventMessage(
                session_id=session_id, event=SessionClosed(session_id=session_id, reason="frontend_output_overflow")
            )
        )

        async def release() -> None:
            try:
                await self.close_session_async(session_id, reason="frontend_output_overflow")
            except DuplexSessionError:
                logger.exception("Failed to release overflowed duplex session %s", session_id)

        task = asyncio.create_task(release())
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)

    async def aclose(self) -> None:
        """Request graceful worker cleanup for up to 30 seconds, then ensure termination."""
        if self._closed:
            if self._join_thread is not None:
                await asyncio.to_thread(self._join_thread.join)
            return

        async def graceful() -> None:
            if self._cleanup_tasks:
                await asyncio.gather(*self._cleanup_tasks, return_exceptions=True)
            await self._send((None, "shutdown", (), {}))
            # The worker closes the socket before shutting down the native
            # runtime. EOF alone doesn't mean its stages have exited.
            while True:
                with self._lifecycle_lock:
                    if self._closed or not self._process.is_alive():
                        return
                await asyncio.sleep(0.02)

        try:
            await asyncio.wait_for(graceful(), 30)
        except DuplexSessionError:
            # IPC failure can precede teardown. Give EOF the normal grace period.
            pass
        except TimeoutError:
            self._graceful_shutdown_attempted = True
        else:
            self._graceful_shutdown_attempted = True
        finally:
            await asyncio.to_thread(self.shutdown, 0)

    def _cancel_frontend_tasks(self) -> None:
        self._fail("shutdown")
        for task in self._tasks:
            task.cancel()
        if self._start_task is not None:
            self._start_task.cancel()
        for task in self._cleanup_tasks:
            task.cancel()

    def shutdown(self, timeout: float | None = None) -> None:
        """Idempotently close IPC and join the child, escalating to process-group signals."""
        # Claim sole ownership of join/poll/signalling. Do not hold the lock
        # while waiting for the child or scheduling work on the frontend loop.
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            loop = self._loop
            with suppress(OSError):
                self._socket.shutdown(socket.SHUT_RDWR)
            self._socket.close()
        caller = None
        with suppress(RuntimeError):
            caller = asyncio.get_running_loop()
        if loop is None:
            # No IPC task has started. A racing first RPC may already have
            # registered a loop-owned future, which its own finally retires.
            self._failure = "shutdown"
        elif caller is loop:
            self._cancel_frontend_tasks()
        elif not loop.is_closed():
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(self._cancel_frontend_tasks)
        if self._process.pid is None:
            return
        if caller is not None:
            # Reap an already exiting child inline, but never shorten the grace
            # period for runtime.shutdown() just because the caller owns a loop.
            self._process.join(timeout=0.05)
            if self._process.is_alive():
                self._join_thread = threading.Thread(target=self._join_worker, args=(timeout,), daemon=False)
                self._join_thread.start()
                return
        self._join_worker(timeout)

    def _join_worker(self, timeout: float | None) -> None:
        # The HTTP launcher passes timeout=0 on SIGTERM before aclose(). EOF
        # must still allow GPU stage workers and private CUDA MPS to stop.
        if self._graceful_shutdown_attempted:
            grace_timeout = 0.0 if timeout is None else max(0.0, float(timeout))
        elif timeout is None or timeout <= 0:
            grace_timeout = 20.0
        else:
            grace_timeout = float(timeout)
        self._process.join(timeout=grace_timeout)
        if self._signal_worker(signal.SIGTERM):
            self._process.join(timeout=10)
            if self._signal_worker(signal.SIGKILL):
                self._process.join(timeout=5)
        from prometheus_client import multiprocess

        multiprocess.mark_process_dead(self._process.pid)

    def _signal_worker(self, sig: signal.Signals) -> bool:
        """Only signal the private session of a live, unreaped worker."""
        if not self._process.is_alive():
            return False
        pid = self._process.pid
        assert pid is not None
        try:
            # During spawn/import the child may not have called setsid yet.
            private_group = os.getsid(pid) == pid and os.getpgid(pid) == pid
            # multiprocessing's global cleanup can reap children independently
            # of this client. Verify parentage without consuming the exit status.
            if hasattr(os, "waitid"):
                try:
                    status = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                except ChildProcessError:
                    return False
                if status is not None:
                    self._process.join(timeout=0)
                    return False
            if private_group:
                os.killpg(pid, sig)
            elif sig == signal.SIGTERM:
                self._process.terminate()
            else:
                self._process.kill()
        except ProcessLookupError:
            pass
        return True
