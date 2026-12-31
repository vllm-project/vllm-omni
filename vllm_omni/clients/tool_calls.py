# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run an application's tools for one duplex session.

This module depends on ``DuplexClientBase``, never the reverse: an application
can read the same events and call ``send_function_call_output`` / ``cancel_function_call``
itself. The server never executes a tool; each handler here runs in its own
task, so the application keeps streaming audio while a tool works.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from uuid import uuid4

from vllm.logger import init_logger

from vllm_omni.clients.duplex import DuplexClientBase, DuplexClientError, DuplexEvent, ErrorEvent

__all__ = ["DuplexToolRunner", "ToolHandler", "function_call_session_defaults"]

logger = init_logger(__name__)

#: Takes the decoded call arguments and returns the output the model will see.
ToolHandler = Callable[[dict[str, object]], Awaitable[str]]

_RETRYABLE_CREATE_ERROR_CODES = frozenset({"response_already_active"})
_MAX_AUTO_CREATE_RETRIES = 3
_MAX_TRACKED_CREATE_IDS = 64


def function_call_session_defaults() -> dict[str, object]:
    """``extra_body`` for a session whose pending tools survive an interruption.

    Pass it in ``SessionConfig``: the policy is fixed when the session opens, so
    a runner attached later cannot set it.
    """
    return {"function_call_interrupt_policy": "keep"}


class DuplexToolRunner:
    """Execute function calls from one client's event stream.

    For client-driven continuations, failed calls stay in
    ``pending_cancellations`` until the server settles them. After reconnecting,
    the application can resend a missing cancellation with
    ``client.cancel_function_call(call_id, reason="failed")``. If the server
    state cannot be recovered, start a new session.
    """

    def __init__(self, client: DuplexClientBase, handlers: Mapping[str, ToolHandler]) -> None:
        self._client = client
        self._handlers = dict(handlers)
        #: Every running tool, including a settled one still finishing its
        #: cancellation cleanup, so ``run()`` waits for that cleanup too.
        self._tasks: dict[str, asyncio.Task[bool | None]] = {}
        #: Running calls the server ended. Anything sent for one would be refused.
        self._settled: set[str] = set()
        self.undelivered_results: dict[str, str] = {}
        self.delivery_errors: dict[str, DuplexClientError] = {}
        self.pending_continuations: set[str] = set()
        self.continuation_errors: dict[str, DuplexClientError] = {}
        self._active_responses: set[str] = set()
        self._playback: dict[str, tuple[float, float]] = {}
        self._hard_stops: set[str] = set()
        self._ready = asyncio.Event()
        self._ready.set()
        self._continuation_lock = asyncio.Lock()
        self._running_tools: set[str] = set()
        self.pending_cancellations: set[str] = set()
        self._pending_response_create_id: str | None = None
        self._sent_response_creates: dict[str, dict[str, int]] = {}
        self._in_flight_send_id: str | None = None
        self._retry_in_flight_create_id: str | None = None
        self._continuation_retry_counts: dict[str, int] = {}

    async def run(self) -> None:
        """Handle calls until the session ends; running tools are then cancelled.

        Returns only after every tool has finished, including the cancellation
        cleanup of one whose call already settled.
        """
        try:
            async for event in self._client.events():
                self.handle_event(event)
        finally:
            tasks = dict(self._tasks)
            self._tasks.clear()
            for call_id, task in tasks.items():
                # A settled tool was already cancelled; a second cancel would
                # interrupt its cleanup.
                if call_id not in self._settled:
                    task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)

    def handle_event(self, event: DuplexEvent) -> None:
        """Start a tool for a new call, or stop one whose call has ended."""
        response_id = event.response_id
        retry_call_ids: set[str] = set()
        if event.type == "response.created" and response_id:
            self._pending_response_create_id = None
            self._active_responses.add(response_id)
        elif event.type == "error":
            if isinstance(event, ErrorEvent):
                err_event_id = event.related_event_id
                err_code = event.code
            else:
                error = event.raw.get("error")
                raw_id = error.get("event_id") if isinstance(error, dict) else None
                raw_code = error.get("code") if isinstance(error, dict) else None
                err_event_id = raw_id if isinstance(raw_id, str) else None
                err_code = raw_code if isinstance(raw_code, str) else None
            if err_event_id is not None and (
                err_event_id == self._pending_response_create_id or err_event_id in self._sent_response_creates
            ):
                if err_event_id == self._pending_response_create_id:
                    self._pending_response_create_id = None
                covered = self._sent_response_creates.pop(err_event_id, {})
                restored = covered.keys() - self._settled
                if restored:
                    self.pending_continuations.update(restored)
                    if err_code in _RETRYABLE_CREATE_ERROR_CODES and all(
                        covered[cid] < _MAX_AUTO_CREATE_RETRIES for cid in restored
                    ):
                        for cid in restored:
                            self._continuation_retry_counts[cid] = covered[cid] + 1
                        if self._in_flight_send_id == err_event_id:
                            self._retry_in_flight_create_id = err_event_id
                        else:
                            retry_call_ids = restored
                    else:
                        for cid in restored:
                            self.continuation_errors[cid] = DuplexClientError(
                                f"response.create rejected ({err_code}). Explicit retry required."
                            )
        elif event.type == "response.done" and response_id:
            self._active_responses.discard(response_id)
            response = event.raw.get("response", {})
            metadata = response.get("metadata", {}) if isinstance(response, dict) else {}
            if response_id in self._hard_stops or (
                isinstance(response, dict) and response.get("status") in {"cancelled", "failed"}
            ):
                self._playback.pop(response_id, None)
            else:
                self._note_playback(response_id, metadata)
            self._hard_stops.discard(response_id)
        elif event.type == "playback.acknowledged":
            details = event.raw.get("event", {})
            item_id = details.get("item_id") if isinstance(details, dict) else None
            rid = details.get("response_id") if isinstance(details, dict) else None
            if not rid and isinstance(item_id, str) and item_id.startswith("item_"):
                rid = item_id[5:]
            # ACKs cannot recreate playback debt for a retired response.
            if isinstance(rid, str) and (rid in self._active_responses or rid in self._playback):
                self._note_playback(rid, details)
        elif event.type == "output_audio_buffer.cleared" and response_id:
            self._playback.pop(response_id, None)
        self._update_readiness()
        if event.type == "response.output_item.done":
            item = event.raw.get("item")
            if isinstance(item, dict) and item.get("type") == "function_call":
                self._start(item)
        elif event.type == "duplex.function_call.settled":
            details = event.raw.get("event")
            call_id = details.get("call_id") if isinstance(details, dict) else None
            if not isinstance(call_id, str):
                return
            self.undelivered_results.pop(call_id, None)
            self.delivery_errors.pop(call_id, None)
            self.pending_continuations.discard(call_id)
            if not self.undelivered_results:
                retry_call_ids = self.pending_continuations - self.continuation_errors.keys()
            for tracked_calls in list(self._sent_response_creates.values()):
                tracked_calls.pop(call_id, None)
            self._sent_response_creates = {k: v for k, v in self._sent_response_creates.items() if v}
            self._continuation_retry_counts.pop(call_id, None)
            self.continuation_errors.pop(call_id, None)
            self._running_tools.discard(call_id)
            self.pending_cancellations.discard(call_id)
            self._update_readiness()
            task = self._tasks.get(call_id)
            if task is not None and call_id not in self._settled:
                # The task stays in ``_tasks`` until it is done; ``_forget``
                # then removes it.
                self._settled.add(call_id)
                task.cancel()
        for cid in retry_call_ids:
            existing = self._tasks.get(cid)
            if existing is None or existing.done():
                task = asyncio.create_task(self._continue(cid))
                self._tasks[cid] = task
                task.add_done_callback(partial(self._forget, cid))

    def _start(self, item: Mapping[str, object]) -> None:
        call_id = item.get("call_id")
        if (
            not isinstance(call_id, str)
            or not call_id
            or call_id in self._tasks
            or call_id in self.pending_cancellations
            or call_id in self.undelivered_results
            or call_id in self.pending_continuations
        ):
            return
        self._running_tools.add(call_id)
        self._update_readiness()
        task = asyncio.create_task(self._run_call(call_id, item.get("name"), item.get("arguments")))
        self._tasks[call_id] = task
        task.add_done_callback(lambda done: self._forget(call_id, done))

    def _forget(self, call_id: str, task: asyncio.Task[bool | None]) -> None:
        if self._tasks.get(call_id) is not task:
            return
        self._settled.discard(call_id)
        self._running_tools.discard(call_id)
        del self._tasks[call_id]
        self._update_readiness()

    async def _run_call(self, call_id: str, name: object, arguments: object) -> None:
        try:
            handler = self._handlers.get(name) if isinstance(name, str) else None
            if handler is None:
                raise LookupError(f"no handler for tool {name!r}")
            decoded = json.loads(arguments) if isinstance(arguments, str) and arguments else {}
            if not isinstance(decoded, dict):
                raise TypeError("tool arguments must be a JSON object")
            output = await handler(decoded)
            if not isinstance(output, str):
                raise TypeError(f"tool {name!r} must return a string, got {type(output).__name__}")
        except asyncio.CancelledError:
            raise
        except Exception:
            # Report the failure, not its text: a failed call's output must not
            # reach the model.
            logger.exception("Tool call %s failed", call_id)
            if call_id not in self._settled:
                if self._requires_continuation():
                    self.pending_cancellations.add(call_id)
                await self._finish(self._client.cancel_function_call(call_id, reason="failed"))
            return
        if call_id in self._settled:
            return
        await self._deliver_result(call_id, output)

    def _note_playback(self, response_id: str, details: object) -> None:
        if self._client.session_info.get("playback_commit_policy") != "ack_only" or not isinstance(details, dict):
            return
        if details.get("truncate") is True:
            self._playback.pop(response_id, None)
            if response_id in self._active_responses:
                self._hard_stops.add(response_id)
            return
        if response_id in self._hard_stops:
            return
        playback = details.get("playback")
        if isinstance(playback, dict):
            sent, committed = self._playback.get(response_id, (0.0, 0.0))
            self._playback[response_id] = (
                max(sent, float(playback.get("sent_ms", 0))),
                max(committed, float(playback.get("committed_ms", 0))),
            )
            sent, committed = self._playback[response_id]
            if response_id not in self._active_responses and committed >= sent:
                self._playback.pop(response_id)

    async def retry_result(self, call_id: str) -> bool:
        """Resend an undelivered result after reconnecting, without rerunning its tool.

        Await this in an application task while ``run()`` consumes lifecycle events.
        Other undelivered results defer the shared continuation so callers can
        retry each result in turn. A successful write does not imply acceptance.
        """
        return await self._retry_update(
            call_id, lambda: self._deliver_result(call_id, self.undelivered_results[call_id])
        )

    async def retry_continuation(self, call_id: str) -> bool:
        """Retry a pending follow-up without rerunning its handler or resending output.

        Await this while ``run()`` consumes lifecycle events. A failed write may
        have reached the server; the application decides when recovery is safe.
        An explicit retry covers all pending results in the shared follow-up.
        """
        if call_id not in self.pending_continuations:
            raise KeyError(call_id)
        return await self._retry_update(call_id, lambda: self._continue(call_id, retry=True))

    async def _retry_update(self, call_id: str, operation: Callable[[], Awaitable[bool]]) -> bool:
        if call_id in self._tasks:
            raise RuntimeError("The tool task has not finished yet")
        succeeded = False

        async def deliver() -> None:
            nonlocal succeeded
            try:
                succeeded = await operation()
            except asyncio.CancelledError:
                if call_id not in self._settled:
                    raise

        task = asyncio.create_task(deliver())
        self._tasks[call_id] = task
        task.add_done_callback(lambda done: self._forget(call_id, done))
        await task
        return succeeded

    async def _deliver_result(self, call_id: str, output: str) -> bool:
        self.undelivered_results[call_id] = output
        try:
            await self._client.send_function_call_output(call_id, output)
        except DuplexClientError as exc:
            self.delivery_errors[call_id] = exc
            logger.warning("Tool result %s was not delivered: %s", call_id, exc)
            return False
        self.undelivered_results.pop(call_id, None)
        self.delivery_errors.pop(call_id, None)
        if call_id in self._settled:
            self._running_tools.discard(call_id)
            self._update_readiness()
            return False
        if self._requires_continuation():
            self.pending_continuations.add(call_id)
            self._running_tools.discard(call_id)
            self._update_readiness()
            if self.undelivered_results:
                return True
            return await self._continue(call_id)
        self._running_tools.discard(call_id)
        self._update_readiness()
        return True

    def _requires_continuation(self) -> bool:
        capabilities = self._client.session_info.get("capabilities")
        return (
            isinstance(capabilities, dict)
            and capabilities.get("function_call_output_continuation") == "client_response_create"
        )

    def _update_readiness(self) -> None:
        if (
            self._pending_response_create_id is not None
            or self._running_tools
            or self.undelivered_results
            or self.pending_cancellations
            or self._active_responses
            or any(sent > committed for sent, committed in self._playback.values())
        ):
            self._ready.clear()
        else:
            self._ready.set()

    async def _continue(self, call_id: str, *, retry: bool = False) -> bool:
        async with self._continuation_lock:
            while True:
                if call_id not in self.pending_continuations:
                    return True
                while not self._ready.is_set():
                    await self._ready.wait()
                if call_id in self._settled:
                    return False
                if call_id not in self.pending_continuations:
                    return True
                if self.continuation_errors and not retry:
                    if call_id not in self.continuation_errors:
                        self.continuation_errors[call_id] = DuplexClientError(
                            "A previous continuation failed. Explicit retry required."
                        )
                    return False
                covered = set(self.pending_continuations)
                if retry:
                    for cid in covered:
                        self._continuation_retry_counts.pop(cid, None)
                        self.continuation_errors.pop(cid, None)
                    retry = False
                create_event_id = f"evt_{uuid4().hex}"
                self._pending_response_create_id = create_event_id
                self._sent_response_creates[create_event_id] = {
                    cid: self._continuation_retry_counts.pop(cid, 0) for cid in covered
                }
                while len(self._sent_response_creates) > _MAX_TRACKED_CREATE_IDS:
                    self._sent_response_creates.pop(next(iter(self._sent_response_creates)))
                self._in_flight_send_id = create_event_id
                self._ready.clear()
                written = False
                try:
                    await self._client.send({"type": "response.create", "event_id": create_event_id})
                    written = True
                except asyncio.CancelledError:
                    for pending in covered & self.pending_continuations:
                        self.continuation_errors[pending] = DuplexClientError(
                            "Continuation send cancelled. Explicit retry required."
                        )
                    raise
                except DuplexClientError as exc:
                    for pending in covered & self.pending_continuations:
                        self.continuation_errors[pending] = exc
                    logger.warning("Tool continuation was not delivered: %s", exc)
                    return False
                finally:
                    self._in_flight_send_id = None
                    if not written:
                        if self._pending_response_create_id == create_event_id:
                            self._pending_response_create_id = None
                        self._sent_response_creates.pop(create_event_id, None)
                        self._update_readiness()
                if self._retry_in_flight_create_id == create_event_id:
                    self._retry_in_flight_create_id = None
                    self._update_readiness()
                    continue
                if create_event_id not in self._sent_response_creates:
                    self._update_readiness()
                    return False
                self.pending_continuations.difference_update(covered)
                for pending in covered:
                    self.continuation_errors.pop(pending, None)
                return True

    @staticmethod
    async def _finish(send: Awaitable[object]) -> bool:
        """Log failures of best-effort cancellation updates."""
        try:
            await send
        except DuplexClientError as exc:
            logger.warning("Could not send a tool-call update: %s", exc)
            return False
        return True


def main() -> None:
    """Run application-supplied async tool handlers from the command line."""
    import argparse
    from importlib import import_module
    from pathlib import Path

    from vllm_omni.clients.duplex import (
        DuplexClient,
        EventCollector,
        SessionConfig,
        acknowledge_collected_playback,
        read_pcm16_wav,
        write_pcm16_wav,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tools-json", required=True, help="JSON file containing a list of tool declarations")
    parser.add_argument("--handler", action="append", required=True, help="NAME=MODULE:ASYNC_FUNCTION; repeat per tool")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt", help="Text turn for models that support conversation.item.create")
    inputs.add_argument("--input-wav", help="Stream mono PCM16 at 16 kHz to a native-duplex model")
    inputs.add_argument("--initial-user-text", help="Seed a native-duplex session, then stream silence")
    parser.add_argument("--instructions", help="Session instructions")
    parser.add_argument("--temperature", type=float, help="Sampling temperature; omit to use the server default")
    parser.add_argument("--output-wav", help="Save generated PCM audio as a WAV file")
    parser.add_argument(
        "--ack-collected-audio",
        action="store_true",
        help="Simulate immediate playback of received audio for an offline probe; does not play sound",
    )
    parser.add_argument("--timeout", type=float, default=60, help="Seconds to consume events before closing")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    tools = json.loads(Path(args.tools_json).read_text(encoding="utf-8"))
    if not isinstance(tools, list):
        parser.error("--tools-json must contain a JSON list")
    handlers = {}
    for spec in args.handler:
        name, target = spec.split("=", 1)
        module, function = target.split(":", 1)
        handlers[name] = getattr(import_module(module), function)

    async def serve() -> None:
        native = args.input_wav is not None or args.initial_user_text is not None
        extra_body = {**function_call_session_defaults(), "realtime_tools": tools}
        if args.initial_user_text is not None:
            extra_body["duplex_initial_user_text"] = args.initial_user_text
        config = SessionConfig(
            modalities=("text", "audio") if native or args.output_wav else ("text",),
            auto_response=native,
            instructions=args.instructions,
            temperature=args.temperature,
            overlap_policy="listen_only" if native else None,
            extra_body=extra_body,
        )
        async with DuplexClient(args.url, model=args.model, config=config) as client:
            runner = DuplexToolRunner(client, handlers)
            collector = EventCollector() if args.output_wav or args.ack_collected_audio else None

            async def print_events() -> None:
                async for event in client.events():
                    if collector is not None:
                        collector.add(event.raw)
                    print(json.dumps(event.raw), flush=True)
                    if args.ack_collected_audio and event.type in (
                        "response.output_audio.delta",
                        "response.audio.delta",
                    ):
                        assert collector is not None
                        await acknowledge_collected_playback(client, collector)

            printer = asyncio.create_task(print_events())
            running = asyncio.create_task(runner.run())

            async def provide_input() -> None:
                if native:
                    if args.input_wav is not None:
                        pcm = await asyncio.to_thread(read_pcm16_wav, Path(args.input_wav))
                        await client.stream_pcm(pcm)
                    # Native models need input units to decide when to speak,
                    # including while the application awaits a tool's result.
                    while True:
                        await client.stream_pcm(bytes(32000), is_speech=False)
                else:
                    await client.send(
                        {
                            "type": "conversation.item.create",
                            "item": {
                                "type": "message",
                                "role": "user",
                                "content": [{"type": "input_text", "text": args.prompt}],
                            },
                        }
                    )
                    await client.send({"type": "response.create"})

            feeding = asyncio.create_task(provide_input())
            try:
                try:
                    await asyncio.wait_for(asyncio.gather(running, feeding), args.timeout)
                except TimeoutError:
                    pass
            finally:
                running.cancel()
                printer.cancel()
                feeding.cancel()
                await asyncio.gather(running, printer, feeding, return_exceptions=True)
                if args.output_wav and collector is not None:
                    await asyncio.to_thread(
                        write_pcm16_wav,
                        Path(args.output_wav),
                        collector.audio_bytes(),
                        sample_rate_hz=collector.output_sample_rate_hz,
                    )

    asyncio.run(serve())


if __name__ == "__main__":
    main()
