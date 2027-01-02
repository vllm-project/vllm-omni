# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare private chat phrases for one turn. Only commit() releases them."""

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from time import monotonic

DRAFT_FIRST_PHRASE_TIMEOUT_S = 1.0


class _Reply:
    def __init__(self, key: str, phrases: Callable):
        self.key = key
        self.queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.error: Exception | None = None
        self.task = asyncio.create_task(self._read(phrases))

    async def _read(self, phrases):
        try:
            async with aclosing(phrases(json.loads(self.key))) as source:
                async for phrase in source:
                    if phrase.strip():
                        self.queue.put_nowait(phrase)
        except Exception as exc:
            self.error = exc
        finally:
            self.queue.put_nowait(None)

    def cancel(self):
        self.task.cancel()
        self.queue.put_nowait(None)


class Drafts:
    """Single-event-loop controller for one turn and one commit.

    Call frame() on audio frames and partial() on transcript updates. A zero
    pause after a quiet frame signals resumed speech. Set after_ms=0 to wait
    for commit. The request builder must include all effective chat settings.
    The text-only producer yields speakable phrases and raises on stream errors.
    """

    def __init__(
        self,
        make_request: Callable[[str], dict],
        phrases: Callable[[dict], AsyncGenerator[str, None]],
        after_ms: int,
        stable_ms: int,
    ):
        if after_ms < 0 or stable_ms < 0:
            raise ValueError("pause and stability thresholds must be nonnegative")
        self.make_request = make_request
        self.phrases = phrases
        self.after_ms = after_ms
        self.stable_ms = stable_ms
        self.started = self.discarded = 0
        self.reused = False
        self._text = ""
        self._changed_at = monotonic()
        self._pause_ms = 0
        self._reply: _Reply | None = None
        self._tasks: set[asyncio.Task] = set()
        self._committed = self._closed = False

    def _request_key(self, text):
        return json.dumps(self.make_request(text), sort_keys=True, allow_nan=False)

    def _start(self, key):
        reply = _Reply(key, self.phrases)
        self._tasks.add(reply.task)
        reply.task.add_done_callback(self._tasks.discard)
        self._reply = reply
        return reply

    def _discard(self):
        if self._reply is not None:
            self._reply.cancel()
            self._reply = None
            self.discarded += 1

    def partial(self, text: str):
        if self._closed or self._committed or text == self._text:
            return
        self._discard()
        self._text = text
        self._changed_at = monotonic()

    def frame(self, pause_ms: float):
        if self._closed or self._committed:
            return
        if pause_ms == 0 and self._pause_ms > 0:
            self.partial("")
        self._pause_ms = pause_ms
        if (
            self.after_ms > 0
            and pause_ms >= self.after_ms
            and self._text.strip()
            and (monotonic() - self._changed_at) * 1000 >= self.stable_ms
            and self._reply is None
            and self.started < 2
        ):
            self._start(self._request_key(self._text))
            self.started += 1

    async def commit(self, final_text: str) -> AsyncGenerator[str, None]:
        if self._committed or self._closed:
            raise RuntimeError("turn already committed or closed")
        self._committed = True
        if not final_text.strip():
            self._discard()
            return
        key = self._request_key(final_text)
        reply = self._reply
        candidate = reply is not None
        if reply is not None and reply.key != key:
            self._discard()
            candidate = False
        released = False
        while not self._closed:
            if not candidate:
                reply = self._start(key)
            while not self._closed:
                timeout = DRAFT_FIRST_PHRASE_TIMEOUT_S if candidate and not released else None
                try:
                    async with asyncio.timeout(timeout):
                        phrase = await reply.queue.get()
                except TimeoutError:
                    break
                if self._closed:
                    return
                if phrase is None or reply.error is not None:
                    break
                released = True
                self.reused = candidate
                yield phrase
            if self._closed:
                return
            if released or not candidate:
                if reply.error is not None:
                    raise reply.error
                if not released:
                    raise RuntimeError("chat completed without a speakable phrase")
                return
            self._discard()
            candidate = False

    async def close(self):
        if not self._closed:
            self._closed = True
            if self._committed:
                if self._reply is not None:
                    self._reply.cancel()
            else:
                self._discard()
        await asyncio.gather(*(asyncio.shield(task) for task in self._tasks), return_exceptions=True)
