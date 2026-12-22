# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Private single-model traces. Never copy HTTP headers or the session handshake."""

import asyncio
import json
import logging
import os
import stat
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from apps.vlive.core.desktop.accessibility import OPERATIONS
from apps.vlive.core.desktop.actions import TOOLS

_scope: ContextVar[dict] = ContextVar("vlive_model_scope", default={})
logger = logging.getLogger(__name__)


@contextmanager
def model_scope(stage, packet, frame=None, **metadata):
    context = dict(stage=stage, voice_packet=packet, frame_id=frame, span=uuid.uuid4().hex, **metadata)
    token = _scope.set(context)
    try:
        yield context["span"]
    finally:
        _scope.reset(token)


def private_root(value):
    root = Path(value).expanduser()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("vLive trace directory must be private and owned by the gateway user")
    return root


def trace_mode():
    mode = os.getenv("VLIVE_TRACE_MODE", "metrics")
    if mode not in ("metrics", "full"):
        raise ValueError("VLIVE_TRACE_MODE must be metrics or full")
    return mode


def metrics(row):
    # Drop unrecognized fields, including nested payloads, before queueing.
    safe = {key: row[key] for key in ("session_id", "event", "seq", "time_ns")}
    for key in ("generation", "voice_packet", "packet", "status", "epoch"):
        if type(row.get(key)) is int:
            safe[key] = row[key]
    frame = row.get("frame_id")
    if (
        isinstance(frame, str)
        and len(frame) <= 20
        and frame.startswith("v")
        and frame.isascii()
        and frame[1:].isdigit()
    ):
        safe["frame_id"] = frame
    if row["event"] == "model_request":
        for key in ("audio_parts", "image_parts"):
            if type(row.get(key)) is int:
                safe[key] = row[key]
    if row["event"] in ("decision", "tool_proposed"):
        item = row.get("item") or row.get("call") or {}
        fn = item.get("function", item) if isinstance(item, dict) else {}
        name = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(name, str) and (name in TOOLS or name in OPERATIONS or name in ("click_control", "set_position")):
            safe["tool"] = name
    for key in ("span", "decision_span", "request_id", "response_id"):
        value = row.get(key)
        if isinstance(value, str) and len(value) == 32 and all(c in "0123456789abcdef" for c in value):
            safe[key] = value
    if row.get("stage") in ("decide", "transcribe", "review", "check_visible", "plan"):
        safe["stage"] = row["stage"]
    if type(row.get("speculative")) is bool:
        safe["speculative"] = row["speculative"]
    return safe


class Journal:
    def __init__(self, session_id, generation):
        self.writer = None
        self.session_id = session_id
        self.generation = generation
        self.sequence = 0
        self.lost = 0
        self.queue = asyncio.Queue(maxsize=64)
        value = os.getenv("VLIVE_TRACE_DIR")
        if value:
            self.mode = trace_mode()
            root = private_root(value)
            self.path = root / f"{time.time_ns()}-{uuid.UUID(session_id).hex}-{uuid.uuid4().hex}.jsonl"
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            self.writer = asyncio.create_task(self._write())
            self.record("connected")

    def record(self, event, **fields):
        if self.writer is None:
            return
        self.sequence += 1
        row = dict(
            session_id=self.session_id,
            generation=self.generation,
            seq=self.sequence,
            time_ns=time.time_ns(),
            event=event,
            **_scope.get(),
            **fields,
        )
        try:
            self.queue.put_nowait(metrics(row) if self.mode == "metrics" else row)
        except asyncio.QueueFull:
            self.lost += 1
            if self.lost == 1:
                logger.error("vLive trace queue full, missing records for session %s", self.session_id)

    def _append(self, row):
        data = memoryview((json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n").encode())
        while data:
            written = os.write(self.fd, data)
            if not written:
                raise OSError("short trace write")
            data = data[written:]

    async def _write(self):
        try:
            while (row := await self.queue.get()) is not None:
                try:
                    await asyncio.to_thread(self._append, row)
                except (OSError, TypeError, ValueError, RecursionError) as exc:
                    self.lost += 1
                    logger.error("vLive trace write failed for %s (%s)", self.session_id, type(exc).__name__)
            try:
                await asyncio.to_thread(
                    self._append,
                    dict(
                        event="trace_end",
                        session_id=self.session_id,
                        generation=self.generation,
                        seq=self.sequence + 1,
                        time_ns=time.time_ns(),
                        lost=self.lost,
                    ),
                )
            except OSError:
                logger.error("vLive trace footer unavailable for %s", self.session_id)
        finally:
            os.close(self.fd)

    async def close(self):
        if self.writer:
            await self.queue.put(None)
            await asyncio.shield(self.writer)
            self.writer = None
