# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Bounded background feature encoding for MiniCPM-o duplex retrieval."""

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Condition, Thread
from typing import Literal
from weakref import ReferenceType, ref


@dataclass(eq=False)
class IndexItem:
    kind: Literal["vision", "audio"]
    payload: str | bytes | None
    size: int
    submitted: bool = False
    result: Future[object] = field(default_factory=Future)


class MediaIndexWorker:
    """Batch feature encoding across independent sessions.

    Queue references are weak so closing a session or dropping archived media
    releases queued input. The consumer may still finish its current batch.
    """

    def __init__(
        self,
        encode: Callable[[list[IndexItem]], list[object]],
        *,
        max_pending: int = 96,
        max_bytes: int = 32 * 1024 * 1024,
    ):
        self._encode = encode
        self._pending: list[tuple[ReferenceType[IndexItem], int]] = []
        self._queued_bytes = 0
        self._max_pending = max_pending
        self._max_bytes = max_bytes
        self._wake = Condition()
        self._thread = Thread(target=self._run, name="duplex-media-index", daemon=True)
        self._thread.start()

    def push(self, item: IndexItem, *, urgent: bool = False) -> bool:
        with self._wake:
            if item.result.done():
                return True
            if item.submitted:
                if urgent:
                    for pos, (entry, _) in enumerate(self._pending):
                        if entry() is item:
                            self._pending.insert(0, self._pending.pop(pos))
                            break
                return True
            if len(self._pending) >= self._max_pending or self._queued_bytes + item.size > self._max_bytes:
                return False
            item.submitted = True
            entry = (ref(item), item.size)
            if urgent:
                self._pending.insert(0, entry)
            else:
                self._pending.append(entry)
            self._queued_bytes += item.size
            self._wake.notify()
            return True

    def wait_for_slot(self, timeout: float) -> None:
        with self._wake:
            self._wake.wait(timeout)

    def _run(self) -> None:
        while True:
            with self._wake:
                self._wake.wait_for(lambda: self._pending)
                entry, size = self._pending.pop(0)
                self._queued_bytes -= size
                seed = entry()
                if seed is None:
                    continue
                group = [seed]
                i = 0
                while i < len(self._pending) and len(group) < 8:
                    entry, size = self._pending[i]
                    item = entry()
                    if item is None or item.kind == seed.kind:
                        self._pending.pop(i)
                        self._queued_bytes -= size
                        if item is not None:
                            group.append(item)
                    else:
                        i += 1
                self._wake.notify_all()
            self._execute(group)
            # The idle thread does not own the last completed media batch.
            group.clear()
            seed = item = None

    def _execute(self, group: list[IndexItem]) -> None:
        try:
            values = self._encode(group)
            if len(values) != len(group):
                raise RuntimeError("Media encoder returned an invalid batch size")
        except Exception as exc:
            if len(group) > 1:
                # A bad frame or an unsupported batch must not fail other sessions.
                for item in group:
                    self._execute([item])
            else:
                group[0].payload = None
                group[0].result.set_exception(RuntimeError(str(exc)))
            return
        for item, value in zip(group, values, strict=True):
            item.payload = None
            item.result.set_result(value)
