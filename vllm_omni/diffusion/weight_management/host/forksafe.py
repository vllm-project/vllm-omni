# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Atomic host descriptor ownership across Python forks, without socket waits."""

from __future__ import annotations

import array
import os
import selectors
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

_lock = threading.RLock()
_installed = False
_resources: dict[int, _OwnedFD] = {}


class _OwnedFD(int):
    """Internal ownership token; borrowing its integer does not transfer ownership."""

    _closed: bool

    def __new__(cls, fd: int) -> _OwnedFD:
        """Wrap a just-created descriptor while the creation lock is held."""
        result = super().__new__(cls, fd)
        result._closed = False
        _resources[id(result)] = result
        return result

    def _close_native(self) -> None:
        """Invalidate before close so inherited cleanup cannot close a reused number."""
        if not self._closed:
            self._closed = True
            os.close(self)


def _after_child() -> None:
    """Close native owners only, avoiding locks and joins owned by vanished threads."""
    try:
        for resource in tuple(_resources.values()):
            try:
                resource._close_native()
            except OSError:
                pass
        _resources.clear()
    finally:
        _lock.release()


def install() -> None:
    """Register hooks once before acquiring the first HWM resource."""
    global _installed
    with _lock:
        if not _installed:
            os.register_at_fork(before=_lock.acquire, after_in_parent=_lock.release, after_in_child=_after_child)
            _installed = True


@contextmanager
def creation() -> Iterator[None]:
    """Exclude fork while receiving and registering descriptors."""
    install()
    with _lock:
        yield


def close_fd(fd: int) -> None:
    """Invalidate registered descriptors before their numbers can be reused."""
    with _lock:
        if isinstance(fd, _OwnedFD):
            _resources.pop(id(fd), None)
            fd._close_native()
        else:
            os.close(fd)


def receive_message(connection: socket.socket, size: int, max_fds: int) -> tuple[bytes, tuple[int, ...], int, bool]:
    """Receive and register SCM_RIGHTS atomically; wait for readiness outside the lock."""
    timeout = connection.gettimeout()
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        try:
            with creation():
                received = array.array("i")
                owned: list[int] = []
                connection.setblocking(False)
                try:
                    raw, ancillary, flags, _ = connection.recvmsg(
                        size,
                        socket.CMSG_SPACE(max_fds * received.itemsize),
                        socket.MSG_CMSG_CLOEXEC | socket.MSG_DONTWAIT,
                    )
                    unexpected = False
                    for level, kind, data in ancillary:
                        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                            received.frombytes(data[: len(data) - len(data) % received.itemsize])
                            unexpected |= len(data) % received.itemsize != 0
                        else:
                            unexpected = True
                    for fd in received:
                        owned.append(_OwnedFD(fd))
                    fds = tuple(owned)
                    connection.settimeout(timeout)
                except BaseException:
                    for fd in owned:
                        close_fd(fd)
                    for fd in received[len(owned) :]:
                        os.close(fd)
                    connection.settimeout(timeout)
                    raise
                return raw, fds, flags, unexpected
        except BlockingIOError:
            if timeout == 0:
                raise
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("timed out") from None
            with selectors.DefaultSelector() as selector:
                selector.register(connection, selectors.EVENT_READ)
                if not selector.select(remaining):
                    raise TimeoutError("timed out") from None
