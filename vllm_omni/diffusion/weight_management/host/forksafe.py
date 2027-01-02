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
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Protocol


class _Closeable(Protocol):
    """A native owner whose close invalidates its own descriptor."""

    def close(self) -> None:
        """Invalidate the native handle without waiting for another thread."""
        ...


_lock = threading.RLock()
_installed = False
_resources: dict[int, _Closeable] = {}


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

    def close(self) -> None:
        """Release this token through the same atomic close boundary as sockets."""
        close_resource(self)


def _after_child() -> None:
    """Close native owners only, avoiding locks and joins owned by vanished threads."""
    try:
        for resource in tuple(_resources.values()):
            try:
                if isinstance(resource, _OwnedFD):
                    resource._close_native()
                else:
                    resource.close()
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
    """Exclude fork only while installing resources or applying DONTFORK advice."""
    install()
    with _lock:
        yield


def create_fd(factory: Callable[[], int]) -> int:
    """Create and register a close-on-exec descriptor before a fork can observe it."""
    with creation():
        fd = factory()
        try:
            os.set_inheritable(fd, False)
            return _OwnedFD(fd)
        except BaseException:
            os.close(fd)
            raise


def duplicate_fd(fd: int) -> int:
    """Duplicate a borrowed descriptor into a distinct registered owner."""
    return create_fd(lambda: os.dup(fd))


def create_socket() -> socket.socket:
    """Create the HWM's close-on-exec UNIX seqpacket socket atomically."""
    with creation():
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_CLOEXEC)
        _resources[id(connection)] = connection
        return connection


def socket_pair() -> tuple[socket.socket, socket.socket]:
    """Register both wakeup descriptors before either can be inherited."""
    with creation():
        left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_CLOEXEC)
        _resources[id(left)] = left
        _resources[id(right)] = right
        return left, right


def create_selector() -> selectors.BaseSelector:
    """Track the selector's native descriptor as well as its Python owner."""
    with creation():
        selector = selectors.DefaultSelector()
        _resources[id(selector)] = selector
        return selector


def accept_socket(listener: socket.socket) -> socket.socket:
    """Accept from a nonblocking listener and register its actual native owner."""
    if listener.gettimeout() != 0:
        raise ValueError("host accepts require a nonblocking listener")
    with creation():
        connection, _ = listener.accept()
        _resources[id(connection)] = connection
        return connection


def close_resource(resource: _Closeable) -> None:
    """Unregister and invalidate a native owner atomically with respect to fork."""
    with _lock:
        _resources.pop(id(resource), None)
        if isinstance(resource, _OwnedFD):
            resource._close_native()
        else:
            resource.close()


def close_fd(fd: int) -> None:
    """Close owned tokens safely while preserving support for borrowed test inputs."""
    if isinstance(fd, _OwnedFD):
        close_resource(fd)
    else:
        with _lock:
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
