# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Platform contract. Implementations must recheck valid() at each input event."""

from asyncio import Queue
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from typing import Protocol

from .desktop.actions import Action

Packet = tuple[int, bytes]
AudioFeed = tuple[Callable[[], Awaitable[Packet]], Queue[Packet]]


class UnavailableError(Exception):
    """Preflight failed. No input or activation has been attempted."""

    def __init__(self, reason="unavailable", *, failure="unavailable"):
        super().__init__(reason)
        self.reason = reason
        self.failure = failure


class Display(Protocol):
    async def open(self) -> None: ...
    async def close(self) -> None: ...
    async def sample(self, gateway: bool) -> tuple[int, bytes | None]: ...


class Device(Protocol):
    @staticmethod
    def screen() -> Display: ...
    @staticmethod
    def microphone() -> AbstractAsyncContextManager[AudioFeed]: ...
    @staticmethod
    def focus() -> tuple: ...
    @staticmethod
    def snapshot(target: tuple) -> dict | None: ...
    def monitor(self, takeover: Callable[[], None]) -> Callable[[], None]: ...
    async def execute(self, action: Action, target: tuple, gateway: bool, valid: Callable[[], bool]) -> str: ...


class PartialInputError(RuntimeError):
    """At least one input event was posted. Never replay the edit automatically."""


class ActivationError(Exception):
    """Launch requested but its outcome is unknown. Never retry automatically."""
