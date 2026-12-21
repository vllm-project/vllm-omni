# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from vllm_omni.entrypoints.mage_vl.core.session import DuplexSession


@dataclass
class DuplexCapability:
    input_modalities: frozenset[str]
    output_modalities: frozenset[str]

    proactive: bool = False


@dataclass
class OutputChunk:
    modality: str
    data: Any


class DuplexAdapter(ABC):
    @abstractmethod
    def capabilities(self) -> DuplexCapability: ...

    @abstractmethod
    async def on_input(self, session: DuplexSession, modality: str, data: Any) -> None: ...

    @abstractmethod
    def respond(self, session: DuplexSession) -> AsyncIterator[OutputChunk]: ...

    def should_respond(self, session: DuplexSession) -> bool:
        return True

    async def on_barge_in(self, session: DuplexSession, *, replacement: bool = True) -> None:
        """Interrupt the in-flight response.

        ``replacement=True`` when a new response is about to start (the
        interrupting input, if any, is kept for it); ``replacement=False``
        for an explicit cancellation, where queued-but-unanswered user
        input is discarded instead of being generated later.
        """
        ...

    async def on_playback_ack(self, session: DuplexSession, cursor: int) -> None: ...

    async def on_close(self, session: DuplexSession) -> None:
        del session

    async def flush(self, session: DuplexSession) -> None:
        """Wait for deferred input processing before an explicit close."""
        del session
