# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from collections.abc import Iterable

from fastapi import WebSocketDisconnect

from vllm_omni.engine.duplex.turn_detection import ServerTurnDetector, TurnDetectionConfig, TurnDetectionResult


class ScriptedWebSocket:
    def __init__(self, incoming: Iterable[str] = (), disconnect_event: asyncio.Event | None = None) -> None:
        self.messages: list[str] = []
        self.incoming = iter(incoming)
        self.disconnect_event = disconnect_event

    async def send_text(self, message: str) -> None:
        self.messages.append(message)

    async def accept(self) -> None:
        pass

    async def receive_text(self) -> str:
        message = next(self.incoming, None)
        if message is not None:
            return message
        if self.disconnect_event is not None:
            await self.disconnect_event.wait()
        raise WebSocketDisconnect()


class FakeTurnDetector(ServerTurnDetector):
    def __init__(
        self,
        results: list[TurnDetectionResult],
        *,
        config: TurnDetectionConfig | None = None,
    ) -> None:
        super().__init__(config or TurnDetectionConfig())
        self.results = list(results)
        self.reset_count = 0

    def process(
        self,
        base64_audio: str,
        *,
        fmt: str,
        sample_rate_hz: int | None,
        audio_end_ms: int | None = None,
    ) -> TurnDetectionResult:
        return self.results.pop(0)

    def reset(self) -> None:
        self.reset_count += 1
        super().reset()
