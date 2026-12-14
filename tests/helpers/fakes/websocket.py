# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Send-only websocket doubles for tests."""

import json


class NoopWebSocket:
    async def send(self, payload: object) -> None:
        pass


class JsonRecordingWebSocket:
    def __init__(self) -> None:
        self.messages: list[dict[str, object]] = []

    async def send(self, payload: str | bytes | bytearray) -> None:
        self.messages.append(json.loads(payload))
