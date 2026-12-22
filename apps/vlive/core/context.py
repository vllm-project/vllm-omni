# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded context. Never restore calls, device permissions, audio or pixels."""


class TaskContext:
    LIMIT = 12

    def __init__(self, restored: list) -> None:
        self.rows: dict[int, dict] = {}
        if isinstance(restored, list):
            for i, item in enumerate(restored[-self.LIMIT :]):
                if isinstance(item, dict) and item.get("kind") != "noise" and isinstance(item.get("text"), str):
                    self.record(
                        i - self.LIMIT,
                        **{k: item[k] for k in ("text", "app", "tool", "state") if isinstance(item.get(k), str)},
                    )

    def record(self, packet: int, **values: str) -> None:
        row = self.rows.setdefault(packet, {})
        for key, value in values.items():
            row[key] = value[: 160 if key == "text" else 48]
        if len(self.rows) > self.LIMIT:
            del self.rows[min(self.rows)]

    async def remember(self, packet: int, frame: str, jpeg: str, evidence: str) -> None:
        """The text-only store does not retain images."""

    def prior(self, packet: int) -> list:
        return self.recent(packet, sorted(self.rows.items()))

    @staticmethod
    def recent(packet: int, rows) -> list:
        return [
            {k: v for k, v in row.items() if k != "content"}
            for key, row in rows
            if key < packet and row.get("text") and row.get("kind") != "noise"
        ][-6:]

    def input_kind(self, packet: int) -> str | None:
        return self.rows.get(packet, {}).get("kind")

    def current_text(self, packet: int) -> str:
        return self.rows.get(packet, {}).get("text", "")
