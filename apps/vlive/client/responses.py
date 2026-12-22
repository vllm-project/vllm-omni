# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Completed function items alone have authority. Treat model prose as inert."""

from dataclasses import dataclass

from apps.vlive.client.control import Frame
from apps.vlive.core.desktop.actions import require


@dataclass
class Draft:
    epoch: int
    frame: Frame | None
    packet: int | None
    text: str = ""
    spoke: bool = False

    def complete(self, response, decode, seen):
        calls = []
        ids = set()
        message = ""
        require(response["status"] == "completed" and response["output"])
        for item in response["output"]:
            require(item.get("status", "completed") == "completed")
            if item["type"] == "message":
                require(item["role"] == "assistant")
                for part in item["content"]:
                    require(part["type"] == "output_text")
                    message += part["text"]
            else:
                require(item["type"] == "function_call" and item["status"] == "completed")
                cid = item["call_id"]
                require(isinstance(cid, str) and cid and cid not in ids and cid not in seen)
                ids.add(cid)
                calls.append((cid, decode(item["name"], item["arguments"])))
        require(message == self.text and len(message.encode()) <= 65536)
        require(not calls or not response.get("metadata", {}).get("task_state"))
        seen.update(ids)
        return calls
