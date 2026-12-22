# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model adapter contract and the observations shared with the model."""

import hashlib
import json
from dataclasses import dataclass
from typing import Protocol

from apps.vlive.core.desktop_state import DesktopState
from apps.vlive.core.tool_protocol import Dispatch, Receipt, parse_object

from .task_state import Review, TaskState
from .verification import Action, Effect


def effect_key(fn: dict) -> bytes:
    """Use Omni's call identity but retain only a digest across interruptions."""
    arguments = fn["arguments"]
    parsed = parse_object(arguments)
    try:
        from vllm_omni.engine.duplex.session.tool_calls import tool_call_fingerprint
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "vllm"}:
            raise
        fingerprint = json.dumps([fn["name"], parsed], sort_keys=True)
    else:
        fingerprint = tool_call_fingerprint(fn["name"], arguments)
    return hashlib.sha256(fingerprint.encode("utf-8", errors="surrogatepass")).digest()


@dataclass(frozen=True)
class Step:
    call: dict
    receipt: Receipt
    output: str

    @property
    def observed(self) -> bool:
        return self.receipt.phase == Dispatch.OBSERVED

    def matches(self, fn: dict) -> bool:
        return effect_key(self.call["function"]) == effect_key(fn)


@dataclass(frozen=True)
class Transcript:
    text: str
    kind: str
    intent: str = ""


@dataclass(frozen=True)
class Decision:
    text: str = ""
    call: dict | None = None
    blocked: str = ""
    control: str = ""


@dataclass(frozen=True)
class ModelInput:
    pcm: bytes
    jpeg: str
    environment: DesktopState | None
    prior: list[dict]
    steps: tuple[Step, ...]
    tools: list[dict]
    current_text: str = ""
    validation_error: str = ""
    intent: str = ""
    task: TaskState | None = None
    waits: int = 0
    progress: Review | None = None


class ModelAdapter(Protocol):
    async def transcribe(self, pcm: bytes, classify: bool) -> Transcript: ...
    async def decide(self, request: ModelInput) -> Decision: ...
    async def review(self, request: ModelInput, action: Action, effect: Effect) -> Review | tuple[str, str]: ...
