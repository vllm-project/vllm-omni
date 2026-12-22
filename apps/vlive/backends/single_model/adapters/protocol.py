# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model adapter contract and the observations shared with the model."""

from dataclasses import dataclass
from typing import Protocol

from apps.vlive.core.desktop.effects import Step
from apps.vlive.core.desktop.evidence import ActionEvidence, Effect
from apps.vlive.core.desktop.state import DesktopState

from ..tasks.state import Review, TaskState


@dataclass(frozen=True)
class Transcript:
    text: str
    kind: str
    intent: str = ""
    needs_plan: bool = False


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
    async def review(self, request: ModelInput, action: ActionEvidence, effect: Effect) -> Review | tuple[str, str]: ...
