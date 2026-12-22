# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bind a configured model to the uniform interface used by a session."""

import importlib
from collections.abc import Awaitable
from copy import deepcopy
from dataclasses import replace
from typing import TypeVar

from ..task_context import Decision, ModelAdapter, ModelInput, Transcript
from ..task_state import Review
from ..verification import Action, Effect

DEFAULT_ADAPTER = f"{__package__}.qwen:QwenAdapter"
T = TypeVar("T")


def load_adapter(spec: str):
    """The operator chooses trusted Python code at startup, never over the socket."""

    if not spec or spec == "apps.vlive.backends.single_model.qwen:QwenAdapter":
        spec = DEFAULT_ADAPTER
    module, separator, name = spec.partition(":")
    if not separator or not name.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("Expected package.module:Adapter")
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory) or not all(
        callable(getattr(factory, k, None)) for k in ("transcribe", "decide", "review")
    ):
        raise ValueError("Adapter must implement transcribe, decide and review")
    return factory


class ModelError(Exception):
    """A transport, decoding or adapter contract failure."""


async def _result(pending: Awaitable[object], expected: type[T]) -> T:
    try:
        result = await pending
    except (OSError, KeyError, IndexError, TypeError, ValueError, RecursionError) as exc:
        raise ModelError("Model request failed") from exc
    if expected is Review and isinstance(result, tuple):
        if len(result) != 2 or not all(isinstance(field, str) for field in result):
            raise ModelError("Expected a state and evidence pair")
        result = Review(*result)
    if not isinstance(result, expected):
        raise ModelError(f"Expected {expected.__name__}")
    return result


class SessionModel:
    """Adapt optional extensions and legacy results once, outside the agent loop."""

    def __init__(self, adapter: ModelAdapter):
        self._adapter = adapter

    async def transcribe(self, pcm: bytes, classify: bool, previous: str) -> Transcript:
        contextual = getattr(self._adapter, "transcribe_context", None)
        if previous and contextual:
            return await _result(contextual(pcm, classify, previous), Transcript)
        return await _result(self._adapter.transcribe(pcm, classify), Transcript)

    async def decide(self, request: ModelInput) -> Decision:
        snapshot = deepcopy(request)
        ui = snapshot.environment
        names = {tool["function"]["name"] for tool in snapshot.tools}
        if ui and "click" in names:
            snapshot.tools.extend(tool for tool in ui.tools() if tool["function"]["name"] not in names)
        decision = await _result(self._adapter.decide(snapshot), Decision)
        return deepcopy(decision) if decision.call is not None else decision

    async def review(self, request: ModelInput, action: Action, effect: Effect) -> Review:
        snapshot = deepcopy(replace(request, tools=[]))
        return await _result(self._adapter.review(snapshot, action, effect), Review)

    async def check_visible(self, request: ModelInput) -> Review:
        inspect = getattr(self._adapter, "check_visible", None)
        if not inspect:
            return Review("unconfirmed", "")
        return await _result(inspect(deepcopy(replace(request, tools=[]))), Review)
