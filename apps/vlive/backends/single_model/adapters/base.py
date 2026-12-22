# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bind a configured model to the uniform interface used by a session."""

import importlib
from collections.abc import Awaitable
from copy import deepcopy
from dataclasses import replace
from typing import TypeVar

from apps.vlive.core.desktop.accessibility import PAGE_SIZE, inspect_tool
from apps.vlive.core.desktop.actions import decode
from apps.vlive.core.desktop.contract import edit_mode
from apps.vlive.core.desktop.evidence import ActionEvidence, Effect

from ..tasks.plan import Plan
from ..tasks.state import Review, TaskState
from .protocol import Decision, ModelAdapter, ModelInput, Transcript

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


def edit_tool(tool: dict) -> dict:
    fn = tool["function"]
    if fn["name"] != "type_text":
        return tool
    schema = dict(
        type="object",
        additionalProperties=False,
        required=["text", "mode"],
        properties=dict(
            text=dict(type="string", minLength=1),
            mode=dict(type="string", enum=["insert", "replace_selection", "replace_field"]),
        ),
    )
    return dict(
        tool,
        function=dict(
            fn,
            parameters=schema,
            description=(
                "Declare the intended edit. Insert at a caret, replace the selected part, "
                "or replace a fully selected field."
            ),
        ),
    )


class SessionModel:
    """Adapt optional extensions and legacy results once, outside the agent loop."""

    def __init__(self, adapter: ModelAdapter):
        self._adapter = adapter

    async def transcribe(self, pcm: bytes, classify: bool, previous: str, *, has_task: bool = False) -> Transcript:
        initial = getattr(self._adapter, "transcribe_initial", None)
        if initial and classify and not previous and not has_task:
            return await _result(initial(pcm), Transcript)
        contextual = getattr(self._adapter, "transcribe_context", None)
        if previous and contextual:
            return await _result(contextual(pcm, classify, previous), Transcript)
        return await _result(self._adapter.transcribe(pcm, classify), Transcript)

    async def plan(self, task: TaskState) -> Plan:
        planner = getattr(self._adapter, "plan", None)
        if not planner:
            raise ModelError("No task planner")
        return await _result(planner(task), Plan)

    async def classify_segments(self, text: str) -> Transcript:
        classify = getattr(self._adapter, "classify_segments", None)
        if not classify:
            raise ModelError("No whole-turn classifier")
        return await _result(classify(text), Transcript)

    async def decide(self, request: ModelInput) -> Decision:
        if edit_mode(request.environment):
            request = replace(request, tools=[edit_tool(tool) for tool in request.tools])
        snapshot = deepcopy(request)
        ui = snapshot.environment
        names = {tool["function"]["name"] for tool in snapshot.tools}
        if ui and "click" in names:
            snapshot.tools.extend(tool for tool in ui.tools() if tool["function"]["name"] not in names)
        # Resolve read-only paging against the same model input, never as a device effect.
        paging = ui and len(ui.controls) > PAGE_SIZE and "activate_element" in names and "inspect_ui" not in names
        if paging:
            snapshot.tools.append(dict(type="function", function=inspect_tool()))
        decision = await _result(self._adapter.decide(snapshot), Decision)
        if paging and decision.call and decision.call.get("function", {}).get("name") == "inspect_ui":
            try:
                page = decode("inspect_ui", decision.call["function"]["arguments"]).value
            except (KeyError, TypeError, ValueError) as exc:
                raise ModelError("Invalid observation page") from exc
            selected = replace(request.environment, page=page)
            followup = deepcopy(replace(request, environment=selected))
            if "click" in names:
                followup.tools.extend(tool for tool in selected.tools() if tool["function"]["name"] not in names)
            decision = await _result(self._adapter.decide(followup), Decision)
        return deepcopy(decision) if decision.call is not None else decision

    async def review(self, request: ModelInput, action: ActionEvidence, effect: Effect) -> Review:
        snapshot = deepcopy(replace(request, tools=[]))
        result = await _result(self._adapter.review(snapshot, action, effect), Review)
        task = request.task
        if result.state != "matched" or not task or not (task.plan_required or task.plan):
            return result
        audit = getattr(self._adapter, "audit_plan", None)
        if not audit or not task.plan or task.needs_revision:
            return Review("unconfirmed", "Missing the current task requirements or independent review.")
        # Do not give the verifier the actor's claims, tool history or previous verdicts.
        clean = TaskState(
            task.origin, task.packet, task.goal, revision=task.revision, amendments=task.amendments, plan=task.plan
        )
        evidence = ModelInput(b"", request.jpeg, deepcopy(request.environment), [], (), [], task=clean)
        return await _result(audit(evidence), Review)

    async def check_visible(self, request: ModelInput) -> Review:
        inspect = getattr(self._adapter, "check_visible", None)
        if not inspect:
            return Review("unconfirmed", "")
        return await _result(inspect(deepcopy(replace(request, tools=[]))), Review)
