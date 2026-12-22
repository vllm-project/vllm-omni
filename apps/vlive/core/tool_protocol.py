# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lossless checks at the boundary of the desktop tool runner."""

import json
from dataclasses import dataclass
from enum import Enum
from typing import NoReturn


@dataclass(frozen=True)
class AwaitReceipt:
    call_id: str
    name: str
    evidence: str
    point: tuple[int, int] | None


@dataclass(frozen=True)
class AwaitFrame:
    after: int


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def _invalid_number(value: str) -> NoReturn:
    raise ValueError("non-finite number")


def parse_object(raw: str) -> dict:
    if not isinstance(raw, str) or len(raw.encode()) > 65536:
        raise ValueError("bad payload")
    obj = json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid_number)
    if not isinstance(obj, dict):
        raise ValueError("expected an object")
    return obj


def check_call(call: dict, tools: dict[str, dict]) -> AwaitReceipt:
    """Check the original string before the runner normalizes it with json.loads."""
    cid, fn = call["id"], call["function"]
    name = fn["name"]
    if not isinstance(cid, str) or not cid or name not in tools or call.get("type", "function") != "function":
        raise ValueError("invalid call")
    args = parse_object(fn["arguments"])

    schema = tools[name].get("parameters")
    if schema is not None:
        fields = schema["properties"]
        if args.keys() != fields.keys():
            raise ValueError("argument names differ from declaration")
        for key, spec in fields.items():
            expected = {"integer": int, "string": str}[spec["type"]]
            if type(args[key]) is not expected:
                raise ValueError("argument type differs from declaration")
            value = args[key]
            if key == "direction" and isinstance(value, str):
                value = value.lower()
            if "enum" in spec and value not in spec["enum"]:
                raise ValueError("invalid choice")
            if expected is int and not spec.get("minimum", value) <= value <= spec.get("maximum", value):
                raise ValueError("integer outside declared range")
            if expected is str and len(value) < spec.get("minLength", 0):
                raise ValueError("string shorter than declared minimum")
    if name == "scroll" and args.get("lines") == 0:
        raise ValueError("scroll requires a nonzero distance")
    point = None
    if name in ("click", "double_click", "right_click", "middle_click", "triple_click"):
        point = args["x"], args["y"]
        if not all(type(v) is int and 0 <= v <= 1000 for v in point):
            raise ValueError("invalid pointer target")
    evidence = {"open_app": "app_frontmost", "switch_desktop": "space_changed"}.get(name, "posted")

    if name == "key" and isinstance(args.get("key"), str):
        *modifiers, key = (v.strip().upper() for v in args["key"].split("+"))
        if modifiers and set(modifiers) <= {"CTRL", "CONTROL", "⌃"} and key in ("LEFT", "RIGHT"):
            evidence = "space_changed"
    return AwaitReceipt(cid, name, evidence, point)


class Dispatch(str, Enum):
    NOT_STARTED = "not_started"
    POSTED = "posted"
    OBSERVED = "observed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Receipt:
    phase: Dispatch
    evidence: str | None
    detail: str
    failure: str | None = None

    @property
    def can_replan(self) -> bool:
        return self.phase is Dispatch.NOT_STARTED and self.failure in ("unavailable", "invalid_target", "unsupported")

    @property
    def accepted(self) -> bool:
        return self.phase in (Dispatch.POSTED, Dispatch.OBSERVED)


def decode_receipt(raw: str, pending: AwaitReceipt) -> Receipt:
    result = parse_object(raw)
    status, evidence = result.get("status"), result.get("evidence")
    detail = result.get("content", "")
    if (
        status not in ("ok", "error")
        or result.get("type", "tool_result") != "tool_result"
        or not isinstance(detail, str)
    ):
        raise ValueError("invalid receipt")
    if "evidence" in result and evidence != (pending.evidence if status == "ok" else "failed"):
        raise ValueError("receipt does not match call")
    if status == "ok":
        phase = Dispatch.OBSERVED if evidence and evidence != "posted" else Dispatch.POSTED
        if result.get("phase", phase.value) != phase.value or "failure" in result or "side_effects" in result:
            raise ValueError("inconsistent success")
        return Receipt(phase, evidence, detail)

    if result == dict(status="error", evidence="failed", content="app_missing") or result == dict(
        type="tool_result", status="error", evidence="failed", content="app_missing"
    ):
        if pending.name == "open_app":
            return Receipt(Dispatch.NOT_STARTED, evidence, detail, "unavailable")
    phase = Dispatch(result.get("phase", "unknown"))
    failure = result.get("failure", "unknown")
    if not isinstance(failure, str) or phase not in (Dispatch.NOT_STARTED, Dispatch.UNKNOWN):
        raise ValueError("invalid failure")
    if phase is Dispatch.NOT_STARTED and (result.get("side_effects") != "none" or evidence != "failed"):
        raise ValueError("ambiguous side effects")
    return Receipt(phase, evidence, detail, failure)


def receipt_ok(raw: str, pending: AwaitReceipt) -> bool:
    return decode_receipt(raw, pending).accepted
