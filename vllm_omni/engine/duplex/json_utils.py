# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared fast JSON helpers for the duplex data plane (orjson with stdlib fallback)."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, TypeVar, cast

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

_T = TypeVar("_T")


def copy_json_value(value: _T, memo: dict[int, Any] | None = None) -> _T:
    """Deep-copy JSON containers, sharing one memo with Python's fallback for other values."""
    kind = type(value)
    if value is None or kind is str or kind is int or kind is float or kind is bool or kind is bytes:
        return value
    identity = id(value)
    if memo is None:
        memo = {}
    elif identity in memo:
        return memo[identity]
    if type(value) is dict:
        result: dict[object, object] = {}
        memo[identity] = result
        for key, item in value.items():
            it = type(item)
            result[key if type(key) is str else deepcopy(key, memo)] = (
                item
                if item is None or it is str or it is int or it is float or it is bool or it is bytes
                else copy_json_value(item, memo)
            )
        return cast(_T, result)
    if type(value) is not list:
        return deepcopy(value, memo)
    items: list[object] = []
    memo[identity] = items
    append = items.append
    for item in value:
        it = type(item)
        append(
            item
            if item is None or it is str or it is int or it is float or it is bool or it is bytes
            else copy_json_value(item, memo)
        )
    return cast(_T, items)


def json_byte_len(payload: object) -> int:
    """Return the compact UTF-8 JSON byte length of ``payload``."""
    if _orjson is not None:
        try:
            return len(_orjson.dumps(payload))
        except TypeError:
            pass
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def json_dumps_text(payload: object) -> str:
    """Serialize ``payload`` to a compact UTF-8 JSON string."""
    if _orjson is not None:
        try:
            return _orjson.dumps(payload).decode("utf-8")
        except TypeError:
            pass
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def json_loads(raw: str | bytes) -> Any:
    """Parse a JSON string or bytes payload (raises ``ValueError`` on invalid JSON)."""
    if _orjson is not None:
        return _orjson.loads(raw)
    return json.loads(raw)
