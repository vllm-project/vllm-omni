# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared fast JSON helpers for the duplex data plane (orjson with stdlib fallback)."""

from __future__ import annotations

import json
from typing import Any

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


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
