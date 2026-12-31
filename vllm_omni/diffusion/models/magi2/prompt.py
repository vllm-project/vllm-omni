# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Prompt text of the released MAGI-2 model.

The diffusion worker accepts a plain prompt, a structured JSON caption
or Markdown. It renders JSON captions to Markdown before text encoding.
Any prompt rewriting happens on the client before the request is sent.

Every non-empty value is kept: an object key becomes a heading (``#`` per
level, ``*key*`` past level 6) or a ``key:value`` line, a list of plain values
one ``key:a | b`` line, and the items of any other list numbered subsections
(``key1``, ``key2``, ...). Inside an object the one-line fields come before
the sections. Strings keep their text, with line breaks and tabs escaped.
"""

from __future__ import annotations

import json
from typing import Any

MAX_HEADING_LEVEL = 6


def _drop_empty(value: Any) -> Any:
    """``value`` without null, blank strings and empty lists / objects, recursively; None if nothing is left."""
    if isinstance(value, str):
        return value if value.strip() else None
    if isinstance(value, dict):
        kept = {str(k): c for k, c in ((k, _drop_empty(c)) for k, c in value.items()) if c is not None}
        return kept or None
    if isinstance(value, list):
        kept = [c for c in map(_drop_empty, value) if c is not None]
        return kept or None
    return value


def _is_plain(value: Any) -> bool:
    return not isinstance(value, (dict, list))


def _is_one_line(value: Any) -> bool:
    return _is_plain(value) or (isinstance(value, list) and all(map(_is_plain, value)))


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return json.dumps(value, ensure_ascii=False)


def _heading(level: int, title: str) -> str:
    return f"{'#' * level} {title}" if level <= MAX_HEADING_LEVEL else f"*{title}*"


def _render(key: str | None, value: Any, level: int, lines: list[str]) -> None:
    if _is_plain(value):
        lines.append(_text(value) if key is None else f"{key}:{_text(value)}")
    elif isinstance(value, list):
        if key is not None:
            if all(map(_is_plain, value)):
                lines.append(f"{key}:" + " | ".join(map(_text, value)))
                return
            lines += [_heading(level, key), ""]
        for idx, item in enumerate(value, start=1):
            title = f"{key}{idx}" if key else f"item{idx}"
            if _is_plain(item):
                lines.append(f"{title}:{_text(item)}")
            elif isinstance(item, list):
                lines += [_heading(level + 1, title), ""]
                _render(None, item, level + 2, lines)
            else:
                lines += [_heading(level + 1, title), ""]
                _render_fields(item, level + 2, lines)
                lines.append("")
    else:
        if key is not None:
            lines += [_heading(level, key), ""]
        _render_fields(value, level + (key is not None), lines)


def _render_fields(obj: dict, level: int, lines: list[str]) -> None:
    pairs = sorted(obj.items(), key=lambda pair: not _is_one_line(pair[1]))
    for idx, (key, child) in enumerate(pairs):
        if idx and not _is_plain(child) and lines and lines[-1] != "":
            lines.append("")
        _render(key, child, level, lines)


def render_markdown(data: Any) -> str:
    """The Markdown of JSON-like ``data`` (or of a JSON string)."""

    if isinstance(data, str):
        data = json.loads(data.strip())
    data = _drop_empty(data)
    if data is None:
        return ""
    lines: list[str] = []
    if isinstance(data, dict):
        for idx, (key, child) in enumerate(data.items()):
            if idx:
                lines.append("")
            _render(key, child, 1, lines)
    else:
        _render(None, data, 1, lines)

    out: list[str] = []
    blanks = 0
    for line in lines:
        blanks = blanks + 1 if line == "" else 0
        if blanks <= 1:
            out.append(line.rstrip())
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out) + "\n"


def prepare_prompt(prompt: str) -> str:
    """``prompt`` as the text encoder reads it: a JSON caption object is rendered to Markdown, anything else is kept."""

    stripped = prompt.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return prompt
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return prompt
    if not isinstance(data, dict):
        return prompt
    return render_markdown(data) or prompt


__all__ = ["prepare_prompt", "render_markdown"]
