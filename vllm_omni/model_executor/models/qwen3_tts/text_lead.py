# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The Qwen3-TTS text lead.

A CustomVoice request in streaming mode may set
``additional_information["text_lead"] = [k]``: its prompt places the first
``k`` text ids before codec BOS, the layout of a checkpoint trained with a
text lead. The prompt then reads text ids ``[0, k]`` (``k`` lead rows, then
the BOS row), and each later codec frame reads the next id. A lead of 0, or
no lead, keeps the stock streaming layout.

This module stays light: the speech adapter and the offline example import it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import torch

TEXT_LEAD_KEY = "text_lead"


def _first(value: object) -> object:
    # The list-wrapped ``additional_information`` convention, as the builder's ``first_value``
    # (not imported: that module is heavy and imports this one).
    if isinstance(value, list):
        return value[0] if value else None
    return value


def non_streaming_mode(info: Mapping[str, Any], task_type: str) -> bool:
    """The request's prompt mode; unset follows the official defaults (CustomVoice/VoiceDesign: on, Base: off).

    An input stream (``input_stream``) always uses the streaming layout.
    """
    if "input_stream" in info:
        return False
    value = _first(info.get("non_streaming_mode"))
    if isinstance(value, bool):
        return value
    return task_type in ("CustomVoice", "VoiceDesign")


def text_lead(info: Mapping[str, Any] | None) -> int:
    """Text ids the request places before codec BOS (0: the stock streaming layout).

    Raises ``ValueError`` for a value that is not an integer >= 0.
    """
    value = _first(info.get(TEXT_LEAD_KEY)) if info else None
    if value is None:
        return 0
    # An integral float (2.0) is accepted; bool, NaN, infinities and fractions are not.
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value != int(value)
        or value < 0
    ):
        raise ValueError(f"text_lead must be an integer >= 0, got {value!r}")
    return int(value)


class TextLeadError(ValueError):
    """A ``text_lead`` that the request's prompt cannot lay out: a client error, raised before the request runs."""


def text_lead_error(
    info: Mapping[str, Any] | None, num_text_ids: int | None = None, *, task_type: str | None = None
) -> str | None:
    """Why the request's ``text_lead`` cannot be laid out, or ``None``.

    A lead applies only to the CustomVoice prompt in streaming mode. With
    ``num_text_ids`` (the whole text's token count) it is also bounded: the
    lead rows may hold every id and the text END, no more. ``task_type`` is
    the caller's resolved task type (default: the request's own).
    """
    try:
        lead = text_lead(info)
    except ValueError as exc:
        return str(exc)
    if lead == 0 or info is None:
        return None
    task_type = task_type or str(_first(info.get("task_type")) or "CustomVoice")
    if task_type != "CustomVoice":
        return "'text_lead' is only valid for CustomVoice task"
    if non_streaming_mode(info, task_type):
        return "'text_lead' requires non_streaming_mode=false (the streaming prompt layout)"
    if num_text_ids is not None and lead > num_text_ids + 1:
        return f"'text_lead' {lead} exceeds the text's {num_text_ids} tokens plus its end"
    return None


def lead_layout(
    prefix: torch.Tensor,
    text_ids: torch.Tensor,
    *,
    project: Callable[[torch.Tensor], torch.Tensor],
    ended: bool,
    lead: int,
    pad_row: torch.Tensor,
    bos_row: torch.Tensor,
    tts_eos_embed: torch.Tensor,
    tts_pad_embed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The streaming CustomVoice prompt with ``lead`` text ids before codec BOS, and its trailing text.

    After ``prefix``: ``text[:lead]``, each + codec PAD (the END too when the
    lead holds all ``n`` ids and the END, ``lead = n + 1``); then
    ``text[lead]`` (the END at ``lead = n``, PAD past it) + codec BOS. The rest
    of the text trails, with its END once the text has ended; a text that has
    not ended trails no END. ``project`` maps ``[1, k]`` text ids to
    ``[1, k, hidden]`` rows.
    """
    n = int(text_ids.shape[1])
    if lead > n + 1 or (lead >= n and not ended):
        raise ValueError(f"text lead {lead} needs {lead + 1} text rows; the request has {n} text ids")

    def rows(ids: torch.Tensor) -> torch.Tensor:
        return prefix[:, :0] if ids.shape[1] == 0 else project(ids)

    lead_rows = rows(text_ids[:, : min(lead, n)])
    if lead == n + 1:
        lead_rows = torch.cat([lead_rows, tts_eos_embed], dim=1)
    if lead < n:
        bos_text = rows(text_ids[:, lead : lead + 1])
    else:
        bos_text = tts_eos_embed if lead == n else tts_pad_embed
    prompt = torch.cat([prefix, lead_rows + pad_row, bos_text + bos_row], dim=1)
    if lead >= n:
        return prompt, tts_pad_embed
    trailing = rows(text_ids[:, lead + 1 :])
    if ended:
        trailing = torch.cat([trailing, tts_eos_embed], dim=1)
    return prompt, trailing
