# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Opt-in token-level debug records for token-based full-duplex models.

Enable with ``duplex_session.token_log: true`` in the deploy YAML. Every record
is one INFO line on the ``vllm_omni.duplex_tokens`` logger::

    [duplex_tokens] direction=input kind=append session=s1 request=r1 stage=0 epoch=0 seq=7 ...

``token_ids`` holds the raw ids and ``decoded`` the same ids decoded with special
tokens preserved. A run of one placeholder id (an audio or vision embedding
span) is written once as ``ID×N`` / ``<TEXT×N>``; that folding loses nothing.
``duplex_session.token_log_max_ids`` bounds one record: a longer sequence keeps
its head and tail, says ``truncated=true total=N``, and ``0`` disables the bound.

Call sites must test their ``TokenLogConfig`` before building a record. With the
option off the config is ``None``, and no id is copied, folded or decoded.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from vllm.logger import init_logger

#: Logger name of every record; route or silence it independently of the rest.
TOKEN_LOG_LOGGER_NAME = "vllm_omni.duplex_tokens"
#: Server-owned ``runtime_config`` key that carries the setting to a stage worker.
TOKEN_LOG_RUNTIME_KEY = "duplex_token_log"
DEFAULT_TOKEN_LOG_MAX_IDS = 256

_logger = init_logger(TOKEN_LOG_LOGGER_NAME)

Decode = Callable[[list[int]], str]


@dataclass(frozen=True, slots=True)
class TokenLogConfig:
    """An enabled token log; the absence of one (``None``) means it is off."""

    #: Most ids one record shows; ``0`` never truncates.
    max_ids: int = DEFAULT_TOKEN_LOG_MAX_IDS

    def __post_init__(self) -> None:
        if isinstance(self.max_ids, bool) or not isinstance(self.max_ids, int) or self.max_ids < 0:
            raise ValueError("duplex_session.token_log_max_ids must be an integer >= 0")

    @classmethod
    def from_runtime(cls, value: object) -> TokenLogConfig | None:
        """Read the ``runtime_config`` entry; anything but a mapping means off."""
        if not isinstance(value, Mapping):
            return None
        max_ids = value.get("max_ids", DEFAULT_TOKEN_LOG_MAX_IDS)
        return cls(max_ids=max_ids) if isinstance(max_ids, int) and not isinstance(max_ids, bool) else None

    def as_runtime(self) -> dict[str, object]:
        return {"max_ids": self.max_ids}


@dataclass(frozen=True, slots=True)
class _Segment:
    token_ids: tuple[int, ...]
    #: True for a run of one folded placeholder id.
    folded: bool = False


def _segments(token_ids: Sequence[int], fold_ids: Collection[int]) -> list[_Segment]:
    segments: list[_Segment] = []
    plain: list[int] = []
    index = 0
    while index < len(token_ids):
        token_id = token_ids[index]
        if token_id in fold_ids:
            end = index + 1
            while end < len(token_ids) and token_ids[end] == token_id:
                end += 1
            if end - index > 1:
                if plain:
                    segments.append(_Segment(tuple(plain)))
                    plain = []
                segments.append(_Segment(tuple(token_ids[index:end]), folded=True))
                index = end
                continue
        plain.append(token_id)
        index += 1
    if plain:
        segments.append(_Segment(tuple(plain)))
    return segments


def _bound_segments(segments: list[_Segment], max_ids: int) -> tuple[list[_Segment], list[_Segment], bool]:
    """Split ``segments`` into a kept head and tail around an omitted middle.

    A folded run costs one id, as it prints as one item. Returns ``([], [], False)``
    style pairs: ``(head, tail, truncated)``; with ``truncated`` false ``tail`` is empty.
    """
    cost = [1 if segment.folded else len(segment.token_ids) for segment in segments]
    if max_ids <= 0 or sum(cost) <= max_ids:
        return segments, [], False
    head_budget = max_ids - max_ids // 2
    tail_budget = max_ids // 2
    head: list[_Segment] = []
    used = 0
    for segment, weight in zip(segments, cost):
        room = head_budget - used
        if room <= 0:
            break
        if weight > room:
            head.append(_Segment(segment.token_ids[:room]))
            used += room
            break
        head.append(segment)
        used += weight
    tail: list[_Segment] = []
    used = 0
    for segment, weight in zip(reversed(segments), reversed(cost)):
        room = tail_budget - used
        if room <= 0:
            break
        if weight > room:
            tail.append(_Segment(segment.token_ids[-room:]))
            used += room
            break
        tail.append(segment)
        used += weight
    tail.reverse()
    return head, tail, True


def _render(segments: list[_Segment], decode: Decode) -> tuple[list[str], str]:
    ids: list[str] = []
    text: list[str] = []
    for segment in segments:
        if segment.folded:
            token_id = segment.token_ids[0]
            ids.append(f"{token_id}×{len(segment.token_ids)}")
            text.append(f"<{decode([token_id])}×{len(segment.token_ids)}>")
        else:
            ids.extend(str(token_id) for token_id in segment.token_ids)
            text.append(decode(list(segment.token_ids)))
    return ids, "".join(text)


def format_token_record(
    *,
    direction: str,
    kind: str,
    token_ids: Sequence[int],
    decode: Decode,
    config: TokenLogConfig,
    fields: Mapping[str, object] | None = None,
    fold_ids: Collection[int] = (),
) -> str:
    """Build one record line. ``fields`` follow ``direction``/``kind`` in order; ``None`` values are skipped."""
    segments = _segments(token_ids, fold_ids)
    head, tail, truncated = _bound_segments(segments, config.max_ids)
    head_ids, head_text = _render(head, decode)
    parts = [f"direction={direction}", f"kind={kind}"]
    parts.extend(f"{name}={_value(value)}" for name, value in (fields or {}).items() if value is not None)
    if truncated:
        tail_ids, tail_text = _render(tail, decode)
        shown = ", ".join([*head_ids, "...", *tail_ids])
        decoded = f"{head_text}…{tail_text}"
        parts.extend(("truncated=true", f"total={len(token_ids)}"))
    else:
        shown = ", ".join(head_ids)
        decoded = head_text
    parts.append(f"token_ids=[{shown}]")
    parts.append(f"decoded={decoded!r}")
    return "[duplex_tokens] " + " ".join(parts)


def log_token_record(
    *,
    direction: str,
    kind: str,
    token_ids: Sequence[int],
    decode: Decode,
    config: TokenLogConfig,
    fields: Mapping[str, object] | None = None,
    fold_ids: Collection[int] = (),
) -> None:
    try:
        record = format_token_record(
            direction=direction,
            kind=kind,
            token_ids=token_ids,
            decode=decode,
            config=config,
            fields=fields,
            fold_ids=fold_ids,
        )
    except Exception:
        _logger.warning_once("Failed to format duplex token record; skipping debug output.")
        return
    _logger.info("%s", record)


def _value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value if value and not any(char.isspace() or char in "='\"" for char in value) else repr(value)
    return str(value)
