# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frame-v5 sequence geometry, causal visibility, tickets, and condition wire codecs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import torch

KINDS = frozenset({"reference", "shared", "clean", "text", "noisy", "padding"})
PERSISTENT = frozenset({"reference", "shared", "clean"})


@dataclass(frozen=True)
class RealizationConditionTicket:
    """Lightweight fenced condition reservation carrying no model tensors."""

    session_id: str
    fence: int
    block: int
    tenant: str = "local"

    def __post_init__(self) -> None:
        bad_s = any(not isinstance(s, str) or not s for s in (self.session_id, self.tenant))
        if bad_s or any(type(v) is not int or v < 0 for v in (self.fence, self.block)):
            raise ValueError("Invalid Realization condition ticket")


@dataclass(frozen=True)
class RealizationGroup:
    sample: int
    block: int
    kind: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.kind not in KINDS or self.start < 0 or self.end <= self.start:
            raise ValueError("Invalid Realization semantic group")


def validate_groups(groups: tuple[RealizationGroup, ...], length: int) -> None:
    cursor = 0
    for g in groups:
        if g.start != cursor:
            raise ValueError("Realization semantic groups must partition rows without holes/overlap")
        cursor = g.end
    if cursor != length:
        raise ValueError("Realization semantic group length mismatch")


def visible(q: RealizationGroup, k: RealizationGroup, *, refiner: bool = False) -> bool:
    """Torchtitan frame-v5 causal visibility; never a token triangular mask."""
    if q.sample != k.sample:
        return False
    if "padding" in (q.kind, k.kind):
        return q.kind == k.kind == "padding"
    if refiner:
        return k.kind == "shared" or (q.kind == k.kind == "text" and q.block == k.block)
    if q.kind in ("reference", "shared"):
        return k.kind == q.kind
    if k.kind in ("reference", "shared"):
        return True
    if k.kind in ("text", "noisy"):
        return k.block == q.block and (k.kind == "text" or q.kind == "noisy")
    return k.kind == "clean" and (k.block < q.block or (q.kind == "clean" and k.block == q.block))


def dense_mask(
    query: tuple[RealizationGroup, ...],
    keys: tuple[RealizationGroup, ...],
    device: torch.device | str,
    *,
    refiner: bool = False,
) -> torch.Tensor:
    qlen, klen = (query[-1].end if query else 0), (keys[-1].end if keys else 0)
    validate_groups(query, qlen)
    validate_groups(keys, klen)
    mask = torch.zeros(qlen, klen, dtype=torch.bool, device=device)
    for q in query:
        allowed = [k for k in keys if visible(q, k, refiner=refiner)]
        if not allowed:
            raise ValueError(f"All-masked Realization query: {q}")
        for k in allowed:
            mask[q.start : q.end, k.start : k.end] = True
    return mask


@dataclass(frozen=True)
class RealizationSequence:
    video: torch.Tensor
    audio: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    positions: torch.Tensor
    tags: torch.Tensor
    roles: torch.Tensor
    time_ids: torch.Tensor
    groups: tuple[RealizationGroup, ...]
    refiner_text: torch.Tensor
    refiner_groups: tuple[RealizationGroup, ...]
    text_selection: torch.Tensor
    text_valid_rows: torch.Tensor | None = None
    shared_valid_rows: torch.Tensor | None = None

    @property
    def length(self) -> int:
        return self.tags.numel()

    @property
    def device(self) -> torch.device:
        return self.video.device

    def validate(self) -> RealizationSequence:
        n, dev = self.length, self.device
        validate_groups(self.groups, n)
        if self.refiner_text.ndim != 3 or self.refiner_text.shape[0] != 1:
            raise ValueError("Realization refiner input must be [1,rows,text_dim]")
        validate_groups(self.refiner_groups, self.refiner_text.shape[1])
        vi, ai, ti = self.video_indices, self.audio_indices, self.text_indices
        ts = (
            self.video,
            self.audio,
            self.positions,
            self.refiner_text,
            self.text_selection,
            self.tags,
            self.roles,
            self.time_ids,
            vi,
            ai,
            ti,
        )
        if any(t.device != dev for t in ts):
            raise ValueError("Realization sequence tensors must reside on one device")
        bad_meta = (
            self.positions.shape != (n, 3)
            or any(v.shape != (n,) or v.dtype != torch.long for v in (self.tags, self.roles, self.time_ids))
            or (self.tags < 0).any()
            or (self.tags > 2).any()
            or (self.time_ids < 0).any()
            or (self.roles < -1).any()
            or (self.roles > 1).any()
        )
        if bad_meta:
            raise ValueError("Invalid Realization row metadata shape/dtype/range")
        for idx, media in ((vi, self.video), (ai, self.audio), (ti, None)):
            if idx.ndim != 1 or idx.dtype != torch.long or (idx < 0).any() or (idx >= n).any():
                raise ValueError("Invalid Realization modality row indices")
            if media is not None and (media.ndim != 3 or media.shape[:2] != (1, idx.numel())):
                raise ValueError("Realization media must be [1,modality_rows,width]")
        ids = torch.cat((vi, ai, ti))
        owned, real = torch.zeros(n, dtype=torch.bool, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
        owned[ids] = True
        for g in self.groups:
            if g.kind != "padding":
                real[g.start : g.end] = True
        if ids.unique().numel() != ids.numel() or not torch.equal(owned, real):
            raise ValueError("Each nonpadding Realization row must have exactly one modality owner")
        if any(torch.any(self.tags[idx] != tag) for tag, idx in enumerate((vi, ti, ai))):
            raise ValueError("Realization modality tags disagree with row ownership")
        sel = self.text_selection
        if (
            sel.shape != ti.shape
            or sel.dtype != torch.long
            or (sel < 0).any()
            or (sel >= self.refiner_text.shape[1]).any()
        ):
            raise ValueError("Realization text selection geometry/range mismatch")
        s_cap = sum(g.end - g.start for g in self.refiner_groups if g.kind == "shared")
        for rows, cap, label in (
            (self.shared_valid_rows, s_cap, "shared_valid_rows"),
            (self.text_valid_rows, ti.numel(), "text_valid_rows"),
        ):
            if rows is not None:
                if (
                    not isinstance(rows, torch.Tensor)
                    or rows.shape != (1,)
                    or rows.dtype != torch.int32
                    or rows.device != dev
                ):
                    raise ValueError("Realization bucket length must be a device int32 scalar buffer")
                if cap < 1 or not (0 < int(rows.item()) <= cap):
                    raise ValueError(f"Invalid Realization {label}={int(rows.item())} for capacity {cap}")
        return self

    def to(self, device: torch.device | str) -> RealizationSequence:
        return replace(
            self,
            **{
                k: v.to(device=device)
                for k in self.__dataclass_fields__
                if isinstance(v := getattr(self, k), torch.Tensor)
            },
        )

    def with_media(self, video: torch.Tensor, audio: torch.Tensor) -> RealizationSequence:
        if video.shape != self.video.shape or audio.shape != self.audio.shape:
            raise ValueError("Realization replacement media geometry mismatch")
        return replace(self, video=video, audio=audio)

    def as_clean(self) -> RealizationSequence:
        if any(g.kind not in ("text", "noisy", "padding") for g in self.groups):
            raise ValueError("Clean commit expects a current-block sequence")
        groups = tuple(replace(g, kind="clean") if g.kind == "noisy" else g for g in self.groups)
        return replace(self, groups=groups, time_ids=torch.zeros_like(self.time_ids))


def compact_trailing_padding(sequence: RealizationSequence) -> RealizationSequence:
    """Remove ONLY a trailing isolated padding domain, preserving real indices."""
    sequence.validate()
    padding = [i for i, g in enumerate(sequence.groups) if g.kind == "padding"]
    if not padding:
        return sequence
    if padding != [len(sequence.groups) - 1] or (length := sequence.groups[-1].start) == 0:
        raise ValueError("Realization compaction requires one non-empty trailing padding domain")
    trimmed = {k: getattr(sequence, k)[:length].contiguous() for k in ("positions", "tags", "roles", "time_ids")}
    return replace(sequence, groups=sequence.groups[:-1], **trimmed).validate()


@dataclass(frozen=True)
class RealizationBlockCondition:
    session_id: str
    fence: int
    block: int
    sequence: RealizationSequence
    seed: int
    prefix: RealizationSequence | None = None
    final: bool = False
    tenant: str = "local"
    reset_media_cache: bool = False


def validate_condition(c: object) -> None:
    """Cold admission checks, before session allocation or GPU execution."""
    if (
        not isinstance(c, RealizationBlockCondition)
        or type(c.seed) is not int
        or type(c.final) is not bool
        or type(c.reset_media_cache) is not bool
    ):
        raise ValueError("Duo requires a typed fenced block condition")
    RealizationConditionTicket(c.session_id, c.fence, c.block, c.tenant)
    c.sequence.validate()
    pad_bad = any(
        torch.any(c.sequence.time_ids[g.start : g.end] != 0) for g in c.sequence.groups if g.kind == "padding"
    )
    if torch.any(c.sequence.time_ids > 1) or pad_bad:
        raise ValueError("Realization sequence time_ids must be in {0, 1} and zero on padding rows")
    if c.reset_media_cache and c.prefix is None:
        raise ValueError("Media reset needs the original reference/shared prefix")
    if c.prefix is not None:
        if c.block != 0 and not c.reset_media_cache:
            raise ValueError("Realization prefix only allowed at initialization or an explicit media reset")
        c.prefix.validate()
        if any(g.kind not in ("reference", "shared", "padding") for g in c.prefix.groups) or torch.any(
            c.prefix.time_ids != 0
        ):
            raise ValueError("Realization prefix must contain only persistent domains with clean time zero")


def _seq_wire(seq: Any, *, encode: bool) -> Any:
    if seq is None:
        return None
    if encode:
        return {
            k: [asdict(g) for g in v] if k in ("groups", "refiner_groups") else v
            for k in seq.__dataclass_fields__
            for v in (getattr(seq, k),)
        }
    fields = {
        k: tuple(RealizationGroup(**g) for g in v) if k in ("groups", "refiner_groups") else v for k, v in seq.items()
    }
    return RealizationSequence(**fields).validate()


def condition_to_wire(c: RealizationBlockCondition) -> dict[str, object]:
    return {
        k: _seq_wire(v, encode=True) if k in ("sequence", "prefix") else v
        for k in c.__dataclass_fields__
        for v in (getattr(c, k),)
    }


def condition_from_wire(value: dict[str, object]) -> RealizationBlockCondition:
    c = RealizationBlockCondition(
        **{k: _seq_wire(v, encode=False) if k in ("sequence", "prefix") else v for k, v in value.items()}
    )
    validate_condition(c)
    return c
