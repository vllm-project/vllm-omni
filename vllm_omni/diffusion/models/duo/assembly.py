# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native frame-v5 inference layout, matched to Torchtitan compact/select."""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from .contracts import (
    RealizationBlockCondition,
    RealizationConditionTicket,
    RealizationGroup,
    RealizationSequence,
    validate_condition,
)


def _validate_boundaries(boundaries, *, name: str, min_last: int = 1) -> tuple[int, ...]:
    if not isinstance(boundaries, (list, tuple)) or not boundaries:
        raise ValueError(f"{name} must be a non-empty sequence of increasing positive integers")
    out: list[int] = []
    for b in boundaries:
        if type(b) is not int or b < 1 or (out and b <= out[-1]):
            raise ValueError(f"{name} must be strictly increasing positive ints (not bool), got {boundaries!r}")
        out.append(b)
    if out[-1] < min_last:
        raise ValueError(f"{name} must cover at least {min_last} rows, got max {out[-1]}")
    return tuple(out)


def _shared_groups(lengths, start: int = 0) -> list[RealizationGroup]:
    groups, cur = [], start
    for n in lengths:
        if n:
            groups.append(RealizationGroup(0, -1, "shared", cur, cur + n))
        cur += n
    return groups


def assemble_condition(
    ticket, *, reference, shared, body, shared_lengths, seed, final=False, rope="new", reset_media_cache=False
):
    """Build padded prefix/current views from committed, selected H50 snapshots."""
    if (
        rope not in ("old", "new")
        or type(reset_media_cache) is not bool
        or not isinstance(ticket, RealizationConditionTicket)
    ):
        raise ValueError(f"Invalid Realization ticket/RoPE ({rope!r})/reset ({reset_media_cache!r})")
    if reference.ndim != 4 or tuple(reference.shape[:2]) != (24, 1) or any(d < 2 or d % 2 for d in reference.shape[2:]):
        raise ValueError("Expected single normalized reference latent")
    if (
        shared.ndim != 2
        or body.ndim != 2
        or shared.shape[1] != 5120
        or body.shape[1] != 5120
        or not len(body)
        or not len(shared)
        or len(shared_lengths) != 2
        or any(type(n) is not int or n < 0 for n in shared_lengths)
        or sum(shared_lengths) != len(shared)
    ):
        raise ValueError("Expected partitioned shared H50 and nonempty committed body")
    if any(not z.is_floating_point() or not torch.isfinite(z).all() for z in (reference, shared, body)):
        raise ValueError("Nonfinite/nonfloating conditioning")
    reference, shared, body = (z.detach().cpu().clone() for z in (reference, shared, body))
    video_offsets, audio_steps = (0, 1, 5, 9, 13), 29
    h, w = reference.shape[-2:]
    rows, k, area = h * w // 4, ticket.block, math.sqrt(h * w)
    hg, wg = [((1 - d / area) / 2 + torch.arange(d // 2, dtype=torch.float64) * 2 / area) * 32 for d in (h, w)]
    spatial, start_ms = torch.cartesian_prod(hg, wg), k * 17 * 1000 / 24
    packed = reference.reshape(24, 1, h // 2, 2, w // 2, 2).permute(1, 2, 4, 0, 3, 5).reshape(1, rows, 96).float()
    shared_rg = _shared_groups(shared_lengths)
    ref_groups = (*shared_rg, RealizationGroup(0, k, "text", len(shared), len(shared) + len(body)))
    all_text = torch.cat((shared, body))[None]

    def build(prefix: bool) -> RealizationSequence:
        live = rows + len(shared) if prefix else len(body) + rows * 5 + 2 * audio_steps
        length = max(128, math.ceil(live / 128) * 128)
        positions = torch.zeros(length, 3, dtype=torch.float64)
        tags, times, roles = (
            torch.zeros(length, dtype=torch.long),
            torch.zeros(length, dtype=torch.long),
            torch.full((length,), -1, dtype=torch.long),
        )
        if prefix:
            groups = [RealizationGroup(0, -1, "reference", 0, rows), *_shared_groups(shared_lengths, rows)]
            vi, ai, ti = torch.arange(rows), torch.empty(0, dtype=torch.long), torch.arange(rows, live)
            video, audio = packed, torch.empty(1, 0, 32)
            positions[:rows, 1:], roles[:rows], tags[ti] = spatial, 1, 1
            positions[ti, 0] = torch.arange(-len(shared), 0, dtype=torch.float64) if rope == "new" else -1
            text, rg, sel = shared[None], tuple(shared_rg), torch.arange(len(shared))
        else:
            n, vr = len(body), rows * 5
            vi, ai, ti = torch.arange(n, n + vr), torch.arange(n + vr, live), torch.arange(n)
            groups = [
                RealizationGroup(0, k, "text", 0, n),
                RealizationGroup(0, k, "noisy", n, n + vr),
                RealizationGroup(0, k, "noisy", n + vr, live),
            ]
            video, audio = torch.zeros(1, vr, 96), torch.zeros(1, 2 * audio_steps, 32)
            positions[ti, 0] = start_ms * 0.04 + (torch.arange(n, dtype=torch.float64) if rope == "new" else 0)
            positions[vi, 0] = (
                torch.tensor([(start_ms + o * 1000 / 24) * 0.04 for o in video_offsets])
                .repeat_interleave(rows)
                .double()
            )
            positions[vi, 1:] = spatial.repeat(5, 1)
            positions[ai, 0] = (start_ms * 0.04 + torch.arange(audio_steps)).repeat(2).double()
            positions[ai[:audio_steps], 2], positions[ai[audio_steps:], 2] = wg[0], wg[-1]
            tags[ti], tags[ai], roles[:live], times[n:live] = 1, 2, 1, 1
            text, rg, sel = all_text, ref_groups, torch.arange(len(shared), len(shared) + n)
        if live < length:
            groups.append(RealizationGroup(-1, -1, "padding", live, length))
        return RealizationSequence(
            video, audio, vi, ai, ti, positions, tags, roles, times, tuple(groups), text, rg, sel
        ).validate()

    c = RealizationBlockCondition(
        ticket.session_id,
        ticket.fence,
        k,
        build(False),
        seed,
        prefix=build(True) if k == 0 or reset_media_cache else None,
        final=final,
        tenant=ticket.tenant,
        reset_media_cache=reset_media_cache,
    )
    validate_condition(c)
    return c


def bucket_shared_sequence(sequence: RealizationSequence, boundaries) -> RealizationSequence:
    """Pad only the current refiner shared segment. The persistent prefix stays unpadded."""
    sequence.validate()
    bounds = _validate_boundaries(boundaries, name="shared_graph_buckets")
    if sequence.shared_valid_rows is not None or sequence.text_valid_rows is not None:
        raise ValueError("Shared bucketing must run once before text bucketing")
    if len(sequence.refiner_groups) < 2 or sequence.refiner_groups[-1].kind != "text":
        raise ValueError("Shared bucketing requires a current-block sequence with shared and text refiner groups")
    sg, body = sequence.refiner_groups[:-1], sequence.refiner_groups[-1]
    if any(g.kind != "shared" or g.sample != sg[0].sample for g in sg):
        raise ValueError("Shared bucketing requires visibility-equivalent shared refiner groups")
    n = body.start
    cap = next((size for size in bounds if size >= n), n)
    extra, text = cap - n, sequence.refiner_text
    if extra:
        text = torch.cat((text[:, :n], text.new_zeros((1, extra, text.shape[-1])), text[:, n:]), dim=1)
    return replace(
        sequence,
        refiner_text=text,
        refiner_groups=(replace(sg[0], start=0, end=cap), replace(body, start=cap, end=body.end + extra)),
        text_selection=sequence.text_selection + extra,
        shared_valid_rows=torch.tensor([n], device=sequence.device, dtype=torch.int32),
    ).validate()


def bucket_text_sequence(sequence: RealizationSequence, boundaries) -> RealizationSequence:
    """Cold admission: fixed text capacity with a device-side valid text length."""
    sequence.validate()
    bounds = _validate_boundaries(boundaries, name="text_graph_buckets")
    if sequence.text_valid_rows is not None:
        raise ValueError("Realization sequence is already text-bucketed")
    n, dev = sequence.text_indices.numel(), sequence.device
    if (
        n < 1
        or not sequence.groups
        or sequence.groups[0].kind != "text"
        or (sequence.groups[0].start, sequence.groups[0].end) != (0, n)
        or not torch.equal(sequence.text_indices, torch.arange(n, device=dev, dtype=torch.long))
        or not sequence.refiner_groups
        or sequence.refiner_groups[-1].kind != "text"
        or sequence.refiner_groups[-1].end - sequence.refiner_groups[-1].start != n
    ):
        raise ValueError("Text bucketing requires a current-block sequence with leading text rows")
    if (cap := next((b for b in bounds if b >= n), None)) is None:
        raise ValueError(f"Realization text rows ({n}) exceed maximum text bucket ({bounds[-1]})")
    extra, live = cap - n, max(g.end for g in sequence.groups if g.kind != "padding")
    length = max(128, math.ceil((live + extra) / 128) * 128)
    fields = {}
    for name in ("positions", "tags", "roles", "time_ids"):
        old = getattr(sequence, name)
        v = old.new_full((length, *old.shape[1:]), -1) if name == "roles" else old.new_zeros((length, *old.shape[1:]))
        v[:n], v[cap : live + extra] = old[:n], old[n:live]
        if name == "tags":
            v[n:cap] = 1
        fields[name] = v
    groups = [
        replace(g, end=cap) if g.kind == "text" else replace(g, start=g.start + extra, end=g.end + extra)
        for g in sequence.groups
        if g.kind != "padding"
    ]
    if live + extra < length:
        groups.append(RealizationGroup(-1, -1, "padding", live + extra, length))
    text = (
        torch.cat(
            (sequence.refiner_text, sequence.refiner_text.new_zeros((1, extra, sequence.refiner_text.shape[-1]))), dim=1
        )
        if extra
        else sequence.refiner_text
    )
    start = sequence.refiner_text.shape[1] - n
    return replace(
        sequence,
        **fields,
        groups=tuple(groups),
        video_indices=sequence.video_indices + extra,
        audio_indices=sequence.audio_indices + extra,
        text_indices=torch.arange(cap, device=dev, dtype=torch.long),
        text_selection=torch.arange(start, start + cap, device=dev, dtype=torch.long),
        refiner_text=text,
        refiner_groups=tuple(replace(g, end=g.end + extra) if g.kind == "text" else g for g in sequence.refiner_groups),
        text_valid_rows=torch.tensor([n], device=dev, dtype=torch.int32),
    ).validate()
