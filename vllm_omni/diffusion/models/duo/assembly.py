# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native frame-v5 inference layout, matched to Torchtitan compact/select.

Each model block generates five video codes for seventeen frames.
No training/repository imports, no user media inserted into Realization context.
"""

import math

import torch

from .contracts import RealizationGroup, RealizationSequence
from .pipeline import RealizationBlockCondition, validate_condition


def assemble_condition(
    ticket,
    *,
    reference,
    shared,
    body,
    shared_lengths,
    seed,
    final=False,
    rope="new",
):
    """Build padded prefix/current views from committed, selected H50 snapshots.

    Shared rows partition description + speech cue. All Realization positions are the
    codec clock/spatial coordinates, NOT the Intent MRoPE positions.
    """
    if rope not in ("old", "new"):
        raise ValueError("Unknown Realization RoPE policy: " + str(rope))
    frames, video_offsets, audio_steps = 17, (0, 1, 5, 9, 13), 29
    from .condition import RealizationConditionTicket

    if not isinstance(ticket, RealizationConditionTicket):
        raise ValueError("Expected fenced Realization condition ticket")
    if reference.ndim != 4 or tuple(reference.shape[:2]) != (24, 1) or any(d < 2 or d % 2 for d in reference.shape[2:]):
        raise ValueError("Expected single normalized reference latent")
    if (
        shared.ndim != 2
        or body.ndim != 2
        or shared.shape[1] != 5120
        or body.shape[1] != 5120
        or not len(body)
        or len(shared_lengths) != 2
        or any(type(n) is not int or n < 0 for n in shared_lengths)
        or sum(shared_lengths) != len(shared)
        or not len(shared)
    ):
        raise ValueError("Expected partitioned shared H50 and nonempty committed body")
    if any(not z.is_floating_point() or not torch.isfinite(z).all() for z in (reference, shared, body)):
        raise ValueError("Nonfinite/nonfloating conditioning")
    # Transport snapshots are owned by this block, not mutable producer views.
    reference, shared, body = (z.detach().cpu().clone() for z in (reference, shared, body))
    h, w = reference.shape[-2:]
    rows = h * w // 4
    k = ticket.block
    area = math.sqrt(h * w)
    hg, wg = [((1 - d / area) / 2 + torch.arange(d // 2, dtype=torch.float64) * 2 / area) * 32 for d in (h, w)]
    spatial = torch.cartesian_prod(hg, wg)
    start_ms = k * frames * 1000 / 24
    packed = reference.reshape(24, 1, h // 2, 2, w // 2, 2).permute(1, 2, 4, 0, 3, 5).reshape(1, rows, 96).float()
    ref_groups = []
    cursor = 0
    for n in shared_lengths:
        if n:
            ref_groups.append(RealizationGroup(0, -1, "shared", cursor, cursor + n))
        cursor += n
    ref_groups.append(RealizationGroup(0, k, "text", cursor, cursor + len(body)))
    all_text = torch.cat((shared, body))[None]

    def build(prefix):
        live = rows + len(shared) if prefix else len(body) + rows * len(video_offsets) + 2 * audio_steps
        length = max(128, math.ceil(live / 128) * 128)
        positions = torch.zeros(length, 3, dtype=torch.float64)
        tags = torch.zeros(length, dtype=torch.long)
        roles = torch.full_like(tags, -1)
        times = torch.zeros_like(tags)
        if prefix:
            groups = [RealizationGroup(0, -1, "reference", 0, rows)]
            vi = torch.arange(rows)
            ai = torch.empty(0, dtype=torch.long)
            ti = torch.arange(rows, live)
            video = packed
            audio = torch.empty(1, 0, 32)
            positions[:rows, 1:] = spatial
            roles[:rows] = 1
            positions[ti, 0] = torch.arange(-len(shared), 0, dtype=torch.float64) if rope == "new" else -1
            tags[ti] = 1
            cursor = rows
            for n in shared_lengths:
                if n:
                    groups.append(RealizationGroup(0, -1, "shared", cursor, cursor + n))
                cursor += n
            text = shared[None]
            rg = tuple(g for g in ref_groups if g.kind == "shared")
            selection = torch.arange(len(shared))
        else:
            n = len(body)
            vi = torch.arange(n, n + rows * len(video_offsets))
            ai = torch.arange(n + rows * len(video_offsets), live)
            ti = torch.arange(n)
            groups = [
                RealizationGroup(0, k, "text", 0, n),
                RealizationGroup(0, k, "noisy", n, n + rows * len(video_offsets)),
                RealizationGroup(0, k, "noisy", n + rows * len(video_offsets), live),
            ]
            video = torch.zeros(1, rows * len(video_offsets), 96)
            audio = torch.zeros(1, 2 * audio_steps, 32)
            positions[ti, 0] = start_ms * 0.04
            if rope == "new":
                positions[ti, 0] += torch.arange(n, dtype=torch.float64)
            positions[vi, 0] = (
                torch.tensor([(start_ms + o * 1000 / 24) * 0.04 for o in video_offsets])
                .repeat_interleave(rows)
                .double()
            )
            positions[vi, 1:] = spatial.repeat(len(video_offsets), 1)
            positions[ai, 0] = (start_ms * 0.04 + torch.arange(audio_steps)).repeat(2).double()
            positions[ai[:audio_steps], 2] = wg[0]
            positions[ai[audio_steps:], 2] = wg[-1]
            tags[ti] = 1
            tags[ai] = 2
            roles[:live] = 1
            times[n:live] = 1
            text = all_text
            rg = tuple(ref_groups)
            selection = torch.arange(len(shared), len(shared) + n)
        if live < length:
            groups.append(RealizationGroup(-1, -1, "padding", live, length))
        return RealizationSequence(
            video, audio, vi, ai, ti, positions, tags, roles, times, tuple(groups), text, rg, selection
        ).validate()

    c = RealizationBlockCondition(
        ticket.session_id,
        ticket.fence,
        k,
        build(False),
        seed,
        prefix=build(True) if k == 0 else None,
        final=final,
        tenant=ticket.tenant,
    )
    validate_condition(c)
    return c
