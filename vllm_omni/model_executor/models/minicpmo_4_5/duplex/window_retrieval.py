# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Training-free, causal evidence selection for the MiniCPM-o duplex window."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Collection, Sequence
from typing import Any

# Separate host storage of reusable input embeddings. It carries no KV blocks.
STREAMOV_ARCHIVE_TOKENS = 16000
# Peak mean-square energy of a 20 ms window at -50 dBFS.
_AUDIBLE_ENERGY = 1e-5
# Match one CLAP neighborhood on either side of the selected anchor.
_SPEECH_CONTEXT_UNITS = 4
_MAX_AUDIO_RETRIEVAL_TOKENS = 200


def evidence_score(visual: float, audio: float) -> float:
    aligned = max(0.0, min(visual, audio))
    return max(visual - aligned, audio - aligned, aligned)


def _ranks(values: dict[int, float]) -> dict[int, float]:
    if len(values) <= 1:
        return {key: min(1.0, max(0.0, score)) for key, score in values.items()}
    ordered = sorted(values.values())
    return {
        key: (bisect_left(ordered, value) + bisect_right(ordered, value) - 1) / (2 * (len(ordered) - 1))
        for key, value in values.items()
    }


def routed_evidence_scores(
    visual: float, audio: float, onset: float, query_visual: float, query_audio: float
) -> dict[str, float]:
    # The acoustic attack near the sampled frame contributes independently
    # from peak energy elsewhere in the observation.
    co_burst = min(visual, audio, onset)
    effective_audio = query_audio * max(audio, co_burst)
    visual_evidence = max(visual, query_visual)
    audio_evidence = max(audio, effective_audio)
    aligned = max(min(query_visual, effective_audio), min(visual_evidence, audio_evidence, co_burst))
    return {"vision": visual_evidence - aligned, "audio": audio_evidence - aligned, "av": aligned}


def routed_unit(unit: dict[str, Any], route: str) -> dict[str, Any]:
    """Project a whole completed append to one modality and its framing tokens."""
    video_cost, audio_cost = unit.get("modality_costs", (0, 0))
    if not (video_cost and audio_cost) or route == "av" or unit.get("route", "av") != "av":
        return {**unit, "historical": True}
    removed = video_cost if route == "audio" else audio_cost
    if removed >= unit["length"]:
        return {**unit, "historical": True}
    return {**unit, "historical": True, "route": route, "length": unit["length"] - removed}


def reserve_routed_history(active: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    """Keep retrieval capacity when salience selected a single dense suffix."""
    if any(unit.get("historical") for unit in active):
        return active
    count = 0
    for unit in active[:-1]:
        if unit["length"] > budget:
            break
        budget -= unit["length"]
        count += 1
    return [{**unit, "historical": True} for unit in active[:count]] + active[count:]


def pack_opening_event(sources: dict[int, dict[str, Any]], budget: int) -> dict[int, dict[str, Any]]:
    """Restore whole consecutive audio/video units from the session start."""
    kept = {}
    seq = 1
    while (unit := sources.get(seq)) is not None:
        if unit.get("route", "av") != "av" or not all(unit.get("modality_costs", (0, 0))) or unit["length"] > budget:
            break
        kept[seq] = routed_unit(unit, "av")
        budget -= unit["length"]
        seq += 1
    return kept if len(kept) >= 2 else {}


def rerank_routed_history(
    active: list[dict[str, Any]],
    archive: dict[int, dict[str, Any]],
    relevance: Sequence[tuple[int, float | None, float | None]],
    *,
    restore_opening: bool = False,
) -> list[dict[str, Any]]:
    old = {unit["append_seq"]: unit for unit in active if unit.get("historical")}
    if not old:
        return active
    recent = [unit for unit in active if not unit.get("historical")]
    recent_ids = {unit["append_seq"] for unit in recent}
    sources = {seq: unit for seq, unit in {**old, **archive}.items() if seq not in recent_ids}
    reports = {seq: (v, a) for seq, v, a in relevance if seq in sources}
    if not reports:
        return active
    if restore_opening:
        selected = pack_opening_event(sources, sum(unit["length"] for unit in old.values()))
        if selected:
            return sorted([*recent, *selected.values()], key=lambda unit: unit["append_seq"])

    visual = _ranks({seq: v for seq, (v, _) in reports.items() if v is not None})
    audio = _ranks({seq: a for seq, (_, a) in reports.items() if a is not None})
    routes = {}
    for seq in reports.keys() | old.keys():
        unit = sources[seq]
        visual_salience, audio_salience = unit["salience"]
        query_audio = audio.get(seq, 0.0)
        if unit.get("audio_peak", 0.0) < _AUDIBLE_ENERGY:
            audio_salience = query_audio = 0.0
        scores = routed_evidence_scores(
            visual_salience, audio_salience, unit.get("boundary_onset", 0.0), visual.get(seq, 0.0), query_audio
        )
        route = max(scores, key=scores.__getitem__)
        routes[seq] = (route, scores[route])

    candidates = sorted(routes, key=lambda seq: (-routes[seq][1], -seq))
    remaining = sum(unit["length"] for unit in old.values())
    kept: dict[int, dict[str, Any]] = {}
    used_visual: list[int] = []
    # Let a complete speech cue compete before visually similar neighboring
    # frames have exhausted the budget. Return unused audio capacity to
    # the common pool. The final pass can fill space without diversification.
    audio_budget = min(_MAX_AUDIO_RETRIEVAL_TOKENS, remaining // 3)
    for spread, audio_first in ((False, True), (True, False), (False, False)):
        for seq in candidates:
            route, score = routes[seq]
            if audio_first and (route == "vision" or seq not in audio):
                continue
            previous = kept.get(seq)
            include_vision = previous is not None and previous.get("route") == "audio" and route != "audio"
            if (previous is not None and not include_vision) or score <= 0:
                continue
            if spread and route != "audio" and any(abs(seq - prior) < 3 for prior in used_visual):
                continue
            group = [seq]
            if route != "vision":
                # Walk the actual audio around the anchor. Append IDs may
                # start at any offset after earlier dialogue, clock or video
                # events and do not identify CLAP's fixed-size chunks.
                before, after = seq, seq
                for _ in range(_SPEECH_CONTEXT_UNITS):
                    if sources.get(before - 1, {}).get("audio_peak", 0.0) < _AUDIBLE_ENERGY:
                        break
                    before -= 1
                for _ in range(_SPEECH_CONTEXT_UNITS):
                    if sources.get(after + 1, {}).get("audio_peak", 0.0) < _AUDIBLE_ENERGY:
                        break
                    after += 1
                group = range(before, after + 1)
            selection = []
            for index in group:
                kind = route if index == seq else "audio"
                previous = kept.get(index)
                if previous is not None and previous.get("route", "av") != kind:
                    kind = "av"
                selection.append(routed_unit(sources[index], kind))
            cost = sum(
                unit["length"] - kept.get(index, {}).get("length", 0)
                for index, unit in zip(group, selection, strict=True)
            )
            if cost <= remaining and (not audio_first or cost <= audio_budget):
                kept.update(zip(group, selection, strict=True))
                remaining -= cost
                if audio_first:
                    audio_budget -= cost
                if route != "audio":
                    used_visual.append(seq)
    return sorted([*recent, *kept.values()], key=lambda unit: unit["append_seq"])


def update_routed_archive(
    completed: list[dict[str, Any]],
    active: list[dict[str, Any]],
    archive: dict[int, dict[str, Any]],
    *,
    keep: Collection[int] = (),
) -> dict[int, dict[str, Any]]:
    """Rebuild the host archive, never evicting a unit retrieval just asked for.

    The eviction pass ranks units by their own salience. That salience knows
    nothing about the question that triggered this rebuild, so an append that
    the retriever matched can be dropped between the query and the restore
    that consumes it -- the match is reported and then has nothing to restore.
    ``keep`` carries those matched sequence numbers so they enter the archive
    with top rank; the remaining budget still goes to salience as before.
    """
    full_active = {unit["append_seq"] for unit in active if not unit.get("route")}
    full_sources = {**{unit["append_seq"]: unit for unit in completed}, **archive}
    candidates = [unit for seq, unit in full_sources.items() if seq not in full_active and not unit.get("route")]

    def priority(unit):
        seq = unit["append_seq"]
        return math.inf if seq in keep else unit["evidence_score"], seq

    remaining = STREAMOV_ARCHIVE_TOKENS
    retained = {}
    for unit in sorted(candidates, key=priority, reverse=True):
        if unit["length"] <= remaining:
            retained[unit["append_seq"]] = unit
            remaining -= unit["length"]
    return dict(sorted(retained.items()))


def _fit_recent_suffix(lengths: list[int], budget: int) -> tuple[int, int]:
    start = len(lengths)
    while start and lengths[start - 1] <= budget:
        start -= 1
        budget -= lengths[start]
    return start, budget


def select_streamov_units(
    lengths: list[int], scores: list[float], content_tokens: int, history_tokens: int
) -> tuple[list[int], list[int]]:
    """Keep a recent contiguous suffix and add whole older units by evidence score.

    Return chronological keep indices and the older evidence indices within those
    indices. Spend any unused history budget by growing the recent suffix.
    A history budget of zero gives the matched full-prefill FIFO control.
    """
    history_tokens = min(content_tokens, history_tokens)
    recent_start, remaining = _fit_recent_suffix(lengths, content_tokens - history_tokens)

    candidate_indices = (
        sorted(range(recent_start), key=lambda index: (-scores[index], -index)) if history_tokens else []
    )
    evidence = set()
    for index in candidate_indices:
        cost = lengths[index]
        if scores[index] > 0 and cost <= history_tokens:
            evidence.add(index)
            history_tokens -= cost

    remaining += history_tokens
    while recent_start > 0:
        index = recent_start - 1
        if index in evidence:
            evidence.remove(index)
        elif lengths[index] <= remaining:
            remaining -= lengths[index]
        else:
            break
        recent_start = index
    return sorted(evidence) + list(range(recent_start, len(lengths))), sorted(evidence)


def select_retrieval_window(
    units: list[dict[str, Any]], lengths: list[int], content_tokens: int, history_tokens: int
) -> tuple[list[int], list[dict[str, Any]]]:
    keep, historical = select_streamov_units(
        lengths, [unit.get("evidence_score", 0.0) for unit in units], content_tokens, history_tokens
    )
    evidence = set(historical)
    return keep, [{**units[index], "historical": index in evidence} for index in keep]


def plan_retrieval(
    units: list[dict[str, Any]],
    archive: dict[int, dict[str, Any]],
    *,
    projected_len: int,
    high: int,
    low: int,
    history_budget: int,
    relevance: Sequence[tuple[int, float | None, float | None]],
    restore_opening: bool,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[str, object] | None]:
    """Plan a new active window and host cache from the same source snapshot."""
    lengths = [unit["length"] for unit in units]
    original_tokens = sum(lengths)
    content_tokens = max(0, low - (projected_len - original_tokens))
    retained = units
    if projected_len > high:
        _, retained = select_retrieval_window(units, lengths, content_tokens, history_budget)
    if relevance:
        recent_start, _ = _fit_recent_suffix(lengths, max(0, content_tokens - history_budget))
        candidates = update_routed_archive(
            units,
            units[recent_start:],
            archive,
            keep={seq for seq, *_ in relevance},
        )
        if candidates:
            retained = rerank_routed_history(
                reserve_routed_history(retained, history_budget),
                candidates,
                relevance,
                restore_opening=restore_opening,
            )

    def shape(rows):
        return [(row["append_seq"], row["length"], row.get("route", "av")) for row in rows]

    if retained is units or shape(retained) == shape(units):
        return retained, archive, None
    positions = {unit["append_seq"]: index for index, unit in enumerate(units)}
    next_archive = update_routed_archive(units, retained, archive)
    layout = []
    for unit in retained:
        seq = unit["append_seq"]
        index = positions.get(seq)
        route = unit.get("route", "av")
        if index is not None and units[index].get("route", "av") == route:
            layout.append((index, 0, 0, unit["length"]))
            continue
        source = -seq if seq in archive else positions[seq]
        vision, audio = unit.get("modality_costs", (0, 0))
        start, count = {"vision": (1 + vision, audio), "audio": (1, vision), "av": (0, 0)}[route]
        layout.append((source, start, count, unit["length"]))
    return (
        retained,
        next_archive,
        {
            "retrieval_keep": layout,
            "retrieval_archive": [(seq, -seq if seq in archive else positions[seq]) for seq in next_archive],
            "retrieval_query": bool(relevance),
            "retrieval_history": [
                (unit["append_seq"], unit.get("route", "av"), unit["length"])
                for unit in retained
                if unit.get("historical")
            ],
        },
    )
