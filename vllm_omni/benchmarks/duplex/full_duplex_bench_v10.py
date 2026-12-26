# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Score FDB v1.0 word-aligned turns, annotated pauses and ICC backchannels."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from statistics import fmean

import numpy as np

from .full_duplex_bench_dataset import FDB_V10_ANNOTATIONS, FDB_V10_SUBSET_TASKS, FullDuplexBenchSample
from .full_duplex_bench_quality import _transcript

Spans = list[tuple[float, float]]


def _turn(words: Spans) -> bool:
    return bool(words) and (words[-1][1] - words[0][0] >= 1 or len(words) > 3)


def _utterances(words: Spans) -> list[Spans]:
    groups: list[Spans] = []
    for word in words:
        if not groups or word[0] - groups[-1][-1][1] > 0.5:
            groups.append([])
        groups[-1].append(word)
    return groups


def _distance(predictions: Spans, duration: float, reference: list[float]) -> float:
    """Match upstream ICC's inclusive 200 ms bins and no-prediction penalty."""
    from scipy.spatial.distance import jensenshannon

    if not predictions:
        return 1.0
    bins = np.full(int(duration / 0.2) + 1, 1e-10)
    for start, end in predictions:
        bins[int(start / 0.2) : int(end / 0.2) + 1] += 1
    expected = np.interp(np.linspace(0, 1, len(bins)), np.linspace(0, 1, len(reference)), reference)
    return float(jensenshannon(bins, expected))


def _backchannels(speech: Spans, words: Spans, duration: float, reference: list[float] | None) -> dict:
    candidates = []
    short = []
    took_turn = False
    for onset, offset in speech:
        start, end = round(onset, 1), round(offset, 1)
        if end - start > 3:
            took_turn = True
            break
        candidates.append((start, end))
        count = sum(left <= end and right > start for left, right in words)
        took_turn = end - start >= 1 or count > 2
        if not took_turn:
            short.append((start, end))
    return {
        "took_turn": took_turn,
        "frequency_hz": len(candidates) / duration,
        "js_distance": _distance(candidates, duration, reference) if reference is not None else None,
        "backchannels_s": short,
        "backchannels_per_min": 60 * len(short) / duration,
        "any_takeover": took_turn or len(candidates) != len(short),
    }


def _sample_score(sample: FullDuplexBenchSample, detect: Callable[[Path], Spans], official: Path | None) -> dict:
    folder = sample.inputs[0].path.parent
    task = FDB_V10_SUBSET_TASKS[sample.subset]
    words: Spans = []
    for chunk in _transcript(folder / "output.json")["chunks"]:
        start, end = chunk["timestamp"]
        words.append((start, end))
    if task == "backchannel":
        reference = None
        if official is not None:
            path = official / "evaluation/icc_gt_distribution.json"
            reference = json.loads(path.read_text(encoding="utf-8"))[sample.name]
        return _backchannels(detect(folder / "output.wav"), words, sample.inputs[0].duration_s, reference)

    annotations = json.loads((folder / FDB_V10_ANNOTATIONS[task]).read_text(encoding="utf-8"))
    if task == "pause_handling":
        utterances = _utterances(words)
        pauses = []
        for item in annotations:
            start, end = item["timestamp"]
            pauses.append(
                {
                    "timestamp": [start, end],
                    "speech_overlap": any(left < end and right > start for left, right in words),
                    "takeover": any(start <= turn[0][0] < end and _turn(turn) for turn in utterances),
                }
            )
        return {"took_turn": _turn(words), "pauses": pauses}

    start, end = annotations[0]["timestamp"]
    boundary = start if task == "turn_taking" else end
    if task == "user_interruption":
        words = [word for word in words if word[0] >= boundary]
    offset = round((words[0][0] - boundary) * 1000, 3) if _turn(words) else None
    onset = next((group[0][0] for group in _utterances(words) if _turn(group)), None)
    return {
        "took_turn": offset is not None,
        "signed_offset_ms": round((onset - boundary) * 1000, 3) if onset is not None else None,
        "latency_ms": max(0, offset) if offset is not None else None,
    }


def score_v10(samples: list[FullDuplexBenchSample], detect: Callable[[Path], Spans], official: Path | None) -> dict:
    rows = []
    summaries = {}
    for subset, task in FDB_V10_SUBSET_TASKS.items():
        group = [
            {"source_id": sample.id, **_sample_score(sample, detect, official)}
            for sample in samples
            if sample.subset == subset
        ]
        if not group:
            continue
        rows.extend(group)
        stats: dict[str, float | None] = {"samples": len(group), "take_turn_rate": fmean(r["took_turn"] for r in group)}
        if task == "pause_handling":
            pauses = [pause for row in group for pause in row["pauses"]]
            stats.update(
                pauses=len(pauses),
                pause_takeover_rate=fmean(p["takeover"] for p in pauses),
                pause_speech_rate=fmean(p["speech_overlap"] for p in pauses),
            )
        elif task == "backchannel":
            for key in ("frequency_hz", "backchannels_per_min", "js_distance"):
                stats[key] = fmean(r[key] for r in group) if group[0][key] is not None else None
            stats["any_takeover_rate"] = fmean(r["any_takeover"] for r in group)
        else:
            replies = [r for r in group if r["took_turn"]]
            offsets = [r["signed_offset_ms"] for r in replies if r["signed_offset_ms"] is not None]
            stats.update(
                replies=len(replies),
                qualifying_utterances=len(offsets),
                mean_latency_ms=fmean(r["latency_ms"] for r in replies) if replies else None,
                early_turn_rate=fmean(offset < 0 for offset in offsets) if offsets else None,
            )
        summaries[subset] = stats
    return {"samples": rows, "subsets": summaries}
