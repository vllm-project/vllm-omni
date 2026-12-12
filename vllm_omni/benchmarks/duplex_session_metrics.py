# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Assemble duplex serve metrics from a public EventCollector.

This module does not instrument the server. It reads the same
``EventCollector.timing_summary`` / ``global_timing_summary`` surfaces that
OmniInteract already uses, derives RTF with ``compute_audio_rtf``, and folds
per-session ``stream_*`` values into a run-level report.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vllm_omni.metrics.definitions import compute_audio_rtf

if TYPE_CHECKING:
    from vllm_omni.clients.duplex import EventCollector

DUPLEX_METRICS_FILENAME = "duplex_metrics.json"

_REQUEST_MEASUREMENT_ORIGIN = {
    "tpot": "Stage-0 engine mean time per output token",
    "rtf": "response.created client receive to last audio packet divided by emitted audio duration",
}
_CLIENT_MEASUREMENT_ORIGIN = {
    "client_ttft": (
        "response.created client receive to first non-empty text delta; includes server prompt preparation "
        "and engine submission when they follow response creation, as in Qwen3-Omni"
    ),
}
_TEXT_DELTA_TYPES = frozenset(
    {"response.output_audio_transcript.delta", "response.output_text.delta", "response.text.delta"}
)

#: Per-response latencies exported as flat ``mean_/median_/p99_<name>`` keys,
#: the shape perf baselines read (like ``mean_ttft_ms``). Every response
#: counts once, however many responses its session had.
#: ``(row field, flatten name, console label, summary digits, print unit)``.
DUPLEX_RESPONSE_LATENCY_FIELDS = (
    ("ttft_ms", "duplex_response_ttft_ms", "server TTFT", 3, "ms"),
    ("ttfp_ms", "duplex_response_ttfp_ms", "server TTFP", 3, "ms"),
    ("client_ttft_ms", "duplex_client_ttft_ms", "client TTFT", 3, "ms"),
    ("client_ttfp_ms", "duplex_client_ttfp_ms", "client append TTFP", 3, "ms"),
    ("stats_ttfp_ms", "duplex_stats_ttfp_ms", "stats speak-open TTFP", 3, "ms"),
    ("client_rtf", "duplex_client_rtf", "client append RTF", 6, ""),
    ("busy_rtf", "duplex_busy_rtf", "busy RTF", 6, ""),
    ("stall_ratio", "duplex_stall_ratio", "stall ratio", 6, ""),
)
_STREAM_MEASUREMENT_ORIGIN = {
    "ttft": "input stream start to first non-empty text delta",
    "ttfp": "input stream start to first audio packet",
    "rtf": (
        "input stream start-to-last-audio receive time divided by total emitted audio duration; "
        "includes concurrent realtime input"
    ),
}
_STREAM_PROCESSING_RTF_ORIGIN = (
    "input stream start-to-last-audio receive time divided by input audio duration, with input sent "
    "unpaced (as fast as possible); below 1 is faster than real time"
)


@dataclass(frozen=True)
class DuplexSessionMetricBundle:
    """One session's request rows plus the session/stream summary."""

    request_metrics: list[dict[str, object]]
    session_metrics: dict[str, object]
    output_tokens: int


def audio_rtf_from_raw_metric(raw_metric: Mapping[str, object]) -> float | None:
    """Derive audio RTF from client-reported generation and duration milliseconds."""
    generation_ms = raw_metric.get("audio_generation_ms")
    duration_ms = raw_metric.get("audio_duration_ms")
    if not isinstance(generation_ms, int | float) or not isinstance(duration_ms, int | float) or duration_ms <= 0:
        return None
    return round(compute_audio_rtf(float(generation_ms) / 1000.0, float(duration_ms) / 1000.0), 6)


def union_ns(spans: Sequence[Sequence[int]]) -> int:
    """Length of the union of ``[start_ns, duration_ns]`` intervals; overlap counts once."""
    total = 0
    cur_start: int | None = None
    cur_end = 0
    for start, duration in sorted((int(span[0]), int(span[1])) for span in spans):
        end = start + duration
        if cur_start is None or start > cur_end:
            if cur_start is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    return total + (0 if cur_start is None else cur_end - cur_start)


def turn_is_final(turn: Mapping[str, object]) -> bool:
    """Whether the server marked the turn final: its work and measurements have drained."""
    chunks = turn.get("chunks")
    return (
        turn.get("final") is True
        and isinstance(chunks, list)
        and all(isinstance(chunk, Mapping) and isinstance(chunk.get("done_ns"), int) for chunk in chunks)
    )


def session_stats_turn_metrics(
    turn: Mapping[str, object],
    *,
    stage_ids: Sequence[int] | None = None,
) -> dict[str, object]:
    """Busy RTF and stall ratio of one ``session.stats`` turn (RFC #8325 §1.3).

    ``busy RTF = G / A``: ``G`` is the union of every stage's work spans over all
    of the turn's chunks, ``A`` the audio the turn emitted (``turn["audio"]``). The stall time
    ``W - G`` is the part of the turn span ``W`` (the union of each chunk's
    ``[submitted_ns, done_ns]``) in which no stage worked on the turn. A turn
    that is not final yet returns ``{"final": False}`` and no numbers: a queued
    chunk has no spans, and counting it anyway would hide its wait.

    With ``stage_ids`` (the snapshot's stages), a final turn that emitted audio
    but has no spans from one of them also gets no numbers; ``missing_stage_ids``
    names them. Busy RTF without a stage's work would read low, e.g. when the
    chunk id cannot reach that stage.
    """
    chunks = turn.get("chunks")
    if not turn_is_final(turn) or not isinstance(chunks, list):
        return {"final": False, "epoch": turn.get("epoch"), "turn_id": turn.get("turn_id")}
    audio = turn.get("audio")
    if stage_ids is not None and isinstance(audio, list) and audio:
        reported = {
            work.get("stage_id") for chunk in chunks for work in chunk.get("stage_work") or () if work.get("spans")
        }
        if missing := sorted(set(stage_ids) - reported):
            return {
                "final": False,
                "epoch": turn.get("epoch"),
                "turn_id": turn.get("turn_id"),
                "missing_stage_ids": missing,
            }
    all_spans: list[Sequence[int]] = []
    in_engine: list[tuple[int, int]] = []
    for chunk in chunks:
        for work in chunk.get("stage_work") or ():
            all_spans.extend(work.get("spans") or ())
        submitted_ns = int(chunk["submitted_ns"])
        in_engine.append((submitted_ns, int(chunk["done_ns"]) - submitted_ns))
    audio_ms = sum(float(piece.get("duration_ms") or 0.0) for piece in audio) if isinstance(audio, list) else 0.0
    generation_ms = union_ns(all_spans) / 1e6
    turn_span_ms = union_ns(in_engine) / 1e6
    stall_ms = max(0.0, turn_span_ms - generation_ms)
    return {
        "final": True,
        "epoch": turn.get("epoch"),
        "turn_id": turn.get("turn_id"),
        "status": turn.get("status"),
        "generation_ms": round(generation_ms, 3),
        "audio_ms": round(audio_ms, 3),
        "turn_span_ms": round(turn_span_ms, 3),
        "stall_ms": round(stall_ms, 3),
        "busy_rtf": round(generation_ms / audio_ms, 6) if audio_ms > 0 else None,
        "stall_ratio": round(stall_ms / audio_ms, 6) if audio_ms > 0 else None,
    }


def session_stats_speak_open_ttfp_ms(
    turns: Sequence[object],
    response_id: str,
    *,
    audio_stage_id: int | None,
) -> float | None:
    """Milliseconds from ``response_id``'s speak-open chunk to its first audio piece.

    The speak-open chunk is the epoch's earliest chunk whose work on ``audio_stage_id`` starts after
    the previous response's audio and before this response's first audio piece. None unless the
    response is listed in exactly one turn, which is final and bound to it alone. Chunks are handled
    in order, so a chunk submitted before the last one that worked for earlier audio cannot open this
    response: the key is also None when the candidate itself worked for earlier audio, or when the
    real speak-open chunk's work may have been dropped as a late span (see ``_late_spans_may_hold``).
    """
    bound = [t for t in turns if isinstance(t, Mapping) and response_id in (t.get("response_ids") or ())]
    turn = bound[0] if len(bound) == 1 else None
    if audio_stage_id is None or turn is None or not turn_is_final(turn) or turn.get("response_ids") != [response_id]:
        return None
    epoch_turns = [t for t in turns if isinstance(t, Mapping) and t.get("epoch") == turn.get("epoch")]
    pieces = [
        (piece.get("response_id"), int(piece["emitted_ns"]))
        for t in epoch_turns
        for piece in t.get("audio") or ()
        if isinstance(piece, Mapping) and isinstance(piece.get("emitted_ns"), int)
    ]
    first = min((ns for rid, ns in pieces if rid == response_id), default=None)
    if first is None:
        return None
    previous = max((ns for rid, ns in pieces if rid != response_id and ns < first), default=None)
    chunks = [
        (int(chunk["submitted_ns"]), _stage_work_starts(chunk, audio_stage_id))
        for t in epoch_turns
        for chunk in t.get("chunks") or ()
        if isinstance(chunk, Mapping) and isinstance(chunk.get("submitted_ns"), int)
    ]
    opened = [
        submitted
        for submitted, starts in chunks
        if any((previous is None or start > previous) and start < first for start in starts)
    ]
    last_earlier_audio_chunk_ns = max(
        (submitted for submitted, starts in chunks if previous is not None and any(s <= previous for s in starts)),
        default=None,
    )
    if not opened or (last_earlier_audio_chunk_ns is not None and min(opened) <= last_earlier_audio_chunk_ns):
        return None
    if any(
        _late_spans_may_hold(t, audio_stage_id, after_ns=last_earlier_audio_chunk_ns, before_ns=min(opened))
        for t in epoch_turns
    ):
        return None
    return round((first - min(opened)) / 1e6, 3)


def _stage_work_starts(chunk: Mapping[str, Any], stage_id: int) -> list[int]:
    """Start times of ``chunk``'s spans on ``stage_id``."""
    return [
        int(span[0])
        for work in chunk.get("stage_work") or ()
        if isinstance(work, Mapping) and work.get("stage_id") == stage_id
        for span in work.get("spans") or ()
    ]


def _late_spans_may_hold(turn: Mapping[str, Any], audio_stage_id: int, *, after_ns: int | None, before_ns: int) -> bool:
    """Whether ``turn`` dropped spans that could be the speak-open work of a chunk submitted in between.

    A final turn counts spans that arrive after it became final in ``late_spans`` instead of keeping
    them. Its chunks after the last one with ``audio_stage_id`` work show no such work; one submitted
    after ``after_ns`` and before the candidate (``before_ns``) may be the real speak-open chunk.
    """
    late = turn.get("late_spans")
    if not turn.get("final") or not isinstance(late, int) or late <= 0:
        return False
    chunks = sorted(
        (c for c in turn.get("chunks") or () if isinstance(c, Mapping) and isinstance(c.get("submitted_ns"), int)),
        key=lambda c: int(c["submitted_ns"]),
    )
    worked = [index for index, chunk in enumerate(chunks) if _stage_work_starts(chunk, audio_stage_id)]
    trailing = chunks[worked[-1] + 1 :] if worked else chunks
    return any(
        (after_ns is None or int(chunk["submitted_ns"]) > after_ns) and int(chunk["submitted_ns"]) < before_ns
        for chunk in trailing
    )


def apply_session_stats_to_request_metrics(
    request_metrics: Sequence[dict[str, object]],
    session_stats: Mapping[str, object] | None,
) -> None:
    """Copy RFC #8325 turn fields onto request rows that share a ``response_id``.

    ``stats_ttfp_ms`` is derived from every turn of the response's epoch.

    No-op when ``session_stats`` is omitted (server did not collect, or the
    client never asked).
    """
    if session_stats is None:
        return
    turns = session_stats.get("turns")
    if not isinstance(turns, list):
        return
    stages = session_stats.get("stages")
    stage_ids = (
        [stage["stage_id"] for stage in stages if isinstance(stage, Mapping)] if isinstance(stages, list) else None
    )
    by_response: dict[str, Mapping[str, object]] = {}
    for turn in turns:
        if not isinstance(turn, Mapping):
            continue
        for response_id in turn.get("response_ids") or ():
            if isinstance(response_id, str):
                by_response[response_id] = turn
    for metric in request_metrics:
        response_id = metric.get("response_id")
        if not isinstance(response_id, str):
            continue
        turn = by_response.get(response_id)
        derived = session_stats_turn_metrics(turn, stage_ids=stage_ids) if turn is not None else {"final": False}
        chunks = turn.get("chunks") if turn is not None else None
        reported_stage_ids = sorted(
            {
                work["stage_id"]
                for chunk in (chunks if isinstance(chunks, list) else ())
                if isinstance(chunk, Mapping)
                for work in chunk.get("stage_work") or ()
                if isinstance(work, Mapping) and work.get("spans") and "stage_id" in work
            }
        )
        metric.update(
            {
                "busy_rtf": derived.get("busy_rtf"),
                "stall_ratio": derived.get("stall_ratio"),
                "server_generation_ms": derived.get("generation_ms"),
                "server_turn_span_ms": derived.get("turn_span_ms"),
                "server_stall_ms": derived.get("stall_ms"),
                "server_audio_ms": derived.get("audio_ms"),
                "server_stats_final": bool(derived.get("final")),
                "server_missing_stage_ids": derived.get("missing_stage_ids", []),
                "server_stage_ids": reported_stage_ids,
                "stats_ttfp_ms": (
                    session_stats_speak_open_ttfp_ms(turns, response_id, audio_stage_id=max(stage_ids, default=None))
                    if stage_ids is not None
                    else None
                ),
            }
        )


def _client_response_latencies(
    collector: EventCollector,
    response_id: str,
    *,
    after_s: float,
) -> float | None:
    """Client-observed ``response.created`` to first non-empty text, in ms.

    This timer starts when the client learns a response exists. Qwen3-Omni
    creates the response before prompt preparation and engine submission, so
    that work is included. Model-native duplex may create the response only
    with the first output; its earlier preparation is then excluded.
    """
    created_at_s: float | None = None
    first_text_at_s: float | None = None
    for event, received_at_s in zip(collector.events, collector.event_received_at_s, strict=True):
        if received_at_s < after_s or collector.response_id(event) != response_id:
            continue
        event_type = event.get("type")
        if event_type == "response.created":
            created_at_s = received_at_s if created_at_s is None else created_at_s
        elif event_type in _TEXT_DELTA_TYPES and isinstance(event.get("delta"), str) and event["delta"]:
            first_text_at_s = received_at_s if first_text_at_s is None else first_text_at_s
    if created_at_s is None or first_text_at_s is None:
        return None
    return round(max(0.0, first_text_at_s - created_at_s) * 1000.0, 3)


def collect_duplex_session_metrics(
    collector: EventCollector,
    *,
    stream_start: float,
    session_id: str | None,
    session_stats: Mapping[str, object] | None = None,
    stream_response_ids: Sequence[str] | None = None,
    input_duration_s: float | None = None,
) -> DuplexSessionMetricBundle:
    """Build per-response and session/stream metrics for one duplex session.

    ``stream_start`` is the client monotonic time just before input media is
    pushed. Per-response TTFT/TTFP prefer server ``response_request_metrics``
    when present; RTF and the session ``stream_*`` window stay client-receive.
    ``session_stats`` is the raw ``session.stats`` document when the client
    fetched it before close; omitted rows keep client metrics only.
    ``stream_response_ids`` names the output that makes up the stream window
    (default: every response). ``input_duration_s`` is passed only for unpaced
    input and adds ``stream_processing_rtf``.
    """
    from vllm_omni.clients.duplex import summarize_session_request_metrics

    request_metrics: list[dict[str, object]] = []
    output_tokens = 0
    for request_index, response_id in enumerate(collector.response_ids):
        timing = collector.timing_summary(
            after_s=stream_start,
            input_committed_at_s=None,
            response_id=response_id,
            measurement_origin=_REQUEST_MEASUREMENT_ORIGIN,
        )
        raw_metric = timing.get("request_metrics")
        stages = timing.get("stages")
        stage0 = timing.get("stage0_tokens")
        stage_metrics = timing.get("stage_metrics")
        metric: dict[str, object] = {
            "session_id": session_id,
            "request_index": request_index,
            "response_id": response_id,
        }
        if timing.get("output_modality") == "text":
            # Classify the turn even when it ended before any text arrived.
            metric["output_modality"] = "text"
        if isinstance(raw_metric, dict):
            metric.update(raw_metric)
            metric["rtf"] = audio_rtf_from_raw_metric(raw_metric)
            metric["client_ttft_ms"] = _client_response_latencies(collector, response_id, after_s=stream_start)
            origin = metric.get("measurement_origin")
            metric["measurement_origin"] = {
                **(origin if isinstance(origin, dict) else {}),
                "client_ttft": _CLIENT_MEASUREMENT_ORIGIN["client_ttft"],
            }
            client_rtf = audio_rtf_from_raw_metric(
                {
                    "audio_generation_ms": raw_metric.get("client_audio_generation_ms"),
                    "audio_duration_ms": raw_metric.get("audio_duration_ms"),
                }
            )
            if client_rtf is not None:
                metric["client_rtf"] = client_rtf
        copied_stages: dict[str, dict[str, object]] = {}
        if isinstance(stages, dict):
            for stage_id, stage_snapshot in stages.items():
                if isinstance(stage_snapshot, dict):
                    copied_stages[str(stage_id)] = dict(stage_snapshot)
        if copied_stages:
            metric["stages"] = copied_stages
        if isinstance(stage0, dict):
            metric["stage0_tokens"] = dict(stage0)
            output_tokens += int(stage0.get("output_token_count") or 0)
        if isinstance(stage_metrics, dict):
            metric["stage_metrics"] = {
                str(stage_id): dict(snapshot)
                for stage_id, snapshot in stage_metrics.items()
                if isinstance(snapshot, dict)
            }
        if isinstance(raw_metric, dict) or copied_stages or isinstance(stage0, dict) or isinstance(stage_metrics, dict):
            request_metrics.append(metric)
    apply_session_stats_to_request_metrics(request_metrics, session_stats)
    session_metrics = summarize_session_request_metrics(
        request_metrics,
        session_id=session_id,
    )
    from vllm_omni.clients.duplex import distribution_summary

    for field in ("client_ttft_ms", "client_ttfp_ms", "stats_ttfp_ms"):
        if (summary := distribution_summary(_finite_nonnegative(request_metrics, field))) is not None:
            session_metrics[field] = summary
    stream_metrics = collector.global_timing_summary(
        after_s=stream_start,
        window_started_at_s=stream_start,
        response_ids=list(collector.response_ids if stream_response_ids is None else stream_response_ids),
        measurement_origin=(
            _STREAM_MEASUREMENT_ORIGIN
            if input_duration_s is None
            else {**_STREAM_MEASUREMENT_ORIGIN, "processing_rtf": _STREAM_PROCESSING_RTF_ORIGIN}
        ),
    )
    if stream_metrics:
        session_metrics.update(
            {
                "stream_ttft_ms": stream_metrics.get("ttft_ms"),
                "stream_ttfp_ms": stream_metrics.get("ttfp_ms"),
                "stream_rtf": audio_rtf_from_raw_metric(stream_metrics),
                "stream_audio_generation_ms": stream_metrics.get("audio_generation_ms"),
                "stream_audio_duration_ms": stream_metrics.get("audio_duration_ms"),
                "stream_measurement_origin": stream_metrics.get("measurement_origin"),
            }
        )
        if input_duration_s is not None:
            session_metrics["stream_processing_rtf"] = audio_rtf_from_raw_metric(
                {
                    "audio_generation_ms": stream_metrics.get("audio_generation_ms"),
                    "audio_duration_ms": input_duration_s * 1000.0,
                }
            )
    return DuplexSessionMetricBundle(
        request_metrics=request_metrics,
        session_metrics=session_metrics,
        output_tokens=output_tokens,
    )


def _finite_nonnegative(rows: Sequence[Mapping[str, object]], field: str) -> list[float]:
    return [
        float(value)
        for row in rows
        if isinstance((value := row.get(field)), int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    ]


def duplex_response_latency_metrics(request_metrics: Sequence[Mapping[str, object]]) -> dict[str, float | int]:
    """Flatten per-response latencies into ``num_/mean_/median_/p99_<name>`` keys."""
    from vllm_omni.clients.duplex import distribution_summary

    result: dict[str, float | int] = {}
    for field, name, _label, digits, _unit in DUPLEX_RESPONSE_LATENCY_FIELDS:
        summary = distribution_summary(_finite_nonnegative(request_metrics, field), digits=digits)
        if summary is None:
            continue
        result[f"num_{name}_samples"] = summary["count"]
        result[f"mean_{name}"] = summary["mean"]
        result[f"median_{name}"] = summary["p50"]
        result[f"p99_{name}"] = summary["p99"]
    return result


def print_duplex_response_latency_metrics(metrics: Mapping[str, float | int]) -> None:
    """Print the per-response latency block of a benchmark summary."""
    if not metrics:
        return
    print("{s:{c}^{n}}".format(s=" Duplex Per-Response Latency ", n=50, c="="))
    for _field, name, label, digits, unit in DUPLEX_RESPONSE_LATENCY_FIELDS:
        if f"mean_{name}" not in metrics:
            continue
        for stat, title in (("mean", "Mean"), ("median", "Median"), ("p99", "P99")):
            heading = f"{title} {label} ({unit}):" if unit else f"{title} {label}:"
            printed_digits = 2 if unit == "ms" else digits
            print(f"{{:<40}} {{:<10.{printed_digits}f}}".format(heading, metrics[f"{stat}_{name}"]))
    print("=" * 50)


def duplex_stream_metrics(session_metrics: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Summarize finite, non-negative per-session ``stream_*`` values."""
    from vllm_omni.clients.duplex import distribution_summary

    result: dict[str, object] = {}
    for session_key, result_key, digits in (
        ("stream_ttft_ms", "duplex_stream_ttft_ms", 3),
        ("stream_ttfp_ms", "duplex_stream_ttfp_ms", 3),
        ("stream_rtf", "duplex_stream_rtf", 6),
        ("stream_processing_rtf", "duplex_stream_processing_rtf", 6),
    ):
        values = [
            float(value)
            for metric in session_metrics
            if isinstance((value := metric.get(session_key)), int | float)
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
        ]
        summary = distribution_summary(values, digits=digits)
        if summary is not None:
            result[result_key] = summary
    return result


def build_duplex_metrics_report(
    *,
    request_metrics: Sequence[Mapping[str, object]],
    session_metrics: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Flatten this generate run into the ``duplex_metrics.json`` payload."""
    report: dict[str, object] = {
        "duplex_request_metrics": [dict(metric) for metric in request_metrics],
        "duplex_session_metrics": [dict(metric) for metric in session_metrics],
    }
    report.update(duplex_stream_metrics(session_metrics))
    report.update(duplex_response_latency_metrics(request_metrics))
    return report


def sample_metric_key(metric: Mapping[str, object]) -> tuple[str, str] | None:
    """Identity used to merge resume rows: ``(split, sample_id)``."""
    split = metric.get("split")
    sample_id = metric.get("sample_id")
    if isinstance(split, str) and split and isinstance(sample_id, str) and sample_id:
        return (split, sample_id)
    return None


def merge_metric_rows(
    existing: Sequence[Mapping[str, object]],
    incoming: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Replace existing rows that share an incoming ``(split, sample_id)``.

    Incoming rows without a key are appended. Existing rows without a key are
    kept because they cannot be matched.
    """
    incoming_keys = {key for metric in incoming if (key := sample_metric_key(metric)) is not None}
    merged = [dict(metric) for metric in existing if (key := sample_metric_key(metric)) not in incoming_keys]
    merged.extend(dict(metric) for metric in incoming)
    return merged


def read_duplex_metrics_report(path: Path) -> dict[str, object] | None:
    """Load an on-disk report. Missing files return ``None``; corrupt JSON raises."""
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _metric_rows(value: object, *, field_name: str) -> list[Mapping[str, object]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a JSON list")
    rows: list[Mapping[str, object]] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(f"{field_name} entries must be JSON objects")
        rows.append(item)
    return rows


def merge_duplex_metrics_report(
    existing: Mapping[str, object] | None,
    *,
    request_metrics: Sequence[Mapping[str, object]],
    session_metrics: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Merge this run into a previous ``duplex_metrics.json`` payload."""
    previous_requests = _metric_rows(
        None if existing is None else existing.get("duplex_request_metrics"),
        field_name="duplex_request_metrics",
    )
    previous_sessions = _metric_rows(
        None if existing is None else existing.get("duplex_session_metrics"),
        field_name="duplex_session_metrics",
    )
    return build_duplex_metrics_report(
        request_metrics=merge_metric_rows(previous_requests, request_metrics),
        session_metrics=merge_metric_rows(previous_sessions, session_metrics),
    )
