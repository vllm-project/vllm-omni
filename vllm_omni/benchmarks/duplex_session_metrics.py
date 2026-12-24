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
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from vllm_omni.metrics.definitions import compute_audio_rtf

if TYPE_CHECKING:
    from vllm_omni.clients.duplex import EventCollector

DUPLEX_METRICS_FILENAME = "duplex_metrics.json"

_REQUEST_MEASUREMENT_ORIGIN = {
    "tpot": "Stage-0 engine mean time per output token",
    "rtf": "response.created client receive to last audio packet divided by emitted audio duration",
}

#: Per-response latencies exported as flat ``mean_/median_/p99_<name>`` keys,
#: the shape perf baselines read (like ``mean_ttft_ms``). Every response
#: counts once, however many responses its session had.
#: ``(row field, flatten name, console label, summary digits, print unit)``.
DUPLEX_RESPONSE_LATENCY_FIELDS = (
    ("ttft_ms", "duplex_response_ttft_ms", "server TTFT", 3, "ms"),
    ("ttfp_ms", "duplex_response_ttfp_ms", "server TTFP", 3, "ms"),
    ("client_ttfp_ms", "duplex_client_ttfp_ms", "client append TTFP", 3, "ms"),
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


def apply_session_stats_to_request_metrics(
    request_metrics: Sequence[dict[str, object]],
    session_stats: Mapping[str, object] | None,
) -> None:
    """Copy RFC #8325 turn fields onto request rows that share a ``response_id``.

    No-op when ``session_stats`` is omitted (server did not collect, or the
    client never asked). Same keys as the Seed-TTS probe's ``turn_session_stats``.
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
            }
        )


#: Per-chunk latencies pooled over every session's final turns, exported as
#: ``num_/mean_/median_/p99_<name>`` keys like the per-response ones.
#: ``(row field, flatten name, console label)``.
DUPLEX_CHUNK_LATENCY_FIELDS = (
    ("in_engine_ms", "duplex_chunk_in_engine_ms", "chunk in-engine time"),
    ("queue_ms", "duplex_chunk_queue_ms", "chunk queue time"),
)


def session_stats_chunk_metrics(session_stats: Mapping[str, object] | None) -> list[dict[str, object]]:
    """One row per chunk of the snapshot's final turns, in submission order.

    ``in_engine_ms`` is the chunk's ``[submitted_ns, done_ns]`` interval and
    ``queue_ms`` the wait from submission to its first stage span.
    ``input_period_ms`` is the session's median gap between chunk submissions:
    with real-time input that is the unit period (about 1 s for MiniCPM-o on
    Omni-DuplexEval), and an occasional extra append right behind a unit, such as
    a camera frame sent on its own, does not move it. ``overrun`` is whether the
    chunk spent longer than one period in the engine, so the units behind it had
    to wait; a session's last chunk is flagged the same way. For turn-commit
    plugins a chunk is a whole turn and the period is the gap between turns.
    A chunk with no stage span has no engine time, and a
    session with one chunk has no period: those fields are ``None``. Chunks of
    turns that get no numbers from :func:`session_stats_turn_metrics` (not final,
    or an audio turn missing a stage's spans) are left out, but their
    submissions still count for the period.
    """
    if session_stats is None or not isinstance(turns := session_stats.get("turns"), list):
        return []
    stages = session_stats.get("stages")
    stage_ids = (
        [stage["stage_id"] for stage in stages if isinstance(stage, Mapping)] if isinstance(stages, list) else None
    )
    submitted: list[int] = []
    final_chunks: list[tuple[int, Mapping[str, object], Mapping[str, object]]] = []
    for turn in turns:
        if not isinstance(turn, Mapping) or not isinstance(chunks := turn.get("chunks"), list):
            continue
        final = session_stats_turn_metrics(turn, stage_ids=stage_ids)["final"] is True
        for chunk in chunks:
            if isinstance(chunk, Mapping) and isinstance(submitted_ns := chunk.get("submitted_ns"), int):
                submitted.append(submitted_ns)
                if final:
                    final_chunks.append((submitted_ns, turn, chunk))
    submitted.sort()
    gaps = [later - earlier for earlier, later in zip(submitted, submitted[1:])]
    period_ns = statistics.median(gaps) if gaps else None
    rows: list[dict[str, object]] = []
    for submitted_ns, turn, chunk in sorted(final_chunks, key=lambda item: item[0]):
        done_ns = chunk.get("done_ns")
        if not isinstance(done_ns, int):  # a final turn's chunks all have one
            continue
        in_engine_ns = done_ns - submitted_ns
        starts = [
            int(span[0])
            for work in chunk.get("stage_work") or ()
            if isinstance(work, Mapping)
            for span in work.get("spans") or ()
        ]
        rows.append(
            {
                "epoch": turn.get("epoch"),
                "turn_id": turn.get("turn_id"),
                "seq": chunk.get("seq"),
                "in_engine_ms": round(in_engine_ns / 1e6, 3) if starts else None,
                "queue_ms": round(max(0, min(starts) - submitted_ns) / 1e6, 3) if starts else None,
                "input_period_ms": round(period_ns / 1e6, 3) if period_ns else None,
                "overrun": in_engine_ns > period_ns if starts and period_ns else None,
            }
        )
    return rows


def _reply_audio_metrics(collector: EventCollector, *, stream_start: float) -> dict[str, dict[str, float | None]]:
    from vllm_omni.clients.duplex import AUDIO_DELTA_TYPES, PCM16_BYTES_PER_SAMPLE, AudioFormat

    pcm = AudioFormat("pcm16", collector.output_sample_rate_hz)
    chunks: dict[str, list[tuple[float, int]]] = {}
    for event, arrived in zip(collector.events, collector.event_received_at_s, strict=True):
        if event.get("type") not in AUDIO_DELTA_TYPES:
            continue
        size = event.get("_client_pcm_bytes")
        if not isinstance(size, int) or size <= 0 or size % PCM16_BYTES_PER_SAMPLE:
            continue
        received = event.get("_client_packet_received_at_s", arrived)
        if isinstance(received, float) and received >= stream_start and (response_id := collector.response_id(event)):
            chunks.setdefault(response_id, []).append((received, size))

    metrics: dict[str, dict[str, float | None]] = {}
    for response_id in collector.response_ids:
        packets = chunks.get(response_id, [])
        metrics[response_id] = {"audio_packet_count": len(packets), "real_time_factor": None}
        if len(packets) < 2:
            continue
        first, last = packets[0][0], packets[-1][0]
        streamed_s = pcm.duration_ms(sum(size for _, size in packets[:-1])) / 1000
        metrics[response_id].update(
            {
                "first_audio_from_stream_start_s": first - stream_start,
                "last_audio_from_stream_start_s": last - stream_start,
                "audio_before_last_packet_s": streamed_s,
                "real_time_factor": (last - first) / streamed_s,
            }
        )
    return metrics


def collect_duplex_session_metrics(
    collector: EventCollector,
    *,
    stream_start: float,
    session_id: str | None,
    session_stats: Mapping[str, object] | None = None,
    stream_response_ids: Sequence[str] | None = None,
    input_duration_s: float | None = None,
    measure_real_time_factor: bool = False,
    real_time_factor_success: bool = True,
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
    reply_audio = _reply_audio_metrics(collector, stream_start=stream_start) if measure_real_time_factor else {}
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
            client_rtf = audio_rtf_from_raw_metric(
                {
                    "audio_generation_ms": raw_metric.get("client_audio_generation_ms"),
                    "audio_duration_ms": raw_metric.get("audio_duration_ms"),
                }
            )
            if client_rtf is not None:
                metric["client_rtf"] = client_rtf
        if measure_real_time_factor:
            metric.update(reply_audio[response_id])
            if not real_time_factor_success:
                metric["real_time_factor"] = None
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
    if chunk_metrics := session_stats_chunk_metrics(session_stats):
        session_metrics["chunk_metrics"] = chunk_metrics
    if measure_real_time_factor:
        statuses = {
            collector.response_id(event): response.get("status", "completed")
            for event in collector.events
            if event.get("type") == "response.done" and isinstance(response := event.get("response"), dict)
        }
        counts = [int(row["audio_packet_count"] or 0) for row in reply_audio.values()]
        session_metrics["real_time_factor_coverage"] = {
            "sessions_attempted": 1,
            "sessions_successful": int(real_time_factor_success),
            "replies": len(counts),
            "zero_pcm": counts.count(0),
            "one_packet": counts.count(1),
            "measured": len(_finite_nonnegative(request_metrics, "real_time_factor")),
            "excluded_failed_session": sum(count >= 2 for count in counts) if not real_time_factor_success else 0,
            "interrupted": sum(statuses.get(rid) == "cancelled" for rid in reply_audio),
            "unfinished": sum(rid not in statuses for rid in reply_audio),
        }
    from vllm_omni.clients.duplex import distribution_summary

    if (summary := distribution_summary(_finite_nonnegative(request_metrics, "client_ttfp_ms"))) is not None:
        session_metrics["client_ttfp_ms"] = summary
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


def duplex_response_latency_metrics(request_metrics: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Flatten per-response latencies into ``num_/mean_/median_/p99_<name>`` keys."""
    from vllm_omni.clients.duplex import distribution_summary

    result: dict[str, object] = {}
    for field, name, _label, digits, _unit in DUPLEX_RESPONSE_LATENCY_FIELDS:
        summary = distribution_summary(_finite_nonnegative(request_metrics, field), digits=digits)
        if summary is None:
            continue
        result[f"num_{name}_samples"] = summary["count"]
        result[f"mean_{name}"] = summary["mean"]
        result[f"median_{name}"] = summary["p50"]
        result[f"p99_{name}"] = summary["p99"]
    if any("real_time_factor" in row for row in request_metrics):
        import numpy as np

        values = _finite_nonnegative(request_metrics, "real_time_factor")
        percentiles = np.percentile(values, [50, 90, 99]).tolist() if values else [None, None, None]
        result["real_time_factor"] = {
            "count": len(values),
            "p50": percentiles[0],
            "p90": percentiles[1],
            "p99": percentiles[2],
            "max": max(values, default=None),
        }
    return result


def _real_time_factor_coverage(session_metrics: Sequence[Mapping[str, object]]) -> dict[str, object]:
    counts: dict[str, int] = {}
    for session in session_metrics:
        coverage = session.get("real_time_factor_coverage")
        if isinstance(coverage, dict):
            for key, value in coverage.items():
                counts[key] = counts.get(key, 0) + value
    if not counts:
        return {}
    result: dict[str, object] = {"real_time_factor_coverage": counts}
    if not counts["measured"]:
        result["real_time_factor"] = {"count": 0, "p50": None, "p90": None, "p99": None, "max": None}
    return result


def print_duplex_response_latency_metrics(metrics: Mapping[str, object]) -> None:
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
    factor = metrics.get("real_time_factor")
    if isinstance(factor, dict) and factor["p90"] is not None:
        print(f"Audio Delivery RTF P90: {factor['p90']:.4f} ({factor['count']} replies)")
    print("=" * 50)


def duplex_chunk_metrics(session_metrics: Sequence[Mapping[str, object]]) -> dict[str, float | int]:
    """Pool every session's ``chunk_metrics`` into flat chunk latency keys and the overrun ratio."""
    from vllm_omni.clients.duplex import distribution_summary

    rows = [
        row
        for metric in session_metrics
        if isinstance(chunks := metric.get("chunk_metrics"), list)
        for row in chunks
        if isinstance(row, Mapping)
    ]
    result: dict[str, float | int] = {}
    for field, name, _label in DUPLEX_CHUNK_LATENCY_FIELDS:
        summary = distribution_summary(_finite_nonnegative(rows, field))
        if summary is None:
            continue
        result[f"num_{name}_samples"] = summary["count"]
        result[f"mean_{name}"] = summary["mean"]
        result[f"median_{name}"] = summary["p50"]
        result[f"p99_{name}"] = summary["p99"]
    overruns = [row["overrun"] for row in rows if isinstance(row.get("overrun"), bool)]
    if overruns:
        result["num_duplex_chunk_overrun_samples"] = len(overruns)
        result["duplex_chunk_overrun_ratio"] = round(sum(overruns) / len(overruns), 6)
    return result


def print_duplex_chunk_metrics(metrics: Mapping[str, float | int]) -> None:
    """Print the per-chunk block of a benchmark summary."""
    if not metrics:
        return
    print("{s:{c}^{n}}".format(s=" Duplex Per-Chunk Latency ", n=50, c="="))
    for _field, name, label in DUPLEX_CHUNK_LATENCY_FIELDS:
        if f"mean_{name}" not in metrics:
            continue
        for stat, title in (("mean", "Mean"), ("median", "Median"), ("p99", "P99")):
            print("{:<40} {:<10.2f}".format(f"{title} {label} (ms):", metrics[f"{stat}_{name}"]))
    if "duplex_chunk_overrun_ratio" in metrics:
        print("{:<40} {:<10.6f}".format("Chunk overrun ratio:", metrics["duplex_chunk_overrun_ratio"]))
    print("=" * 50)


def failed_unit_metrics(expected: int) -> dict[str, object]:
    return {
        "unit_lags_s": [],
        "units_expected": expected,
        "units_completed": 0,
        "units_on_time": 0,
        "units_missed": expected,
        "sessions_failed": 1,
    }


def _wall_clock_lags(
    collector: EventCollector, expected: int, period_ms: int, packet_ms: int, clip_end_us: int
) -> tuple[list[float], int]:
    """Map client audio time to the last packet needed to run each model unit."""
    seen: set[int] = set()
    lags = []
    errors = 0
    for event, arrived in zip(collector.events, collector.event_received_at_s, strict=True):
        if event.get("type") != "input_audio_buffer.unit_done" or event.get("decision") not in {"listen", "speak"}:
            continue
        end_us = event.get("audio_end_us")
        if not isinstance(end_us, int) or end_us <= 0:
            errors += 1
            continue
        # Drain silence can land in the same unit as a discarded partial tail.
        # Bound the receipt before indexing sends, which also include drain packets.
        if end_us > clip_end_us:
            continue
        number = (end_us - 1) // (period_ms * 1000)
        if number >= expected or number in seen:
            continue
        seen.add(number)
        packet = (end_us - 1) // (packet_ms * 1000)
        if packet >= len(collector.client_appends):
            errors += 1
            continue
        ready = collector.client_appends[packet]["sent_at_s"]
        if end_us % (period_ms * 1000):
            if number != expected - 1 or end_us != clip_end_us or collector.commit_sent_at_s is None:
                errors += 1
                continue
            ready = max(ready, collector.commit_sent_at_s)
        if arrived < ready:
            errors += 1
            continue
        lags.append(arrived - ready)
    return lags, errors


def _input_clock_lags(collector: EventCollector, expected: int, period_ms: int) -> list[float]:
    lags: dict[int, float] = {}
    for event, arrived in zip(collector.events, collector.event_received_at_s, strict=True):
        if event.get("type") != "input_audio_buffer.processed":
            continue
        units = event.get("units")
        if not isinstance(units, list):
            continue
        for unit in units:
            if unit.get("decision") not in {"listen", "speak"}:
                continue
            number, remainder = divmod(unit["end_ms"], period_ms)
            if remainder or not 1 <= number <= expected or number in lags:
                continue
            if number <= len(collector.client_appends):
                lag = arrived - collector.client_appends[number - 1]["sent_at_s"]
                if lag >= 0:
                    lags[number] = lag
    return list(lags.values())


def collect_unit_metrics(
    collector: EventCollector,
    *,
    expected: int,
    period_ms: int,
    success: bool,
    packet_ms: int | None = None,
    clip_end_us: int | None = None,
) -> dict[str, object]:
    """Measure from the last required send to unit completion on the same client clock."""
    if not success:
        return failed_unit_metrics(expected)
    timing_errors = 0
    if packet_ms is None:
        lags = _input_clock_lags(collector, expected, period_ms)
    else:
        if clip_end_us is None:
            raise ValueError("Wall-clock unit metrics require the transmitted clip end")
        lags, timing_errors = _wall_clock_lags(collector, expected, period_ms, packet_ms, clip_end_us)
    missed = expected - len(lags) + sum(lag > period_ms / 1000 for lag in lags)
    return {
        "unit_lags_s": lags,
        **({"unit_timing_errors": timing_errors} if timing_errors else {}),
        "units_expected": expected,
        "units_completed": len(lags),
        "units_on_time": expected - missed,
        "units_missed": missed,
        "sessions_failed": 0,
    }


def _unit_summary(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    import numpy as np

    values = [lag for row in rows if isinstance(lags := row.get("unit_lags_s"), list) for lag in lags]
    expected = sum(n for row in rows if isinstance(n := row.get("units_expected"), int))
    missed = sum(n for row in rows if isinstance(n := row.get("units_missed"), int))
    errors = sum(n for row in rows if isinstance(n := row.get("unit_timing_errors"), int))
    return {
        **({"unit_timing_errors": errors} if errors else {}),
        "unit_lag_s": {
            "count": len(values),
            **{f"p{p}": float(np.percentile(values, p)) if values else None for p in (50, 90, 99)},
            "max": max(values, default=None),
        },
        "units_expected": expected,
        "units_completed": len(values),
        "units_on_time": expected - missed,
        "units_missed": missed,
        "sessions_failed": sum(row.get("sessions_failed") == 1 for row in rows),
        "unit_miss_rate": missed / expected if expected else None,
    }


def duplex_stream_metrics(session_metrics: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Summarize finite, non-negative per-session ``stream_*`` values."""
    from vllm_omni.clients.duplex import distribution_summary

    result: dict[str, object] = {}
    if any("units_expected" in row for row in session_metrics):
        result.update(_unit_summary(session_metrics))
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
    result.update(_real_time_factor_coverage(session_metrics))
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
    report.update(duplex_chunk_metrics(session_metrics))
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
    *,
    replaced_sessions: Sequence[Mapping[str, object]] = (),
) -> list[dict[str, object]]:
    """Replace existing rows that share an incoming ``(split, sample_id)``.

    Incoming rows without a key are appended. Existing rows without a key are
    kept because they cannot be matched.
    """
    # A rerun may be silent and have a session row but no replacement replies.
    incoming_keys = {
        key for rows in (incoming, replaced_sessions) for row in rows if (key := sample_metric_key(row)) is not None
    }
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
        request_metrics=merge_metric_rows(previous_requests, request_metrics, replaced_sessions=session_metrics),
        session_metrics=merge_metric_rows(previous_sessions, session_metrics),
    )
