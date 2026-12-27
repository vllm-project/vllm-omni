# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Realtime-video protocol adapter for the shared serving benchmark lifecycle."""

from __future__ import annotations

import argparse
import copy
import math
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeGuard

import aiohttp
from vllm.benchmarks.datasets import SampleRequest
from vllm.benchmarks.lib.endpoint_request_func import RequestFuncInput, RequestFuncOutput
from vllm.benchmarks.serve import TaskType

from vllm_omni.benchmarks.metrics.metrics import calculate_metrics, metric_result_fields, process_one_metric
from vllm_omni.benchmarks.realtime_video.client import (
    SessionResult,
    git_revision,
    realtime_video_url,
    resolve_image_reference,
    run_session,
    save_video,
)
from vllm_omni.benchmarks.realtime_video.metrics import performance_metrics
from vllm_omni.benchmarks.realtime_video.workload import (
    DEFAULT_FLOW_SHIFT,
    DEFAULT_FPS,
    DEFAULT_HEIGHT,
    DEFAULT_PROMPT,
    DEFAULT_SEED,
    DEFAULT_WIDTH,
    Workload,
    aggregate_metrics,
    compute_metrics,
    default_workload,
    load_workload,
    percentile,
    pixel_frames_in_chunk,
    warmup_workload,
)
from vllm_omni.metrics import definitions as defs


@dataclass(frozen=True)
class RealtimeVideoOptions:
    warmup_num_chunks: int | None = None
    warmup_chunks: int = 6
    chunk_slo_ms: float | None = None
    target_fps: float | None = None
    playback_buffer_chunks: int = 1
    first_chunk_timeout: float = 900.0
    chunk_timeout: float = 300.0
    ping_interval: float = 20.0
    print_chunks: bool = False
    save_video: str | None = None
    workload_file: str | None = None
    camera_pattern: str = "forward"
    insecure: bool = False


@dataclass
class RealtimeVideoSampleRequest(SampleRequest):
    workload: Workload | None = None
    options: RealtimeVideoOptions = field(default_factory=RealtimeVideoOptions)


@dataclass
class RealtimeVideoRequestOutput(RequestFuncOutput):
    """A rollout plus native shared observations; durations/gaps use seconds.

    FPS measures frames/second. Video observations do not populate text tokens.
    """

    session_result: SessionResult | None = None
    video_duration: float = 0.0
    video_frames: int = 0
    video_rtf: float = 0.0
    video_ttfc: float | None = None
    video_fps: float | None = None
    video_steady_intervals: list[float] = field(default_factory=list)


def build_serve_args(argv: list[str], *, workload: Workload | None = None) -> argparse.Namespace:
    """Parse the actual serve CLI for programmatic and compatibility callers."""
    from vllm_omni.entrypoints.cli.benchmark.cli_args import preprocess_serve_args
    from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand
    from vllm_omni.utils.tracking_parser import TrackingArgumentParser

    parser = TrackingArgumentParser()
    OmniBenchmarkServingSubcommand.add_cli_args(parser)
    args = parser.parse_args(["--backend", "realtime-video", "--dataset-name", "realtime-video", *argv])
    if workload is not None:
        args.realtime_video_workload = workload
    preprocess_serve_args(args)
    return args


def workload_from_args(args: argparse.Namespace) -> Workload:
    supplied = getattr(args, "realtime_video_workload", None)
    if supplied is not None:
        if not isinstance(supplied, Workload):
            raise TypeError("realtime_video_workload must be a Workload")
        return supplied
    overrides = {
        "width": args.realtime_video_width,
        "height": args.realtime_video_height,
        "fps": args.realtime_video_fps,
        "seed": args.realtime_video_seed,
        "prompt": args.realtime_video_prompt,
        "flow_shift": args.realtime_video_flow_shift,
        "negative_prompt": args.realtime_video_negative_prompt,
    }
    if args.dataset_path is not None:
        return load_workload(
            args.dataset_path,
            image_resolver=lambda value: resolve_image_reference(
                value if args.realtime_video_image is None else args.realtime_video_image
            ),
            overrides=overrides,
        )
    return default_workload(
        image_reference=resolve_image_reference(args.realtime_video_image),
        num_chunks=args.realtime_video_num_chunks,
        camera_pattern=args.realtime_video_camera_pattern,
        prompt=args.realtime_video_prompt if args.realtime_video_prompt is not None else DEFAULT_PROMPT,
        width=args.realtime_video_width if args.realtime_video_width is not None else DEFAULT_WIDTH,
        height=args.realtime_video_height if args.realtime_video_height is not None else DEFAULT_HEIGHT,
        fps=args.realtime_video_fps if args.realtime_video_fps is not None else DEFAULT_FPS,
        seed=args.realtime_video_seed if args.realtime_video_seed is not None else DEFAULT_SEED,
        flow_shift=args.realtime_video_flow_shift if args.realtime_video_flow_shift is not None else DEFAULT_FLOW_SHIFT,
        negative_prompt=args.realtime_video_negative_prompt,
    )


def get_realtime_video_samples(args: argparse.Namespace) -> list[SampleRequest]:
    workload = workload_from_args(args)
    options = RealtimeVideoOptions(
        warmup_num_chunks=args.realtime_video_warmup_num_chunks,
        warmup_chunks=args.realtime_video_warmup_chunks,
        chunk_slo_ms=args.realtime_video_chunk_slo_ms,
        target_fps=args.realtime_video_target_fps,
        playback_buffer_chunks=args.realtime_video_playback_buffer_chunks,
        first_chunk_timeout=args.realtime_video_first_chunk_timeout,
        chunk_timeout=args.realtime_video_chunk_timeout,
        ping_interval=args.realtime_video_ping_interval,
        print_chunks=args.realtime_video_print_chunks,
        save_video=args.realtime_video_save_video,
        workload_file=args.dataset_path,
        camera_pattern=args.realtime_video_camera_pattern,
        insecure=args.insecure,
    )
    return [
        RealtimeVideoSampleRequest(
            prompt="",
            prompt_len=0,
            expected_output_len=0,
            workload=workload,
            options=options,
            request_id=f"{args.request_id_prefix or ''}{index}",
        )
        for index in range(args.num_prompts)
    ]


def bind_realtime_video(sample: SampleRequest, request: RequestFuncInput) -> RequestFuncInput:
    if not isinstance(sample, RealtimeVideoSampleRequest):
        return request
    bound = copy.copy(request)
    setattr(bound, "video_sample", sample)
    setattr(bound, "measured", True)
    return bound


def make_realtime_video_warmup(request: RequestFuncInput) -> RequestFuncInput:
    sample = getattr(request, "video_sample", None)
    if not isinstance(sample, RealtimeVideoSampleRequest):
        return request
    assert sample.workload is not None
    warmup = copy.copy(request)
    warmup_sample = copy.copy(sample)
    warmup_sample.workload = warmup_workload(sample.workload, sample.options.warmup_num_chunks)
    setattr(warmup, "measured", False)
    setattr(warmup, "video_sample", warmup_sample)
    return warmup


async def async_request_realtime_video(
    request_func_input: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: Any = None,
) -> RealtimeVideoRequestOutput:
    """Execute one WS rollout; the shared benchmark owns scheduling and timing."""
    sample = getattr(request_func_input, "video_sample", None)
    if not isinstance(sample, RealtimeVideoSampleRequest):
        raise TypeError("realtime-video requires its typed dataset sample")
    assert sample.workload is not None
    options = sample.options
    output = RealtimeVideoRequestOutput(start_time=time.perf_counter())

    def retain_partial(result: SessionResult, error: BaseException | None) -> None:
        output.session_result = result

    url = realtime_video_url(request_func_input.api_url)
    measured = getattr(request_func_input, "measured", True)
    try:
        output.session_result = await run_session(
            url,
            request_func_input.model,
            sample.workload,
            first_chunk_timeout=options.first_chunk_timeout,
            chunk_timeout=options.chunk_timeout,
            ping_interval=options.ping_interval,
            collect_media=measured and options.save_video is not None,
            print_chunks=options.print_chunks and measured,
            on_failure=retain_partial,
            extra_headers=request_func_input.extra_headers,
            insecure=options.insecure,
        )
        output.success = True
    except Exception as error:
        # A failed request remains a failed central result, with its partial raw
        # session retained. Cancellation still propagates through the scheduler.
        output.error = f"{type(error).__name__}: {error}"
    finally:
        output.latency = time.perf_counter() - output.start_time
        if pbar is not None:
            pbar.update(1)
    return output


def _is_finite_number(value: Any) -> TypeGuard[float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _summarize_diagnostic_ms(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 4),
        "p50": round(percentile(values, 0.5), 4),
        "p95": round(percentile(values, 0.95), 4),
        "max": round(max(values), 4),
    }


def _extract_valid_send_wait_totals(
    wire_values: list[float],
    truncated: bool,
    done_summary: dict[str, Any] | None,
) -> tuple[int, float, float] | None:
    """Return ``(count, sum_ms, max_ms)`` for one session's send waits."""
    if truncated:
        if isinstance(done_summary, dict):
            count = done_summary.get("count")
            mean = done_summary.get("mean")
            max_val = done_summary.get("max")
            if (
                isinstance(count, int)
                and not isinstance(count, bool)
                and count > 0
                and _is_finite_number(mean)
                and _is_finite_number(max_val)
            ):
                return count, float(mean) * count, float(max_val)
        return None
    if not wire_values:
        return 0, 0.0, 0.0
    return len(wire_values), float(sum(wire_values)), float(max(wire_values))


def _collect_session_perf_samples(
    result: SessionResult,
    *,
    warmup_chunks: int,
    num_chunks: int | None = None,
) -> dict[str, Any] | None:
    """Extract raw perf diagnostic samples from a session's events and done_event.

    Returns ``None`` when no event carries a ``"perf"`` payload so disabled
    sessions emit no ``"diagnostics"`` field.
    """
    events = result.events if isinstance(result.events, list) else []
    done_event = result.done_event if isinstance(result.done_event, dict) else {}

    done_perf = done_event.get("perf") if isinstance(done_event.get("perf"), dict) else None
    non_done_perf_events: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        perf = event.get("perf")
        if not isinstance(perf, dict):
            continue
        event_type = event.get("type")
        if event_type in {"session.done", "error"}:
            if done_perf is None or event_type == "session.done":
                done_perf = perf
            continue
        non_done_perf_events.append((event, perf))

    if not non_done_perf_events and done_perf is None:
        return None

    steady_start = max(1, warmup_chunks)
    if num_chunks is not None and num_chunks > 0:
        terminal_chunk_index = num_chunks - 1
    elif result.records:
        terminal_chunk_index = max(record.index for record in result.records)
    else:
        media_indices: list[Any] = []
        for event, perf in non_done_perf_events:
            if event.get("kind") == "media":
                media_indices.append(perf.get("generation_chunk_index", event.get("generation_chunk_index")))
            pending_samples = perf.get("pending_samples")
            if isinstance(pending_samples, list):
                for pending in pending_samples:
                    if isinstance(pending, dict):
                        media_indices.append(pending.get("generation_chunk_index"))
        if done_perf is not None and isinstance(done_perf.get("pending_samples"), list):
            for pending in done_perf["pending_samples"]:
                if isinstance(pending, dict):
                    media_indices.append(pending.get("generation_chunk_index"))
        valid_indices = [idx for idx in media_indices if isinstance(idx, int) and not isinstance(idx, bool)]
        terminal_chunk_index = max(valid_indices) if valid_indices else -1

    stage_all: dict[str, list[float]] = {}
    stage_steady: dict[str, list[float]] = {}
    encode_queue_ms: list[float] = []
    media_encode_ms: list[float] = []
    trailer_flush_ms: list[float] = []
    send_wait_ms: list[float] = []
    cancelled_send_wait_ms: list[float] = []
    peak_memory_mb: list[float] = []
    trailer_flush_from_chunk: float | None = None

    def _record_perf_sample(
        sample: dict[str, Any],
        *,
        default_gen_idx: Any = None,
        is_media_kind: bool = True,
    ) -> None:
        if sample.get("worker_metrics_emitted") is False:
            return
        gen_idx = sample.get("generation_chunk_index")
        if not (isinstance(gen_idx, int) and not isinstance(gen_idx, bool)):
            gen_idx = default_gen_idx
        is_steady = (
            is_media_kind
            and isinstance(gen_idx, int)
            and not isinstance(gen_idx, bool)
            and steady_start <= gen_idx < terminal_chunk_index
        )
        stage_durations = sample.get("stage_durations_ms")
        if isinstance(stage_durations, dict):
            for stage_name, duration in stage_durations.items():
                if isinstance(stage_name, str) and _is_finite_number(duration):
                    val = float(duration)
                    stage_all.setdefault(stage_name, []).append(val)
                    if is_steady:
                        stage_steady.setdefault(stage_name, []).append(val)
        if _is_finite_number(sample.get("encode_queue_ms")):
            encode_queue_ms.append(float(sample["encode_queue_ms"]))
        if _is_finite_number(sample.get("media_encode_ms")):
            media_encode_ms.append(float(sample["media_encode_ms"]))
        if _is_finite_number(sample.get("peak_memory_mb")):
            peak_memory_mb.append(float(sample["peak_memory_mb"]))

    def _record_pending_samples(perf_obj: dict[str, Any]) -> None:
        pending_list = perf_obj.get("pending_samples")
        if isinstance(pending_list, list):
            for pending in pending_list:
                if isinstance(pending, dict):
                    _record_perf_sample(pending, is_media_kind=True)

    for event, perf in non_done_perf_events:
        kind = event.get("kind")
        _record_pending_samples(perf)
        _record_perf_sample(
            perf,
            default_gen_idx=event.get("generation_chunk_index"),
            is_media_kind=(kind == "media"),
        )
        if kind == "trailer" and _is_finite_number(perf.get("trailer_flush_ms")):
            trailer_flush_from_chunk = float(perf["trailer_flush_ms"])

    done_send_wait_summary: dict[str, Any] | None = None
    send_wait_truncated = False
    if done_perf is not None:
        _record_pending_samples(done_perf)
        if _is_finite_number(done_perf.get("trailer_flush_ms")):
            trailer_flush_ms.append(float(done_perf["trailer_flush_ms"]))
        elif trailer_flush_from_chunk is not None:
            trailer_flush_ms.append(trailer_flush_from_chunk)
        raw_send_waits = done_perf.get("send_wait_ms")
        if isinstance(raw_send_waits, list):
            for entry in raw_send_waits:
                if isinstance(entry, dict) and _is_finite_number(entry.get("send_wait_ms")):
                    send_wait_ms.append(float(entry["send_wait_ms"]))
        if _is_finite_number(done_perf.get("cancelled_send_wait_ms")):
            cancelled_send_wait_ms.append(float(done_perf["cancelled_send_wait_ms"]))
        if done_perf.get("send_wait_ms_truncated") is True:
            send_wait_truncated = True
            summary = done_perf.get("send_wait_ms_summary")
            if isinstance(summary, dict):
                done_send_wait_summary = summary
    elif trailer_flush_from_chunk is not None:
        trailer_flush_ms.append(trailer_flush_from_chunk)

    return {
        "stage_all": stage_all,
        "stage_steady": stage_steady,
        "encode_queue_ms": encode_queue_ms,
        "media_encode_ms": media_encode_ms,
        "trailer_flush_ms": trailer_flush_ms,
        "send_wait_ms": send_wait_ms,
        "cancelled_send_wait_ms": cancelled_send_wait_ms,
        "send_wait_truncated": send_wait_truncated,
        "done_send_wait_summary": done_send_wait_summary,
        "send_wait_session_totals": _extract_valid_send_wait_totals(
            send_wait_ms,
            send_wait_truncated,
            done_send_wait_summary,
        ),
        "peak_memory_mb": peak_memory_mb,
    }


def _summarize_perf_samples(samples: dict[str, Any]) -> dict[str, Any]:
    if samples.get("send_wait_truncated"):
        if isinstance(samples.get("done_send_wait_summary"), dict):
            send_wait_summary = dict(samples["done_send_wait_summary"])
            send_wait_summary.setdefault("truncated", True)
            send_wait_summary.setdefault("partial_percentiles", True)
            send_wait_summary.setdefault("percentiles_sample_count", len(samples["send_wait_ms"]))
        else:
            send_wait_summary = _summarize_diagnostic_ms(samples["send_wait_ms"])
            totals = samples.get("pooled_send_wait_totals")
            if isinstance(totals, tuple) and len(totals) == 3 and totals[0] > 0:
                total_count, total_sum, overall_max = totals
                send_wait_summary["count"] = total_count
                send_wait_summary["mean"] = round(total_sum / total_count, 4)
                send_wait_summary["max"] = round(overall_max, 4)
            send_wait_summary["truncated"] = True
            send_wait_summary["partial_percentiles"] = True
            send_wait_summary["percentiles_sample_count"] = len(samples["send_wait_ms"])
    else:
        send_wait_summary = _summarize_diagnostic_ms(samples["send_wait_ms"])
    peak_memory_samples = samples["peak_memory_mb"]
    summary: dict[str, Any] = {
        "stage_durations_ms": {
            "all": {stage: _summarize_diagnostic_ms(vals) for stage, vals in sorted(samples["stage_all"].items())},
            "steady": {
                stage: _summarize_diagnostic_ms(vals) for stage, vals in sorted(samples["stage_steady"].items())
            },
        },
        "encode_queue_ms": _summarize_diagnostic_ms(samples["encode_queue_ms"]),
        "media_encode_ms": _summarize_diagnostic_ms(samples["media_encode_ms"]),
        "send_wait_ms": send_wait_summary,
        "send_wait_ms_scope": "completed_sends",
        "trailer_flush_ms": _summarize_diagnostic_ms(samples["trailer_flush_ms"]),
        "max_peak_memory_mb": round(max(peak_memory_samples), 4) if peak_memory_samples else None,
    }
    if samples.get("cancelled_send_wait_ms"):
        summary["cancelled_send_wait_ms"] = _summarize_diagnostic_ms(samples["cancelled_send_wait_ms"])
    return summary


def _build_session_diagnostics(
    result: SessionResult | None,
    *,
    warmup_chunks: int = 6,
    num_chunks: int | None = None,
) -> dict[str, Any] | None:
    if result is None:
        return None
    samples = _collect_session_perf_samples(result, warmup_chunks=warmup_chunks, num_chunks=num_chunks)
    if samples is None:
        return None
    return _summarize_perf_samples(samples)


def _aggregate_session_diagnostics(
    outputs: list[RequestFuncOutput],
    *,
    warmup_chunks: int,
    num_chunks: int | None = None,
) -> dict[str, Any] | None:
    pooled: dict[str, Any] = {
        "stage_all": {},
        "stage_steady": {},
        "encode_queue_ms": [],
        "media_encode_ms": [],
        "trailer_flush_ms": [],
        "send_wait_ms": [],
        "cancelled_send_wait_ms": [],
        "send_wait_truncated": False,
        "done_send_wait_summary": None,
        "pooled_send_wait_totals": None,
        "peak_memory_mb": [],
    }
    saw_perf = False
    session_count = 0
    has_exact_send_wait_totals = True
    pooled_send_wait_count = 0
    pooled_send_wait_sum = 0.0
    pooled_send_wait_max: float | None = None
    for output in outputs:
        if not isinstance(output, RealtimeVideoRequestOutput) or output.session_result is None:
            continue
        samples = _collect_session_perf_samples(
            output.session_result,
            warmup_chunks=warmup_chunks,
            num_chunks=num_chunks,
        )
        if samples is None:
            continue
        saw_perf = True
        session_count += 1
        for stage, vals in samples["stage_all"].items():
            pooled["stage_all"].setdefault(stage, []).extend(vals)
        for stage, vals in samples["stage_steady"].items():
            pooled["stage_steady"].setdefault(stage, []).extend(vals)
        pooled["encode_queue_ms"].extend(samples["encode_queue_ms"])
        pooled["media_encode_ms"].extend(samples["media_encode_ms"])
        pooled["trailer_flush_ms"].extend(samples["trailer_flush_ms"])
        pooled["send_wait_ms"].extend(samples["send_wait_ms"])
        pooled["cancelled_send_wait_ms"].extend(samples["cancelled_send_wait_ms"])
        pooled["peak_memory_mb"].extend(samples["peak_memory_mb"])
        if samples["send_wait_truncated"]:
            pooled["send_wait_truncated"] = True
        if session_count == 1 and samples["send_wait_truncated"]:
            pooled["done_send_wait_summary"] = samples["done_send_wait_summary"]
        elif session_count > 1:
            pooled["done_send_wait_summary"] = None
        session_totals = samples.get("send_wait_session_totals")
        if session_totals is None:
            has_exact_send_wait_totals = False
        elif has_exact_send_wait_totals:
            s_count, s_sum, s_max = session_totals
            if s_count > 0:
                pooled_send_wait_count += s_count
                pooled_send_wait_sum += s_sum
                pooled_send_wait_max = s_max if pooled_send_wait_max is None else max(pooled_send_wait_max, s_max)
    if not saw_perf:
        return None
    if (
        pooled["send_wait_truncated"]
        and session_count > 1
        and has_exact_send_wait_totals
        and pooled_send_wait_count > 0
    ):
        assert pooled_send_wait_max is not None
        pooled["pooled_send_wait_totals"] = (pooled_send_wait_count, pooled_send_wait_sum, pooled_send_wait_max)
    return _summarize_perf_samples(pooled)


def _session_payload(
    output: RealtimeVideoRequestOutput,
    index: int,
    *,
    measured: bool,
    warmup_chunks: int = 6,
    num_chunks: int | None = None,
) -> dict[str, Any]:
    result = output.session_result
    payload: dict[str, Any] = {
        "session_index": index,
        "measured": measured,
        "success": output.success,
        "error": output.error,
        "request_id": result.request_id if result is not None else None,
        "video_start_ms": result.video_start_s * 1000.0
        if result is not None and result.video_start_s is not None
        else None,
        "ttfc_ms": result.ttfc_s * 1000.0 if result is not None and result.ttfc_s is not None else None,
        "wall_seconds": result.wall_s if result is not None else output.latency,
        "request_latency_ms": output.latency * 1000.0,
        "chunks": [record.to_dict() for record in result.records] if result is not None else [],
        "events": result.events if result is not None else [],
        "done_event": result.done_event if result is not None else {},
    }
    diagnostics = _build_session_diagnostics(result, warmup_chunks=warmup_chunks, num_chunks=num_chunks)
    if diagnostics is not None:
        payload["diagnostics"] = diagnostics
    return payload


def finalize_realtime_video(
    requests: list[SampleRequest],
    outputs: list[RequestFuncOutput],
    warmups: list[RequestFuncOutput],
    *,
    duration: float,
    endpoint: str,
    model: str,
    selected_percentile_metrics: list[str],
    selected_percentiles: list[float],
) -> dict[str, Any]:
    """Assemble video metrics after the shared measured interval has finished."""
    sample = requests[0]
    assert isinstance(sample, RealtimeVideoSampleRequest) and sample.workload is not None
    workload, options = sample.workload, sample.options
    target_fps = options.target_fps if options.target_fps is not None else float(workload.fps)
    session_payloads: list[dict[str, Any]] = []
    warmup_payloads: list[dict[str, Any]] = []
    session_metrics: list[dict[str, Any]] = []
    finalization_errors: list[str] = []
    for index, output in enumerate(outputs):
        assert isinstance(output, RealtimeVideoRequestOutput)
        payload = _session_payload(
            output,
            index,
            measured=True,
            warmup_chunks=options.warmup_chunks,
            num_chunks=workload.num_chunks,
        )
        if output.success and output.session_result is not None:
            result = output.session_result
            try:
                # Validate even short sessions before native metric conversion;
                # these may have no steady population to validate below.
                if any(
                    record.byte_length <= 0 or record.num_frames != pixel_frames_in_chunk(record.index)
                    for record in result.records
                ):
                    raise ValueError("Missing media or incorrect frame coverage")
                metrics = compute_metrics(
                    result.records,
                    fps=target_fps,
                    warmup_chunks=options.warmup_chunks,
                    slo_ms=options.chunk_slo_ms,
                    playback_buffer_chunks=options.playback_buffer_chunks,
                    ttfc_s=result.ttfc_s,
                    session_wall_s=result.wall_s,
                )
                payload["metrics"] = metrics
                session_metrics.append(metrics)
                output.video_duration = metrics["video_seconds"]
                output.video_frames = metrics["total_frames"]
                output.video_rtf = metrics["video_rtf"]
                output.video_ttfc = result.ttfc_s
                output.video_fps = metrics["frames_per_second"]
                # The protocol adapter owns this population. Common aggregation
                # receives seconds, never frames disguised as token intervals.
                output.video_steady_intervals = [
                    record.inter_arrival_s for record in result.records[max(1, options.warmup_chunks) : -1]
                ]
            except Exception as error:
                # Keep the raw measurement available to the standard writer,
                # while making an invalid metric document visibly fail.
                message = f"session {index} metrics: {type(error).__name__}: {error}"
                payload["metrics_error"] = message
                finalization_errors.append(message)
        session_payloads.append(payload)
    for index, output in enumerate(warmups):
        assert isinstance(output, RealtimeVideoRequestOutput)
        warmup_payloads.append(
            _session_payload(
                output,
                index,
                measured=False,
                warmup_chunks=options.warmup_chunks,
            )
        )
    completed = sum(output.success for output in outputs)
    failed_warmups = sum(not output.success for output in warmups)
    if options.save_video is not None and outputs:
        last = outputs[-1]
        assert isinstance(last, RealtimeVideoRequestOutput)
        if last.success and last.session_result is not None:
            try:
                save_video(last.session_result.media, Path(options.save_video), fps=workload.fps)
            except Exception as error:
                finalization_errors.append(f"save video: {type(error).__name__}: {error}")
    aggregate: dict[str, Any] = {}
    if session_metrics:
        try:
            aggregate = aggregate_metrics(session_metrics, fps=target_fps)
        except Exception as error:
            finalization_errors.append(f"aggregate metrics: {type(error).__name__}: {error}")
    passed = completed == len(requests) and not failed_warmups and not finalization_errors
    document = {
        "benchmark": "lingbot_world_realtime",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": realtime_video_url(endpoint),
        "model": model,
        "git_revision": git_revision(),
        "hostname": platform.node(),
        "workload": workload.describe(),
        "config": {
            "sessions": len(requests),
            "warmup_sessions": len(warmups),
            "warmup_num_chunks": options.warmup_num_chunks,
            "warmup_chunks": options.warmup_chunks,
            "camera_pattern": options.camera_pattern,
            "chunk_slo_ms": options.chunk_slo_ms,
            "target_fps": target_fps,
            "mux_fps": workload.fps,
            "playback_buffer_chunks": options.playback_buffer_chunks,
            "workload_file": options.workload_file,
            "insecure": options.insecure,
        },
        "warmups": warmup_payloads,
        "sessions": session_payloads,
        "metrics": aggregate,
        "passed": passed,
        "completed": completed,
        "failed": len(requests) - completed,
        "failed_warmups": failed_warmups,
        "finalization_errors": finalization_errors,
        "errors": [payload["error"] for payload in [*warmup_payloads, *session_payloads] if not payload["success"]]
        + finalization_errors,
    }
    aggregate_diagnostics = _aggregate_session_diagnostics(
        outputs,
        warmup_chunks=options.warmup_chunks,
        num_chunks=workload.num_chunks,
    )
    if aggregate_diagnostics is not None:
        document["diagnostics"] = aggregate_diagnostics
    print(f"Realtime video: {completed}/{len(requests)} measured sessions completed; {failed_warmups} failed warmups")
    result_json: dict[str, Any] = {
        "duration": duration,
        "completed": completed,
        "failed": len(requests) - completed,
        "dataset_name": "realtime-video",
        "realtime_video": document,
    }
    if completed == len(requests) and not failed_warmups and not finalization_errors:
        try:
            steady_per_session = max(0, workload.num_chunks - max(1, options.warmup_chunks) - 1)
            if steady_per_session:
                # Keep the complete measured-population validator; shared
                # aggregation below owns the reported summary values.
                performance_metrics(
                    document, num_chunks=workload.num_chunks, min_steady=len(requests) * steady_per_session
                )
            shared, _ = calculate_metrics(
                requests,
                outputs,
                duration,
                tokenizer=None,
                selected_percentiles=selected_percentiles,
                goodput_config_dict={},
                task_type=TaskType.GENERATION,
                selected_percentile_metrics=selected_percentile_metrics,
                max_concurrency=1,
                request_rate=math.inf,
                benchmark_duration=duration,
            )
            scalars = {"request_throughput": shared.request_throughput}
            for metric in selected_percentile_metrics:
                scalars.update(metric_result_fields(shared, metric))
                if metric in (defs.VIDEO_TTFC, defs.VIDEO_FPS, defs.VIDEO_STEADY_INTERVAL):
                    process_one_metric(metric, shared)
            if defs.VIDEO_FPS in selected_percentile_metrics:
                scalars[defs.MIN_VIDEO_FPS] = getattr(shared, defs.MIN_VIDEO_FPS)
            if any(not math.isfinite(value) or value < 0 for value in scalars.values()):
                raise ValueError("Nonfinite or negative realtime-video summary")
            result_json.update(scalars)
            result_json["video_metric_scope"] = (
                "e2el/request_throughput: whole measured rollouts; video TTFC/FPS/RTF: session records; "
                "steady intervals: attention warmup and terminal excluded; session warmups excluded throughout"
            )
            result_json["video_metric_scopes"] = {
                defs.VIDEO_RTF: {**defs.VIDEO_RTF_CLIENT_SCOPE, "target_fps": target_fps, "mux_fps": workload.fps}
            }
        except Exception as error:
            message = f"recorded metrics: {type(error).__name__}: {error}"
            finalization_errors.append(message)
            document["errors"].append(message)
            document["passed"] = False
    return result_json
