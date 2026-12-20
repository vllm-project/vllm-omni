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
from typing import Any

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
from vllm_omni.benchmarks.realtime_video.sglang_client import run_sglang_session, sglang_realtime_video_url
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
    # Wire protocol of the server under test. The workload and metrics stay shared.
    protocol: str = "vllm-omni"
    sglang_init_extra: dict[str, Any] = field(default_factory=dict)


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


REALTIME_VIDEO_PROTOCOLS = ("vllm-omni", "sglang")


def endpoint_url(api_url: str, protocol: str) -> str:
    """WS endpoint of the server under test for one of :data:`REALTIME_VIDEO_PROTOCOLS`."""
    if protocol == "sglang":
        return sglang_realtime_video_url(api_url)
    if protocol != "vllm-omni":
        raise ValueError(f"Unknown realtime-video protocol {protocol!r}")
    return realtime_video_url(api_url)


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
        protocol=args.realtime_video_protocol,
        sglang_init_extra=dict(args.realtime_video_sglang_init or {}),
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

    url = endpoint_url(request_func_input.api_url, options.protocol)
    measured = getattr(request_func_input, "measured", True)
    try:
        if options.protocol == "sglang":
            output.session_result = await run_sglang_session(
                url,
                request_func_input.model,
                sample.workload,
                first_chunk_timeout=options.first_chunk_timeout,
                chunk_timeout=options.chunk_timeout,
                init_extra=options.sglang_init_extra,
                print_chunks=options.print_chunks and measured,
                on_failure=retain_partial,
                extra_headers=request_func_input.extra_headers,
                insecure=options.insecure,
            )
        else:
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


def _session_payload(output: RealtimeVideoRequestOutput, index: int, *, measured: bool) -> dict[str, Any]:
    result = output.session_result
    return {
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
        payload = _session_payload(output, index, measured=True)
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
        warmup_payloads.append(_session_payload(output, index, measured=False))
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
        "endpoint": endpoint_url(endpoint, options.protocol),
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
            "protocol": options.protocol,
            "sglang_init_extra": options.sglang_init_extra,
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
