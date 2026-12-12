# SPDX-License-Identifier: Apache-2.0 AND OpenMDW-1.1
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Per-request timing records; benchmark aggregation is a separate concern."""

from typing import Any

TIMING_CONTRACT = "moh_sample_actions_v2"


def make_request_record(
    *,
    request: int,
    endpoint: str,
    batch_size: int,
    result: dict[str, Any],
    http_total_ms: float,
    started_at_s: float,
    client_preprocess_ms: float,
    client_ttfa_ms: float | None,
    partial_events: int,
    action_timings: list[dict[str, Any]],
    warmup: bool,
    execution_window: int = 0,
) -> dict[str, Any]:
    timing = result.get("timing_ms") or {}
    benchmark = result.get("benchmark") or {}
    performance = result.get("performance") or {}
    chunks = [result["action"]] if "action" in result else result.get("actions", [])
    generated_actions = sum(len(chunk) for chunk in chunks)
    executable_actions = sum(
        min(len(chunk), execution_window) if execution_window > 0 else len(chunk) for chunk in chunks
    )
    streaming = endpoint.endswith("_stream")
    ttfa = client_ttfa_ms if streaming else http_total_ms
    if not streaming:
        action_timings = [
            {"sample_index": sample, "action_index": index, "ready_ms": http_total_ms}
            for sample, chunk in enumerate(chunks)
            for index in range(len(chunk))
        ]
    ready_times = [row["ready_ms"] for row in action_timings]
    worker_metrics = performance.get("worker_metrics", [])
    worker_times = [row["worker_inference_ms"] for row in worker_metrics if row.get("worker_inference_ms") is not None]

    worker_total = sum(worker_times) if len(worker_times) == len(chunks) and chunks else None
    record = {
        "request": request,
        "endpoint": endpoint,
        "batch_size": batch_size,
        "streaming": streaming,
        "warmup": warmup,
        "timing_schema": benchmark.get("timing_schema"),
        "timing_contract": result.get("timing_contract"),
        "client_ms": http_total_ms,
        "ttfa_ms": ttfa,
        "policy_wall_ms": benchmark.get("policy_wall_ms"),
        "backend_roundtrip_ms": timing.get("backend_roundtrip"),
        "started_s": started_at_s,
        "completed_s": started_at_s + http_total_ms / 1000,
        "started_at_s": started_at_s,
        "completed_at_s": started_at_s + http_total_ms / 1000,
        "generated_chunks": len(chunks),
        "generated_actions": generated_actions,
        "emitted_valid_actions": generated_actions,
        "execution_window": execution_window,
        "executable_actions": executable_actions,
        "http_total_ms": http_total_ms,
        "client_ttfa_ms": ttfa,
        "client_time_to_first_action_ms": client_preprocess_ms + ttfa if ttfa is not None else None,
        "client_time_to_last_action_ms": client_preprocess_ms + http_total_ms,
        "client_total_ms": client_preprocess_ms + http_total_ms,
        "client_infer_ms": client_preprocess_ms + http_total_ms if not streaming else None,
        "client_last_ready_action_ms": max(ready_times) if ready_times else None,
        "client_preprocess_ms": client_preprocess_ms,
        "client_observation_to_completion_ms": client_preprocess_ms + http_total_ms,
        "server_ttfa_ms": timing.get("ttfa"),
        "server_full_chunk_ms": timing.get("full_chunk"),
        "server_infer_ms": (result.get("server_timing") or {}).get("infer_ms"),
        "policy_infer_ms": (
            (result.get("policy_timing") or {}).get("infer_ms")
            if result.get("timing_contract") == TIMING_CONTRACT
            else None
        ),
        "server_preprocess_ms": timing.get("preprocess"),
        "server_queue_wait_ms": timing.get("queue_wait"),
        "server_denormalization_ms": timing.get("denormalization"),
        "worker_inference_ms": worker_total,
        "worker_metrics": worker_metrics,
        "partial_events": partial_events,
        "client_action_timings": action_timings,
        "server_action_timings": performance.get("action_timings", []),
        "policy_profile": performance.get("policy_profile"),
        "action_time_schedule": performance.get("action_time_schedule"),
    }
    return record
