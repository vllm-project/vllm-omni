# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Prometheus reporting for Hy-SimulMT Realtime sessions."""

from prometheus_client import Counter, Histogram

from vllm_omni.entrypoints.hy_simulmt_controller import ControllerCounters, ControllerEvent

_QUEUE = Histogram("vllm:hy_simulmt_queue_seconds", "Controller admission to dispatch.", ["status"])
_INFERENCE = Histogram("vllm:hy_simulmt_inference_seconds", "Backend wall time after dispatch.", ["status"])
_DELIVERY = Histogram("vllm:hy_simulmt_delivery_seconds", "Admission to WebSocket send completion.", ["status"])
_PENDING = Histogram(
    "vllm:hy_simulmt_session_pending_high_water", "Peak pending work per session.", buckets=tuple(range(9))
)
_WORK = Counter("vllm:hy_simulmt_work", "Controller outcomes from closed Realtime sessions.", ["outcome"])


def observe_result(event: ControllerEvent) -> None:
    status = event.request.revision.status
    _QUEUE.labels(status).observe(event.queue_delay)
    _INFERENCE.labels(status).observe(event.inference_time)


def observe_delivery(event: ControllerEvent, transport_seconds: float) -> None:
    _DELIVERY.labels(event.request.revision.status).observe(event.total_latency + transport_seconds)


def observe_session(counters: ControllerCounters) -> None:
    _PENDING.observe(counters.pending_high_water)
    for outcome in (
        "coalesced",
        "cancelled",
        "completed",
        "errors",
        "cancellation_errors",
        "backpressured",
        "stale_results",
    ):
        _WORK.labels(outcome).inc(getattr(counters, outcome))
