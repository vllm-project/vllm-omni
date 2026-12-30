# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Request and stage lifetimes observed by the Omni orchestrator."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.propagators.composite import CompositePropagator
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from starlette.types import ASGIApp, Receive, Scope, Send

if TYPE_CHECKING:
    from opentelemetry.sdk import trace as sdk_trace

_PROPAGATOR = CompositePropagator([TraceContextTextMapPropagator(), W3CBaggagePropagator()])


def capture_trace_headers(headers: Mapping[str, str] | None = None) -> dict[str, str]:
    carrier: dict[str, str] = {}
    context = _PROPAGATOR.extract(headers) if headers is not None else None
    current = trace.get_current_span().get_span_context()
    remote = trace.get_current_span(context).get_span_context()
    # Upstream serving can pass inbound headers even inside an active HTTP span.
    if current.is_valid and (not remote.is_valid or current.trace_id == remote.trace_id):
        context = trace.set_span_in_context(trace.get_current_span(), context)
    _PROPAGATOR.inject(carrier, context=context)
    return carrier


@contextmanager
def use_trace_headers(headers: Mapping[str, str]) -> Iterator[None]:
    """Run a private peer handler in the ingress WebSocket's trace."""
    token = otel_context.attach(_PROPAGATOR.extract(headers))
    try:
        yield
    finally:
        otel_context.detach(token)


def create_tracer_provider(endpoint: str | None) -> sdk_trace.TracerProvider | None:
    if not endpoint:
        return None
    import os

    protocol = os.environ.get(
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", os.environ.get("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
    )
    try:
        from opentelemetry.sdk import trace as sdk_trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        if protocol == "grpc":
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        elif protocol == "http/protobuf":
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        else:
            raise ValueError(f"Unsupported OTLP traces protocol: {protocol}")
    except ImportError as exc:
        raise ImportError(
            "OpenTelemetry tracing requires additional dependencies. Install them with "
            "`pip install 'vllm-omni[tracing]'`."
        ) from exc
    provider = sdk_trace.TracerProvider(
        resource=Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", "vllm-omni")})
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    return provider


class RequestTrace:
    def __init__(self, tracer: trace.Tracer, request_id: str, headers: Mapping[str, str] | None) -> None:
        self.tracer = tracer
        parent = _PROPAGATOR.extract(headers or {})
        self.span = tracer.start_span("omni.pipeline", context=parent, attributes={"omni.request.id": request_id})
        self.context = trace.set_span_in_context(self.span, parent)
        self.stages: dict[int, trace.Span] = {}
        self.first_outputs: set[int] = set()
        self.finished_stages: set[int] = set()
        self.error_type: str | None = None

    def headers(self) -> dict[str, str]:
        carrier: dict[str, str] = {}
        _PROPAGATOR.inject(carrier, context=self.context)
        return carrier

    def start_stage(self, stage_id: int, replica_id: int, stage_type: str) -> None:
        if stage_id in self.stages:
            return
        self.stages[stage_id] = self.tracer.start_span(
            "omni.stage",
            context=self.context,
            attributes={"omni.stage.id": stage_id, "omni.stage.type": stage_type, "omni.replica.id": replica_id},
        )

    def output(self, stage_id: int) -> None:
        if stage_id in self.first_outputs or stage_id not in self.stages:
            return
        self.first_outputs.add(stage_id)
        self.stages[stage_id].add_event("omni.stage.first_output")

    def finish_stage(self, stage_id: int) -> None:
        if stage_id in self.finished_stages or stage_id not in self.stages:
            return
        self.finished_stages.add(stage_id)
        self.stages[stage_id].end()

    def fail(self, error_type: str) -> None:
        self.error_type = error_type
        self.span.set_attribute("error.type", error_type)
        self.span.set_status(trace.StatusCode.ERROR)
        for stage_id, span in self.stages.items():
            if stage_id not in self.finished_stages:
                span.set_attribute("error.type", error_type)
                span.set_status(trace.StatusCode.ERROR)

    def end(self, outcome: str = "success") -> None:
        if outcome == "error" and self.error_type is None:
            self.fail("stage_error")
        self.span.set_attribute("omni.request.outcome", "error" if self.error_type else outcome)
        for stage_id, span in self.stages.items():
            if stage_id not in self.finished_stages:
                span.set_attribute("omni.request.outcome", "error" if self.error_type else outcome)
                self.finish_stage(stage_id)
        self.span.end()


class SessionTrace:
    def __init__(self, tracer: trace.Tracer, session_id: str, headers: Mapping[str, str] | None) -> None:
        self.tracer = tracer
        parent = _PROPAGATOR.extract(headers or {})
        self.span = tracer.start_span("omni.session", context=parent, attributes={"omni.session.id": session_id})
        self.context = trace.set_span_in_context(self.span, parent)
        self.turns: dict[str, trace.Span] = {}

    def headers(self) -> dict[str, str]:
        carrier: dict[str, str] = {}
        _PROPAGATOR.inject(carrier, context=self.context)
        return carrier

    def start_turn(self, response_id: str) -> None:
        if response_id not in self.turns:
            self.turns[response_id] = self.tracer.start_span(
                "omni.turn", context=self.context, attributes={"omni.response.id": response_id}
            )

    def finish_turn(self, response_id: str, outcome: str) -> None:
        span = self.turns.pop(response_id, None)
        if span is None:
            return
        span.set_attribute("omni.turn.outcome", outcome)
        if outcome == "failed":
            span.set_attribute("error.type", "response_failed")
            span.set_status(trace.StatusCode.ERROR)
        span.end()

    def end(self, outcome: str, error_type: str | None = None) -> None:
        for response_id in list(self.turns):
            self.finish_turn(response_id, "failed" if error_type else "cancelled")
        self.span.set_attribute("omni.session.outcome", outcome)
        if error_type:
            self.span.set_attribute("error.type", error_type)
            self.span.set_status(trace.StatusCode.ERROR)
        self.span.end()


class TraceContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Large request bodies can leak the previous request context through transport callbacks.
        token = otel_context.attach(otel_context.Context())
        try:
            await self.app(scope, receive, send)
        finally:
            otel_context.detach(token)
