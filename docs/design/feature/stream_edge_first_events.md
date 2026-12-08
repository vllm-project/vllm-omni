# Request-owned stream-edge first events

This core candidate for [RFC #6472](https://github.com/vllm-project/vllm-omni/issues/6472)
defines request ownership, segment fencing, timing, snapshots, and entrypoint
cleanup. Its CPU tests exercise a synthetic two-stage caller. Production
connector instrumentation and benchmark serialization are separate integration
work.

## Recording and cleanup

An instrumented boundary can opt in on the existing `ClientRequestState`.

```python
from vllm_omni.metrics.stream_edge import StreamEdgeEvent, StreamEdgeKey

events = request_state.enable_stream_edge_metrics()
if events is not None:
    edge = events.start_segment(StreamEdgeKey(from_stage=0, to_stage=1))
    if edge is not None:
        edge.record(
            StreamEdgeEvent.PRODUCER_EMIT,
            elapsed_ms=10.0,
            clock_domain="request.monotonic",
            meaningful=True,
            chunk_seq=0,
        )
```

The owner lives on one request instance. An edge handle belongs to that
owner and to one segment of a directed edge. Advancing an edge to a later
segment fences old handles and keeps the first events they already recorded.
The entrypoint closes the owner when it removes request state, including
normal completion, abort, and exception cleanup. Detached snapshots keep their
values after cleanup. Retained handles cannot write, and a new request with
the same external ID starts with an empty recorder.

| Event | Boundary obligation |
| --- | --- |
| `producer_first_nonempty_emit` | A payload that advances downstream work is ready |
| `edge_first_send_complete` | That payload was successfully committed |
| `consumer_first_accept` | Decode and admission successfully committed |
| `consumer_first_nonempty_output` | The consumer produced meaningful output |

The boundary classifies meaningful payloads. Heartbeats, duplicate retries,
metadata-only payloads, and empty terminal markers do not qualify. Each
milestone records once. Invalid elapsed values, missing clock domains,
invalid chunk sequences, duplicate observations, and stale handles are
ignored, leaving the inference path unaffected.

## Candidate transport

An optional observation envelope on `StageMetricsMessage`, applied by
`OmniBase._process_stage_metrics_message` in the entrypoint, is one candidate
for worker or connector observations. The envelope would identify the
originating runtime request instance, both stages, the segment, and the
event with its timing metadata. The handler would look up the current
request state and check that the instance and active segment match before
recording. This would drop late observations after cleanup, even if a new
request already uses the same external ID. The current message's
`request_id` lookup alone does not establish that match.

For the initial non-segmented path, the runtime would establish segment
`0` and its timing origin before dispatch, retaining both for the request
lifetime. Chunks, retries, and observations do not advance the segment. A
future resumable segment would need an explicit runtime lifecycle
transition, with its identity and origin issued before dispatch. The event
handler would record against the segment established by the runtime,
without creating or advancing one when a message arrives. The transport
envelope and the resumable transition still need maintainer review.

## Clocks and snapshots

Each milestone is measured in finite, non-negative elapsed milliseconds.
For a single-host launch, the proposed origin is one immutable monotonic
timestamp set when the entrypoint registers the request, before dispatch.
The runtime would propagate that origin to each observer whose clock is
known to be comparable. Keep the existing wall-clock `request_arrival_ts`
for its audio metrics. Verifying comparable clocks and verifying that
observations share the same origin are separate checks. A matching
`clock_domain` label declares both properties to the recorder but provides
no proof of either. Individual observations from independent domains may
appear in snapshots. A derived delta remains unset if a milestone is
missing, the domains differ, or the end precedes the start.

`snapshot()` returns detached JSON-compatible records keyed by directed edge
and segment, such as `0->1:0`. Missing milestones remain `null`. The snapshot
includes per-event clock domains and the first producer chunk sequence, and
omits internal and external request IDs. The entrypoint response builder
attaches non-empty snapshots under
`OmniRequestOutput.metrics["stream_edge_metrics"]`. Existing
`return_stage_metrics` behavior controls detailed response exposure.
Collectors are absent by default.

The CPU contract covers synthetic handoffs, failed outcomes, empty markers,
interleaved requests, edges and segments, reused external IDs, clock-domain
checks, response snapshots, and cleanup. Real worker event collection and
GPU reconciliation with client first output remain unverified.
