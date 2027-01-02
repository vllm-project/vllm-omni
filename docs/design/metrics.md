# Prometheus Metrics Design

This document describes how vLLM-Omni exposes Prometheus metrics for multi-stage pipelines, the constraints that shaped the design, and how the pipeline-level metrics coexist with upstream vLLM per-engine metrics.

## Objectives

- Expose pipeline-level request and latency metrics that span the full multi-stage execution (orchestrator scope).
- Preserve all upstream vLLM per-engine metrics (`vllm:*`) for stages backed by an AR LLM engine, and reshape their `engine` label into `stage` + `replica` so multi-replica deployments gain per-replica visibility automatically.
- Expose per-modality SLO metrics that the upstream `vllm:*` families do not capture — audio TTFP / RTF / duration / frames / streaming continuity / silent-loss, plus image and diffusion workload, queueing, execution, and memory signals.
- Expose per-replica-edge cross-stage transfer metrics so the slack between E2E latency and the sum of per-stage `gen_time` (queueing, serialization, network) becomes attributable.
- Keep the metrics collection overhead low enough that it does not regress TTFA or throughput.

## Background

### Upstream vLLM Metrics

Upstream vLLM defines ~37 Prometheus metric families under the `vllm:` prefix. These are registered by `PrometheusStatLogger` and cover engine-level state: KV cache usage, running/waiting request counts, token throughput, TTFT, inter-token latency, e2e latency, and so on. They are served via the `/metrics` HTTP endpoint provided by `prometheus_fastapi_instrumentator` and the default `prometheus_client` WSGI handler.

vLLM's `unregister_vllm_metrics()` function strips every `prometheus_client` collector whose `_name` attribute contains the substring `"vllm"`. This runs during engine initialization to clean up stale collectors from prior instantiations within the same process.

### The Problem

vLLM-Omni runs multiple engine instances (stages × replicas) within a single process, coordinated by an Orchestrator. The pipeline needs its own metrics — aggregate request counts, end-to-end latency across all stages, per-modality SLO signals, and cross-stage transfer attribution — that do not exist in upstream vLLM. All pipeline-level metrics use the `vllm_omni:` prefix to distinguish them from upstream per-engine metrics. At import time (see `vllm_omni/patch.py`) we replace `unregister_vllm_metrics()` with a scoped version that still strips upstream `vllm:*` collectors before each new `PrometheusStatLogger` registers (so multi-engine processes don't crash on duplicate registration), but preserves anything prefixed `vllm_omni:` / `vllm_omni`.

Upstream per-engine metrics retain the `vllm:` prefix but are now registered by `OmniPrometheusStatLogger`, a thin subclass of upstream's `PrometheusStatLogger` that reshapes the single `engine` label into a `stage` + `replica` pair (see "OmniPrometheusStatLogger wrap" below).

## Architecture

### Component Overview

```text
                       +------------------------+
                       |  API Server (FastAPI)  |
                       |   GET /metrics         |
                       +-----------+------------+
                                   |
                  prometheus_client default registry
                                   |
        +--------+--------+--------+--------+--------+
        |                                            |
   vllm_omni:*                                    vllm:*
   collectors                                  collectors
        |                                            |
   +----+--------+   +-----------+   +----------+   +-----------+
   | OmniPromet- |   | OmniMod-  |   | OmniTra- |   | OmniProm- |
   | heusMetrics |   | alityMet- |   | nsferMe- |   | etheusSt- |
   |             |   | rics      |   | trics    |   | atLogger  |
   +----+--------+   +-----+-----+   +----+-----+   +----+------+
        |                  |              |              |
     OmniBase           OmniBase     Orchestrator    Orchestrator
   (request life-     (finalize +   (record_trans-  (per-(stage,
    cycle, success/    streaming     fer_tx/rx        replica)
    fail counter)      hooks via     hooks via        scheduler/
                       observe_*     emit hook in     iteration
                       APIs)         OrchestratorAg-  stats)
                                     gregator)
```

### Data Flow

There are six independent paths for metric collection.

#### Path 1: Pipeline-level metrics (`vllm_omni:*`)

`OmniPrometheusMetrics` registers the Gauge / Counter / Histogram collectors at import time. It is instantiated once per entrypoint, labeled with the model name. The entrypoint calls its methods as requests progress:

- `set_running(n)` / `set_waiting(n)` — updated after each request completes. The running count comes from `OmniRequestCounter`, a simple counter incremented/decremented by the Orchestrator as it tracks requests. Waiting is derived as `total - running`.
- `request_succeeded(e2e_seconds, finished_reason="stop")` — recorded when a request finishes at the final stage. `finished_reason` is extracted from `engine_outputs.outputs[0].finish_reason` (vLLM `CompletionOutput` convention) and increments `vllm_omni:requests_success_total{finished_reason}`.
- `request_failed()` — recorded by the cleanup path when a request exits without natural completion. Internally maps to `finished_reason="abort"` on the existing completion Counter.
- `inc_requests_failed(reason)` — increments the dedicated failure-attribution Counter once per request. Reasons are normalized to the bounded set `client_abort`, `client_disconnect`, `stage_error`, and `unknown`.

#### Path 2: Image and diffusion metrics

Image and diffusion metrics use two cooperating collectors. `OmniPrometheusMetrics` owns pipeline/stage workload families, while `OmniModalityMetrics` owns per-replica diffusion breakdowns. Finished stage messages are consumed once in `OmniBase._process_single_result`, which prevents replayed terminal messages from incrementing Counters or Histograms twice.

- `stage_gen_time_s`, `stage_in_queue_s`, image workload, inference-step, and per-stage peak-memory values are emitted from `StageRequestStats` when a stage finishes. `image_pixels` and `image_count_total` are restricted to image outputs; `num_inference_steps` is restricted to diffusion stages.
- Diffusion engine timings are accumulated per request by `OrchestratorAggregator.accumulate_diffusion_metrics`. Engine-side millisecond values are converted to seconds before `observe_modality_at_finalize(...)` dispatches the per-replica Histogram observations.
- `request_queue_wait_s` is emitted once at final request completion from `pipeline_timings["queue_wait_ms"]`. That value is the orchestrator admission hop plus the sum of diffusion `stage_in_queue_s` across finished stages. Do not add `request_queue_wait_s` and `stage_in_queue_s`. `stage_gen_time_s` and `stage_*_gen_ms` exclude that admission wait. A sample is emitted when the orchestrator recorded `queue_wait_ms`, or when any finished diffusion stage reported `scheduler_queue_wait_ms` (that wait is then stored as `queue_wait_ms` even if the orchestrator hop was absent). A present value of `0` is a valid observation. If neither source is present, no sample is emitted.
- `stage_waiting_requests` is the sum of the latest scheduler snapshots for all live replicas in a stage. AR snapshots arrive through `SchedulerStats`; diffusion snapshots ride normal diffusion output metrics. A dead replica's snapshot is removed. Because this deliberately reuses existing message paths, the gauge can retain its last value while a replica produces no output.
- `kv_wait_s` measures the AR scheduler interval from entering the KV-transfer-free wait state until extraction acknowledgement. The sample is carried to the Orchestrator through the existing engine output and labeled by connector type. Abort/error/removal paths discard incomplete timers rather than emitting partial waits.

Zero and missing values have different meanings. Valid zero-duration queue observations are recorded, while unavailable optional measurements are omitted instead of being exported as synthetic zeroes. `peak_memory_mb`, `diffusion_forward_s`, `diffusion_kv_load_s`, `vae_decode_s`, and `kv_wait_s` therefore appear only when their data source is active.

#### Path 3: Audio modality metrics (`vllm_omni:audio_*`)

Stage diagnostics count one audio frame per sample time, across all
channels. A single sample-major waveform such as MAGI-2 stereo may
provide `metadata.audio.num_frames`. The counter uses it only when the
two-dimensional waveform has that many rows. Other layouts and lists of
audio chunks retain the last-axis convention.

`OmniModalityMetrics` registers seven audio families with `{model_name, stage, replica}` (plus an extra `threshold_ms` / `reason` label on the two extra-cardinality Counters). Three observation sites:

- `observe_modality_at_finalize(...)` — called from `omni_base._process_single_result` inside the existing `e2e_done` finalize guard. For `output_type == "audio"` it emits `audio_frames_total`, `audio_duration_s`, `audio_rtf` (or `audio_skipped_requests_total{reason="no_audio_data"}` when no audio was produced). Sample rate is resolved from `engine_outputs.multimodal_output` via `definitions.resolve_audio_sample_rate(...)` (fallback chain mirrors `serving_chat.py`'s audio response path).
- `observe_audio_first_packet(...)` — called from the OpenAI SSE audio branch in `serving_chat.py` and the streaming TTS output paths in `serving_speech.py` on the first non-empty audio payload for a request. Streaming Speech observes the first PCM payload rather than a header-only WAV chunk. HTTP carries the middleware request timestamp through response generation; WebSocket uses the start of each sentence synthesis request. Non-streaming Speech does not emit TTFP and uses `e2e_request_latency_s` for overall latency instead.
- `observe_audio_streaming_finalize(...)` — called from `serving_chat.py` and `serving_speech.py` after a streaming chunk loop exhausts normally. It runs the per-chunk player simulation from `vllm_omni/benchmarks/audio_continuity.py` to compute the worst-case underrun and emits `audio_underrun_s` plus (when the request stayed below the threshold) `audio_continuity_ok_total{threshold_ms}`. Per-chunk PCM byte counts and arrival timestamps are recorded by the same output paths that update TTFP. Speech records raw PCM payloads before raw/SSE/WebSocket encoding, excludes WAV headers and empty chunks, and does not emit continuity samples for failed, cancelled, or non-streaming requests.

#### Path 4: Cross-stage transfer metrics (`vllm_omni:transfer_*`)

`OmniTransferMetrics` registers four Histogram families with `{model_name, from_stage, from_replica, to_stage, to_replica}` labels. Each observation corresponds to one physical transfer hop (one chunk between adjacent stages), not the per-request accumulated total — so the histograms track per-transfer distribution.

The hook lives in `OrchestratorAggregator.record_transfer_tx` and `record_transfer_rx`. After the existing `TransferEdgeStats` accumulation, the aggregator calls `_emit_transfer_tx` / `_emit_transfer_rx`. Those:

1. Resolve `from_replica` / `to_replica` via a `replica_resolver` callback supplied by `async_omni.py`. The resolver delegates to `stage_pool.get_bound_replica_id(request_id)` — i.e. the orchestrator's existing sticky-routing binding is the source of truth.
2. Convert the underlying `_ms` accumulators to seconds and call the `_s`-suffixed observe methods on `OmniTransferMetrics`.

Defensive fail-safe: if `transfer_emitter` or `replica_resolver` is missing, or the resolver returns `None` for either side, the emit is skipped silently (the underlying `TransferEdgeStats` accumulation is unaffected).

#### Path 5: Per-engine metrics (`vllm:*`, stage/replica wrap)

The Orchestrator instantiates `OmniPrometheusStatLogger` (a thin subclass of upstream `vllm.v1.metrics.loggers.PrometheusStatLogger`) and feeds it scheduler stats and iteration stats after processing each batch of engine outputs. This populates the standard ~37 vLLM metric families (TTFT, ITL, TPOT, KV cache usage, etc.) using the same upstream code path — but with the `engine` label reshaped into `stage` + `replica` so multi-replica deployments produce distinct series per replica. See the next section for the wrap mechanics.

At stage readiness, the orchestrator requests the worker's saved allocator
snapshot through a control-plane remote procedure call (RPC) and publishes it
before the frontend becomes ready. Qwen3-TTS Code2Wav supplies the snapshot.
The snapshot does not travel through model-runner, request, or API output.

Remote replica attachment triggers another snapshot request. A replacement in
the same slot publishes its own values, and the orchestrator ignores late
replies from a removed worker. Detachment and eviction remove memory series
from the ordinary process-local registry. See
[post-warmup memory](#generation-stage-post-warmup-memory-2) for measurement
scope and the separate Prometheus multiprocess storage limitation.

#### Path 6: Diffusion weight memory

Unified workers record host mappings and committed device resources. A worker
report snapshots those records and reads `/proc/self/smaps_rollup` once. The
report does not execute the model, synchronize devices, or initiate collectives.
Legacy workers and workers with incomplete startup return no report.

The stage process collects after initialization and at most once every 30
seconds through the existing thread-pool collective RPC path. The inline client
uses the same cadence. Changed snapshots travel as metrics-only outputs under
`weight_memory`. The orchestrator consumes that key before request routing.
A collection failure produces one warning and service continues.

All six families are Gauges. Snapshot publication does nothing when log stats are disabled.
Worker labels are `model_name`, `stage`, `replica`, and `rank`. Ranks are bounded
by the replica world size. Machine labels are `model_name` and `machine`, where
`machine` is the hostname.

| Metric suffix after `vllm_omni:` | Labels beyond worker labels | Meaning |
| --- | --- | --- |
| `diffusion_worker_pss_bytes` | None | Proportional set size from `smaps_rollup`'s `Pss`. An unavailable reading omits this series. |
| `diffusion_machine_pss_bytes` | Uses machine labels instead | Latest worker PSS grouped by boot ID and summed for this deployment on each hostname. |
| `diffusion_host_storage_bytes` | `kind`: `private`, `shared`, `shard` | Full mapping lengths owned by HostStorage. Shared mappings are not apportioned. Shard values include virtual reservation bytes without resident physical pages. |
| `diffusion_host_registered_bytes` | None | Bytes after registration intervals are aligned and merged. |
| `diffusion_staging_bytes` | None | Fixed host staging allocation bytes. |
| `diffusion_device_slot_bytes` | `slot`: `ring_rank_local`, `ring_allgather`, `shard`, `overlay` | Fixed device allocation bytes. |

These memory categories overlap and must not be added together. Summing shared
host mapping lengths across workers duplicates shared storage. Machine PSS
apportions shared pages among mapping processes. It measures diffusion workers
in this deployment, rather than every process on the host.

Mapping records contain metadata, without retaining a tensor, buffer, or storage
owner. Storage close removes the record even when an exported tensor keeps the
mapping alive. Removing a record does not imply a physical unmap. PSS continues
to reflect the remaining resident pages. Sealing replaces writable records with
readonly records, and shard relayout replaces the old reservation record.
Runtime close clears fixed device counters. Removing a replica removes its
worker series and recomputes machine totals from the remaining latest reports.

The orchestrator publishes worker values and machine totals as one immutable
snapshot per model. A locked collector serves that snapshot in the API process,
including when `PROMETHEUS_MULTIPROC_DIR` is active. Replica death, detachment,
and shutdown remove worker samples and recompute machine totals. Removing the
last worker removes the machine sample. No `pid` label is added.

Omni app assembly replaces both inherited metrics routes with one ASGI mount.
Both `/metrics` and `/metrics/` collect the weight snapshot alongside the existing
Prometheus registry. In multiprocess mode, the existing multiprocess collector
continues to serve all other metric families. The snapshot publisher runs in
the API process's orchestrator thread. A standalone exporter or multiple API
processes publishing weight snapshots would require a separate transport;
weight sharing currently rejects multiple API servers. The
[generation-stage memory storage limitation](#multiprocess-storage-retains-removed-labels)
still applies to those existing families.

### Shared State Between Threads

The Orchestrator runs in a background thread. The API server (OmniBase) runs in the asyncio event loop thread. `OmniRequestCounter` bridges them — a plain Python object with an `int` field. The Orchestrator increments/decrements it; the entrypoint reads it for gauge updates. No lock is needed because the counter is advisory (a stale read by one Prometheus scrape interval is acceptable). It is created by `AsyncOmniEngine.__init__()` and passed to the Orchestrator at construction time.

### Metric Registration and Lifecycle

All `vllm_omni:*` collectors are registered once when their owning class (`OmniPrometheusMetrics` / `OmniModalityMetrics` / `OmniTransferMetrics`) is imported. Per-`(stage, replica)` labels are bound lazily on first observation to avoid registering label sets for combinations that never produce data.

The `prometheus_client` default registry holds all collectors. FastAPI's `/metrics` endpoint serves the default registry, so `vllm_omni:*` and the wrapped `vllm:*` metrics appear in the same scrape response alongside `http_*` and `process_*` metrics from the instrumentator and the Python client runtime.

## OmniPrometheusStatLogger Wrap

Upstream `PrometheusStatLogger.__init__` hard-codes `labelnames = ["model_name", "engine"]` as a local variable, references it across ~37 metric-family construction sites, and uses the `engine` label value in five different `.labels()` call shapes (kwarg with int engine, kwarg with str engine, positional with str engine in the middle, plus a `metrics_info["engine"] = str(...)` dict pattern). To reshape `engine` into `stage` + `replica` without forking the entire upstream `__init__`, the wrap uses three coordinated mechanisms:

1. **Class-level metric class slot overrides.** `OmniPrometheusStatLogger` overrides `_gauge_cls`, `_counter_cls`, `_histogram_cls` (which upstream calls via `self._gauge_cls(...)` etc.) with `_RelabelGauge` / `_RelabelCounter` / `_RelabelHistogram` wrapper classes. These intercept the `labelnames` kwarg at metric family creation time and replace `engine` with `("stage", "replica")`.
2. **Property descriptor for `per_engine_labelvalues`.** Upstream builds `self.per_engine_labelvalues = {idx: [model_name, str(idx)]}` inside `__init__` and then captures it into a local variable for `create_metric_per_engine` calls. By making `per_engine_labelvalues` a Python property on the subclass, the setter intercepts upstream's assignment and rewrites each 2-tuple into a 3-tuple `[model_name, stage, replica]` using the `stage_replica_map` supplied at construction time. The captured local then sees the rewritten dict.
3. **Override of `.labels()` on the wrapper classes.** For the five call sites that pass `engine` directly (kwarg or positional, int or str), `_RelabelMixin.labels()` translates the engine value back to `(stage, replica)` via a process-level `_ENGINE_INDEX_MAP` populated by `OmniPrometheusStatLogger.__init__`. This handles `gauge_engine_sleep_state.labels(engine=idx, ...)`, `counter_request_success_base.labels(model_name, str(idx), str(reason))`, `info_gauge.labels(**metrics_info)`, etc.

The three sub-helpers that upstream `PrometheusStatLogger.__init__` constructs (`spec_decoding_prom` / `kv_connector_prom` / `perf_metrics_prom`) use their own `_counter_cls` / `_gauge_cls` / `_histogram_cls` slots and would otherwise build families with the raw 2-element labelnames. `_OmniPerfMetricsProm` / `_OmniSpecDecodingProm` / `_OmniKVConnectorProm` subclass each helper to route the same relabel mixin through their internal family construction.

The `Orchestrator` constructs `stage_replica_map` from the static `stage_pools` configuration at startup:

```python
stage_replica_map = {
    flat_idx: (str(stage_id), str(replica_id))
    for flat_idx, (stage_id, replica_id) in enumerate(
        (s, r)
        for s, pool in enumerate(stage_pools)
        for r in range(pool.num_replicas)
    )
}
```

A reverse map `(stage_id, replica_id) -> flat_idx` is maintained on the Orchestrator so the per-replica `record(engine_idx=...)` call site can look up the right flat index.

New replicas receive metric slots when they attach or first report statistics.
Existing flat indexes and cumulative counters remain across detachment and
rejoining. Attachment refreshes post-warmup memory samples from the new worker,
including replacements that reuse a slot. Detachment removes those samples
from the ordinary process-local registry; the
[multiprocess storage limitation](#multiprocess-storage-retains-removed-labels)
still applies.

## Gating: `--log-stats` and `--collect-stage-metrics`

Prometheus emission and upstream engine statistics are gated by `log_stats`. The Python interface defaults to `log_stats=False`, while API serving enables statistics by default unless `--disable-log-stats` is supplied. These defaults are unchanged by the addition of `--collect-stage-metrics`. The setting is plumbed from `OmniBase.__init__(log_stats=...)` through `OmniEngineBase` to the stage-spawn helpers and to the three Prometheus metric classes (`OmniPrometheusMetrics` / `OmniModalityMetrics` / `OmniTransferMetrics`), and is forwarded to `Orchestrator._init_metrics_state(...)`.

Per-request stage diagnostics are controlled separately by `--collect-stage-metrics`, which defaults to on for backward compatibility. Disabling it skips per-output timestamp/audio bookkeeping, diagnostic calculations, and full response-level stage-metric merging. Lightweight `StageRequestStats` objects still carry token counts and finish reasons into response-level stage metadata, preserving usage accounting and generation validation. Because statistics logging consumes the full metrics for omni-specific observations, `log_stats=True` with `collect_stage_metrics=False` is rejected as an invalid configuration. For API serving, use `--no-collect-stage-metrics --disable-log-stats` to disable stage diagnostics.

Behavior with `log_stats=False` (the Python-interface default, or API serving with `--disable-log-stats`):

- The three `Omni*Metrics` classes register their module-level Gauge / Counter / Histogram families at import time (prometheus_client requires up-front registration), but each `observe / inc / set` method early-returns. The per-label child series for `vllm_omni:*` stay materialized but never have data written to them.
- `OmniPrometheusStatLogger` is not constructed in `_init_metrics_state`, so the ~65 upstream `vllm:*` wrap families are not registered in the default registry at all.
- The engine core's `Scheduler.make_stats()` also short-circuits inside upstream (`if not self.log_stats: return None`), so no `SchedulerStats` is produced per step — the per-iteration cost is bounded by the existing upstream gate.

Behavior with `log_stats=True`: the post-warmup memory snapshot is published at readiness and on remote replica attachment. Request-time metric paths fire normally, as described below.

The overhead with the flag on is small enough that an A/B benchmark on Qwen3-Omni-30B single replica (30 sequential audio requests) showed a mean latency delta of +0.6% (Welch's t = 0.318, n=30, not statistically significant at α=0.05); the `/metrics` line count drops from 1358 to 124 lines when the flag is off.

## Throttling: `make_stats()` Override

Upstream vLLM's `Scheduler.make_stats()` runs on every AR generation step, returning a SchedulerStats object for the orchestrator. Under vLLM's architecture, this is fine. But since vLLM-Omni requires that the object be serialized and transferred over ZMQ, receiving a SchedulerStats object on every step can introduce unacceptable overhead to the system.

`OmniSchedulerMixin.make_stats()` (in `vllm_omni/core/sched/omni_scheduler_mixin.py`) throttles stats emission to at most once per second **per scheduler** — i.e. per `(stage, replica)` since each replica owns its own scheduler instance. Between intervals it returns `None`, which the engine core skips serializing. This keeps gauges fresh enough for Prometheus scrapes (typically 15-30s intervals) while eliminating the per-step serialization overhead.

The orchestrator side does not add its own throttle on top. Scheduler gauges are
recorded when `raw_outputs.scheduler_stats is not None` (i.e. this replica's
scheduler passed its own 1 Hz gate), while output-batch request/token metrics
are recorded from `IterationStats` whenever a non-empty output batch is
processed. A previous global `_last_stats_ts` on the orchestrator was removed
because it starved every replica other than the first to emit within each
second.

## Metric Definitions

### Pipeline (4)

| Metric | Type | Labels | Description |
| -------- | ------ | -------- | ------------- |
| `vllm_omni:num_requests_running` | Gauge | `model_name` | Requests currently executing across all stages |
| `vllm_omni:num_requests_waiting` | Gauge | `model_name` | Requests queued but not yet scheduled |
| `vllm_omni:requests_success_total` | Counter | `model_name`, `finished_reason` | Total requests by completion reason ({stop, length, abort, ...}); aborts cover client-disconnect / cancellation paths in addition to upstream `FinishReason.ABORT` |
| `vllm_omni:e2e_request_latency_s` | Histogram | `model_name` | Pipeline-global end-to-end latency in seconds |

### Image and diffusion service-level metrics

| Metric | Type | Labels | Description |
| -------- | ------ | -------- | ------------- |
| `vllm_omni:stage_gen_time_s` | Histogram | `model_name`, `stage`, `stage_type` | Stage submit to finished output, excluding diffusion scheduler admission |
| `vllm_omni:request_queue_wait_s` | Histogram | `model_name` | Orchestrator admission hop plus the sum of diffusion `stage_in_queue_s`. Do not add the two. A present zero is recorded |
| `vllm_omni:stage_waiting_requests` | Gauge | `model_name`, `stage` | Sum of the latest waiting snapshots across live replicas in the stage |
| `vllm_omni:stage_in_queue_s` | Histogram | `model_name`, `stage` | Per-stage diffusion scheduler wait from enqueue to initial execution admission. Already included in `request_queue_wait_s` |
| `vllm_omni:num_inference_steps` | Histogram | `model_name` | Denoising-step distribution for diffusion stages |
| `vllm_omni:image_count_total` | Counter | `model_name` | Cumulative number of generated image outputs |
| `vllm_omni:image_pixels` | Histogram | `model_name` | Pixel-count distribution for image outputs |
| `vllm_omni:peak_memory_mb` | Gauge | `model_name`, `stage` | Positive per-stage peak-memory samples reported by engine outputs |
| `vllm_omni:requests_failed_total` | Counter | `model_name`, `reason` | Request failures with bounded reason values (`client_abort`, `client_disconnect`, `stage_error`, `unknown`) |
| `vllm_omni:kv_wait_s` | Histogram | `model_name`, `connector_type` | Completed AR KV-transfer wait intervals, grouped by connector backend |

### Diffusion execution breakdown

Labels: `{model_name, stage, replica}`.

| Metric | Type | Description |
| -------- | ------ | ------------- |
| `vllm_omni:diffusion_exec_s` | Histogram | Core diffusion-step execution time per request |
| `vllm_omni:diffusion_exec_per_step_s` | Histogram | Core diffusion execution divided by inference-step count |
| `vllm_omni:diffusion_preprocess_s` | Histogram | Diffusion input preprocessing time |
| `vllm_omni:diffusion_postprocess_s` | Histogram | Diffusion output postprocessing time |
| `vllm_omni:vae_decode_s` | Histogram | VAE decode time when the engine reports it; for MiniMax-H3 MP4 output it is a profiler-on wall-clock residual (`video_vae.decode_chunks`: the chunked decode span minus the MP4 writer calls, with the device synchronized around each writer call and decoder residency transitions included), not kernel time |
| `vllm_omni:diffusion_forward_s` | Histogram | Forward-only denoise-loop time when pipeline profiling is enabled |
| `vllm_omni:diffusion_kv_load_s` | Histogram | Diffusion-side KV receive/load time when upstream KV is used |
| `vllm_omni:image_ttfp_s` | Histogram | Image-stage submit to first materialized image output |
| `vllm_omni:denoise_step_latency_s` | Histogram | Mean diffusion forward time per denoise step for image output stages |

The optional breakdown and memory families are sparse by design: when an engine does not produce the source measurement, no sample is emitted. This differs from queue timings, where an explicitly measured zero is meaningful and is retained.

### Audio (7)

Labels: `{model_name, stage, replica}` plus the listed extra label.

| Metric | Type | Extra label | Description |
| -------- | ------ | ------------- | ------------- |
| `vllm_omni:audio_ttfp_s` | Histogram | — | Time from request arrival to first audio packet/frame |
| `vllm_omni:audio_duration_s` | Histogram | — | Audio content duration (`audio_frames / sample_rate`) |
| `vllm_omni:audio_rtf` | Histogram | — | Real-time factor `stage_gen_time_s / audio_duration_s` (SLO `< 1`); uses `RTF_BUCKETS` |
| `vllm_omni:audio_frames_total` | Counter | — | Cumulative audio frames generated |
| `vllm_omni:audio_underrun_s` | Histogram | — | Per-request worst-case player deficit; `> 0` indicates listener heard silent gaps |
| `vllm_omni:audio_continuity_ok_total` | Counter | `threshold_ms` | Incremented when the request's worst underrun stayed below `threshold_ms` |
| `vllm_omni:audio_skipped_requests_total` | Counter | `reason` | Silent-loss counter — code2wav rejected malformed codec input and returned `200 OK` with empty audio |

### Speech streaming (2)

Labels: `{model_name}` plus the listed extra label.

| Metric | Type | Extra label | Description |
| -------- | ------ | ------------- | ------------- |
| `vllm_omni:speech_stream_aborted_total` | Counter | `reason` | Interrupted audio generators, including before first PCM; reasons: `cancelled`, `closed`, `engine_dead`, `error` |
| `vllm_omni:speech_stream_completed_total` | Counter | — | Normally completed audio generators; does not confirm client receipt |

Scope: started Speech audio generators (raw/SSE/WebSocket), counted once per
generation; WebSocket counts each sentence. Chat, non-streaming Speech, and
failures before generator execution are excluded. Interrupted streams do not
emit continuity or underrun samples.

Interruption ratio: `aborted / (aborted + completed)`, using increments over the
same time window and summing all reasons per model.

### Cross-stage transfer (4)

Labels: `{model_name, from_stage, from_replica, to_stage, to_replica}`.

| Metric | Type | Description |
| -------- | ------ | ------------- |
| `vllm_omni:transfer_size_bytes` | Histogram | Per-transfer payload size in bytes |
| `vllm_omni:transfer_tx_s` | Histogram | Sender-side time (serialize + submit to connector) |
| `vllm_omni:transfer_rx_s` | Histogram | Receiver-side time (recv + deserialize) |
| `vllm_omni:transfer_in_flight_s` | Histogram | Network in-flight time (TX done → RX recv start) |

### Generation-stage post-warmup memory (2)

Qwen3-TTS exposes a saved memory snapshot for each generation-stage replica.
The snapshot describes memory held by the rank-0 worker's PyTorch allocator
immediately after decoder graph warmup. The values are static and do not track
request-time memory use.

Both gauges use the labels `{model_name, stage, replica}` and report bytes:

| Metric | Description |
| --- | --- |
| `vllm_omni:stage_post_warmup_memory_allocated_bytes` | Worker PyTorch allocator bytes allocated after decoder graph warmup |
| `vllm_omni:stage_post_warmup_memory_reserved_bytes` | Worker PyTorch allocator bytes reserved after decoder graph warmup |

#### Measurement happens at the worker's warmup step

The decoder records the snapshot after successful graph warmup, which on CUDA
and ROCm runs from the worker's `capture_auxiliary_graphs` hook once the model
has loaded and before the stage serves. Publication happens later, at stage
readiness or remote replica attachment, when statistics are enabled and rank 0
supplies a snapshot.
The saved values are reused without per-request or per-step sampling.

The values are absolute allocator totals for the rank-0 worker on its device.
They include other PyTorch allocations held by that worker at capture time.
They do not isolate the decoder's allocation increase or include non-PyTorch
device allocations. Values are not summed across tensor- or pipeline-parallel
ranks.

Graphs captured lazily for request shapes seen later are not included, so the
snapshot does not represent the final stage memory footprint.

CUDA and ROCm decoder graphs can supply a snapshot. Eager decoders, unsuccessful
graph warmup, models without the snapshot hook, and NPU workers emit no samples.
The default ROCm deployment runs Code2Wav in eager mode and therefore emits no
snapshot samples. An eager serving check does not validate graph-based memory
collection.

#### Replica attachment refreshes the saved values

The orchestrator fetches the attached worker's snapshot, including when a new
worker reuses an existing replica slot. It rejects late replies from detached
workers and replies that arrive after shutdown.

Detachment, eviction, and engine shutdown remove the memory series from the
ordinary process-local Prometheus registry. Multiprocess storage has the
separate removal limitation described below.

#### Multiple API frontends publish one observation per replica

Each API frontend publishes the same shared worker's snapshot. The gauges use
`multiprocess_mode="mostrecent"` to export the latest observation once per
`{model_name, stage, replica}`. The collector neither adds a `pid` label nor
sums duplicate observations. A shared worker's saved snapshot remains available
after an API process exits.

#### Multiprocess storage retains removed labels

Prometheus multiprocess storage retains samples for removed label sets.
`mostrecent` controls aggregation; it does not enable label removal. Multi-API
serving currently excludes remote replica membership changes.

Let vLLM create a fresh multiprocess directory for each server run. If setting
`PROMETHEUS_MULTIPROC_DIR` manually, use an empty directory at startup to avoid
mixing files from older runs or gauge modes.

### LLM stage-level (wrapped `vllm:*`)

After the wrap, every upstream `vllm:*` family — TTFT, ITL, TPOT, e2e latency, KV cache usage, scheduler running/waiting, request success counts, etc. — carries `{model_name, stage, replica}` labels. For the full upstream catalog see [the vLLM docs](https://github.com/vllm-project/vllm/blob/main/docs/usage/metrics.md); note that metrics depending on features unsupported in vLLM-Omni (e.g. speculative decoding, LoRA) will not be available.

## Naming Convention

- All time-bearing metrics use the `_s` suffix (values in seconds). Two bucket families are used:
    - `SECONDS_BUCKETS` (0.05 s – 300 s) for e2e / generation / TTFP style values.
    - `SECONDS_FAST_BUCKETS` (0.001 s – 60 s) for fine-grained cross-stage transfer and audio-underrun values that need millisecond-level resolution.
- Counters use the `_total` suffix (auto-appended by `prometheus_client`).
- Sizes use the `_bytes` suffix.
- All omni-specific families are prefixed `vllm_omni:`. The upstream `unregister_vllm_metrics()` function is monkey-patched to a scoped version that still strips upstream `vllm:*` collectors (so multi-engine init within one process does not crash on duplicate registration) but preserves anything prefixed `vllm_omni:` / `vllm_omni`.

## Logging vs. Prometheus

`OrchestratorAggregator` (in `vllm_omni/metrics/stats.py`) is the logging-oriented metrics path. It collects detailed per-request, per-stage, and per-transfer statistics and prints formatted tables to the log (per-request tables at `DEBUG`, the `[OmniTiming]` summary at `INFO`). This is designed for development and debugging — individual request traces, transfer bandwidth, inter-stage timing.

`OmniPrometheusMetrics` / `OmniModalityMetrics` / `OmniTransferMetrics` form the Prometheus-oriented path. They record aggregate counters, gauges, and histograms suitable for time-series monitoring and alerting. Both paths share the same source data (`StageRequestStats`, `TransferEdgeStats`) — `OrchestratorAggregator.record_transfer_tx/rx` in particular calls both the existing accumulator code and the Prometheus emit hook in the same method body. The two consumption models can run simultaneously without coupling.

The separation follows upstream vLLM's pattern of `LoggingStatLogger` vs. `PrometheusStatLogger` — same underlying data, different consumption models.

### LLM-stage phase split in `StageRequestStats`

With `--log-stats`, a stage served by a vLLM engine core (AR and generation stages) adds the engine-core phase split of the finished request to its `StageRequestStats` row:

| Field | Interval |
| ----- | -------- |
| `vllm_queued_ms` | `QUEUED` event to first `SCHEDULED` event |
| `vllm_prefill_ms` | First `SCHEDULED` event to first engine-core output (the first token for an AR stage) |
| `vllm_decode_ms` | First engine-core output to last engine-core output |
| `vllm_num_preemptions` | Number of `PREEMPTED` events |

The intervals match upstream `FinishedRequestStats`, so time spent preempted stays inside prefill or decode. The wrapped `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds`, and `vllm:request_num_preemptions` histograms, which already carry `{stage, replica}` labels, use the same intervals. Two differences: upstream subtracts an unobserved timestamp as `0.0`, and it reports a negative interval as is, while these fields leave either interval out. No Prometheus family is added.

The first engine-core output ends prefill even when it carries no token. A generation stage that emits one output when it stops therefore reports its whole run as `vllm_prefill_ms`, with a measured `vllm_decode_ms` of `0`.

`vllm_queued_ms` runs from the stage's engine core accepting the request to its first scheduling. For stage 0 this is scheduler wait. A downstream stage can also wait there for its input:

- With `async_chunk`, a downstream stage that receives chunks is submitted together with stage 0, and the request stays in `WAITING_FOR_CHUNK` until the first upstream chunk arrives. Later waits for the next chunk fall inside `vllm_decode_ms`.
- A stage with `requires_full_payload_input` stays in `WAITING_FOR_INPUT` until the connector delivers the payload.

For these stages `vllm_queued_ms` includes input wait, and with `async_chunk` so does `vllm_decode_ms`; neither measures scheduler contention alone. The split does not separate input wait. `vllm_queued_ms` is separate from `vllm_omni:request_queue_wait_s` (`pipeline_timings["queue_wait_ms"]`). That request histogram is the orchestrator admission hop plus the sum of diffusion `vllm_omni:stage_in_queue_s` samples, so those two families must not be added together.

These intervals can overlap with other timings of the same request: the upstream stage's run, the transfer times in `TransferEdgeStats` and `vllm_omni:transfer_tx_s` / `vllm_omni:transfer_rx_s`, and stage-to-stage handoff events. Do not add them together into an end-to-end breakdown of a request unless the intervals are known not to overlap and use the same clock.

Two more cases where an interval covers more than its name suggests:

- A KV-transfer sender (a stage with `kv_transfer_criteria`) keeps the request running until the KV extraction is acknowledged, and the token-less `kv_ready` output it emits still advances the last-token timestamp. `vllm_decode_ms` therefore includes the wait for that acknowledgement.
- `vllm_num_preemptions` counts `PREEMPTED` events. When the chunk coordinator moves excess running requests back to the waiting queue to respect `max_num_seqs`, it retains their KV blocks and sets their status to `WAITING`. This wait counts toward prefill or decode time without adding a preemption.

The per-request `[StageRequestStats]` table is logged at `DEBUG` (for example `VLLM_LOGGING_LEVEL=DEBUG`); at `INFO` only the `[OmniTiming]` line is printed.

Missing and zero are different. A field is `None` when its interval was not observed: a diffusion stage, `--log-stats` off, or an engine-core event that never arrived. A measured `0` stays `0`. In the `[StageRequestStats]` table a missing value prints as `None`, and, as for every other field, a row whose values are all zero or missing is hidden.

For a streaming-input request, only the output that finishes the request carries the split. On an AR stage, vLLM's output processor finishes the request only after the input stream has ended; at each earlier segment stop it applies the next streaming update instead, which restarts the request stats, so the split covers the last input segment. The last segment's `QUEUED` event can arrive with the previous segment's final output, before that restart, so its `vllm_queued_ms` may be missing. A generation stage finishes on the first output that is not a segment stop and does not restart its stats between segments, so its split spans the whole request: `vllm_prefill_ms` is the first segment's, `vllm_decode_ms` runs from the first segment's first output to the last output, gaps between segments included, and `vllm_queued_ms` is missing when a later segment was queued after the first scheduling. The duplex per-response table leaves them out (`DUPLEX_STAGE_TABLE_EXCLUDE`): they describe one engine-core request, not a response turn.

When a client opts into `return_stage_metrics`, the bounded `stage_metrics`
snapshot includes the phase split above together with stage generation,
cross-stage receive, scheduler wait, pipeline, and orchestrator dispatch fields.
`orchestrator_dispatch_wait_ms` is the sum of the time that output batches for
the request-stage spent between the event-driven replica reader enqueue and the
single serial dispatcher dequeue. `orchestrator_dispatch_wait_max_ms` is the
largest such batch wait, and `orchestrator_dispatch_batches` is the number of
batches in that sum. The fields are absent under the legacy polling loop rather
than reported as measured zeros.

With `--enable-orch-monitor`, the same opt-in snapshot also carries one bounded
`orchestrator_snapshot`: current and run-high-water central dispatch depth plus
current and run-high-water replica output-queue and inflight counts. It contains
only configured stage/replica identities; request IDs and payload data are not
used as keys or labels. Benchmark result compaction keeps these scalar/nested
diagnostics but still drops per-token latency lists.
