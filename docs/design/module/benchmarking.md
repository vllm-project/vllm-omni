---
title: Benchmarking
kind: module
status: draft
owners:
  - "@alex-jw-brooks"
  - "@Bounty-hunter"
primary_code_paths:
  - vllm_omni/benchmarks/**
  - vllm_omni/entrypoints/cli/benchmark/**
related_code_paths:
  - benchmarks/**
depends_on:
  - entrypoints.md
  - profiling.md
validation_paths:
  - tests/benchmarks/**
  - tests/dfx/perf/**
  - tests/entrypoints/test_bench_startup.py
upstream_refs:
  - vllm.benchmarks
last_reviewed: 2026-07-16
---

# Benchmarking

Benchmarking defines reproducible workloads, metrics, warm-up, measurement,
and result metadata for comparing vLLM-Omni performance.

## Candidate invariants

### BENCH-INV-001: Results are reproducible

**Rule:** Results MUST identify the model, revision, commit, hardware,
configuration, workload, concurrency, warm-up, and measurement window.

### BENCH-INV-002: Correctness precedes performance

**Rule:** A benchmark MUST validate successful and semantically acceptable
outputs before using timings as performance evidence.

### BENCH-INV-003: Metric definitions are explicit

**Rule:** Metrics MUST state their unit, population, and aggregation.

## Safe-change guide

Test workload parsing and metric calculations with deterministic fixtures. Do
not compare materially different workloads or runtime settings.

The DFX Omni runner validates the local Silero backend before model startup
when an enabled workload requires `server_vad`. This CPU preflight uses the
effective deploy configuration, including inherited VAD model paths. It does
not create the model engine or a duplex session.

HunyuanImage distilled performance cases on A3 share the GPU workload
JSONs and DFX Omni runner. The four-device layouts are AR TP2 plus DiT SP2
(EP2, VAE patch2, image edits, concurrency 1/16), and standalone DiT SP4
(EP4, VAE patch4, image generation, concurrency 1/4).
DiT uses `quantization_config: {method: int8, quantize_experts: true}` for
online INT8 routed experts and supported dense linears. Unsupported wide
linear shards retain the existing BF16 fallback. AR uses the structured
`quantization_config: {moe: {weight: int8_per_channel_static}}` spec for
routed experts; its dense linears remain BF16 because the AR online registry
has no INT8 linear method. The diffusion shorthand must not be passed as
the AR engine's `quantization` method on Ascend.
VAE tiling is enabled.
The A3 image-edit case enables `custom_ensure_client_side_data` so the shared
dataset loader fetches the input image and encodes it as a PNG data URL before
warmup and measurement. Requests reuse that payload instead of asking the
server to download the remote image for every request. The image-edit backend
uploads fully inlined images as multipart image files, avoiding the server's
size limit for ordinary text fields. Mixed HTTP/inline image references retain
URL fields to preserve their order; their existing text-field limit remains.
Initial dataset preparation still requires access to the image source.
Two excluded warmups precede the fixed eight-step, guidance-2.5, seed-42
workloads. The A3 DiT SP4 case checks its baseline calibrated from
[NPU CI build #13654](https://buildkite.com/vllm/vllm-omni-npu-ci/builds/13654).
The A3 AR plus DiT case checks its baseline calibrated from
[NPU CI build #13665](https://buildkite.com/vllm/vllm-omni-npu-ci/builds/13665),
which completed all 16 C1 and 96 C16 measured requests without failures.
Both are independent of the GPU FP8 and legacy chat-client baselines.
The legacy diffusion runner remains available for other models.

The Realtime benchmark probe lives in `vllm_omni.clients.realtime` and reuses
the public duplex event collector. Benchmark modules import client libraries
only when executing a workload, keeping the server CLI import graph free of
client code. Metrics consume the collected events directly without a replay
copy.

The probe's PCM/video streaming uses the public client's native unit boundaries:
the first frame accompanies the 1000 ms reservation, then each subsequent
1000 ms reservation. MiniCPM-o supplies the first mel window's padding inside
Stage 0; clients do not delay the first camera frame to 1030 ms.

The Realtime benchmark client treats `server_vad_unavailable` and
`semantic_vad_unavailable` as terminal backend configuration errors. It stops
streaming and waiting while preserving the protocol error code and message.
Omni-DuplexEval and OmniInteract preserve unavailable VAD error codes and stop
readiness retries. Any unsuccessful warmup prevents the measured workload
from starting. The realtime-video backend retains its failed-warmup artifact
finalization. Ordinary transport retries and advisory errors keep their
existing behavior.
Request failures are logged with their cause, and the DFX assertion includes
the completed count and the first recorded request error.

For opted-in multi-stage serving diagnostics, DFX result JSON preserves one
compact stage snapshot per measured request. The snapshot keeps generation,
engine phase, scheduler, transfer, pipeline, and event-driven dispatch timing;
when the server orchestrator monitor is enabled it also keeps bounded queue and
inflight current/high-water values. Per-token latency arrays remain excluded so
result size is bounded by the configured request and stage counts.

DFX's opt-in `--require-baseline` validates metrics with the same 10% regression
tolerance as `--assert-baseline`, but fails when the measured hardware has no
matching baseline. Existing `--assert-baseline` callers retain their warning and
skip behavior for missing calibration. Baselines are selected by runtime device
labels; a pytest selection marker does not establish physical hardware identity.

An opt-in baseline confirmation repeats only the configured request-rate or
max-concurrency sweep point and metrics. Repeated attempts are internal
evidence, not independent report rows:
the runner replaces the first attempt's JSON with one canonical result whose
configured metrics contain the confirmed median and whose
`baseline_confirmation_result` records every attempt value, applied tolerance,
and verdict. Retry
JSON files are removed after consolidation, so nightly collection observes one
result for one sweep point. Non-confirmed baseline metrics remain hard failures
on every attempt at the standard tolerance. A confirmation policy may provide a
scalar `tolerance` or one value per sweep point; that tolerance applies only to
the configured metrics after their repeated values have been reduced to the
confirmed median.

## Qwen3-Omni dataset accuracy and performance

Qwen3-Omni's dataset scenarios use the shared DFX JSON runner. An explicit
accuracy flag selects scoring independently of concurrency. Accuracy scenarios
share their measured inference requests with performance collection and use the
complete pinned dataset. Performance-only Seed-TTS tiers use fixed manifest
prefixes with explicit sample counts. The shared DFX parameter fixture prepares
pinned sources through the existing dataset modules. JSON declares evaluator
environment, input packing, score thresholds and deployment metadata. The
ordinary runner and result writer check complete requests, audio, scoring and
metric samples, and persist diagnostics before asserting. Smoke subsets are identified
separately from full-dataset accuracy and regular performance subsets.
Numerical performance floors require
hardware-specific calibration; collect mode still checks measurement validity.
The [scenario contract](../../contributing/ci/qwen3_omni_benchmark.md) defines
the matrix, scoring, placement and reproduction commands.

## LingBot performance and accuracy

The packaged `realtime-video` backend uses the existing `vllm bench serve
--omni` lifecycle and records real streamed chunk arrivals with explicit
warmup/frame/playback policies. Typed video workload/results keep frames
separate from tokens. The common result retains `realtime_video` raw records;
the legacy script translates flags and projects that result without a separate
request loop. WebSocket compression is disabled to avoid recompressing encoded
MP4 chunks on the delivery path. Record this transport setting when comparing
results with older benchmark versions or browser clients.

Realtime-video observations enter the shared `MultiModalsBenchmarkMetrics`
aggregation with their native populations: one full request latency, TTFC,
generated FPS and client-session RTF per successful measured rollout, and
pooled steady chunk intervals selected by the protocol adapter. Frames remain
frames; text token fields are not invented. Public names and units are
registered in `vllm_omni/metrics/definitions.py`. `--percentile-metrics` selects
`e2el`, `video_ttfc`, `video_fps`, `video_rtf` and `video_steady_interval`; all
are the realtime backend's default selection, without changing other backends.
`--metric-percentiles` keeps the shared default of 99 and controls the emitted
percentile fields. The performance recipe explicitly requests 50,95,99,
including its recorded p95 baseline. Failed warmups, measured rollouts or
finalization retain raw diagnostics and prevent the entire realtime summary
from being accepted.

RTF is a dimensionless cost ratio, with a declared timing and duration scope.
Realtime `mean_video_rtf` preserves its recorded definition: wall time after
the `session.start` send completes through receiving `session.done` and draining keepalive
cleanup, divided by `received frames / target_fps`. Connection setup is
excluded; first-chunk and terminal receive time are included. Target playback
FPS can differ from the mux FPS. Ordinary video RTF prefers server-reported
generation time over resolved content duration, falling back to full request
latency when server timing is absent. Content duration resolves payload
`duration_s`, payload `num_frames/fps`, request `seconds`, then request
`num_frames/fps`. Result `video_metric_scopes.video_rtf`
identifies these distinct boundaries; realtime results also record target and
mux FPS. The values are not interchangeable across scopes. Existing baseline
keys, numeric thresholds and legacy raw-result projections retain their meaning.

LingBot performance is configured through `tests/dfx/perf` and its ordinary
recorded JSON hardware baselines. Candidate runs do not restart a live reference
or derive a calibration/CV limit. Each workload has a distinct excluded
eight-chunk warmup; six attention-window chunks and the terminal chunk are
excluded from steady cadence. Readiness does not inject an unrecorded full
rollout. The 12 FPS playback target is a measurement basis, not an absolute
acceptance gate. The H100 and A2 baselines come from recorded CI runs (latency
x 1.10, throughput and FPS x 0.90).

`tests/e2e/accuracy/lingbot_world` contains three independent numerical, WBench
and VBench tests. Each CI run captures one candidate server
lifetime, one fixed VAE replay and one 40-chunk video per existing case, with
excluded warmup. It does not check out or restart a live official reference.
After generation releases its server, the packaged `vllm bench serve --omni`
evaluation path measures numerical and native WBench/VBench results.
Each test validates its own complete input population, prints measured values
and writes its own accuracy JSON before asserting. It does not read another
test's verdict. Standard `result_acc_*.json` records use the shared
`tests/e2e/accuracy/results` sink (or `ACC_BENCH_RESULT_DIR`); capture and
evaluator diagnostics stay beneath its `lingbot_world` subdirectory. Raw
tensors, original complete videos and per-dimension/binary scores remain CI
artifacts; VBench staging symlinks do not produce duplicate video uploads. On CUDA and NPU, WBench and VBench scores are checked
against per-platform floors derived from recorded CI runs. Numerical precision
has no stored reference tensors: it checks a complete, finite replay and does
not compute tensor error, PSNR or SSIM. Generation and evaluator errors always
fail and leave score-floor comparison unavailable instead of inventing low
scores. No performance verdict depends on accuracy results.

CUDA generation uses two H100 GPUs and SP=2. NPU uses its existing four-device A2
profile, followed by CUDA evaluation; result metadata distinguishes generation
and evaluator hardware. Every accuracy leaf has a timeout of at most 120
minutes, expressing a configured bound rather than a measured duration. There
is no cohort, held-out or external calibration-delivery workflow. These accuracy
and performance workflows add no stability lane. Existing DFX stability cases
retain their legacy benchmark entry and deploy configs; the entry delegates to
the shared serving benchmark.
CPU tests/rendering establish implementation contracts; matching-source native
runs are still needed to establish actual accuracy, performance and capacity.

## Current streaming-audio result fields

The `openai-chat-omni` benchmark starts audio TTFA only when a nonempty audio
chunk is accepted into its audio buffer. Empty or invalid base64 chunks,
unparsable or empty WAV chunks, and WAV chunks with inconsistent audio
parameters do not start TTFA or extend the audio generation interval. RTF
uses the interval from request start through the last accepted audio chunk
divided by decoded audio duration. Text timing is independent of audio timing.

When audio metrics are selected or any audio measurement is observed, results
include `audio_request_metrics`. Use `--save-result --save-detailed` to retain
these per-request rows in the benchmark JSON, including failed and audio-less
replies in original request order:

| Field | Meaning |
| --- | --- |
| `request_index`, `request_id` | Input position and request identifier. |
| `success`, `error` | Request outcome; failures remain in the result. |
| `start_time` | Request start from `perf_counter`, in seconds; not Unix wall time. |
| `latency` | End-to-end request latency, in seconds. |
| `audio_ttfp` | Time from request start to first accepted audio chunk, in seconds. |
| `audio_duration` | Decoded audio duration, in seconds. |
| `audio_frames` | Decoded PCM frame count, not codec-token count. |
| `audio_rtf` | Dimensionless audio generation interval divided by audio duration. |

Missing, nonfinite or nonpositive measurements are serialized as `null`, not
zero-valued observations. Downstream analysis must retain failure and missing
audio counts instead of treating missing measurements as fast requests. These
are client benchmark measurements, distinct from server Prometheus metrics.
