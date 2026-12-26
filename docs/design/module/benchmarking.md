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

The DFX Omni runner resolves model IDs through ModelScope when vLLM's
`VLLM_USE_MODELSCOPE` setting is enabled. It forwards the requested revision and
`HF_HUB_OFFLINE` policy to ModelScope's snapshot resolver, so offline runs reuse
that backend's cache instead of querying the Hugging Face cache. Subfolder model
paths retain their suffix and filter the selected snapshot. Existing local model
directories and explicit MiniMax model-path overrides take precedence. When
ModelScope is disabled, the existing Hugging Face resolution behavior is retained.

The WAN2.2 NPU job uses the image's ModelScope SDK and resolves the preloaded
checkpoint offline. ModelScope 1.37.1 needs writable cache metadata even for an
offline lookup. The custom dataset repeats SGLang's fixed text prompt and skips
client tokenizer initialization, so the job needs no separate GPT-2 snapshot.
The server still uses the checkpoint's own tokenizer.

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
linear shards retain the existing BF16 fallback. HunyuanImage3 AR uses
`quantization_config: {moe: {weight: int8_per_channel_static}}` to quantize
routed experts and keep its dense linears in BF16.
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

Omni-DuplexEval server VAD reports per-reply `real_time_factor` from client
PCM arrival times. The interval starts at the first nonempty packet and ends
at the last. Its denominator excludes the last packet. Percentiles pool
measurable replies across successful sessions, with coverage reported alongside.

The probe's PCM/video streaming uses the public client's native unit boundaries:
the first frame accompanies the 1000 ms reservation, then each subsequent
1000 ms reservation. MiniCPM-o supplies the first mel window's padding inside
Stage 0; clients do not delay the first camera frame to 1030 ms.

With `extra_body.unit_receipts=true`, Omni-DuplexEval keeps the default
clock and commit path. Each client audio unit is timed from the send that
completes its input to delivery of `input_audio_buffer.unit_done`. The final
partial unit becomes ready when the commit and last packet have both been
sent. Server-generated continuation units consume no client audio.

The replay sends fixed-size packets except for the tail. With 80 ms
packets and one-second model units, packets 13 and 25 complete the first
two units. Count the clip before reserving the commit residual or sending
drain padding. A missing completion counts as a miss.

With `extra_body.clock=input`, Omni-DuplexEval sends one padded audio unit
per append. The client times each unit from send completion to its processed
receipt. Missing and late units count against the clip's expected unit count.
Silence appended to drain the response is outside that count. If a session
fails after its budget is known, the entire budget counts as missed once
so that a dropped session cannot improve the rate. A late receipt counts
as both completed and missed.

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

For `/v1/images/generations`, a DFX benchmark can set `image_warmup_batches`
to a list of prompt lists. Before the first concurrency above one, the runner
sends each group concurrently and validates all its images before starting the
next group. Warmup and measured requests use the same image parameters from
`extra_body` or `extra-body`, including image size, step count and the number
of outputs per prompt. A failed warmup stops the sweep. These requests are separate from
the per-point `num_warmups` and the measured requests. The Qwen-Image-2.1
single-GPU step sweep uses mixed-length and equal-length groups to exercise
both padded and unpadded paths. Three requests per group leave two available
to batch even if the scheduler admits the first request alone.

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

In Buildkite, a DFX pytest run exits with status 42 when all reported failures
are performance metrics exceeding baseline thresholds. Hardware steps using
the shared retry policy and opted-in AMD nightly steps rerun the job up to twice
for that status. Benchmark sweeps evaluate each point once per job.

## Qwen3-Omni dataset accuracy and performance

Backend comparison workloads can be materialized on CPU from one selected
CUDA case and uniquely selected benchmark plus an explicit backend adapter. Shared input
and quality fields follow the source; deployment and incompatible request
fields remain reviewed backend differences. Generated evidence identifies
the source, adapter, deployment (including parent YAMLs) and effective configuration. Performance
baselines belonging to the source backend are not inherited. This explicit
preparation does not expand ordinary test discovery or weekly job selection.

CUDA comparison workloads that enable evaluation inherit the selected source
case's judge configuration. The SGLang benchmark runner starts that judge
alongside the inference server and uses its endpoint for scoring. Ascend
comparisons use a CPU-only benchmark client and still need an Ascend judge
runtime for scored workloads.

CUDA generated candidates require explicit selection in a manual comparison
refresh. The uploader resolves and validates the shared source before building
an image and derives accelerator resources from that resolved case. The model
job freezes the same commit's inputs, checks the planned configuration, and
passes the frozen `resolved.json` to DFX. Its artifacts include nested source
and deployment snapshots alongside the measured results. Candidate execution
does not qualify a scene for weekly scheduling or cross-backend comparison.

The opt-in Ascend comparison smoke
uses the same Seed-TTS manifest parser without loading the vLLM runtime. It
records its single-request overrides and executed Ascend deployment separately
from the shared CUDA workload. A smoke WAV establishes response validity;
formal quality, streaming metrics and cross-backend matching require their own
acceptance evidence. Its dedicated pipeline never uploads ordinary NPU tests.

The five formal NPU adapters are steps in `test-sglang-omni.yml`. The
`vllm-omni` comparison uploader includes them when
`BACKEND_COMPARISON_PLATFORM=npu`. Each step resolves `--adapter` and runs on
Ascend A3. The same file's CUDA steps are the issue 192 H100 rows that have a
matching source and remain scheduled: Qwen3-Omni Seed-TTS C64, Qwen3-TTS
Base C64, and Qwen-Image-2.1-Turbo. HunyuanImage AR+DiT and DiT SP4 adapters
stay in the tree and are not scheduled. The scheduled steps also resolve
`--adapter`. Machine blocks come
from `mirror_hardwares`.

Qwen3-Omni's dataset scenarios use the shared DFX JSON runner. An explicit
accuracy flag selects scoring independently of concurrency. Accuracy scenarios
share their measured inference requests with performance collection and use the
complete pinned dataset. Performance-only Seed-TTS tiers use fixed manifest
prefixes with explicit sample counts. The shared DFX parameter fixture prepares
pinned sources through the existing dataset modules. JSON declares evaluator
environment, input packing, score thresholds and deployment metadata. The
ordinary runner and result writer check complete requests, audio, scoring and
metric samples, and persist diagnostics before asserting. Async-prefix Seed-TTS
requests `audio_icl`. `mean_audio_icl_ms` is the mean interval, in milliseconds,
between successive non-empty audio chunks received for successful requests, and
`num_audio_icl_samples` counts those intervals. Smoke subsets are identified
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
x 1.10, throughput and FPS x 0.90). The A2 eight-card case stores limits that
already include their margin and sets `baseline_tolerance` to 0, so the runner
does not add its default 10% to them. The comparison is inclusive at the limit.
The eight-card nightly job is measurement-only for now and runs without
`--assert-baseline`, while execution failures still fail it.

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
