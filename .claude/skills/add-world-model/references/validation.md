# World Model Validation

## Freeze the comparison

Record Omni base/head, official source, checkpoint/adapter revisions, extra
patches, asset hashes, prompt/controls, seed/generator, dtype, attention,
geometry, schedule, topology, and decoder. Verify actual import locations.

| Comparison | Question answered |
| --- | --- |
| Unmodified official entry point versus Omni | Does the port preserve the reference behavior? |
| Omni offline versus session/stepwise | Does the serving mode change the result? |
| Same latents, one-shot versus streaming decode | Does incremental decoding preserve time and content? |

Keep diagnostic noise changes, alternative decoders, and precision studies
separate. If the official environment cannot run, retain its concrete failure,
complete available internal checks, and leave canonical quality unqualified.

## Capability-driven test matrix

Use [vllm-omni-test](../../vllm-omni-test/SKILL.md) for helpers, markers,
levels, and copy-paste local/CI-like commands. Select conditional rows only
when the integration implements or advertises that capability.

| Layer | Minimum meaningful evidence |
| --- | --- |
| CPU contracts | Real registry/pre/post resolution, explicit config precedence, public/model parameter propagation, independent toggle isolation (changing placement leaves op dispatch and encoder unchanged), early invalid-config and unsupported-hardware failures in both offline and stepwise modes. |
| Loader | Real tiny shards, duplicate/missing/unexpected/shape cases, actual loaded sets, released-index audit, constructed device/dtype. |
| Reference | Independently constructed official and Omni models, short trajectory first, then boundary-crossing latents and complete float output. |
| Offline/API | Actual public entry point, decoded returned media, correct controls and geometry. |
| Continuation/streaming | Multiple chunks, updates, stable output, normal flush, complete metadata, per-chunk cadence. |
| Lifecycle | A/B/A; interleaved sessions where supported; finish/abort/fault/reset followed by fresh generation; state inspected on each rank. |
| Distribution/offload | Full-output error and memory for each advertised layout against the working baseline. |
| Multi-hardware / fallback | Platform predicate coverage (CUDA/ROCm/MUSA/NPU), load/encode OOM fallback plus next-request recovery with fresh uncached input, and per-chip evidence without cross-chip substitution. |
| A/V | First/tail content, buffered short chunks, tracks, timestamps, saved media, cancellation, real codec decoding. |
| Graph/compile | Actual dispatch and replay, first/subsequent shapes, changed prompt/bucket, stable addresses, and recovery. |

The smallest usable baseline can be a supported parallel/offload layout when
the model does not fit one device. Mock external dependencies and inject
failures as needed; separately exercise the real loader, scheduler, and core
computation being claimed.

## Numerical and temporal quality

Choose exact or tolerance criteria before running. Report complete-output
MAE, MSE/RMSE, maximum absolute error, and any PSNR/SSIM definition, data range,
frame count, and aggregation. Zero MSE yields infinite PSNR.

Locate the first divergence through noise draws, prompt tokens/cropping,
camera conditions, timestep/sigma, x0/re-noising precision, clean KV, and
decode. An integer timestep label can repeat and is not a substitute for the
reference sigma lookup. Check that RNG device selection stays consistent across
stages (for example, backbone and refiner) and across platforms, and explicitly
disclose any backend arithmetic-precision shift (such as W8A16 versus W8A8)
or float-to-uint8 rounding difference between offline and streaming outputs.

Cross every state boundary touched by the change and inspect error versus
chunk index plus the full temporal result. Finite tensors, expected shapes,
and opening frames are smoke checks. Establish A/A variation when the
baseline drifts; interpret TP/SP differences against its direct-path baseline.
Qualify approximate decoders, quantization, and caches independently.

## Failure and resource checks

Inject faults at relevant prepare, denoise, clean-commit, decode, metadata,
and transport boundaries. Inspect engine/model sessions, KV references, VAE
history, and request-owned Futures/executors on every rank after release.
Exercise abort during hold/pacing waits and update/timeout races where relevant.

Confirm reset or new-request recovery using the current protocol, including
the declared A/B/A output criterion. Distinguish legitimate resident model or
graph caches from session leaks. Zero session counts alone do not establish
long-running memory stability.

## Performance protocol

Measure only requested, quality-qualified configurations. Start with a small
A/B and recheck the baseline; use A/B/A or interleaved AB/BA when variation is
material. Warm up actual geometry, prompt buckets, audio phases, graphs, and
allocator lifetimes. Changing-context chunks are not independent repetitions.

| Metric | Required boundary and context |
| --- | --- |
| SDK E2E | Call start to complete CPU output; state whether loading, compile, codec, and disk I/O are included. |
| HTTP API E2E | Client POST to the last byte of the complete MP4. For async `/v1/videos`, include status polling and the content download; report the polling interval. |
| WebSocket time to first decodable frame | Client send of `session.start` to the first frame the client can decode. An acknowledgment, init segment, or empty fragment does not count. |
| WebSocket E2E | Client send of `session.start` to receipt of the final media bytes (including any trailer) and `session.done`. Report inter-chunk gaps and post-last-frame finalization separately. |
| Generation rate | Actual delivered frames divided by the declared time; distinguish playback FPS and concurrent throughput. |
| GPU memory | Per-rank allocated/reserved, measurement stage, and collection tool. |
| Host memory | RSS/PSS, process-tree scope, and sampling interval, reported separately from GPU memory. |
| Quality | Accuracy and full-content evidence for the same configuration. |

Handle asynchronous device work and the multi-rank critical path. Do not sum
overlapped decode/commit stages. Keep instrumented dispatch/profiling runs
separate from clean timing. Place hashing, memory RPC, codec, and disk work
outside the timer unless the requested metric includes them. Match official
and Omni per-request cache clearing and warmup lifetimes.

Report repetitions, raw samples, variation, and percentile method. Speedup is
`baseline / candidate`; latency reduction is `1 - candidate / baseline`.
With five samples, nearest-rank p95 is the maximum. Treat gains within
observed baseline drift as preliminary evidence. When retaining or changing a
process-global runtime setting (such as internal format, JIT compile, or cuDNN
flags), pair an on/off A/B under identical conditions to prove necessity.

Hardware qualification is chip-specific: do not substitute measurements or
compatibility runs from one accelerator model or generation (for example,
Ascend 910B2 versus 910B4 versus 950DT, or different GPU SM architectures) for
another. Record untested chips explicitly as `not tested`.

## Contribution evidence

Reuse existing tests, examples, and benchmarks. Keep one-off artifacts outside
the source tree according to checkout rules. Bind results to their tested SHA,
inputs, and extra patches, then revalidate affected behavior after fixes.

Use [add-recipe](../../add-recipe/SKILL.md) for setup and qualification
instructions and [precheck-pr](../../precheck-pr/SKILL.md) for submission.
Include numerical metrics and generated comparison clips, scoped performance
tables, per-GPU memory, and remaining gaps. Case-study measurements are
historical evidence, not results of running this skill on a new model.
