# Qwen3-Omni streaming performance

## Default CUDA turn serving

`vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni` selects
`qwen3_omni_moe.yaml`. On CUDA, the Thinker runs on GPU 0 with 16-token KV
blocks for shared prompts. Code2Wav shares GPU 0 with the Thinker through MPS. The Talker runs on GPU 1.
The Talker caches static text projections and fuses seeded residual-codebook
draws. Audio starts with four codec frames and continues in 25-frame chunks.
The CUDA Thinker uses a 0.92 memory fraction to leave room for a full-context KV cache on H100 80 GB.

Code2Wav retains transformer and convolution history in 64 request-owned slots.
A request that misses slot admission uses the windowed decoder throughout
its stream. A sequence gap also switches the request to that decoder, which
reconstructs history from the transmitted left-context frames. Deployments
that enable `codec_chunk_ramp` use the windowed decoder from the first chunk.
Eager and synchronous deployments also bypass the stateful decoder. A recoverable
CUDA graph capture failure uses windowed decoding, with eager execution if the
windowed graphs could not be captured.
The projection cache accepts only explicitly tagged static text embeddings and is disabled
for LoRA, resumable requests and Thinkers configured for weight transfer. The retained projection storage is capped at
300 MiB per Talker worker by default. Set
`talker_text_projection_cache_max_mib` in the connector's `extra` to set a
different budget. A miss beyond the budget projects the embedding directly.
The key includes a digest of the CPU embedding that the Thinker sends. A
stage-local Thinker reload or a different replica can therefore reuse a
projection only for matching input values. Reloading or resetting Talker weights clears its entries. Reloading Code2Wav weights releases
the windowed and incremental graphs and clears slot history before rebuilding
the Snake activation buffers.

The fused RNG kernel preserves native FP32 Philox values and generator offsets
for independent seeded rows with vocabulary 2048, including reordered requests
and graph padding. When fusion is enabled on CUDA, the Talker warms the kernel
at startup using one row and a private generator. Unsupported layouts and shared
or unseeded generators use the native draws. Changes to ATen’s uniform draw mapping require checking the
CUDA value and generator-state parity again.

One English SeedTTS C64 run per setting on the same two L20X GPUs at
`3502835e5f` isolated `code_predictor_fused_seeded_uniforms`. With fusion
enabled, mean Talker step time fell from 33.44 to 24.52 ms and throughput rose
from 34.34 to 43.95 requests/s. Mean client text TTFT rose from 75.18 to
108.87 ms. Each setting completed 1,088 requests after 64 warmups.
[Timings and paired outputs](https://github.com/psv666/vllm-omni/tree/975637d165354859ca69ba8b1396eb17430ff04a/review-3502835/seedtts)

## CUDA turn serving at high concurrency

The default launch captures prefill graphs through 1,024 tokens for the
Thinker and 224 for the Talker. Deployments using `qwen3_omni_moe.yaml` as
their `base_config` inherit these defaults. A child can replace the Talker
compilation block or Code2Wav placement and memory budget under `stages`.
Explicit `platforms.cuda.stages` overrides still take precedence.
The CUDA chunk boundaries and left context stay the same.

Once a non-resumable stream has finished, emitted EOS and drained its text
queue, the Talker reuses the pad embedding. The Talker selects the final
codec row of each request from the completed CPU snapshot and keeps only
valid frames. Interior frames accumulate locally until a packet boundary or
the final flush.

The stages publish complete packets using the [single-consumer shared memory path](feature/omni_connectors/shared_memory_connector.md). They must share the same Linux `/dev/shm` namespace.

The default CUDA deployment sets `inline_short_text` for at most three user or system messages
of up to 2,048 characters each. Each message must be a string or one text
part. Tools, documents, request templates and deferred multimodal inputs
use the asynchronous path. Inline rendering preserves the cache salt and
trades event-loop time for fewer dispatches. Check first
audio and tail latency as well as throughput for your workload.

## Ramped streaming profiles

The H200, duplex and non-CUDA deployments use the codec chunk ramp
`[1, 2, 4, 8, 16, 25]`. Eligible CUDA Talkers can deliver the first frame
directly. H200 and duplex keep the Thinker prefix cache off.

This model adaptation builds on #8184's existing stage runtime and output
contracts. It adds Talker CPU metadata parsing, sampled-token embedding
handoff, an optional first-frame decoder, length-grouped Code2Wav graph
buckets, and opt-in incremental short-KV code prediction. The H200 profile
also enables conservative fused sampling and bounded cuDNN algorithm search.
The shared predictor keeps the upstream re-prefill helper and its default
sampling behavior; short KV is explicitly selected by the deployment profile.

Use `vllm_omni/deploy/qwen3_omni_moe_h200.yaml` for the experimental H200
profile. All three stages share GPU 0 under an external MPS daemon. The
effective CUDA memory fractions are 0.60, 0.22 and 0.06. The inherited
stage 2 CUDA budget takes precedence over the top-level 0.10. This profile
keeps the first-frame decoder and disables incremental codec state.
Preserve a control with `code_predictor_fused_sampling=false` and
`codec_cudnn_benchmark=false` when C64 P99 is the primary requirement.
cuDNN search restores process settings on exit and has startup cost. Code2Wav
skips it under `VLLM_BATCH_INVARIANT=1`: autotuning picks algorithms by
measured time, so separate processes could decode the same codes into
different audio, and with vLLM's per-operator TF32 settings `cudnn.flags()`
fails on PyTorch 2.14. Kernel arithmetic is not bitwise-equivalent; the
first-frame decoder uses additional
model memory. `vllm_omni/deploy/qwen3_omni_duplex.yaml` runs these MRv2
stages for duplex. It keeps Code2Wav on GPU 1 with the Talker for first-frame
delivery and uses a 0.10 decoder budget. It opts out of the added prefill
graph sizes, atomic chunk publication, compact frames and inline rendering.
Qwen duplex submits each committed utterance as a new
request, so it uses the turn-mode data plane. Turn-mode measurements do not
establish duplex latency or interruption behavior.

First-frame delivery requires `talker_first_audio: true` in connector extra,
a one-frame initial codec chunk, CUDA and Talker prefix caching disabled.
The Talker and Code2Wav must each have one single-rank replica on the same local GPU.
The launcher also checks that both stages share a weight source,
download directory, Hugging Face configuration, dtype and codec kernel settings.
For remote weights, both workers must use the same download backend and endpoint.
Hugging Face workers resolving a mutable revision must share a download directory
or Hub cache. ModelScope workers must share their ModelScope cache even with an
explicit download directory or commit hash, because offline loading reads the
cached repository. Before starting workers, the launcher compares the actual
model paths from vLLM. Both stages must load the same local checkpoint directory
or the same resolved Hugging Face commit. For a matching remote commit, both
loaders receive its full hash. Before pinning a branch or tag, the launcher
checks that each worker uses its Hub endpoint, cache and offline settings.
Workers with a different resolution context keep the requested revision and
use Code2Wav for the entire stream. If the snapshots differ or a remote commit cannot
be verified, Code2Wav decodes the entire stream. Each API frontend uses the
weight-update dependency established by the process that launched the workers.
Externally placed Code2Wav workers, deployments with dynamic replica membership
and stages configured for independent weight updates use Code2Wav for the entire
stream. With one API
frontend, drain requests before calling `reload_weights` or `reset_weights` on
either stage. Both operations release the Talker's first-frame graphs before
changing weights. Subsequent requests use Code2Wav for the entire stream until
restart, even if the weight change fails. With multiple API frontends, each
frontend tracks its own requests, so the shared Talker rejects both operations
while first-frame delivery is active. Set `talker_first_audio: false` at
startup if those deployments need to reload or reset weights.
Graph memory estimation and warmup both cap the Talker's first-frame graph
batch sizes at its scheduler's `max_num_seqs`.
The extensible KV cache measures available memory with the serving graphs resident.
Other deployments retain the regular Code2Wav path.

### Override or roll back the default CUDA codec settings

To keep the four-frame first packet and 25-frame continuations but use the
windowed decoder for every request, set `codec_state_slots: 0` under
`platforms.cuda.connectors.connector_of_shared_memory.extra`
in the default file or in a custom overlay.

To restore the upstream ramp and direct first-frame delivery on eligible CUDA
Talkers, place this overlay alongside `qwen3_omni_moe.yaml` or set
`base_config` to its absolute path. The CUDA connector settings take
precedence over the top-level connector settings. The optional 16 MiB budget
below overrides the Talker's 300 MiB default independently of the codec.

```yaml
base_config: qwen3_omni_moe.yaml
connectors:
  connector_of_shared_memory:
    extra:
      talker_text_projection_cache_max_mib: 16
platforms:
  cuda:
    connectors:
      connector_of_shared_memory:
        extra:
          codec_state_slots: 0
          codec_chunk_ramp: [1, 2, 4, 8, 16, 25]
          talker_first_audio: true
    stages:
      - stage_id: 2
        devices: "1"
        gpu_memory_utilization: 0.1
```

For a two-step ramp, use `codec_chunk_ramp: [1, 25]` at the same CUDA path.
Set `talker_first_audio: false` there, or set
`VLLM_OMNI_TALKER_FIRST_AUDIO=0` in the server environment, to send the first
frame through Code2Wav. To also disable grouped window graphs or fused
Snake kernels, set `codec_graph_batch_sizes: []` or set both
`codec_time_major_conv: false` and `codec_fused_snake: false`, respectively, in
the same connector settings. The Thinker prefix cache is configured on stage 0.

`codec_time_major_conv` (requires `codec_fused_snake`, CUDA with Triton only;
enabled by default on CUDA in `qwen3_omni_moe.yaml` and inherited by
`qwen3_omni_moe_h200.yaml`, off in `qwen3_omni_duplex.yaml`)
runs Code2Wav's upsample and decoder convolutions through Qwen3-TTS's
time-major conv stack (`tokenizer_12hz/time_major_stack.py`): one tensor-core
GEMM per convolution on `[batch, time, channels]` activations. Off CUDA or
without Triton it falls back automatically to the reference decoder. Decoding
semantics are unchanged; the stack applies Code2Wav's two-sided transposed-conv
trim, and arithmetic is not bitwise-equivalent to the NCT path. It keeps
GEMM-layout weight copies outside `state_dict()` (~108 MiB in BF16, ~216 MiB
in FP32; doubled when `talker_first_audio` is enabled). The copies survive
`release_cudagraph()` and are dropped and rebuilt on weight reload. Like the
other codec
kernel options, the Talker's first-frame decoder must use the same setting as
Code2Wav, so set it in the shared connector extra. Streaming requests admitted
to a `codec_state_slots` slot are decoded by the stateful `CodecStream` and do
not use the stack; non-streaming decodes, windowed fallback rows and the
first-frame decoder do.

## Measured effect of the codec defaults

One run per configuration on two NVIDIA L20X GPUs with the default stage
placement with `Qwen/Qwen3-Omni-30B-A3B-Instruct`, the default
deploy YAML and `vllm-omni bench serve --omni` on seed-tts English with
`--seed-tts-wer-eval` (20 prompts at concurrency 1, 256 at concurrency 16).
The control is main at `67688ee17a`, which ran the regular Code2Wav path. The
tuned defaults are this change at `ee0f38a38d`; that server logged in-stage
first-frame decoding and captured decoder graphs for batch sizes `[1, 2, 4, 8]`.
Both used vLLM 0.34.0. Each server ran from its own checkout:

```bash
export VLLM_USE_FLASHINFER_MOE_FP16=0
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 28931 \
  --stage-init-timeout 1200 --init-timeout 2400 --log-stats
```

The benchmark used `--max-concurrency 1 --num-prompts 20`, then
`--max-concurrency 16 --num-prompts 256`, against each server:

```bash
# Run the WER model on the second GPU.
export SEED_TTS_EVAL_DEVICE=cuda:1
vllm-omni bench serve --omni --port 28931 --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --backend openai-chat-omni --endpoint /v1/chat/completions \
  --dataset-name seed-tts --dataset-path /path/to/seed-tts-eval \
  --disable-shuffle --no-oversample \
  --max-concurrency 16 --num-prompts 256 --num-warmups 3 \
  --seed-tts-wer-eval --print-stage \
  --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf,audio_duration \
  --extra-body '{"modalities":["text","audio"],"task_type":"Base"}' \
  --save-result --result-dir results --result-filename tuned_c16.json
```

| Concurrency | Metric | Control | Tuned defaults |
| --- | --- | ---: | ---: |
| 1 | Mean / P99 audio TTFP (ms) | 82.8 / 108.7 | 54.1 / 82.2 |
| 1 | Mean TTFT (ms) | 32.1 | 31.5 |
| 1 | Mean audio RTF | 0.104 | 0.107 |
| 1 | WER | 4.09% | 4.09% |
| 16 | Mean / P99 audio TTFP (ms) | 221.4 / 416.0 | 117.7 / 311.0 |
| 16 | Mean TTFT (ms) | 75.8 | 78.5 |
| 16 | Mean audio RTF | 0.246 | 0.255 |
| 16 | Audio throughput (audio s / s) | 66.1 | 63.5 |
| 16 | WER | 2.66% | 2.42% |

Each configuration ran once, so the roughly 3% RTF and throughput differences
are not separated from run-to-run noise.

## ROCm generation stages

The default `qwen3_omni_moe.yaml` selects MRv2 for Thinker, Talker and
Code2Wav on ROCm. It preserves the ROCm stage-0 prefix-cache disable and keeps
Code2Wav eager because its MIOpen transposed convolutions are not safe inside
the outer graph capture. Async chunks, sampling defaults and the three-stage
payload contract are unchanged.

This runner migration does not enable the H200 profile's CUDA graphs, fused
sampling, cuDNN search, first-frame decoder or CUDA-only kernels on ROCm. It
does not by itself establish ROCm performance or audio-quality qualification;
the exact ROCm deployment remains subject to hardware CI.

## Ascend generation stage

The default `qwen3_omni_moe.yaml` selects MRv2 for Thinker, Talker and
Code2Wav on NPU. The NPU generation runner combines the shared Omni V2
chunk lifecycle with Ascend request state, input batches and forward context.
Code2Wav does not build AR attention metadata or sample tokens, so it retains
the generic Omni model state instead of the Thinker/Talker Ascend attention
adapter. Startup skips language-model token warmup and retains model-owned
auxiliary graph capture.

The outer generation forward runs eagerly with exact codec input shapes.
By default, the NPU decoder captures up to 32 exact tensor signatures while the
stage loads: one row for each start window (initial chunk or ramp), then the
steady chunk-plus-left-context window for every row count up to the
remaining budget (or `codec_graph_batch_sizes`). The runner is then frozen:
other signatures run eagerly, and no capture happens on a live request.
Replays use no frame or batch padding and return owned outputs, so later
replays cannot overwrite earlier audio. A capture failure fails stage
startup; `enforce_eager: true` on stage 2 disables inner graphs. NPU audio uses the synchronous
host materialization path before the native data plane publishes output and
releases each chunk slot. CUDA retains its asynchronous output path. This
adaptation alone does not establish a performance or audio-quality gain.
The NPU duplex profile also selects MRv2. Duplex audio and interruption behavior
still need separate validation on Ascend hardware.

Non-streaming NPU Code2Wav uses longer windows: 300 codec frames for the
first chunk and 325 for subsequent chunks including left context. It caps
each decoder batch at 8 rows and captures both windows for row counts 1–8
(or fewer when the stage's `max_num_seqs` is smaller). Larger batches are
split in row order before temporal chunking. The same limit applies with
`enforce_eager: true` and to uncaptured tail windows. This bounds decoder
activation pressure while preserving each request's existing chunk trimming;
it does not cap memory for model weights or accumulated output waveforms.
Changing the decoder batch shape can change BF16 numerical results, so this
split does not promise bitwise equality with an unsplit batch. Audio-quality
acceptance requires representative speech inputs in addition to shape and
trimming regressions.
The limit is separate from request concurrency and does not change the
streaming graph plan. Talker and Code2Wav share a device in the default NPU
deployment, so graph-count limits alone do not provide a memory budget for
these longer non-streaming windows (#10090).

## Ascend streaming profile

`qwen3_omni_moe_npu_optimized.yaml` targets BF16 streaming on three Ascend
devices. It inherits the `[1, 2, 4, 8, 16, 25]` codec ramp and enables Thinker
prefix caching and `FULL_AND_PIECEWISE` graphs for both Thinker and Talker.
The Talker captures decode and MTP graphs for batches of
`[1, 2, 4, 8, 16, 32, 48, 64]` requests. For example, a batch of 61 requests
can replay the 64-request MTP graph, which includes the predictor computation.
The predictor's standalone graphs still cover up to 16 rows.

Mixed prefill and decode steps are bucketed by total tokens. For example,
60 requests with 111 scheduled tokens can use the 128-token piecewise graph.
The profile extends the prefill list beyond 64 to 96, 128, 160, 192, 256 and
384 tokens. Larger mixed steps run eagerly.

Extra captures increase startup work and memory usage. Recheck audio quality,
first-packet latency and throughput for your own traffic.

The NPU connector's `extra` settings control the speech stages.

- `code_predictor_npu_frame_kv` reuses keys and values across residual
  codebooks within one frame. Each frame starts with cleared state.
  The BF16 predictor captures private graphs for buckets up to 16 rows.
  Larger buckets, changed sampling settings and outer graph capture use
  the incremental forward directly. Frame graphs require the static top-p
  mask and implicitly enable `code_predictor_npu_static_mask`.
- `code_predictor_npu_cache_uniforms` reuses FP32 draws for repeated
  seed and offset pairs on the same stream. It advances each request's
  generator and holds at most 30 MiB per Talker. Distinct seeds may yield
  few hits. Unseeded requests follow the regular sampling path.
- `codec_npu_upsample` packs the trimmed transposed convolutions after
  weight loading and evaluates adjacent samples with matrix multiplication.
- `codec_npu_padded_replay` enables grouping and padded graph replay for
  streaming audio. The decoder derives the windows from the chunk ramp and
  left context, including the steady window. It pairs each window with
  powers of two up to the scheduler limit and the 32-graph budget. This
  profile uses six windows (`1, 3, 7, 15, 31, 50`) and five batch sizes
  (`1, 2, 4, 8, 16`) for 30 graphs. To choose batch sizes, set
  `codec_graph_batch_sizes`. Single-row windows and then steady-window
  batches take priority if the combinations exceed the budget.
  The streaming decoder groups rows by window length to minimize the total
  padded frame count plus a 70-frame penalty per replay to account for stacking
  and launch overhead on 910B1. The planner sorts rows by length and finds
  the cheapest way to cover each prefix. Each candidate graph takes as many
  of the longest rows as it can hold because removing rows cannot increase
  the cost of covering the rest. For example, 17 full windows can use the
  existing 1-row and 16-row graphs. Each group
  uses the smallest covering area. The decoder removes extra rows and trailing
  samples and restores request order. If any window exceeds the captured
  widths, the entire batch follows the original eager fallback.
  Set `codec_npu_padded_replay: false` for exact-shape capture.
  Changing BF16 execution shapes can change audio samples.

## Ascend prefix cache

The default Thinker prefix cache is enabled on CUDA only. On NPU, cold/hit
Thinker token parity still needs to be established; set
`enable_prefix_caching: true` on stage 0 to opt in. Talker and Code2Wav
retain disabled prefix caching. When enabled, the NPU V2 AR runner
initializes the Omni stage-output cache after native Ascend KV setup; KV
reuse alone would omit the cached Thinker rows needed by the Talker. The
shared cache manager restores hidden and multimodal output rows on hits
using its synchronous non-CUDA copy path. Duplex and the separate
experimental profiles retain their explicit settings.
