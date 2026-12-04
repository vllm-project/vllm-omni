# Qwen3-Omni MRv2 performance

For streaming workloads, `qwen3_omni_moe_codec.yaml` opts into one-frame first
audio on CUDA and length-grouped codec graphs on CUDA/ROCm. It keeps Thinker
prefix caching disabled. The base turn-serving profile enables that cache on
CUDA and uses a four-frame first chunk. Existing deployments can continue using
`qwen3_omni_moe_mrv2.yaml`, a compatibility alias for the codec profile.

This model adaptation builds on #8184's existing stage runtime and output
contracts. It adds Talker CPU metadata parsing, sampled-token embedding
handoff, an optional first-frame decoder, length-grouped Code2Wav graph
buckets, and opt-in incremental short-KV code prediction. The H200 profile
also enables conservative fused sampling and bounded cuDNN algorithm search.
The shared predictor keeps the upstream re-prefill helper and its default
sampling behavior; short KV is explicitly selected by the deployment profile.

Use `vllm_omni/deploy/qwen3_omni_moe_mrv2_h200.yaml` for the experimental H200
profile. Preserve a control with `code_predictor_fused_sampling=false` and
`codec_cudnn_benchmark=false` when C64 P99 is the primary requirement.

The experimental connector option `code_predictor_fused_seeded_uniforms: true`
combines the request-local residual-codebook random draws into one CUDA kernel.
It retains the native FP32 Philox values and generator offsets for independent
seeded rows with vocabulary 2048, including reordered requests and graph padding.
The runner stages seeds and counters outside graph replay. Unseeded, mixed,
shared-generator and unsupported tensor layouts keep native draws. This is an
opt-in CUDA path tied to ATen's 2048-element uniform draw mapping; changing that
mapping requires rerunning the GPU value/state parity tests before enabling it.
Model quality and end-to-end speed still require workload measurements.

## CUDA throughput profile

`qwen3_omni_moe_mrv2_throughput.yaml` combines request-owned Code2Wav state,
Talker text-projection caching and fused seeded residual-codebook draws. It
uses one replica on two GPUs: Thinker on GPU 0, Talker and Code2Wav on GPU 1
with MPS. Audio starts with four codec frames and continues in 25-frame chunks.
The profile explicitly disables the chunk ramp and direct first audio from the
Talker so that it keeps this schedule when the base deployment changes.
Thinker uses 16-token KV cache blocks so prefix caching can reuse more
complete blocks from short shared prompts.
The standard deployment remains unchanged.

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
  --deploy-config vllm_omni/deploy/qwen3_omni_moe_mrv2_throughput.yaml
```

Code2Wav retains transformer and convolution history in 32 request-owned slots.
A request that misses slot admission uses the windowed decoder throughout
its stream. A sequence gap also switches the request to that decoder, which
reconstructs history from the transmitted left-context frames. Deployments
that enable `codec_chunk_ramp` use the windowed decoder from the first chunk.
The projection
cache accepts only explicitly tagged static text embeddings and is disabled
for LoRA and resumable requests. The retained projection storage is capped at
300 MiB per Talker worker by default. Set
`talker_text_projection_cache_max_mib` in the connector's `extra` to set a
different budget. A miss beyond the budget projects the embedding directly.
Weight reload clears the entries and resets the storage count.

cuDNN search restores process settings on exit and has startup cost. Kernel
arithmetic is not bitwise-equivalent; the first-frame decoder uses additional
model memory. `vllm_omni/deploy/qwen3_omni_duplex_mrv2.yaml` runs these MRv2
stages for duplex. Qwen duplex submits each committed utterance as a new
request, so it uses the turn-mode data plane. Turn-mode measurements do not
establish duplex latency or interruption behavior.

First-frame delivery requires `talker_first_audio: true` in connector extra,
a one-frame initial codec chunk, CUDA, a local single-rank Talker and prefix caching disabled.
Other deployments retain the regular Code2Wav path.
`codec_fused_snake` explicitly opts CUDA profiles into fused decoder blocks;
profiles that do not opt in retain their original blocks and indexed text cache.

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
The inner NPU decoder captures up to 32 exact tensor signatures while the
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
The duplex profile remains on MRv1.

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

## Ascend prefix cache

The default Thinker prefix cache is enabled on CUDA for V1 and V2. NPU keeps
it disabled by default until cold/hit Thinker token parity is established;
set `enable_prefix_caching: true` on stage 0 to opt in. Talker and Code2Wav
retain disabled prefix caching. When enabled, the NPU V2 AR runner
initializes the Omni stage-output cache after native Ascend KV setup; KV
reuse alone would omit the cached Thinker rows needed by the Talker. The
shared cache manager restores hidden and multimodal output rows on hits
using its synchronous non-CUDA copy path. Duplex and the separate
experimental profiles retain their explicit settings.
