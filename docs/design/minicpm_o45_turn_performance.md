# MiniCPM-o 4.5 turn-mode performance

The default `minicpmo_4_5.yaml` uses the native runner for all three stages.
CUDA selects FlashAttention for the Talker. All
three duplex stages keep `async_chunk: true`. CUDA turn serving sends the
completed Thinker payload to the Talker. The CUDA Turn profile enables
Thinker Ngram and native KV prefix caching. XPU and MUSA remain unqualified.
The Thinker can restore cached outputs when an
overlay disables speculation and enables caching. MRv2 restores `latent`,
`latent_input_ids` and `latent_positions` together. Duplex profiles keep
caching disabled for their mutable KV window.

The MRv2 output-cache opt-in requires an explicit `session_mode: turn` on
the Thinker model config. A missing mode does not advertise output-cache
support. The output cache refuses stage-0 speculative decoding, so an MRv2
Thinker with a `speculative_config` reuses native KV only and keeps prefix
caching on (see "Thinker prefix cache with drafts" below).

Turn mode uses the stage-level MRv2 contracts from #8184. Thinker emits live
latent metadata outside graph replay; Talker keeps codec history and EOS
control on device. Code2Wav reuses mainline Whole-Euler Flow graphs and shared
prompt state. Eligible CUDA CFM shapes use tiled attention in the fused DiT
body; unsupported shapes retain the existing attention fallback.

The default asynchronous CUDA deployment groups up to eight Code2Wav rows
per microbatch. Each vocoder replica caches up to sixteen reference setups
so requests with the same conditioning can reuse the computed state.
The CUDA flow encoder packs its self-attention query, key and value projections
and passes the learned relative-position bias and padding mask to PyTorch
scaled dot-product attention. Set `flow_cuda_relative_sdpa: false` in the
CUDA connector options to use the checkpoint's original attention path.

## Ascend profiles

The Ascend two-device Turn profile (`minicpmo_4_5_2device_turn.yaml`) uses
reference-affine Code2Wav routing and FP16 CFM. Split Turn Talker replicas
reuse a 256-token graph for short single-request decode and qualify compact
batches of 9–15 rows against the reference path.

Turn Thinker prefill uses the model runner's graph dispatcher. There is no
per-length graph cache or request-time qualification. Decode-only mode
leaves prefill on the regular forward path. With native full graphs, the
attention builder supplies live sequence lengths, page tables and slot
mappings. Shapes outside the configured graph capacities use the runner's
regular fallback. Talker prefill retains its own KV and output checks.

The two-device NPU Turn profile uses FULL graphs for the Thinker.
Single-device Turn defaults to FULL_DECODE_ONLY. Duplex keeps its own
graph policy, including the FULL prefill buckets 80, 96, 160, 240, 320
and 400 on eligible colocated 910B1 deployments.

Only the Turn Thinker automatically separates multiples of 16 from
shorter rows in each tile when using FULL. Rounding an unaligned batch up to an aligned
shape can change BF16 projections and leave different KV values in
the prefix cache. This profile limits prefill graphs to 256 scheduled
tokens per batch, without reducing the 40960-token context. With a
sparse or separate prefill grid, a batch that would cross an alignment
boundary falls back instead of adding more capture sizes. Dense shared
grids keep the 8-token bucket only if truncation frees a capture slot.
FULL uses the same token-keyed table for decode, even with separate
decode request sizes. With DP=1, the default policy removes larger
buckets from both paths when any bucket fits the cap. For example, a 512-token decode then runs eager.
If every bucket exceeds 256, the runner warns, preserves the original
table for decode and runs prefill eagerly.

When `compile_sizes` covers every shared capture size, including through
`["cudagraph_capture_sizes"]`, the runner preserves the compiled grid.
Decode keeps its original buckets. Prefill uses eager execution for
unsafe padding and for buckets above 256 tokens.

With `data_parallel_size > 1`, prefill bypasses replay because cross-rank
padding can change the local shape. The decode grid stays unchanged.
MRv2 requires
`prefill_context_parallel_size=1` and rejects larger values at startup.
Longer prefills use the regular forward path. A long prompt sharing a batch with
decode uses eager execution even for a short final chunk. All-visual
prefills with `minicpmo_visual_a16_prefill` also bypass graph replay.
The retired `minicpmo_prefill_graph_startup` option emits a warning.
Set stage 0 `compilation_config.cudagraph_mode` to `FULL_DECODE_ONLY`
to disable prefill graphs.

Turn shares the two-device layout and connector settings with Duplex.
Its stage 2 `additional_config` replaces the Duplex map so reference routing
uses the runtime defaults for graph limits and scheduling. Nesting that
map under `engine_extras` would also inherit the Duplex batching policy.

The profile retains five CFM steps and 32 codec frames per chunk. It selects
up to 50 codec frames of acoustic reference and retains 50 mel frames of
streaming history. These windows can change generated audio. Compare WER,
speaker similarity and listening quality on representative voices before rollout.

On Ascend MRv2, the MiniCPM-o Talker selects fused or compact decode graphs,
short-context replay, and short eager prefill using runtime eligibility.
The Ascend runner logs a warning if a custom deployment still supplies a
retired prefill or decode flag.
The NPU K-step fallback skips the remaining slots after every request in an
HTTP batch has stopped.
The MiniCPM-o Talker excludes `ScatterPaKvCache` from the static attention backend.

The Ascend encoder graph cache defaults to four entries. Set
`encoder_max_npu_graphs: 0` to disable it. Existing configurations with an
explicit `encoder_enable_npu_graph: false` still disable capture.

On both one-card and two-card deployments, Talker groups eligible single-request
prefills of 7–64 tokens into 32- and 64-token graphs and validates each live length
before direct replay. Padding stays inside the request's own KV pages, and the
runner returns only the live hidden rows. If a bucket fails validation, requests in that bucket use the reference path. The bucket must fit within the request's last KV page.

The one-card profile provides the shared Code2Wav tail graph settings. Its
Code2Wav stage defaults to `async_scheduling: false` and accepts a stage
override. The two-card profile applies synchronous scheduling to its primary
Code2Wav replica through the connector policy.
It also sets `secondary_vocoder_tight_memory` in the connector's `extra`
configuration, which limits the secondary replica's prompt caches, microbatch
size, and attention-cache copy chunks. On Ascend, the duplex MRv2 Thinker uses
the native draft gather for synchronous DSpark.

The Ascend MiniCPM-o MRv2 Thinker automatically selects per-request RoPE
for compatible YaRN configurations with a 10,240-token native context and
prefix caching disabled. Explicitly enabling per-request RoPE requires
the MiniCPM-o Ascend worker, which updates the position offsets for each batch.
Set `per_request_rope: false` in the Thinker's `additional_config` to use
only the configured YaRN table.
The shared Ascend deploy profile sets `vision_resampler_max_frames: 16` for
the padded vision path. In an overlay, set this key under
`engine_extras.additional_config` in the Thinker entry in `platforms.npu.stages`.
The Ascend platform entry takes precedence over the shared stage entry.
Set the limit to `0` to resample the entire padded batch together.
When the option is absent, the Ascend padded path uses a limit of 16 with
the default vision encoder batch size and resamples the entire batch with a
custom vision encoder batch size.
Thinker batches with both decode rows and a prefill exceeding the batch token
budget use eager execution.

The [two-card Ascend deployment recipe](gh-file:recipes/OpenBMB/MiniCPM-o-4_5-Ascend.md)
inherits these settings and defines a 40,960-token Thinker, a 4,096-token
Talker, two Talker and two Code2Wav replicas, and five-step CFM.
Its Thinker reserves 16 GiB for KV on the NPU that also hosts a Talker and a
Code2Wav replica. Long-prefill activations share that device memory budget.
Local Talker replicas use the stage pool's default round-robin routing.
The `alternate` routing policy is also accepted under its legacy name
`half`.

## Turn prefix-cache memory

The persistent stage-output cache is a pageable CPU mirror, not a second
GPU KV pool. `stage_prefix_cache_config` takes its `num_blocks` from the
Thinker KV configuration. `PrefixBlockPool` allocates one tensor per cached
key, shaped `[num_blocks, block_size, width]`; recycled KV slots overwrite
the corresponding output rows. There is no independent output-cache block
budget or deploy knob.

The Thinker caches hidden states and `latent` separately, plus
`latent_input_ids` and `latent_positions`. Mirror tensor storage is therefore
`num_blocks * block_size * sum(width * element_size)` across those keys.
For BF16 hidden states and latents of width `H`, with int64 ids and positions,
this is `num_blocks * block_size * (4 * H + 16)` bytes. Slot bookkeeping,
materialized hits and output payloads consume additional host memory.
Pinned host staging is separate: per key it uses
`staging_depth * staging_capacity_tokens * width * element_size` bytes.
Capacity follows `max_num_batched_tokens` (falling back to `max_model_len`);
MRv2 uses depth at least `max(4, 2 * max_concurrent_batches + 1)`.

`PrefixCacheConfig.gpu_staging_bytes` defaults to 512 MiB for device rows
awaiting a host copy. Budget pressure flushes pending copies; it is not a
hard peak-memory bound, since one reservation can exceed it when no tasks
remain pending. The Talker reserves its own 4 GiB CUDA KV cache.

## Runner and codec behavior

The CUDA turn profile and the opt-in duplex H200 profile enable
ordinary TF32 for CFM DiT GEMMs within Code2Wav forward/capture only
(`torch.backends.cuda.matmul.allow_tf32` on dense QKV/MLP, Triton
`input_precision="tf32"` on tiled attention). This is not compensated TF32x3.
The previous process matmul policy is restored afterwards. cuDNN's TF32 policy
is independent. TF32 changes rounding.
The CUDA duplex profile uses MRv2 on all three stages.
The H200 profile inherits matching FP16 Flow and attention caches. Forcing
BF16 storage caches disables fused CFM and its dependent slot pool.

The shared Code2Wav backend defaults to the fused CFM body on CUDA and NPU,
and on ROCm when FP16 CFM or full-flow precision is selected, subject to
architecture and attention-cache eligibility. CUDA accepts matching FP32 or
FP16 estimator/cache types; ROCm accepts matching FP16 types; NPU accepts
matching FP32 or FP16 types. CUDA FP32 fusion requires TF32 to be allowed. With
`token2wav_float16: true` or `cfm_float16: true`, CUDA and ROCm fusion is
independent of TF32, as is NPU fusion. Set
`cfm_fused_body: false` in the stage connector extra to restore the original
body. On CUDA, disabling `token2wav_allow_tf32` or setting
`MINICPMO_CODE2WAV_TF32=off` disables the default fusion choice only for FP32; an explicit
`cfm_fused_body` setting takes precedence. Startup precapture includes query
buckets for final chunks with encoder lookahead, after steady-state buckets
and within `cfm_max_graphs`. With one configured width and a non-pooled CUDA
graph, a 50-frame decode bucket uses a 56-frame graph for the six frames
of encoder lookahead. Larger prompt shapes continue to round up on the
50-frame grid. Capture logs report host warmup and capture times.
With a reduced graph budget, steady-state graphs can consume all available
entries before final-chunk buckets are captured. Uncached final-chunk shapes
then execute eagerly, preserving correctness but losing the graph latency
benefit. The required budget depends on the configured batch sizes, query
widths and cache offsets; there is no universal minimum such as 30 graphs.
Check the startup precapture budget warning when tuning `cfm_max_graphs` for
memory-constrained deployments.

CFM graph execution defaults to the fused DiT body on CUDA (when TF32 is
allowed or FP16 CFM is selected), on ROCm when FP16 is selected, and on NPU.
NVIDIA SM80+ uses the existing tiled attention kernel for both FP32 and FP16
Q/K/V, including the non-pooled CFM arena. FP32 uses TF32 dots; FP16 uses FP16
dots with FP32 accumulation. Older CUDA devices and ROCm use the fused body's
SDPA fallback. NPU uses packed QKV, in-place KV and ACLNN
AddLayerNorm, independent of TF32. Unsupported DiT layouts and cache types
retain the original body. CUDA supports matching FP32 or FP16 estimator/cache
types; ROCm supports matching FP16 types; NPU supports matching FP32 or FP16
types. Other platforms
retain their existing default.
Set `cfm_fused_body: false` in connector `extra` to restore the original body.
On CUDA, disabling TF32 with `token2wav_allow_tf32: false` or
`MINICPMO_CODE2WAV_TF32=off` disables the default fusion choice only for FP32; an explicit
`cfm_fused_body: true` overrides that choice and may use TF32 attention.
Slot pooling and its `cfm_row_offset_merge` option remain opt-in. Fusion changes
floating-point rounding and does not promise identical waveforms.

On NVIDIA CUDA, the fused body gathers both causal convolution histories
directly into the caller's CNN cache instead of materializing intermediate
gathers. Other backends retain their existing cache updates. The CFM
step-graph path keeps the
cache returned by replay, which can own storage distinct from the supplied
output buffer.

## Optional CFM precision and speaker replay

The default CUDA deployment inherits the shared `token2wav_n_timesteps: 5`
setting for both reference conditioning and generated packets.

The default NVIDIA CUDA profile enables `token2wav_cuda_fp16_reference_encoders`.
The joint reference graph and the individual S3 and CAM++ graph wrappers
use private FP16 copies of the encoder weights. Waveform feature extraction,
S3 codebook quantization and the returned speaker embedding use FP32. Each
Code2Wav replica holds these FP16 weights alongside the original modules used
by other consumers and fallback paths. Set the option to false to run the
reference graph encoders with the original weights. Startup initializes DSP
constants in FP32 and warms the joint graph for each row count from one
through the configured reference setup batch size, up to four. A batch
size of one therefore captures the first singleton runtime reference shape.

The CUDA connector sets `flow_reference_max_codec_frames` to 50. For a
longer normalized reference, the flow encoder conditions on the contiguous
two-second window with the most active frames. Activity is measured from
mel energy relative to that reference's peak. Ties select the earliest window.
CAM++ uses the full normalized prompt for speaker identity. Set the limit to
zero to use the full prompt for acoustic conditioning as well.

The CUDA connector sets `flow_cache_suffix_frames` to 50 mel frames (one
second). After a cache grows past the prompt length plus this suffix, it
keeps its first prompt-length frames and its last 50. The Conformer appends
new frames. Its 50 Hz layers retain the reference prefix and the newest 50
generated frames. Its 25 Hz layers retain the corresponding prefix and
newest 25 generated frames in both copies of their packed cache. The CFM estimator prepends new frames. For a 100-frame
acoustic reference it eventually retains the newest 100 frames and the last
50 reference frames. The full reference still enters all five setup steps.
Omitting the setting uses the model's 100-frame suffix.

The default MiniCPM-o CUDA deployment sets `hift_cuda_fp16_convolutions: true`
in the shared-memory connector options for CUDA. HiFT uses FP16 for decoder
convolutions and FP32 for excitation, spectral reconstruction and waveform
synthesis. Set the option to false to use FP32 decoder convolutions. The CUDA
profile also sets `hift_cuda_channels_last_resblocks`. Supported residual
blocks keep channel values adjacent in memory across their convolutions and
Snake activations. Their convolution kernels, dilation and learned weights
are preserved. The option can be switched off independently.

`cfm_float16: true` in connector `extra` opts CUDA or ROCm Code2Wav into FP16
for the CFM estimator, its random-noise table and attention caches. The flow
encoder, speaker extraction and HiFT retain their existing precision. This
differs from `token2wav_float16`, which affects the whole flow. FP16 CFM changes
rounding and requires speech-quality and service validation; it is off by
default and does not reduce the number of flow steps.

`cfm_npu_float16: true` in the same connector `extra` selects FP16 CFM on
Ascend. The estimator and its CNN/attention caches use FP16. The noise table,
CFG arithmetic, Euler integration and step sizes stay in FP32. The flow
encoder, speaker extraction and HiFT keep their existing precision. Fused
Whole-Euler and cross-reference batching accept matching FP16 caches. The
bundled Ascend deploy profile defaults to FP32 CFM.
Both precisions use SDPA.

To opt in to FP16 CFM, save this overlay as `minicpmo_4_5_ascend_fp16.yaml` and
set `base_config` to the path of the bundled deployment YAML.

```yaml
base_config: /absolute/path/to/vllm_omni/deploy/minicpmo_4_5.yaml
platforms:
  npu:
    connectors:
      connector_of_shared_memory:
        extra:
          cfm_npu_float16: true
```

Pass `--deploy-config minicpmo_4_5_ascend_fp16.yaml` to `vllm serve --omni`.

The Ascend C4 rerun at `d374f8a48` used the same 100 English Seed-TTS
utterances in each of three rounds. Enabling FP16 increased audio throughput
from 13.21 to 13.80 audio seconds per second (+4.41%). Mean utterance WER
with Whisper-large-v3 increased from 2.3857% to 2.8735% (+0.488 percentage
points). [C4 benchmark results](https://github.com/vllm-project/vllm-omni/pull/11282#issuecomment-7333648208)

`token2wav_spk_cuda_graph: true` opts the CUDA Torch CAM++ backend into
exact-shape graph replay. CPU/NPU or TensorRT speaker configurations keep their
selected backend and skip this option. Up to four feature shapes are
captured without padding; additional shapes use the existing eager forward.
Autocast or a changed precision policy also uses the eager path. Each replay
returns an owned embedding. The backend option is off by default; the shipped
CUDA deployment enables it. It does not expand the reference-audio cache or
batch reference extraction.

The CUDA deployment enables `token2wav_precapture_reference_tokenizer`.
When joint frontend capture is disabled, startup warms S3 on its feature
stream with silent waveforms at the normalized reference duration. It
warms one row and the configured setup batch size, once per distinct shape,
then discards the synthetic outputs.

`token2wav_s3_cuda_graph: true` opts CUDA Code2Wav into exact-shape replay
of the S3 reference tokenizer. Non-CUDA tokenizers skip this option. CUDA replay
requires the S3 `AudioEncoderV2` and keeps
the pinned `s3tokenizer==0.3.0` encoder and quantizer without reimplementing
their arithmetic. Up to two repeated shapes are
captured; additional shapes run eagerly. Long references retain the library's
sliding-window path. Replay owns its returned codes and lengths, and a changed
precision policy uses the original eager encoder. The backend option is off by
default; the shipped CUDA deployment enables it.

## Turn-mode conditioning transport

Ordinary turn-mode `llm2tts` packs reference audio and thinker hidden states
with the existing Omni tensor serializer. The request envelope's
`model_intermediate_buffer` is untyped, so these values cross EngineCore as
owned bytes and are restored to CPU float32 tensors by the Talker and codec
bridge. This avoids scalar-list construction, worker list traversal and
list-to-tensor conversion. Values match the previous list-to-float32 path;
sampling and acoustic computation are unchanged.

Legacy lists and local tensors remain accepted by consumers. Native duplex
continues producing its existing lists. Each decode owns its storage, and the
packed snapshot cannot be changed by later producer mutations. Transport
microbenchmarks alone do not establish service throughput or speech quality.

## Turn-mode chunked Talker handoff

`minicpmo_4_5_turn.yaml` hands the Talker the whole reply when the Thinker
finishes, so first audio grows with the reply length. The opt-in
`minicpmo_4_5_turn_chunked.yaml` selects the `minicpmo_4_5_turn_chunked`
pipeline, whose Talker bridge `llm2tts_chunked` follows HF
`streaming_generate`: every 10 reply tokens with Thinker rows become one Talker
condition ending in `<audio_bos>`, and the rest of the reply becomes the last
condition, closed with `<text_eos><audio_bos>`. The Talker keeps one resumable
request: it stops at each block's EOS and continues from its KV cache when the
next block arrives, with the repetition-penalty window carried over. The
profile sets the Talker's `min_tokens` to 0 for every request, since the
reference sets no per-block floor and a block may end on its first codec.

When the Thinker finishes, the orchestrator sends the closing block and then
the terminal (`resumable=False`) update. The closing block carries
`turn_chunk_close`. If the Talker has already stopped on it when the terminal
update arrives, the scheduler ends the request as a stop, so Code2Wav still
gets the codes it has not been sent yet.

After a block is appended the request buffer holds only the newest condition,
so a recompute preemption could not rebuild the earlier blocks. The Talker
stage declares `recompute_preemption="fail"` and a preempted request ends with
an error. A paused Talker keeps its KV between blocks, so on CUDA the profile
gives the Talker 16 GiB of KV for its 64 requests, 256 MiB for each full
4096-token context, where `minicpmo_4_5_turn.yaml` has 4 GiB. On a smaller GPU
lower `max_num_seqs` and `kv_cache_memory_bytes` of stage 1 together; a request
past `max_num_seqs` waits for a slot before its first audio.

A resumed Talker prefills its new block, and the K-step can't run next to a
prefill, so each block costs every running request a one-frame step. With 12 to
32 long replies at once on one H100, each took 15-60% longer to finish than on
`minicpmo_4_5_turn.yaml`, depending on the run, and short replies among them got
their first audio 0.1-0.8 s later. In some runs playback stalled for up to 0.5 s
at 32 and 1 s at 64, against 0.2 s and 0.9 s on `minicpmo_4_5_turn.yaml`. Larger
blocks cost less, but the Talker then repeats phrases at block ends.

The Talker context only grows within the request, so the bridge bounds it: each
open block counts its condition, a cap of 20 codes per reply token (0.8 s of
speech at 25 Hz) that the Talker enforces, and the step that samples its EOS.
Once the bound has no room for another block plus a closing one, about 160
tokens into the reply, the rest waits for the closing block, whose text is cut
to what fits. Speech is clean up to about 260 reply tokens on both turn profiles
(transcript WER up to 2%). Longer replies lose words: at 300-430 tokens WER is
7% here and 18% on `minicpmo_4_5_turn.yaml`, at 410-560 it is 30% and 46%.

This applies to streaming chat completions with audio output. The Thinker then
reports DELTA outputs, and the orchestrator forwards each one to a bridge that
sets `accepts_partial_source_outputs`. Non-streaming and streaming-input
requests keep the whole-reply handoff. Audio differs from the default profile,
since each block is conditioned on part of the reply, as in the reference
streaming path. The Talker entry of `return_stage_metrics` counts the codes of
every block, each block's stop code included, and its `stage_gen_time_ms` runs
from the first block's submission, waits for the Thinker between blocks
included. Its `vllm_*` phase split covers only the last block.

## Thinker speculative decoding

The MRv2 Thinker accepts a stage-0 `speculative_config` whose drafter reads
Thinker layers (EAGLE-3, DFlash or DSpark). The MRv2 AR runner proposes drafts
after sampling and verifies them with the rejection sampler. Only the rows of
accepted tokens reach `llm2tts`, so the Talker still receives one Thinker row
per committed token. Example overlay:

```yaml
base_config: minicpmo_4_5_turn.yaml
stages:
  - stage_id: 0
    speculative_config:
      method: dspark
      model: <DSpark draft trained on the MiniCPM-o 4.5 Thinker>
      num_speculative_tokens: 7
```

vLLM 0.34 resolves a draft config with `architectures: ["DSparkDraftModel"]`
and `model_type: qwen3` to `Qwen3DSparkModel`. Drafters that read Thinker
layers use the Thinker MRv2 auxiliary-hidden-state interface.
CUDA turn sessions support DSpark with greedy text and speech output. Ascend
MRv2 also supports DSpark for ordinary chat, including chat served by a duplex
deployment. For native duplex DSpark, use a dedicated endpoint with
synchronous MRv2 scheduling on the Thinker. The duplex sampler verifies
deterministic proposals in order and advances its sampling state only for
committed tokens. When a batch includes action capture, it commits one
target draw per request so the capture record covers the whole step.
Mixed ordinary and native duplex batches skip drafts before scheduling
counters advance.
Greedy text can differ from decoding without drafts at near-tied tokens.

The default single-card and two-card Ascend YAMLs use synchronous MRv2
with seven Ngram draft tokens for greedy Thinker requests. The scheduler
drafts from committed token history and the NPU verifies the drafts. When
a Thinker decode batch includes non-greedy sampling, MRv2 scheduler Ngram
skips drafts for that step so sampled requests use the ordinary sampler.
With Ngram, native duplex batches use ordinary decoding so the duplex sampler receives
one logit row per request. Ascend profiles use the scheduler `ngram` proposer.

The CUDA profile also enables Thinker Ngram. In a duplex deployment, ordinary
chat requests retain the stock rejection sampler alongside the duplex sampler;
verification is required for both CUDA worker drafts and Ascend scheduler
drafts. With Ngram, a batch containing native duplex requests drops
its drafts before the scheduler accounts for the scheduled tokens.

The MiniCPM-o 4.5 Ascend profile enables `ngram_single_token_graphs` by
default. With MRv2, FA3, static seven-draft Ngram and `FULL_DECODE_ONLY`,
the Thinker adds one-token decode graphs for 2, 4 and 8 requests when
the verification plan covers those batch sizes. Native duplex and other
draft-free decode steps can replay these graphs. Three requests pad to
four and five through seven pad to eight. Width-eight verification keeps
its own graphs, including the single-request graph with eight tokens.

The extra captures can increase startup time and HBM use. Set
`ngram_single_token_graphs: false` under NPU stage 0
`engine_extras.additional_config` to restore the previous capture plan
while keeping Ngram enabled. Other attention backends retain that plan.

The runner selects the capture path by the available interfaces. For
managers with a host `capture_sizes` list, it refreshes the list using
`collect_sorted_captured_token_sizes`. For managers that check update tasks
on each graph, FA3 registers the actual token buckets during capture and
updates its tiling buffers before replay. Missing or inconsistent manager,
FA3 or dispatch interfaces leave the native plan unchanged.

To disable Thinker Ngram, set `speculative_config: null` for stage 0 under
`platforms.npu.stages` in a deploy overlay. Use `async_scheduling: true` there
to restore asynchronous scheduling for ordinary decoding.

The Ascend `minicpmo_4_5_2device.yaml` profile puts Thinker on the second
visible NPU and one replica of Talker and Code2Wav on each NPU. It inherits
the common stage settings from `minicpmo_4_5.yaml`. The
[Ascend deployment recipe](gh-file:recipes/OpenBMB/MiniCPM-o-4_5-Ascend.md)
uses the original checkpoint and Ngram by default. It documents optional
Thinker DSpark.

## Thinker prefix cache with drafts

With a stage-0 `speculative_config` the MRv2 Thinker does not set
`supports_mrv2_prefix_cache_outputs`, so it reuses native KV alone: no output
rows are saved or merged and no host cache is allocated. `llm2tts` picks the
Talker's rows from the row ledger (`latent_input_ids`, `latent_positions`).
The reply starts after `<|tts_bos|>`, the last prompt token, and the prompt's
last token is always forwarded, so a new request's hit never covers a reply
row. A request resumed after preemption can hit on its earlier reply tokens,
whose rows are already in the ledger. A template that opens the reply earlier
in the prompt has no rows for the cached part of it: on a hit the request logs
the "Thinker rows stop" warning and produces no audio, so with such a template
a draft overlay also sets stage 0 `enable_prefix_caching: false`.

A hit changes which tokens share a prefill step, so greedy text on a hit can
differ from a miss at near-tied tokens in BF16, as it does without drafts.

## Talker speculative decoding

The MRv2 Talker also accepts a stage-1 `speculative_config` with a DSpark
drafter that reads Talker layers. Draft codes are verified against the
Talker's own sampling: each row's 16-code repetition window includes the
drafts before it, and codec EOS decisions (empty condition, length cap)
apply per row. Only rows of accepted codes reach Code2Wav. The CUDA platform
block selects the draft method. Set the DSpark config there and clear the
inherited K-step control stop ID. The pipeline supplies the codec EOS.

```yaml
base_config: minicpmo_4_5_turn.yaml
platforms:
  cuda:
    stages:
      - stage_id: 1
        async_scheduling: true
        default_sampling_params:
          stop_token_ids: []
        speculative_config:
          method: dspark
          model: <DSpark draft trained on the MiniCPM-o 4.5 Talker>
          num_speculative_tokens: 7
          draft_sample_method: probabilistic
```

The Talker samples its codes (temperature, top-k, top-p), so the drafts should
be sampled too: with vLLM's default argmax drafts, far fewer are accepted.
Rejection sampling keeps the Talker's output distribution either way.

The draft checkpoint must include the codec embedding (`embed_tokens.weight`)
and head (`lm_head.weight`). The Talker stage's config reports the text
vocabulary, so vLLM does not share the Talker's with a codec-vocabulary
draft. vLLM's `Qwen3DSparkModel` also reads `markov_rank` and the
confidence-head fields from the top level of the draft config. Talker drafters
cover turn sessions only; duplex sessions and the K-step Talker reject them at
load.

### CUDA MRv2 Talker K-step

Use `minicpmo_4_5_turn.yaml` for CUDA turn serving. It inherits FlashAttention,
synchronous scheduling, fifteen continuation drafts and the control stop ID from
`minicpmo_4_5.yaml`. The MRv2 Talker uses one FlashAttention query per codec
frame, advances the position and KV slot, and re-embeds the confirmed codec.
For a single-frame control, override CUDA stage 1 with
`speculative_config: null` and `default_sampling_params.stop_token_ids: []`.

Mixed prefill and decode steps use the single-frame codec path. A K-step batch
replays a CUDA graph when its sampling settings are supported, and falls back
to the same per-frame attention view for other settings. The connector receives
only valid codec frames, including the final short batch at EOS.

For the batched-noise CUDA sampler, the Talker captures one frame and replays
it sequentially K times after one graph-cache lookup. A device cursor selects
each frame's position, KV slot, sequence length and pregenerated noise, and
stores its outputs in the original row/frame order. Attention layers sharing
metadata retain that aliasing; independent groups retain separate buffers.
Capture warmup and failure rollback restore the request state, KV and RNG.
The CUDA runner warms codec sampling before serving. When the native codec
prelude is active, one kernel updates the stop flags, frame count and
repetition history for all sampled rows after each frame.
Other sampling paths retain the full-K graph callback and eager fallback.
Ordinary HTTP chat can use this fast path through either the default duplex
deployment or the turn engine. Requests marked `native_duplex` decline the
fused workspace and retain the per-frame fallback for their chunk budgets and
turn-end drain. HTTP throughput does not establish realtime duplex throughput.

When optional prefill admission batching is enabled, admission is decided once
per scheduler step. The draft guard and
waiting-queue isolation share that decision, including when the maximum wait
deadline passes during scheduling. Deferring a fresh prefill preserves K-step
drafts only while the running requests still have uniform decode spans.

The profile enables CUDA MPS for the colocated stages. CUDA Graphs are captured
on demand for the batch sizes seen by the Talker. To prewarm a newly started
C16 replica, send several request waves at different concurrency levels before
measuring steady-state RTF.

## Code2Wav batching across reference audio

With CUDA ragged Whole-Euler enabled, ready requests with different reference
audio can share a Code2Wav decode batch. This also merges compatible tensor
histories of different lengths for a single reference; it does not enable slot
pooling. On Ascend, `cfm_npu_cross_reference_batching` admits mixed references
and histories on fused Whole-Euler graphs with matching FP32 or FP16 attention
caches, no slot pool, and `code2wav_min_batch_size=1`. Configurations outside
these paths retain reference-specific, exact-shape buckets.

The default CUDA deployment waits up to 12 ms to coalesce ready Code2Wav
requests. During startup, Whole-Euler can also capture grouped reference
setup at offset zero, up to the reference batch limit and graph budget.

Reference extraction and initial cache setup remain separate for each
reference; speaker conditioning, attention lengths and cache trimming stay
per request. Cache epochs remain separate unless cross-turn batching is enabled.

The Whole-Euler CUDA-device graph path, including ROCm, reserves space for a
wider query when its shared attention arena grows. Nearby shapes reuse the
new arena without synchronizing the device and retiring the full cache again.
If setup or warmup runs out of memory, even on a later batch, the wrapper
checks whether dropping the reserve saves space after frame alignment. If so,
it retires graphs using that arena, releases the buffers and retries once at
the capacity needed by the current shape. This retry ends when capture begins.
If the input clone still runs out of memory, or no smaller allocation is
available, CUDA disables Whole-Euler graphs and continues the same decode
through the step or eager path. This also applies to slot graphs. Active
requests retain their resident history until the fallback reads it. On NPU,
the same pre-warmup failure leaves the wrapper eligible for lazy capture.

The MiniCPM Code2Wav stage runs CAM++ speaker embedding on CUDA and NPU using
the in-tree torch model loaded from the checkpoint's `campplus.onnx`. NPU and
the ordinary CUDA speaker path use FP32 weights and inputs. The default
NVIDIA reference graph uses its private FP16 copy as described above.
On CUDA, reference preparation follows the
stage's matmul policy (`token2wav_allow_tf32`, enabled by default); cuDNN's
convolution TF32 policy is independent. FP32 tensors therefore do not imply
strict FP32 arithmetic.
On other Torch accelerators, enable this path with
`token2wav_device_spk: true` in connector `extra`.
The CUDA path does not require TensorRT. Set `token2wav_device_spk: false`
in connector `extra` to use CPU ONNX Runtime for accuracy triage; explicitly
enabling `token2wav_trt` retains its TensorRT speaker embedding path.
This moves speaker embedding off the CPU but does not batch reference
extraction or initial cache setup. Device kernels can change floating-point
rounding, so this does not promise bit-identical embeddings or waveforms.

The ragged Whole-Euler path masks padded history and returns each request's
own cache length, reserving each row's retained length so it can reuse its
storage across chunks. Encoder work groups by compatible cache shapes unless
the Ascend padded encoder can replay the mixed batch in one graph.
Unsupported ragged graph shapes retain the existing exact-shape fallback.
This changes compute batching, not the content-based reference cache identity
or reference normalization policy.

## Full-duplex MRv2

`minicpmo_4_5.yaml` selects MRv2 for the Thinker, Talker and Code2Wav on CUDA,
ROCm and NPU. ROCm keeps the shared duplex topology, async chunks, devices and
connector contract; it does not inherit CUDA-only attention, speculation or
graph tuning. An explicit ROCm FP16 Code2Wav configuration selects the shared
fused CFM body with its SDPA fallback, not NVIDIA tiled attention. This runner
selection and dispatch coverage alone do not establish ROCm performance or
quality qualification. The Thinker has no async producer,
so the orchestrator hands each finished segment to `llm2tts`.
The Talker reuses the streaming prompt recipe (full attention extends its KV
prefix until capacity; sliding recompute rebuilds the previous condition,
confirmed codec ids and current condition) and keeps the 16-frame codec
penalty history across conditions. A segment flushes only on an EOS sampled
in the current output, never on `turn_end` alone.

### Duplex allocation bounds and attention visibility

The duplex KV group uses a sliding-window manager config to bound admission,
while its manager owns eviction, sink retention and position reanchoring.
The attention kernel must see the manager's complete dense block table,
including when the client selects windowing `off`.

On vLLM 0.33, MRv2 also uses `num_retained_tokens` to mask block-table entries
below an ordinary sliding window. Inheriting that policy incorrectly treated
the duplex allocation bound as an attention window. With the default geometry,
the bound is 8,112 tokens: a prefill starting at 8,121 retained all blocks, but
the following decode at 8,200 replaced the first five 16-token blocks with
zero. This discarded live instructions/context and caused later scene loss.
V1 did not apply this worker-side mask.

`MiniCPMO45DuplexWindowManager.sliding_window_reach` returns zero, MRv2's sentinel
for disabling this mask. Admission sizing remains unchanged; only the duplex
manager may remove history. Ordinary sliding-window specs retain their mask.
The CUDA block-table regression covers both cache groups past the bound and
a compacted table with retained sink pages. A matched L20X/vLLM 0.33 long-video
run recovered all 12 scenes over 180 frames, with clean protocol checks and
the same transcript as V1; unfixed V2 covered only scenes 1–7.

### Proactive-reminder parity with V1

With the KV fix, an MRv2 Thinker reproduces V1 exactly. On one L20X at C1,
sample 140 gave identical append embeddings, decision log-probabilities and
sampled tokens on both runners. Sample 133 matched until unit 38. There, the
two runs received different appends: one carried a video frame and the other
did not. Whether a unit carries a frame depends on real-time arrival, so the
same runner can diverge between runs. At C8 on the 23 timed reminder IDs
(133–145, 261–270, soundtrack mix), Qwen2.5-VL-7B scored both runners 4/23,
repeatably. Terminator feedback matched on every unit, and no duplex row fell
back to the stock sampler.

The 0.28 floor needs at least 11 of 36 and equals the V1 reference of 11/36.
At that rate, one 36-sample run has a standard deviation of about 2.7 samples.
Earlier V1 runs scored 9 and 11; MRv2 runs scored 6 and 9. These spreads are
run-to-run variance, not a runner gap.

### Chunk-boundary probability precision

The native duplex Thinker sampler draws the chunk boundary before applying
text penalties and top-k/top-p filtering, as the released StreamDecoder does.
Its probability must come from `softmax(logits)`. Computing it as
`exp(logit_eos - logsumexp(logits))` materialized the intermediate reduction
in the model dtype. With three equal BF16 logits of 32, that expression gives
0.3671875 instead of the reference softmax's 0.333984375. A shared offset to
all logits could therefore change whether a speech chunk ended.

The boundary helper now selects the EOS probability from a batched softmax,
preserving the reference dtype and existing per-request random draws. The
regression checks equal-probability rows at several common offsets in BF16,
FP16 and FP32, including a draw whose boundary decision was previously wrong.
This is a shared sampling correction, not evidence by itself that MRv2 passes
the concurrent proactive-reminder quality floor.

## Code2Wav encoder shapes outside the startup arena

The shared encoder arena captures continuation chunks for the default prompt.
By default, startup then freezes admission. Shapes outside the captured
graphs run eagerly. In connector `extra`, opt in to
`code2wav_encoder_capture_after_precapture: true` to keep exact-shape runtime
capture enabled with `enable_code2wav_encoder_graph: true`.
`code2wav_encoder_capture_after` controls how often an exact signature must
appear before capture (minimum 2). The capture call still runs eager warmup;
later calls replay. For these runtime captures, no tail padding or
continuation-graph substitution occurs.
`last_chunk`, cache presence, shapes, positional tables and stream identity
remain part of the graph signature.

The runtime cache retains at most `code2wav_encoder_max_graphs` additional
graphs, separately from the shared startup arena. At capacity, unseen shapes
remain eager and existing graphs stay replayable. Enabling this option costs
additional device memory and synchronous capture latency on admitted requests;
warm representative prompts and tail lengths before measuring steady-state
performance. A few warmup requests do not guarantee coverage of variable tails.

On Ascend, a positive `code2wav_encoder_padded_flow_history` sets the history
limit for a separate four-row padded graph. A ragged batch of two to four
rows can replay this graph once when it contains both tails and steady-width
continuations. Every row needs a positive even history within the limit and
at least two valid frames after accounting for lookahead. Tails must also
fit the steady width. Otherwise, tails and continuations keep their separate
routes. Separate padded continuation groups also require at least two valid
frames per row. In the two-device profile, both Code2Wav replicas can reuse
the tail graph for a mixed batch. Only replica 0 enables separate padded
continuation groups via `code2wav_encoder_padded_flow_continuations`.

## NPU MRv2 Talker decode graphs

Stage 1 in `minicpmo_4_5.yaml` uses `FULL_DECODE_ONLY`. The bundled NPU
profiles default to `additional_config.fused_batch_decode: false`. Omitting
the key also keeps the per-frame loop for multi-request K16 decode.
The single-request path is independent of this setting.

The following deployment override enables batched replay on the NPU Talker stage.

```yaml
base_config: minicpmo_4_5.yaml
platforms:
  npu:
    stages:
      - stage_id: 1
        additional_config:
          fused_batch_decode: true
```

Graph capture and qualification can increase first-use latency and device
memory usage. Faster Talker steps may have little effect on end-to-end audio
throughput when Code2Wav spends substantial time preparing reference audio.
Compare both settings with representative concurrency and reference reuse,
and report warm-up separately from steady-state throughput and latency.

With Triton available, the fused path uses a single NPUGraph to advance
all 16 codec frames of an eligible static BF16 decode batch of two to eight
requests. It requires TP=1 and PP=1 and has a 512-token context capacity.
Codec sampling and feedback stay on the device. The worker reads back the
packed result after replay. Each batch size first compares codec output,
stop rows, and committed KV against the reference path. Unsupported steps,
graph failures, and numerically ambiguous samples fall back to the existing
frame loop.
A qualification mismatch logs a warning with the batch size and mismatched
components and disables fused replay for that size for the worker's lifetime.

Each worker retains at most one fused graph per batch size (seven graphs
for sizes 2 through 8). The graphs share a capture pool and keep separate
input and output buffers outside the fixed KV cache budget. After each
successful qualification, the log lists the qualified sizes and the Talker
worker's peak allocated and reserved bytes since the last allocator reset.
For a full-coverage measurement, check for `qualified_rows=[2, 3, 4, 5, 6, 7, 8]`
and sample device HBM during replay. Compare against the same workload
with `fused_batch_decode: false` to account for the other colocated stages.

Stage 1 can request `FULL_AND_PIECEWISE` through the NPU stage override's
`compilation_config.cudagraph_mode`. This requests full decode graphs and
piecewise prefill execution, subject to backend support and capture buckets.

Full replay skips Python `Talker.forward`. On NPU, the Talker's request-finished
hook clears request state before MRv2 releases the runner slot for reuse. The Omni
NPU forward adapter also passes the attention backend to the full graph
wrapper, matching Ascend's selection of the updatable attention graph path.
Dynamic attention parameters keep the upstream update/replay ordering.

Validate changing sequence lengths, request churn and padded decode batches,
then compare codec outputs and end-to-end Seed-TTS concurrency-4 performance
against an otherwise identical PIECEWISE deployment. A small NPUGraph
lifecycle test proves host cleanup across replay; it does not establish
Llama attention/KV correctness or a full-model speedup. Measure performance
without stack profiling and verify FULL replay separately from compile logs.

## NPU CFM DiT body schedule

The NPU fused DiT body (`cfm_fused_body`) runs the CUDA body's math on Ascend
graph-friendly kernels: packed QKV, `npu_add_layer_norm` for every modulated
residual + LayerNorm, and causal convolutions as one im2col GEMM over the
contiguous frames-major history (`[k * C_in + c]` columns). Both convolution
histories' causal caches are gathered with `index_select` into one frames-major
staging tensor and written to the caller's `(N, C, W)` cache in a single
transpose per body, instead of a per-block gather/transpose/copy or a per-block
Triton kernel. The whole-block CNN cache is transposed to frames-major once per
body rather than per block. CUDA and the unfused DiT body are unaffected.

## NPU packed QKV normalization and cache writes

The NPU fused CFM body reuses `qkv_head_layer_norm` for FP32 and FP16 packed QKV
with matching cache and per-head LayerNorm parameter dtypes. One Triton kernel
reads the packed projection, evaluates the reductions and affine in FP32, and
writes Q and the current K/V frames in the input dtype. NPU launch disables
implicit floating-point multiply/add contraction. Reduction
rounding can differ from ACLNN, so this does not promise bitwise-identical audio.
Unsupported types, partial affine parameters, indexed slot writes and environments
without Triton retain the native operator path. CUDA launch behavior is unchanged.
History copies, masked cache-gap clearing, attention masks and attention itself
retain their existing semantics.

Eligible NPU inputs automatically use the shared fused kernel; unsupported
inputs use its native fallback. No deployment switch is required.

Migration: the former stage-2 `additional_config.code2wav_fused_qkv_norm`
key has been removed. A leftover value, including `false`, is ignored and
does not disable fusion after restart. Remove this key from deployment and
overlay YAML files. The NPU stage reader emits a one-time warning when it
encounters the stale key; eligible FP32 and FP16 inputs automatically use fusion,
and unsupported inputs retain the native fallback.

NPU compilation, graph replay, numerical parity and service performance must be
validated on the target stack; implementation alone does not establish a speedup.

## Reference prefetch at higher concurrency

`token2wav_ref_prefetch_max_waiters` (connector extra, default `1`, minimum `1`)
sets the largest pending-reference queue allowed to start idle prefetch. Setting
it to `4` permits a concurrency-4 experiment. Each idle call still performs
only one phase, never starts work while a Code2Wav stream is live, and observes
the existing cache capacity and pin limits. Reference features remain keyed by
content; different audio is never reused as if it were the same reference.

A larger limit can compete with Thinker/Talker on a shared device, so keep the
conservative default until cold and warm end-to-end TTFP/RTF measurements
justify a change. Setup prefetch remains a separate opt-in; warming prompt
features does not imply warming the CFM setup or achieving lower TTFP.

## CPU-reference CUDA speaker extraction

`token2wav_spk_cpu_reference: true` in connector `extra` selects a CUDA
TensorRT speaker backend compatible with the CPU ONNX reference graph.
The CUDA deployment sets this flag to `false` and uses the Torch speaker.
Set it to `true` in connector `extra` to select the CPU-reference-compatible
TensorRT speaker. If `tensorrt` cannot be imported, startup logs a warning and
keeps the Torch speaker. Other platforms ignore the flag. An
explicit `token2wav_trt: true` or `token2wav_device_spk: false` keeps the full
DiT TensorRT path or the CPU onnxruntime fallback and drops this flag.

Full DiT TensorRT is configured with connector `extra` keys. Each key, when
set, wins over its deprecated environment variable, including an explicit
`token2wav_trt: false`. The environment variable applies only while its key is
unset or `null`, and logs a one-time deprecation warning. Because TensorRT is
CUDA-only, the environment variables are read only on CUDA, and the dtype and
cache variables only when full DiT TensorRT is enabled.

| Key | Values | Deprecated environment variable |
| --- | --- | --- |
| `token2wav_trt` | boolean, default `false` | `MINICPMO_TOKEN2WAV_TRT=1` |
| `token2wav_trt_dtype` | `fp16` (default), `float16`, `fp32`, `float32` | `MINICPMO_TOKEN2WAV_TRT_DTYPE` |
| `token2wav_trt_cache_dir` | path, default `$HF_HOME/vllm_omni/token2wav_trt` | `MINICPMO_TOKEN2WAV_TRT_CACHE` |

Any other `token2wav_trt_dtype` fails at startup on every platform instead of
silently selecting fp16. An invalid `MINICPMO_TOKEN2WAV_TRT_DTYPE` fails when
it is used.
The CAM++ TensorRT profile accepts 4 to 3000 fbank frames. The default 6 s
window is 598 frames and stays on this path. A wider
`ref_audio_max_seconds` is checked before the engine is installed: 31 s
normalizes to 3098 frames and is rejected at startup, rather than failing while
the first prompt is prepared. It does not change DiT, HiFT, sampling or chunk size.

`minicpmo_4_5.yaml` sets `cuda_mps: true` under `platforms.cuda`, so colocated
CUDA stages share a private MPS daemon when `nvidia-cuda-mps-control` is on
PATH and every stage is one numeric GPU with sequential initialization. NPU
does not enable it. A missing control binary, an MPS daemon that fails to
start or respond, `parallel_stage_init`, or a
non-numeric / multi-GPU stage disables MPS and continues. Set `cuda_mps: false`
in an overlay to disable it explicitly. Improved throughput can trade off
against first-audio tail latency and low-concurrency throughput.

Install a TensorRT build matching the CUDA runtime before enabling the speaker
flag on CUDA. For example, the CUDA 13 validation environment uses
`tensorrt-cu13==11.4.0.106`. ONNX Runtime remains required: startup exports
its BASIC-optimized graph before building the TensorRT engine. CAM++ uses
zero padding followed by ceil-mode average pooling. ONNX Runtime's PadFusion
changes the partial-window denominator; converting the original graph
directly would not reproduce the existing CPU reference. This path
uses the optimized graph and disables TensorRT TF32 for speaker extraction.
This does not change the independent CFM TF32 policy.

`COSYVOICE3_TRT_CACHE` controls the derived ONNX and engine cache directory
(default: `~/.cache/vllm_omni/cosyvoice3_trt`). Derived ONNX files are keyed
by source content and ONNX Runtime version and published under a file lock.
Derived graphs and engines are atomically published from uniquely named sibling
files using normal file-creation permissions (0666 filtered by the process
umask). Complete cache hits do not acquire a write lock. A prebuilt cache
can be mounted read-only only when its derived ONNX and engine keys still
match. Engine keys include the ONNX absolute path, size and integer-second
mtime, as well as precision policy, device name and TensorRT version. For
CPU-reference mode, this ONNX is the derived file inside the cache directory:
keep the same absolute mount path and preserve file mtimes when copying the
cache (for example, with `cp -a`). The source content and ONNX Runtime version
must also match to select the same derived ONNX. Relocating the cache or
changing mtimes produces a cache miss, even with identical model bytes.
Cold builds retain a lock and re-check the artifact under it; misses on a
read-only mount can raise `PermissionError` when acquiring the build lock.
Prebuild in a writable cache at the final path before mounting it read-only,
or provide a writable cache directory for rebuilding. The
first start builds an engine and can take substantially longer; measure
startup separately from steady-state serving. Source model files are not
modified. Revalidate speaker similarity and generated speech quality when
changing backend versions; floating-point waveform identity is not promised.

Profiles that inherit `minicpmo_4_5.yaml`, including
`minicpmo_4_5_turn.yaml`, inherit its CUDA Torch speaker selection and MPS
setting. These remain independently configurable.

## MRv2 Talker seeded sampling

The MiniCPM-o MRv2 Talker uses per-request seeded exponential draws after
applying MRv2 logit processing. Its top-k/top-p adapter passes the actual
logit vocabulary size to vLLM's sampling states and forwards the returned
`has_topp_only_rows` predicate to native masking.

An unfinished chunked prefill produces a discarded sample. That draw must
not advance the request's seeded generator; the adapter saves and restores
its state using host-side prefill lengths, without reading device counters.
Completed prefill and decode rows advance normally, even in the same batch.
Generators follow request ids across preemption and streaming-input updates,
and are removed when requests finish. Batches requesting logprobs, sampling
masks or trace replay keep the upstream sampler and its RNG semantics.

Startup profiling also registers unseeded sampling slots before request ids
exist. These slots initialize upstream sampling state without creating per-request
generators; seeded requests still require an admitted request id.

## Reference reuse across concurrent bursts

The Code2Wav backend keeps a runtime reference cache of 4 unless a deployment
sets `token2wav_runtime_prompt_cache_size`. The CUDA deployment raises that
target to 16. Each retained entry keeps its
temporary reference WAV and cached speech tokens, speaker embedding and mel
features. Unowned, unpinned entries are evicted when the total exceeds the
target. Active requests and prefetch pins keep their existing ownership rules
and may temporarily exceed it; the CFM setup cache is unchanged.

This targets repeated references across concurrent bursts. The first 16
English SeedTTS requests use nine different references, so a capacity of four
cannot retain the full warmed set. Fresh references still require extraction;
a warm-reference speedup does not establish cold-reference performance.
Override `token2wav_runtime_prompt_cache_size` in connector `extra` to trade
retention memory and temporary-file space for reuse. The backend default remains
four; the CUDA deployment sets it to 16 in connector `extra`.

On CUDA, the reference encoder can replay a startup graph when the prompt
width, device, precision and position tables match. A partial batch occupies
the first rows. Copying S3's int32 indices into the graph's int64 input
preserves every index. Each request owns its returned tensors before the next
replay can overwrite static graph storage.

Each secondary CFM workspace owns one captured shape, its CUDA stream and its
graph memory pool. The primary workspace processes other shapes. Concurrent
micro-batches use the original request order when copying their mel and
successor caches. The total graph count includes the secondary workspaces.
Override `cfm_max_companions` in connector `extra` (default 3; `0` disables
secondary workspaces for serial replay) to cap secondary CFM workspaces per
replica.
Only the immutable prompt prefix can be shared: a continuation that outlives
a replay must own its generated frames. HiFT follows the same lifetime rule
for its waveform and source tails.

For contiguous NVIDIA FP32 rows of 6,562 codec scores and k up to 32, the
Talker builds the full-width sorted distribution from the native top-k values
and the number of ties at the kth value. PyTorch computes the same full-width
softmax and cumulative sum. A prefix count over vocabulary IDs resolves ties
at the nucleus boundary in the stable CUDA sort order. Only discarded logits
are overwritten. Rows with an undefined softmax keep the native top-k mask.
The sampler uses the existing per-request random draws.

## Warm-reference retention validation

Compared `4dc28a45f8` with only `token2wav_runtime_prompt_cache_size` changed
from 4 to 16. Same reserved NVIDIA L20X GPU 1, vLLM 0.32.0, Torch 2.13.0+cu130,
MPS and Torch speaker backend; all three stages stay on MRv2. This historical measurement used an overlay; the CUDA deployment now sets 16.

Fixed English SeedTTS order, C16/N16, 16 warmup requests per startup, five
measured rounds per startup, two independent starts per configuration.
Baseline starts bracketed the experiment session. Each configuration completed
160/160 measured requests without failures; profiling was inactive during
measurement. These 16 requests reuse nine references. This measures retention
across warmed bursts, not cold-reference latency or arbitrary reference mixes.

| Metric, mean of ten rounds | Cache 4 | Cache 16 | Change |
| --- | ---: | ---: | ---: |
| Mean E2E (ms) | 1479 | 1278 | -13.6% |
| Mean audio TTFP (ms) | 1008 | 789 | -21.7% |
| Request throughput (req/s) | 9.467 | 10.687 | +12.9% |
| Mean audio RTF | 0.3978 | 0.3415 | -14.2% |
| Generated audio per round (s) | 64.128 | 64.208 | +0.1% |

The same 128 utterances were evaluated twice per configuration with Whisper
large-v3 and WavLM base-plus pooled embedding cosine (not official UniSpeech
speaker-verification SIM). All 256 requests per configuration were scored;
there were no failed requests, empty/missing audio, ASR failures or SIM failures.
Mean utterance WER was **2.366% → 2.032%**; cosine similarity was
**0.8478 → 0.8479**. After averaging the two runs per utterance, paired
bootstrap 95% intervals for cache-16 minus cache-4 were
**[-0.836, +0.109] percentage points** for WER and
**[-0.00087, +0.00125]** for similarity. This does not prove
accuracy equivalence or an accuracy improvement.

Configuration and Code2Wav cache regressions: **1284 passed, 1 skipped**.
Local pre-commit and `git diff --check` passed. No NPU/ROCm hardware, CUDA C32,
or full repository suite was run for this retention change. Higher retention
keeps more idle reference features and temporary WAVs; active/pinned ownership
and the CFM setup-cache capacity are unchanged.

## Seed-TTS experimental optimization bundle

The CUDA Async Duplex nightly inherits the Talker step size. The first
nightly containing [#11850](https://github.com/vllm-project/vllm-omni/pull/11850)
starts the K25 series. Earlier runs used K16. Account for this change when
comparing results across the two series.

The measured CUDA Seed-TTS configuration used Thinker ngram speculation, 16-frame
Talker K-step, two Code2Wav replicas on one GPU, grouped reference setup of
four, HiFT continuation shapes 3/43, speaker/S3 graph replay, and Flow FP16.

The vocoder stage selects its replica policy through `additional_config.replica_routing_policy`.
Omitting the policy keeps normal routing. The two-card NPU profile uses
`adaptive_secondary` for asymmetric capacity. The shared CUDA profile uses
`reference` for eligible local stateless requests.
Within each YAML layer, `minicpmo_vocoder_replica_route` is read only when the new key
is absent or null. The layers are merged after normalization, so an explicit
legacy null in a child overlay clears an inherited policy.

The single-GPU CUDA Turn and shared duplex deployments use two Code2Wav
replicas to limit memory used by replicated weights, graphs and runtime
allocations. The turn profile prefers the worker that last received the same
reference waveform when that worker has at most two more outstanding requests
than the least loaded worker. The digest only affects placement. Each worker
still validates its own cache.

CUDA MRv2 advances one codec frame per attention query. Turn inherits the
25-frame Talker step from the shared CUDA profile. The audio chunk size and
CFM step count are unchanged. NPU retains its 16-frame Talker step.
Realtime-Venus inherits the CUDA step size. Sage-Interaction keeps K16 and
prefix caching disabled. A short repetition occurred with K16 as well.
The long repetition appeared only in the K25 screen with prefix caching enabled.
The H200 duplex profile selects four Code2Wav replicas.

The shared duplex deployment admits 16 live sessions. This capacity split is not
a hardware qualification or a guarantee of the same throughput on different GPUs.
Connector tuning is scoped to `platforms.cuda.connectors` in the existing YAML.
Other platforms retain their shared defaults. The bundled Ascend profile
uses FP32 CFM by default. Set `cfm_npu_float16: true` to opt in to FP16 CFM
on Ascend, including for cross-reference batching.
Speaker replay also checks the selected backend, so CPU ONNX Runtime and
TensorRT overrides remain usable. The development runs used private CUDA MPS
on one L20X; the CUDA tuning is not qualified for other platforms.

CUDA stages admit up to 64 sequences each. During decode, Talker batches
prefills until four requests are waiting or the oldest reaches 100 ms.
CUDA Turn raises these thresholds to 12 requests or 150 ms at 32 running
requests (`ar_prefill_admission_high_load`), which can increase first-packet
latency. Thinker inherits the four-request target with an 8 ms wait threshold.

Use the high-load tier only for throughput-oriented deployments whose
first-audio budget covers the measured tail. In four C64 Seed-TTS passes,
mean audio RTF improved from 0.27084 to 0.25114, missing the 0.25 target.
Mean per-pass P99 first audio rose from 934 to 1034 ms (range 889–1401 ms).
These results cover the full profile. The 150 ms admission threshold does
not bound end-to-end latency. If any pass exceeds your service budget, or
you require no P99 regression, remove `ar_prefill_admission_high_load` from
CUDA stage 1 in a copy of the Turn YAML. Keep the 4-request / 100 ms
settings and repeat the same workload before rollout.

CUDA Turn sets `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50` per Code2Wav worker.
Other tested caps produced constant PCM despite successful HTTP responses.
Before rollout and after changing the cap or hardware, decode each complete
speech response and reject empty audio or samples with `min == max`.
Compare the same 1088 English Seed-TTS utterances against the baseline.
Nightly requires WER ≤ 5% and SIM ≥ 0.80. Mean WER rose from 2.187% to
2.269% (+0.083 percentage points before rounding). The absolute gates
alone cannot establish quality parity. If no WER increase is acceptable,
this result fails that criterion. On a waveform or quality failure,
remove the stage 2 cap, restart the workers and revalidate.

Code2Wav waits up to 12 ms for four ready requests without an additional
regular-batch cap; sequence and token budgets still apply.
Refill coalescing keeps its disabled backend default. These existing controls
remain workload-specific: disabling all policies met the C64 target and lowered
C4 first-audio latency, but had a higher C64 mean RTF and native stall ratio in
the screen. The throughput-oriented CUDA defaults retain admission and Code2Wav
batching; latency-focused deployments can disable admission waiting. This is a
latency/throughput tradeoff, rather than a universally optimal scheduler setting.
Refill coalescing only considers near-full K-step batches with one or two free
slots and at least eight running requests. C16 cannot exercise this guard with
a 64-request Talker capacity; a capacity-16 comparison must confirm that it fires.
Each replica retains up to 16 idle reference features; CPU background reference
extraction remains off. These settings are shared by
automatic deployment selection and the turn YAML, without a tuning overlay.
The realtime session admission limit remains 16, independently of the HTTP
stage queues. HTTP Seed-TTS RTF and realtime duplex busy RTF measure different
workloads and must be validated separately.
Unless an explicit `duplex_audio_encoder_cuda_graph_batch_sizes` list is set,
streaming-audio encoder graph batches follow the realtime session cap, up to
the default maximum batch of 32. This avoids the unused batch-32 arena when
only 16 sessions can be admitted. Explicit lists take precedence, including
larger device-specific buckets.

An earlier four-replica automatic deployment on L20X had a sampled whole-device serving
peak of 82,378 MiB (80.447 GiB), covering startup through generation and
excluding subsequent quality scoring. The streaming-audio graph arena fell
from 3.59 to 2.06 GiB; this does not establish a matching whole-device peak
reduction. These samples do not define a universal memory minimum or qualify
deployment on an 80GB GPU.

The CUDA deployment sets `cfm_drop_upstream_att_buffer: true` to remove the
unused upstream CFM/DiT chunk attention buffers before device placement.
`BatchedToken2Wav` manages its request and graph caches separately. The core
loader retains its default of `false` for callers using upstream streaming.

The runtime bundle includes:

- Nonblocking transfer of the retained codec history window to the Talker device.
- A CUDA single-row FP32 sampler that retains exponential noise generation and
  division, and fuses argmax with probability validation. Invalid probabilities
  still feed an asynchronous device assertion. CPU, unsupported layouts/dtypes
  and widths outside 1–8192 retain native multinomial. Seeded token and generator
  parity is tested for both eager execution and CUDA graph replay. With Triton
  available, this helper serves per-row CUDA K-step sampling, including
  mixed greedy/stochastic batches. The default all-stochastic CUDA MRv2 K-step
  path uses upstream batched exponential noise and returns before this helper.
  Default-deployment throughput measurements therefore do not isolate or
  establish a benefit from the single-row helper.
- `ref_setup_batch_size` (backend default 1; deployment default 4): group equal-shaped reference features for
  encoder/CFM setup, preserve voice order, separate output state ownership and
  bounded setup-cache retention.
- `token2wav_ref_cpu_prefetch_workers` (default 0): experimental CPU-only
  reference extraction with at most 32 pending futures. Before materializing a
  WAV, CPU submission shares the idle-prefetch pin limit of
  `max(1, runtime_prompt_cache_size)` requests. A rejected submission releases
  its pin and leaves reference preparation to chunk 0. GPU completion stays on
  the caller thread. Eviction cancels queued work or waits for an active reader
  before unlinking its WAV. Non-FP32 default dtype bypasses background work.
  Four workers regressed the C16 screen, so the default profile
  leaves this option disabled. Worker threads live for the backend lifetime.

Historical development evidence and rejected variants are recorded in
[InferRSI #435](https://github.com/InferMatrixLab/InferRSI/pull/435).
The rebased whole-PR comparison and its measured revisions are recorded in
[PR #10331](https://github.com/vllm-project/vllm-omni/pull/10331).
Those results include code and deployment changes; they do not attribute gains
to each component. Formal quality non-inferiority and independent-engine
acceptance remain unestablished.
