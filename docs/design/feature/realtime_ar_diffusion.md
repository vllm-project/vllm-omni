# Realtime AR-Diffusion sessions

> **Status:** experimental. This document describes the internal execution
> contract implemented under `vllm_omni.experimental.ar_diffusion`. It does not
> define a public HTTP or WebSocket schema.

## Scope

Realtime AR-Diffusion serves world models that generate one autoregressive
latent block per request while retaining model state across requests. The
generic runtime owns identity, event ordering, session lifecycle, routing, and
KV allocation. A model adapter owns model-specific controls and conditioning.

Hy-NoMaS and Cosmos3 Nano use this tick path for explicit cross-request
sessions. DreamZero uses the same runner capability with two logical CFG
branches. LingBot World v2 no longer uses ticks: it runs on the same runner
through step execution, where one request covers the whole rollout (see the
[LingBot World 2.0 recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Robbyant/LingBot-World-2.0.md)).

See the [KV backend and compute-member contract](ar_diffusion_kv_backends.md)
for the storage-independent interfaces beneath the existing Session layer.

## Hy-Nomas archived history selection

Hy-Nomas keeps history selection in its model adapter. In addition to `full`
and `recent`, `ar_history_mode` accepts `uniform`, `recent_mix_uniform`, and
`temporal_context` with an explicitly positive `ar_history_archive_max_bytes`.
The sampled policies use `ar_history_latent_frames` for video frames only,
plus one text block for each represented prompt segment. This differs from
the shared video/text token budget in `recent` mode. Temporal selection uses
finite positive `ar_history_temporal_gamma`, default `2.0`.

The archive preserves post-RoPE KV rows, masks, text, and action coordinates.
Byte and frame quotas remain independent of the resident GPU working set;
quota exhaustion fails explicitly. Replacement staging retains the previously
committed history until all layers and SP ranks validate the replacement.
Failed preparation leaves the old committed history and archive intact.
Total generation limits remain separate from resident and archived capacity.

See the [Hy-Nomas recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Tencent/Hy-Nomas.md#experimental-archived-history-sampling)
for policy configuration and quota semantics. W6 visual-quality acceptance
remains outstanding; these experimental policies do not change the `full`
default or establish quality/performance equivalence.

## Identities

Four identifiers have distinct lifetimes:

| Identifier | Lifetime | Owner | Contract |
| --- | --- | --- | --- |
| `session_id` | One persistent world | Session manager | Selects runner KV and model-owned state. |
| `event_id` | One control/prompt update | Transport adapter | Unique and monotonically increasing within a session, including across reset. |
| `chunk_index` | One committed AR block position | Session | Contiguous from zero; reset starts again at zero. |
| `request_id` | One chunk execution | Session | Correlates the tick with its returned metadata. |

`AsyncOmni` keeps its normal UUID-suffixed engine routing ID. The tick
`request_id` remains inside the immutable AR-Diffusion snapshot and the
standard output metadata, while caller-visible `OmniRequestOutput.request_id`
continues to use AsyncOmni's existing external-ID contract. Protocol identity
therefore does not require a private entrypoint override.

## Request lifecycle

1. `ARDiffusionSession.accept_event()` validates and queues an immutable
   `ARDiffusionSessionEvent`. Prompt and opaque control tracks may be updated in
   the same event.
2. `ARDiffusionSession.next_chunk()` serializes chunk execution and calls
   `_build_tick_locked()`. The resulting `ARDiffusionTickRequest` is a snapshot
   of the current prompt, reduced controls, ordered event IDs, and chunk index.
3. `ARDiffusionOmniTickConsumer.execute_tick()` copies the stage sampling
   parameters, stores the typed tick in
   `sampling_params.extra_args["ar_diffusion_tick"]`, constructs the normal Omni
   prompt through its `prompt_provider`, and invokes `AsyncOmni.generate()`.
4. `AsyncOmni` allocates its normal unique engine routing ID and submits one
   `OmniDiffusionRequest` through the orchestrator.
5. `ARDiffusionModelRunner._request_session()` parses the typed tick.
   `_get_or_create_session()` obtains runner-owned paged KV, and
   `bind_ar_diffusion_state()` exposes it to the pipeline only for the duration
   of `execute_model()`.
6. The model pipeline validates the tick and generates exactly one latent
   block. Cosmos3 Nano, for example, interprets action controls in
   `parse_cosmos3_nano_sim_bimanual_tick()` and
   `Cosmos3NanoSimBimanualPipeline`, and Hy-NoMaS consumes typed ticks in
   `HyNomasPipeline`; the generic runtime does not parse camera or action
   schemas.
7. The pipeline returns one `DiffusionOutput` with the generated payload and a
   mapping under `metadata["ar_diffusion"]`, serialized from
   `vllm_omni.diffusion.data.ARDiffusionChunkMetadata`.
   `AsyncOmni` exposes it as
   `OmniRequestOutput.multimodal_output["metadata"]["ar_diffusion"]`.
8. The consumer parses the standard envelope. The session commits its reducer
   state, prompt, controls, event IDs, and next chunk index only when returned
   metadata exactly equals the submitted tick snapshot.

The metadata envelope is:

```json
{
  "metadata": {
    "ar_diffusion": {
      "session_id": "world-7",
      "request_id": "ar-world-7-3-...",
      "chunk_index": 3,
      "applied_event_ids": [10, 11]
    }
  }
}
```

### One-segment rewind

An undo-capable model may hold one checkpoint immediately before its most
recently committed tick. Hy-Nomas captures its decoder window, RNG state and
the exact ordered KV layout using the bounded CPU archive. The runner stages
missing pages before publication and the pipeline synchronizes preparation
across the sequence-parallel ranks. Rejection leaves the current checkpoint
and session intact. Reset and close release the checkpoint through normal
session cleanup.

The session serializes undo with tick execution. It restores the previous
prompt and controls and decrements the next chunk index only after the
workers agree on the stable frame boundary. Event IDs remain monotonic.
Sessions with queued events or a custom control reducer cannot use this
operation. The transport owns invalidation and replacement of delivered media.
The [Hy-Nomas recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Tencent/Hy-Nomas.md#undo-the-last-segment)
describes the opt-in video WebSocket subprotocol.

## Transaction and failure semantics

Accepted events are not acknowledged as applied until the model output and
metadata are validated. Reducer `prepare()` is speculative; reducer `commit()`
and the session snapshot form one logical commit. A model, metadata, or reducer
failure leaves the chunk index and queued events uncommitted and transitions the
session to `FAILED`.

After a tick failure, worker state is closed because a forward may have
partially modified or already released KV. The same chunk is not retried in
place. A caller must explicitly reset the session, starting again at chunk
zero, or close it.

Explicit close follows this state machine:

```text
ACTIVE or FAILED
       |
       v
    CLOSING ---- worker cleanup succeeds ----> CLOSED
       |
       +------- worker cleanup fails --------> CLEANUP_FAILED
                                                   |
                                                   +-- close retry --> CLOSING
```

`CLEANUP_FAILED` is a local tombstone. The session manager retains it, rejects
creation of the same `session_id`, and rejects reset. Only an idempotent close
retry that succeeds removes the session. Timeline WebSocket disconnect cancels
an in-flight generation request through the engine abort path, then closes the
worker session.

## KV ownership and capacity

The storage boundary `KVCacheLifecycle[OwnerT]` separates finishing a compute
request from releasing retained history. Legacy owners are session/branch
adapters, not individual service request IDs. `ARDiffusionKVCache.finish_request`
validates the owner and preserves its window/segment history; the successful
request or emitted-chunk boundary in the runner calls it through
`ARDiffusionKVState.finish_request`. Session close/reset and segment eviction
use `release_history` to return pages to the existing pool. The old
`end_request` method remains a compatibility entry point for full release.
These operations do not add per-step synchronization or change history policy,
layout, capacity, or model sampling.

`ARDiffusionKVCacheSpec` is the pipeline-owned immutable geometry contract. It
declares:

- TP-local self-attention geometry, AR block size, sink, and recent window;
- logical KV branches and their worker-local slots;
- fixed-length cross-attention caches;
- scratch tokens required by an uncommitted forward;
- persistent model-owned CUDA bytes per resident session; and
- the requested resident-session capacity.

The runner computes:

```text
required(capacity) =
    scratch
  + managed_self_attention_pages(capacity)
  + capacity * cross_attention_bytes_per_session
  + capacity * model_owned_state_bytes_per_session
```

`gpu_memory_fraction` is a soft expansion budget:

```text
configured_budget = available_device_bytes * gpu_memory_fraction
effective_budget = max(configured_budget, required(1))
```

If `required(1)` exceeds actual available device memory, initialization fails.
Otherwise the runner always admits one viable session and uses the configured
fraction to select additional resident sessions up to the model-declared cap.
All model-owned reservations are deducted before the paged self-attention pool
is allocated.

LingBot advances a session-owned causal Wan VAE encoder for each condition
block: the opening pixel frame is followed by four zero pixel frames per later
latent frame. It retains one current condition block, with separate committed
and in-flight encoder histories so a failed block cannot overwrite committed
context. The state reservation includes both encoder histories, derived from
the encoder's convolution input grids, and the streaming decoder cache. These
caches are released through the same close/reset hooks. Condition encoding
currently requires the unpatched, non-tiled Wan encoder path; the existing
decoder's tiling fallback remains independent. Real-weight GPU parity with a
full-horizon encode still requires validation because the pointwise posterior
projection now runs per block.

DreamZero reports the measured 603 MiB per-session Wan VAE causal-convolution
state.

## Concurrency and routing limits

The current runner executes one request at a time:

- `max_num_seqs` must be one;
- request batching and diffusion step execution are rejected;
- one AR block is generated per engine request; and
- an AR-Diffusion stage must have exactly one replica.

The single-replica restriction is intentional. Multi-replica support requires
session-affine routing so every tick, reset, and close reaches the worker that
owns the session. Random or round-robin routing is not correct.

Multiple resident sessions may share one runner. Capacity selection accounts
for all persistent pools, and the runner performs LRU eviction through the same
model lifecycle hook used by explicit close.

## Model boundary

The generic runtime transports controls as opaque
`ARDiffusionControlInput(track, schema, data)` values. Model adapters validate
and reduce those values. This keeps target/velocity, key state, pose,
intrinsics, and other model-specific conventions out of the session protocol.

LingBot World v2 uses the runner through step execution rather than ticks:

- `lingbot_world/actions.py` parses request-scoped WASD `camera_action_script`s
  and integrates them into camera trajectories;
- `lingbot_world/camera.py` loads or constructs camera trajectories and Plücker embeddings;
- `lingbot_world/transformer.py` implements checkpoint-compatible causal attention; and
- `lingbot_world/pipeline.py` constructs conditioning, owns small non-KV session state, and
  produces one block per step-execution chunk plus the standard metadata envelope.

For finite LingBot requests, each rank checks the full FP32 initial noise
shape against a 512 MiB per-request budget before encoding the prompt.

## Ulysses sequence parallelism

LingBot supports pure Ulysses sequence parallelism for both direct and
AR-Diffusion execution. With Ulysses degree greater than one, hidden tokens,
camera features, token-expanded timestep modulation, and RoPE tables are sharded
together. Without SP, timestep modulation retains the frame-broadcast path.
Self-attention performs the sequence-to-head all-to-all before reading or writing
paged KV, while static text K/V uses the same local head shard. Text K/V shards
own compact storage; cross-attention exchanges query/output layouts to use these
shards. This retains the shared cache geometry and reduces text K/V storage at
the cost of two all-to-all calls per layer.

The output head projects local tokens before gathering the flow values. For
the 14B model this reduces the gathered width from 5120 to 64; frame modulation
uses each shard's global token offset, including shards that split a frame. Only
`ulysses_mode="strict"` is supported; `advanced_uaa`, Ring, and AllGather-KV modes
remain unsupported for this model.

### LingBot SM90 serving profile

`lingbot_world_v2_stepwise.yaml` selects eager BF16 with one visible GPU.
The same file enables `lingbot_sp_fast_path` for two or four visible SM90 GPUs
with SageAttention and Gluon. CI pins `lingbot_profile` in the stage overrides
so the runtime, accuracy capture and benchmark metadata use the same settings.

Explicit topology takes precedence over automatic selection. Device assignments,
parallel settings and parallel strategies set in the deploy YAML, including a
`base_config` overlay, or on the command line are preserved as written. On CUDA,
automatic selection falls back to eager BF16 if the NVML capability lookup
fails or FlashAttention resolves to FA2. An SM90 profile requires FA3 or FA4
and effective 160-token KV pages at startup. It fails with an explicit error if
either is incompatible, instead of reducing the page size or changing profile.

The optimized implementation uses Ulysses. It exchanges quantized hidden tokens before
projecting each rank's QKV heads. The cache manager still owns the original
BF16 pages and selects the full visible window. The compiled attention operator
receives the valid length separately from capacity. The two steady layouts
(28,088 and 28,096 tokens) use temporary SageAttention operands. Window growth
uses standard paged attention. Four probes precede the clean writeback.

The session owns up to four camera projection entries. All ranks must agree
on a bitwise match of the local camera tokens. Rotary tables remain specific
to the current frame offset. The first VAE decode initializes the temporal
history one latent at a time. Later calls decode all three latents together
and retain the causal history. All ranks participate in the spatial collectives
before rank zero sends the RGB chunk through the local result queue.
See the [SM90 recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Robbyant/LingBot-World-2.0.md#experimental-sm90-serving)
for constraints and dependencies.

## NPU host lengths

On NPU, LingBot passes the singleton forward's valid query and KV lengths
from the CPU-owned forward context into paged attention after preparation.
Direct replay uses the visible tensor shapes. The NPU custom op declares
the KV pools as mutable inputs.

With BF16 pages, when a layer resolves a quantized self-attention policy from the
diffusion attention configuration, LingBot copies that policy into the
per-layer paged inputs and the NPU op runs MindIE-SD quantized attention over
the gathered visible KV window. Denoising forwards use the configured FP8
operator; the Commit forward stays BF16 so persistent history is written by
the native operator. Action K/V tokens, non-NPU devices, unsupported precision
or input shapes, and missing runtime dependencies raise instead of falling
back silently; request-local direct replay also rejects an active quantized
policy. The default path without an explicit quantized policy is unchanged.

The optional `quant.fp8_kv_prepare` selector is propagated with the same
per-layer paged inputs and custom-op signature (`head_major` or `fused_quant`).
`head_major` gathers the exact valid KV window into contiguous BNSD K/V before
MindIE-SD attention; `fused_quant` is an explicitly isolated C8V16 prototype
that reproduces rotations, block sizes, tail/all-zero handling, and block
scales, and requires `fp8_fa_mode: C8V16_TILING512` plus MindIE-SD's
pre-quantized FIA adapter. Both preserve the formal rotation and error checks;
dense paths reject `fp8_kv_prepare`, and the default path is unchanged.

The opt-in persistent path described in [RFC #10254](https://github.com/vllm-project/vllm-omni/issues/10254)
stores E4M3 K/V and E8M0 scales together. K groups span 32 head elements,
V groups span 32 tokens. CANN packs scale pairs on the innermost axis. Both denoising and commit use non-causal paged
FIA. Sealed pages stay untouched. Each request adapter retains its own
partial BF16 tail for each layer. A single in-flight forward can append
to that tail on a temporary page without modifying committed history.
After FIA succeeds, commit publishes the updated page and its scales.
Releasing history drops the adapter's tails. For bounded windows, the
pool is sized for the admitted sessions plus in-flight and scratch space.

LingBot preserves the input residual dtype after self-attention, camera
modulation and the FFN on Ascend. This keeps BF16 residuals compatible with
the cross-attention LayerNorm in both eager and leased execution.

## Non-goals

This contract does not currently provide:

- a public HTTP or WebSocket request schema (the structured-interaction
  frontend is tracked separately in
  [#5527](https://github.com/vllm-project/vllm-omni/pull/5527));
- camera/action semantics shared by every world model;
- session migration or replication across workers;
- retry of an ambiguous partially executed chunk;
- cross-stage KV transfer; or
- decoder state management by the explicit tick protocol.

Those features can be layered on top without adding LingBot-specific identity
or lifecycle fields to the generic runtime.

## Streaming VAE ownership

For stepwise video output, `SupportsStreamingDecode` defines the common
`decode_chunk(latent, state)` call. `StreamingDecodeState` tracks progress,
resident cache bytes, and release. `WanStreamingDecodeState` holds Wan's
causal-convolution slots and cursor. ABot's TAEW2.2 decoder keeps its MemBlock
history in its own state. The pipeline owns each session's state and releases
it on reset or close. LingBot's SP8 output options belong to
`WanStreamingDecoder`.

`WanStreamingDecoder` supports interleaved sessions sharing a VAE. It advances
the caller's cache under the VAE execution context and applies the opening
frame rule once per session. The caller selects the non-tiled path and
configures any spatial sharding before invoking the adapter.

`DistributedAutoencoderKLWan` owns the module-cache path. Its public decode
entry points select tiling and distributed execution before calling the
temporal primitive. Vidu S3 uses that primitive with `keep_cache=True` for
successive windows of one clip, with the caller managing `clear_cache()` and
`first_chunk`. This path advances the VAE's own cache.

## Required regression coverage

CPU contract tests cover:

- separation of tick correlation IDs from internal engine routing IDs;
- event ordering, metadata equality, and reducer fail-closed commit;
- close/disconnect failure tombstones and cleanup retry;
- capacity one under the default fraction for shipped LingBot geometry;
- capacity expansion under a tuned fraction;
- DreamZero model-owned state accounting;
- runner session reuse, reset, close, LRU eviction, and forward cleanup; and
- LingBot model registration, imports, camera action scripts, and stepwise
  chunk metadata.

GPU validation must additionally exercise real model loading, action input,
prompt switching, rolling-window replacement, reset, close, finite output
latents, and exact metadata/request identity.

## Experimental WorldKV memory for LingBot World

`model_config.worldkv` opts LingBot into training-free, pose-indexed KV memory.
Without it, the native sink and window paths are unchanged. Units are latent
frames; `window_frames` includes the 3-frame current chunk.

```yaml
model_config:
  worldkv:
    window_frames: 18
    sink_frames: 3            # multiple of the chunk size when retrieving
    retrieval_frames: 9       # budget after compression; 0 disables retrieval
    bank_bytes: 51539607552   # per-memory CPU bank, FIFO eviction
    world_keep_ratio: 0.25    # 1.0 disables compression; needs retrieval
    world_score: pairwise_mean  # or centroid, as in the released code
    reuse_attention_kv: false  # cache assembled windows across denoising forwards
    prefetch_kv: false         # CUDA host-bank retrieval on a dedicated stream
    prefetch_bank_allocation: false  # allocate the next host chunk during denoising
    layerwise_bank_copy: false  # overlap uncompressed CUDA publication with later layers
    # host_bank_limit_bytes: process-wide cap, defaults to physical memory
```

- **Retrieval:** every chunk committed after the sink is copied to the bank
  at commit, keyed by its middle-frame C2W pose, while it may still be in the
  local window. Only chunks that have left the visible sink and recent window
  are retrieval candidates. Each chunk ranks them by translation plus rotation
  distance and fits whole chunks into the budget, in time order with original RoPE.
- **Compression:** only bank rows; the anchor frame is kept in full.
- **Assembly:** canonical GPU history contains an uncompressed sink and a
  contiguous recent suffix. Host-known frame boundaries select views of these
  regions before concatenation with retrieved and current rows, avoiding
  per-layer GPU index discovery and scalar synchronization. Bank compression
  does not change these history boundaries. With `reuse_attention_kv`, each layer
  assembles its window once per chunk and overwrites only the current K/V tail
  on later forwards. These borrowed attention views are consumed before the next
  forward on the same compute stream. Pose/geometry changes, commit, failure and
  close invalidate them. GPU admission includes one extra full window per layer.
- **Transfers:** CUDA commits copy K/V into pinned host memory on a separate
  stream. Host-bank retrieval waits for that copy; uncompressed chunks still
  resident in GPU history are read directly. At most one publication remains
  in flight. By default, uncompressed publication borrows the new history's tail; separately
  owned compressed source storage is included in the GPU reservation.
  Each publication packs K/V into one host allocation per dtype, with disjoint
  views for individual layers. Live chunks never share backing storage.
  History and bank rows store only K/V. Keys already carry their RoPE
  positions, and frame boundaries come from host-side chunk bookkeeping.
  With `prefetch_kv`, the first layer queues selected K/V for all layers on a
  dedicated CUDA stream. Each consumer waits for its own layer event and records
  destination storage on the compute stream. Cancellation drains outstanding
  prefetches before releasing cached rows. CPU execution uses ordinary retrieval.
  These options default to false and can be enabled independently.
  With `prefetch_bank_allocation`, a worker prepares at most one upcoming
  publication's pinned allocation once layer geometry is known. Commit consumes
  it; forward failure and close wait for the worker and discard it. The worker
  owns allocation sizes and a device index, not request or GPU tensor references.
  This option does not preallocate the entire bank; its benefit depends on the
  host allocator and must be measured with the selected process-wide settings.
  With `layerwise_bank_copy` and uncompressed CUDA banks, each clean layer
  queues its K/V copy as soon as the layer produces it. Later layers can compute
  while earlier copies run. Publication remains transactional: all layers,
  the output head and retention must succeed before the bank changes. Failures
  drain staged copies before releasing their host storage. GPU admission also
  reserves the pending chunk's K/V storage while copies remain in flight.
  CPU, compressed banks and unavailable prior geometry use ordinary publication.
  This option defaults to false and does not require background allocation.
  Pinned allocations use PyTorch's caching allocator; initial bank filling
  still incurs allocation costs. `bank_bytes` bounds live entries, not allocator
  caches or the temporary replacement chunk needed for transactional publication.
- **Bank size:** about 1.79 GiB per chunk at 480x832, bf16, ratio 0.25. A
  revisit is recalled only while its chunk is still in the bank; the first
  eviction logs a warning.
- **Limits:** single rank, single sequence, eager, clean-x0 commits. Deep
  Sink, Participative Compression, RoPE rebasing and CausVid keys are rejected.
- **State:** history and bank publish only after an all-layer clean forward;
  failures, reset and close leave canonical state unchanged.

For large CUDA host banks, PyTorch's host-registration allocator can reduce
cold pinned-allocation cost. Before starting the process, add
`pinned_use_cuda_host_register:True,pinned_num_register_threads:8` to
`PYTORCH_ALLOC_CONF`, preserving any existing allocator options. This is a
process-wide PyTorch setting, not a WorldKV configuration field; benchmark it
with the actual workload and host CPU resources. It changes how pages are
allocated and registered rather than preallocating the entire bank. See
[PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-alloc-conf).

For fixed-size large chunks, PyTorch versions supporting
`pinned_max_round_threshold_mb` can also use
`pinned_max_round_threshold_mb:128` in the same allocator configuration.
Allocations larger than that threshold use their requested size rather than
rounding up to a power of two. This can reduce physical pinned-memory overhead;
it does not change the logical `bank_bytes` limit or guarantee a latency gain.
Measure allocator memory and E2E latency separately for the actual chunk sizes.

This is a method transfer, not a reproduction of the paper's benchmark.
Quality and performance claims need E2E results for the exact revision.
