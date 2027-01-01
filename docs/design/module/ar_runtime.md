---
title: Autoregressive Runtime
kind: module
status: draft
owners:
  - "@tzhouam"
  - "@yinpeiqi"
  - "@Sy0307"
  - "@Gaohan123"
  - "@ZhengWG"
  - "@wuli666"
primary_code_paths:
  - vllm_omni/core/**
  - vllm_omni/worker/**
related_code_paths:
  - vllm_omni/model_executor/**
depends_on:
  - engine_orchestration.md
  - model_integration.md
  - input_output_modality_contracts.md
validation_paths:
  - tests/core/**
  - tests/worker/**
upstream_refs:
  - vllm.v1.core
  - vllm.v1.worker
last_reviewed: 2026-12-23
---

# Autoregressive runtime

The AR runtime extends vLLM scheduling and worker execution for omni-stage
inputs and outputs while preserving vLLM scheduling and cache semantics.
The `vllm_omni/worker/` package contains the stage workers, Model Runner V2
implementations and their shared utilities. The AR and generation workers
construct `OmniARModelRunner` and `OmniGenerationModelRunner`, respectively.
The upstream `vllm.v1` package name does not select Model Runner V1.

For multi-frame Talker decode, a request near the context limit can force a
uniform single-frame step on static backends. Dropping drafts lets the normal
length cap deliver the final chunk. Finishing the request early can leave the
downstream stage waiting for that chunk. The runner reserves new draft slots
when all rows have codec state again.

Cross-stage KV export consumes one bound cache per logical attention layer.
Ascend MRv2's flat page-copy buffer list contains K and V as separate entries;
the NPU runner retains the attention bindings for export instead, including
the logical positions of layers that share KV. Reinitializing KV allocation
refreshes this view before it is used by the transfer manager.

The experimental Mooncake KV/HS backend uses the existing MRv2 external-load
state transitions for Qwen3-Omni turn requests and duplex utterances, which
are also ordinary requests. Its connector must withhold
successful receive completion until both GPU KV and request-local CPU captures
are ready. For a cancelled or failed load, it reports completion once the
native KV copy drains, so a CPU-only HS read never holds destination GPU
blocks. Its prefix lookup is asynchronous: a slow Store delays only requests
waiting for that lookup, and a lookup past its deadline is a miss.
A failed receive uses the explicitly configured `recompute` policy;
the upstream `fail` default still terminates requests for other configurations.
Restored captures are merged before output publication and consumed once per
request attempt. With local prefix caching enabled, successful external loads
populate the matching local CPU capture slots before receive completion. The
local prefix-cache rewrite then assembles local, externally promoted, and fresh
rows once; the Mooncake rewrite stages only newly computed prompt rows. See
[KV offload configuration](../../configuration/kv_offload.md#mooncake-kv-and-hidden-state-caching-experimental)
for configuration, scope, and validation limits, and the
[Mooncake KV/HS cache design](../feature/mooncake_kv_hs_cache.md) for its
lifecycle and the two-level mode.

MRv2 preserves the auxiliary output tree when capturing PIECEWISE CUDA graphs,
because their replay returns that tree directly to model postprocessing.
FULL captures and their NONE-mode warmup flatten auxiliary tensors into the
native graph buffers; FULL replay restores the tree before postprocessing.
Both paths therefore publish the same named hidden-state fields to prefix
caching and downstream stages.

OmniModelState adds forward metadata only when the model's signature accepts
it. Real inputs and capture dummy inputs share this contract, resolved before
capture temporarily wraps the model's forward method. Models accepting
`**kwargs`, or whose signature cannot be inspected, retain all three metadata
fields. This does not filter upstream inputs or remove the intermediate buffers
used by preprocess and postprocess hooks.

Models such as Qwen3-TTS whose `forward()` returns a tensor and whose
`make_omni_output()` builds the multimodal payload afterward declare
`mrv2_forward_returns_tensor = True`. Their multimodal-output capability does
not require excluding FULL capture.

MRv2 computes prompt logprobs after sampling and may split prompt hidden states
into arbitrary row chunks. A model whose sampling logits depend on request-local
state or full-batch row spans can expose `compute_prompt_logits(hidden_states)`
for stateless prompt chunks and the startup sampler profiling pass. The runner
otherwise falls back to `compute_logits`; real sampling keeps the model's normal
request-state validation and updates.

An async stage may declare `omni_client_multimodal_output_keys` for small
client-visible side channels, such as Nemotron's function tokens, tool-result
ownership acknowledgements and fast-path state. MRv2 preserves request alignment
when publishing these fields alongside the normal client outputs, while keeping
the complete inter-stage payload available to the connector. Undeclared latent
fields remain off the client channel.

Request-batched MTP uses its own FULL graph wrapper. Capture and replay select
the same FULL descriptor from the MTP capture sizes, bounded by
`max_num_seqs`, independently of the backbone's graph mode. A backbone that
uses PIECEWISE graphs must not make the MTP wrapper bypass its captured graph.
This does not enable graphs for an eager or graph-unsafe MTP implementation;
requests without a supported capture bucket retain eager execution.

After applying sampled output, the AR scheduler publishes only completed KV
blocks to upstream prefix caching, including on its plain-decode path. Async
placeholders and speculative steps use `num_computed_tokens - num_in_flight_tokens`
as the materialized frontier. Stale output and requests that were not running
before the update do not publish blocks. Publication precedes stop cleanup so
the last completed blocks remain reusable after a request finishes.

For Bagel image editing, the vLLM 0.34 prefix-range helper receives shallow
`image` views of the custom `img2img` features so both VAE and ViT embedding
spans retain bidirectional attention. The original features keep their modality,
encoder data, cache identifiers and placeholder masks. Upstream still computes
the ranges and applies sliding-window and padding rules. This adapter is installed
from `vllm_omni.patch` for the upstream V2 runner; it is unnecessary
with vLLM versions that build the ranges inline.

MOSS Local's fused and separate depth-attention paths share an explicitly
rounded initial weighted value and the same FMA accumulation order. This
preserves bitwise parity when the compiler inlines attention into sampling,
including SM89 code generation affected by LLVM SLP reduction reordering.

## Qwen3-Omni Talker sampling

The MRv2 Talker adapter follows the selected vLLM sampler's dispatch contract,
including its `has_topp_only_rows` predicate. Seeded rows pass that predicate to
top-k/top-p masking before the model's categorical draw with request-local Torch generators.
Unseeded and greedy rows keep upstream sampling. When mixed rows have already
been masked, their upstream call disables repeated masking and fused sampling.

Residual codebooks use a second request-owned generator that persists across
frames and is independent of batch ordering. An explicit `tts_local_seed`
takes precedence; otherwise the Talker stage seed is domain-separated from
codebook 0. Seedless requests retain global-RNG sampling. Qwen3-Omni prepares
the outer MTP graph's uniform input with the eager predictor's exact draw
shapes: one request-local row at a time for seeded or mixed batches, and one
contiguous batch tensor per residual step for entirely unseeded batches. Graph
padding uses a constant and consumes no RNG. This preserves generated values
and post-draw generator states while keeping the whole-MTP graph available;
the Qwen3-Omni CUDA and ROCm predictors do not have compensating inner graphs.

Custom samplers register their selected JIT kernels while the runner's startup
registry is active. The Talker's seeded stream uses native top-k/top-p
masking even when unseeded sampling selects FlashInfer, so it registers those
native kernels explicitly. AR workers also warm the existing fused-MoE prefill
batch sizes on the V2 runner before CUDA graph capture and JIT
monitoring. These startup passes leave EPLB load recording disabled.

## MiniCPM-o native duplex phase rotation

The opt-in boolean `minicpmo_duplex_split_prefill_decode` (implemented in
`vllm_omni/core/sched/pd_rotation.py` via `LocalPDRotator`) schedules ready
MiniCPM-o 4.5 and 5.5 duplex Thinker prefill and decode requests in separate
local steps. The option defaults to false. The default 5.5 duplex profile
enables it and limits new prefill admissions to one per step. Enabling it
on turn mode, the Talker, or other models logs a warning once and leaves
normal scheduling active.
Because admission is shared, an ordinary chat request in the running list
or any of the three waiting queues bypasses rotation for the entire step.
Seeded isolation (`solo`, `drain`, or deferred admission steps) also bypasses
rotation. The next native-only step retains the previous phase preference.
Admission and preemption replay count as prefill, including a one-token
append. A preempted request with undrained deliverable stale output cannot
claim a prefill turn until its in-flight output drains. A decode step closes
new admission when holding back a ready prefill or when a pending grammar
future could resolve during booking, while leaving admission open on empty or
non-grammar decode-only steps so upstream refreshes `prefill_capacity_bound`.
A pending or failed grammar cannot claim a prefill turn. A failed grammar is
skipped during probing so any ready prefill behind it still stays separated
from decode; when no ready prefill follows, upstream records the error while
decode continues. Single-phase steps update the
next-phase preference so newly arriving work is not delayed by a redundant
same-phase turn. Pause state, upstream prefill throttling, context space for
the sampled token and the output limit across all in-flight steps still
constrain scheduling. Before holding a ready decode, the rotator checks
local KV capacity including the watermark for the first prefill chunk (plus
speculative padding/lookahead) and, when full-input reservation is enabled,
the full input. AR generation coalescing runs ahead of rotation on combined
prefill/decode readiness. Deferred requests retain queue and KV ownership.
The rotator restores their eligibility and admission limits in `finally` and
commits the next phase preference only when scheduling succeeds.
See [the duplex design](../fullduplex.md#local-pd-phase-rotation) and the
regressions in `tests/core/sched/test_pd_phase_rotation.py`.

## Full-payload input scheduling

For a downstream, non-async stage with `requires_full_payload_input`,
`OmniSchedulingCoordinator` parks requests until the Model Runner receives the
complete upstream payload. `OmniConnectorModelRunnerMixin` keeps that payload
in its local cache and uses `SchedulingMetadataAdapter` to translate
model-specific fields into `SchedulingMetadataUpdate`. The Scheduler consumes
only the typed update and readiness signal; it does not inspect payload fields.

ZONOS2 registers a synchronous full-payload producer alongside its chunk
producer. With codec chunking disabled, the orchestrator admits a token-only
DAC prompt and the native connector carries the raw codes and terminal frame
boundary. Inline prompt metadata does not bypass the input readiness gate.

The receive flow is
`process_pending_full_payload_inputs()` -> `register_chunk_recv()` ->
`recv_full_payload_inputs()` -> `SchedulingMetadataAdapter.extract()` ->
`OmniConnectorOutput` -> `update_request_metadata()`. Native MRV2 async
receive also uses this coordinator and typed updates, with the built-in
metadata adapter. The runner owns chunk transfer on every streaming edge.

## Admission on stages that cannot replay preemption

On a stage with `recompute_preemption: fail`, a preempted request ends with
`FINISHED_ERROR`. For a single full-attention KV cache group, `OmniARScheduler`
uses `reserved_blocks` in `allocate_slots` to leave room for unfinished prompts,
expected growth and any speculative decode slots. A new request waits if the
free blocks cannot cover both its own needs and those of admitted requests.

For example, with five usable blocks of 16 tokens each, three requests with
16 prompt tokens and up to 32 output tokens each can all fit their prompts.
Each may need three blocks to finish. With no completion history, the scheduler
admits one and queues the other two because two requests would need six blocks.

Before the first normal completion, the stage admits requests using their
`max_tokens`. Later admissions use the largest growth observed on normal
completions, capped by each request's `max_tokens`. A running request keeps
its admission estimate as a floor. A short completion cannot reduce that
estimate, but a longer completion can raise it up to the request's cap.
Draft and lookahead slots are added before rounding to blocks, subject to
the model context limit.
A longer request can still be preempted, and a large past request can delay
shorter ones.

The first tracked request can always try to allocate blocks so the queue can
make progress. The reserve never delays an already admitted request. Resumable
sessions remain untracked even after input ends, so their future growth can
still put pressure on the pool. Stages with `allow` keep vLLM's admission policy.

Resetting the prefix cache with `reset_running_requests=True` puts running
requests back in the queue. They give up their reservations and go through
admission again. Replaying an existing output does not increase its output cap.

For an in-flight prefill or parked async KV load, the scheduler counts the
larger of two overlapping reservations once. An incoming load also gets credit
for the speculative step vLLM already reserves. In both preemption modes,
aborting a load releases its future reservation immediately. A transfer still
in progress keeps its blocks and counts once toward the in-flight load limit
until the connector reports completion.

## Candidate invariants

### AR-INV-001: vLLM owns base scheduling semantics

**Rule:** Omni schedulers MUST preserve upstream request-state and cache
transitions unless an Omni-specific difference is documented and tested.

### AR-INV-002: Omni data crosses explicit adapters

**Rule:** Modality-specific stage data MUST be converted at an input or output
adapter, not injected through unrelated scheduler state.

### AR-INV-003: Workers execute assigned work

**Rule:** Workers and model runners MUST NOT implement cross-stage routing.

## Model-owned sampling metadata

ZONOS2 supplies a model-owned MRv2 ModelState and sampler. Its eager adapter
builds preprocessing snapshots from resolved request parameters and the
synchronous input batch's progress. Chunked re-prefill retains the committed
output count until replay reaches the end of the saved sequence.

The existing `request_id` is the sole request identity across preprocess,
forward and postprocess. `data_entry_keys.py` owns `REQUEST_ID_KEY`,
`REQUEST_SAMPLING_PARAMS_KEY`, `OUTPUT_TOKEN_COUNT_KEY` and
`LAST_OUTPUT_TOKEN_KEY`. The sampling fields are transient preprocessing
metadata, not `OmniPayload`/`MetaStruct` wire fields. The ZONOS2 adapter maps
the native buffer's `req_id` to this model identity in a shallow snapshot;
only model-owned codec state persists. Its registered sampler emits owned
current-step codes after forward, with zero sampled tokens for partial
prefill. Scalar lifecycle feedback and codec history survive slot removal on
preemption, keyed by request ID, and are released on finish or cancellation.

Sampling snapshots contain resolved vLLM values. Omitting offline request
parameters selects deployment defaults; supplying `SamplingParams` overrides
the complete parameter set, including values equal to vLLM's class defaults.
Multi-codebook history needed for reconstruction remains request-owned
multimodal state; lifecycle continue/stop tokens cannot replace that history.
Partial prefill must not advance sampling state. Finished and cancelled
requests release model-owned state through the existing lifecycle callback.

## Model-owned request lifecycle

Model states can implement `get_request_lifecycle(scheduler_output)` to return
a `RequestLifecycleUpdate` before the runner admits new requests. Reset IDs
clear both model-owned state and native slots before the same IDs enter a new
phase. Release IDs free only native slots, leaving model-owned jobs alive.
Real finished/aborted IDs still notify the model even after a slot was released.
These worker transitions do not mutate the scheduler's completion metadata.

`finalize_runner_output(output, idle=...)` runs on the AR worker thread after
sampling and on no-forward steps, outside graph capture/profiling. It can
publish work that outlives native slots. Ordinary model states preserve the
original deferred output without synchronizing it. YuE2 uses these hooks for
ABC phase replacement and request-keyed NAR/VAE completion, through the shared
`OmniARModelRunner` and standard worker.

## Token-only output payloads

An AR stage whose downstream decoder consumes sampled tokens rather than
hidden states can set `omni_pooler_payload_include_hidden = False`. Hidden
states remain available for logits and sampling; prefill conditioning and
other required multimodal outputs still cross the stage boundary.

A processor that needs cumulative sampled IDs on steps without a tensor payload
declares `_requires_full_token_history = True`. The runner preserves the prefix
through the final flush. Other processors receive a snapshot with the latest
token and count after the first chunk.

When hidden and multimodal payloads are absent, the shared runner skips empty
per-request payload construction. Prefix-cache merges and pending model
postprocess retain the normal path. This policy is independent of whether
output materialization runs inline or in the background.

Inline construction consumes query offsets, scheduled-token counts and
scheduler metadata before the next execution can reuse them. Background
construction snapshots those inputs. Both paths reuse the request IDs already
copied by upstream bookkeeping; connector collection stays on the main thread
because it can run a tensor-parallel collective.

## GPU memory accounting and output snapshots

Workers size the KV cache from model weights, persistent runner buffers
allocated before profiling starts (torch allocations beyond the weights at
that point), the profiling-window peak increase and non-torch memory, then
reserve CUDA graph and auxiliary graph memory separately. Upstream
profiling's `non_kv_cache_memory` is not used, because it also counts memory
the caching allocator reserves without allocating, such as graph pools
captured at model load; co-located stage budgets are tuned without it.

MRv2 asynchronous output snapshots reuse one capacity buffer per dtype/device
group in each ring slot. The slot waits for its previous device-to-host copy
event before reuse or growth. Shorter outputs publish and copy only the live
prefix. Retained GPU storage is bounded by each slot's largest payload rather
than accumulating a buffer for every prefill length; published CPU outputs
own their storage independently of subsequent slot reuse.

## Request-local model errors

MRV2 model states can return an owned, step-local failure mask from
`get_request_errors()`. `OmniAsyncOutput` copies it alongside the other output
tensors and resolves request IDs after the copy completes. Before handing
outputs to the native data plane, it removes failed rows' tokens and audio
payloads. The scheduler then marks only those requests `FINISHED_ERROR`, frees
their state through the normal completion path, and propagates `FinishReason.ERROR`
to the API. Healthy rows continue. Numerical failure must not be represented as
an ordinary EOS or a successful, truncated audio response.

Ming3's `create_omni_model_state` hook selects its model-owned state before
generic hybrid dispatch, preserving its flow and AudioVAE lifecycle.
Ming3 defaults to one MRV2 stage containing the backbone, flow head and
AudioVAE, without an inter-stage connector. The VAE cursor stays on device and advances under
the same emission-or-flush mask as the decoder's KV length. Invalid rows
leave both unchanged; CUDA graph padding rows expose no cached tokens.

## Safe-change guide

Test request lifecycle, abort, cache state, and every affected worker execution
mode against the supported upstream vLLM contract.
