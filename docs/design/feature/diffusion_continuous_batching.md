# Diffusion Continuous Batching

This document describes the unified diffusion execution architecture, including
request execution, request-level batching, step execution, continuous batching,
and output delivery. For user-facing configuration and CLI examples, see
[Diffusion Execution Modes](../../user_guide/diffusion/execution_modes.md).

## Overview

`DiffusionEngine` selects an execution mode from `step_execution` and uses
`max_num_seqs` as that mode's scheduler capacity:

| Configuration | Engine mode | Scheduler | Execution |
| --- | --- | --- | --- |
| `step_execution=False`, `max_num_seqs=1` | `REQUEST_BATCH` | `RequestScheduler` | One complete request-level `forward()` |
| `step_execution=False`, `max_num_seqs>1` | `REQUEST_BATCH` | `RequestScheduler` | One fused `forward()` over compatible requests |
| `step_execution=True`, `max_num_seqs=1` | `STEP_BATCH` | `StepScheduler` | One request advanced one denoise step per scheduler tick |
| `step_execution=True`, `max_num_seqs>1` | `STEP_BATCH` | `StepScheduler` | Compatible requests advanced together in step waves |

Serial request execution is handled inside `REQUEST_BATCH`; it is not a
separate engine mode. Similarly, continuous batching is the multi-request
configuration of `STEP_BATCH`, not an independent execution mode.

The engine performs the following initialization:

1. Resolve model-specific pre- and post-processing hooks.
2. Select `REQUEST_BATCH` or `STEP_BATCH`.
3. Construct the configured `DiffusionExecutor`.
4. Construct `RequestScheduler` or `StepScheduler`, unless a scheduler was
   explicitly injected.
5. Bind `execute_batch` or `execute_step`.

`DiffusionEngine.make_engine()` owns startup warmup after engine construction.
This keeps construction, backend selection, and warmup failure cleanup in one
lifecycle.

## Unified Output Stream

All asynchronous diffusion requests use the same per-request output stream,
regardless of whether the caller exposes streaming results to the user.

```python
async for output in engine.step_streaming(request):
    ...
```

When a request is admitted, the engine creates an
`asyncio.Queue[DiffusionOutput]` keyed by its request ID. The busy loop sends
both intermediate chunks and final results through that queue:

```text
request
  -> scheduler.add_request()
  -> scheduler.schedule()
  -> execute_batch() or execute_step()
  -> scheduler.update_from_output()
  -> per-request output queue
  -> step_streaming()
```

Streaming callers forward every yielded output. Non-streaming callers consume
the same generator to completion and return only its final output. This avoids
maintaining separate future-based and queue-based result paths.

`DiffusionEngine.step()` and
`async_add_req_and_wait_for_response()` remain deprecated compatibility
wrappers. New integrations should consume `step_streaming()` or
`async_add_req_and_stream_response()`.

### Completion and Cancellation

Output delivery and scheduler lifecycle are related but separate:

- A terminal scheduler result always finalizes request state.
- A disconnected or cancelled consumer removes only its delivery queue.
- The scheduler may still finish and clean up the request after its queue has
  been removed.
- Engine shutdown sends an error output to all remaining streams.

This separation prevents cancelled consumers from leaving active request IDs in
the scheduler.

## Request-Batch Execution

Request-batch execution runs the complete diffusion pipeline for each scheduler
wave. Each `OmniDiffusionRequest` remains an independent logical request with
its own prompt, sampling parameters, seed, request ID, output, error, and abort
state.

With `max_num_seqs=1`, `execute_batch()` handles the serial request path. With a
larger value, a pipeline can opt into fused execution by declaring:

```python
supports_request_batch = True
```

Its `forward()` method must accept `DiffusionRequestBatch` and return one
`DiffusionOutput` per request. The runner validates the result count and maps
outputs back to their original request IDs with `BatchRunnerOutput`.

Current in-tree request-batch implementations include the Flux, LTX-2, SD3, and
Qwen-Image pipelines. Treat the pipeline capability flag in the source as
authoritative because support continues to expand.

### Request-Batch Data Flow

- `DiffusionSchedulerOutput` carries scheduled request IDs and payloads.
- `DiffusionRequestBatch` provides the pipeline-facing static batch.
- `BatchRunnerOutput` carries per-request results back to the engine.

Request-local setup, such as seed handling and output/error mapping, remains
per request. Cache refresh, homogeneous LoRA activation, and
`pipeline.forward(req_batch)` can be shared by the batch.

### Compatibility and Admission

`RequestBatchSamplingParamsKey` contains fields that affect the tensor contract,
including shape, guidance, output count, and LoRA identity. Only compatible
requests can share a fused forward call. The key also holds the request's
`attention_schedule` resolved against the service default, because the runner
binds one schedule per batch, plus whether the request sent it. An omitted
schedule does not share a key with the same ranges sent explicitly, because an
explicit schedule is checked against the step count while an inherited default
is not. `[]` never shares a batch with an omitted schedule, and different
ranges never share. The key also holds the request's `attention_sigma_schedule`
resolved against the service default, because the runner binds one set of
sigma windows per batch. Sigma windows have no source bit: nothing checks
explicit windows differently from inherited ones, so an inherited default and
the same windows sent explicitly share a key, while different windows never do.

Admission is FIFO and conservative. An incompatible request at the front of the
waiting queue can prevent later compatible requests from joining the current
wave.

`request_batch_max_wait_ms` optionally delays the first schedule operation of a
new wave so bursty arrivals can accumulate. It applies only when:

- the pipeline supports request batching;
- step execution is disabled;
- no requests are currently running; and
- the configured wait is greater than zero.

The wait ends when the queue reaches capacity, stabilizes briefly, reaches its
deadline, or the engine stops.

## Step-Batch Execution

Step execution exposes denoising progress to the scheduler. The standard
step protocol separates four operations.

| Operation | Responsibility |
| --- | --- |
| `prepare_encode(state)` | Validate input, encode prompts, initialize latents and timesteps, and create request-local scheduler state |
| `denoise_step(input_batch, *, states=...)` | Run one denoise forward for the scheduler-provided request states |
| `step_scheduler(state, noise_pred)` | Update latents and advance request progress |
| `post_decode(state)` | Decode and postprocess a completed request or output boundary |

A `SupportsSamplingStep` pipeline sets `denoise_step_updates_state=True` and
combines denoising and the scheduler update in `denoise_step()`. It returns
one entry per request ID with an exception or `None`. The runner skips
`step_scheduler()` for these pipelines. MAGI-2 uses this contract to
advance video and audio together on separate time schedules.

Persistent request state lives in `StepRequestState`. Pipeline-specific fields
that do not belong in the shared contract should be stored in `state.extra`.
Queueing and lifecycle metadata remain in the scheduler's request state.

Current native pipelines that explicitly enable step execution include
Qwen-Image, BAGEL, HunyuanImage3, Helios, and MAGI-2. Step execution alone does not
imply continuous-batching support: Qwen-Image accepts batched step states.
BAGEL accepts batched step states for image generation with its default,
think-mode, and single-stage deploy configs. Only the diffusion stage uses the
step protocol in two-stage deployments; explicit single-stage text output
retains complete-request execution. BAGEL requires at least two inference steps
because it schedules `num_inference_steps - 1` denoising updates, and its step
path does not currently support sequence parallelism or a diffusion cache
backend. When a finished stepwise request is followed by an explicit text
fallback wave, the runner retires its step state and paged diffusion-KV rows
before the full forward dispatch.
HunyuanImage3 accepts batched step states only when its resolved self-attention
backend is `TORCH_SDPA`; otherwise it rejects groups larger than one request.
Configure `DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA` or
`diffusion_attention_config.default.backend=TORCH_SDPA` when
`max_num_seqs>1`. See the
[HunyuanImage-3.0 recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Tencent/HunyuanImage-3.0-Instruct.md)
for its validated configuration. Helios and MAGI-2 each require
`max_num_seqs=1` in step mode.

MAGI-2 opts into `supports_step_cache_dit`. The runner refreshes the
transformer cache at admission and preserves it over subsequent ticks of the
same request. The pipeline discards residuals when the request retires,
including after an abort. This relies on exactly one active request.

### Cancellation during a step

The scheduler handles queued requests and aborts between steps. A pipeline
can also set both `supports_request_cancellation` and
`supports_step_cancellation` to check for aborts inside a running tick.
The engine owns the signal from admission to finalization. Each worker keeps
the signal name in `StepRequestState` and attaches a reader for each tick,
including initial encoding and the possible final decode. Ranks must call `check_request_cancellation()` in
the same order. An in-flight wave stops only after all ranks agree that every
request in that wave was cancelled. The runner retires the cached batch and
request state on that tick, even if no subsequent tick runs.

MAGI-2 commits the video and audio updates together. Its first tick
prepares both schedules, the packed layout and reference tensors. The step
state owns those objects and the lifetime of any resident DLO layers.
Before distributed decode, every rank agrees on staging success. The
worker checks cancellation again between the two codecs and before
handing the result to the caller. Cleanup releases the resident layers
and cached tensors on success, cancellation or failure.

### Continuous Batching

When `max_num_seqs>1`, `StepScheduler` can keep multiple compatible requests
active. The runner gathers their state into `InputBatch`, performs one batched
denoise forward, then applies scheduler updates per request:

1. Receive transferred KV payloads, then run `prepare_encode()` for newly
   admitted requests.
2. Build or refresh `InputBatch`.
3. Run one batched `denoise_step(input_batch, states=states)`.
4. Slice noise predictions back to each request.
5. Run each request's `step_scheduler()`.
6. Run `post_decode()` at a chunk boundary or request completion.
7. Scatter updated latents back into persistent request state.

`StepBatchSamplingParamsKey` protects the batched tensor contract. Requests can
have different total step counts and current step indices, but shape-sensitive,
CFG-sensitive, LoRA, `attention_schedule` (with its source), and
`attention_sigma_schedule` fields must be compatible, resolved as in the
request-batch key. FIFO head-of-line blocking also applies here.

When asynchronous Step-PP is enabled (`step_execution=True`,
`pipeline_parallel_size>1`, and `supports_step_pipeline_parallel=True` under
`MultiprocDiffusionExecutor`), `StepScheduler` internally tracks in-flight
requests, scopes compatibility checks to each candidate batch rather than all
resident requests, and scales resident capacity to
`max_num_seqs * max_concurrent_batches` (`max_concurrent_batches` defaults to
`pipeline_parallel_size`). This allows batches with different resolutions or
sampling parameters to execute concurrently in separate pipeline stages while
retiring strictly at the FIFO head. See
[Diffusion Runtime](../module/diffusion/diffusion_runtime.md#step-pp-completion)
and [Pipeline Parallel](pipeline_parallel.md) for the two-phase `pp0_done` /
`step_done` contract and send/decode drains.

Chunk-capable pipelines may emit intermediate results. Final-only step
pipelines emit when the request finishes even if `streaming_output=True`.

### MixFusion (Mixed-Resolution Step Batching)

`StepBatchSamplingParamsKey` includes height/width/resolution, so plain step
batching never co-schedules mixed resolutions. MixFusion relaxes those three
fields out of the key so different resolutions can share one step batch, at the
cost of a pipeline contract the scheduler must not assume generically:

- A pipeline opts in with `supports_mixfusion: ClassVar[bool] = True`
  (read via `getattr`, not part of the runtime protocol check). Currently
  only `QwenImagePipeline` sets it.
- The engine resolves the capability through the registry at startup and
  `mixfusion.setup.validate_mixfusion_config` rejects server-level
  `enable_mixfusion` on pipelines without it, or together with
  `diffusion_kv_mode=paged_scheduler` (request-level only). Because
  resolution only leaves the step-batch key under the `StepScheduler`,
  server-level `enable_mixfusion` also enables step execution automatically
  (same coupling as `streaming_output`).
- The scheduler resolves the capability in `initialize()` and only then
  applies the shape relaxation through `mixfusion.request.relax_step_batch_key`.
  MixFusion policy and packing live under `vllm_omni/diffusion/mixfusion/`.
  On an unsupported pipeline, a request-level
  `extra_args={"enable_mixfusion": True}` degrades to a no-op: resolution
  stays in the key and per-prompt `additional_information` requests keep
  their key.

After model loading, offload and cache setup, the engine collects the actual
MixFusion capability from every worker rank. The root of `_mixfusion_plan`
declares the request layout and its configuration sources. The framework
resolves those sources on the loaded pipeline and sends the
serializable values to the engine. Its common host preparation resolves
image counts, image token lengths and request-specific constraints before admission,
without text encoding, device tensors or per-model preparation callbacks.

Only requests with prepared `MixFusionRequestInfo` relax the resolution key.
Dense and packed requests have distinct keys. Static unsupported combinations
(no packing plan, SP, CFG parallel or conflicting hooks) retain dense
scheduling. Requests unsupported by the model's host preparation, or unable
to meet the chunk policy even alone, also keep dense scheduling. Existing
per-prompt input isolation remains in effect.

`StepScheduler` passes the entire running batch plus each candidate to the
common `fits_chunk_budget` predicate. Its GCD cost estimate must meet the
strictest `mixfusion_min_chunk_tokens` and total chunks, including multiple
images, must fit the strictest `mixfusion_max_chunks`. A candidate that fails
stays waiting under the normal FIFO policy. The scheduler publishes selected
requests and a `use_mixfusion` execution flag in `DiffusionSchedulerOutput`.
It does not publish a chunk size, tensor shape map or packing plan.

The runner builds tensor latents for dense output and list latents for an
approved MixFusion output. Request flags no longer choose the worker layout.
The runner retains each new request's admission metadata in `StepRequestState`.
`MixFusionDriver` validates actual image/token counts and runtime compatibility,
arms an empty `MixFusionStep`, and calls the ordinary `pipeline.denoise_step`.
It does not admit, split, regroup or silently fall back. The root adapter
computes the GCD from actual prepared latents and builds `PackedExecutionPlan`.
Request arrivals, departures, reordering and text-length changes invalidate
the layout cache. Failed preparation may remove a request before packing;
the remaining requests use their own GCD immediately. Removing requests cannot
worsen the admitted chunk budget: the GCD can only increase and chunk count
can only decrease. Unexpected token-count or capability changes fail before
model execution instead of bypassing the scheduler's budget.

Attention backend capability does **not** restrict heterogeneous scheduling.
The packed layout can execute through any of the existing attention routes:

- Native multi-document varlen uses `cu_seqlens` to isolate requests.
- A mask-capable dense backend groups documents by image length. Text is
  padded and masked within each group. When all image lengths match, it
  reshapes the chunk stream directly into batch rows and concatenates streams
  without per-document gather/scatter. The key mask is built on first use of
  this route and cached with the layout. Padded request-stream Q/K/V is zeroed
  before attention, and padded outputs remain zero. Per-request RoPE and
  conditioning still run through the packed model boundaries.
  Outputs from every stream are contiguous before model projections, including
  request streams whose equal lengths need no mask. This preserves the grouped
  route's layout across both CFG branches.
- Other dense paths group exact joint text-plus-image lengths without masks.
  Effective KV quantization policy is included in the varlen capability check.

These routes are selected by backend capability, not accelerator vendor.
CUDA backends with mask support but no native multi-document varlen support
also use the dense route. CUDA FlashAttention stays on the native varlen
route when that capability is available.

Capability probes use the layer's effective backend and spec, including a
scheduled candidate when one is active. The runner binds the batch's attention
schedule around both driver and ordinary denoise execution. Schedule identity
and explicit versus inherited selection remain part of the batch key.
This does not extend the attention-schedule pipeline support list.

These buckets exist only inside attention. The remaining transformer
computations retain the chunk-stacked layout; this is not a per-group denoise
fallback. Sequential true-CFG remains supported. Unsupported packed input
channels such as `attention_kwargs` must be accounted for before admission;
unexpected changes after scheduling are execution-contract errors.

#### Driver / plan layering

MixFusion is a framework feature: like `_sp_plan`, a model declares *where*
the packed layout starts, is produced and is expanded, and the framework
implements *how*.

| Layer | Location | Owns |
| --- | --- | --- |
| Scheduler policy | `mixfusion/scheduling.py`, `StepScheduler` | Compatibility and whole-batch chunk-budget admission |
| Driver | `mixfusion/driver.py` (`MixFusionDriver`) | Execution validation and arming/restoring `MixFusionStep` |
| Hooks + plan types | `hooks/mixfusion.py`, `mixfusion/plan.py` | Applying `_mixfusion_plan` at module boundaries |
| Chunked packing | `mixfusion/chunked.py` (`ChunkedJointAdapter`), `mixfusion/execution_plan.py` | Actual-input GCD and `PackedExecutionPlan`, per-request RoPE through the model's own boundary module, chunk split/reassembly |
| Joint attention | `Attention.forward` (plan-key dispatch), `mixfusion/packed_attention.py` | Per-request text + image reassembly, one packed varlen forward (or the dense fallbacks), scatter back per stream |
| Startup wiring | `mixfusion/setup.py`, `mixfusion/request.py` | Config validation, mounting, request opt-in and batch-key relaxation |

A model opts in with a declaration and two small hooks into existing code:

```python
_mixfusion_plan = {
    # Per-request latent list in, one prediction per request out.
    "": MixFusionRoot(
        request=MixFusionImageRequest(default_true_cfg_scale=4.0),
        disabled_if=("zero_cond_t",),
        required_inputs=("img_shapes", "txt_seq_lens"),
        unsupported_inputs=("image_latents",),
    ),
    # The _sp_plan split_output boundary: the framework runs it once per
    # request and chunk-stacks hidden_states / vid_freqs, stacking txt_freqs.
    "image_rope_prepare": MixFusionChunkOutputs(
        per_request_args=("hidden_states", "img_shapes"),
        outputs=(ChunkedOutput(seq_dim=1), ChunkedOutput(seq_dim=0), PerRequestOutput()),
    ),
    "transformer_blocks.*.img_mod": MixFusionExpandRows(),
    "norm_out": MixFusionExpandArg(arg_name="conditioning_embedding"),
}

```

- `MixFusionRoot` names the per-request latent argument, the request-level
  text stream and its padding mask, and the output attribute (diffusers
  defaults). `ChunkedJointAdapter` builds the plan from them, reusing it per
  CFG branch while the layout key (ordered latent shapes, text width, real text
  lengths) is unchanged.
- `MixFusionImageRequest` describes a plain text-to-image grid. VAE scale and
  default sample size refer to pipeline attributes. Dotted attribute paths or
  integer constants are accepted. Channel count is not a scheduling input.
  Latent patch size and the default true-CFG scale are declared explicitly
  when they differ from the defaults. Common code computes request geometry
  and CFG compatibility. This is not an inference rule for arbitrary video,
  editing or reference-image layouts; those need a matching layout declaration.
- `disabled_if` names transformer flags that disable packed admission.
  `required_inputs` and `unsupported_inputs` name `InputBatch` fields checked
  by the framework adapter, with no model-specific validation method.
- `MixFusionChunkOutputs` reuses the model's own projection/RoPE module: each
  request's call sees its own geometry, so positional tables match
  individual execution by construction. A model that already has an
  `_sp_plan` `split_output` boundary declares the same module here.
- Under an armed step, joint attention passes the image Q/K/V positionally
  and the text stream in `extra[MIXFUSION_STREAMS_KEY]`, with the step's plan
  in `extra[MIXFUSION_PLAN_KEY]`; RoPE application must accept per-row tables
  (the chunk-stacked layout has one table row per chunk).
- The pipeline declares `supports_mixfusion: ClassVar[bool] = True` and its
  keyword builder accepts a per-request latent list. Request preparation is
  owned by `mixfusion/request.py`; models do not add a request module or
  implement configuration/preparation callbacks.

The hooks stay inert unless the driver arms a `MixFusionStep`; without one
the model runs its ordinary dense forward. When combined with pipeline
parallelism (`pipeline_parallel_size>1`), hook resolution skips
`PPMissingLayer` blocks, non-final stages skip output un-chunking, and
`MixFusionDriver` scopes failure-flag all-reduce to the in-stage TP group. They
are mounted only when server-level `enable_mixfusion` is set, or step execution
is on for a pipeline that supports MixFusion, because request execution never
admits MixFusion. Model-specific eligibility is
resolved before admission. Runtime validation rejects unexpected editing or
reference inputs and missing `img_shapes` / `txt_seq_lens` on a scheduled
Qwen-Image packed batch. The fused joint QK-norm-RoPE
table is skipped for per-row RoPE tables, because text (per-request) and
image rows (per-chunk) cannot share one table.
The SDPA eager reference path retains its FP32 complex RoPE arithmetic with
per-row tables, then enters the same packed attention boundary before any
joint text/image concatenation.

Attention is the one layout-aware boundary and the framework owns it: the
packed layout has image-batch = num-chunks versus text-batch = num-requests,
so `Attention.forward` reassembles the per-request logical domain when its
metadata carries `MIXFUSION_PLAN_KEY`. The packed path and its dense fallbacks
call `forward` again with fresh metadata that has no plan key. A nested
plan-keyed call while a packed call is running raises instead of recursing.

A layout the declarative plan cannot express (a different stream structure,
e.g. single-stream blocks that concatenate text and image, or an LLM-style
unified sequence with prefix KV) sets an explicit `mixfusion_adapter`
implementing the `MixFusionAdapter` protocol; `MixFusionReplaceOutput` hands
its root-computed values to declared boundaries. That is a per-layout-family
framework extension, not a per-model requirement.

## Model Author Guidelines

When converting a request-level pipeline:

- Reuse the same helpers as `forward()` to avoid behavior drift.
- Copy request-scoped scheduler state into `state.scheduler`.
- Run model forward work in `denoise_step()`.
- Update the latents and advance `state.step_index` exactly once in
  `step_scheduler()` or in the combined `SupportsSamplingStep` call.
- Keep final decoding equivalent to the tail of `forward()`.
- Store masks, condition latents, and other request-local tensors in the
  request state rather than on the shared pipeline.

Before setting `supports_step_execution = True`, validate output parity for the
same seed and sampling parameters, scheduler isolation across concurrent
requests, abort cleanup, progress reporting, and all supported CFG paths.

Before setting `supports_request_batch = True`, validate the batch input
contract, one-output-per-request result shape, request identity and error
mapping, seeded concurrency, LoRA compatibility, and tensor IPC.

## Limitations

- Request batching requires an explicit pipeline capability when
  `max_num_seqs>1`.
- Step execution requires the standard stateful pipeline contract or
  `SupportsSamplingStep`.
- Both batching paths currently require homogeneous compatibility keys.
- FIFO scheduling can reduce batching opportunities.
- `request_batch_max_wait_ms` trades first-request latency for burst
  coalescing.
- Step execution supports Cache-DiT only for pipelines that explicitly
  opt into it with a single active request.
- KV transfer is supported for newly admitted step requests; some other
  request-mode extras remain unsupported.
- Step continuous batching remains experimental; use `max_num_seqs=1` for the
  conservative step path.
- MixFusion shape relaxation requires the pipeline `supports_mixfusion`
  capability (Qwen-Image only); edit/zero_cond_t requests, SP>1, CFG
  parallel and conflicting forward hooks retain ordinary dense admission.

## Related Implementation

- Engine: [`vllm_omni/diffusion/diffusion_engine.py`](gh-file:vllm_omni/diffusion/diffusion_engine.py)
- Model contract: [`vllm_omni/diffusion/models/interface.py`](gh-file:vllm_omni/diffusion/models/interface.py)
- Scheduler interface: [`vllm_omni/diffusion/sched/interface.py`](gh-file:vllm_omni/diffusion/sched/interface.py)
- Request scheduler: [`vllm_omni/diffusion/sched/request_scheduler.py`](gh-file:vllm_omni/diffusion/sched/request_scheduler.py)
- Step scheduler: [`vllm_omni/diffusion/sched/step_scheduler.py`](gh-file:vllm_omni/diffusion/sched/step_scheduler.py)
- Runner: [`vllm_omni/diffusion/worker/diffusion_model_runner.py`](gh-file:vllm_omni/diffusion/worker/diffusion_model_runner.py)
- Request batch: [`vllm_omni/diffusion/worker/request_batch.py`](gh-file:vllm_omni/diffusion/worker/request_batch.py)
- Step input batch: [`vllm_omni/diffusion/worker/input_batch.py`](gh-file:vllm_omni/diffusion/worker/input_batch.py)
