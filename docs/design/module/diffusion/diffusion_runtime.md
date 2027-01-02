---
title: Diffusion Runtime
kind: module
status: draft
owners:
  - "@Isotr0py"
  - "@princepride"
  - "@SamitHuang"
  - "@fhfuih"
primary_code_paths:
  - vllm_omni/diffusion/diffusion_engine.py
  - vllm_omni/diffusion/request.py
  - vllm_omni/diffusion/data.py
  - vllm_omni/diffusion/sched/**
  - vllm_omni/diffusion/executor/**
  - vllm_omni/diffusion/worker/**
related_code_paths:
  - vllm_omni/diffusion/stage_diffusion_client.py
  - vllm_omni/diffusion/stage_diffusion_proc.py
  - vllm_omni/diffusion/inline_stage_diffusion_client.py
  - vllm_omni/diffusion/ipc.py
  - vllm_omni/diffusion/hooks/**
  - vllm_omni/diffusion/postprocess/**
depends_on:
  - ../engine_orchestration.md
  - ../stage_runtime.md
  - ../input_output_modality_contracts.md
  - diffusion_model_integration.md
validation_paths:
  - tests/diffusion/hooks/test_hook_registry.py
  - tests/diffusion/hooks/test_hook_exceptions.py
  - tests/diffusion/weight_management/offload/test_module_runtime.py
  - tests/diffusion/weight_management/offload/test_runner_scope.py
  - tests/diffusion/test_diffusion_engine.py
  - tests/diffusion/test_diffusion_engine_cleanup.py
  - tests/diffusion/test_diffusion_engine_dummy_run.py
  - tests/diffusion/test_diffusion_engine_rpc_routing.py
  - tests/diffusion/test_diffusion_scheduler.py
  - tests/diffusion/test_diffusion_model_runner.py
  - tests/diffusion/test_diffusion_worker.py
  - tests/diffusion/test_multiproc_engine_concurrency.py
  - tests/diffusion/test_uniproc_executor.py
  - tests/diffusion/test_ray_executor.py
  - tests/diffusion/test_result_pump.py
  - tests/diffusion/test_async_output_worker.py
  - tests/diffusion/test_diffusion_ipc.py
  - tests/diffusion/test_diffusion_streaming_output.py
  - tests/diffusion/test_stage_diffusion_proc.py
  - tests/diffusion/test_inline_stage_diffusion_client.py
upstream_refs:
  - diffusers.DiffusionPipeline
last_reviewed: 2026-09-02
last_verified_commit: e51fe6ec1b9a9a0e14bb1fdb296d61b6593b93c6
---

# Diffusion runtime

The diffusion runtime owns request admission, scheduling, execution, progress,
output, cancellation, and cleanup inside a diffusion stage.

It is easiest to think of the runtime as a small control loop:

1. the **scheduler** chooses ready requests;
2. the **executor** sends that choice to the worker layer;
3. each **worker** manages its device and delegates model work to a **runner**;
4. the runner calls the model pipeline and returns per-request results; and
5. the engine feeds those results back to the scheduler and output streams.

!!! note

    This page describes the runtime plumbing. Model loading and pipeline
    contracts belong to [Diffusion model integration](diffusion_model_integration.md).
    Batch compatibility and step-state details belong to
    [Diffusion continuous batching](continuous_batching.md).

## Goals and non-goals

The runtime aims to keep request policy separate from device execution. It
also keeps request identity stable from admission through the final output,
including cancellation and failures.

This module does **not** choose the next Omni stage, place stage replicas, or
define a model's denoising algorithm:

- cross-stage routing belongs to [Engine orchestration](../engine_orchestration.md);
- process placement and replica lifecycle belong to
  [Stage runtime](../stage_runtime.md); and
- model-specific work belongs to
  [Diffusion model integration](diffusion_model_integration.md).

## Runtime at a glance

`HookRegistry` composes model/cache hooks in sorted pre-forward order and
reverse post-forward order. If a pre hook or forward fails, or a later post
hook raises, it calls `on_forward_error` for successful pre hooks whose post
has not started. Post hooks own cleanup once they start. Ordinary exceptional
cleanup failures are logged while the original model error is preserved;
cancellation takes precedence after pending exits are attempted.

The unified module Offloader uses this exit path to balance nested Unit depth
without taking over an existing cache `new_forward`. Its runtime owns the
execution thread and serializes use, sleep and teardown. The detailed weight
ownership contract is in [Weight management](weight_management.md).

Request and stepwise runner execution enter the committed unified runtime's
execution and gradient contexts before request preparation, cache refresh and
pipeline calls. Profiling uses these same request/stepwise methods. Legacy
execution retains its HSDP/distributed-offload gradient-mode selection. C17
registers both coexistence sites without expanding frozen allowlists.

The stage owns `DiffusionEngine` and a `DiffusionExecutor` backend. The inline
stage client keeps that stack in the caller process; a process-backed stage
runs it inside `StageDiffusionProc`.

The executor then chooses how the worker runs:

- **`uni`** (default when `num_gpus == 1`): `UniProcDiffusionExecutor` builds
  one in-process worker. There is no worker subprocess and no shared-memory
  RPC.
- **`mp`** (default when `num_gpus > 1`, or when set explicitly):
  `MultiprocDiffusionExecutor` starts one `WorkerProc` per device.
- **`ray`** (explicit): `RayDiffusionExecutor` starts one GPU actor per worker
  across one or more Ray nodes.

In all backends, each worker owns its device, distributed state,
`DiffusionWorker`, `DiffusionModelRunner`, and pipeline instance.

```mermaid
flowchart TB
    client["Stage client"]

    subgraph stage["Diffusion stage process"]
        stageProc["StageDiffusionProc<br/>stage transport and lifecycle"]
        engine["DiffusionEngine<br/>admission and control loop"]
        scheduler["RequestScheduler or StepScheduler<br/>request state and policy"]
        executor["DiffusionExecutor<br/>uni, mp, or ray backend"]
        streams["Per-request output streams"]

        stageProc --> engine
        engine --> scheduler
        scheduler -->|"DiffusionSchedulerOutput"| engine
        engine --> executor
        engine --> streams
    end

    subgraph workers["Worker layer"]
        workerProc["WorkerProc<br/>mp IPC loop only"]
        worker["DiffusionWorker<br/>device and distributed setup"]
        runner["DiffusionModelRunner<br/>model state and execution"]
        pipeline["Diffusion pipeline<br/>model-specific computation"]

        workerProc --> worker
        worker --> runner --> pipeline
    end

    client -->|"process-backed: ZMQ"| stageProc
    client -.->|"inline: direct call"| engine
    executor -->|"mp: broadcast / result queues"| workerProc
    executor -.->|"uni: in-process call"| worker
    executor -->|"ray: actor RPC"| rayActor["RayDiffusionWorkerWrapper"]
    rayActor --> worker
    streams -->|"process-backed"| stageProc
    stageProc -->|"ZMQ results"| client
    streams -.->|"inline"| client
```

!!! info "Stage process vs worker process"

    A deployed stage may already run in a `StageDiffusionProc` child process.
    That is separate from the optional `mp` worker processes. With `uni`, the
    worker lives in the same process as the engine.

## Component responsibilities

| Component | Owns | Does not own |
| --- | --- | --- |
| `DiffusionEngine` | Admission, the busy loop, scheduler/executor coordination, RPC ordering, output streams, warmup, abort routing | Batch policy details, device setup, model computation |
| `BaseScheduler` | Request states, waiting/running sets, capacity, compatibility, terminal transitions | IPC, worker calls, output formatting |
| `RequestScheduler` | Complete-request waves and optional admission delay for request-level batching | Denoising-step progress |
| `StepScheduler` | Per-request denoising progress and step-wise completion | Pipeline tensors and model state |
| `DiffusionExecutor` | Execution backend contract, worker RPC, health, shutdown | Admission and request-state transitions |
| `UniProcDiffusionExecutor` | Single in-process worker for `num_gpus == 1`; no IPC or async output pump | Multi-GPU execution |
| `MultiprocDiffusionExecutor` | Worker processes, shared-memory message queues, result dispatch, worker monitoring | In-process single-GPU path |
| `RayDiffusionExecutor` | GPU actors, placement groups, remote RPC, actor monitoring | Local worker subprocesses and shared-memory IPC |
| `WorkerProc` | One `mp` worker process's IPC loop and reply rules | Scheduling policy; unused by `uni` |
| `DiffusionWorker` | Device/distributed setup, LoRA activation, profiling, sleep/wake, runner delegation | Request admission |
| `DiffusionModelRunner` | Pipeline loading, request-local model state, cache/compile setup, request or step execution | Queueing and cross-stage routing |

The boundary between policy and execution is
`DiffusionSchedulerOutput`. It contains newly admitted request payloads,
IDs for requests whose runner state is already cached, finished IDs,
optional KV-prefetch work, and per-request `diffusion_kv_metadata` on
`NewRequestData` envelopes when paged Diffusion KV is enabled. Executors and
workers consume this output; they do not decide what should run next.

`BaseScheduler.initialize()` sets `max_num_running_reqs` from
`od_config.max_num_seqs` (default 1). The engine may override that capacity
for distributed layerwise offload with AllGather DP concurrency.

## One scheduling tick

Async requests share one engine busy loop. Worker calls and control RPCs pass
through that loop, so they cannot race on the executor transport.

After each execution, the engine updates scheduler progress before draining
queued control RPCs. A queued interaction belongs to the scheduler request
instance present at submission. If that instance finishes, is removed, or is
replaced before delivery, the interaction expires without a worker call or a
scheduler wakeup. Its RPC completes without an error; this is not an
acknowledgment that the control was applied. Unknown request IDs are rejected
at submission. This preserves terminal output and worker cleanup when a
control arrives during the final step or cancellation, and prevents queued
controls from crossing request-ID reuse.

```mermaid
sequenceDiagram
    participant Caller
    participant Engine as DiffusionEngine
    participant Scheduler
    participant Executor
    participant Worker
    participant Runner

    Caller->>Engine: add request
    Engine->>Scheduler: add_request(request)
    Engine->>Scheduler: schedule()
    Scheduler-->>Engine: DiffusionSchedulerOutput
    Engine->>Executor: execute_batch() or execute_step()
    Executor->>Worker: run worker method
    Worker->>Runner: execute model or one step
    Runner-->>Worker: RunnerOutput(s)
    Worker-->>Executor: result
    Executor-->>Engine: BaseRunnerOutput
    Engine->>Scheduler: update_from_output(...)
    Scheduler-->>Engine: finished request IDs
    Engine-->>Caller: chunk or final output
```

The engine catches request execution errors and turns them into per-request
error outputs. A dead worker group is different: the executor marks itself
failed, health checks raise `EngineDeadError`, and the owning stage client
handles the stage-level failure.

An escaping unified AllGather execution error is terminal once that execution
has submitted a collective. The runtime preserves the original exception.
The multiprocessing dispatcher exits before output waits, status collectives,
or cache release. Its existing worker monitor terminates the replica. The Ray
actor closes local host resources and terminates itself. The inline executor
marks itself failed without probing the device and rethrows the original error.
A process with terminal collective failure rejects another engine. Unsafe device
owners remain alive until process exit, while runtime close still releases host
storage. [Weight management](weight_management.md#allgather-unit-runtime) defines
the assembly and quarantine rules.

## Execution modes

The engine resolves one mode at startup and binds the matching scheduler and
executor call.

| Mode | Scheduler | Executor call | Runner path |
| --- | --- | --- | --- |
| Request batch | `RequestScheduler` | `execute_batch()` | `execute_model()` for one request, or `execute_model_batch()` for a fused batch |
| Step batch | `StepScheduler` | `execute_step()` | `execute_stepwise()` |

**Request mode** runs a complete pipeline forward for each scheduled wave. A
single-request wave is the conservative path. A multi-request wave usually
uses fused `execute_model_batch()` and requires the pipeline to declare
request-batch support.

**Distributed layerwise offload with AllGather (DLO DP concurrency)** is a
separate dispatch path supported by `mp` and `ray`. It activates when
`data_parallel_size > 1`, `enable_distributed_layerwise_offload` is set, and
`dlo_use_allgather` is true. The engine then sets `dp_concurrent = True` and
raises `scheduler.max_num_running_reqs` to `dp_size`, overriding the
`max_num_seqs` value from `initialize()`. The scheduler still emits a
multi-request `DiffusionSchedulerOutput`; these executors route that
wave through `execute_request()` instead of fused `execute_model_batch()`.

Optional admission coalescing can fill a `dp_size` wave: when
`request_batch_max_wait_ms > 0`, `RequestScheduler` may wait briefly before
the first schedule of a wave (under `dp_concurrent`, the stable window is
`min(0.3s, wait/2)`). With the default `request_batch_max_wait_ms == 0`,
there is no wait. `hsdp_data_parallel` defaults it to 500 ms instead.

The engine processes aborts accepted during the admission wait before scheduling
that wave. A cancelled request that is still queued gets a terminal abort without
a `request_started` event or worker dispatch. Other compatible requests can still
run in the wave.

Before dispatch, both backends reject waves
whose requests differ in sampling-parameter compatibility or `extra_args`
(AllGather requires every DP rank to follow the same forward schedule). Each
worker rank then picks one envelope from the wave:
`req[dp_rank % len(req)]`, so every rank enters the same collective while
computing different requests.

**Step mode** keeps `StepRequestState` in the runner. New requests run
`prepare_encode()` once; every tick runs `denoise_step()` and
`step_scheduler()`; completed requests run `post_decode()`. The scheduler keeps
only lifecycle and progress metadata—it does not hold model tensors.

By default each runner call advances one denoise step. A runner subclass may
opt in to chunk-step grouping; the AR runner does. It then advances a lone
streaming request whose pipeline declares `supports_chunk_step_grouping`
through the penultimate step of its chunk in one call. Later steps reuse the
cached request without admission or connector work. The final step runs in
the next call, so the scheduler can process interactions before the chunk
boundary. A one-step chunk finishes in its first call. In multi-rank
execution, all world ranks agree over the CPU process group before
chunk-boundary decode, before post-decode boundary hooks, and before each
continuation step; if any rank fails, diverges, or exhausts the chunk step
budget, every rank stops before the next collective, retires the request state,
and returns a terminal error output.

A streaming pipeline may hold a request at a chunk boundary. After a clean,
nonterminal chunk the runner asks the pipeline's `ar_diffusion_step_wait` hook
whether the request waits; the scheduler then owns the deadline and the wake
reason. On the next call the runner passes that reason to
`ar_diffusion_resume_step` once, before batching and inside any session binding
of a runner subclass. A resume failure releases the scheduled requests through
the stepwise exception path.

**Step mode is also the path for streaming diffusion output**. Enabling
`streaming_output` turns on step execution if needed. Chunk-capable pipelines
can emit intermediate outputs through the same request stream; final-only step
pipelines still emit only the final result. If the pipeline does not implement
step execution, initialization fails.

!!! tip

    For user-facing flags and examples, see
    [Diffusion execution modes](../../../user_guide/diffusion/execution_modes.md).
    That guide explains how to select a mode; this page explains what happens
    after the choice is made.

## Request state and identity

The scheduler is the source of truth for an admitted request. Its normal state
flow is:

```mermaid
stateDiagram-v2
    [*] --> WAITING: add_request
    WAITING --> RUNNING: schedule
    WAITING --> FINISHED_ABORTED: abort
    RUNNING --> FINISHED_ABORTED: abort
    RUNNING --> FINISHED_COMPLETED: successful output
    RUNNING --> FINISHED_ERROR: failed or missing output
    FINISHED_COMPLETED --> [*]: deliver and remove state
    FINISHED_ABORTED --> [*]: deliver and remove state
    FINISHED_ERROR --> [*]: deliver and remove state
```

`PREEMPTED` and `BaseScheduler.preempt_request()` exist on the scheduler API,
but the engine loop does not call them today—only scheduler unit tests do.

`request_id` ties together scheduler state, runner state, executor results, and
the output queue. Batch positions are temporary and must never replace request
identity when results are mapped back.

Only compatible requests enter the same running wave. The scheduler compares a
mode-specific sampling-parameter key and stops at the first incompatible
waiting request. This is intentionally conservative and can cause
head-of-line blocking.

## Executor and IPC

`DiffusionExecutor` is the backend interface. Built-in backends are selected by
`distributed_executor_backend`:

| Backend | When chosen | Worker layout |
| --- | --- | --- |
| `uni` | Default for `num_gpus == 1`, or set explicitly | One in-process worker |
| `mp` | Default for `num_gpus > 1`, or set explicitly | One worker process per device |
| `ray` | Set explicitly | One GPU actor per worker across Ray nodes |

The external-launcher diffusion backend is not implemented. A custom
`DiffusionExecutor` subclass or import path is also accepted.

### Uniproc backend

`UniProcDiffusionExecutor` constructs `WorkerWrapperBase` in the engine process
and calls worker methods directly. It avoids a second model load, MessageQueue
rings, ZMQ IPC sockets, and `/dev/shm` tensor packing. RPC timeouts are
accepted for interface parity but are not enforced: a hung worker blocks the
calling thread. Sticky accelerator faults mark the executor dead through
failure callbacks; ordinary request errors stay per-request.

Before returning device-backed output, UNI records a producer-stream completion
event. The output stream waits on that event before handing the result to its
consumer thread and records tensor storage on the consumer stream. This applies
only to materialized outputs, including streamed chunks; denoising steps without
an output do not synchronize. CPU outputs need no device event. Platforms without
event support finish the producer before returning the output.

### Multiproc backend

`MultiprocDiffusionExecutor`:

1. creates a broadcast queue shared by all workers;
2. spawns one worker process per configured device;
3. waits until every worker reports ready;
4. sends generation and control calls as RPC messages;
5. applies rank-aware reply rules so only expected ranks respond; and
6. monitors worker process sentinels and fails the executor if a worker dies.

In request mode on this backend, each async output produces two correlated
messages keyed by `async_output_id`:

- `COMPUTE_DONE` — the forward finished and the device can start the next
  request.
- `OUTPUT_READY` — background D2H/SHM packing finished and the final output
  is ready.

The worker queues background packing work before it enqueues `COMPUTE_DONE`,
but either message may reach the executor first. The result pump and
`execute_batch()` must handle both orderings. Step mode keeps the synchronous
result path and does not start those pumps.

See [Async diffusion output](../../feature/async_diffusion_output.md) for the
multiproc request-mode timeline.

### Ray backend

`RayDiffusionExecutor` reuses initialized Ray or calls `ray.init()` (respecting
`RAY_ADDRESS`). It reuses the current placement group or reserves one GPU
bundle per worker with `PACK` placement. Ray owns GPU placement; PyTorch
owns distributed collectives through a shared TCP rendezvous. Global ranks
are grouped by host, while each actor uses local device 0.

Request batches, step execution, and DLO DP waves use actor RPCs with
rank-aware replies. Returned tensors move to CPU before Ray serialization.
Final request-mode outputs stay on the synchronous RPC path (no multiproc
`COMPUTE_DONE` / `OUTPUT_READY` pumps). When `streaming_output=True` keeps
Request execution, mid-forward `CHUNK_READY` uses a driver-owned
`ray.util.queue.Queue`: the reply rank binds the request chunk emitter, puts
CPU-copied chunks onto the queue, then a barrier sentinel; `collective_rpc`
waits until the pump has delivered every prior chunk before returning the
execute result to the Engine. Cooperative cancellation uses a `cancel`
concurrency group that updates per-worker local flags (not POSIX shared
memory), so multi-node abort does not depend on SHM names. Driver inference
settings and explicit stage `runtime.env` are forwarded, excluding worker
identity and device assignment. See
[Stage configuration](../../../configuration/stage_configs.md) for cluster
setup and environment details.

## Worker and runner boundary

On the `mp` path, `WorkerProc` receives messages and calls methods through
`WorkerWrapperBase`. On the `uni` path, the executor owns that wrapper
directly. Ray actors also construct `WorkerWrapperBase`. In all cases,
`DiffusionWorker` handles the parts tied to a device:
distributed initialization, model-runner construction, LoRA activation,
profiling, and memory sleep/wake. It delegates actual model work to
`DiffusionModelRunner`.

The runner owns long-lived model-side state:

- the loaded pipeline and compilation setup;
- cache and offload integration;
- random-generator setup;
- request batches for complete forwards; and
- `StepRequestState` plus `InputBatch` for step execution.

This split keeps infrastructure out of model pipelines. A pipeline receives a
request batch or step state and performs model work; it should not inspect
engine queues or change scheduler state.

### Local transformer binding trials

`TransformerForwardBinding` is an internal helper for a quiescent, eager
pipeline with one directly registered `transformer`. A single coordinator
owns the binding for the model runner's lifetime. It must exclude requests
and other writers and supply a trusted mapping from approved artifact digests
to already resolved Python functions. The helper checks membership, function
identity and signature. It does not read files, authenticate artifacts, run
candidate code during preflight or expose a loading endpoint.

An apply changes only the instance's `forward` lookup. Calling the module
normally still runs PyTorch hooks. A trial that raises does not undo itself:
undo the exact last plan to recover the previous binding, or explicitly
restore class lookup to return to startup. Both operations recheck the
currently reachable module and method. On drift, keep the worker isolated;
a successful write alone does not prove correct execution.

This scope excludes aliases, custom dispatch, compiled layouts, Omni hook
wrappers, cache and offload policies, and graph-backed dispatch. A retained
denoise step must go through its graph owner, not a second writer. No
serving behavior or default is changed.

## Lifecycle and cleanup

### Startup

`DiffusionEngine.make_engine()` resolves the engine class, constructs the
executor and scheduler, then normally runs a small dummy request to warm up the
model.

Models can skip the dummy request by setting the warmup frame count to zero.
If the dummy request or any optional warmup profile runs, the engine calls
`synchronize_device` on every worker after the last warmup and waits for all
workers before returning. This keeps deferred device work from carrying over
to the first real request. If all warmups are skipped, no synchronization RPC
is needed. If warmup or synchronization fails, the engine closes and propagates
the error.

### Verifying reuse of a warmed entry

Take `replay_snapshot(kwargs, variant=...)` before and after an isolated
request, then pass the two snapshots to `evaluate_graph_replay_window(before,
after)`. Snapshots are process-local and must not be serialized or compared
across processes.

When supported by the selected pipeline, `diffusion_graph_warmup_profiles` in
`additional_config` requests up to two text-to-image profiles after the dummy
run. The engine validates them before starting workers. Each profile goes
through the normal request path before readiness; the engine checks that every
worker retains a graph and fails startup if capture falls back to eager.
Profiles require graph mode and graph retention. Input
shapes and prompt tokenization determine graph keys, and later unprofiled
shapes can evict warmed graphs from the bounded cache.

### Cancellation

`abort()` places request IDs on an abort queue. The busy loop marks those
requests `FINISHED_ABORTED`; finalization removes scheduler state and emits an
aborted output when a consumer still exists, including when no requests remain
to schedule. After an in-flight execution call returns, the engine explicitly
retires cancelled step-mode state on the workers; cleanup does not depend on
a future scheduler wave. The runner also retires completed state and invalidates
any cached input batch containing a terminated request, so the batch cannot
retain that request's model-private tensors. Outputs keep their own tensor
references through transport and consumption.

On the multiproc request-mode async path, abort or consumer drop while output
is still materializing should release the associated async-output bookkeeping
so late results are not retained after the request ends
*(pending #6253/#6439/#6580)*. Today, an unconsumed `OUTPUT_READY` is cached
by design until `wait_output_ready()` or executor teardown. Dropping an
output-stream consumer removes that consumer's queue. It does not take
ownership of scheduler cleanup.

### Shutdown and worker failure

For shared-weight consumers, the worker closes and drops its LoRA manager
before detaching the runner and closing imported weights. The default manager
retains the pipeline even when no adapter is loaded. A cleanup failure poisons
the consumer session; it does not authorize the provider to release its weights.

`DiffusionEngine.close()` is idempotent. It stops the busy loop, wakes pending
streams with an error, closes scheduler state, and shuts down the executor.

- **`mp`**: the executor asks workers to stop, waits for them, then terminates
  workers that miss the grace period. NPU, Unified, and legacy distributed
  layerwise offload workers share a 60-second
  deadline across ranks for runtime finalization and release of host mappings.
  Other workers have 15 seconds. The orchestrator adds each extended stage's
  grace to its 30-second join timeout because clients close sequentially.
  Inline stages add 60 seconds. Subprocess stages add 80 seconds to cover
  worker escalation and process finalization. Shutdown marks unfinished RPC and
  async-output futures as failed, then clears them. Completed async outputs
  cached for later `wait_output_ready()` calls are dropped with the executor
  object.
- **`ray`**: the executor gives actors up to five seconds to shut down, then
  kills them and removes placement groups it owns. Actor death is monitored
  even while idle; actor errors and RPC timeouts fail the group and notify the
  stage. The stage client allows subprocess cleanup before signal fallback.
- **`uni`**: the executor shuts down the in-process worker, drops the final
  model reference, and empties the accelerator cache so a later engine can reuse
  the device. If shutdown fails, the executor rejects new requests and keeps
  the worker so a later shutdown can retry cleanup. It propagates the error
  to the caller. The inline stage client finishes thread-pool cleanup once,
  propagates an engine close error, and marks shutdown complete only after
  the engine reports `shutdown_complete`. If a worker outlives the join
  timeout, the next client shutdown retries engine cleanup even though
  the previous `close()` returned without raising.

!!! warning

    Do not continue using a worker group after a fatal collective timeout or
    unexpected worker exit. Distributed state may be incomplete. The
    `mp` and `ray` executors deliberately fail closed so the stage can restart.
    The uniproc executor fails closed when the accelerator context itself is
    poisoned.

## Extension boundaries

- Set `diffusion_model_runner_cls` to a runner's qualified import path to use
  it with the default engine. Shipped AR diffusion deploys explicitly select
  `ARDiffusionModelRunner`.
- When the runner is omitted, the selected engine's
  `default_diffusion_model_runner_cls` takes precedence over the platform
  default. This keeps existing `ARDiffusionEngine` deploys compatible.
- Tests and custom engine integrations may inject a `BaseScheduler` subclass.
  `SchedulerInterface` remains only as a deprecated compatibility name.
- `distributed_executor_backend` may be `"uni"`, `"mp"`, `"ray"`, a custom `DiffusionExecutor`
  subclass, or an import path. A backend must preserve scheduler output,
  request identity, health, and cleanup contracts. Use `"mp"` when you need
  local process isolation or multi-GPU, or `"ray"` for workers across nodes;
  `"uni"` is the single-GPU default.
- Worker extensions go through `WorkerWrapperBase`. They add worker methods;
  they do not become a second scheduler or request lifecycle.

These are advanced Python integration points, not stable end-user CLI
customization surfaces.

## Candidate invariants

### DIFF-RUNTIME-INV-001: One lifecycle owner

**Rule:** Every admitted request MUST have exactly one scheduler-owned lifecycle
until completion, cancellation, or failure.

### DIFF-RUNTIME-INV-002: Execution follows scheduler output

**Rule:** Executors and workers MUST execute scheduler decisions without
admitting, reordering, or forwarding requests independently. Distributed
layerwise offload with AllGather is an exception at dispatch time: the
scheduler may schedule a multi-request wave, but each DP rank executes one
envelope from that wave so every rank enters the same collective schedule.

### DIFF-RUNTIME-INV-003: Terminal cleanup is complete

**Rule:** Every terminal path MUST release request state, temporary tensors,
hooks, and runtime-owned resources. Async-output bookkeeping on abort or
consumer drop before consumption is also required *(pending #6253/#6439/#6580)*.

### DIFF-RUNTIME-INV-004: Optional features use runtime hooks

**Rule:** Cache, profiling, offload, and parallel features SHOULD integrate at
defined hooks instead of creating another request lifecycle.

### DIFF-RUNTIME-INV-005: Results keep request identity

**Rule:** Batched and asynchronous results MUST be mapped by stable request ID,
not by assumed completion order.

## Safe-change guide

Test the smallest affected slice, then cover its neighboring boundary:

| Change area | Minimum evidence |
| --- | --- |
| Admission or state transitions | `test_diffusion_scheduler.py`, including duplicate IDs, compatibility, abort, and missing output |
| Engine loop or output delivery | `test_diffusion_engine.py`, `test_diffusion_engine_cleanup.py`, `test_diffusion_engine_rpc_routing.py` |
| Executor or IPC | `test_multiproc_engine_concurrency.py`, `test_uniproc_executor.py`, `test_ray_executor.py`, `test_result_pump.py`, `test_diffusion_ipc.py`, `test_async_output_worker.py` |
| Worker or runner | `test_diffusion_worker.py`, `test_diffusion_model_runner.py` |
| Stage boundary | `test_stage_diffusion_proc.py`, `test_inline_stage_diffusion_client.py` |
| Warmup or streaming | `test_diffusion_engine_dummy_run.py`, `test_diffusion_streaming_output.py` |

Always exercise success, cancellation, per-request failure, fatal worker
failure, repeated shutdown, one request, and multiple compatible requests.
For step-mode changes, also test partial progress and cleanup of runner state.
`test_step_request_lifecycle.py` checks state and private-tensor weak references
at idle through the engine, executor, worker, and runner using two CPU regressions.

## Related documents

- [Diffusion module overview](index.md)
- [Diffusion model integration](diffusion_model_integration.md)
- [Diffusion continuous batching](continuous_batching.md)
- [Diffusion execution modes](../../../user_guide/diffusion/execution_modes.md)
- [Async diffusion output](../../feature/async_diffusion_output.md)
- [Engine orchestration](../engine_orchestration.md)
- [Stage runtime](../stage_runtime.md)

### NPU worker finalization

NPU runtime finalization can continue after the worker reports application
shutdown. The multiprocess executor allows a shared 60-second graceful join
window on NPU, retaining the 15-second window on other platforms and the
existing bounded terminate/kill escalation. Exit-code logging distinguishes
natural process exit from a completed application cleanup message.

The out-of-process NPU `mp` stage client waits up to 80 seconds for a sent
shutdown request: the worker grace plus both escalation windows and stage
finalization. It then falls back to the bounded signal-based shutdown. This
prevents the outer process manager from cutting short the worker deadline.
This grace is gated on the resolved executor's `uses_multiproc` capability,
including default and custom executors. Single-device default `uni` stages
retain the normal bounded signal-based shutdown without the 80-second wait.
