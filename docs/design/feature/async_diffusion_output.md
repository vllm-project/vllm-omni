# Async Diffusion Output

## Table of Contents

1. [Overview](#overview)
2. [Performance](#performance)
3. [Architecture](#architecture)
4. [Model Coverage](#model-coverage)
5. [Configuration](#configuration)
6. [Related Files](#related-files)

## Overview

The async diffusion output feature moves the D2H (Device→Host) copy and SHM packing from the Worker main thread to a background daemon thread, so the GPU default stream can immediately start the next request's forward pass. This eliminates the GPU bubble caused by synchronous D2H/packing.

**Core benefit**: the previous request's output D2H/packing overlaps with the next request's forward pass.

**Automatically enabled** when `step_execution=False` (default, request-mode). No extra configuration needed. When `step_execution=True` (step-mode), the original synchronous path is used — pump thread and Worker background thread are not started.

## Performance

### HunyuanImage-3.0 (TP4)

| Resolution | Async Off (QPS) | Async On (QPS) | Change |
| --- | --- | --- | --- |
| 1024×1024 | 0.4773 | 0.4802 | +0.60% |
| 768×768 | 0.8370 | 0.8533 | +1.95% |

**Analysis**: smaller resolution → larger QPS gain. D2H/packing is relatively fixed overhead; forward is variable (scales with resolution). Smaller images → shorter forward → D2H/packing occupies a larger fraction of total time → more benefit from overlapping it.

## Architecture

### Execution Timeline

```text
Before (synchronous D2H):
[forward req1] [D2H+SHM pack req1] [forward req2] [D2H+SHM pack req2]
                                 ^^^^^^^^^^^^^^^^ GPU bubble

After (async D2H):
[forward req1] [forward req2]
[D2H+SHM pack req1 (side stream)] [D2H+SHM pack req2 (side stream)]
                                 ^^^^^^^^^^^^^^^^ bubble eliminated
```

### Data Flow

```text
                    ┌─────────────────────────────────────────────────────┐
                    │                 Worker Process                      │
                    │                                                    │
  execute_model ──> │ WorkerBusyLoop ──> forward() ──> DiffusionOutput   │
                    │       │                              │ (GPU tensor)│
                    │       │                    ┌─────────┴──────────┐  │
                    │       │                    │  async output path │  │
                    │       │                    │                    │  │
                    │       │              compute_done ──> result_mq │  │
                    │       │                    │                    │  │
                    │       │                    ▼                    │  │
                    │       │            AsyncOutputThread            │  │
                    │       │         (side CUDA stream)             │  │
                    │       │         wait_event(gpu_event)          │  │
                    │       │         pack_diffusion_output_shm()    │  │
                    │       │         D2H + SHM write                │  │
                    │       │                    │                    │  │
                    │       │              output_ready ──> result_mq │  │
                    │       │                    │                    │  │
                    │       ▼                    ▼                    │  │
                    │  (dequeue next request)                        │  │
                    └─────────────────────────────────────────────────────┘
                                         │
                                         ▼
                    ┌─────────────────────────────────────────────────────┐
                    │              Executor (main process)               │
                    │                                                    │
                    │  ResultPumpThread (sole reader of result_mq)       │
                    │       │                                            │
                    │       ├── AsyncDiffusionOutput(COMPUTE_DONE)       │
                    │       │   → resolve _rpc_futures[rpc_id]           │
                    │       │   → RunnerOutput(async_output_id=...)      │
                    │       │                                            │
                    │       ├── AsyncDiffusionOutput(OUTPUT_READY)       │
                    │       │   → resolve _output_futures[async_output_id]│
                    │       │   → or batch split via _batch_split_map   │
                    │       │                                            │
                    │       └── Non-async message                        │
                    │           → _sync_result_buffer (for other RPCs)   │
                    │                                                    │
                    │  wait_output_ready(async_output_id) → Future       │
                    └─────────────────────────────────────────────────────┘
```

### Key Components

After emitting a scheduler wave's outputs, the engine drops its local
`runner_output` reference before executing the next wave. It does not clear
the shared result or its tensors. Output streams and the worker's asynchronous
packing queue retain ownership until their consumers finish. In particular,
an in-flight D2H copy may legitimately overlap the next generation and retain
the previous video; the engine must not force that storage to be released.

1. **AsyncDiffusionOutput** (`data.py`): Protocol envelope for `result_mq`. `kind` field routes messages:
   - `COMPUTE_DONE` — forward finished, GPU can start next request
   - `OUTPUT_READY` — D2H/SHM packing finished, final output available
   - `RPC_RESULT` — ordinary RPC return (including error propagation)

2. **Worker AsyncOutputThread** (`diffusion_worker.py`): Background daemon thread that:
   - Waits for `gpu_event` (cross-stream sync ensuring forward wrote the tensor)
   - Runs `pack_diffusion_output_shm()` on a side CUDA stream
   - Enqueues `OUTPUT_READY` to `result_mq` when packing completes

3. **ResultPumpThread** (`multiproc_executor.py`): One thread per worker result queue (`DiffusionResultPump-{rank}`), each the sole reader of its queue in request-mode. Dispatches messages:
   - `COMPUTE_DONE` / `RPC_RESULT` → resolves `_rpc_futures[rpc_id]`
   - `OUTPUT_READY` → resolves `_output_futures[async_output_id]` (with batch split via `_batch_split_map`)
   - `CHUNK_READY` → caches the chunk for `wait_output_ready()` and notifies the chunk handler
   - Non-async messages → `_sync_result_buffer` for other RPCs

   Because each pump is its queue's only reader, dispatch is fault contained: each message is routed inside a `try`, so a failure costs that message rather than every later result from that rank. A message that cannot be routed (an `OUTPUT_READY` without an `async_output_id`, or an `RPC_RESULT` / `COMPUTE_DONE` without an `rpc_id`) is logged and dropped instead of disappearing silently; an unroutable `OUTPUT_READY` is still unpacked so its shared-memory segments are unlinked. Batch splitting resolves each request separately, so one corrupt per-request result does not leave its siblings hanging until their own timeout. If a pump thread dies anyway, `check_health()` reports it as `EngineDeadError`, the same as a dead worker process; pumps stopped by `shutdown()` are not reported.

4. **collective_rpc() two-path dispatch** (`multiproc_executor.py`):
   - **Path 1**: `execute_model` / `execute_model_batch` → generates `rpc_id`, registers Future, waits for pump to deliver `compute_done`
   - **Path 2**: All other RPCs → `_sync_result_buffer` (pump-fed) or `_result_mq` (step-mode, no pump)

5. **record_device_event** (`platforms/`): Cross-platform GPU event recording for side-stream synchronization. Implemented for CUDA, NPU, ROCm, XPU, MUSA; base class returns `None` (safe no-op).

6. **IPC side-stream D2H** (`ipc.py`): `pack_diffusion_output_shm()` and helpers accept `d2h_stream` parameter; use `pin_memory` + `copy_(non_blocking=True)` on the side stream instead of synchronous `.cpu()`.

### Batch Split

When `execute_model_batch` returns a `COMPUTE_DONE` with a single `async_output_id` for the entire batch, the executor splits it into per-request `async_output_id`s (format `{batch_id}/{request_id}`) via `_batch_split_map`. When `OUTPUT_READY` arrives, the pump extracts per-request results from the batch output and resolves each request's output future independently. If `OUTPUT_READY` arrives before `execute_batch` registers the split map, `execute_batch` directly adopts the early output.

### Reliability, Lifecycle & Timeout Behavior

1. **Drain Before Memory Release (`drain_async_outputs` / `_ASYNC_OUTPUT_DRAIN_TIMEOUT_S`)**:
   When workers transition into sleep states (`handle_sleep_task`) or invoke memory-releasing methods, `WorkerProc.drain_async_outputs()` blocks up to `_ASYNC_OUTPUT_DRAIN_TIMEOUT_S` (10.0s) until all in-flight background D2H/SHM packing tasks finish. This acts as a synchronization barrier preventing worker sleep cycles from releasing device tensors while the side CUDA stream is still actively reading them. Draining typically completes within 10–50 ms under normal operation.

2. **Timeout Diagnostics (`_async_output_timeout()`)**:
   The engine waits for `wait_output_ready()` with a timeout of `_async_output_timeout()` — 600.0s by default, overridable per run with the `VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT` environment variable (a non-numeric or non-positive value is ignored with a warning and the default applies, since this resolves on the request path). If a timeout occurs, the executor logs detailed diagnostic bookkeeping (pending futures, cached outputs, and batch split maps) to identify whether the stall occurred in the worker, pump, or waiter. The packing itself takes milliseconds, but the wait is queued behind the step's GPU work, so its wall-clock duration tracks step time; the bound is generous because a hung engine is surfaced by the worker monitor and `check_health()`, not by this timeout.

3. **Queue Serialization & Atomic Future Resolution**:
   - `result_mq` writes are serialized with `_result_mq_lock` to protect the single-writer `MessageQueue` against concurrent writes from the worker main loop (`COMPUTE_DONE`) and background thread (`OUTPUT_READY`).
   - `ResultPumpThread` unpacks shared-memory payloads first, and then atomically resolves waiting futures or populates `_completed_outputs` under `_futures_lock`, avoiding race conditions with concurrent `wait_output_ready()` invocations.

4. **Storage-Aware IPC Packing**:
   `pack_diffusion_output_shm()` evaluates `max(view_bytes, storage_bytes)` against `_SHM_TENSOR_THRESHOLD` (1 MB) to ensure that per-request slices sharing a large batch storage are moved to POSIX shared memory rather than serialized through pickle over the MessageQueue inline buffer.

5. **Streaming RGB chunks**:
   Step workers and the request-mode `CHUNK_READY` thread can prepare one fresh shared-memory segment ahead of the next large THWC `uint8` RGB NumPy array in a legacy output. The sender still copies the pixels before publishing the handle. The receiver unlinks the name and keeps the mapping alive through the last array or tensor view. The worker never overwrites a published segment.

   On Linux, fresh allocations (including fallback writes) and speculative allocations reserve backing space with `posix_fallocate` before touching pages. Mapping a full tmpfs can succeed and then raise `SIGBUS` on first write. Failed speculative reservations are discarded. If a fresh reservation fails with `ENOSPC`, the synchronous worker propagates the error to the RPC handler before copying. The caller receives a small error reply. Enqueuing the original video batch would risk another write to the same full tmpfs through the result queue's shared-memory ring.

   Borrowing requires at least four times the current array size free in `/dev/shm` after packing. This snapshot controls borrowing and prefetch only. Concurrent workers can exhaust that space. Each worker prepares at most one more segment for a non-final chunk on Linux. A larger chunk needs a fresh reservation. For a smaller chunk the sender truncates the unpublished file to the payload size after its last write, so a short tail cannot pin the whole previous reservation. Stream completion, request drain, step cancellation and shutdown discard unused reservations. A cleanup-only scheduler step can return an empty batch without another RGB payload, so the worker also discards the reservation on that path. The worker records ownership before submitting the preparation and keeps the future reachable through an interrupted wait. If starting the helper fails, the worker cancels unclaimed work or waits for an already running preparation, releases its result and disables further prefetch. Slow readers retain one mapping per borrowed chunk until their last view is released. Typed media and device tensors keep their existing copy and unpack semantics.

## Model Coverage

### Currently Supported (request-mode, `step_execution=False`)

All models running in request-mode (`step_execution=False`, the default) automatically use async output.

**Verified models**:

| Model | Type | `supports_request_batch` |
| --- | --- | --- |
| **HunyuanImage-3.0** | Image | `False` |
| **Qwen-Image** | Image | `True` |
| **LTX-2.3** | Video / Audio | `False` |

Other models with `step_execution=False` are also supported but not yet verified.

### Not Yet Supported (step-mode, `step_execution=True`)

When `step_execution=True`, models use `execute_stepwise` instead of
`execute_model`, which is not in the async Path 1 whitelist. Async output is not
applicable there. With `streaming_output=True`, pipelines implementing the
existing Stepwise contract automatically select Stepwise. Request-only pipelines
remain on Request and can emit in-order `CHUNK_READY` messages during the forward.

**Verified**: Helios (`step_execution=True`, does not benefit from this feature).

Other models with `step_execution=True` are also not applicable.

Adapting step-mode requires additional design because:

- Each step's `RunnerOutput` must be available synchronously for the scheduler to advance
- Intermediate latent tensors may not need D2H (only the final step needs D2H + postprocess)
- Steps are serial (step N+1 depends on step N output), so the overlap benefit is limited to "final step's D2H overlaps with the next request's forward"

**Planned approach**: first cover only the final step's async D2H, keep intermediate steps synchronous. This matches the request-mode benefit pattern.

## Request streaming output

Pipelines supporting request streaming emit `CHUNK_READY` through the existing
asynchronous output transport while the forward remains active. Intermediate
chunks do not complete the request or update the Scheduler. The Engine delivers
chunks in order and emits one terminal result after resolving the final execution
outcome, without resending the video.

This supports single-request execution on the multiprocessing executor and on
the Ray executor (including multi-node). Ray carries ``CHUNK_READY`` over a
driver-owned ``ray.util.queue.Queue`` with CPU tensors instead of the multiproc
MessageQueue/SHM path. After the reply rank finishes putting chunks it enqueues
a barrier sentinel; ``collective_rpc`` waits until the driver pump has delivered
every prior chunk before returning the execute result, so the Engine does not
retire stream state while chunks are still queued. Cooperative cancellation on
Ray uses a per-worker local flag table updated through a dedicated actor
concurrency group (not POSIX ``SharedMemory`` names). The engine handler and
``wait_output_ready`` contract are the same. Batched requests retain final-output
behavior. Request streaming does not pause or resume the computation plan in
response to output pressure.

## Configuration

Client streaming (`streaming_output=True`):

- Step-capable pipelines automatically enable Stepwise.
- Request-only pipelines keep Request execution. Intermediate `CHUNK_READY`
  media is emitted only when the pipeline binds the request chunk emitter
  (currently CausVid); other request pipelines still return a single final.
- CausVid streaming always uses `async_chunk_decode`. That path requires a
  vertical topology or single-rank layer PP (`S=1`, `G=1`) and a non-tiled
  single-owner VAE. Layer PP with `S=1` and `G>1`, or tiled/distributed VAE,
  hard-fails rather than falling back to sync mid-request decode.
- For non-streaming decode overlap only, set `extra_args.async_chunk_decode`.

Request-mode async D2H/SHM packing (finals / side-stream transport, separate from
client streaming) needs no extra flag: it is enabled when `step_execution=False`
(default).

| `step_execution` | Mode | Async Output | Pump Thread | Worker BG Thread |
| --- | --- | --- | --- | --- |
| `False` (default) | request-mode | ✅ enabled | ✅ started | ✅ started |
| `True` | step-mode | ❌ disabled | ❌ not started | ❌ not started |

## Related Files

- `vllm_omni/diffusion/data.py`: `AsyncDiffusionOutput`, `AsyncOutputKind`, `DiffusionOutput.async_output_id`
- `vllm_omni/diffusion/worker/diffusion_worker.py`: `WorkerProc._return_result()`, `_async_output_loop()`, `_generate_async_output_id()`
- `vllm_omni/diffusion/executor/multiproc_executor.py`: `ResultPumpThread`, `collective_rpc()` two-path dispatch, `_batch_split_map`
- `vllm_omni/diffusion/executor/async_output_cache.py`: shared `wait_output_ready()` / `drop_output()` Future lifecycle for multiproc and Ray
- `vllm_omni/diffusion/executor/ray_executor.py`: Ray `CHUNK_READY` queue/pump and queue-consumption barrier
- `vllm_omni/diffusion/diffusion_engine.py`: `step()` / `step_streaming()` / `add_req_and_wait_for_response()` async output waiting
- `vllm_omni/diffusion/sched/request_scheduler.py`: `update_from_output()` — `async_output_id` → `FINISHED_COMPLETED`
- `vllm_omni/diffusion/ipc.py`: `pack_diffusion_output_shm()` side-stream D2H path
- `vllm_omni/platforms/interface.py`: `OmniPlatform.record_device_event()` base class
- `vllm_omni/platforms/cuda/platform.py`: `CudaOmniPlatform.record_device_event()`
- `vllm_omni/platforms/npu/platform.py`: `NPUOmniPlatform.record_device_event()`
- `vllm_omni/diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py`: `get_hunyuan_image3_post_process_func()`, postprocess removal
- `vllm_omni/diffusion/registry.py`: `_DIFFUSION_POST_PROCESS_FUNCS` postprocess registry

Request chunks route by the active `request_id`; `rpc_id` remains an internal
RPC/Future correlation id. No separate execution identity is registered.
Before a forward returns or raises, its captured emit callbacks are closed and
already submitted chunk messages are drained to the same result queue. The
result pump processes these messages before the execution reply can retire the
request. This ordering covers cancellation and errors as well as success.
If draining times out, the Worker stops and the failure monitor tears down the
group; it must not return a reusable Worker with old chunks still pending.
