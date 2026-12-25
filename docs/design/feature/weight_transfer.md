# Weight Transfer Engine

## Purpose

RL trainers need to publish updated policy weights to a running rollout engine.
vLLM-Omni exposes upstream vLLM's four-phase weight-transfer lifecycle across AR
and diffusion stages. The transport, trainer payloads, and receiving engines come
from upstream vLLM. Omni owns stage routing and diffusion model preparation.

## Architecture

```text
Training model -> upstream trainer WTE
                         |
                 RPC or HTTP control
                 (IPC handles / backend metadata)
                         |
                     AsyncOmni
                         |
              configured stage workers
                  /              \
             AR worker       DiffusionWorker
                  \              /
                  upstream WTE
                         |
              pipeline.load_weights()
                         |
             upstream layerwise reload
                         |
               running rollout model
```

HTTP carries control requests and serialized backend metadata. With IPC, tensor
storage stays on the same node and is accessed through CUDA IPC handles. Choosing
HTTP does not change IPC into a cross-node transport.

## Diffusion loading contract

`diffusion/model_loader/weight_reload.py` is the shared integration point. When
weight transfer is configured, the loader requires an explicit
`supports_weight_reload` capability and records upstream reload metadata after
pipeline construction, before external checkpoint loading and postprocessing.
It selects the target device explicitly, including for custom pipelines built
on CPU. Ordinary inference without weight transfer does not take this path.

The initial supported pipeline is unquantized Qwen-Image, including custom
pipelines that preserve its loading contract. Its `AutoWeightsLoader` and
transformer loaders already dispatch through each parameter's `weight_loader`.
The worker constructs the receiving engine through `WeightTransferEngineFactory`.
Dense updates use upstream IPC; merged adapter updates use `omni_lora_ipc`.

For IPC and NCCL, upstream reload saves the live tensors, restores the recorded
loading layout, and wraps parameter loaders. Weights may arrive in several
chunks. Upstream buffers incomplete layers, processes completed layers, and
copies results into the original storage. Finish restores untouched layers and
completes deferred processing. The trainer must send complete weights for the
layers it updates; this is not an element-delta protocol.

To enable another pipeline, validate these contracts before opting in:

- Capture its loading layout before transformations change parameter structure.
- Route incoming weights through the wrapped parameter loaders, including fused
  or renamed parameters; direct `.data.copy_()` paths bypass reload tracking.
- Ensure required post-load transformations run in the upstream layer lifecycle.
  An arbitrary pipeline-level initial-load hook is not automatically rerun.
- Verify repeated updates, chunk boundaries, original storage/device retention,
  and untouched parameters/buffers with real model execution.

Quantized pipelines, inference weight offloading, HSDP, and diffusion cache
acceleration are currently rejected with weight transfer. Supporting those
combinations requires additional validation and model integration. A capability
flag alone does not establish support for every DiT model or backend.

## Lifecycle and ownership

1. `init_weight_transfer_engine(init_info)` initializes the configured transport.
2. `start_weight_update()` begins a reload session.
3. `update_weights(update_info)` receives one chunk; this call may repeat.
4. `finish_weight_update()` completes loading before generation resumes.

One publisher owns the session. A named start reserves an `update_id` before
the first RPC. Each chunk must carry that ID in `update_info`. The frontend
checks ownership and removes the ID before forwarding the backend payload.
This check also covers merged LoRA chunks. On the `AsyncOmni` path the
frontend alone enforces chunk ownership so that IPC and NCCL receive only
their transport fields. Direct callers of the merged LoRA engine can pass
`update_id` to enable its worker-side check.
Finish and abort must carry the same ID at the top level.
Legacy clients can still omit the ID throughout. They must serialize requests
and drain outstanding chunks before retrying.

The frontend uses deployment configuration to include subprocess diffusion
stages even when a client is offline. A missing replica before start returns
HTTP 503 without reserving a session. Retry when all replicas are available.
The frontend records the participating replicas and their managed EngineCores
at start. For every weight RPC, including start and abort, the LLM stage pool
collects one result per managed EngineCore and checks each result against the
configured worker world size before combining replies. This detects a missing
engine even if it is absent from both start and cleanup. A successful worker
method can return `None`. Empty replies, explicit rejection, an error on any
rank, or a changed participant set prevent publication. Replaying a committed
finish with a different target version returns HTTP 409.

An IPC session needs at least one acknowledged chunk with a tensor name.
Packed continuations can carry bytes without starting another tensor.
If no chunk named a tensor, the frontend returns HTTP 409 before dispatching
the finish RPC. The session remains active and inference stays blocked.
The owner can send the intended weights and retry finish, or abort and
check the recovery status.

Within one frontend lifetime, each version identifies a single publication.
The frontend remembers the initial version and all versions published by
named and anonymous sessions. Automatic assignment skips used versions.
An explicit conflict returns HTTP 409 before the finish RPC. Since chunks
may already have modified live weights, the session stays active and
inference stays blocked until the owner finishes with a fresh version or
aborts and follows the recovery protocol. A matching committed retry still
returns the original receipt. Retaining each published version and named
receipt prevents stale retries from being accepted as new updates. The
frontend also remembers aborted IDs so a delayed start cannot reopen them.
With no active session, aborting a committed ID returns `COMMITTED` and
`aborted: false`. The original receipt version is `committed_weight_version`.
The current model version remains `weight_version`. Memory use grows linearly
with publications and aborted IDs and resets on frontend restart.

Each transfer RPC has a 300-second deadline. Abort has a separate 30-second
deadline. Both limits apply to the frontend wait, the EngineCore utility
call and the collective RPC. A worker rejection can leave the previous
version usable if every worker confirms that abort left it intact.
After a timeout, a worker can still be writing. Even a clean abort cannot
prove that the model will stay unchanged, so the frontend requires recovery.

Abort distinguishes three worker results. `True` confirms untouched weights,
`False` rejects the session ID, and `None` means the worker cannot establish
that the weights are intact. A rejected abort preserves the frontend owner
and blocks further writes. A failed chunk clears the active attempt. Unless
every worker confirms a clean abort, the engine requires recreation. A lost
finish reply always requires recreation because some workers may have committed.
Recovery wakes paused requests so they can fail immediately. Sleep and LoRA
changes are refused during a transfer or while recovery is required.

AR workers inherit upstream worker methods. Diffusion workers expose the same
methods and delegate to upstream WTE, with guards against invalid call ordering.
A pipeline can explicitly set `supports_inplace_weight_reload = True` to load
unpacked dense chunks directly. Packed transfers and merged adapters still
use the engine's start and finish methods to validate the transfer.
The trainer must quiesce generation for the entire update session.

With duplex sessions the quiesce has a sequence, because a session that appended
data samples from the weights its KV was computed under:

1. Stop opening sessions and close the open ones.
2. Wait until `DuplexOmni.duplex_weight_sync_state()["sessions"]` is empty.
3. `start_weight_update()`.
4. `update_weights(update_info)` once per chunk.
5. `finish_weight_update()`.
6. Resume.

`DuplexOmni` enforces it: steps 3 to 5 and `add_lora` / `remove_lora` raise
`weight_sync_sessions_open` while a session that appended data is open. Once
`start_weight_update()` succeeds, new session input is refused with
`weight_sync_in_progress` and `add_lora` / `remove_lora` wait until
`finish_weight_update()` succeeds. The fence is
in-process only, and `pause_generation` holds `generate()` but reaches no duplex
session, so an adapter's `abort_all_requests` does not fence sessions either; see
[Training readiness](duplex_action_capture.md#training-readiness).

The WTE is constructed after the active pipeline is loaded. Custom pipeline
replacement closes the previous engine and binds a new one to the replacement
model; replacement during an active update is rejected. Normal RL publications
reuse the running pipeline and engine. Trainer topology queries, checksums, and
publication versions belong to the training framework's adapter.

Worker shutdown closes the WTE and releases its pipeline references before
distributed-environment and memory-pool teardown. Repeated shutdown is a no-op;
transport cleanup failures are logged and do not prevent the remaining cleanup.

Dense updates are not transactional. A failed chunk can leave partially updated or
meta tensors; resetting the target does not roll back model values. Stop training
and recreate the rollout after a failed update. There is no automatic rollback
or atomic commit across stages.

A duplex engine refuses session input with `weight_sync_in_progress` and
LoRA changes with `weight_sync_dirty` after a failed write. A confirmed
non-mutating abort releases the fence. When `requires_recovery` is true,
recreate the engine before resuming. Replaying a committed update ID returns
the original receipt without opening another session.

## Policy rollout admission

The batch API passes the expected policy version into `AsyncOmni.generate`.
After admission and before enqueueing, the engine reads the weight version
while the request is counted as admitting. An update must drain that request
before changing weights. The response reports this bound version, even if
the version changes before serialization. The weight transfer engine retains
ownership of failed-update recovery. See [policy rollout](../../user_guide/weight_transfer.md#policy-rollout).

## Merged adapter sessions

`omni_lora_ipc` reuses upstream IPC handles and the same four HTTP/RPC phases.
An update carrying `peft_config` is an adapter chunk. Its named tensors are cloned
before returning to the sender, which may then reuse its IPC buffer. Every chunk
must carry the same PEFT configuration and adapter ID. Omitting `peft_config`
selects a dense update; kinds cannot be mixed within a session.

At finish, the manager constructs a native `TensorLoRARequest`, resolves adapter
names through the model mapper, and binds factors through existing diffusion
LoRA wrappers. In merged mode these wrappers are staging helpers only: they never
replace modules in the live model. AR binding enumerates the full stage model
and uses its `packed_modules_mapping`; diffusion retains its component mapping.
Qwen3-Omni thinker attention projections use the thinker's own weight mapper.
Expert-routed MoE adapters are excluded, even when the surrounding model is MoE.

The bank computes `W_base + (B @ A) * scale` in fp32 and casts once. Its snapshots
retain the pristine base, so repeated updates never subtract a rounded delta.
Packing and TP slicing operate on checkpoint-layout factors, as in upstream's
IPC trainer; already-sharded factors must not be sent through this interface.
Previously targeted modules omitted by a later adapter return to their base.

All participating ranks vote on preparation success before any live write. The
commit copies into existing parameters and retains previous values until a
second vote succeeds. Recoverable copy failures roll back every rank. Device loss
or a failed rollback requires recreating the engine. This guarantee is scoped to
one stage's worker group, not a transaction across independently executing stages.

Pristine base snapshots remain host-resident for the bank's lifetime (so level-1
sleep cannot strand them in HBM) and are released on adapter removal, manager
shutdown, or a full-base update. Prepared values park on device when free HBM
meets the provisional `2 * M + 4 GiB` headroom threshold and on host otherwise,
reusing one fp32 merge scratch, one fp32 delta scratch, and one cast scratch per
device. Pinned host
allocations fall back from a single arena to chunked pinned buffers and then to
pageable host memory with a warning rather than failing a sync. Set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in `omni_lora_ipc` worker
processes to avoid caching-allocator fragmentation; workers warn once at
construction when it is inactive. A dense session restores and discards the old
bank before upstream reload; the next adapter update snapshots the new base.
Dense-update failure retains upstream's nontransactional semantics. Inference
weight offloading and HSDP are unsupported.

Both halves of `omni_lora_ipc` live in `vllm_omni/lora/weight_transfer.py`
(`MergedLoRAIPCWeightTransferEngine` and `MergedLoRAIPCTrainerWeightTransferEngine`,
registered in upstream's worker and trainer factories), paired with the
msgspec-safe IPC handle codec in `vllm_omni/lora/ipc_wire.py`. Legacy raw-tuple
and pickled IPC payloads remain accepted by `MergedLoRAIPCUpdateInfo`.

## Configuration and routing

```yaml
weight_transfer_config:
  backend: ipc
```

A pipeline-wide value enables all stages. To select one stage, omit the top-level
value and configure only that stage:

```yaml
stages:
  - stage_id: 0
  - stage_id: 1
    weight_transfer_config:
      backend: ipc
```

The config flows through deploy overrides, diffusion config projection, and the
typed `VllmConfig.weight_transfer_config`. `AsyncOmni` sends lifecycle RPCs only
to configured stages and raises if any selected stage reports an error.
A call with no configured stages also raises.

Upstream registers `ipc`, `nccl`, and `sparse_nccl`. AR retains upstream behavior.
Diffusion validation in this change targets Qwen-Image with `ipc`; registering
other backends does not establish diffusion E2E coverage for them.

## HTTP API

These routes are mounted only when weight transfer is enabled:

```text
POST /init_weight_transfer_engine   {"init_info": <backend handshake>}
POST /start_weight_update
POST /update_weights                {"update_info": <backend payload>}
POST /finish_weight_update
POST /abort_weight_update
GET  /get_weight_version
```

The HTTP layer passes payloads to the engine. Invalid JSON, non-object request
bodies, and missing required fields return 400; worker failures propagate as
errors. Build payloads with upstream trainer engines instead of maintaining a
separate Omni wire format. See the
[user guide](../../user_guide/weight_transfer.md) for a trainer example.

## Validation

`tests/test_weight_transfer_omni.py` covers config propagation, AR inheritance,
diffusion lifecycle guards, pipeline replacement, real upstream reload across
chunks and consecutive rounds, and preservation of frozen state and storage.

The RL acceptance workload is UniRL FlowGRPO with PickScore, two FSDP training
ranks colocated with two TP1 Qwen-Image rollouts, no training CPU offload, three
optimizer updates, and two weight publications. Both native RPC + IPC and
HTTP + IPC must preserve weight/sample versions and sender/receiver checksums.
The HTTP harness exercises the production router over TCP and production
AsyncOmni control methods; generation remains native. It does not validate the
full OpenAI server CLI startup or HTTP generation.

## Related files

| File | Responsibility |
| ---- | -------------- |
| `config/stage_config.py`, `config/omni_config.py` | Deploy routing and config projection |
| `diffusion/data.py`, `diffusion/vllm_config.py` | Diffusion and upstream WTE configuration |
| `diffusion/model_loader/weight_reload.py` | Shared reload preparation and support checks |
| `diffusion/model_loader/diffusers_loader.py` | Metadata capture during model construction |
| `diffusion/worker/diffusion_worker.py` | WTE lifecycle and active pipeline binding |
| `entrypoints/async_omni.py` | Stage selection and error propagation |
| `entrypoints/duplex_omni.py`, `engine/duplex/session/weight_sync_fence.py` | Session weight-sync fence over the duplex entry points |
| `entrypoints/serve/weight_transfer_api.py` | HTTP control routes |
