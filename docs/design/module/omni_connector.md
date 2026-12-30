---
title: OmniConnector
kind: module
status: draft
owners:
  - "@princepride"
  - "@yuanheng-zhao"
  - "@xuechendi"
  - "@natureofnature"
  - "@fake0fan"
primary_code_paths:
  - vllm_omni/distributed/omni_connectors/**
related_code_paths:
  - vllm_omni/platforms/*/omni_connectors/**
depends_on:
  - input_output_modality_contracts.md
  - vllm_omni_config.md
validation_paths:
  - tests/distributed/omni_connectors/**
upstream_refs:
  - vllm.distributed
last_reviewed: 2026-07-16
---

# OmniConnector

OmniConnector defines model-agnostic transport and synchronization contracts
for data exchanged across stages, processes, devices, and nodes.

## Candidate invariants

### CONNECTOR-INV-001: Connectors transport but do not route

**Rule:** A connector MUST NOT select the next stage or implement model-specific
execution policy.

### CONNECTOR-INV-002: Producer and consumer contracts agree

**Rule:** Both ends MUST agree on data identity, shape, dtype, placement,
ownership, and completion semantics.

### CONNECTOR-INV-003: Resources have deterministic cleanup

**Rule:** Connections, buffers, handles, and background work MUST be released on
normal completion, cancellation, failure, and shutdown.

## Safe-change guide

Test setup, transfer, synchronization, timeout, cancellation, failure, and
cleanup across every affected backend.

## Full-payload request lifecycle

The worker owns pending full-payload outputs under the internal request ID.
The scheduler supplies terminal status; the connector does not infer success
from a request disappearing from the active batch.

- **Completion:** stop and length-limit completion flush the accumulated
  payload once, then release its data and position tracking.
- **Cancellation or failure:** aborted, errored, and ignored requests are
  carried on `discarded_req_ids`. The MRv2 data plane drops their pending
  payloads instead of publishing them. Already submitted connector writes are
  outside the pending accumulator's ownership.
- **Preemption and resume:** keep accumulated AR outputs. Each payload key
  tracks its emitted input-token boundary. Recomputed prefixes do not append
  a second copy or overwrite the accepted prefix; an overlapping token-aligned
  tensor contributes only its new suffix. Prefix-cache merges are identified
  by the keys the AR runner's cache rewrite actually replaced, not by a
  row-count heuristic. Snapshot/replace fields and scalar metadata update only
  when the logical boundary advances. A partially overlapping non-token-aligned
  tensor raises an explicit error because its rows cannot safely be sliced by
  token position. One-shot generation payloads omit the token range and keep
  their existing append/replace policy.
- **Retry:** a fresh request starts with empty payload and position state.
  Reusing an internal ID is safe only after terminal cleanup. Preemption is
  continuation of the same request, not a fresh retry.

Lifecycle regressions live in `tests/worker/test_full_payload_lifecycle.py`.

## Opt-in RustShmConnector

`RustShmConnector` is registered lazily in `OmniConnectorFactory` as an opt-in
Linux local SHM backend (`SharedMemoryConnector` remains the default).

- **Deterministic naming & topology bounds:** `resolve_connector_spec` maps
  `sender`/`receiver` to internal `writer`/`reader` and derives `/omni_rshm_<sha256[:24]>`
  from `(wakeup_scope, from_stage, to_stage, channel, replica_id, rank)`. Stage
  transport supports leader rank 0 only, and KV transport requires equal TP
  (`from_tp == to_tp`); middle stages, branched/multi-writer edges, and
  unequal-TP KV fail closed with `ValueError`.
- **Visibility, exclusivity, and epoch loss:** Writers create SHM strictly with
  `O_CREAT | O_EXCL` before acquiring a live exclusive `flock` marker under a
  `0o700` `/dev/shm` directory keyed by `wakeup_scope`. Readers publish a live
  exclusive `flock` marker and attach lazily when starting before the writer.
  Staged writers refuse `put()` when the peer marker is absent or dead, and
  readers fail closed on epoch loss (requiring a fresh `wakeup_scope` on
  restart).
- **Structured zero-copy payloads:** Codec 4 (`_CODEC_STRUCTURED`) encodes
  nested `OmniPayload` and structured KV dicts via a msgpack skeleton plus
  64B-aligned raw tensor views, bypassing `OmniSerde` and
  `KVCacheTransferData.to_bytes()`/`to_gpu_tensor()` while retaining slot pins
  through `_ShmSliceExporter`.
- **Opt-in L1 GPU IPC slab (`gpu_ipc=True`):** Keeps `rust-omni`/`rust-native`
  pure-CPU by storing only bounded per-epoch CUDA IPC handles and per-slot
  `done_mask`/poison state in SHM while `vllm_omni/platforms/cuda/ipc.py` owns
  the writer GPU slab (`cudaMalloc` + `cudaIpcMemHandle_t`), per-slot
  `ready_event`s, and per-reader `done_event`s. Codec 5 (`_CODEC_GPU_IPC`)
  transfers GPU tensors via async D2D copies and stream event waits without
  CPU staging or host sync, falls back cleanly to L2 SHM when peers are
  CPU-only/same-PID/non-P2P or payloads exceed `gpu_slot_bytes`, and fails
  closed when an IPC epoch is poisoned or a peer dies.
- **Descriptor-only forwarding & abort-driven lease reclaim:** `put()` returns
  compact descriptor metadata (`descriptor`, `pool_name`, `reader_mask`) using
  wildcard reader `0xFFFF` for 1-to-N fan-out. `get_lease()` claims directly
  via O(1) `claim_by_descriptor_checked(..., expected_key=...)` without falling
  back to O(slots) key scans, failing closed on mismatched keys, stale
  generations, or tampered pool IDs while preserving slot claims on mismatch.
  `OrchestratorBase` lazily attaches a pure-CPU `RustLeaseTracker` when Rust
  descriptors flow across stages, immediately cancelling pending (never
  claimed) L2 SHM and L1 GPU IPC slots via O(1) `cancel_slot()` before awaiting
  downstream abort RPCs, auto-cancelling late-arrival descriptors for aborted
  requests via bounded tombstones, and cleaning up completed requests.
- **Opt-in L3 cross-node Rust control plane (`rust_l3_control_plane=True`):**
  `MooncakeTransferEngineConnector` optionally delegates TX/RX pre-registered
  slab ownership to pure-CPU `RustRemoteSlab` (`rust-omni` `rdma.rs` +
  `remote_slab.rs`, zero CUDA/RDMA/Mooncake link dependencies). Each slab pool
  registers one contiguous buffer once (`register_count == 1`), encodes a 64B
  `TransferDescriptor(TransferKind::Rdma)` plus `RdmaExtension` with
  `remote_addr = 0` on wire so raw sender addresses are never leaked, and
  tracks per-slot `(generation[48] | in_flight[8] | pending[8])` atomically
  for 1-to-N (up to 8 readers) single-slot fan-out. DMA-after-free safety
  invariants are enforced in Rust: `cancel_slot` and `reap_expired_pending`
  clear only `pending` bits and never disturb `in_flight` DMA, unconfirmed
  write failures or unconfirmed `evict_reader(..., dma_stopped_confirmed=False)`
  permanently quarantine the TX slot, and receive timeouts quarantine the RX
  slot. `OmniRunnerDataPlane.abort_requests` invokes `abort_request()`
  immediately to reclaim pending L3 slots and tombstone aborted request IDs.
- **KV scatter-gather transport (`_CODEC_KV_SG = 6`, default on `RustShmConnector`):**
  `OmniKVTransferManager` checks `supports_kv_sg` before `supports_structured_kv`
  and `supports_raw_data`, passing `KVCacheTransferData` directly without
  `to_gpu_tensor()` packing or intermediate dict staging (`to_gpu_tensor()`
  remains intact for raw-data connectors). `rust-omni` `kv_sg.rs` defines a
  zero-`unsafe`, 64B-aligned binary `KvSgManifest` (`KVSG` magic, strict bounds,
  overlap, alignment, and duplicate `(layer_idx, kind)` checks). On L1 GPU IPC,
  `CudaIpcWriterSlab.write_sg_slot` coalesces adjacent `(src_ptr, dst_ptr, len)`
  spans that share the same underlying storage into async D2D copies with zero
  extra sender GPU VRAM allocation; on L2 SHM, `RustShmPool.put_kv_sg` encodes
  the manifest and copies guarded host buffers in one GIL-released Rust call
  while zero-copy reads retain slot pins through `_ShmSliceExporter`. Set
  `kv_sg=False` on `RustShmConnector` to disable Codec 6.
