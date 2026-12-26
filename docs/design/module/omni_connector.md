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

## Required companion KV receive failures

For legacy AR-to-diffusion KV reception, a successful primary receive does not
make a request usable when a role explicitly declared in `cfg_kv_request_ids`
is absent. An explicitly received empty KV object remains valid. Validate the
receiving rank's full payload before CFG scatter reduces it to rank-local roles.

Companion collector exceptions (including errors inside the Bagel collector)
propagate to the same verdict even if primary reception returned false or CFG
slots were already populated. When `need_recv_cache=True`, a request declaring
companion IDs requires a collector. Stages with `need_recv_cache=False` can
use those IDs for conditioning without a collector. An explicitly supplied
collector still runs when companion IDs are present. Requests without companion
IDs retain the primary-miss fallback and do not require a collector.
Collector exceptions abort collection. Request cleanup handles outstanding
companions after a partially consumed receive.

Synchronous reception and prefetch consumption share a terminal receive verdict.
TP-active participants exchange errors in TP, CFG, then SP order; pure TP
includes errors in its existing KV-state consensus. This happens before any
rank clears its request-side KV references and raises `KVCacheReceiveError`.
The non-TP route retains the existing world-only distribution assumption: every
world member participates in the same request. This is not a new guarantee for
independent DP or PP requests on that route.

A consumed prefetch payload is never synchronously fetched again after a
terminal processing error. Primary misses without a terminal error retain the
existing fallback. This does not enable prefetch for models whose CFG collector
currently disables it. Process crashes, broken control collectives, and errors
during subsequent payload distribution are outside this receive verdict.
