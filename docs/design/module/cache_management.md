---
title: Cache Management
kind: module
status: draft
owners:
  - "@Isotr0py"
  - "@princepride"
  - "@SamitHuang"
primary_code_paths:
  - vllm_omni/diffusion/cache/**
related_code_paths:
  - vllm_omni/diffusion/diffusion_kv/**
  - vllm_omni/diffusion/distributed/noisy_pipeline_parallel/**
  - vllm_omni/experimental/ar_diffusion/kv_cache/**
  - vllm_omni/core/**
depends_on:
  - ar_runtime.md
  - diffusion/diffusion_runtime.md
validation_paths:
  - tests/diffusion/cache/**
upstream_refs:
  - vllm.v1.core.kv_cache_manager
last_reviewed: 2026-07-16
---

# Cache management

Cache management defines reusable state, cache identity, validity, lifecycle,
and eviction across AR and diffusion execution.

When upstream reports a multimodal encoder-cache size mismatch, both AR and
generation schedulers drain that request into a terminal error output and
discard its pending prewarm payload. A rejected cache identifier must not
leave a request waiting indefinitely or replay the same error on later steps.

When HiSparse defers asynchronous KV loads, a completed nonempty scheduler
step advances the upstream fence and drains both deferred frees and loads.
Empty steps leave the fence unchanged so a reused block cannot be loaded
while an earlier GPU step still reads it.

Diffusion supplies worker attention specs to the native KV planner and uses
its default grouping. Its model-config adapter declares that it does not use
a registered model's custom `SupportsKVCacheGrouping` hook.

The Scheduler owns one `DiffusionKVCacheManager` per KV-enabled stage.
MoT reserves all CFG rows together with `reserve_request()` before connector
registration. At dispatch, the manager calls the selected policy's
`schedule()` to attach those rows or reserve a streaming grant. On
`update()`, MoT publishes successful prefixes and streaming policies
validate Worker commits before releasing pages.

```mermaid
flowchart TB
    S[BaseScheduler] -->|schedule and update| M[DiffusionKVCacheManager]
    M -->|selects one| P[DiffusionKVPolicy]
    P --> T[MoTKVPolicy]
    P --> Q[StreamingKVPolicy]
    Q -->|requirements| A[ARKVSchedule]
    Q -->|requirements| N[NoisyKVSchedule]
    P -->|shared block operations| V[vLLM KVCacheManager]
    M -->|DiffusionKVMetadata| W[Worker and model runner]
    W --> B[DiffusionKVModelRunnerBackend owns K/V tensors]
    W -->|streaming DiffusionKVCommit| M
```

The Scheduler selects the session to evict. `DiffusionKVWorkerState`
binds the assigned IDs and tracks local histories and active invocations.
Attention backends select frames, segments or denoising planes and complete
transport waits before reusing storage. See the
[AR cache ownership contract](../feature/ar_diffusion_kv_backends.md#cache-ownership).

## Candidate invariants

### CACHE-INV-001: Cache identity is complete

**Rule:** A cache key MUST include every input and execution property that can
change the reused value.

### CACHE-INV-002: Reuse preserves correctness

**Rule:** A cache optimization MUST provide a disabled path and MUST NOT reuse
state after its validity conditions change.

### CACHE-INV-003: Ownership has an end

**Rule:** Request-scoped and model-scoped cache entries MUST have explicit
reset, eviction, or teardown behavior.

## Safe-change guide

Test hit, miss, invalidation, disabled, concurrent-request, and teardown paths.
