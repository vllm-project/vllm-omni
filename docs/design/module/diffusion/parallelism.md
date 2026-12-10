---
title: Diffusion Parallelism
kind: module
status: draft
owners:
  - "@princepride"
  - "@yuanheng-zhao"
  - "@xuechendi"
  - "@Bounty-hunter"
primary_code_paths:
  - vllm_omni/diffusion/distributed/**
  - vllm_omni/diffusion/attention/parallel/**
related_code_paths:
  - vllm_omni/distributed/**
  - vllm_omni/config/composable_parallel/**
depends_on:
  - diffusion_runtime.md
  - ../vllm_omni_config.md
validation_paths:
  - tests/diffusion/distributed/**
  - tests/diffusion/attention/**
upstream_refs:
  - torch.distributed
last_reviewed: 2026-07-16
---

# Diffusion parallelism

Parallelism owns diffusion rank topology, process groups, tensor and sequence
sharding, collectives, and distributed execution.

## Candidate invariants

### PARALLEL-INV-001: Topology has one source of truth

**Rule:** Rank coordinates, group membership, and parallel dimensions MUST be
derived from validated configuration.

### PARALLEL-INV-002: Sharding contracts are explicit

**Rule:** Every distributed boundary MUST define tensor shape, sharded
dimension, placement, dtype, producer, and consumer.

### PARALLEL-INV-003: Collectives are symmetric

**Rule:** Process-group members MUST invoke compatible collectives in the same
logical order.

### PARALLEL-INV-004: Single-rank behavior remains valid

**Rule:** Distributed implementations SHOULD preserve a supported single-rank
path without distributed initialization.

### Shared CE execution resources

The CE executor keeps the existing integer chunk configuration and uniform
head groups. This prerequisite does not add automatic or uneven selection.
`head_overlap/prepared.py` exposes preparation for fixed integer chunk counts
so dependent policies and regression controls can share the same executor.
Dense, canonical packed and supported piecewise FA3 calls bind their inputs and
outputs before execution. Fused staging compiles before capture; row counts stay
runtime arguments. Packed calls preserve document boundaries and an unsplit KV
reduction. SP2 packed outputs use disjoint columns of one shared output table.

Eager exchanges use cyclic uint32 epochs. Captured exchanges use an independent
immediate/reset flag region, with prebound batch memory-operation tables when
the driver supports them. All peer transfers join before returning. Earlier
local output copies use the existing return stream; the last local copy remains
parallel to the final peer return. Captured exchanges with more than two ranks
gate later inputs on the preceding local IN join to prioritize current groups.
Local copies can consume SMs and memory bandwidth.

Workspace growth retains bounded spare capacity. Local preparation failures are
agreed before transport rendezvous. Native CE graphs retain the allocations and
copy resources whose addresses they capture. Callers that consume a result
before the next attention may opt into borrowing output storage; other callers
receive an owned tensor.

The complete communication core stays outside Inductor while surrounding
projections and MLPs remain compiled. Qwen decode can capture supported strict
Ulysses shapes on a dedicated compute stream; Ring and unsupported layouts stay
eager. Persistent decode graphs retain the existing opt-in and bounded cache.
LoRA generation changes invalidate those graphs. Request-owned text-mask
validation reuses only the same tensor identity and mutation version, using a
weak reference and the existing immutable inference-prefix contract.

### Kernel-aware head partition selection

The strict Ulysses `auto` setting shares one static policy across a DiT component.
At model load, synthetic FA3, transfer and local-copy measurements fit a cost
model for the current GPU, Ulysses world size, dtype and head dimension. The
installed persistent kernel supplies tile geometry. Held-out whole-plan
measurements validate native and predicted split plans; excessive residuals or
reversed gains keep that model untrusted. All ranks receive one finalized
profile. Initial CUDA support is homogeneous SM90, BF16, d=128 and pure Ulysses
on two or four ranks. Unsupported profiles retain a single head group.

Selection uses actual logical Q/KV lengths, physical rows and head geometry.
Kernel and transport costs are evaluated once per legal width, then a pipeline
makespan model ranks ordered pairs and triples, including asymmetric triples.
The bounded set retains uniform two/four-way controls and at most eight splits.
A split must beat the same executor's one-group reference by the configured
minimum predicted gain (default 5%). Validation residual determines trust; it
is not a confidence interval on the latency difference.

There are no CUDA online attention trials or per-request partition negotiations.
Eager warmup prepares the selected plan before capture. The bounded sixteen-layout
resource cache includes actual lengths, strides, metadata and softmax scale.
Capacity eviction retires graphs before releasing their buffers. A cache miss
does not prevent metadata selection. Unsupported replicated query-prefix and
piecewise schedules retain one image-head group; KV-only prefixes are modeled
with their actual lengths. Different lengths prepare distinct layouts and
cannot replay one captured graph. Generic denoise graph support remains unchanged.

Calibration creates an explicit capture stream after each callback's resources
are prepared, avoiding aliases from recycling the default capture stream.
The NPU HCCL adapter retains its separate first-layout online selection; it does
not use the CUDA startup cost model. Uneven widths preserve each rank's original
head assignment and sum to the global head count divided by Ulysses world size.

## Safe-change guide

Test topology validation, single-rank execution, affected parallel modes,
combined modes, invalid shapes, and orderly teardown.
