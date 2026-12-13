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

On Ascend A3 the resident MiniMax-H3 W8A8 video DiT can gather INT8 hidden rows
and FP32 per-token scales within its Ulysses group before projecting Q/K/V.
Each rank keeps the same head interval in each of Q, K and V and slices
the corresponding scales in that order. The first layer gathers the RoPE
table once for the forward and all subsequent layers reuse it. Each rank
then owns all rows for its TP- and SP-local heads. After attention,
the inverse AllToAll restores each rank's input rows and TP-local head order
for the output projection. See the [Ascend recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/MiniMaxAI/MiniMax-H3-NPU.md#resident-w8a8-sequence-parallelism-on-a3)
for eligibility and startup options.

### PARALLEL-INV-003: Collectives are symmetric

**Rule:** Process-group members MUST invoke compatible collectives in the same
logical order.

For eligible MiniMax-H3 deployments, each Ulysses rank checks all DiT layers
before the block loop. A fixed-size exchange compares eligibility and the
local input layout once per forward. Unanimous rejection keeps the existing
attention path. A disagreement raises before the first QKV collective,
since even the fallback can choose different packed and unpacked exchanges.
Workers must share the same deployment configuration, device family and
initialized process groups, including the packed QKV setting.

### PARALLEL-INV-004: Single-rank behavior remains valid

**Rule:** Distributed implementations SHOULD preserve a supported single-rank
path without distributed initialization.

## Safe-change guide

Test topology validation, single-rank execution, affected parallel modes,
combined modes, invalid shapes, and orderly teardown.
