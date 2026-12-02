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
  - vllm_omni/diffusion/models/minimax_h3/vision_parallel.py
  - vllm_omni/diffusion/models/minimax_h3/vision_sp.py
depends_on:
  - diffusion_runtime.md
  - ../vllm_omni_config.md
validation_paths:
  - tests/diffusion/distributed/**
  - tests/diffusion/attention/**
  - tests/diffusion/models/minimax_h3/test_vision_model_gloo.py
  - tests/diffusion/models/minimax_h3/test_vision_service.py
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

### PARALLEL-INV-005: MiniMax-H3 vision token/head exchange

**Rule:** `attention_vision_sp` produces `[local_tokens, heads, head_dim]` Q/K/V;
`VisionAllToAll.to_heads` exchanges them within the encoder TP group as
`[global_tokens, heads / SP, head_dim]` without changing dtype. Transport padding
is removed before per-segment attention; `to_tokens` restores the local token
rows. Whole spatial merger groups stay together, and `gather_vision_outputs`
replicates final/DeepStack embeddings in original global merger order. Degrees
are 1/2/4/8 and must divide the vision head count; see the
[NPU recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/MiniMaxAI/MiniMax-H3-NPU.md#qwen3-vl-vision-sequence-parallelism)
for the supported pipeline and backend/shape-specific precision evidence.

## Safe-change guide

Test topology validation, single-rank execution, affected parallel modes,
combined modes, invalid shapes, and orderly teardown.
