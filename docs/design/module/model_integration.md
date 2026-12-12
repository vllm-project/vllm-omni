---
title: Model Integration
kind: module
status: draft
owners:
  - "@tzhouam"
  - "@gcanlin"
primary_code_paths:
  - vllm_omni/model_executor/**
  - vllm_omni/model_extras/**
  - vllm_omni/plugins/**
primary_code_path_owners:
  # Additional owners scoped to a sub-path of model_executor/**
  - paths:
      - vllm_omni/model_executor/models/**
    owners:
      - "@Sy0307"
      - "@amy-why-3459"
      - "@linyueqian"
related_code_paths:
  - vllm_omni/transformers_utils/**
  - vllm_omni/tokenizers/**
depends_on:
  - input_output_modality_contracts.md
  - ar_runtime.md
validation_paths:
  - tests/model_executor/**
  - tests/model_extras/**
  - tests/plugin/**
upstream_refs:
  - vllm.model_executor
last_reviewed: 2026-07-16
---

# Model integration

Model integration adapts model-specific configuration, preprocessing, loading,
and execution behavior to stable runtime contracts.

## Candidate invariants

### MODEL-INV-001: Registration is explicit

**Rule:** A model integration MUST declare how its model class, loader, input
processor, and pipeline configuration are selected.

### MODEL-INV-002: Model code does not route stages

**Rule:** Model-specific code MUST NOT select or invoke a downstream omni stage.

### MODEL-INV-003: Upstream behavior is reused deliberately

**Rule:** An upstream vLLM implementation SHOULD be reused when its contract is
sufficient; an override MUST document the behavioral difference.

## Upstream speech recognition

GLM-ASR uses the upstream vLLM model, processor and weight loader. Its
`glmasr` pipeline exposes a single text-output AR stage. Transcription
prompts use the input stage's tokenizer and its processor's sample rate.

## Safe-change guide

Test registration, checkpoint loading, input conversion, and representative
model execution. Test shared utilities against more than one integration.

Ming3's single-stage model state retains a decode-limit decision through the
extra AudioVAE flush step and copies it with the final PCM output. The marker
is request-slot state, cleared on admission and snapshotted before slot reuse.
It distinguishes reaching the effective decode cap from a natural stop-head
ending without inferring the reason from token counts or synchronizing the GPU
on each step. The serving adapter maps it to the existing speech error envelope.
Custom two-stage deployments do not emit this final-PCM marker.

## Platform-specific model adapters

Drama 3's Ascend attention compatibility, hybrid model state, and FP8 expert
adapter live under `platforms/npu/models/` and `platforms/npu/quant/`. Shared
model code selects these adapters lazily on NPU; CUDA keeps the upstream
implementations. Generic eager kernels and request-history snapshots remain
in the shared model implementation.

Qwen3-TTS initializes the ROCm eager streaming decoder through the existing
post-load warmup hook before worker readiness. It exercises every reachable
batch size up to the configured eager batch limit, prefix mode, chunk growth
phase and rolling window with private synthetic request state. This initializes
MIOpen's shape-dependent resources without changing decoding precision or
retaining synthetic state in live request caches. Weight reload repeats the
initialization; repeated readiness hooks do not. Uncapped eager batching retains
on-demand initialization.
