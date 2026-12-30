---
title: Execution Platforms
kind: module
status: draft
owners:
  - "@gcanlin"
  - "@tjtanaa"
  - "@xuechendi"
primary_code_paths:
  - vllm_omni/platforms/**
  - vllm_omni/attention/**
primary_code_path_owners:
  # Additional owners scoped to attention kernels (quantized/custom attention)
  - paths:
      - vllm_omni/attention/**
    owners:
      - "@david6666666"
      - "@lishunyang12"
  # Additional owner for the Ascend NPU platform tree
  - paths:
      - vllm_omni/platforms/npu/**
    owners:
      - "@FayeSpica"
  # Additional owner for the ROCm platform tree
  - paths:
      - vllm_omni/platforms/rocm/**
    owners:
      - "@haic0"
  # Additional owner for the MUSA platform tree
  - paths:
      - vllm_omni/platforms/musa/**
    owners:
      - "@yeahdongcn"
related_code_paths: []
depends_on:
  - ar_runtime.md
  - diffusion/index.md
validation_paths:
  - tests/platforms/**
upstream_refs:
  - vllm.platforms
last_reviewed: 2026-07-16
---

# Execution platforms

Execution platforms isolate hardware-specific capability detection, worker
selection, patches, kernels, and configuration adjustments.

The CPU fallback `UnspecifiedOmniPlatform` provides a no-op `empty_cache()`:
CPU execution has no accelerator allocator cache, so shared cleanup paths can
release resources without replacing the original failure with a platform error.

For explicit host-CPU stages (`devices: "cpu"`), `CPUOmniPlatform` subclasses
`UnspecifiedOmniPlatform` with `dist_backend = "gloo"`, `current_device() -> 0`,
and no-op `set_device()`, `synchronize()`, and `record_device_event()`. It is
never auto-detected; `MultiprocDiffusionExecutor` selects it for spawned CPU
stage workers by setting `VLLM_OMNI_PLATFORM=cpu` around `process.start()`.

External platforms use `Operator.register_oot(Implementation)` before model
construction and implement `forward_oot`. Overrides preserve the operator's
constructor, parameters, and outputs; `forward_native` is the default fallback.
Diffusion attention implementations dispatch external platforms to
`forward_oot` the same way. Only `SDPAImpl` provides it so far; resolution
rejects an explicitly selected backend whose implementation does not.

## Candidate invariants

### PLATFORM-INV-001: Capabilities are explicit

**Rule:** Hardware-dependent behavior MUST be guarded by platform selection or
capability detection and MUST fail clearly when unsupported.

### PLATFORM-INV-002: Portable code remains portable

**Rule:** Platform-neutral modules MUST NOT import a vendor implementation
directly when a common selection interface exists.

**Enforcement:** `tests/platforms/test_platform_import_boundary.py` enforces
this rule and one more: platform classes import implementation bodies lazily.
It rejects any new import of a concrete `vllm_omni.platforms.<backend>` module
from neutral code and any platform class that eagerly imports model, layer,
quantization, or connector bodies. The remaining violations are listed there as
named migration debt: each entry names the RFC #6691 group or follow-up that
retires it, or records that no RFC #6691 group covers it yet. The list only
shrinks.

### PLATFORM-INV-003: Overrides are minimal

**Rule:** A platform implementation SHOULD override only behavior that differs
from the common or upstream implementation.

## Safe-change guide

Validate common import paths without the target accelerator and run focused
tests in a fresh `uv` environment on every affected device platform.

## MiniCPM-o Ascend shared KV

The MiniCPM-o MRv2 Thinker worker extends Ascend's shared-attention eligibility
before KV budgeting and allocation. Both call the same predicate and reuse
Ascend's existing standardized backing allocator; installed `vllm-ascend`
sources remain unchanged. The extension accepts only DSpark full-attention
and native duplex-window groups with identical, unpadded FP16/BF16 pages.
KV transfer, context parallelism, KVPP and sparse SFA retain their original
paths. Other models, stages and MRv1 also retain Ascend's original predicate.
The scheduler still owns block lifetimes and each group's block table;
sharing the backing does not share live request contents or shorten context.
Without DSpark the new mixed-group path is inactive.
Focused coverage lives in `tests/platforms/npu/test_minicpmo_shared_kv.py`.

MiniCPM-o qualifies common exact-prefill shapes during startup and other
eligible graphs on first use. Qualification returns the reference result
while comparing hidden state and KV or codec, stop and KV state. Successful
checks enable later replay. See the [Ascend deployment recipe](gh-file:recipes/OpenBMB/MiniCPM-o-4_5-Ascend.md).

## MiniMax H3 image NPU adapter

The NPU model-patch hook defaults the image pipeline to single-tile VAE decoder
graphs and the native FP32 encoder. Reduced encoder precision and tile batching
are approximate and require explicit configuration. Multiple decoder streams
remain an alternative to batching. Graph disable/eager overrides retain native
VAE execution, and explicit batching/stream or FP32/batching conflicts are rejected.
Implicit graphs fall back to native VAE execution with a warning when NPUGraph
APIs are unavailable, `TASK_QUEUE_ENABLE=2`, or `ASCEND_LAUNCH_BLOCKING=1`.
Explicit graph enablement rejects these conditions before installing wrappers.
Environment variables must be fixed before NPU runtime initialization.
Other platforms and pipelines retain their existing behavior. Graph buffers
belong to the VAE instance, and weight relocation invalidates its captures.
User configuration and precision limits are documented in the
[Ascend image guide](../../user_guide/diffusion/minimax_h3_image_npu.md).

H3 deterministic execution defaults on and restores the caller's enabled and
warn-only modes when forward returns or raises. NPU internal formats and JIT
compilation are disabled for graph-enabled forwards and restored on exit as well;
setup does not modify them. `npu_disable_internal_format` and
`npu_disable_jit_compile` independently apply the same forward-scoped settings to
graph-off controls. Both options default to false. All three settings apply to the
worker's full forward, including the DiT; runtime controls also work with
determinism disabled. This preserves caller settings after failed initialization
and inline engine teardown. Graph replica outputs are copied on the producer
stream before reuse, then joined to the consumer stream.

AdaLN host staging defaults on only for the NPU H3 image pipeline when its
projection cache is enabled, weights are unquantized and DiT offload/HSDP is
absent. Explicit `minimax_h3_adaln_offload=false` keeps weights resident;
existing CUDA SM120 defaults and other pipeline defaults are unchanged.
