---
title: vLLM-Omni Configuration
kind: module
status: draft
architecture_state: deferred-pending-refactor
ownership_status: provisional
owners:
  - "@lishunyang12"
  - "@alex-jw-brooks"
primary_code_paths:
  - vllm_omni/config/**
  - vllm_omni/deploy/**
  - vllm_omni/model_executor/models/*/pipeline.py
related_code_paths: []
depends_on: []
validation_paths:
  - tests/config/**
upstream_refs:
  - vllm.config
last_reviewed: 2026-08-11
last_verified_commit: e356708da4cd39992405686dacfc32b18fcccc7f
---

# vLLM-Omni configuration

This page intentionally records discovery paths only. Substantive
configuration ownership and contract work is deferred until the active
configuration refactoring has settled.

## Deferred contract scope

The current code and tests remain authoritative for parsing, defaults,
overrides, deployment topology, stage construction, and runtime projection.
This draft does not define a stable precedence model, environment-variable
capture rule, canonical configuration object, or invariant namespace.

The PR review proposal to capture environment-derived values in configuration
objects at initialization is an open design question, not a current
invariant.

## Current structured-stage reuse behavior

The current RFC #4021 implementation uses upstream vLLM config classes as the
schema source for AR and generation stages:

- `OmniStageLoadConfig` inherits `vllm.config.LoadConfig`.
- `OmniStageCacheConfig` inherits `vllm.config.CacheConfig`.
- `OmniStageSchedulerConfig` inherits `vllm.config.SchedulerConfig`.
- `OmniStageParallelConfig` inherits `vllm.config.ParallelConfig`.
- `OmniStageLoRAConfig` inherits `vllm.config.LoRAConfig`; like
  `VllmConfig.lora_config`, a stage carries it only when `enable_lora` is set. See
  [LoRA](../feature/lora.md) for how LoRA options and request adapters reach
  each stage.

This inheritance preserves the existing load, cache, scheduler, parallel, and
LoRA concern boundaries while reducing duplicate downstream declarations. It
does not, by itself, make every inherited field an effective vLLM-Omni runtime
option. Construction and runtime consumption are separate surfaces:

| Surface | Current behavior |
| --- | --- |
| Structured schema | Upstream dataclass fields are inherited. Their defaults, default factories, and applicable Pydantic validation can participate when the structured object is constructed. |
| Omni input ownership | Pipeline/deploy/CLI construction continues to accept only fields with an existing structured owner. Direct construction of an inherited sub-config can expose a wider upstream schema. |
| Engine projection | For AR and generation stages, reusable fields are discovered by intersecting each upstream config dataclass with upstream `EngineArgs`. Only constructor-explicit values are emitted; inherited defaults remain deferred to terminal materialization. |
| Terminal materialization | The engine-owning process constructs the final upstream `VllmConfig` and performs model-, platform-, rank-, port-, and backend-dependent initialization. |

The generated projection maps include known upstream naming differences such
as `cache_dtype` to `kv_cache_dtype`, `policy` to `scheduling_policy`,
`data_parallel_master_ip` to `data_parallel_address`, and `target_modules` to
`lora_target_modules`. A field added to both an upstream concern config and
`EngineArgs` therefore enters the AR/generation projection without requiring a
second downstream allowlist. Explicit inherited fields that have no projection
raise an error rather than being silently dropped.

The deploy-stage `gpu_memory_utilization` field can map platform names to
budget defaults. YAML inheritance replaces the field as a unit, so a child
can provide a scalar budget. The platform pass applies explicit platform
overrides and resolves any remaining mapping to a scalar or an unset value
before either config representation projects engine arguments.

Ownership exclusions remain deliberate. Stage topology owns `scheduler_cls`,
cache owns `disable_hybrid_kv_cache_manager`, and Omni runtime owns
`distributed_executor_backend` and `worker_cls`; vLLM's private API-process
fields are terminal internals. vLLM LoRA inputs are owned only by AR and
generation stages, while diffusion stages keep their own LoRA fields on
`diffusion_config`. These exclusions prevent one input from being constructed
or projected through two config concerns. Effective-engine-argument tests cover
both the dynamic mapping and this exclusion boundary.

`CompilationConfig`, `KernelConfig`, and `ProfilerConfig` are direct structured-stage
fields: `stage.compilation_config`, `stage.kernel_config`, and
`stage.profiler_config`. They accept mapping/YAML
inputs and complete upstream value objects. Mapping inputs are validated and
materialized as their concrete upstream types when the structured config is
constructed, so downstream consumers see one resolved representation.
Prebuilt upstream objects retain their type across the structured projection
boundary.

Quantization remains on its existing Omni-owned transport contract. This
reuse step does not adopt upstream `QuantizationConfigArgs`, because the
current engine-specific quantization split needs to be resolved separately.

Diffusion keeps its existing engine-field ownership and projection surface.
Shared Python inheritance must not be treated as evidence that an LLM-only
parallel input is effective for a diffusion stage.

## Safe-change guide while deferred

`OmniDiffusionConfig.deployment_id` is orchestration-owned runtime state.
Constructor, `from_kwargs`, and YAML configuration cannot supply it. It is
excluded from representation and equality, and retained by deepcopy and worker
serialization. `_DIFFUSION_INTERNAL_FIELDS` classifies it alongside
`ray_worker_env`; existing field enumeration and normalization remain unchanged.

`OmniDiffusionConfig.weight_sharing` similarly holds the existing AR/DiT
deployment's resolved `SharedWeightGroupConfig` after worker startup resolves it. Its default
is `None`; constructor, normalized diffusion kwargs, and YAML cannot supply a
sharing policy. It is excluded from representation, equality, and the diffusion
projection, while deepcopy and worker serialization preserve attached state.
This field does not configure the unified Host Weight Manager.

Changes should trace every affected producer to its runtime consumer and test
the structured pipeline, CLI, and deployment paths that are actually supported.
For inherited vLLM fields, tests should separately cover constructor behavior
and effective `EngineArgs` projection. Do not infer a stable contract from
this placeholder page.

## Diffusion policy transport

Diffusion configuration carries raw `diffusion_offload_policy` mappings or JSON
strings, optional `max_lora_rank`, `host_registration_limit_gib` (zero means
unlimited), and the existing `pin_cpu_memory` control. CLI and deployment
controls default to `None` so an unspecified flag preserves stage settings.
The terminal registration limit defaults to zero. It rejects negative or
nonfinite values and positive limits smaller than one byte.

The preset and custom policy are one source choice. Specifying both in one
source raises `ConfigError`. A higher source specifying either choice clears
both lower choices; custom policy mappings replace whole values. This applies
to platform overlays, nested YAML `engine_args`, global and stage-specific
Python/CLI inputs, and both stage projection paths. Unrelated nested mappings
retain their existing recursive merge behavior.

`--diffusion-max-lora-rank` uses a separate CLI ingress name and normalizes to
`max_lora_rank` only for diffusion stages. It does not change the inherited
vLLM AR rank default or global AR LoRA routing. Mixed pipelines can set rank
through explicit `stage_<id>_max_lora_rank` Python kwargs or stage overrides.
Raw fields remain the serialization contract and are excluded from content
identity. Terminal unified construction folds prompt-cache environment overrides
after DP resolution, validates policy combinations, and caches an immutable,
pickleable `OffloadPolicy | None`. Worker startup and execution facts consume
that cache or reconstruct it from the raw fields without reading environment.
Reconstructing a config after an override builds a fresh cache.

Unified accepts all four presets, custom policies, and registration limits.
Full compilation excludes nonempty offload policies. Migration diagnostics precede
legacy host validators. Late checks reject pre-sharded HSDP with LoRA or explicit
or detected quantization. Unified validates an explicit LoRA rank against the
values supported by vLLM. The pipeline and loading path determine whether
adapters can be changed at runtime.
Legacy keeps its existing `none` compatibility, prompt-cache environment helper,
and pinning precedence. Both pinning CLI flags write the existing field.

## Promotion gate

- Finish or stabilize the configuration refactor and identify the canonical
  runtime configuration representation.
- Confirm technical owners, primary path exceptions, and validation owners.
- Document parsing and override precedence, including when environment values
  are captured.
- Allocate an invariant namespace only after those behaviors are enforced and
  owner-approved.
