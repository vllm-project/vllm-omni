---
title: Diffusion Weight Management
kind: module
status: draft
owners:
  - "@specture724"
  - "@david6666666"
  - "@yuanheng-zhao"
primary_code_paths:
  - vllm_omni/diffusion/weight_management/**
related_code_paths:
  - vllm_omni/diffusion/worker/diffusion_worker.py
  - vllm_omni/diffusion/worker/diffusion_model_runner.py
  - vllm_omni/diffusion/offloader/config.py
depends_on:
  - diffusion_runtime.md
  - offloader.md
validation_paths:
  - tests/diffusion/weight_management/**
upstream_refs:
  - torch.distributed
last_reviewed: 2026-12-15
---

# Diffusion weight management

The `vllm_omni/diffusion/weight_management/` package owns the unified startup
transaction, replica-wide coordination, implementation selector, error hierarchy,
and shared interfaces for the unified Loader, Host Weight Manager, and Offloader
(RFC #9536 / RFC #9874).

## Backend selection and runtime ownership

The `weight_backend` configuration field selects a `WeightBackend` and
defaults to `legacy`. The process selector tracks worker ownership
independently of the active model.

A successful unified startup returns a `WeightRuntime`. The runner owns it
until `close_weight_runtime()` releases the model, catalog and offload runtime.
Startup errors derive from `WeightManagementError` and use the
`[weight-management]` prefix. The existing rendezvous keys are unchanged.

## Candidate invariants

### WM-INV-001: Explicit ownership chain

**Rule:** Host storage and runtime resources have a single owner at every
startup phase (`Election -> HostStorage -> LoadTransaction -> OffloadRuntime`)
and are released locally without collectives on failure or shutdown.

### WM-INV-002: Coordinated replica failure

**Rule:** Any rank failing before a confirmation point reports its error summary
at the next round so all replica ranks fail together within bounded timeout.

### WM-INV-003: Coexistence isolation

**Rule:** Legacy mode remains unchanged until release gates pass; new unified
branches must be registered under
`tests/diffusion/weight_management/coexistence/sites/` without expanding frozen
allowlists.

## Offload policy and legacy translation

`weight_management/policy.py` parses a preset or a policy document into
immutable selectors. This API operates on explicit inputs. It does not
activate a backend, allocate weights or change the CLI defaults.

Across sources, a non-null preset or document replaces the lower choice.
A null policy key leaves that choice in place. Use the preset `none` to
disable offload explicitly. This differs from a null component in a document.

For example, the following document selects module offload for DiT components
and excludes the component named `auxiliary`.

```json
{"components": {"dit": {"mode": "module"}, "auxiliary": null}}
```

`resolve_selection()` applies name overrides before role defaults and preserves
declaration order. A named setting replaces the entire role setting. Local
unmatched keys are returned to the caller for replica-wide validation.
Malformed documents raise `ConfigError`. Incompatible component selections,
including HSDP-managed components, raise `PlanningError`.

The legacy offloader and policy translator share the structured config parser
in `diffusion/offload_config.py`. Legacy imports remain available from
`offloader.config`. Legacy distributed resident counts are resolved once the
pipeline class is known, including inherited resident paths. See `tests/diffusion/weight_management/policy/` for
precedence, translation and schema checks.

The [JSON schema](../../../user_guide/diffusion/diffusion-offload-policy.schema.json)
describes policy documents. The runtime parser also enforces Python integer
types for counts, where JSON Schema accepts integral floats.

## Host identity and capacity

`host.record.read_local_record()` samples one rank without allocating weights.
The boot ID, network and PID namespace identities, memory cgroup identity and
effective UID form a local key only when the kernel can seal a memory file.
Missing identity evidence disables sharing for that record.

Capacity is a separate observation. The sampler takes the smallest readable
headroom among visible cgroup ancestors with finite limits, accounting for
reclaimable file pages. Without a usable limit it tries MemAvailable. Missing
capacity remains unknown. See `tests/diffusion/weight_management/host/test_record.py`.
