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

## Structure construction and checkpoint reads

`StructureContext` is a process-wide, single-use context. Entering it installs
parameter registration and module transfer hooks. Registered parameters retain
their identity, ties and attributes on the meta device. Buffers remain real.
Constructors can still allocate temporary tensors before registration.

`seal()` restores module hooks while keeping the checkpoint read guard active.
Previously captured module methods follow the current construction phase.
Retained readers, handles and slices use the active startup’s trust scope.
Readers may inspect safetensors headers. Only a thread inside `trap.trusted()`
may read checkpoint payloads through the guarded APIs. Call `check_violations()`
at phase boundaries to catch reads even when a constructor swallowed the
original exception. Closing restores the patched readers and releases the
context on success or failure. The guard covers known reader APIs and aliases,
and cannot prevent arbitrary file I/O.

See `tests/diffusion/weight_management/loader/test_context.py`,
`test_context_gpu.py` and `test_trap.py` for lifecycle and read enforcement.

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
