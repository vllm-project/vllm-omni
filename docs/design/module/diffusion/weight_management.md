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

## Host requests and write ownership

`interfaces.py` distinguishes the storage span of a strided tensor from its
element count. A host request groups tensors by unit and carries the rank's
shard coordinates and transient byte estimates. A write partition identifies
the owned byte interval. An empty interval assigns no bytes to this rank.
A missing partition requests a complete write.

`tests/diffusion/weight_management/test_interfaces.py` checks the shared
protocols, fingerprint defaults and storage spans.

## Component ownership

`components.py` records component declarations and canonical tensor layouts.
The catalog indexes aliases under their owner and keeps declaration order
separate from sorted lookup order. `require_complete()` reports ownership
and dtype errors together before placement. `test_components.py` covers the
index and deferred diagnostics.

`declare_components()` records one explicit sequence per pipeline in a weak
table. An explicit empty sequence also replaces discovery. Otherwise
`loader/catalog.py` follows the pipeline's discovery attributes or the legacy
fallback order. `loader/test_declarations.py` checks alias handling, role
selection and pipeline lifetime.

`loader/test_declaration_fields.py` covers repeated blocks, unit patterns,
shard coordinates and adapter targets. Declaration syntax applies on every
rank. Checks that require a live subtree run only for populated components.
