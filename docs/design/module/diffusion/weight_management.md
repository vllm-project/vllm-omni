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
last_reviewed: 2026-12-06
---

# Diffusion weight management

The `vllm_omni/diffusion/weight_management/` package owns the unified startup
transaction, replica-wide coordination, implementation selector, error hierarchy,
and shared interfaces for the unified Loader, Host Weight Manager, and Offloader
(RFC #9536 / RFC #9874), plus component declarations and the tensor catalog
(RFC #9875).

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

### WM-INV-004: Unified component ownership is complete

**Rule:** Planning MUST call `ComponentCatalog.require_complete()` before
selecting placement. Construction records missing or multiple ownership and
rule-produced dtype violations. Planning raises `PlanningError` with all
recorded paths.

### WM-INV-005: Structure construction consumes no checkpoint tensors

**Rule:** One process-wide `StructureContext` owns construction patches and
read traps. A second live context fails immediately. Parameters become meta
without changing their identity, subclass, loader metadata, or ties. Buffers
retain ordinary CPU construction. Module movement retains dtype and layout
requests while discarding device requests. `to_empty` fails during construction.

Sealing restores construction patches and disables declarations. Read traps
remain active until Loader closes, including writing and finalization. Trusted
reader scopes are nested and thread-local. Caught violations remain recorded
for explicit postchecks. Cleanup restores imported aliases and descriptors and
preserves an active original error.

## Unified catalog boundary

`weight_management/components.py` defines model declarations and catalog
metadata without importing a concrete Loader, host manager, or Offloader.
`loader/catalog.py` assembles that metadata after structure construction.
Shared discovery consumers use mode-aware queries while retaining lazy legacy
expressions with their original defaults and filtering.

`declare_components()` records declarations once per pipeline instance in a
weak table. Explicit declarations replace discovery inference, including an
explicit empty declaration list. Otherwise assembly preserves the current
`SupportsComponentDiscovery` attributes and `ModuleDiscovery` fallback order.
Encoder roles depend on the last path segment.

Paths traverse ordinary objects as well as registered modules. Assembly
includes declared roots absent from `named_modules()`, carves nested roots by
module identity, and keeps the first declared or discovered path as canonical. Shared
module and tensor objects retain their other paths as aliases. Components
without parameters, persistent buffers, or source-backed data buffers are
absent on that rank. Unsourced nonpersistent buffers are outside the tensor
catalog.

Declaration validation raises `ConstructionError` for malformed typed fields.
Each repeated-block container must contain equal element classes. Separate
containers may use different classes. Unit-group patterns accept `*` for one
path segment. Construction validates their syntax; planning checks selected
matches. Equal shard-group names require equal size and rank. Fixed-adapter
names are component-local and unique; formats and target-layer support are
validated through the assembly registry. Tensorless ranks skip checks that
require an existing block or adapter-target subtree.

`ComponentCatalog` assembly retains tensor metadata without retaining modules.
Committed overlay bindings hold runtime tensors separately. Process weak
tables support `catalog()` and `pipeline_of()` without attaching
catalog state to a pipeline. Keeping a catalog alive does not keep its pipeline
alive. Discovered blocks, overlay bindings, and committed residency are each
single-assignment. Overlay bindings require the declared shape and dtype.

`loader/test_catalog.py` checks ownership on CPU and meta tensors.
`loader/test_trap.py` exercises checkpoint read guards and cleanup.
`loader/test_context_gpu.py` checks construction on a CUDA device.

`component_paths` returns canonical roots by role in declaration order, excluding
components with no catalog tensors on this rank. `lora_target_paths` adds owned
`_lora_components`, canonicalizes aliases and retains selection order. Residency
queries read committed booleans, including false for nonresident HSDP entries,
and reject precommit reads. `execution_device` delegates to the distributed
device resolver. Each catalog owns a generation counter starting at zero;
`bump_weight_generation` advances it after a dynamic weight change.

## Structure construction boundary

`model_loader/construct.py` supplies `build_component`, `declare_weights`,
`hf_component`, and frozen `WeightSource` and `BufferSource` declarations.
Legacy factories retain their original calls. Unified declarations require
CONSTRUCT, reject duplicate module identities, and preserve ordered sources.
Nested registrations carve inner module ownership. Buffer sources identify
registered meta nonpersistent buffers, including component roots reached
through ordinary objects.

`loader/manifest.py` derives an expected manifest from canonical catalog
entries. Each entry describes a strided storage extent, its aliases and whether
finalization can replace it. A write group identifies tensors that need a
single producer. The final manifest records their actual layout.

`loader/checkpoint.py` inspects checkpoint metadata. `loader/rules/` supplies
versioned loading rules for HF components, including UMT5. The Diffusers
structure adapter reads the model index and constructs weight-bearing
components from configuration. `loader/test_context.py` and
`loader/test_manifest.py` cover the construction and manifest boundaries.

## Local host observations and storage

`host/record.py` reads Linux namespace and cgroup identities, probes memfd
sealing and samples available memory. Missing information limits eligibility
for sharing. The local record keeps the reasons for that decision.

`host/layout.py` maps a host request and expected manifest to local files and
sharded tensor ranges. `flatten_shard_unit` accounts for padding across ranks.
`PrivateHostStorage` and `ShardHostStorage` expose writable tensor views,
seal against the final manifest and release mappings on close. The storage
owner must outlive the views.

`host/test_layout.py` checks layout calculations. `host/test_local_storage.py`
covers the private mapping lifecycle and failures.

## Offload policy and placement

`policy.py` parses presets and explicit policies. Name selectors override role
selectors, and a null entry excludes a component. `policy/test_policy_parse.py`
and `policy/test_resolve_selection.py` cover parsing and selector precedence.

## Repeated-block discovery

Planning validates explicit repeated containers and discovers automatic containers
for every present non-HSDP component, including unselected and no-policy entries.
Discovery uses the live pipeline's registered module graph and catalog ownership.
It excludes carved subtrees and uses final strided tensor extents, including quant
outputs and fixed overlays. Canonical tensor membership counts aliases once even
when a binding outside a candidate is tied to a binding inside it.

Automatic candidates are ModuleLists, including subclasses, with at least two
positive-sized registered elements of one Python class with an executable forward.
The component-wide largest candidate element defines the inclusive quarter-size
threshold. Output follows root and child registration order. Qualified containers
suppress nested output; other registered containers remain traversable.

## Pure placement planning

`offload/planner.py` checks catalog completeness before selecting transferable
units. It combines policy, repeated blocks and topology into a placement plan
and host requests. Tied tensors share ownership. Planning allocates no device
buffers and installs no hooks. `offload/test_discovery.py` exercises block
discovery and aliases.

## Storage lifetime and allocation

Private storage releases each temporary mapping reference after creating its
views. Otherwise a traceback from a later allocation failure can retain an
earlier mapping after cleanup.

The planner rounds module allocations of at least 10 MiB to 2 MiB boundaries.
This keeps a live activation in a split allocator segment from retaining the
module after its weights are released. `offload/test_planner.py` covers
placement, ties, layout and capacity checks.
