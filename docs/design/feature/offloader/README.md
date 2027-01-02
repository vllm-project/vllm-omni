# CPU Offloading

The contracts below apply to the default `legacy` backend. Supported pipelines
can opt into the separate
[unified weight management runtime](../../module/diffusion/weight_management.md).
See the [offload policy reference](../../../user_guide/diffusion/cpu_offload.md#unified-weight-management)
for configuration and migration.

This document defines the shared architecture for diffusion CPU offloading.
The offload strategies have separate user and design pages:

| Strategy | User guide | Design contract |
| --- | --- | --- |
| Model-level | [Guide](../../../user_guide/diffusion/offloader/module_offload.md) | [Design](module_offload.md) |
| Layerwise | [Guide](../../../user_guide/diffusion/offloader/layerwise_offload.md) | [Design](layerwise_offload.md) |
| Distributed layerwise | [Guide](../../../user_guide/diffusion/offloader/distributed_layerwise_offload.md) | [Design](distributed_layerwise_offload.md) |
| Submodule (MiniMax-H3 only) | [Guide](../../../user_guide/diffusion/offloader/submodule_offload.md) | Reuses the [DLO design](distributed_layerwise_offload.md) |

## Strategy selection

`OffloadConfig.from_od_config()` converts diffusion configuration into one
`OffloadStrategy`. The public config separates component selection from
policy:

- `mode="module"` selects model-level offload;
- `mode="layer"` with rank-local transfers selects ordinary layerwise
  offload; and
- AllGather transfer or resident layers selects the distributed layerwise
  backend that implements those capabilities.

The compatibility boolean flags retain their historical priority (distributed
layerwise, layerwise, then model-level). A compact config rejects a conflicting
legacy strategy or non-default legacy DLO tuning. The factory derives parallel
and HSDP state from `DiffusionParallelConfig`; callers do not provide a
separate offload group size.

`get_offload_backend()` then validates platform offload support, resolves the
device, and creates exactly one backend. Returning `None` means offloading is
disabled or unsupported and must not leave partially installed hooks.

## Shared lifecycle

Every backend implements `OffloadBackend`:

- `enable(pipeline)` discovers modules, establishes initial residency, and
  installs hooks;
- `disable()` removes owned hooks and resources; and
- `is_enabled()` reports lifecycle state.

`disable()` does not promise to restore the pipeline's original device
placement. It must restore usable parameter and buffer storage before releasing
backend-owned host weights. The caller owns subsequent device placement.

An enable failure must remove every partially installed hook. Rank-local
backends restore ordinary tensors so the pipeline can be retried. A failed
multi-rank AllGather startup must not enter unmatched recovery collectives;
that worker is safely discarded after local resource cleanup.

Hooks are registered through `HookRegistry` and `ModelHook`; offload backends
must use distinct hook names and remove only hooks they own.

## Discovery and topology

`resolve_offload_plan(pipeline, config)` is the single topology entry point.
The generic model-level and ordinary layerwise paths call it once when
`enable()` starts and consume its component selection and block stacks.
Ordinary layerwise offload also respects a resolved `skip_reason`, preserving
the legacy missing-DiT no-op without placing auxiliary components. Non-block
DiT and encoder state is placed by resolved block tensor identity, so the
backend does not rediscover block containers by attribute name.

Two compatibility paths remain outside this completed generic cutover:
model-level pipelines implementing `SupportsModelCpuOffload` still own their
custom phase lifecycle (RFC #6648 J4), and distributed layerwise offload still
reads declarations for nested-submodule staging and loader-owned mmap paths
(J3). The custom model-level protocol is delegated to before generic plan
resolution; it must not be subjected to the generic encoder/DiT swap checks.

Pipeline component discovery prefers `SupportsComponentDiscovery` declarations:

- `_dit_modules`;
- `_encoder_modules`;
- `_vae_modules`; and
- `_resident_modules`.

Dotted paths are supported. Legacy pipelines may use the fallback scan of
well-known attribute names; it now warns once per pipeline class, and new
integrations must declare components explicitly.

Block topology comes from the pipeline `OffloadPlan` first: `block_attrs` maps
each DiT path to its ordered block containers, `encoder_block_attrs` declares
streamable encoder stacks, `on_demand_component_paths` marks pipeline-managed
residency, `resident_dit_paths` marks the DiTs that may hold resident layers,
`encoder_dlo_weight_replication` marks the encoders whose loader-produced
weights are safe for AllGather, and `offload_submodules` maps a DiT submodule
that owns its residency to its own block container. DiTs absent from the plan
fall back to `_layerwise_offload_blocks_attrs` (including the deprecated
singular-name compatibility path).

`independently_managed_submodules` declares CPU module roots whose model-owned
staging remains outside rank-local DLO. The resolved tensor inventory excludes
their parameters and buffers from block transport, resident storage, and
non-block placement. Roots must contain materialized CPU tensors, must not
overlap, and must not share tensor objects or storage with another owner.
They require a selected streamable DiT and cannot sit under an opaque
on-demand component. AllGather, HSDP, and loader-owned host plans cannot own
the same independent roots.

`retain_resident_storage` lets a qualified pipeline keep resident-core device
backing after its denoise scope ends. It defaults to false and requires
positive DiT residency. A pipeline can declare independent CPU staging or
explicitly immutable whole blocks with rank-local DLO. Parameter bindings still
become placeholders outside the scope. Disable restores CPU bindings and
releases the retained backing before weights can change.

A model may declare explicit `streamed_dit_indices` for an immutable stack.
The ring follows the order of these blocks. The intervening blocks stay
resident. A separate `mmap_cache_bytes` budget bounds additional pinned
copies of whole blocks per worker. See the
[transfer and ownership rules](distributed_layerwise_offload.md#immutable-whole-blocks).

Two component-agnostic declaration fields govern where a component's offloaded
blocks live between GPU residency windows. `one_shot_component_paths` marks a
component that runs one forward per prompt, so its weights only need to be
streamed once in order; `component_backing` maps a component path to a
`BackingKind` (`PINNED`, `CHECKPOINT_MMAP`, or the reserved `DISK`). The
resolver intersects the declaration with the parallel constraints it can see —
HSDP, the reserved `DISK` backing, and a multi-rank AllGather encoder — and any
disk-streaming backing it cannot serve fails closed to `PINNED` with a
`backing_fallback_reason` before a backend touches the mmap path. TP greater
than one and online quantization are loader-side preflights instead: the loader
drops the mmap plan and keeps the ordinary loader.

The loader's host-weight plan expresses one runtime tensor per binding as either
a single checkpoint entry (`TensorBinding`, optionally with a rank-local layout
transform) or several entries fused while a bounded staging slot is packed
(`FusedTensorBinding`, an ordered `checkpoint_keys`/`file_paths` pair plus a
`fuse` callable). A component that fuses weights in its own loader — for
example `q/k/v` into `qkv_proj` — declares those source suffixes through the
direct-mmap adapter, so plan preflight can prove the fused runtime shape from
tensor metadata alone and staging fuses exactly what the ordinary loader would
have produced.

An undeclared DiT submodule joins the plan only when it is large enough that
keeping it resident would defeat streaming; its block container is then found
by scanning well-known attribute names, which warns once per submodule class.
Size is computed from parameter shapes and dtypes, including meta parameters,
so resolving before mmap loading preserves the same residency decision.
Block ownership validation includes nested components: a block shared with a
parent, sibling, or encoder is rejected before any hooks or storage are changed.
A submodule with no block container must implement the `load_to_device` /
`offload_to_cpu` lifecycle, and the resolver rejects it before any component of
the pipeline is placed or hooked.

The resolver is pure: it moves no tensor, installs no hook, writes no module
attribute, and reads no process group — multi-rank facts come from
`OffloadConfig`. It owns topology validation, so a configuration the model
cannot serve fails before the first component is placed. Explicit component
selection turns every declaration problem into an error, while the
compatibility topology (no component selector) keeps the historical
warn-and-skip behavior. Metadata still describes structure only; the backend
remains responsible for transfer, synchronization, and storage ownership.

## Cross-strategy invariants

- At most one strategy owns offload hooks for a pipeline.
- A parameter has one authoritative host representation while offloaded.
- Device storage is not freed until dependent compute or transfer work is
  complete.
- Non-persistent and model-specific buffers remain correct after movement or
  checkpoint rematerialization.
- Unsupported parallel or loading combinations fail before hooks mutate the
  model.
- Platform streams, events, synchronization, and cache management go through
  the vLLM-Omni platform abstraction.

The diffusion [Offloader module design](../../module/diffusion/offloader.md)
describes how these feature contracts fit into the larger diffusion runtime.

## Backend acceptance tests

`tests/diffusion/offloader/test_backend_plan_contract.py` covers the two
behaviors the generic cutover changed. A DiT attribute aliasing a streamed
block must keep the ring's host residency, so placement cannot follow attribute
names; the CUDA case fails against the previous name-based placement. Both
backends must then run with their selector helpers and the model declaration
made unreadable, proving execution consumes the resolved plan alone.

Selection errors, rollback, residency, and enable/disable cycles stay in
`test_plan_resolver.py`, `test_layerwise_backend.py` and
`test_sequential_backend.py`. Model-specific phases and executed tied aliases
remain the J4 contract suite.
