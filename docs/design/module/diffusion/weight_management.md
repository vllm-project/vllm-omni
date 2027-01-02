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
  - vllm_omni/diffusion/model_loader/construct.py
  - vllm_omni/diffusion/model_loader/hub_prefetch.py
  - vllm_omni/diffusion/registry.py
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
(RFC #9536, startup RFC #9874 and loader RFC #9875).

## Structure construction and checkpoint reads

`StructureContext` is a process-wide, single-use context. Entering it installs
parameter registration and module transfer hooks. Registered parameters retain
their identity, ties and attributes on the meta device. Buffers remain real.
Constructors can still allocate temporary tensors before registration.
The unified loader rejects vLLM `SharedWeightParameter` before registration,
including on meta. Its separately stored partitions are invisible to the
catalog and writer. Use the legacy backend for models requiring this container.
Nested constructors must reuse the outer context. Enter after worker creation.
Do not hold a context across fork. On platforms with `os.register_at_fork`,
the child restores inherited hooks and starts without an active context or
trusted reader scope.

`seal()` restores module hooks while keeping the checkpoint read guard active.
Previously captured module methods follow the current construction phase.
Retained readers, handles and slices use the active startup’s trust scope.
Readers may inspect safetensors headers. Only a thread inside `trap.trusted()`
may read checkpoint payloads through the guarded APIs. Call `check_violations()`
at phase boundaries to catch reads even when a constructor swallowed the
original exception. `close()` restores hooks, releases the context and returns
up to 64 recent blocked reads (API, caller location, thread ID and status).
Allowed calls are not logged. Cleanup preserves the original exception.

An import can bind a reader during module creation and change it during
execution. The guard tracks the final reader, preserves unrelated assignments
and deletions, and hands off execution to the active guard if a new startup
begins while the module is being created.

Outside a context the guard does not restrict reads. Inside it, the guarded
APIs and their module-level aliases include the following.

- `torch.load`, `torch.serialization.load` and, during construction, real
  tensors passed to `nn.Module.load_state_dict`.
- `safetensors.torch.load` and `load_file`. Both `safetensors.safe_open`
  and `safetensors.torch.safe_open` permit `keys`, `metadata`, `offset_keys`
  and slice shape/dtype inspection. `get_tensor`, `get_tensors` and indexing
  the result of `get_slice` require trust.
- `from_pretrained` on Transformers `PreTrainedModel` and `_BaseAutoModelClass`,
  Diffusers `ModelMixin` and `DiffusionPipeline`, and `from_single_file` on
  `FromOriginalModelMixin`, including subclass overrides.

The guard cannot prevent arbitrary file I/O.

See `tests/diffusion/weight_management/loader/test_context.py`,
`test_context_gpu.py` and `test_trap.py` for lifecycle and read enforcement.

### Source declarations and native preflight

Model constructors use `build_component()` to dispatch one factory. During
unified construction, `declare_weights()` records ordered `WeightSource` and
`BufferSource` selections in the active context. Each module can register
once. A nested weight declaration owns its subtree even when another path
aliases it. A buffer source names one registered nonpersistent meta buffer.
Custom writers are recorded for the write stage. Closing the context releases
declarations and inspected checkpoint metadata.

Pipeline sources keep the first matching file pattern selected by the
pipeline resolver. Explicit `WeightSource.files` combines the files matched
by all its patterns. Both apply tensor-name filters before conversion. The
reader preserves source precedence within each pipeline namespace and uses
the longest matching prefix for converted names.

`hf_component()` creates a supported model from its configuration. It checks
the resolved class and installed library versions against the registered
rule table before construction. The initial table covers
`transformers.UMT5EncoderModel`. Generated tables are drafts. Validate
the dtype, key mapping, ties and conversions against a local checkpoint
before registering one. Legacy calls retain the original factory and arguments.
With `local_files_only=True`, repository IDs resolve to an existing cached
snapshot for the requested revision, without network prefetch. A missing
snapshot fails preflight. A cache directory is local to the worker and does
not contribute to the shared checkpoint identity.

Use `inspect_checkpoint()` to select a structure from local layout metadata.
Safetensors inspection reads the length and JSON header. Torch inspection
uses a ZIP checkpoint, memory mapping, `weights_only=True` and fake tensors.
Select a nested Torch state mapping explicitly with `nested_key`. The
reader checks file identity, modification time and size again at preflight
and before consuming values. The inspected path retains its symlink name
so changing the target also triggers this check.

`UnifiedLoader.build_structure()` builds a registered or custom pipeline,
checks parameter and buffer state, records the component catalog and seals
construction. `preflight()` returns the expected manifest, per-component
content identities and a lazy reader. A copy into a meta destination skips
payload reads. Real consumers can request slices before copying into their
destination. Close the loader after consumption, including on failure.
Cache reclamation waits for a later read or closure and only advises full
pages inside selected storage ranges. Torch views already carry their
storage offset. Transient memory accounting only includes real storage.
See `test_construct_api.py`, `test_hf_entry.py`, `test_reader.py`,
`test_reader_scheduling.py`, `test_checkpoint_formats.py` and
`test_torch_sources.py` under `tests/diffusion/weight_management/loader/`.

### Automatic checkpoint mapping

A module declares standard assignments or supplies a custom writer. With no
writer, an existing module `load_weights` owns the load. Otherwise the loader
uses standard assignments. A declaration can explicitly set
`writer="standard"` to bypass that module method. Standard declarations
can describe equal leading-dimension slices by post-conversion tensor name
with `row_shards` and require the checkpoint dtype with `strict_dtype`.
Custom writers execute normally and cannot promise that a transformed value
is safe to map.

For host placements, preflight follows standard metadata conversions to the
winning source. A dense slice of a local safetensors tensor with the final
dtype, shape and strides can back the tensor directly. A rename preserves
the bytes. A cast, online quantization or arbitrary writer requires storage
for the result. The loader keeps native storage whenever it cannot prove
equivalence. Local units can mix the two. An AllGather unit needs a complete
set of compatible file views or it keeps its native shard layout.

The expected manifest records the byte ranges that can be mapped directly.
Unified completes all writes, binding checks and registration attempts
before reporting readiness. After page alignment, merging and budget
selection, two CPU workers per rank read ahead on immutable
checkpoint mappings. Up to four 128 MiB ranges are queued. The startup
thread waits for each range in order, registers it while reads continue
on later ranges, and joins the readers before rollback or handoff.
Before publishing the transfer plan, startup splits direct copy spans at
registration boundaries. Even adjacent registrations require separate
host-to-device copies.
AllGather uses only the local fragments. For staged checkpoint
transfers, startup touches the source pages needed by this rank. The OS can
still evict unpinned pages. There is no new deployment option. See
`test_file_sources.py`, `test_checkpoint_storage.py` and
`test_checkpoint_transfer.py` under `tests/diffusion/weight_management/`.

## Backend selection and runtime ownership

The `weight_backend` configuration field selects a `WeightBackend` and
defaults to `legacy`. The process selector tracks worker ownership
independently of the active model.

A successful unified startup returns a `WeightRuntime`. The runner owns it
until `close_weight_runtime()` releases the model, catalog and offload runtime.
Startup errors derive from `WeightManagementError` and use the
`[weight-management]` prefix. The existing rendezvous keys are unchanged.

## Component ownership and tensor manifests

`declare_components()` describes component roots on a pipeline. In the absence
of declarations, `build_catalog()` uses the pipeline's discovery methods and
conventional module attributes. It walks parameters and buffers, carves nested
roots out of their parents, and groups aliases of the same tensor. A rank with
no local tensors for a component omits that component from its entries.

Tensor sources follow object identity across aliases. Quantization must cover
all bindings of a replaced tensor. Repeated blocks and fixed adapter targets
belong to their declaring component after carving. An explicit LoRA scan
root can span multiple owners without taking ownership of their weights.

Call `require_complete()` before allocation to reject missing or ambiguous
owners and incompatible dtypes together. `catalog(pipeline)` retrieves the
registered catalog. In unified mode, component and repeated-block queries
use that catalog. In legacy mode they evaluate the caller's original callback.
The registry uses weak keys so its lifetime follows the pipeline. Pipelines
must support weak references, as standard `nn.Module` instances do.
A catalog is a snapshot. Call `invalidate_catalog(pipeline)` before structural
edits outside planned loading, then rebuild it. Each `build_catalog()` retires
the previous snapshot before validation, preserving component declarations.
A retired catalog cannot produce a new expected manifest.

Aliases require the same tensor object. Distinct views sharing storage have
separate records. All source paths for an object must agree on its binding.
Quantization outputs must name the canonical replacement module. An FP8 weight
and its FP32 scale can coexist. `require_complete()` checks reported dtype
violations, without requiring a uniform component or tensor-kind dtype.
Layout digests sort entries by canonical name and use the qualified PyTorch
dtype spelling, such as `torch.float8_e4m3fn`.

`expected_manifest()` describes the layout before allocation. A strided
tensor's storage span includes gaps and is zero for an empty dimension.
Write groups describe which tensors must be written together. Digests compare
metadata without reading tensor payloads. A `FinalManifest` also carries live
tensor references and cannot be serialized.

See `tests/diffusion/weight_management/loader/test_catalog.py`,
`test_query_api.py` and `test_manifest.py` for ownership, lookup and layout cases.

## Host layout planning

`host.build_layout()` combines an expected manifest with the placement
plan's `HostRequest` before allocating weight storage. Each requested tensor
must have a canonical name, one transfer unit and the same component in
both inputs. Aliases refer to the canonical extent.

Local files group tensors by component and dtype. Their headers record
strides and aliases alongside the data offsets. The local layout fingerprint
excludes capacity estimates and shard coordinates. A fingerprint alone
cannot establish that workers hold the same weight values or can share
memory. Unknown final shapes, finalization replacements or unsupported
local dtypes make local storage private.

For sharded units, `flatten_shard_unit()` divides each dtype group into
equal whole-element segments, padding the last segment as needed. Host
groups start on page boundaries. The layout reports pages touched by
the local segment separately from cold-start, staging and transient
requirements. A thin load retains the owned pages and requires fixed
tensor layouts. A full load reserves space for all segments before trimming.
Group binding checks the planned rank and size against the process group.

## Host storage

For checkpoint views the host manager verifies the file identity, size and
modification time, opens a read-only shared mapping and checks the file again
at seal. Keep the checkpoint immutable for the worker lifetime. The regular
writer tracks coverage using meta targets and seal binds the final views.
`logical_view(name)` borrows the complete file tensor including peer rows.
Registration and transfer use the local slice. For AllGather they use the
rank's per-dtype fragments and zero any padding in the device slot.

Admission counts the union of mapped file pages by device and inode on each
machine. The `checkpoint` host metric measures mapped address space per
worker. It does not measure resident physical memory.

`PrivateHostStorage` maps local files and exposes tensor views into them.
A declared local replacement can require rebuilding every private file.
Admission counts the original mappings and a second set of page-rounded
mappings, allowing one additional page per declared replacement for
changes in dtype grouping. Transient demand also covers the combined
page-rounded replacement tensors. Before allocating the second set,
sealing verifies both limits, the original aliases and the live bindings.

`ShardHostStorage` reports tensor-relative write intervals for thin loads.
For a full load, sealing checks the finalized layout and discards pages
outside the owned ranges. Only pages completely outside an owned range
can be discarded.

Mappings use Linux fork protection. File descriptors held by the host
storage layer are released in forked children. The memory report separates
mapped bytes by storage type from the process's proportional set size
(PSS). Summing mapped bytes across ranks can count shared pages repeatedly.

These APIs leave backend selection unchanged. See
[RFC #9876, section 4](https://github.com/vllm-project/vllm-omni/issues/9876)
and `tests/diffusion/weight_management/host/`.

## Host descriptor handoff

`host.protocol` exchanges versioned messages over Linux Unix-domain
`SOCK_SEQPACKET` sockets. The sender retains its file descriptors. The
receiver owns newly received descriptors and must close them when done.
A handoff or producer grant uses ordered batches of up to 64 files. Invalid
batches release partial results. Forked children close their inherited copies.
The transport does not elect a writer, verify file contents or map weights.

See `tests/diffusion/weight_management/host/test_protocol.py`.

## Host ownership and admission

Workers exchange local capacity, deployment identity and rank coordinates
before allocation. Rank zero proposes a fresh startup ID for each replica.
Workers with matching local kernel identities, content and layouts form
sharing sets. A representative elects a writer for each set. If a tensor
parallel write spans multiple sets, the ranks agree on a common startup
owner before assigning producers. Ineligible local files use private storage.
Sharded files retain their rank-local intervals.

The host manager counts shared files once per host and includes private
files, shard pages, cold-start space, staging and transient demand. It uses
the lowest available capacity reported on that host. With no usable
observation it logs a warning and skips the capacity check. The replica
must confirm admission before workers allocate weight storage.

The coordinator distributes disjoint producer grants and seals the local
files after all assigned writes complete. Waiters validate the final
manifest and map sealed files read-only. The current owner releases
listeners, descriptors and mappings on failure or shutdown. If owner
cleanup fails, subsequent startup in that process is rejected.

For pre-sharded checkpoint binding, callers may supply the selected keys
and files. If an encoder cannot use those bindings, the DiT retry keeps
the same choices.

These changes leave the legacy default and CLI unchanged. See
[RFC #9876, sections 5–11](https://github.com/vllm-project/vllm-omni/issues/9876)
and the host tests for admission, coupled elections, producer grants and
multiprocess cleanup.

## Candidate invariants

### WM-INV-001: Explicit ownership chain

**Rule:** Host storage and runtime resources have a single owner at every
startup phase (`Election -> HostStorage -> LoadTransaction -> OffloadRuntime`)
and are released locally without collectives on failure or shutdown.

### WM-INV-002: Coordinated replica failure

**Rule:** Any rank failing before a confirmation point reports its error summary
at the next round so all replica ranks fail together within bounded timeout.

### WM-INV-003: Coexistence isolation

**Rule:** Legacy mode remains unchanged until release gates pass. Register new
backend selector calls in `SELECTOR_CALL_LIMITS` in
`tests/diffusion/weight_management/coexistence/registry.py`. Keep the frozen
legacy allowlists unchanged.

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

Layer AllGather operates within a group of replicas of the same weight
shard. The planner partitions by TP, EP and declared shard coordinates.
A component with no other replica transfers locally and needs no collective
slots. At startup ranks confirm matching content identities and layouts.
When a model declares `repeated_blocks=()` and a single unit group, that
group supplies the default layer partition if no units or resident layers
are specified.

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

## Unified resident Offloader

The planner assigns a single owner to each movable tensor. It resolves
selectors against registered roots and computes the device budget before
allocation. Resident entries stay on device. Module transfers use call
boundaries, and layer transfers reuse ring buffers in declared execution
order. A layer unit can select its root with an empty relative path or
match one child segment with a wildcard. Each participating rank must
agree on the collective signature before the first transfer.

The transaction retains host mappings and registration handles until
transfers complete. Commit installs hooks, binds cache generation and
publishes residency for compilation. An abort unwinds staged resources.
After an unsafe collective failure, the worker rejects further use of the
runtime. The opt-in backend remains separate from legacy dispatch.

See `tests/diffusion/weight_management/offload/test_planner.py`,
`test_module_transaction.py` and `test_ring_allgather_multiproc.py` in the
same directory for budget, rollback and reconstruction checks.

The module layout keeps convolution filters aligned to 16 bytes. A
preceding small bias can otherwise change the cuDNN kernel choice and
BF16 rounding. The transfer ring uses independent storage for identity
checks so it can overlap them with copies while guarding payload reuse.

A module-offloaded VAE can reuse idle layer buffers when every streaming
component evicts it before returning to layer execution. The runtime drains
pending work and detaches prefetched weights first. It splits the module at
a tensor boundary and allocates only the remaining aligned suffix. AllGather
peers restart after a terminal block even if only one peer ran the VAE.
Shard slots stay separate and admission still budgets for the full module.

### Module placement planning

A module transfer must cover all tensors in its unit, including tied
storage. The planner accounts for rounding, alignment, and staging when
direct host registration is unavailable. Placement is fixed before hooks
are installed.

### AllGather unit runtime

Ranks verify the group and collective signature before consuming a ring
slot. The runtime waits for the device transfer and collective before
exposing a complete unit. If execution fails after collective submission,
buffers that may still be in use stay alive until process exit. The worker
must exit instead of scheduling further collectives on that group.

## Writing and finalization

The loader derives read order and ownership from the placement plan.
Before writing a native checkpoint it checks the expected manifest and
prepares adapter and quantization metadata. During thin loading, a tensor
wholly outside the rank's range has a meta destination. When an ordinary
tensor spans a boundary, the writer fills the full CPU view. After the
write, host storage queues pages wholly outside the local range for
reclamation. Quantization producers with partial output support can
write just the owned interval.

Finalization checks the resulting tensor metadata before the runtime can
commit. Diffusers and HSDP have dedicated paths for wrapping and
finalization. Fixed adapters and dynamic slots participate in the
catalog. A dynamic adapter change invalidates cached projections through
the weight generation counter. See `tests/diffusion/weight_management/loader/`
for bounded reads, final manifests, online quantization, HSDP and overlay
tests.

## Startup and execution

The default backend remains legacy. With unified loading, the worker
uses one resolved policy for construction, host admission, device
placement and request execution. Ranks confirm readiness before writes
and confirm commit before compilation. A failure before handoff closes
the startup transaction. The model runner owns the committed runtime
and enters its execution scope for each request or step.

Weight reports distinguish host mappings, physical memory samples and
device resources. Summing per-process resident bytes can count a shared
mapping more than once. Use the proportional memory fields when comparing
workers. See `tests/diffusion/weight_management/test_startup_faults.py`
and `tests/metrics/test_weight_memory_exporter.py`.

Shared audio decoder parameters have multiple checkpoint names. The
loader validates the values for those aliases and writes the underlying
storage once. The video decoder stages its module before the ranks agree
to enter decoder collectives. For image conditioning, the Wan encoder
rounds weights to the constructor dtype before promoting them to FP32.

## MAGI-2 Base checkpoint ownership

With the released `sand-ai/MAGI-2` BF16 weights, the standard declarations
select the local rows of the expert banks and tensor-parallel text weights.
The transformer uses native loading for quantized or padded experts. Text
weights that need a dtype conversion are materialized individually.

With `--weight-backend unified`, the `distributed-layerwise` preset selects
the DiT. For eight-way Ulysses with text TP8 and tiled VAE parallelism,
use this `--diffusion-offload-policy` JSON to offload the encoders and
codecs as well.

```json
{
  "components": {
    "dit": {"mode": "layer", "weight_transfer": "allgather"},
    "text_encoder": {"mode": "module"},
    "vae": {"mode": "module"}
  }
}
```

The 40 attention modules and four dense MLPs use AllGather. Each rank
owns distinct expert heads, so each of the 36 MoE banks transfers locally.
Hyperconnection weights stay resident. The explicit pair of
`transformer` with `units=["dense"]` and rank-local `moe` with
`units=["banks"]` remains supported. Selecting `rank-local` for the DiT
retains whole-block transfers. These choices do not change the model's
sequence or text-encoder parallelism.

The unified pipeline routes the truncated Qwen3.5 language model and its vision
backbone, Wan encoder, Turbo decoder and audio VAE through the loader. The
audio statistics file belongs to the audio VAE and is outside the indexed
transformer tensors. Use module offload for text and codec components.
Reference and VAE encoder parallel groups must each have size one. See
`tests/diffusion/models/magi2/test_unified_base.py` and
`tests/diffusion/weight_management/loader/test_magi2_base.py`.
