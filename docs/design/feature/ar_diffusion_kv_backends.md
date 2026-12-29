# AR-Diffusion KV backends and compute members

The AR runner uses the existing Request and Stepwise entry points. The
Scheduler reserves blocks through the shared diffusion KV manager. Noisy PP
executes its Cell plan inside the Pipeline's Request forward.

## Backend boundary

`KVBackend[TaskT, ViewT]` defines `prepare(tasks)` and `publish(tasks)`.
Preparation lends one ordered read/write view to each logical computation;
publication confirms successful model writes. Models choose which products
become history. Publication does not mean device or transfer completion.

| Backend | Logical unit | Task | Model-facing view |
| --- | --- | --- | --- |
| Legacy chunk/window | One chunk's computation | `PagedKVTask(branch, seq_len, commit_current)` | Paged layer contexts, lowering to `ARDiffusionPagedLayerInputs` |
| Noisy ring | One Cell/block computation | Owner and cell coordinates | Noisy layer contexts over the shared block table |

`ARDiffusionKVState` and `NoisyKVState` implement the backend contract.
Existing legacy `get_kv_caches` and `commit_paged_context` enter through
`prepare` and `publish`; the Cell executor uses the same operations. Tasks
retain their backend-specific coordinates: a Cell is not made into a token
range, and a legacy chunk is not forced to produce a Cell at every step.
The existing exact-token segmented interface remains separate; it is not
silently converted into a paged attention view.

The Worker-local layer storage representation is shared with the diffusion
request cache. Each layer exposes K and V pages as
`[blocks, tokens_per_block, heads, head_dim]` views. Flat token-slot views are
available when their strides permit a zero-copy reshape. Native diffusion
caches retain their backend-selected tensor layout and expose strided K/V
views over the same allocation. Chunk-window and NoisyKV lifecycle policies
select logical block IDs from Scheduler-supplied page tables.
`DiffusionKVBlockStorage.slot_views` supplies the flat views for AR and NoisyKV
writers. Native views use the backend's resolved layout.

AR-Diffusion and NoisyKV describe every plane-layer pair in one shared
`KVCacheConfig` block group and one `KVCacheTensor`, in plane-major order. The
Worker backend allocates one contiguous K backing tensor and one separate V
backing tensor, then creates zero-copy page and flat slot views from the
configured layer and block strides. The paged write mutates both buffers.
Separate allocations avoid aliasing that can cause Inductor to clone an
entire pool on each denoising step. All planes use the same logical block IDs.
For AR, `KVCacheConfig.num_blocks` is the Scheduler-managed capacity, while the
`KVCacheTensor` size and `DiffusionKVBlockLayout` include Worker-private scratch
and superpage pages.

Primary pools use the shared layer-storage representation and are allocated at
model initialization. Runtime allocation and release transfer ownership of
pages or slots inside those pools; they do not create and destroy the backing
GPU tensors on every logical operation.
Backend-specific staging growth and model-private conditioning remain explicit.

## Cache ownership

Each Scheduler owns one `DiffusionKVCacheManager`. MoT reserves complete
CFG sequences at admission. AR-Diffusion and NoisyKV reserve ordered block
IDs for one execution. `DiffusionKVPolicy` defines the shared native
sequence and block operations. The manager calls the selected policy's
`schedule()`, `update()` and `release_history()` methods. `MoTKVPolicy`
uses pre-admitted rows. `StreamingKVPolicy` validates commits for both
`ARKVSchedule` and `NoisyKVSchedule`. Their `requirements()` methods compute
demand for windows and segments or for cell rings, respectively.

Each Scheduler uses one native `KVCacheManager` and one block ID space.
The smallest managed Worker capacity bounds that space. The smallest
AR session limit determines when all participating ranks evict a session.
PP stages can own different layer counts and use the same IDs in their local tensors. Ranks
with matching requests and history share a grant and a history snapshot.

Independent Engine replicas own independent Schedulers. HSDP and distributed
weight offload can route different requests to ranks of one Engine. The
Scheduler keeps their ordered history views and can reuse the same ID on
different devices. An undo can also leave ranks with different retained
IDs. The Scheduler holds one native reference per ID until the last rank
releases it.

The Worker's `DiffusionKVModelRunnerBackend` owns the separate contiguous K
and V backing tensors in `diffusion_kv_backend.block_cache`. The shared
`KVCacheConfig` lists each Plane-layer view and carries the physical layout
strides. `ARDiffusionKVCache.blocks` borrows those views. `NoisyKVAdapter` uses
the same views for local writes, sink copies and transport. Scratch pages and
private superpage boundaries follow the managed pages in the allocation.
Staging and cross-attention buffers have their own lifetimes.

`DiffusionKVWorkerState` binds each owner's ordered block IDs for the
duration of a dispatch and tracks active sessions. The Scheduler tracks
physical availability, reference counts and the LRU eviction target.
Each Worker branch keeps its compact attention table and committed position.
Window compaction shifts table offsets by whole chunks and pages.
Runner unload drains active histories before releasing backend storage. A
failed transport wait leaves the history and tensors available for a cleanup
retry.

## Scheduler reservations

The engine selects the same reservation path for an explicit AR runner and
the AR engine default. A serialized execution can contain many model forwards
or Cell ticks.

1. The Engine collects rank geometry, DP placement and a serializable policy
   once after model initialization. During `schedule()` the policy describes
   each public request, its persistent owner, reusable history and bounded
   write demand. All requests must fit before dispatch.
2. `DiffusionKVCacheManager.schedule()` reserves shared block IDs and
   keeps a reference to each retained page. The Worker checks identity,
   generation and retained order before binding the tables, including for
   cached steps.
3. The Worker reports the pages still referenced by the affected owners
   through the execution reply. A partial-rank failure discards the affected
   request's history on its participating ranks. All ranks confirm retirement
   before the Scheduler reuses those pages.
4. `update_from_output()` validates the commits before any rank changes
   ownership. It transfers references to the retained set and releases each
   temporary reservation. A rejected admission preserves the former LRU
   victim. Close, reset and undo retire only confirmed history references.

An undo can restore evicted segments from an archive. The Scheduler reserves
the declared pending segment capacity on each rank before dispatch. Workers
stage restored rows in those pages and report a `DiffusionKVCommit` with the
rewind frame. The Scheduler checks every commit and the common frame boundary
before replacing history in place, preserving session LRU order. If an undo
reply is lost, the reservation stays pending until the Workers confirm a
close or reset of that owner.

A normal AR call reserves the current span per local CFG branch.
`prefill_frames` adds frames committed alongside the first model block on
admission. With `multi_block_rollout`, one dispatch can advance through
the window several times. The grant contains fresh IDs followed by the
retained IDs in attention order. The Worker aligns each active branch once,
then indexes by logical position. The sink stays fixed while writes wrap
through the remaining pages. Reset and LRU replacement can reuse the retiring
session's IDs after the Worker releases its history.

Segmented rollouts reserve the declared retained and pending capacity.
The Worker packs the actual segment lengths into unused IDs from that grant
and publishes the slot mappings together. One branch table covers all of
its segments, including pending writes.

For NoisyKV the Scheduler uses the Cell planner to reserve an ordered ring
and optional clean sink per owner. All layers and Planes share those IDs.
The Cell policy maps chunk and denoise step to block and Plane. Persistent
sessions keep their rings across calls. For temporary requests the Scheduler
sizes the rings for the largest concurrent demands. When two requests share
a ring, the second waits until the first finishes computation and transport.

## History lifecycle

`KVCacheLifecycle[OwnerT]` distinguishes request computation completion from
history lifetime:

- `finish_request(owner)` retires temporary invocation state, retaining the
  model's selected history.
- `release_history(owner)` returns retained storage after computation has
  retired. Session reset/close, ring reuse and fail-closed cleanup use this
  boundary. Legacy owners may be branch adapters; the session-facing state
  and Noisy backend also accept the service Session namespace.

Noisy retention and active-owner accounting belong to the shared cache, not
a temporary invocation bridge. A new request can bind retained history through
a new matching plan. Two active invocations cannot own the same namespace.
A block table can be released after computation and communication complete. A persistent session keeps its table until reset or close. A ring entry can be overwritten after the plan no longer reads it.
Failed transfer waits leave storage and pending work intact for cleanup retry.

Clean-history policies retain block tables. Same-Step uses one Plane per denoise step when configured and copies the clean sink into every Plane. A persistent single-chunk bootstrap produces the sink for later requests. Initialization budgets include every Plane.

The Scheduler and Worker use the same `NoisyKVSchedule` binding. For CausVid,
`kv_request_binding` reads typed ticks first, then legacy extra arguments, to
determine the owner, reset/close flags and chunk position. Physis keys each
rollout by request ID and processes its first chunk outside the Cell plan.

## Compute plans and batches

`ComputePlan` provides bounded rank-local task lookup for both `CellPlan` and
`ChunkStepPlan`. Backend-specific dependency generation and communication stay
with the corresponding plan/executor. The main diffusion runner owns the chunk
executor, which advances through the penultimate denoise step and yields before
the interaction boundary. The AR runner opts in to that grouping and keeps
request preparation and Session binding around the whole call.

`ExecutionBatch` owns ordered `BatchMember` values: request identity, computation
position, inputs, KV view and result-row count. It checks unique members and
maps exact result counts/rows back to their owners before state publication.
The mainline Stepwise core and Cell executor use this common boundary without
replacing `InputBatch` tensor preparation or model numerical updates.

CausVid groups compatible requests from one admitted Request batch and runs
one Cell loop for each compatible group. Each request owns conditioning,
sampler, seed, latent progress, KV views and outputs. Activation packets carry
member coordinates. Equal token counts alone do not establish compatibility:
activation shape, schedule structure and topology also have to match.
Same-Step and remote stream-decode groups remain serialized where their
current protocols cannot safely multiplex members. Output order matches input
request order. Failure visits all created decode jobs and touched owners,
without discarding unrelated history.

Each compatible Wan group now executes one transformer tensor forward per Cell
tick. Latent embedding, conditioning projection, RoPE, QKV projection, attention
normalization, block MLP and output projection process the member batch together.
Each member still owns its own sampler, seed, latent progress, KV view and output
row. Each member uses its own block table to read and write pages in the
Worker's shared backing tensors.
Different activation shapes, schedules or topologies remain serialized, and
Same-Step and remote stream-decode groups remain serialized where their current
protocols cannot safely multiplex members. Output order matches input request
order. Failure visits all created decode jobs and touched owners without
discarding unrelated history.

This is static within-request-batch fusion for compatible members, not dynamic
in-forward admission or intermediate video delivery. CUDA validation on four
A100 ranks confirmed a real B=2 CausVid forward under the default Latest-KV
topology, plus Same-Step and Session flows on the same four ranks.

## Scope and verification

CPU regressions cover shared block and native strided storage views, both real
cache pools, retention through a fresh invocation, publication ownership,
invalid/stale tasks, computation/consumer/history reclamation gates,
transfer-wait retries, chunk boundaries, member row mapping, CausVid batch
equivalence and failure isolation, and StagePool affinity.
Manager regressions also cover MoT prefix publication through the common
lifecycle, AR runner allocation routing, partial CFG-branch initialization
rollback, window and segment history release, shared block-table and Plane reuse,
and retryable NoisyKV release through the Worker history registry.
CPU tests do not validate distributed NCCL ordering, real model quality,
throughput or long-running stability.

[`test_scheduler_reservation.py`](gh-file:tests/diffusion/ar_diffusion/test_scheduler_reservation.py)
checks metadata-driven Worker page tables and verifies AR and NoisyKV tensors
are owned by `diffusion_kv_backend`.
