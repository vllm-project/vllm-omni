---
title: Diffusion Parallelism
kind: module
status: draft
owners:
  - "@princepride"
  - "@yuanheng-zhao"
  - "@xuechendi"
  - "@Bounty-hunter"
primary_code_paths:
  - vllm_omni/diffusion/distributed/**
  - vllm_omni/diffusion/attention/parallel/**
related_code_paths:
  - vllm_omni/distributed/**
  - vllm_omni/config/composable_parallel/**
depends_on:
  - diffusion_runtime.md
  - ../vllm_omni_config.md
validation_paths:
  - tests/diffusion/distributed/**
  - tests/diffusion/attention/**
upstream_refs:
  - torch.distributed
last_reviewed: 2026-07-16
---

# Diffusion parallelism

Parallelism owns diffusion rank topology, process groups, tensor and sequence
sharding, collectives, and distributed execution.

## Candidate invariants

### PARALLEL-INV-001: Topology has one source of truth

**Rule:** Rank coordinates, group membership, and parallel dimensions MUST be
derived from validated configuration.

### PARALLEL-INV-002: Sharding contracts are explicit

**Rule:** Every distributed boundary MUST define tensor shape, sharded
dimension, placement, dtype, producer, and consumer.

### PARALLEL-INV-003: Collectives are symmetric

**Rule:** Process-group members MUST invoke compatible collectives in the same
logical order.

### PARALLEL-INV-004: Single-rank behavior remains valid

**Rule:** Distributed implementations SHOULD preserve a supported single-rank
path without distributed initialization.

### Adaptive head overlap

The strict Ulysses `auto` setting shares one policy across a DiT component. Each worker learns from the
component's real attention calls. New layouts and head partitions must agree across SP ranks before
allocating symmetric buffers. The communication stream moves subsequent head groups and returns completed
remote rows while the compute stream runs attention. Keep K/V in canonical sequence order when permuting
query rows. Join all peer writes before returning. A caller that consumes the result on the same stream before the next
attention can borrow the workspace. Other adaptive callers receive an owned tensor. Read trial events only after they
complete and agree at a component boundary. Graph preparation consumes frozen decisions.

After an agreed recoverable preparation failure, every rank drains already
submitted sample batches, synchronizes and retires that component's workspace
and routes. Partial batches are discarded without a new collective. The rest
of the current request stays native; the next real request may rebuild a fresh
pool. Keeping a successfully grown allocation on only some ranks would make
later rendezvous and cache discovery disagree.

In eager execution, a peer's OUT publication follows all its attention reads,
which waited for every IN from this rank. Waiting for peer OUT therefore also
completes this rank's outgoing inputs, without a separate input event join.
Capture retains that local event edge: a cross-device memory signal does not
join a forked stream in the local CUDA graph's dependency structure.

The experiment tests the least and most balanced minimum-wave head pairs and at most two
wave-efficient three-group partitions (up to four candidates,
for at most thirty-two rank-local heads). One three-group candidate keeps equal edges.
The other may combine the two edge sizes into a longer leading group and a shorter
final group, without increasing its estimated wave cost or the trial count. This can
cover more of the following Q/K/V input while exposing less final return traffic.
A wave estimate generates candidates but never
selects the winner. Six rotating/reversed rounds of native-and-candidate pairs execute
in real layers. When a component has enough layers for one complete cycle,
cycles stay within its boundary and spare native layers supply launch lead.
Each candidate uses an adjacent native call of the same execution signature;
pair order reverses across rounds. A single drifting native observation is
never shared by every candidate in a round. Each layer still executes once.
The observed layer count further limits candidates to leave at least a full
native cycle of lead when possible. Rare layouts can sample across later visits.
Selection requires six valid rotations and positive paired gains in at least five;
insufficient or noisy samples keep native attention. All candidates share one symmetric
allocation, peer mapping, streams and flags. Their packed views and staging
launchers are prepared before measurement. Frozen decisions reuse their selected
plans; no second plan/timer cache retains discarded trial resources.
Complete, agreed decisions survive requests with the same
execution signature. Workspace growth invalidates views of the old allocation.
Allocation keeps at most 6.25% spare capacity, capped at 16 MiB, so small prompt
length increases do not repeatedly synchronize and reconnect the workspace.
The bounded request-scoped cache recycles completed eager entries in component
use order; pending trials stay resident. Graph policies keep their existing fixed
resource lifetime. When protected entries fill the cache, unknown layouts retain
native attention. No observation is transferred between different signatures.
Frozen decisions retain no trial events and perform no further exploration.
During those same sampled core calls, two thread-CPU timestamps measure submission
work. Existing event pairs also delimit a shared real-layer execution window;
separate component visits contribute separate spans. Paired core differences predict
the CPU and GPU costs of each partition in this common context. Selection additionally
requires the maximum of these resource costs to improve by the existing five-microsecond
floor per core. CPU and GPU time are never added. The existing CPU MAX report carries
these observations, so ranks apply the same guard without an extra collective, event,
forward or layer synchronization. Confirmation must pass the guard on its current
batch as well. Frozen calls read neither CPU clock. This is a throughput estimate,
not an end-to-end non-regression guarantee: cold work, frequency and contention can
change after observation. First-use CPU timing has a small one-time cost.
Six observations retain the 80% positive-pair guard while tolerating one outlier;
with only three samples that guard requires unanimity, and a cold or contended
native core can dominate the paired MAD. Selection retains the absolute saving
floor and paired-MAD guard. A fixed percentage of the entire core is not used:
on compute-heavy video, it can exceed half the communication budget by itself.
At equal estimated wave cost, limited candidate budgets retain both two- and
three-group pipelines; endpoint estimates cannot exclude a competing depth.
If no candidate passes but at least five of six pairs favor one, nominate only
the strongest positive candidate for one confirmation batch on later real layers.
Average corresponding reversed-order pairs from the two batches and apply the
same saving, MAD and positive-pair guards. This reuses twelve existing timing
event pairs after their observations and collective complete; it adds no GPU allocation,
probe forward or per-layer synchronization. Failed confirmation freezes native
attention. First-use exploration can take another natural component call.
Canonical packed FA3 layouts prepare cumulative-length metadata and contiguous
group outputs once. Prepared packed and piecewise image calls also bind their
workspace views once, avoiding per-layer flatten/slice views. Packed calls retain
one KV reduction per head so small exploratory groups do not change the
full-head reduction order. Native dispatchers can choose other reductions on
unverified layouts; this does not promise universal bitwise equivalence.
Earlier groups' local output
copies use the existing return stream and join; the final local copy remains
parallel to the final remote return. This adds no streams or completion events.
Local copies can still consume SMs or bandwidth; concurrent issue does not imply
that their cost is completely hidden.
Canonical packed FA3 on SP2 writes each rank's head columns directly into a
shared full-query output table. Peer returns fill disjoint columns of the
consumer's row region. This removes local output copies and the separate FA3
scratch, with no additional events, transfers or rendezvous. The larger symmetric
table replaces the previous symmetric output plus scratch at the same total
buffer size on SP2. Other topologies and prefix layouts keep the existing output
path. Selection still compares the complete current core with native attention.
An explicit model contract may exclude final-output-head selectors from the
component routing key when they cannot affect attention layouts or layer order.
H3's `pdd_step` uses this contract; CUDA graph keys still retain the selector.
Actual Q/K/V, packed valid lengths and mask semantics remain distinct.
Staging row counts and launch-region boundaries are runtime arguments, so a
different prompt length reuses compiled code for the same head partition and
strides. Widths stay specialized; crossing the 32-bit indexing limit selects a
separate wide-index variant. Workspace growth can still require reconnection.

An agreed, homogeneous layer group retains its ordered layer names and layout
structure. For unseen geometry, its first real layer confirms the actual Q/KV
signature across ranks, including prefix lengths, before preparing candidates
and sampling the remaining layers in that same component call. Ineligible peers
participate with an empty proposal; disagreement retains whole-component native
discovery. A known component signature reuses validated routes, with local shape,
stride and metadata checks at each core. Unseen or heterogeneous groups use the
full discovery pass. Sampling can span components and requests when a layout
appears only once per request. No extra model forward is executed for sampling.
Alternating prefix-prefill and cached-step families can reuse a previously agreed
homogeneous route with exactly the same ordered layers. This scans the existing
route cache only during new-geometry discovery; it never reuses another layout's
timings or choice, and retains the same current-signature peer vote.

Sample collection performs no per-layer host synchronization and no per-step
object collective. Completed events populate one CPU tensor, reduced with MAX
asynchronously on a dedicated Gloo group. Every rank commits at the same fixed
component boundary immediately following sampling, without an extra native step.
That boundary waits if events or reduction are late; this cost is not claimed to
be zero. Launch lead is checked at the start marker, before submitting the core;
starting GPU execution during submission does not invalidate a queued observation.
Missing/starved observations invalidate the whole rotation. Insufficient
confidence keeps native attention. An incomplete set of valid rotations permits
one bounded retry on later real layers, then freezes native fallback across
requests too. Request teardown drains complete submitted
batches. First-use allocation, compilation, event recording and slow trial
candidates have a one-time latency cost, even without extra model forwards.

Replicated nonempty query prefixes retain the backend's original piecewise
causal/full spans. Their output heads return to every rank alongside the local
image-query output. Query-prefix and KV-prefix lengths are distinct layout
fields. Neither a mask nor prefix-cache semantics may be simplified to admit
an unsupported layout.

For a front prefix whose queries attend only replicated KV, its original
head-complete FA3 segment calls run during image-input communication. Only the
final full image-query span is split. This preserves the native split-K choice
for short prefix segments and avoids doubling their kernel calls and tile waves.
Segment lengths and one shared output slot are prepared once per geometry; image
groups write disjoint head views of that slot. Prefix Q needs no extra staging.
Image calls keep unsplit FA3 reductions; bitwise equivalence to an automatic
native dispatcher additionally depends on its split-K choice. Unsupported
prefix dependencies or backends keep native attention.

Eager exchanges publish cyclic uint32 epochs without clearing consumed flags.
READY publication and compute-stream IN/OUT joins batch peer operations where
the driver supports them. Input streams still wait for peer READY, and return
waits for all input and output transfers. System-scope publication fences remain
enabled. Captured graphs retain the replay-safe immediate/reset protocol in a
separate flag region; their flags never satisfy an eager epoch wait.

This prototype is activated only by full-request runner execution. Stepwise calls
outside that scope remain native. Automatic trials run eager rather
than replaying a graph with a different choice. The tested Qwen
configuration already uses eager execution. Query rows are never subdivided.

## Safe-change guide

Test topology validation, single-rank execution, affected parallel modes,
combined modes, invalid shapes, and orderly teardown.
