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

The experiment tests small-first two-group partitions (up to sixteen,
for at most thirty-two rank-local heads). A wave estimate orders candidates but never
selects the winner. After one native lead call, three rotating/reversed
native-and-candidate cycles execute in real layers (28 calls for sixteen heads).
Selection requires three valid rotations and positive paired gains in all three;
insufficient or noisy samples keep native attention. All candidates share one symmetric
allocation, peer mapping, streams and flags. Their packed views and staging
launchers are prepared before measurement. The resource owner can reuse the last
prepared geometry. Complete, agreed decisions survive requests with the same
execution signature. Workspace growth invalidates views of the old allocation.
Frozen decisions retain no trial events and perform no further exploration.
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

Sample collection performs no per-layer host synchronization and no per-step
object collective. Completed events populate one CPU tensor, reduced with MAX
asynchronously on a dedicated Gloo group. Every rank commits at the same fixed
component boundary immediately following sampling, without an extra native step.
That boundary waits if events or reduction are late; this cost is not claimed to
be zero. Missing/starved observations invalidate the whole rotation. Insufficient
confidence keeps native attention. An incomplete set of valid rotations permits
one bounded retry on later real layers, then falls back to native; a later request
can retry a low-confidence result. Request teardown drains complete submitted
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
