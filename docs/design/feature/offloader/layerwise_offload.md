# Layerwise Offload

Layerwise offload streams transformer blocks through one accelerator. For
commands and model support, see the
[layerwise user guide](../../../user_guide/diffusion/offloader/layerwise_offload.md).

## Hook ring

`LayerWiseOffloadBackend` discovers every streamable block and registers one
`LayerwiseOffloadHook` per block. Hooks form a ring: each hook owns the pinned
host representation of its registered block and a reference to the next block
it must prefetch; the final hook prefetches the first block for the next
denoising iteration.

During initialization, parameters and buffers are grouped by dtype and copied
into contiguous pinned CPU tensors. Original tensor storage is replaced with
an empty or meta placeholder while identity and module structure are retained.
Metadata records names, offsets, shapes, and dtypes for rematerialization.

## Forward lifecycle

For each block:

1. the previous hook's completion event ensures this block is materialized;
2. the copy stream asynchronously allocates and fills the next block's device
   tensors;
3. parameter and buffer storage is rebound to views of those tensors;
4. the current block computes on the normal stream; and
5. its post-forward hook replaces device storage with placeholders after all
   dependent work is safe.

The copy stream waits on the compute stream before reusing storage, and the
compute stream waits on the per-block prefetch event before forward. These
dependencies, not incidental global synchronization, define correctness.

## Topology contract

A DiT declares ordered block-container attributes using
`_layerwise_offload_blocks_attrs` or an `OffloadPlan`. A text encoder declares
its block-list paths through `OffloadPlan.encoder_block_attrs`. Each resolved
item must be an executable `nn.Module`; ordering must match forward execution.
Multiple containers are streamed as separate hook rings.

Non-block state of a selected DiT or text encoder remains device resident.
Unselected components, VAEs, and declared resident modules are not streamed by
this backend.

## Invariants and limitations

- Each offloaded tensor has one pinned host backing store.
- Parameter identity is preserved when storage is rebound.
- Blocks with heterogeneous shapes and dtypes use their recorded metadata;
  implementations must not assume identical blocks.
- The ring is initialized before the first forward so block zero is available.
- This backend uses rank-local host weights. Multi-device compute may remain
  active, but cross-rank weight reconstruction belongs to
  [Distributed Layerwise Offload](distributed_layerwise_offload.md).

Shared selection and lifecycle behavior is defined in the
[CPU Offloading design](README.md).

## Optional low-host-memory loading

The compact configuration accepts `low_cpu_mem_usage: true` for ordinary,
rank-local layerwise text-encoder offload. It is disabled by default. It is
not supported with resident-layer or AllGather transfer policies.

Before ordinary checkpoint loading, declared encoder sources may prepare
flat CPU buffers that already back eligible encoder blocks. Preparation
preserves initialized parameters and persistent and nonpersistent buffers.
Dense CPU tensors with independent storage are eligible; shared storage,
views, lazy tensors, quantized tensors and distributed tensors use the
existing path. Each block allocates and copies all dtype groups before
rebinding; a binding failure restores that block. Previously completed
blocks remain valid owners if a later allocation fails.

During hook initialization, adoption requires the same names, dtype, shape,
stride, pointer offsets and pin policy. A mismatch uses the existing copy
path. The block-side owner is released only after the hook has acquired a
complete host representation. Releasing that owner does not invalidate
remaining tensor views or promise that the host allocator returns cached
pages to the operating system.

For MiniMax-H3, this opt-in also constructs an unoffloaded dense DiT directly
on its target device. Existing final-layout/meta construction remains
unchanged. Filtered/shared/host-weight-plan and online-quantized loads do not
prepare encoder storage. This avoids a redundant post-load host allocation
when adoption succeeds; it does not establish a total process-memory bound.
