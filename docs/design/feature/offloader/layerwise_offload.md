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

## Optional static AdaLN residency

`enable_adaln_cache` is a default-off option for ordinary DiT layerwise offload.
Configuration, stage transport and CLI preserve the requested cache limit
and free-memory reserve. The backend selects materialized parameters and
buffers within AdaLN-named DiT modules after loading/quantization; selection
does not depend on attention precision or a device generation.
Selected-block attention specs do not qualify for complete-SDK automatic CPU
binding and are handled without reading complete-backend-only fields.

Cache preparation copies every selected tensor with its recorded dtype and
stride before rebinding any model storage. Budget, memory-query, or copy
failure rolls back cache-owned state and leaves ordinary LO available.
MiniMax-H3's non-block final AdaLN projection weight and scale are excluded
from the cache; the current checkpoint retains the original 101-tensor scope.
Selected tensors are excluded from both sides of the hook ring and from
materialization probes, so a cached tensor cannot hide missing streamed
weights. Other block weights continue to use the original hook protocol.

On disable, streamed weights return to their recorded original devices and
cache-owned tensors return to their original storage. Shutdown also restores
cache-owned storage without materializing all streamed blocks. A startup free-memory
reserve cannot guarantee that arbitrary future requests or VAE execution
will fit; this policy does not provide an automatic generation retry.

## Invariants and limitations

- NPU workers can opt into CPU binding with
  `additional_config.enable_cpu_binding`. The default follows the optional
  `default_npu_cpu_binding` policy when provided by the runtime configuration,
  otherwise workers inherit their CPU allowance. An explicit false preserves
  incoming affinity. Explicit true
  requires successful binding. The local multiprocessing executor narrows its
  launching thread while starting each worker, so the fresh interpreter inherits
  local CPUs before importing Torch. The parent thread is restored after every
  start, including failed starts. Binding also runs before device initialization and
  again before loading, covering existing worker thread pools without
  widening their individual CPU limits. This changes worker CPU placement only;
  cache ownership, tensor layout, restoration and the hook ring are unchanged.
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
