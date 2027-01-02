# VAE Patch Parallelism

This document describes how to add **VAE Patch Parallelism** support to a diffusion model.
We use **Qwen-Image** as the reference implementation for decode parallel, and **Wan2.2** for encode parallel.

---

## Table of Contents

- [Overview](#overview)
- [Step-by-Step Implementation (Decode)](#step-by-step-implementation-decode)
- [Encode Parallel Implementation](#encode-parallel-implementation)
- [Automatic image tile batching](#automatic-image-tile-batching)
- [Testing](#testing)
- [Reference Implementations](#reference-implementations)
- [Summary](#summary)

---

## Overview

### What is Vae Patch parallel?

**VAE Patch Parallelism** is an acceleration technique for both **encoding** and **decoding**. Instead of processing the entire tensor at once, the tensor is:

- Split into multiple spatial tiles

- Distributed across multiple ranks

- Encoded/Decoded in parallel

- Merged to reconstruct the final output

This approach:

- Distributes computation across multiple devices

- Reduces peak memory usage per device

- Accelerates encoding/decoding latency

### When to Use Encode vs Decode Parallel

| Operation           | Use Case                     | Example                           |
| ------------------- | ---------------------------- | --------------------------------- |
| **Decode Parallel** | Text-to-Image, Text-to-Video | Latent → Image/Video              |
| **Encode Parallel** | Image-to-Video (I2V)         | Image → Latent (for conditioning) |

### Architecture

We introduce **DistributedVaeExecutor** as the core component responsible for distributed VAE encoding/decoding.

The executor is model-agnostic and accepts three function parameters:

- split – Partition the latent into tiles

- exec – Decode a single tile

- merge – Combine decoded tiles into the final output

#### Execution Flow

- Call split(z) to generate a list of TileTask and a GridSpec

- Dispatch tasks across ranks using workload-based balancing

- Each rank executes exec(task) on its assigned tiles

- Gather decoded tile results to rank 0

- Rank 0 performs merge(...)

- (Optional) Broadcast final result to all ranks

Packing copies decoded tiles into independent communication storage. The executor
releases the original tile references after packing and the packed send buffer
after gathering. Only rank 0 allocates receive buffers; other ranks send their
packed tiles without retaining copies of other ranks' tiles. Gathered storage
remains live through merging because unpacked tiles are views into it.
HCCL retains explicit all-gather with guarded receive allocation: TorchNPU's
gather adapter can otherwise allocate hidden receive buffers outside the
executor's allocation-error agreement.

Wan tile decoding copies each temporal chunk into a preallocated output and
releases the chunk before decoding the next one. Raw values and patch layout are
preserved: blending still precedes unpatchification and clamping. Causal feature
caches remain live between temporal chunks and are cleared when a tile finishes,
including on failure, before packing, gathering, and merging.

This design separates:

- Distributed execution logic

- Model-specific tiling and merging logic

#### Why split / exec / merge is necessary?

The latent tensor cannot be arbitrarily partitioned.

During decoding:

- Each output pixel may depend on neighboring pixels

- The receptive field is model-dependent

Therefore:

- Tiles must include overlap

- Merge must perform blending to avoid seams

## Step-by-Step Implementation (Decode)

### Step 1: Implement DistributedAutoencoderKLQwenImage

`QwenImagePipeline` use `AutoencoderKLQwenImage` for vae, so implement a distributed version:

```python
class DistributedAutoencoderKLQwenImage(AutoencoderKLQwenImage, DistributedVaeMixin):
    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any):
        model = super().from_pretrained(*args, **kwargs)
        model.init_distributed()
        return model
```

**Key points**:

- Inherit both AutoencoderKLQwenImage and DistributedVaeMixin
- Call init_distributed() after loading weights

### Step 2: Implement split/exec/merge

Reuse `AutoencoderKLQwenImage.tiled_decode` logic and divide it into three stages. And we need return tiles with `GridSpec` and `TileTask`:

```python
class GridSpec:
    split_dims: tuple[int, ...]  # Tensor dimensions being split (e.g., (2, 3) for (B, C, H, W))
    grid_shape: tuple[int, ...]  # Tile grid layout (num_rows, num_cols)
    tile_spec: dict = field(default_factory=dict) # Metadata required for merging
    output_dtype: torch.dtype | None = None # Final output dtype
```

```python
class TileTask:
    tile_id: int # task id
    grid_coord: tuple[int, ...]  # Tile position in grid
    tensor: torch.Tensor | list[torch.Tensor]  # The tile tensor
    workload: int | float = 1 # Used for load balancing (e.g., tile area)
```

And tiled base split/exec/merge as follow:

```python
def tile_split(self, z: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
    # mostly copy from AutoencoderKL
    _, _, num_frames, height, width = z.shape
    sample_height = height * self.spatial_compression_ratio
    sample_width = width * self.spatial_compression_ratio

    tile_latent_min_height = self.tile_sample_min_height // self.spatial_compression_ratio
    tile_latent_min_width = self.tile_sample_min_width // self.spatial_compression_ratio
    tile_latent_stride_height = self.tile_sample_stride_height // self.spatial_compression_ratio
    tile_latent_stride_width = self.tile_sample_stride_width // self.spatial_compression_ratio

    blend_height = self.tile_sample_min_height - self.tile_sample_stride_height
    blend_width = self.tile_sample_min_width - self.tile_sample_stride_width

    # Split z into overlapping tiles and decode them separately.
    # The tiles have an overlap to avoid seams between tiles.
    tiletask_list = []
    for i in range(0, height, tile_latent_stride_height):
        for j in range(0, width, tile_latent_stride_width):
            time_list = []
            for k in range(num_frames):
                self._conv_idx = [0]
                tile = z[:, :, k : k + 1, i : i + tile_latent_min_height, j : j + tile_latent_min_width]
                time_list.append(tile)
            tiletask_list.append(
                TileTask(
                    len(tiletask_list),
                    (i // tile_latent_stride_height, j // tile_latent_stride_width),
                    time_list,
                    workload=time_list[0].shape[3] * time_list[0].shape[4],
                )
            )
    tile_spec = {
        "sample_height": sample_height,
        "sample_width": sample_width,
        "blend_height": blend_height,
        "blend_width": blend_width,
    }
    grid_spec = GridSpec(
        split_dims=(3, 4),
        grid_shape=(tiletask_list[-1].grid_coord[0] + 1, tiletask_list[-1].grid_coord[1] + 1),
        tile_spec=tile_spec,
        output_dtype=self.dtype,
    )
    return tiletask_list, grid_spec

def tile_exec(self, task: TileTask) -> torch.Tensor:
    """Decode a single latent tile into RGB space."""
    self.clear_cache()
    time = []
    for k in range(len(task.tensor)):
        self._conv_idx = [0]
        tile = self.post_quant_conv(task.tensor[k])
        decoded = self.decoder(tile, feat_cache=self._feat_map, feat_idx=self._conv_idx)
        time.append(decoded)
    result = torch.cat(time, dim=2)
    return result

def tile_merge(self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec) -> torch.Tensor:
    """Merge decoded tiles into a full image."""
    grid_h, grid_w = grid_spec.grid_shape
    result_rows = []
    self.clear_cache()

    result_rows = []
    for i in range(grid_h):
        result_row = []
        for j in range(grid_w):
            tile = coord_tensor_map[(i, j)]
            if i > 0:
                tile = self.blend_v(coord_tensor_map[(i - 1, j)], tile, grid_spec.tile_spec["blend_height"])
            if j > 0:
                tile = self.blend_h(coord_tensor_map[(i, j - 1)], tile, grid_spec.tile_spec["blend_width"])
            result_row.append(tile[:, :, :, : self.tile_sample_stride_height, : self.tile_sample_stride_width])
        result_rows.append(torch.cat(result_row, dim=-1))
    dec = torch.cat(result_rows, dim=3)[
        :, :, :, : grid_spec.tile_spec["sample_height"], : grid_spec.tile_spec["sample_width"]
    ]
    return dec
```

### Step 3: Override tiled_decode

We need to override tiled_decode, the main logic is:

- check distributed is enabled
- select split/exec/merge
- Invoke self.distributed_executor.execute to decode

```python
def tiled_decode(self, z: torch.Tensor, return_dict: bool = True):
    if not self.is_distributed_enabled():
        return super().tiled_decode(z, return_dict=return_dict)

    logger.info("Decode run with distributed executor")
    result = self.distributed_executor.execute(
        z,
        DistributedOperator(split=self.tile_split, exec=self.tile_exec, merge=self.tile_merge),
        broadcast_result=True,
    )
    if not return_dict:
        return (result,)

    return DecoderOutput(sample=result)
```

`broadcast_result` is set to True or False depending on the model; when enabled, the result will be used even on ranks other than 0.

### Step 4: Modify Pipeline

Change vae model from AutoencoderKLQwenImage to DistributedAutoencoderKLQwenImage

```diff
class YourModelPipeline(nn.Module):
    def __init__(
        self,
        *,
        od_config: OmniDiffusionConfig,
        prefix: str = "",
    ):
        super().__init__()
        ...
-       self.vae = AutoencoderKL.from_pretrained(
-           model, subfolder="vae", local_files_only=local_files_only).to(self.device)
+       self.vae = DistributedAutoencoderKL.from_pretrained(
+           model, subfolder="vae", local_files_only=local_files_only
+       ).to(self.device)
```

## Encode Parallel Implementation

For models that require VAE encoding (e.g., Image-to-Video), you can also parallelize the encode operation. We use **Wan2.2** as the reference implementation.

### Step 1: Implement encode_tile_split

Similar to decode, split the input tensor into tiles. Key considerations:

- **Patchify handling**: If the model uses `patch_size`, scale tile parameters accordingly
- **Temporal chunking**: Video VAEs may have temporal compression (e.g., 4x)

```python
def encode_tile_split(self, x: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
    _, _, num_frames, height, width = x.shape
    encode_spatial_compression_ratio = self.spatial_compression_ratio

    # Scale tile parameters for patchified coordinate system
    tile_sample_min_height = self.tile_sample_min_height
    tile_sample_min_width = self.tile_sample_min_width
    tile_sample_stride_height = self.tile_sample_stride_height
    tile_sample_stride_width = self.tile_sample_stride_width

    if self.config.patch_size is not None:
        # When input is patchified, scale tile parameters accordingly
        encode_spatial_compression_ratio = self.spatial_compression_ratio // self.config.patch_size
        tile_sample_min_height = tile_sample_min_height // self.config.patch_size
        tile_sample_min_width = tile_sample_min_width // self.config.patch_size
        tile_sample_stride_height = tile_sample_stride_height // self.config.patch_size
        tile_sample_stride_width = tile_sample_stride_width // self.config.patch_size

    latent_height = height // encode_spatial_compression_ratio
    latent_width = width // encode_spatial_compression_ratio

    tile_latent_min_height = tile_sample_min_height // encode_spatial_compression_ratio
    tile_latent_min_width = tile_sample_min_width // encode_spatial_compression_ratio
    tile_latent_stride_height = tile_sample_stride_height // encode_spatial_compression_ratio
    tile_latent_stride_width = tile_sample_stride_width // encode_spatial_compression_ratio

    blend_height = tile_latent_min_height - tile_latent_stride_height
    blend_width = tile_latent_min_width - tile_latent_stride_width

    tiletask_list = []
    # Use temporal compression ratio from config instead of hardcoding
    temporal_compression = self.config.scale_factor_temporal

    for i in range(0, height, tile_sample_stride_height):
        for j in range(0, width, tile_sample_stride_width):
            time_list = []
            frame_range = 1 + (num_frames - 1) // temporal_compression
            for k in range(frame_range):
                if k == 0:
                    tile = x[:, :, :1, i : i + tile_sample_min_height, j : j + tile_sample_min_width]
                else:
                    tile = x[
                        :, :,
                        1 + temporal_compression * (k - 1) : 1 + temporal_compression * k,
                        i : i + tile_sample_min_height,
                        j : j + tile_sample_min_width,
                    ]
                time_list.append(tile)
            tiletask_list.append(
                TileTask(len(tiletask_list), (i // tile_sample_stride_height, j // tile_sample_stride_width),
                         time_list, workload=time_list[0].shape[3] * time_list[0].shape[4])
            )

    grid_spec = GridSpec(
        split_dims=(3, 4),
        grid_shape=(tiletask_list[-1].grid_coord[0] + 1, tiletask_list[-1].grid_coord[1] + 1),
        tile_spec={
            "latent_height": latent_height, "latent_width": latent_width,
            "blend_height": blend_height, "blend_width": blend_width,
            "tile_latent_stride_height": tile_latent_stride_height,
            "tile_latent_stride_width": tile_latent_stride_width,
        },
        output_dtype=self.dtype,
    )
    return tiletask_list, grid_spec
```

### Step 2: Implement encode_tile_exec

```python
def encode_tile_exec(self, task: TileTask) -> torch.Tensor:
    """Encode a single sample tile into latent space."""
    self.clear_cache()
    time = []
    for k, tile in enumerate(task.tensor):
        self._enc_conv_idx = [0]
        encoded = self.encoder(tile, feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx)
        encoded = self.quant_conv(encoded)
        time.append(encoded)
    result = torch.cat(time, dim=2)
    self.clear_cache()
    return result
```

### Step 3: Implement encode_tile_merge

```python
def encode_tile_merge(
    self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec
) -> torch.Tensor:
    """Merge encoded tiles into a full latent tensor."""
    grid_h, grid_w = grid_spec.grid_shape
    result_rows = []
    for i in range(grid_h):
        result_row = []
        for j in range(grid_w):
            tile = coord_tensor_map[(i, j)]
            if i > 0:
                tile = self.blend_v(coord_tensor_map[(i - 1, j)], tile, grid_spec.tile_spec["blend_height"])
            if j > 0:
                tile = self.blend_h(coord_tensor_map[(i, j - 1)], tile, grid_spec.tile_spec["blend_width"])
            result_row.append(tile[:, :, :,
                : grid_spec.tile_spec["tile_latent_stride_height"],
                : grid_spec.tile_spec["tile_latent_stride_width"]])
        result_rows.append(torch.cat(result_row, dim=-1))

    enc = torch.cat(result_rows, dim=3)[
        :, :, :, : grid_spec.tile_spec["latent_height"], : grid_spec.tile_spec["latent_width"]
    ]
    return enc
```

### Step 4: Override tiled_encode method

Override `tiled_encode` instead of `encode`. The parent's `_encode()` handles patchify before calling `tiled_encode()`, so input `x` is already patchified.

```python
def tiled_encode(self, x: torch.Tensor) -> torch.Tensor:
    """
    Encode using distributed VAE executor.

    Note: x is already patchified by parent's _encode() before calling this method.
    """
    if not self.is_distributed_enabled():
        return super().tiled_encode(x)

    self.clear_cache()
    result = self.distributed_executor.execute(
        x,
        DistributedOperator(
            split=self.encode_tile_split,
            exec=self.encode_tile_exec,
            merge=self.encode_tile_merge,
        ),
        broadcast_result=True,  # Latents needed by all ranks for diffusion
    )
    self.clear_cache()
    return result
```

**Key differences from decode parallel:**

| Aspect | Decode Parallel | Encode Parallel |
| -------- | ----------------- | ----------------- |
| `broadcast_result` | Often `False` (only rank 0 needs output) | `True` (all ranks need latents for diffusion) |
| Patchify | Applied in merge (unpatchify) | Handled by parent `_encode()` before `tiled_encode()` |
| Temporal chunking | Frame-by-frame | Chunk-based (e.g., 1 + 4n frames) |

## Automatic image tile batching

Tiling alone keeps native execution and skips runner preparation. This also
applies when tile parallelism enables tiling implicitly. With `--vae-use-tiling`,
the following options work independently on supported image VAEs.

- `--vae-tile-auto-batch` groups compatible tiles for eager execution.
- `--vae-tile-graph` alone replays one tile at a time (K=1).
- Set both flags to request graph replay for automatically sized batches.

If the backend lacks graph support, graph-only requests keep native tiling.
With both flags enabled, batching continues in eager mode.

With auto batching, the Worker selects a batch size per compatible group within its memory budget.
Batching can increase peak memory and latency. Measure both on your workload
before enabling it. VAEs without batching support keep native tiling.

For a VAE using `DistributedVaeMixin`, enable `supports_tile_batch_decode` or
`supports_tile_batch_encode` only for independent, stateless image tiles with
resident weights. The default layout is `[B, C, 1, H, W]`. Set
`tile_input_ndim = 4` for `[B, C, H, W]`. Both keep their layout through replay.

Call `execute_tiled_decode(z, native)` or `execute_tiled_encode(x, native)`
from the tiled path. Pass the original bound method as `native` for local
fallback. The mixin reuses `tile_split`, `tile_exec`, `tile_merge` and their
`encode_tile_*` counterparts. Native dispatch uses the model's single-tile callback. Every prepared batch,
including a single tile or tail, enters the runner through `exec_many`. Override `decode_tile_batch` or
`encode_tile_batch` for extra steps such as a post-quantization convolution.
Override `tile_batch_input` to normalize image views or return `None` to
preserve native processing for ineligible requests.

The Worker builds calibration inputs lazily. Decode derives the spatial factor
from `ffactor_spatial` or one downsampling per transition in `block_out_channels`.
For other compression rules, supply
`build_tile_example(operation, h, w, *, device, dtype)` returning one tensor
for the standard split and rank assignment. The profile supplies height and width
in pixels. Override `tile_input_dtype` for nonstandard input types.

Hunyuan prepares decode before conditioning-image encode under a shared budget.
Its encoder restores the expanded temporal view after packing.
Temporal sequences, posterior sampling, blending and collectives stay outside
the graph. Models with mutable caches must qualify their own adapter.

After loading weights, the Worker drains submissions and asynchronous copies.
The default budget reserves 1 GiB for the pipeline and includes 1 GiB of peak
headroom per operation. Preparation uses a 1024 x 1024 image unless both
`diffusion_kv_profile_height` and `diffusion_kv_profile_width` are supplied.
Each rank uses the same assignment as serving. Auto screens candidates using
a singleton measurement before probing full and tail batches. If a full-batch
probe runs out of memory, the runner releases temporary tensors, synchronizes,
and clears unused accelerator cache before trying half the size. It then searches
upward for the largest feasible batch. Tail costs can vary with the remainder,
so a budget rejection alone does not rule out larger batches. Earlier groups
keep their limits while later groups have space reserved for K=1.
This is a conservative capacity estimate for prepared examples, not a latency
search or a hard bound on larger requests. Capture costs are checked again
and the larger estimate is charged before preparing another operation.

The local planner groups tensors by shape, strides, dtype and device. It packs
one batch at a time and preserves real edge shapes and original batch extents.
All forwards use the caller stream. Only full batches create graphs, including
groups whose full size is one. A measured tail reuses a matching full-batch
graph or runs eagerly. The budget reserves room for the largest eager tail
alongside resident graphs. Each graph owns one static input and output.
The runner copies outputs before reuse. Before packing, the runner
checks all local group counts and batch extents against the prepared profile.
A profile miss routes the entire local request through single-tile eager execution
without graph replay, profiling or capture.
Weight changes invalidate prepared resources. Until preparation runs again,
replay is disabled. Failed preparation can fall back to native tiling only after
successful cleanup. If cleanup fails, the affected operation rejects tiled
inference, including native fallback. Distributed ranks report this failure
before gathering tiles. A weight update cannot start during sleep or wake-up
and only releases the gate it acquired. Errors during inference propagate to the caller.

If no runner survives preparation, successful cleanup removes the tile runtime
so native inference skips the submission gate. During sleep, all ranks share
local results or errors in one collective. Rank zero sums the freed bytes
only if every rank succeeds. Wake also waits for every rank to report its
outcome. If one rank fails, rank zero returns an error so the frontend
keeps the pending tags for retry. During level-two sleep, the allocator
can discard weights before it raises. If any rank enters the allocator,
the error acknowledgement flags possible weight loss and the frontend
blocks ordinary wake-up. If all ranks fail before that point, ordinary
wake-up remains available. An explicit retained-weights result is sent
only after the rank gather succeeds. If that gather fails, the
acknowledgement omits the discard flag and the frontend treats the
outcome as unknown. Cancelling the caller leaves the level-two
sleep RPC running. The frontend rejects ordinary wake-up until every
stage confirms it retained its weights. Missing replies and transport
errors keep wake-up blocked. Each sleep or pause advances the admission
epoch. If a newer transition starts while a wake RPC is pending, the old
wake raises before clearing tags or waking another stage. A wake that
has already finished its RPCs cannot reopen admission during a later pause.

When a worker wakes in stages, tile preparation waits for both the weights
and any sleeping paged KV cache. A weight commit between wakes also waits
for the remaining pool. The worker measures free memory after restoration,
so the tile budget excludes memory needed to remap KV pages. Level-two
sleep requires a successful weight commit before preparation can resume.

A broadcast wake can include weight tags from another stage. If the DiT
worker has no sleeping pools, it drains outstanding work and acknowledges
the wake without invalidating its prepared encode and decode runners.

## Testing

Verify numerical consistency between:

- vae_patch_parallel_size = 1
- vae_patch_parallel_size = N

Example:

```python
torch.allclose(output_1, output_n, atol=1e-5)
```

Testing requirements:

- Fix random seed
- Use identical tiling strategy

```python
m = Omni(
        model=model_name,
        vae_use_tiling=True,
        parallel_config=DiffusionParallelConfig(
            tensor_parallel_size=2,
            vae_patch_parallel_size=1, # or 2
        ),
    )
```

For tile parallelism, a requested size larger than the DiT world size is capped
at that world size. Spatial-shard modes have model-specific validation described
below.

## Reference Implementations

Complete examples in the codebase:

| Model | Path | Decode Parallel | Encode Parallel | Spatial-Shard Decode |
| ------- | ------ | ----------------- | ----------------- | -------------------- |
| **MAGI-2** | `vllm_omni/diffusion/models/magi2/{vae_parallel,turbo_vae}.py` | ✅ (owner merges temporal Turbo tiles and repeats the last frame only at 25 fps) | ✅ (Wan visual inputs) | ❌ |
| **Z-Image** | `vllm_omni/diffusion/distributed/autoencoders/autoencoder_kl.py` | ✅ | ❌ | ❌ |
| **Wan2.2** | `vllm_omni/diffusion/distributed/autoencoders/autoencoder_kl_wan.py` | ✅ | ✅ | ✅ |
| **Qwen-Image** | `vllm_omni/diffusion/distributed/autoencoders/autoencoder_kl_qwenimage.py` | ✅ | ❌ | ✅ (Ming-Image validated) |
| **FLUX.2-dev** | `vllm_omni/diffusion/distributed/autoencoders/autoencoder_kl_flux2.py` | ✅ | ✅ | ❌ |

### MAGI-2 reference encoding

`magi2_reference_parallel_size` (RP) distributes media slots within one
request. Each owner leads a group of `magi2_vae_encoder_parallel_size`
(VE) adjacent ranks. Both values default to one and are independent of
`vae_patch_parallel_size`, which controls Turbo decode. Require VE to divide
TP × SP, RP × VE to fit within it, and one request replica.

The group leader prepares the visual input. Wan encoding uses overlapping
spatial strips for stills and overlapping causal chunks for video. Crop
the duplicated prefix activations and merge before global attention. The
world-wide VAE executor cannot schedule different inputs independently
inside multiple VE subgroups, so the model uses a subgroup exchange with
the same split, execute and merge boundaries. A local preprocessing failure
is agreed within its group before the pixel collective. All workers agree
on encoding errors before exchanging the resulting tensors.

The prompt retains the original group order. Keep the first frame separate,
rebuild per-modality lists in slot order, and propagate audio parent indices
independently of which worker encoded each clip. Non-output workers release
unused Wan and waveform decoder weights before device staging.

---

## Spatially-Sharded Decode and Encode (Wan and Qwen-Image)

The tile-parallel executor above assigns independent spatial **tiles** to ranks. The Wan and Qwen-Image VAEs additionally support a **spatially-sharded** backend, selected through `DiffusionParallelConfig.vae_parallel_mode` (`"spatial_shard_height"` or `"spatial_shard_width"`; default is `"tile"`). Wan shards both decode and encode; Qwen-Image shards decode only.

### How it differs from tile parallel

| Aspect | Tile parallel (`"tile"`) | Spatially-sharded (`"spatial_shard_height"`/`"spatial_shard_width"`) |
| -------- | -------------------------- | ----------------------------------------------- |
| Unit of work | Independent overlapping tiles | A single global feature map sharded along H or W |
| Cross-rank communication | Gather tiles to rank 0, stitch + blend | Per-conv **halo exchange** of boundary rows/cols (P2P; one all-gather on XPU, where XCCL point-to-point latency dominates) |
| Output assembly | Blend overlapping tiles | Decode: all-gather shards and trim padding (Wan keeps rank 0 only, matching `broadcast_result=False`; Qwen-Image keeps the full output on every rank via `dst=None`, matching `broadcast_result=True`). Wan encode: all-gather on every rank |
| Scope | Decode + encode | Wan: decode + encode (encode only for stride-aligned shapes); Qwen-Image: decode only |

Spatial-shard decode swaps the decoder's spatial convolutions/padding for halo-exchanging variants (`WanDistConv2d`, `WanDistCausalConv3d`, `WanDistZeroPad2d`) so each rank only holds a shard of the activations but still sees the correct receptive field at shard boundaries. Implementation lives in `vllm_omni/diffusion/distributed/autoencoders/wan_spatial_shard.py`.

On Wan, with the fast path installed, eligible BF16 channels-last upsampling assembles
the padded convolution input directly, then uses the same halo exchange and
output masking as ordinary spatial Conv2d. Eligible spatial 1x1 shortcuts defer
bias to residual addition while preserving BF16 rounding and invalid-tail
masking. These fusions need no additional flag; see the
[Wan VAE fast-path guide](../../user_guide/diffusion/vae_fast_path.md). Qwen-Image
multi-rank spatial-shard decode does not currently bind the decoder fast path: the
fast-path installer defers installation only when `vae_patch_parallel_size > 1`, so
single-rank spatial decode still runs with the fast path bound to the decoder.

### Wiring

`vae_parallel_mode` flows through the same path as `vae_patch_parallel_size`:

```text
serve.py (--vae-parallel-mode) / OmniEngineArgs
  -> DiffusionParallelConfig.vae_parallel_mode
  -> registry.py: model.vae.set_parallel_size(vae_pp_size, mode=...)
  -> DistributedVaeExecutor.parallel_mode
  -> DistributedAutoencoderKLWan._decode / _encode dispatch (before the native-tiling check)
  -> DistributedAutoencoderKLQwenImage decode dispatch
```

`DistributedAutoencoderKLWan._spatial_shard_decode_enabled()` gates the path: it requires distributed decode to be enabled, a 5D latent, and `vae_patch_parallel_size == DiT group size`. Otherwise it logs a warning and falls back to tile-parallel decode.

`_spatial_shard_encode_enabled()` gates encode the same way and additionally requires the split extent to be divisible by `world_size * 2**downsamples`, so every shard stays even before each stride-2 convolution and needs no padding; it also stands aside when the Wan encoder fast path is installed. Otherwise encode takes the regular path (tile-parallel when `use_tiling` is set).

`DistributedAutoencoderKLQwenImage._decode()` dispatches explicit spatial modes
to `_spatial_decode()` even below the tile threshold. Its adapter in
`qwen_spatial_shard.py` reuses the halo-exchange primitives from
`wan_spatial_shard.py` and gathers the full feature map for global attention.
Unlike Wan, a parallel-size/executor-group mismatch raises `ValueError` rather
than falling back to tiles. Multiple ranks require distributed initialization
and an explicit executor group. Without distributed initialization, size one
runs full, non-tiled decode without installing the spatial wrappers.

The shared Qwen VAE class intentionally exposes this opt-in mode to Ming-Image,
Qwen-Image, Krea2, and Anima. Real-checkpoint validation currently covers
Ming-Image; the other pipelines remain unvalidated on this path.

### Notes

- After a Qwen multi-rank spatial decode, changing direction, process group, parallel size, or returning to tile mode requires a fresh VAE instance.
- Model initialization rejects Qwen multi-rank spatial decode with rank-local DP concurrency because every spatial shard must belong to the same request.
- Qwen spatial decode synchronizes caller-side latent preparation across every pipeline that loads `DistributedAutoencoderKLQwenImage` (Ming-Image, Qwen-Image, Krea2, and Anima; Qwen-Image Edit/EditPlus/Layered use non-distributed `AutoencoderKLQwenImage`), installation, and post-quantization preparation errors before entering the decoder. A multi-rank installation failure or failure inside the decoder is fatal: MP and Ray workers exit, and the executor's worker monitor shuts down the group. Restart the engine before submitting more requests; request-level recovery cannot safely reuse a partially patched decoder or a group whose peers may be blocked in halo or attention communication. Preparation errors before or after installation remain recoverable.
- Qwen checkpoint correctness is covered by `tests/diffusion/distributed/test_qwen_spatial_shard_correctness.py` for both split directions (multi-GPU, `full_model` + `cards_2`).
- The decoder is patched **in place** the first time spatial-shard decode runs and is bound to a single split dimension for the lifetime of the VAE instance.
- Encode runs on a parameter-sharing copy of the encoder kept outside the module tree, so `state_dict` is unchanged and the original encoder still serves the tile fallback.
- Numerical correctness vs. single-GPU decode/encode is covered by `tests/diffusion/distributed/test_wan_spatial_shard.py::test_spatial_shard_decode_matches_reference` and `::test_spatial_shard_encode_matches_untiled_reference` (multi-GPU, nightly `full_model` + `cards_2`), and for encode on CPU by `::test_spatial_shard_encode_matches_untiled_encode`.

---

## Summary

Adding VAE Patch Parallel support to diffusion model:

1. **Implement Distributed VAE** - Inherit from base VAE class and `DistributedVaeMixin`
2. **Decode Parallel** - Refactor `tiled_decode` into `tile_split`/`tile_exec`/`tile_merge`
3. **Encode Parallel** (optional) - Implement `encode_tile_split`/`encode_tile_exec`/`encode_tile_merge` for I2V models
4. **Change VAE model in pipeline** - Use the distributed version
5. **Test** - Verify numerical consistency with `vae_patch_parallel_size=1` vs `N`
