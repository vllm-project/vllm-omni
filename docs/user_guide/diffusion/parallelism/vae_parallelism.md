# VAE Parallelism Guide

## Table of Content

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Example Script](#example-script)
- [Configuration Parameters](#configuration-parameters)
- [Batch Parallel Decode](#batch-parallel-decode)
- [Spatially-Sharded Decode (Wan and Qwen-Image)](#spatially-sharded-decode-wan-and-qwen-image)
- [Distributed Encode Split (Wan)](#distributed-encode-split-wan)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)
- [Summary](#summary)

---

## Overview

VAE parallelism distributes VAE (Variational AutoEncoder) decode/encode work across multiple GPUs. This guide covers patch/tile parallelism, batch parallel decode for image VAEs, and Wan spatial-shard decode. Patch/tile parallelism divides images into spatial regions; batch parallel decode assigns complete images to ranks.

This is particularly useful for:

- **High-resolution image generation** where VAE decode can become a memory bottleneck
- **Memory-constrained environments** where the VAE decode activation peak exceeds available VRAM
- **Multi-GPU setups** where you want to leverage distributed resources for the VAE stage

See supported models list in [Supported Models](../../diffusion_features.md#supported-models).

VAE patch parallelism uses two strategies based on image size:

| Strategy         | Use Case                           | How It Works                                                                                               | Overlap Handling                                                                            | Output Quality                                                                                                          |
| ---------------- | ---------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| **Tiled Decode** | Large images (triggers VAE tiling) | Distributes existing VAE tiling computation across ranks. Each rank decodes a subset of overlapping tiles. | Uses VAE's native `blend_v` and `blend_h` functions to seamlessly merge overlapping regions | Bit-identical to single-GPU tiling (Wan `--vae-tile-per-rank` is not, see [below](#per-rank-tiles-and-crop-decode-wan)) |
| **Patch Decode** | Small images (no VAE tiling)       | Splits latent into spatial patches with halos. Each rank decodes one patch with boundary context.          | Halo regions provide edge context; core regions are directly stitched without blending      | Near-identical (diff < 0.5%, visually imperceptible)                                                                    |

VAE Patch Parallelism **reuses the DiT process group** (`dit_group`) and does not initialize a separate ProcessGroup. This means:

- **Shared ranks**: VAE patch parallelism uses the same GPU ranks as DiT parallelism (Tensor Parallel, Sequence Parallel, etc.)
- **Combined usage**: VAE patch parallelism is typically used together with other parallelism methods
- **Configuration alignment**: The `vae_patch_parallel_size` should be no greater than the size of your DiT process group

---

## Quick Start

### Basic Usage

Simplest working example:

```python
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.diffusion.data import DiffusionParallelConfig

# TP=2 for DiT, VAE patch parallel also uses these 2 GPUs
omni = Omni(
    model="Tongyi-MAI/Z-Image-Turbo",
    parallel_config=DiffusionParallelConfig(
        tensor_parallel_size=2,          # Enable tensor parallelism for DiT
        vae_patch_parallel_size=2,       # Enable VAE patch parallelism
    ),
    vae_use_tiling=True,  # Required for VAE patch parallelism
)

outputs = omni.generate(
    "a futuristic city at sunset, high resolution, 8k",
    OmniDiffusionSamplingParams(
        num_inference_steps=9,
        height=1152,  # High resolution benefits from VAE patch parallel
        width=1152,
    ),
)
```

---

## Example Script

### Offline Inference

Use Python script under `examples/offline_inference/text_to_image/`:

```bash
# Text-to-Image with Z-Image
python examples/offline_inference/text_to_image/text_to_image.py \
    --model Tongyi-MAI/Z-Image-Turbo \
    --prompt "a futuristic city at sunset" \
    --height 1152 \
    --width 1152 \
    --tensor-parallel-size 2 \
    --vae-patch-parallel-size 2 \
    --vae-use-tiling
```

### Online Serving

You can enable VAE patch parallelism in online serving via `--vae-patch-parallel-size`:

```bash
# Text-to-Image with Z-Image, TP=2 + VAE patch parallel=2
vllm serve Tongyi-MAI/Z-Image-Turbo --omni --port 8091 \
    --tensor-parallel-size 2 \
    --vae-patch-parallel-size 2 \
    --vae-use-tiling
```

---

## Configuration Parameters

In `DiffusionParallelConfig`:

| Parameter                 | Type | Default  | Description                                                                                                                                                                                                                                                                                |
| ------------------------- | ---- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `vae_patch_parallel_size` | int  | 1        | Number of ranks requested for VAE parallelism, including batch mode. Set to 2 or higher to enable. Batch mode caps this degree at the existing worker group size.                                                                                                                          |
| `vae_parallel_mode`       | str  | `"tile"` | `"tile"` for tile/patch decode, `"batch"` for complete-image batch decode, `"spatial_shard_height"` / `"spatial_shard_width"` for Wan and Qwen-Image spatial-shard decode (see [Spatially-Sharded Decode](#spatially-sharded-decode-wan-and-qwen-image)), or `"crop"` for Wan crop decode. |

In `OmniDiffusionConfig` (CLI `--vae-tile-per-rank` / `--no-vae-tile-per-rank`):

| Parameter           | Type | Default | Description                                                                                                   |
| ------------------- | ---- | ------- | ------------------------------------------------------------------------------------------------------------- |
| `vae_tile_per_rank` | bool | `False` | Wan distributed tile decode: one tile per rank on a 2D rank grid instead of diffusers' fixed 256-pixel tiles. |

Additional requirements:

| Parameter        | Type   | Default   | Description                                             |
| ---------------- | ------ | --------- | ------------------------------------------------------- |
| `vae_use_tiling` | bool   | False     | Must be set to `True` when using VAE patch parallelism. |

!!! note "Automatic VAE Tiling"
    When `vae_patch_parallel_size > 1` and the model has a distributed VAE (`DistributedVaeMixin`), tile mode automatically enables `vae_use_tiling`. Spatial-shard and batch modes preserve the requested tiling setting: spatial-shard decode is full-frame and does not need tiling. On the Wan VAE, which supports the distributed encode split, the **encode** in spatial-shard modes is distributed only through the tiled path, so set `vae_use_tiling=True` (`--vae-use-tiling`) explicitly if you also want a multi-rank encode; the decode stays spatially sharded either way. Qwen-Image spatial-shard mode has no distributed encode path: encoding stays local regardless of this flag.

---

## Batch Parallel Decode

Set `vae_parallel_mode="batch"` to distribute complete images across ranks during
VAE decode. This mode supports pipelines that load `DistributedAutoencoderKL`
or `DistributedAutoencoderKLFlux2`, including FLUX.2-dev and FLUX.2 Klein. Klein
selects the distributed VAE only for batch mode; its default path is unchanged.
Selecting this mode for an
unsupported VAE, including Wan, raises an error at model initialization.

For a pipeline already using two tensor-parallel workers, select batch decode
with these Python settings:

```python
parallel_config = DiffusionParallelConfig(
    tensor_parallel_size=2,
    vae_patch_parallel_size=2,
    vae_parallel_mode="batch",
)
sampling_params = OmniDiffusionSamplingParams(num_outputs_per_prompt=2)
```

The corresponding serving flags are `--vae-patch-parallel-size 2
--vae-parallel-mode batch`. Keep the existing DiT parallelism configuration;
the VAE degree does not allocate extra workers. Send a request for multiple
images to use the batch split.

Each rank decodes a contiguous part of the image batch through its native VAE
decoder. Results are reassembled in the original image order and made available
on every worker. With two images and four workers, two workers decode one image
each. With five images and four workers, the assigned batch sizes are 2, 1, 1,
and 1. Workers without images still participate in the required communication.

**Constraints and behavior:**

- Batch mode and distributed tile/patch mode are mutually exclusive. Encoding
  uses the native local path, including native tiling when enabled, rather than
  distributing spatial tiles across workers.
- Batch size one, VAE degree one, or a single worker uses native decode on each
  worker. Batch mode does not automatically switch to distributed tile/patch
  decode for a single image, even with `vae_use_tiling=True`. To distribute a
  single image across workers, select `vae_parallel_mode="tile"` on a pipeline
  that supports distributed tile/patch decoding.
- Data parallelism, pipeline parallelism, and CFG parallelism must each have
  degree one because this implementation communicates over the worker WORLD
  group. Tensor and sequence parallelism may supply the shared workers.
- Batch mode does not force tiling. Explicit native VAE tiling and slicing
  settings remain in effect within each rank's assigned batch and on the
  single-image fallback. Native tiling splits an image locally on one worker;
  it does not add cross-worker tile parallelism to batch mode.
- It does not merge independent serving requests. The VAE must receive a batch
  containing multiple images, for example through `num_outputs_per_prompt`.

Splitting the batch can reduce per-rank decoder work and activation memory, but
collecting decoded images adds communication and buffers. Measure complete
request latency and memory for the intended model, image count, and resolution.
This feature has no universal speedup or memory-saving guarantee. Changing the
decoder batch shape can also change floating-point rounding; validate generated
outputs when selecting a deployment configuration.

---

## Spatially-Sharded Decode (Wan and Qwen-Image)

The default `vae_parallel_mode="tile"` distributes whole tiles across ranks. For **Wan** and **Qwen-Image** VAEs there is an alternative decode strategy, **spatially-sharded decode**, selected via `vae_parallel_mode="spatial_shard_height"` or `vae_parallel_mode="spatial_shard_width"`.

Instead of assigning independent tiles to ranks, spatial-shard decode shards the decoder feature maps along the height (`spatial_shard_height`) or width (`spatial_shard_width`) dimension and exchanges halo rows/columns between neighboring ranks around the spatial convolutions. This keeps the receptive field correct across shard boundaries, so the result matches the single-GPU decode within numerical tolerance.

```python
from vllm_omni import Omni
from vllm_omni.diffusion.data import DiffusionParallelConfig

omni = Omni(
    model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    parallel_config=DiffusionParallelConfig(
        tensor_parallel_size=2,
        vae_patch_parallel_size=2,               # must match the DiT group size
        vae_parallel_mode="spatial_shard_width", # or "spatial_shard_height"
    ),
)
```

Or from the CLI / serving entrypoint:

```bash
vllm serve Wan-AI/Wan2.1-T2V-1.3B-Diffusers --omni \
    --tensor-parallel-size 2 \
    --vae-patch-parallel-size 2 \
    --vae-parallel-mode spatial_shard_width
```

**Constraints and behavior:**

- Spatial-shard decode is **decode-only**, implemented for **Wan** and **Qwen-Image** (`DistributedAutoencoderKLQwenImage`) VAEs. Other distributed VAE classes (for example `DistributedAutoencoderKLQwenImage21`, `DistributedAutoencoderKL`, and `DistributedAutoencoderKLFlux2`) do not dispatch on `spatial_shard_*` modes and silently run tile-parallel decode when selected.
- **Wan:** `vae_patch_parallel_size` must match the DiT process group size; a mismatch logs a warning and falls back to tile-parallel decode for latents larger than one tile, whether or not `vae_use_tiling` is set. Chunked (streaming) decode has no tile-parallel path: there it decodes locally on every rank, or raises if `vae_use_tiling` is set.
- **Qwen-Image:** the size must match the VAE executor process-group size. A mismatch raises `ValueError`; there is no tile fallback. Multiple ranks require initialized distributed execution and an explicit executor group. Single-rank execution without distributed initialization runs full, non-tiled decode.
- Qwen multi-rank spatial decoding requires all ranks to serve the same request. Combining it with rank-local DP concurrency, such as DiT layer offload with AllGather across DP ranks, raises `ValueError` during model initialization.
- After Qwen multi-rank spatial decoding patches the decoder, its direction, process group, and parallel size are bound to that instance. Use a fresh VAE to change them or return to tile mode. Wan also binds its patched decoder to one split direction.
- Qwen support is shared by all pipelines using `DistributedAutoencoderKLQwenImage`, including Ming-Image, Qwen-Image, Krea2, and Anima. Cross-model activation is intentional when the mode is explicitly selected, but the checkpoint validation in this change covers Ming-Image only; the sibling pipelines remain unvalidated on this path. See the [Ming-Image recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/inclusionAI/Ming-Image.md) for deployment configurations and measurement scope.

For end-to-end latency/throughput, launch serving with the desired `vae_parallel_mode` and use the existing diffusion serving benchmark:

```bash
python3 benchmarks/diffusion/diffusion_benchmark_serving.py \
    --endpoint /v1/videos --dataset random --task t2v --num-prompts 1 \
    --height 480 --width 832 --num-frames 17 --max-concurrency 1
```

---

## Per-Rank Tiles and Crop Decode (Wan)

With `vae_parallel_mode="tile"`, `vae_patch_parallel_size > 1` and `--vae-tile-per-rank`
(`vae_tile_per_rank=True`, off by default), the Wan VAE sizes its decode tiles to the rank grid: one tile per rank (for example 2x4 tiles on 8 ranks at 1280x720), with the
same 64-pixel blend overlap and merge as diffusers' tiling. diffusers' fixed 256-pixel tiles at a
192-pixel stride decode about 1.65x the frame at 720p and spread 28 uneven tiles over the ranks;
per-rank tiles decode about 1.25x the frame with equal work per rank. Single-rank tiling is unchanged.

Each rank decodes one larger tile, so peak decode memory per rank grows (most with few ranks), and
because the tile boundaries move, the output depends on the number of VAE ranks and differs slightly
from fixed-tile decode. The default fixed tiles keep the output independent of the card count.

`vae_parallel_mode="crop"` (Wan VAEs only) goes one step further: each rank decodes one crop of about
1/N of the frame, widened by `VLLM_OMNI_WAN_VAE_CROP_HALO` latent rows/columns (default `2`) that are
trimmed again on merge, without blending. It decodes the least, but the crop seams are not blended,
so validate it for your content before using it.

Multi-rank Wan `tile` and `crop` decode require all ranks to process the same request; combining them
with rank-local DP concurrency (such as DiT layer offload with AllGather across DP ranks) raises
`ValueError` during model initialization.

---

## Distributed Encode Split (Wan)

When the Wan VAE **encodes** across ranks, `VLLM_OMNI_WAN_VAE_ENCODE_SPLIT`
selects how the frame is divided:

| Value | Split | Pixels encoded | Seams |
| ----- | ----- | -------------- | ----- |
| `tile` (default) | diffusers' overlapping 256/192 tiles, distributed across ranks (28 tiles at 1280x720) | ~1.65x the frame (each overlap is encoded twice) | blended |
| `rank` | one latent-aligned piece per rank, on the most nearly square grid for the rank count (2x4 for 8 ranks at 720p) | ~1x the frame, plus a context margin on inner edges | margin cropped off, pieces concatenated |

`VLLM_OMNI_WAN_VAE_ENCODE_MARGIN` (latent pixels, default `2`, must be `>= 0`)
sets the context each `rank` piece reads beyond its edges. A latent pixel is
8 sample pixels for the Wan2.1-style VAE.

**When it applies.** The split runs only when all of the following hold:

- The pipeline uses the Wan VAE and encodes an input image or video, as Wan2.2
  I2V, TI2V, S2V and VACE do. Text-to-video does not encode and is unaffected.
- `vae_patch_parallel_size > 1` with `vae_parallel_mode="tile"` or
  `"spatial_shard_*"`. `batch` mode encodes locally, and spatial-shard modes
  shard only the decode.
- VAE tiling is enabled and the input is larger than one tile (256 sample px
  in height or width). Smaller inputs use the local encode. Pass
  `--vae-use-tiling` (`vae_use_tiling=True`) explicitly: with `spatial_shard_*`
  modes, tiling is not guaranteed to be enabled automatically, and without it
  the encode runs locally and the split has no effect.

Both variables are read at each encode. Set them in the environment of the
process that starts vLLM-Omni; spawned diffusion workers inherit it:

```bash
VLLM_OMNI_WAN_VAE_ENCODE_SPLIT=rank \
vllm serve Wan-AI/Wan2.2-I2V-A14B-Diffusers --omni \
    --tensor-parallel-size 2 \
    --vae-patch-parallel-size 2 \
    --vae-parallel-mode spatial_shard_height \
    --vae-use-tiling
```

**Quality and approximation limits.** Neither split reproduces a single-GPU
un-tiled encode exactly:

- `tile` blends overlapping tiles.
- A `rank` piece sees only `margin` latent pixels of context beyond its edges,
  which is less than the encoder's receptive field. Smaller margins are faster
  but less accurate.
- With `margin=0`, pieces get no context at all, and the result is **less
  accurate than the default `tile` split**. Keep the margin at `1` or more.

Measured on Intel Arc Pro B70 with the Wan2.1-style VAE (as used by
Wan2.2-I2V-A14B), 1280x720, 81 frames, bf16, against a single-GPU un-tiled
encode. Time is the slowest rank; rel_l2 covers all latent frames:

| Ranks | `tile` | `rank`, margin 0 | `rank`, margin 1 | `rank`, margin 2 (default) | `rank`, margin 4 |
| ----- | ------ | ---------------- | ---------------- | -------------------------- | ---------------- |
| 2 | 8.58 s, rel_l2 9.5e-3 | 5.43 s, 2.4e-2 | 5.76 s, 4.1e-3 | 5.89 s, 2.2e-3 | 5.92 s, 1.6e-3 |
| 3 | 5.83 s, rel_l2 9.5e-3 | 3.88 s, 3.4e-2 | 3.96 s, 5.7e-3 | 4.08 s, 2.8e-3 | 4.34 s, 2.0e-3 |
| 4 | 4.46 s, rel_l2 9.5e-3 | 2.76 s, 4.2e-2 | 3.01 s, 5.9e-3 | 3.16 s, 3.0e-3 | 3.25 s, 2.1e-3 |

The error grows slightly with the rank count, because more pieces means more
inner edges. Validate generated outputs for your model and resolution before
changing the default.

---

## Best Practices

### When to Use

**Good for:**

- High-resolution image generation and long video generation
- Memory-constrained setups where VAE decode causes OOM
- Multi-GPU environments

**Not for:**

- Low-resolution images/videos where VAE decode is not a bottleneck
- Single GPU setups should use vae tiling decode, but not parallel vae tiling decode
- Models that do not support vae patch parallel

---

## Troubleshooting

### Common Issue 1: Model Not Support VAE Patch Parallel

**Symptoms**:

```text
WARNING: vae_patch_parallel_size=2 is set but VAE patch parallelism is NOT enabled for xxxPipeline; ignoring.
```

**Root Cause**: VAE Patch Parallelism requires the model's VAE to implement `DistributedVaeMixin`. At startup, `vllm_omni/diffusion/registry.py` checks whether the instantiated pipeline has a `.vae` attribute that is an instance of `DistributedVaeMixin`. If it does not, and the pipeline does not set `handles_vae_patch_parallel = True` to declare that it wires the knob into its own codec, the setting is ignored with this warning:

```python
vae_pp_size = od_config.parallel_config.vae_patch_parallel_size
is_distributed_vae = hasattr(model, "vae") and isinstance(model.vae, DistributedVaeMixin)
handles_vae_pp = getattr(model, "handles_vae_patch_parallel", False)
if vae_pp_size > 1 and not is_distributed_vae and not handles_vae_pp:
    logger.warning(
        "vae_patch_parallel_size=%d is set but VAE patch parallelism is NOT enabled for %s; ignoring.",
        vae_pp_size,
        od_config.model_class_name,
    )
```

**Solutions**:

1. **Use a supported model** (recommended): check [Supported Models](../../diffusion_features.md#supported-models) for the VAE-Patch-Parallel column.

2. To add support for a new model, implement `DistributedVaeMixin` on its VAE class (contributions are welcome).

### Common Issue 2: `vae_patch_parallel_size` Exceeds DiT Process Group Size

**Symptoms**: Shows warning message, and vae patch parallel size is resized to DiT process group size

**Root Cause**: VAE Patch Parallelism reuses the DiT process group.

**Recommendation**: Always set `vae_patch_parallel_size` to be no greater than your DiT process group size.

Note that the size of DiT process group size equals to:

```text
dit_parallel_size = data_parallel_size
                  × cfg_parallel_size
                  × sequence_parallel_size
                  × pipeline_parallel_size
                  × tensor_parallel_size

```

`sequence_parallel_size = ulysses_degree × ring_degree`

---

## Summary

1. ✅ **Enable VAE Patch Parallelism** - Set `vae_patch_parallel_size`， `vae_use_tiling=True` in `DiffusionParallelConfig` to reduce VAE decode peak memory
2. ✅ **Use Long Sequence** - VAE patch parallelism benefits are most apparent at long sequence decoding
3. ✅ **Combine with other parallelism methods** - Suggest to use together with Tensor Parallel or CFG-Parallel for maximum memory savings
