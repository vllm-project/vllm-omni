# MAGI-2 NVFP4 on one Blackwell GPU

Pack the routed experts once, then choose the
[RTX 5090](MAGI-2-RTX-5090.md) or
[RTX PRO 6000](MAGI-2-RTX-PRO-6000.md#single-gpu-nvfp4-streaming)
configuration. Both use the same files on local storage.
Dense weights keep their checkpoint dtypes.
Qwen decoder layers move to the GPU as needed. Omit all `magi2_nvfp4_*`
settings to keep the existing online FlashInfer and multi-GPU paths.

## Scope

Use one CUDA GPU, TP1, SP1, eager execution and a single text request.
This mode requires BF16 and the FlashInfer multi-head latent MoE API.
Leave deterministic routing, online weight quantization and HSDP disabled.

We checked loading, live text encoding and the first two denoising steps
of a 16-step schedule using a layout-compatible MAGI-2 development
checkpoint in a single process. The commands below and on the linked pages target the released
checkpoint. HTTP startup, full generation and release-weight quality still
need validation.

## Pack once

[Prepare the released checkpoint](README.md#prepare-the-checkpoint) and
[check FlashInfer and CuTe DSL](MAGI-2-CUDA.md#start-a-server). Run the
packer with the same FlashInfer build used for inference. Reserve another
278 GiB plus filesystem overhead on a local SSD.

```bash
python -m vllm_omni.diffusion.models.magi2.pack_nvfp4 /models/MAGI-2 /ssd/magi2-nvfp4
```

The packer reads two heads at a time. It writes about 35 GiB to `dense/`
and 243 GiB to `experts/`. Use the output directory as a unit. The format
stores FlashInfer's five tensors per pair, including its FP32 activation
bound. Repack if the FlashInfer layout changes.

The packer only needs the original BF16 transformer checkpoint. Run it
once for both cards. No external quantized weights are required.
By default FlashInfer also quantizes expert activations during inference
(W4A4).

## Keep BF16 expert activations

To use W4A16, add `"magi2_nvfp4_w4a16":true` inside the existing
`--custom-pipeline-args` JSON object. Both modes read the same packed
files. The GPU expands one pair of NVFP4 expert weights to BF16 for
all token chunks, then releases the pair. The weights remain quantized
on disk and in the caches. W4A16 still has weight quantization error.

The decoder expects FlashInfer's interleaved gate and up rows and a
packing multiplier of 1024 for both projections. It restores the block
scale order and applies the inverse multiplier. Only W4A4 uses the
fifth tensor, which holds the activation bound.

Allow 3 GiB of extra device memory for the pair plus scale conversion
and allocator overhead. Reduce the expert VRAM budget before enabling
W4A16 on a memory-constrained GPU. For example, changing the RTX 5090
budget from 5.25 to 1.75 GiB frees four cached pairs. With 54 GiB of
host cache this increases the steady-state SSD reads from 219 to 223
pairs per step. This is a sizing example. The RTX 5090 recipe was
tested with W4A4.

## Runtime files

At runtime the server uses `text_encoder/`, `ear_vae/`, `turbo_vae/`
and `vae/` under the model root. The original BF16 `base/` shards are only
needed during conversion. Omit the online quantization flag.

## Request size

Set the size and frame count explicitly. For the 5.2-second 720p workload,
use these form fields with the [text request](MAGI-2-requests.md#text).
Remove the example's `seconds` field when setting `num_frames`.

```text
size=1280x720
fps=12.5
num_frames=65
num_inference_steps=16
seed=42
```

The 10-second, 25 fps model defaults can exceed available memory at
720p. The expert cache limits do not bound video activations. Reducing
the expert chunk size alone cannot fix an oversized input projection.

## Size the caches

The two GiB limits apply only to reusable expert weights. Both default
to zero. Each budget rounds down to complete pairs of 864 MiB plus
four bytes. A pass visits 288 pairs. Each pair belongs to at most one
cache. For example, 42 GiB of VRAM holds 49 pairs and 204 GiB of RAM
can hold the remaining 239, so the next step needs no expert reads.

To load the cached pairs during model initialization, add
`"magi2_nvfp4_preload":true` to `--custom-pipeline-args`. The default is
false. Preloading adds startup time and requires the caches to fit
alongside other components during initialization and text encoding.
With a 14 GiB VRAM budget and 230 GiB RAM budget, 16 pairs stay on the GPU and 272 in host memory. This frees GPU memory
at the cost of extra host memory and PCIe transfers.

Allow up to 6.75 GiB of additional pinned host buffers and 1.69 GiB
of GPU staging buffers. Leave space for Qwen, codecs, dense weights,
activations, runtime allocations and allocator rounding. Lower
`magi2_nvfp4_chunk_rows` (default 8192) to reduce expert workspace.
If GPU memory is tight, reduce `magi2_nvfp4_vram_gib` first. For example,
lowering a 5.25 GiB budget to 4.5 GiB frees one cached pair.

Without preloading, the first pass reads all pairs. Every pass reads
uncached pairs from disk, so SSD bandwidth matters. The reader uses
direct I/O on supported filesystems and buffered reads otherwise.
The cache distributes pairs across layers. While the GPU processes a
cached pair, the reader can fetch the next layer into the host ring.
A transfer event protects each host slot until its copy finishes.
A compute event protects each of the two device slots until its last
expert kernel completes. A cancelled request drains outstanding copies
before the next request restarts at the first layer.
