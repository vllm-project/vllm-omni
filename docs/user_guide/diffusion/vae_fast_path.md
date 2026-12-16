# Wan VAE Encoder and Decoder Fast Paths

Video pipelines built on the Wan 2.1/2.2 causal VAE (Cosmos3, Wan2.2, LingBot,
Helios, SANA-Video, LongCat-Video, DreamZero, Vidu-S3) spend a large share of their
end-to-end time decoding latents to pixels. The decoder is a chunked 3D
convolutional network whose reference implementation in diffusers moves every
activation through memory several times per layer (normalization, activation,
causal padding, feature-cache bookkeeping, shortcut upsampling). vLLM-Omni
installs a fast path on every loaded Wan VAE that fuses this data movement into
a handful of Triton kernels. The opt-in `channels_last` level also specializes
first-frame convolutions that have no history.

The same fast path also covers image models whose VAE is a Wan VAE under other
class names: Qwen-Image (and Edit, Anima, Krea2), Qwen-Image-Layered and
Qwen-Image-2.1. See [Wan-family VAEs](#wan-family-vaes).

## Decoder levels

The fast path is controlled by `--vae-fast-path` (engine argument
`vae_fast_path`, deploy-config key `vae_fast_path`):

| Level | Default | Output vs. diffusers | What it does |
| --- | --- | --- | --- |
| `lossless` | yes | bit-identical | Fused RMSNorm epilogue, fused causal-conv input assembly and cache refresh, fused shortcut upsampling and residual adds (with the neighbouring convolution biases folded in), single-pass nearest 2x upsampling, preallocated output assembly. |
| `channels_last` | no | within tolerance (PSNR typically > 60 dB) | Everything in `lossless`, plus channels-last convolution weights, a single-pass channels-last RMSNorm+SiLU kernel that also absorbs the preceding `conv1` bias, and Conv2d for supported single-frame causal convolutions without history. |
| `wino` | no | within tolerance (closer to fp32 than `channels_last`) | The decoder runs through WinoVae: Winograd convolutions and fused CuTe DSL kernels, bf16 on CUDA. See [WinoVae](#winovae-the-wino-level). |
| `off` | no | bit-identical | Reference diffusers decoder. |

```bash
# Default: bit-exact fast path
vllm serve nvidia/Cosmos3-Nano --omni

# Fastest: channels-last decoder (not bit-exact)
vllm serve nvidia/Cosmos3-Nano --omni --vae-fast-path channels_last

# Reference implementation, e.g. to bisect a quality issue
vllm serve nvidia/Cosmos3-Nano --omni --vae-fast-path off
```

The equivalent per-stage deploy configuration is:

```yaml
stages:
  - stage_id: 0
    vae_fast_path: channels_last
```

## Behavior and limitations

- Only CUDA, XPU and MUSA are supported. On other platforms the reference decoder runs.
- The fast path is installed once per VAE instance when the pipeline is
  initialized (or when a lazy-loading pipeline such as `ViduS3Pipeline` loads
  its VAE codec). In `ViduS3Pipeline`, it is enabled by default for single-GPU
  offline Mini (disable with `model_config={"enable_vae_fast_path": False}` or
  `--vae-fast-path off --vae-encode-fast-path off`), while multi-GPU Mini, Pro,
  and realtime (stepwise) execution stay opt-in via
  `model_config={"enable_vae_fast_path": True}` (once enabled, `vae_fast_path`
  and `vae_encode_fast_path` still select the decoder/encoder levels).
  Installation rebinds the forwards of the loaded decoder modules; parameter
  names, `state_dict` keys and weight loading are unchanged.
- Installation is skipped, with a logged reason, if a custom forward wrapper
  or forward hook would be replaced or bypassed by the fused paths. Wrappers
  and hooks on modules that the fast path still calls normally are preserved.
- Every fused kernel validates its inputs and falls back to the exact PyTorch
  expression for anything it does not support (unusual dtypes or layouts, CPU
  tensors, autograd enabled, `torch.compile` tracing).
- The SiLU activation is folded into the normalization kernel only after an
  exhaustive self-test over all bf16/fp16 values proves the fused epilogue
  bit-identical to `F.silu` on the running toolkit; otherwise SiLU stays a
  separate operation. The startup log reports `fused_silu=...`.
- Spatially sharded VAE decode (`--vae-parallel-mode spatial_shard_height` or
  `spatial_shard_width`) supports both fast-path levels. Installation is deferred
  until the spatial wrappers exist for active multi-GPU execution. With one GPU,
  the normal decoder installs the selected fast path immediately, including the
  default `lossless` level. Halo exchange and global boundary trimming
  remain active; local block operations and convolution input assembly are
  optimized, and only rank 0 retains the preallocated decoded video. Persistent
  Conv2d buffers trade additional resident memory for fewer allocations; fused
  Conv3d assembly uses transient buffers to avoid retaining every activation.
  `lossless` is compared against spatial decode with `--vae-fast-path off`, not
  against unsharded decode (which may choose different convolution algorithms).
  Use `--vae-fast-path off --vae-spatial-temporal-chunk-size 1` for
  reference spatial numerics and the original chunking. The `wino` level is sharded by
  WinoVae itself (see below).
- The `channels_last` level changes the order in which cuDNN accumulates
  convolutions, so outputs differ from the reference in the last bits. Use
  `lossless` when bitwise reproducibility against diffusers matters. For
  autoregressive pipelines such as `ViduS3Pipeline` that re-encode each
  decoded window's trailing frame as the next window's reference, `channels_last`
  rounding differences can compound across windows; keep the default `lossless`
  level when exact parity or tight multi-window fidelity is required.
- `channels_last` also skips internal decoder bitwise padding checks to reduce
  first-decode peak memory. Lossless decoding retains all of its checks.
- For a supported causal convolution with one input frame and no history,
  the temporal input is `[0, 0, x]`. The `channels_last` level uses Conv2d with
  the last temporal weight slice, preserving the convolution formula for
  finite inputs and the existing cache update. Calls with history retain
  Conv3d. The weight slice is taken on each call, so weight updates and device
  moves do not leave a stale packed copy.
- For VAEs kept in fp32, cuDNN's channels-last convolution algorithms run in
  TF32 under PyTorch's default `torch.backends.cudnn.allow_tf32 = True`, which
  dominates the difference to the reference (about 1e-3). Set
  `torch.backends.cudnn.allow_tf32 = False` if full fp32 convolutions are
  required.
- On XPU, the `channels_last` decoder also:
    - adds the residual inside the second convolution of each single-frame
      residual block (oneDNN `add` post-op, one rounding instead of two). The
      post-op is probed once per device and dtype and falls back to the separate
      add.
    - keeps the last up block and the output head channels-first for families
      that opt in (`qwen_image_21`), converting the activation once before that
      block. oneDNN convolutions with few channels at full resolution are slower
      on channels-last activations (144 channels at 1024x1024 on an Intel Arc
      Pro B70: 8.2 instead of 5.3 ms per convolution).

    The tail keeps the level's tolerance and fusions; only its activation layout
    differs.

    On one Arc Pro B70 (bf16, real weights), a Qwen-Image-2.1 VAE decode at the
    `channels_last` level takes 211.5-211.7 instead of 238.1-238.8 ms at
    1024x1024 and 497.6 instead of 556.5 ms at 1536x1536 (`lossless`:
    237.3-237.8 and 543.3 ms). Measured by disabling each XPU change in turn,
    the wider norm (the 1152-channel stages) accounts for about 10 / 24 ms, the
    channels-first tail for 11 / 21 ms and the residual fusion for 6 / 15 ms.
    Running the tail channels-first raises peak memory by one full-resolution
    288-channel activation (576 MiB at 1024x1024, 1296 MiB at 1536x1536), to the
    `lossless` peak. XPU users who chose `channels_last` for its lower peak
    memory (about 20% below `lossless` before this change) no longer get that
    advantage for Qwen-Image-2.1. Both XPU changes are off under multi-GPU
    spatial-shard decode.
- The single-pass channels-last RMSNorm handles up to 2048 channels on every
  device, so the 1152-channel stages of Qwen-Image-2.1 also use it on CUDA.

## WinoVae: the `wino` level

`--vae-fast-path wino` and `--vae-encode-fast-path wino` run the decoder and
the encoder of a diffusers `AutoencoderKLWan` through WinoVae
(`vllm_omni/diffusion/distributed/autoencoders/wino_vae/`), a Wan VAE
reimplementation that shares the loaded VAE's parameters (no weight copy):

- Every RMSNorm + SiLU (with the residual add and the neighbouring biases) is
  one CuTe DSL kernel that writes straight into the next convolution's input.
  The upsample gather, the shortcut adds, unpatchify + clamp and the attention
  block are fused the same way.
- The 3x3x3 causal convolutions run as Winograd: F(4,3) or F(2,3) along time,
  folded into the norm kernel, and F(4x4, 3x3) in space on the larger levels.
  The transformed data is stored in fp16. Space uses cuBLAS batched GEMMs on any
  GPU and tcgen05 kernels on Blackwell (sm100), including a fused conv for the
  256-channel level. The direct convolutions that remain use the cuDNN graph
  API with the fastest plan per shape.
- Each causal convolution keeps its two history frames in a frame buffer, so a
  chunk's input window needs no copy.

```bash
vllm serve nvidia/Cosmos3-Nano --omni --vae-fast-path wino --vae-encode-fast-path wino
# Lower the encode's peak memory further
vllm serve nvidia/Cosmos3-Nano --omni --vae-encode-fast-path wino --wino-encode-chunk-frames 8
```

Requirements and behavior:

- CUDA, with the VAE loaded in bf16, and `nvidia-cutlass-dsl` and
  `cuda-python` installed (`nvidia-cudnn-frontend` is optional and speeds up
  some convolutions). The CUDA install of vLLM 0.35.0 brings all three as its
  own requirements, so no extra install step is needed.
  A sample of the kernels is compiled at load as a check.
  If that fails, on other platforms, for an fp16 / fp32 VAE, or for a VAE
  whose channel counts are not multiples of 8, the component keeps its
  reference path and the reason is logged as a warning. The spatial Winograd GEMMs run as tcgen05
  kernels on Blackwell (sm100) and as cuBLAS batched GEMMs on other GPUs
  (tested on L4 and H100); a Blackwell GPU whose `nvidia-cutlass-dsl` lacks the
  sm100 pieces uses cuBLAS and logs why.
- Outputs are not bit-identical to diffusers. Against the fp32 reference they
  are closer than `channels_last` (table below).
- Installing converts that component's convolution weights to channels-last in
  place, once. Calls that keep the diffusers path then run on those weights,
  within tolerance of the reference.
- WinoVae serves every inference call, a batch one sample at a time, except these,
  which keep the diffusers path: a spatially tiled call (`--vae-use-tiling`
  with a frame above the tile size; tiling is a memory setting WinoVae does not
  implement), tile-parallel decode (`--vae-parallel-mode tile`), streamed chunk
  decode (`decode_with_chunks`), and autograd.
- A disaggregated stage that holds one half of the VAE gets WinoVae for that
  half.
- Under `--vae-parallel-mode spatial_shard_height` / `spatial_shard_width`,
  WinoVae itself is sharded over the VAE group, for decode and for encode, one
  sample at a time. The frames split into bands along height or width; only
  the border lines travel between ranks, stored directly into the neighbours'
  buffers through symmetric memory when the GPUs share NVLink, else over NCCL.
  The bands need not be equal. Decode returns the video on rank 0 (the
  spatial-shard contract; only rank 0 assembles it); encode returns the
  latents on every rank. A decode the sharded WinoVae does not take runs the
  VAE's own decode. When that is the reference spatial-shard decode (a latent
  narrower than the group, or a streamed chunk decode), it replaces the
  decoder's convolutions with copies: from then on the decoder stays on the
  reference path (logged as a warning) and the encoder stays on WinoVae. A
  VAE group that is not the configured size falls back to tile-parallel or
  plain decode instead, replaces nothing, and keeps WinoVae for later calls.
- Activations are freed at the end of every call. Symmetric-memory buffers of
  the sharded path are kept for the current frame size and freed when the size
  changes.
- The kernels compile on first use and are kept in flashinfer's on-disk cache,
  so later processes load them. The engine's startup warmup compiles them for
  pipelines that run it; for pipelines that skip it
  (`dummy_run_num_frames = 0`), the first request pays the compilation (about
  1 min cold for a 720p encode on B200). cuDNN plan choices are saved under
  `$VLLM_CACHE_ROOT/vllm_omni/` (or `~/.cache/vllm_omni/`).

Measured on one B200 (host: two Intel Xeon Platinum 8570), Cosmos3-Nano VAE,
bf16, with `benchmarks/diffusion/bench_wan_vae_levels.py` and
`bench_wan_vae_sharded.py` at revision 17951298c, on the Cosmos3-Nano VAE with
checkpoint fingerprint 1d46cf29b9c7. The models are freed before the fp32
reference loads, outside the timed calls. Each level is installed on its own
copy of the loaded VAE, and the sharded script stops unless the `wino` call
went through the sharded WinoVae. Software: torch 2.14.0+cu132, diffusers
0.42.1, vllm 0.35.0, nvidia-cutlass-dsl 4.8.0, nvidia-cudnn-frontend 1.35.1,
cuDNN 9.24. Each time is the median of 5 calls (range in parentheses), measured
as the GPU kernel span, with L2 flushed before each call and the levels
interleaved in one process. Each call is captured as a CUDA graph and the
timed calls replay it, which is the benchmarks' default. The "`wino`, eager"
column is the same call made eagerly (`--no-cuda-graph`), the way the server
calls the VAE. Peak is the most one warmed call allocates above what was
allocated before it (for a replayed call, what its capture allocated): the
resident weights and what the level keeps between calls (WinoVae's transformed
filters, cuDNN workspaces) are not counted. Decode inputs are random latents at
the checkpoint's latent statistics; encode inputs are random pixels. Encode
runs the default 12 frames per pass.

| Workload | `channels_last` | `wino` | Speedup | `wino`, eager | Peak GiB, `channels_last` / `wino` | Rel. L2 vs fp32, `channels_last` / `wino` |
| --- | --- | --- | --- | --- | --- | --- |
| Decode 1280x720, 189 frames | 2805 ms (2799-2823) | 1307 ms (1305-1310) | 2.15x | 1312 ms (1309-1320) | 8.0 / 11.5 | 4.64e-3 / 4.39e-3 |
| Decode 832x480, 121 frames | 776 ms (775-782) | 362 ms (360-366) | 2.14x | 370 ms (368-370) | 3.3 / 4.8 | 4.71e-3 / 4.45e-3 |
| Encode 1280x720, 121 frames | 704 ms (702-724) | 290 ms (288-297) | 2.43x | 289 ms (289-290) | 3.2 / 10.9 | 6.49e-3 / 4.58e-3 |

`--wino-encode-chunk-frames N` (a multiple of 4; `wino_encode_chunk_frames` in
a stage config) trades peak memory for speed. This table is from an earlier run
at revision 6635a3c1d, with eager calls; its 12-frame row agrees with the eager
column above (287 vs 289 ms, 10.9 GiB both):

| `--wino-encode-chunk-frames`, encode 1280x720, 121 frames | Time | Peak GiB |
| --- | --- | --- |
| 24 | 272 ms | 19.3 |
| 12 (default) | 287 ms | 10.9 |
| 8 | 300 ms | 7.5 |
| 4 | 342 ms | 4.7 |

With two B200s under `spatial_shard_*`, against `channels_last` in the same
mode. `channels_last` shards decode but not encode, so each rank encodes the
whole video. The `channels_last` call is timed eagerly and only the `wino` call
replays a CUDA graph (the sharded benchmark's docstring says why); on this
host a graph changes the `channels_last` time by 0.2% and the `wino` time by
3%. Peak is rank 0's PyTorch allocations; the symmetric-memory halo buffers
are allocated outside PyTorch's allocator and are not included.

| Workload | `channels_last` sharded | `wino` sharded | Speedup | `wino` sharded, eager | Peak GiB, `channels_last` / `wino` |
| --- | --- | --- | --- | --- | --- |
| Decode 1280x720, 189 frames, `spatial_shard_height` | 1647 ms (1639-1649) | 768 ms (765-775) | 2.14x | 793 ms (787-800) | 8.1 / 3.9 |
| Decode 1280x720, 189 frames, `spatial_shard_width` | 1478 ms (1474-1485) | 768 ms (766-771) | 1.92x | 789 ms (786-792) | 8.0 / 3.9 |
| Encode 1280x720, 121 frames, `spatial_shard_height` | 706 ms (705-707) | 162 ms (161-163) | 4.35x | 169 ms (169-170) | 2.6 / 4.1 |

Against one GPU, the two-GPU `wino` decode (768 ms) is 1.70x faster than the
one-GPU `wino` decode (1307 ms) and 3.65x faster than the one-GPU
`channels_last` decode (2805 ms).

```bash
# One GPU: the levels side by side
python benchmarks/diffusion/bench_wan_vae_levels.py --model /path/to/Cosmos3-Nano \
    --fast-path channels_last,wino --op decode --size 1280x720 --frames 189

# Two GPUs, spatially sharded
torchrun --nproc-per-node 2 -m benchmarks.diffusion.bench_wan_vae_sharded \
    --model /path/to/Cosmos3-Nano --split height --op decode --size 1280x720 --frames 189
```

Both benchmarks time each call by its GPU span as `torch.profiler` records it.
By default they capture the call as a CUDA graph (the sharded one: the `wino`
call, one graph per rank) and time replays of it: the call without the host
work of launching its kernels one by one. `--no-cuda-graph` times eager calls
instead.

An eager call depends on how fast the host launches kernels: a sharded decode
launches about 11,000 per rank. The `wino` decode of 1280x720, 189 frames on
three hosts, from an earlier run at revision 9be1f0c23 (torch 2.14.0+cu130,
vllm 0.34.0, the same software on all three):

| Host | 1 GPU, CUDA graph | 1 GPU, eager | 2 GPUs, CUDA graph | 2 GPUs, eager | 2 GPUs, eager, no profiler |
| --- | --- | --- | --- | --- | --- |
| Two Xeon Platinum 8570, B200 | 1286 ms | 1294 ms | 761 ms | 785 ms | 785 ms |
| GB200 (two 72-core Grace CPUs), bare metal | 1308 ms | 1338 ms | 854 ms | 1069 ms | 892 ms |
| GB200, cloud VM | 1157 ms | 1179 ms | 727 ms | 1799 ms | 878 ms |

On the Grace hosts the thread that launches the kernels holds back the eager
two-GPU decode: by about 4% on bare metal and 21% in the cloud VM (last column
against the CUDA graph column). The profiler's own work per launch adds to the
span the benchmark reports there. The last column is the same eager call timed
by wall clock with no profiler attached (median of 20). Compare columns within a row,
not rows: the boards differ in power limit and clock. During the one-GPU
decode the B200 draws about 980 W of its 1000 W limit at an SM clock of about
1450 MHz, the bare-metal GB200 about 1090 W of 1200 W at a fixed 1200 MHz, and
the GB200 in the cloud VM about 1150 W of 1200 W at about 1520 MHz.

## Cosmos3 encoder

`--vae-encode-fast-path` selects the encoder level independently of the decoder.
The engine/deploy-config field is `vae_encode_fast_path`. The supported target
is the residual Wan2.2 VAE used by Cosmos3 and Vidu-S3: 2x2 patchification, 4x
temporal compression, 16x spatial compression, and four residual downsampling
stages. The real encoder uses 160/320/640 channels and produces 48 latent
channels. Other Wan architectures retain their reference encoding path.

| Encoder level | Default | Behavior |
| --- | --- | --- |
| `lossless` | yes | Reuses the exact normalization epilogue, causal input/cache assembly and bias/residual fusions. Fuses spatial pad/input assembly and temporal downsampling cache copies. Keeps the reference shortcut averaging reduction. |
| `channels_last` | no | Also converts encoder convolution weights to channels-last, uses single-pass normalization and fuses shortcut averaging with residual addition. Outputs can differ in the last bits. |
| `off` | no | Reference encoding. |

For eligible cached encoder convolutions, normalization/SiLU writes directly
into the temporally assembled convolution input and the next two-frame cache.
Already-normalized history is copied unchanged; missing history stays zero.
`lossless` retains ATen's reduction and the existing intermediate rounding,
and only folds SiLU for dtypes that pass the installation-time exactness probe.
`channels_last` retains its existing single-pass normalization math, except
that for BF16 the encoder keeps the reference's intermediate roundings (the
decoder keeps fast math); this fusion does not change its quality gates. Unsupported layouts, non-identity or hooked
dropout, and rejected spatial-padding probes use the existing separate path.
This fusion is encoder-only; decoder dispatch is unchanged.

Untiled encoding patchifies one temporal chunk at a time and writes encoder
features into a preallocated buffer. The schedule remains one initial frame,
then four frames per chunk. `quant_conv` runs once after assembly. Tiled
encoding retains its existing per-chunk `quant_conv`, tile coordinates and
blending. Both image conditioning and video conditioning use this path through
the ordinary `vae.encode(...).latent_dist` interface.

```bash
# Fast encoder, reference decoder
vllm serve nvidia/Cosmos3-Nano --omni \
    --vae-encode-fast-path channels_last --vae-fast-path off

# Reference encoder and decoder
vllm serve nvidia/Cosmos3-Nano --omni \
    --vae-encode-fast-path off --vae-fast-path off
```

```yaml
stages:
  - stage_id: 0
    vae_encode_fast_path: lossless
    vae_fast_path: channels_last
```

Encoder installation has independent reports and rollback/uninstall state.
It preserves weights and parameter names, and rejects custom forwards or hooks
that a fusion would bypass. A substituted `RMSNormVAE` keeps its own forward
and numerical semantics. Autograd and compilation use PyTorch fallbacks. The
encoder can coexist with spatial-sharded decoding, since the two installers
modify different modules; spatial tiling remains the encoder's parallel mode.

The Python entry points are `install_wan_vae_encoder_fastpath`,
`is_encoder_installed`, and `uninstall_wan_vae_encoder_fastpath`, exported from
`vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath`. Uninstall restores
original forwards and tensor layouts while retaining current weight values.

### Encoder benchmarking

`benchmarks/diffusion/bench_wan_vae_encode.py` loads only the VAE. It compares all
encoder levels with the same weights, inputs and backend settings, always
setting up and validating against `off` first. It reports startup/first-call
time separately from warmed median latency, throughput and peak allocated
memory. Reference tensors are
kept on CPU during candidate timing. Console output includes timing and
per-tensor quality tables with explicit PASS/FAIL/OOM/NO REF statuses; speedups
are still shown when numerical validation fails. `--json` saves the full
metrics and per-level `errors` lists.

```bash
# Image conditioning
python benchmarks/diffusion/bench_wan_vae_encode.py \
    --model nvidia/Cosmos3-Nano --frames 1 --profile --json encode-image.json

# Video encoding and quality; --revision can pin the checkpoint
python benchmarks/diffusion/bench_wan_vae_encode.py \
    --model nvidia/Cosmos3-Nano --frames 93 --check-reconstruction --json encode-video.json

# A preprocessed natural image/video: floating RGB [B, 3, T, H, W] in [-1, 1]
python benchmarks/diffusion/bench_wan_vae_encode.py \
    --input pixels.pt --check-reconstruction --json encode-natural.json

# Two GPUs, existing tile-parallel encoding
torchrun --nproc-per-node 2 benchmarks/diffusion/bench_wan_vae_encode.py \
    --vae-patch-parallel-size 2 --frames 93 --json encode-tiled.json
```

The default is BF16, 1280x720, three warmups and ten timed iterations.
`--tiny` uses a reduced four-stage VAE for development; production performance
measurements must use real weights. `--tf32 off` controls FP32 convolution math.
The profiler reports CUDA operator times, including padding, copying,
normalization, reduction, attention and convolutions.

Power- and thermally-limited GPUs (for example H100 NVL, RTX 5090 and RTX PRO
6000) run the same kernels more than 2x slower after sustained load, so timing
the levels one after another favors whichever level runs first. The default
`--schedule interleaved` keeps every level's VAE resident and runs one encode
per level in each warmup and timed round, rotating the first level from round
to round. Peak memory excludes the other levels' resident weights.
`--schedule sequential` loads and times one level at a time, for GPUs that
cannot hold all levels at once. During timed encodes, NVML samples the SM
clock, power, temperature and clock-event (throttle) reasons every
`--telemetry-interval-ms` (default 50; 0 disables). They are reported per level
and per iteration. The console warns when median SM clocks differ by more than
3% across levels or when the GPU throttled. `--lock-sm-clock-mhz` pins the SM
clock for the run and resets it on exit; this requires administrator rights.

```bash
# Comparable timings on a power-limited GPU (clock lock needs root)
python benchmarks/diffusion/bench_wan_vae_encode.py \
    --model nvidia/Cosmos3-Nano --frames 93 --lock-sm-clock-mhz 1500 --json encode-locked.json
```

The benchmark exits unsuccessfully for a lossless bitwise mismatch, nonfinite
outputs, or channels-last normalized RMSE above 1% for posterior parameters,
mean or log-variance. `--check-reconstruction` also requires at least 50 dB PSNR
between reconstructions of the reference and candidate mean, using the same
reference decoder. These are validation gates, not measured encoder results.
Single-GPU OOM cases are recorded explicitly; distributed failures terminate
the run because a failed collective cannot be retried safely on one rank.
Failure messages identify the level, tensor, measured metric and required
threshold. OOM messages identify the failing phase (such as timed encoding or
reference-decoder reconstruction), input shape and dtype, and retain the
original allocation error. If the reference fails, remaining timings are
marked NO REF rather than presented as validated results.

Validate on both H100 and GB200, using 256x256, 640x384 and 1280x720 inputs with
1, 5, 33, 93 and 189 frames. Record repeatable gains separately for images and
videos, and investigate latency or peak-memory regressions above 5%. The new
encoder kernel launch sizes are conservative defaults; architecture-specific
tuning and the numerical gates require validation on those GPUs.

## Wan-family VAEs

The installer finds which registered *family* a VAE belongs to and binds the
same replacement forwards to that family's classes
(`vllm_omni/diffusion/distributed/autoencoders/wan_vae_fastpath/families.py`).
`--vae-fast-path` (decoder) and `--vae-encode-fast-path` (encoder) apply to all
of them:

| Family | VAE class | Pipelines | Notes |
| --- | --- | --- | --- |
| `wan` | diffusers `AutoencoderKLWan` | Wan2.1/2.2, Cosmos3, LingBot, Helios, ... | Everything above; the Cosmos3 encoder path is Wan-only. |
| `qwen_image` | diffusers `AutoencoderKLQwenImage` | Qwen-Image, Qwen-Image-Edit, Anima, Krea2 | The decoder's up blocks take no `first_chunk`. |
| `qwen_image_layered` | vLLM-Omni `AutoencoderKLQwenImage` (`models/qwen_image/`) | Qwen-Image-Layered | Its RMS norm skips the fp32 upcast, so it keeps its own forward. |
| `qwen_image_21` | vLLM-Omni `AutoencoderKLQwenImage21` | Qwen-Image-2.1 | Causal convs are `Conv2d` on a single frame; `channels_last` also replaces SDPA in the mid-block attention (head dim 768/1152; fp32 math on XPU, the memory-efficient kernel on CUDA) with faster chunked bf16 matmuls whose scores are rounded to bf16 before the fp32 softmax. |

For the non-Wan families the encoder fast path binds the causal convolutions,
residual blocks and RMS norms; the Cosmos3-specific encoder forwards are not
used. A single-frame `Conv2d` convolution moves its zero padding into the
convolution only for shapes where a first-use probe shows identical bits
(otherwise it keeps `F.pad`), like the Conv3d paths.

Another Wan-style VAE gets the fast path by registering its classes, without
copying any forward:

```python
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import WanVaeFamily, register_family

register_family(
    WanVaeFamily(
        name="my_vae",
        vaes=(MyAutoencoder,),
        decoder=MyDecoder3d,
        encoder=MyEncoder3d,
        causal_conv=MyCausalConv3d,
        rms_norm=MyRMSNorm,  # None if its numerics differ from WanRMS_norm
        resample=MyResample,
        upsample=MyUpsample,
        residual_block=MyResidualBlock,
        residual_up_block=MyResidualUpBlock,  # residual VAEs only
        dup_up=MyDupUp3D,
        attention_block=MyAttentionBlock,
    )
)
```

Module types are matched exactly, and a family's classes must have the Wan
forwards' behavior up to names: add a bitwise `lossless` test, as
`tests/diffusion/distributed/test_wan_vae_fastpath_families.py` does for the
built-in families.

A VAE gets the family registered for its most specific class (a family for a
subclass of `AutoencoderKLWan` wins over `wan`), and the built-in families do
not replace a family of the same name registered before them. Wan-style VAEs
that are not registered, and so run their own forwards, include
`models/lance/wan_vae.py` and `models/magi2/turbo_vae.py`.

The first-use bitwise probes allocate full-size scratch tensors. A probe runs
only when its scratch fits twice over in the free device memory (counting
memory the allocator has reserved but not handed out); otherwise, or if it
runs out of memory, that call uses the reference formulation, nothing is
recorded, and the shape is probed again on a later call. A declined
spatial-padding probe is decided before the time-assembled input is built, so
the call never holds more memory than `off`. `probe_stats()` (from
`wan_vae_fastpath`) counts recorded verdicts and declined probes.

Measured on one Intel Arc Pro B70 (bf16, real weights, a natural image encoded
at each size and its latent decoded; median of 5 after warmup;
`benchmarks/diffusion/bench_wan_family_vae.py`), in ms:

| VAE | Size | Decode `off` | `lossless` | `channels_last` | Encode `off` | `lossless` | `channels_last` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen-Image | 1024x1024 | 251.8 | 170.7 | 81.0 (43.6 dB) | 153.0 | 105.3 | 148.5 |
| Qwen-Image | 1328x1328 | 468.8 | 311.6 | 152.5 | 289.4 | 199.4 | 270.7 |
| Qwen-Image-2.1 | 1024x1024 | 308.7 | 233.4 | 237.2 (63.5 dB) | 77.4 | 59.9 | 87.8 |
| Qwen-Image-2.1 | 1328x1328 | 571.0 | 460.4 | 467.1 (64.0 dB) | 142.3 | 117.6 | 161.4 |
| Qwen-Image-2.1 | 2048x2048 | 1286.0 | 986.5 | 942.9 (65.0 dB) | 333.9 | 280.6 | 394.5 |

`lossless` is bitwise identical to `off` at 1024x1024 and for Qwen-Image-2.1 at
every size. At 1328x1328 on this XPU stack (torch 2.14.0+xpu), the reference
decode of the Wan 2.1-structured VAEs (Wan and Qwen-Image alike) is itself
wrong: inside a full decode, the upsampler's fp32 round trip
(`F.interpolate(x.float(), ...)` at 664x664 -> 1328x1328) writes wrong values
into the first 524288 output elements, while the fast path's bf16 upsample
matches ground truth (`repeat_interleave`). The same call in isolation is
correct, so this is a state-dependent XPU issue outside the fast path.

`channels_last` decode reaches only 43.6 dB for Qwen-Image on this image (58.7 dB
for the Wan 2.1 VAE on the same image and card). The figure depends on the
image: on `tests/assets/qwen_image_edit/qwen_image_edit_2511_test1.png` the same
benchmark and card give 60.8 dB at 1024x1024 and 61.4 dB at 1328x1328. Prefer
`lossless` for Qwen-Image where fidelity matters. On this card `channels_last`
gives Qwen-Image-2.1 no decode gain and a slower encode.

## Fast paths for other VAEs

`--vae-fast-path` and `--vae-encode-fast-path` are not Wan-specific. At model
load, `vllm_omni.diffusion.vae_fast_path.apply_vae_fast_paths` picks a fast
path for the decoder and for the encoder of each pipeline VAE separately: the
most recently registered `VaeFastPath` that serves the level configured for
that component and matches the VAE. One VAE can so take `wino` for its decoder
and `wan_family` for its encoder. There are two built-in entries: `wan_family`
(the `lossless` and `channels_last` levels above, CUDA, XPU and MUSA) and `wino`
(the `wino` level, CUDA). A VAE with a different architecture gets its own
entry instead of its own switches:

```python
from vllm_omni.diffusion.vae_fast_path import VaeFastPathContext, register_vae_fast_path


class MyVaeFastPath:
    name = "my_vae"

    def matches(self, vae) -> bool:
        return isinstance(vae, MyVideoVAE)

    def supported(self, ctx: VaeFastPathContext) -> bool:
        return ctx.platform.is_xpu()

    def install(self, vae, component, level, ctx):
        # component is "decoder" or "encoder"; level is never "off".
        # Return an object with `installed` and `reason`.
        ...


register_vae_fast_path(MyVaeFastPath())
```

Every entry keeps the level contract: `lossless` must be bitwise identical to
the reference forwards, and anything that changes values (a different
attention kernel, `torch.compile`, a lower-precision weight copy) belongs to
`channels_last` or must stay off. An entry that changes the numerics in its own
way can instead declare levels of its own (a `levels` attribute, as WinoVae's
`wino`); only it serves them, and the shared levels keep their fast path.
An entry that cannot honour a level reports it as not installed. A level that
no fast path can serve on the platform is logged as a warning. `ctx.compile_allowed()` applies the DiT's compile
precedence (`--enforce-eager` vetoes it, then the platform must support torch
inductor), so an entry that compiles must check it. An exception from
`install` is logged and leaves that component on its reference forwards. An
entry that keeps device memory outside the VAE's parameters and buffers
(tensors derived from the weights, workspaces) can define
`release_caches(vae)`: the worker calls it before it sleeps and after a weight
update, and the entry rebuilds what it needs on the next call.

## Measured decoder performance

Cosmos3-Nano VAE, 1280x720 x 189 frames, bf16, one GB200 GPU, `bench_wan_vae_decode.py`
(best of 2 runs after warmup):

| `--vae-fast-path` | Decode time | Speedup | Output vs. `off` |
| --- | ------------- | --------- | --- |
| `off` | 6.00 s | 1.00x | reference |
| `lossless` | 3.26 s | 1.84x | bit-identical |
| `channels_last` | 2.51 s | 2.39x | PSNR 62.6 dB, max abs diff 4.6e-2 |

Peak decode memory was unchanged (about 13 GiB): it is set by the largest
activations and the cuDNN workspace, not by the output assembly.

### Spatial-sharded decode

Wan spatial-shard decode supports both fast-path levels with height or width
sharding. It reuses the single-GPU normalization, residual, upsampling, and
causal-input kernels while keeping halo exchange inside distributed convolutions.
Both Conv2d and Conv3d use shared halo exchange and output masking helpers.
The channels-last path uses PyTorch tensor copies for halo exchange and retains
channels-last NCCL buffers. It
also computes attention only for local queries, with full-frame keys and values.
For eligible BF16 channels-last inputs, nearest-2x upsampling writes directly
into the padded Conv2d input before the existing halo exchange. Spatial 1x1
shortcut bias is folded into residual addition while retaining BF16 rounding
and invalid-tail masking. These fusions activate automatically without extra
configuration; unsupported inputs and modules with forward hooks retain the
existing path.

Configure temporal batching with `--vae-spatial-temporal-chunk-size` (engine
argument and per-stage deploy key `vae_spatial_temporal_chunk_size`). When omitted,
`off` and `lossless` use **1 latent frame per chunk**. An installed `channels_last`
path uses **min(4, SP GPU count)**: 2 for two GPUs and 4 for four or more.
An explicit positive value overrides this policy for every level. The first frame is decoded separately to
initialize causal upsampling; later chunks retain temporal cache history.
All ranks must use the same value. This setting only affects spatial-shard
VAE decode; single-GPU and tile decode keep their existing chunking.

```bash
vllm serve nvidia/Cosmos3-Nano --omni --vae-use-tiling \
    --vae-patch-parallel-size 4 --vae-parallel-mode spatial_shard_width \
    --vae-fast-path channels_last --vae-spatial-temporal-chunk-size 4
```

Larger chunks increase peak memory and can change convolution rounding, even
with `lossless` or `off`. `lossless` means equality to spatial `off` **at the same
chunk size**, not equality across chunk sizes or to single-GPU decoding.
Use chunk size **1** with `--vae-fast-path off` for reference spatial numerics
and the original chunking. Streaming callbacks receive one first-frame chunk followed by larger
chunks; callback order and rank-0 delivery are preserved.

Spatial input assembly, inference buffer reuse, and output masking are part of
the distributed convolution implementation at every level; there are no
per-optimization switches. Unsupported kernel inputs and autograd use PyTorch
operations, and CPU/Gloo communication uses contiguous buffers. Channels-last local-query attention can change
SDPA rounding; lossless keeps full-frame attention. Padded convolution outputs
are masked in place only during inference, before any deferred bias
can affect invalid positions.

The following measurements use the Cosmos3-Nano VAE with vLLM-Omni revision
`386caef06`. Four GB300 GPUs decoded a 1280×720, 189-frame video using BF16,
width sharding and the eager `channels_last` fast path with Triton kernels
(vLLM 0.34.0, PyTorch 2.14.0+cu130, Diffusers 0.40.0).

| Latent frames per chunk | Median decode (min–max) | Peak allocated memory per GPU |
| --- | --- | --- |
| 4 (default) | 602 ms (600–605) | 8.44 GiB |
| 8 | 581 ms (579–583) | 13.52 GiB |
| 16 | 575 ms (573–576) | 23.67 GiB |

Each size used the same seeded latents, one warmup and three timed decodes on
the same node. Memory is the maximum across ranks. Repeating chunk 4 after
chunk 16 gave a 605 ms median and the same output hash. Against chunk 4,
chunks 8 and 16 both had an RMSE of 0.00112 and a maximum absolute difference
of 0.02832 in the decoded pixels.

## Decoder benchmarking

`benchmarks/diffusion/bench_wan_vae_decode.py` decodes seeded latents with the
real VAE at each level and reports decode time, peak memory, bitwise equality
and PSNR against the `off` level. After `--warmup` decodes it times `--iters`
decodes and prints their median, min, max, standard deviation and every raw
sample; the speedup compares medians. `--tiling` decodes with the VAE's spatial
tiling on one GPU. `--profile` prints a per-kernel table with the convolution
share and any layout-transpose kernels:

```bash
python benchmarks/diffusion/bench_wan_vae_decode.py --model nvidia/Cosmos3-Nano \
    --size 1280x720 --frames 189 --fast-path off,lossless,channels_last --profile
```

For a single-GPU comparison that isolates first-frame Conv2d within
`channels_last`, use `--first-frame-ablation`. It alternates the two paths,
disables cuDNN TF32 and autotuning, and prints JSON with every timing sample,
summary statistics, peak allocated memory and output comparisons. Per-call
weight packing is included in the measured decode time.

```bash
python benchmarks/diffusion/bench_wan_vae_decode.py \
    --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --size 832x480 --frames 1 \
    --dtype bf16 --first-frame-ablation --warmup 60 --iters 50 --seed 0
```

The default input is a seeded latent tensor. `--latents /path/to/latents.pt`
can instead load a saved VAE input after latent mean/std scaling; the benchmark
selects the temporal prefix requested by `--frames` and checks its shape.

The same script benchmarks multi-GPU VAE decode when launched with `torchrun`;
the decode is timed across all ranks and rank 0 reports:

```bash
torchrun --nproc-per-node 2 benchmarks/diffusion/bench_wan_vae_decode.py --model nvidia/Cosmos3-Nano \
    --vae-patch-parallel-size 2 --vae-parallel-mode tile
```

To benchmark spatial decode with an explicit four-frame chunk size for all levels:

```bash
PYTHONPATH="$PWD" torchrun --standalone --nproc-per-node=4 \
    benchmarks/diffusion/bench_wan_vae_decode.py --model nvidia/Cosmos3-Nano \
    --size 1280x720 --frames 189 --warmup 2 --iters 5 \
    --vae-patch-parallel-size 4 --vae-parallel-mode spatial_shard_width \
    --vae-spatial-temporal-chunk-size 4
```
