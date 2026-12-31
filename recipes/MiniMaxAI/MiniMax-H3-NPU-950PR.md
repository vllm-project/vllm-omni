# MiniMax H3 on Ascend 950PR / 950DT

> Joint video and audio generation — Ascend NPU deployment guide for the
> four-card Ascend 950PR / 950DT and eight-card Ascend 950PR routes

## Summary

- Vendor: MiniMaxAI
- Model: [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- Tasks: T2VA, FL2VA, and Ref2VA
- Mode: OpenAI-compatible `/v1/videos` HTTP serving
- Hardware: 4x Ascend 950PR / 950DT, or 8x Ascend 950PR
  (128 GB HBM per device)
- Maintainer: Community

This recipe covers four-card 950PR / 950DT and eight-card 950PR
configurations at 1344x768. The eight-card profile was qualified on a host
with two four-NPU UB domains; it has not been qualified on 950DT.
For the eight-card Atlas 800I A2 / A3 route, see
[MiniMax-H3-NPU.md](MiniMax-H3-NPU.md); checkpoint layout, container
preparation, MindIE-SD installation, and the ffmpeg/decord dependencies are
described there and apply unchanged.

## Environment

Use the A5 variant of the official vLLM-Omni NPU images (see
[NPU installation](../../docs/getting_started/installation/npu.md)):

```bash
export IMAGE=quay.io/ascend/vllm-omni:v0.29.0-a5
```

Check the [tag list](https://quay.io/repository/ascend/vllm-omni?tab=tags)
for newer releases. Inside the container, install MindIE-SD and the optional
Ref2VA media dependencies as described in
[MiniMax-H3-NPU.md § Environment](MiniMax-H3-NPU.md#environment).

## Start a server

Task selection follows the Atlas 800I recipe: pass `--task-type fl2va` or
`--task-type ref2va` to pick the task partition. The two four-card
configurations immediately below use 4-card USP, 4-card text-encoder TP, and
VAE `tile` parallelism. The later split-domain profile has separate eight-card
layouts.

The two recommended configurations differ in how they fit memory: the
lossless configuration enables distributed layerwise offload (DLO) to avoid
activation OOM at longer durations, while the lossy configuration fits the
maximum supported MiniMax-H3 workload shape without OOM, so DLO is omitted
for performance.

### Recommended lossless configuration (Ascend 950PR / 950DT)

```bash
export PORT=9098
export MODEL=/path/to/MiniMax-H3
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

vllm serve "${MODEL}" \
  --omni \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --trust-remote-code \
  --task-type fl2va \
  --num-gpus 4 \
  --usp 4 \
  --ring 1 \
  --text-encoder-tp-size 4 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --vae-patch-parallel-size 4 \
  --enable-diffusion-pipeline-profiler \
  --enable-distributed-layerwise-offload \
  --diffusion-attention-backend FLASH_ATTN
```

H3 is CFG-distilled, so `--cfg-parallel-size` must remain 1. The first
request includes regional compilation; warm the server once before measuring
steady-state latency.

### Recommended lossy configuration (Ascend 950PR / 950DT)

Adds EQBSA sparse attention (block-sparse with Q/K INT8 + V FP8 mixed
precision) and MXFP8 online quantization, and drops DLO:

```bash
export PORT=9098
export MODEL=/path/to/MiniMax-H3
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

vllm serve "${MODEL}" \
  --omni \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --trust-remote-code \
  --task-type fl2va \
  --num-gpus 4 \
  --usp 4 \
  --ring 1 \
  --text-encoder-tp-size 4 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --vae-patch-parallel-size 4 \
  --enable-diffusion-pipeline-profiler \
  --diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"sparsity":0.8,"precision":"mix","start_step":8,"end_step":12}}}' \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}'
```

The recommended lossy configuration uses a **start=8 / end=12** dense-fallback
window; see below for more aggressive settings.

> [!NOTE]
> The MiniMax-H3 encoder's object payloads no longer cross HCCL: they travel
> over the gloo CPU group ([#10645](https://github.com/vllm-project/vllm-omni/issues/10645)).
> Follow-up validation with the changes from
> [#10896](https://github.com/vllm-project/vllm-omni/pull/10896) still
> reproduced `EI0006 Communication_Error_Get_Socket` in the tensor
> `HcclBroadcast` path when
> `HCCL_NPU_SOCKET_PORT_RANGE=auto` was set on the tested split-domain
> eight-card 950PR host. USP8 and TP4+USP2 both failed with `auto` and
> succeeded with the variable unset.

### Eight-card configuration on a split-domain 950PR host

This profile was qualified on an x86_64 Atlas 150 host with eight 128 GB
Ascend 950PR NPUs. NPU 0-3 form one UB domain and NPU 4-7 form the other;
communication between the domains traverses SYS/NUMA.

On this topology, `HCCL_NPU_SOCKET_PORT_RANGE=auto` let startup and `/health`
succeed but made the first request time out in `HcclBroadcast` from rank 0 to
rank 4. Leave it unset; see
[#10645](https://github.com/vllm-project/vllm-omni/issues/10645).

The following T2VA BF16 command was qualified with the software environment
listed in the eight-card evidence section below. Use the qualified image,
not the `v0.29.0-a5` image from the general environment section. When creating
the container, mount all eight devices (`/dev/davinci0` through
`/dev/davinci7`); the four-device A5 container example is insufficient.

```bash
export IMAGE=quay.io/ascend/vllm-omni:v0.33.0rc1-a5
export PORT=9098
export MODEL=/path/to/MiniMax-H3
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=14400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=14400
export VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=14400
export VLLM_OMNI_INPUT_WAIT_TIMEOUT_S=14400
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=14400
export HCCL_CONNECT_TIMEOUT=120
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
unset HCCL_NPU_SOCKET_PORT_RANGE

vllm serve "${MODEL}" \
  --omni \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --trust-remote-code \
  --task-type fl2va \
  --num-gpus 8 \
  --usp 8 \
  --ring 1 \
  --text-encoder-tp-size 8 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --vae-patch-parallel-size 8 \
  --enable-diffusion-pipeline-profiler
```

The command above is the T2VA BF16/USP8 baseline. Apply exactly one of the
following variants to reproduce the other rows; never combine `--usp 8` with
`--tensor-parallel-size 8` on eight devices.

- **FL2VA BF16:** replace `--usp 8` with `--tensor-parallel-size 8 --usp 1`.
- **FL2VA RainFusion + MXFP8:** use the FL2VA BF16 layout and append the
  50-step attention and quantization flags below.
- **Ref2VA BF16:** use the Ref2VA checkpoint, set `--task-type ref2va`, and
  replace `--usp 8` with `--tensor-parallel-size 8 --usp 1`.
- **Ref2VA RainFusion + MXFP8:** use the Ref2VA checkpoint, set
  `--task-type ref2va`, keep `--usp 8`, and append the 50-step flags below.

```bash
--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"sparsity":0.8,"start_step":8,"end_step":12,"precision":"mix"}}}' \
--diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}'
```

The four-step T2VA FlashGen4 rows used an offline merged checkpoint rather
than online LoRA loading. Set `MODEL` to that merged checkpoint, retain the
T2VA USP8 layout, append these flags, and send `num_inference_steps=4`:

```bash
export MODEL=/path/to/MiniMax-H3-FlashGen4-Merged

--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"sparsity":0.9,"start_step":0,"precision":"mix"}}}' \
--diffusion-quantization-config '{"transformer":{"method":"mxfp8"},"video_vae":{"method":"mxfp8"}}'
```

If the FlashGen adapter has not been merged into the checkpoint, use the
online-LoRA path instead (`--lora-backend peft --lora-path /path/to/adapter`)
and pass the adapter in the request. Do not combine the merged and online
paths.

### Ref2VA on a 950PR that reports ~86 GB HBM

The sections above match a 128 GB part. On a 950PR whose `npu-smi` reports
86016 MB, `--usp 4` does not shard the DiT: Ulysses shards the sequence, and
each card holds a full copy of the weights. The Ref2VA DiT is about 62 GB in
bf16, and `vllm serve` with `--usp 4` and no quantization raises
`torch.OutOfMemoryError` after about 79 GiB is already allocated. Tensor
parallel 4 in bf16 uses about 15.5 GB per card. USP4 plus MXFP8 uses about
31 GB per card and fits.

For Ref2VA on that device, keep the environment variables and server flags
of the recommended lossy configuration, switch `--task-type` to `ref2va`,
and narrow the dense window with the flags below. `skip_layers` keeps those
DiT blocks dense on every step. The first request is a warmup; exclude it
from steady-state measurements. Measured at 1344x768, 24 fps, 50 steps,
vLLM-Omni 0.32.0, MindIE-SD 3.2.0.

| Point | `start_step` | `end_step` | `skip_layers` | 5 s diffuse |
| --- | ---: | ---: | --- | ---: |
| Speed | 4 | 4 | `0-1,48-49` | 312.5 s |
| Sharper | 6 | 6 | `0-2,47-49` | 354.2 s |

```bash
  --task-type ref2va \
  --diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"sparsity":0.8,"precision":"mix","start_step":4,"end_step":4,"skip_layers":"0-1,48-49"}}}' \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}'
```

A 15 s run of the speed point took 1836 s; that run has no quality comparison.

Quality against the dense USP4+MXFP8 run of the same prompt
(Laplacian-variance ratio): 0.81 for the speed point, 0.91 for the sharper
point. When frames look soft, move toward the sharper row before lowering
`sparsity`.

#### RainFusion plus Cache-DiT

Same USP4 + MXFP8 stack, with a shorter dense tail and Cache-DiT. Across
five repeats on vLLM-Omni 0.32.0, the 5 s diffuse median is 166.17 s
(wall-clock median 181.5 s), with 31 of 50 denoise steps cached. The same
configuration passed at seeds 2202 (165.1 s) and 2303 (165.9 s). Quality
versus the dense run: 0.924 sharpness / 0.950 flicker / 0.984 luma.

```bash
  --task-type ref2va \
  --diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"sparsity":0.8,"precision":"mix","start_step":4,"end_step":2,"skip_layers":"0-2,47-49"}}}' \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}' \
  --cache-backend cache_dit \
  --enable-cache-dit-summary \
  --cache-config '{"Fn_compute_blocks":2,"Bn_compute_blocks":1,"max_warmup_steps":4,"residual_diff_threshold":0.07,"max_continuous_cached_steps":3,"enable_taylorseer":true,"taylorseer_order":1}'
```

### Optional optimizations

The following sections list only the **increment or replacement** relative to
the recommended lossless configuration; environment variables and the
remaining flags stay unchanged.

#### Tuning the EQBSA dense-fallback window

`start_step` and `end_step` are the numbers of leading/trailing steps that
fall back to dense attention — not step indices. `precision` defaults to
`bf16`; EQBSA requires setting it to `mix` explicitly. For 1344x768, 50-step
T2VA:

| Configuration | `start_step` | `end_step` | Notes |
| --- | ---: | ---: | --- |
| Quality first (recommended) | 8 | 13 | General and complex-motion scenes |
| Balanced | 0 | 13 | Balanced |
| Speed first | 0 | 0 | Simple, low-motion scenes |

When frames look discontinuous or details unstable, increase `end_step`
first, then `start_step`; do not compensate by lowering `sparsity` alone.
These pairings were validated at 1344x768 / 50 steps only; re-evaluate for
other resolutions or step counts.

#### Cache-DiT

Append to enable DiT block caching with TaylorSeer extrapolation — see the
[Cache-DiT guide](../../docs/user_guide/diffusion/cache_acceleration/cache_dit.md):

```bash
  --cache-backend cache_dit \
  --enable-cache-dit-summary \
  --cache-config '{"Fn_compute_blocks":2,"Bn_compute_blocks":1,"max_warmup_steps":4,"residual_diff_threshold":0.4,"max_continuous_cached_steps":4,"enable_taylorseer":true,"taylorseer_order":2}'
```

> [!WARNING]
> The profile above (`residual_diff_threshold=0.4`, `max_continuous_cached_steps=4`,
> TaylorSeer order 2) is aggressive. On a four-card 86 GB 950PR host running the
> recommended lossless BF16 + DLO + `FLASH_ATTN` stack (without RainFusion or
> MXFP8), a single FL2VA probe with this profile cached 37 of 50 steps and
> deviated strongly from `quality="lossless"` (SSIM 0.583, PSNR 21.19 dB; diffuse
> 62.26 s). Do not assume it is quality-preserving on BF16 DLO; validate SSIM/PSNR
> on your own prompts before using it there.

For the **BF16 DLO lossless configuration** on a four-card 950PR host, use the
following first-order TaylorSeer profile **instead of the block above**; in our
qualification below it gave higher measured fidelity than the built-in
`quality="high"` preset (SSIM 0.9561 vs 0.9352). Its diffuse latency was also
lower in that single run, but latency on 950PR varies strongly with temperature
(see the notes below):

```bash
  --cache-backend cache_dit \
  --enable-cache-dit-summary \
  --cache-config '{"Fn_compute_blocks":1,"Bn_compute_blocks":0,"max_warmup_steps":4,"residual_diff_threshold":0.05,"max_continuous_cached_steps":2,"enable_taylorseer":true,"taylorseer_order":1}'
```

On a ~86 GB HBM SKU, USP4 BF16 fits here because DLO keeps the DiT weights in
host memory and streams the blocks through a bounded two-slot device buffer
(double-buffered prefetch; see the
[DLO guide](../../docs/user_guide/diffusion/offloader/distributed_layerwise_offload.md))
instead of keeping them resident on device. The `USP4 bf16 does not fit` note
in *Known limitations* applies to non-DLO (resident-weight) configurations
such as the Ref2VA setup above.

Omit the `quality` field on requests to apply this server-level `--cache-config`;
sending `quality=high` or `quality=lossless` overrides it per request. Order-1
TaylorSeer extrapolates the skipped steps' residuals rather than skipping more
steps by itself: without TaylorSeer the same `R=0.05, MC=2` profile dropped to
SSIM 0.8816 / PSNR 30.85 dB, while raising the threshold to `R=0.08, MC=3` even
with order-1 TaylorSeer dropped to SSIM 0.745 / PSNR 25.51 dB.

##### Four-card BF16 DLO Cache-DiT qualification evidence

These are single bounded qualification runs per profile, not a benchmark sweep.
Workload: FL2VA partition (`--task-type fl2va`), text-only prompt with no
first/last frame (T2VA-style conditioning, no input image), 1344x768,
`num_frames=121` requested (124 frames aligned by the pipeline) at 24 FPS, 50 inference steps,
seed 2202, fixed prompt (`A cinematic shot of a red paper boat floating down a
quiet stream.`), one request in flight. Parallelism and offload flags match the
recommended lossless configuration above (`--usp 4`, text encoder TP 4, VAE
tile/patch parallel 4, DLO, `FLASH_ATTN`). Each row ran on a fresh server as its
first request after all four NPUs cooled to a maximum temperature of 64–66 °C
(`torch.compile` was skipped by the NPU platform). Quality metrics are whole-video
ffmpeg SSIM/PSNR against this batch's `lossless` video.

| Profile | Request `quality` | Cached steps | Diffuse (s) | Speedup vs `lossless` | SSIM (All) | PSNR (dB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `lossless` reference | `lossless` | 0 | 388.77 | 1.00× | 1.0000 | exact |
| Built-in `high` (`R=0.04, MC=1`) | `high` | 15 | 225.04 | 1.73× | 0.9352 | 34.52 |
| Order-1 TaylorSeer (`R=0.05, MC=2`) above | omitted | 19 | 182.13 | 2.13× | 0.9561 | 36.95 |

Evidence scope and reproducibility notes:

- The order-1 profile's output MP4 SHA-256 (`0c56a9742aff…`) was byte-identical
  across three separate fresh-server runs and under both `cache-dit==1.5.11` and
  `cache-dit==1.5.13`. The `lossless` SHA-256 (`4f256e19bcc1…`) and built-in `high`
  SHA-256 (`31b52219fae3…`) also matched earlier runs on the same host.
- Software environment: vLLM-Omni `22978fca` (`0.34.0+npu`), vLLM `0.35.0`,
  PyTorch `2.13.0+cpu`, torch-npu `2.13.0.post1`, `cache-dit` `1.5.13`
  (upstream-pinned `1.5.11` verified to give identical output SHA-256), CANN
  `9.3.0.P253` (custom `vllm_ascend` environment rather than the official
  container image), driver `25.7.rc1`. Startup logged an AclrtGetDeviceInfo
  driver/CANN version-mismatch warning. Re-verify latency and quality on the
  official image before treating these numbers as canonical.
- Speedup column caveat: ratios above are single-pair diffuse-latency ratios,
  not guaranteed speedups. Cooled runs (start max NPU temperature <=66 °C) of the
  same order-1 profile measured 182.13 s, 196.74 s, and 216.70 s diffuse (all
  with byte-identical output), and `high` measured 205.65 s in a separate run as
  well as 225.04 s here, so cross-profile latencies overlap. Within a single
  run, tqdm step-time estimates also rose from ~3.7 s/it in the first steps to
  ~10 s/it (`lossless`), ~9 s/it (`high`), and ~8 s/it (order-1 profile) late in
  the run; the longer-running `lossless` reference spent more time in a
  thermally throttled state. The robust finding is the fidelity improvement at
  identical settings, not a fixed speedup factor.
- Thermal sensitivity on 950PR is large: in each row above, max NPU temperature
  was 64–66 °C at start and reached 98–99 °C at completion (end-of-request mean
  91.8–93.5 °C; peaks up to 106–108 °C in separate thermal traces). Under
  sustained back-to-back load, windowed mean AI Core frequency (`Aicore curFreq`)
  dropped from its 1650 MHz rated clock toward ~974–1100 MHz; in one consecutive
  sequence `high` stretched from 205.65 s (first request) to 382.53 s (third
  request) with byte-identical output (SHA-256 `31b52219fae3…`). Compare
  configurations only at matched starting temperatures or with cooldown
  intervals between requests.

#### MXFP4 online quantization

Append to switch the DiT to MXFP4 online quantization:

```bash
  --diffusion-quantization-config '{"transformer":{"method":"mxfp4"}}'
```

and remove `--enable-distributed-layerwise-offload`.

## Request examples

Identical to the eight-card recipe; see
[MiniMax-H3-NPU.md § FastH3 HTTP API examples](MiniMax-H3-NPU.md#fasth3-http-api-examples)
and the GPU recipe's full parameter table.

## Benchmarks (Ascend 950PR)

Measured with `--enable-diffusion-pipeline-profiler` on vLLM-Omni 0.28.0:
lossless rows use the recommended lossless configuration (with DLO), lossy
rows the recommended lossy configuration (EQBSA + MXFP8, without DLO). Memory
figures are per device.

| Task | Resolution | Frames | Duration (s) | Config | E2E (s) | DiT total (s) | DiT per-step (s) | DiT steps | Text encode (s) | Ref video encode (s) | Ref audio encode (s) | VAE decode (s) | Ref preprocess (s) | Post-process (s) | CPU MP4 (s) | Resident weights (GB) | Peak memory (GB) |
| ---- | ---- | ---- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| t2va | 1344x768 | 124 | 5 | lossless | 203.95 | 198.10 | 4.04 | 49 | 0.57 | NA | NA | 5.05 | NA | 0.001 | 0.23 | 3.97 | 22.2 |
| t2va | 1344x768 | 362 | 15 | lossless | 1489.17 | 1474.35 | 30.08 | 49 | 0.69 | NA | NA | 13.45 | NA | 0.001 | 0.82 | 3.97 | 32.14 |
| t2va | 1344x768 | 124 | 5 | lossy | 113.86 | 109.81 | 2.24 | 49 | 0.03 | NA | NA | 3.82 | NA | 0.001 | 0.21 | 56.99 | 64.38 |
| t2va | 1344x768 | 362 | 15 | lossy | 762.17 | 749.40 | 15.29 | 49 | 0.03 | NA | NA | 12.19 | NA | 0.001 | 0.61 | 56.99 | 74.26 |
| ref2va | 1344x768 | 124 | 5 | lossless | 745.43 | 730.22 | 14.9 | 49 | 1.16 | 8.15 | 0.13 | 5.12 | 0.41 | 0.001 | 0.28 | 3.97 | 23.82 |
| ref2va | 1344x768 | 362 | 15 | lossless | 5887.24 | 5847.57 | 119.33 | 49 | 2.54 | 22.07 | 0.23 | 13.34 | 0.81 | 0.001 | 0.70 | 3.97 | 32.53 |
| ref2va | 1344x768 | 124 | 5 | lossy | 400.40 | 387.82 | 7.91 | 49 | 0.95 | 7.05 | 0.09 | 3.91 | 0.41 | 0.001 | 0.21 | 56.6 | 66.03 |
| ref2va | 1344x768 | 362 | 15 | lossy | 3037.84 | 3001.31 | 61.24 | 49 | 2.28 | 20.64 | 0.15 | 12.1 | 0.81 | 0.001 | 0.70 | 56.6 | 74.76 |

The resident-weight figures reflect the DLO strategy difference: with DLO
(lossless rows) DiT weights live in host memory and stream through a bounded
two-slot device buffer rather than staying resident on device, while without
DLO (lossy rows) the quantized weights are resident in HBM. Peak memory stays well inside the 128 GB per-device capacity
in both cases. These numbers describe the validated shapes rather than a
general throughput guarantee.

### Eight-card qualification evidence

The following results used `quay.io/ascend/vllm-omni:v0.33.0rc1-a5`,
vLLM-Omni `0.1.dev1+g08e9267ed.npu`, vLLM-Ascend
`0.19.1rc2.dev3349+g221fb096c.d20261104`, torch-npu `2.10.0.post7`, and
MindIE-SD `3.2.0`. Output resolution was 1344x768. The 124-frame and
362-frame workloads are referred to as 5 s and 15 s respectively.

Each row is one representative successful run. Run-to-run variance and a
quality comparison were not measured. Peak memory is reported per NPU. The
T2VA FlashGen4 rows use an offline merged adapter and four denoising steps,
so they are not an equal-step comparison against the 50-step BF16 rows.

| Task | Frames | Configuration | DiT layout | Steps | E2E (s) | DiT (s) | DiT/step (s) | Peak memory (MB) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| T2VA | 124 | BF16 dense | USP8 | 50 | 137.625 | 133.701 | 2.674 | 33,445 |
| T2VA | 124 | FlashGen4 + RainFusion + MXFP8 (mix) | USP8 | 4 | 8.218 | 4.385 | 1.096 | 57,958 |
| T2VA | 362 | BF16 dense | USP8 | 50 | 761.321 | 750.742 | 15.015 | 34,562 |
| T2VA | 362 | FlashGen4 + RainFusion + MXFP8 (mix) | USP8 | 4 | 23.732 | 13.313 | 3.328 | 58,825 |
| FL2VA | 124 | BF16 dense | TP8 | 50 | 148.112 | 144.015 | 2.880 | 33,491 |
| FL2VA | 124 | RainFusion + MXFP8 (mix) | TP8 | 50 | 120.154 | 116.008 | 2.320 | 29,726 |
| FL2VA | 362 | BF16 dense | TP8 | 50 | 788.380 | 777.414 | 15.548 | 34,742 |
| FL2VA | 362 | RainFusion + MXFP8 (mix) | TP8 | 50 | 492.401 | 481.516 | 9.630 | 31,274 |
| Ref2VA | 124 | BF16 dense | TP8 | 50 | 410.165 | 399.129 | 7.983 | 33,513 |
| Ref2VA | 124 | RainFusion + MXFP8 (mix) | USP8 | 50 | 213.919 | 202.815 | 4.056 | 58,290 |
| Ref2VA | 362 | BF16 dense | TP8 | 50 | 2,802.427 | 2,771.573 | 55.431 | 41,215 |
| Ref2VA | 362 | RainFusion + MXFP8 (mix) | USP8 | 50 | 1,389.345 | 1,358.997 | 27.180 | 59,978 |

## Known limitations

- Task serving is partitioned by `--task-type`: T2VA/FL2VA and Ref2VA load
  different DiTs, so switching between them requires a restart with the other
  partition.
- H3 currently executes one generation request per diffusion batch.
- The first regional-compile request is a warmup and should not be included
  in steady-state performance measurements.
- VAE patch parallelism requires size 1 or the full DiT group size and
  supports the H3 native `tile` mode only.
- The four-card lossy configuration (EQBSA + MXFP8, start=8/end=12) is
  validated for T2VA and Ref2VA; use four-card lossless for FL2VA or
  re-validate first. The eight-card FL2VA RainFusion + MXFP8 rows are separate
  single runs and do not replace that four-card validation.
- The lossless configuration trades throughput for activation headroom via
  DLO; if your workload never approaches the maximum duration, dropping
  `--enable-distributed-layerwise-offload` may improve latency at the risk of
  OOM on longer durations.
- On a 950PR with ~86 GB HBM, USP4 bf16 does not fit; see the
  "Ref2VA on a 950PR that reports ~86 GB HBM" section above.

## Additional resources

- [MiniMax-H3.md](MiniMax-H3.md) — full GPU guide
- [MiniMax-H3-NPU.md](MiniMax-H3-NPU.md) — eight-card Atlas 800I A2 / A3
  guide (checkpoint, container, and dependency details)
- [NPU installation](../../docs/getting_started/installation/npu.md)
- [RainFusion attention](../../docs/user_guide/diffusion/attention_backends/rainfusion.md)
  — block-sparse knobs and tuning
- [Online quantization](../../docs/user_guide/quantization/online.md)
  — INT8 / MXFP8 / MXFP4
- [Cache-DiT guide](../../docs/user_guide/diffusion/cache_acceleration/cache_dit.md)
- [Supported models](../../docs/models/supported_models.md)
- [Video API](../../docs/serving/videos_api.md)
