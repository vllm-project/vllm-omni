# MiniMax H3 on Ascend 950PR / 950DT

> Joint video and audio generation — Ascend NPU deployment guide for the
> four-card Ascend 950PR / 950DT and eight-card Ascend 950PR routes

## Summary

- Vendor: MiniMaxAI
- Model: [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- Tasks: T2VA, FL2VA, and Ref2VA
- Mode: OpenAI-compatible `/v1/videos` HTTP serving
- Hardware: 4x Ascend 950PR / 950DT, or 8x Ascend 950PR
  (128 GB HBM per device unless otherwise specified)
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

The BF16 profile was qualified on an x86_64 Atlas 150 host with eight 128 GB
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

For a separate adapter, use [runtime LoRA](MiniMax-H3.md#flashgen-native-lora)
and pass the adapter in the request, or follow the fixed adapter profile
below. Never apply the adapter twice.

#### Four-step T2VA targeting RTF < 1 on eight 950PRs

This experimental profile targets a complete 15-second video with audio in
under 15 seconds. On eight 950PRs reporting 86,016 MiB of HBM each, the
upstream build completed all six measured requests but none met the target.
Eight of nine requests met it with the audio VAE optimization from
[#8813](https://github.com/vllm-project/vllm-omni/pull/8813).
See the [timings by build](#four-step-t2va-results) before comparing runs.

Use an [A5 build from source](../../docs/getting_started/installation/npu.md)
that includes [distributed RainFusion](https://github.com/vllm-project/vllm-omni/pull/10352)
and [startup LoRA fusion](https://github.com/vllm-project/vllm-omni/pull/11494)
(tested at `f9f402038c9e`). Mount all eight devices. The older images above
predate startup fusion. Install a matching [MindIE-SD SDK and native operators](../../docs/user_guide/diffusion/parallelism/mindiesd.md)
for RFv3 Mix/Eagle. Check the Python interface inside the container first:

```bash
python - <<'PY'
from inspect import signature
from mindiesd import build_rf_attention_plan
from mindiesd.parallel import ParallelState, distributed_sparse_attention

signature(ParallelState).bind(
    group=None, cp_group=None, overlap_comm=True,
    optimize_attention_pipeline=True, bsa_backend="eagle", quantized_comm=False,
)
PY
```

Set `MODEL` to the original floating-point checkpoint without a pinned
`base_schedule`. Download the [FlashGen v1 768p adapter](MiniMax-H3.md#flashgen-native-lora)
and keep its original filename. Start the server inside the container:

```bash
export MODEL=/path/to/MiniMax-H3
export FLASHGEN_LORA=/path/to/minimax_h3_t2va_flashgen_4step_v1.0_768p_bf16.safetensors
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
unset HCCL_NPU_SOCKET_PORT_RANGE

attention='{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{
  "sparse_type":"rf_v3","bsa_backend":"eagle","precision":"mix",
  "sparsity":0.9,"start_step":0,"parallel":{
    "overlap_comm":true,"rainfusion_reorder_hoist":true,
    "optimize_attention_pipeline":true,"quantized_comm":false
  }
}}}'

vllm-omni serve "$MODEL" --omni --host 127.0.0.1 --port 9098 --trust-remote-code \
  --task-type fl2va --num-gpus 8 --usp 8 --ring 1 --text-encoder-tp-size 8 \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 8 \
  --lora-backend peft --lora-path "$FLASHGEN_LORA" \
  --lora-application startup-merge --lora-scale 1.0 \
  --diffusion-attention-config "$attention" \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"},"video_vae":{"method":"mxfp8"}}' \
  --cache-config '{"minimax_h3_adaln_cache":true}' \
  --additional-config '{"video_vae_fused_ops":true}' \
  --enable-diffusion-pipeline-profiler
```

`fl2va` selects the checkpoint partition for T2VA. Startup fusion applies the
fixed adapter before online MXFP8 quantization. Omit `lora` from requests
and restart to change the adapter or scale. At a sparse step of a warm-up
request, check the MindIE-SD logs for ranks 0 through 7 reporting
`world=8 mode=rf_v3/mix`. A successful import or health check alone cannot
verify the native operators.

#### Measure end-to-end RTF

Run this block on the Linux Docker host with the server idle. Set
`CONTAINER` to the running container name. The container needs curl,
ffmpeg and ffprobe. Each measurement includes `docker exec`, the synchronous
request and writing the MP4 inside the container. RTF divides this elapsed
time by the requested 15 seconds. Server-side inference time excludes some
of that work. After timing, check the first video and audio streams with
ffprobe and decode both with ffmpeg. This recipe allows 0.2 s on either
side of 15 s for frame rounding and audio padding. The measured streams
were 15.083 s for video and 15.075 s for audio.

```bash
export CONTAINER=vllm-omni-npu
(
  set -euo pipefail
  out=$(docker exec "$CONTAINER" mktemp -d)
  measured=()
  echo "Output directory in $CONTAINER: $out"
  for run in warmup1 warmup2 run1 run2 run3; do
    start=$(date +%s%N)
    status=$(docker exec "$CONTAINER" curl -fsS --max-time 600 \
      http://127.0.0.1:9098/v1/videos/sync \
      -F 'prompt=A golden retriever running through a sunflower field at sunset' \
      -F width=1344 -F height=768 -F aspect_ratio=16:9 -F fps=24 \
      -F seed=1101 -F num_inference_steps=4 -F flow_shift=12.0 \
      -F 'extra_params={"task":"t2va","duration":15,"audio_flow_shift":3.0,"preencode_mp4":true}' \
      -D "$out/$run.headers" -o "$out/$run.mp4" -w '%{http_code}')
    elapsed=$(( $(date +%s%N) - start ))
    test "$status" = 200
    test "$elapsed" -gt 0
    docker exec "$CONTAINER" test -s "$out/$run.mp4"
    awk -v run="$run" -v ns="$elapsed" \
      'BEGIN {printf "%s %.6f s  RTF %.6f\n", run, ns/1e9, ns/15e9}'
    if [[ $run == run* ]]; then
      measured+=("$elapsed")
    fi
  done
  for run in run1 run2 run3; do
    docker exec "$CONTAINER" ffprobe -v error -show_entries stream=codec_type,duration \
      -of csv=p=0 "$out/$run.mp4" | LC_ALL=C awk -F, -v run="$run" '
        ($1 == "video" || $1 == "audio") && !($1 in valid) {
          print run, $1, $2, "s"
          valid[$1] = ($2 ~ /^[0-9]+([.][0-9]+)?$/ && $2 >= 14.8 && $2 <= 15.2)
        }
        END {
          if (!valid["video"] || !valid["audio"]) {
            print "FAIL", run, "expected both streams to last 14.8 to 15.2 s"
            exit 1
          }
        }'
    docker exec "$CONTAINER" ffmpeg -v error -xerror -i "$out/$run.mp4" \
      -map 0:v:0 -map 0:a:0 -f null -
  done
  printf '%s\n' "${measured[@]}" | sort -n | awk '
    NR == 2 {printf "Median %.6f s  RTF %.6f\n", $1/1e9, $1/15e9}
    END {ok = (NR == 3 && $1 < 15e9); print (ok ? "PASS" : "FAIL"); exit !ok}'
)
```

Exclude both warmups. Report all three times and their median alongside
the commit, image digest, MindIE-SD build and NPU topology. Each of the
three requests must take strictly less than 15 seconds. Both streams in
each response must decode and last 14.8 to 15.2 seconds, inclusive.
Inspect motion, audio level and sync on representative prompts and seeds.
Sparse attention and quantizing the fused weights can change both the
picture and the sound.

#### Four-step T2VA results

The test host had two four-NPU UB domains connected over SYS. Both builds
used vLLM-Omni `f9f402038c9e`, vLLM 0.35.0, PyTorch and torch-npu 2.13.0,
CANN 9.3.0 and MindIE-SD 3.3.4. Each row includes three timed requests after
two warm-ups. All measured outputs decoded with both audio and video.

| Audio VAE | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median RTF | Under 15 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upstream | 16.248 | 16.418 | 16.651 | 1.095 | 0/3 |
| Upstream, repeat | 16.246 | 16.396 | 16.663 | 1.093 | 0/3 |
| With #8813 | 13.350 | 13.603 | 13.870 | 0.907 | 3/3 |
| With #8813, immediately repeated | 14.272 | 14.532 | 17.839 | 0.969 | 2/3 |
| With #8813, after cooling and restarting | 13.337 | 13.669 | 13.737 | 0.911 | 3/3 |

The launch command works with either decoder. To reproduce the optimized
rows, apply the [full #8813 diff](https://github.com/vllm-project/vllm-omni/pull/8813/files)
(all five commits through `e3911729c9e7`) to the tested revision before
building. When resolving the import in
`vae.py`, keep both existing imports from `.ops` and add the import from
`.npu.audio_tconv`. Some development builds already include an earlier
version. Check the startup log for `7 stage ConvTranspose1d + 127 UpSample1d`
on each rank before applying the change again.

In the first group for each build, median `MiniMaxH3Pipeline.audio_vae.decode_latent`
in the `x-stage-durations` response header fell from 3.039 s to 0.120 s.
The immediate repeat missed the target despite a median RTF below 1.
Record starting temperatures and whether requests ran back to back.

### Ref2VA on a 950PR that reports ~86 GB HBM

On a 950PR whose `npu-smi` reports 86016 MB, `--usp 4` shards the sequence
and each card holds a full copy of the weights. The Ref2VA DiT is about 62 GB in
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
(lossless rows) DiT weights live in host memory and only the active layer
stays on the device, while without DLO (lossy rows) the quantized weights are
resident in HBM. Peak memory stays well inside the 128 GB per-device capacity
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
