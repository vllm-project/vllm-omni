# MAGI-2 on Ascend NPUs

## Interactive recipe

Start with the [Ascend installation guide](../../../docs/getting_started/installation/npu.md)
and check which pipeline your vLLM-Omni build provides.
The interactive recipe uses `Magi2VideoPipeline` with BF16 weights. Select
your eight-device profile to generate the launch command.

| Hardware | Host memory settings |
| --- | --- |
| [Ascend 950DT](https://recipes.vllm.ai/sand-ai/MAGI-2?hardware=ascend_950dt) | Reserve 16 GiB of pinned cache per worker, in addition to weights and staging. |
| [Ascend 910B](https://recipes.vllm.ai/sand-ai/MAGI-2?hardware=ascend_910b) and [950PR](https://recipes.vllm.ai/sand-ai/MAGI-2?hardware=ascend_950pr_8x) | Use unpinned staging and 16,384-row MoE chunks. Leave `magi2_dlo_cache_gib` unset. |

All three profiles request text TP8 and VAE8 with rank-local offload.
The [Ascend 910B (A2) end-to-end baseline](#ascend-910b-a2-end-to-end-baseline)
covers the eight-card 910B profile. The 950DT and 950PR profiles still need
end-to-end validation. Start with the
[asynchronous text request](MAGI-2-requests.md#text) and
[download the result](MAGI-2-requests.md#poll-and-download).

## Ascend 910B (A2) end-to-end baseline

This profile runs `Magi2VideoPipeline` with BF16 weights on eight Ascend 910B3
devices (64 GB HBM per device) using the `ascend_910b` settings: text TP8,
Ulysses 8, VAE8, rank-local DLO with no resident transformer layers,
`--vae-parallel-mode tile`, unpinned host staging, 16,384-row MoE chunks, and
no `magi2_dlo_cache_gib` value. Send one request at a time.

### Environment

| Component | Validated environment |
| --- | --- |
| Container image | `quay.io/ascend/vllm-ascend:nightly-main` (`30d82b1703cc`, `quay.io/ascend/vllm-ascend@sha256:8975dbede54d1c578d5a3c5ec4eebf4d5ced0cddbfa11fd100faf75f93727c2a`) (historical nightly build, superseded 2026-12-28; digest retained for provenance, no longer pullable by digest from quay.io) |
| vLLM | `0.36.0+empty` |
| CANN | `9.3.0.P036` |
| vLLM-Omni | `0.36.0+a32a4967.npu` from `upstream/main` commit `a32a4967` |
| Accelerator | 8 × Ascend 910B3, 64 GB HBM per device |

The image supplies vLLM, vLLM-Ascend and CANN. It does not include
vLLM-Omni; mount a checkout at commit `a32a4967` and install it in the
container before serving. Prepare the
[checkpoint layout](#checkpoint-and-setup) and make `curl`, `awk` and
`ffmpeg` available in the container.

From the checkout root inside the container, install vLLM-Omni:

```bash
cd /path/to/vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e . --no-build-isolation \
  --extra-index-url https://ascend.devcloud.huaweicloud.com/cann/pypi/simple
```

### Start the server

Replace `/path/to/vllm-omni` and `/path/to/MAGI-2` with the mounted paths
inside the container. `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` maps eight
devices; change the list when the host allocates other device IDs.

`HCCL_SOCKET_IFNAME` must name the host's active network interface. This
nightly image does not include `iproute2`, so the command reads the default
route interface from `/proc/net/route` instead of calling `ip route`.

```bash
cd /path/to/vllm-omni
export MODEL_PATH=/path/to/MAGI-2
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_SOCKET_IFNAME=$(awk 'NR > 1 && $2 == "00000000" {print $1; exit}' /proc/net/route)
if [ -z "$HCCL_SOCKET_IFNAME" ]; then
  echo "No default-route interface found in /proc/net/route" >&2
  exit 1
fi
export VLLM_TARGET_DEVICE=npu
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200
export VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=7200

vllm serve "$MODEL_PATH" \
  --omni \
  --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 \
  --port 8000 \
  --max-num-seqs 1 \
  --num-gpus 8 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 8 \
  --ulysses-a2a-backend auto \
  --ring-degree 1 \
  --text-encoder-tp-size 8 \
  --vae-patch-parallel-size 8 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --enable-distributed-layerwise-offload \
  --dlo-no-use-allgather \
  --dlo-resident-layers 0 \
  --custom-pipeline-args '{"magi2_moe_chunk_rows":16384}' \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}' \
  --init-timeout 7200 \
  --stage-init-timeout 7200
```

The server reached `/health` HTTP 200 after 120 seconds, as recorded in
`logs/driver.log` of the
[immutable A2 evidence revision at `db07de90`](https://github.com/HowYoung0202/vllm-omni/tree/db07de904157b424abd0f5142980ca2a78aa0fde),
whose README maps each raw artifact to the baseline cases below.

### Baseline requests

From a second shell in the container, wait for the [readiness check](#check-readiness)
and submit requests with the [MAGI-2 request examples](MAGI-2-requests.md).
The requests use 1280×720, 25 fps, seed 42 and one request at a time. The
D01, D02 and D05 inputs are the accuracy samples in
[`tests/e2e/accuracy/magi2/inputs/`](../../../tests/e2e/accuracy/magi2/README.md).
Pass `sample_enhanced_t2v.json` with `-F 'prompt=<...'` as in
[Text variations](MAGI-2-requests.md#text-variations). For D01, pass
[sample_000.txt](../../../tests/e2e/accuracy/magi2/inputs/sample_000.txt)
with `-F 'prompt=<sample_000.txt'` and upload
[sample_000.jpeg](../../../tests/e2e/accuracy/magi2/inputs/sample_000.jpeg)
in place of `first.jpeg`. For D02, use
[sample_001.txt](../../../tests/e2e/accuracy/magi2/inputs/sample_001.txt)
and
[sample_001.jpeg](../../../tests/e2e/accuracy/magi2/inputs/sample_001.jpeg)
the same way. For Ref2V, use a local 2–30 second MP4 or MOV clip as
`clip.mp4` with the [video reference example](MAGI-2-requests.md#video-ref).

All measured requests include `-F model=auto`, `size=1280x720`, `fps=25`,
`seed=42` and `num_inference_steps`. D05, D01 and D02 were submitted with
`seconds=10`. Warmup is a single-step request (`num_inference_steps=1`) and
the other cases use 16 steps. Warmup and T2V sent `extra_params` as an empty
JSON object (`{}`). D05 passes
`{"resolution":"720p","aspect_ratio":"16:9"}`; D01 and D02 pass
`{"resolution":"720p","aspect_ratio":"16:9","first_frame":0}`; Ref2V passes
`{"first_frame":false,"reference_groups":[{"video":0}]}`. D01 and D02 upload
the first frame with `input_reference`, and Ref2V uploads the reference clip
with `input_references`.

| Case | Request | Reference input | Output | Steps | End-to-end (s) |
| --- | --- | --- | ---: | ---: | ---: |
| Warmup | Text | — | 4 s | 1 | 235 |
| T2V | Text, official recipe prompt | — | 4 s | 16 | 2357 |
| D05 | Structured T2V | `sample_enhanced_t2v.json` | 10 s | 16 | 2438 |
| D01 | First-frame I2V | `sample_000.txt`, `sample_000.jpeg` | 10 s | 16 | 2456 |
| D02 | First-frame I2V | `sample_001.txt`, `sample_001.jpeg` | 10 s | 16 | 2425 |
| Ref2V | Video reference | T2V output above, SHA-256 `cdb51cfb3db39b340aebdffa8be0ffde15751143233a63368094b27fcca06811` | 4 s | 16 | 2360 |

End-to-end time is wall-clock from the `POST /v1/videos` submission to
polling reaching terminal `completed`. It includes server-side encoding and
excludes the `/content` download, server startup and the warmup; the
collection script stops the clock before the `/content` GET. The measured
Ref2V reference input was the T2V output above, saved as `clip.mp4`. These
are single-run qualification measurements, not a benchmark. This baseline is
a single qualification run on that historical image; it should not be
presented as a currently reproducible deployment until verified separately on
an accessible equivalent image.

### Output and resource measurements

Every request produced H.264 1280×720 video at 25 fps with AAC 44.1 kHz stereo
audio. Ten-second outputs contain 250 frames, matching the frame specification
of the [accuracy samples](../../../tests/e2e/accuracy/magi2/README.md).
Four-second outputs contain 102 frames, including two encoder tail padding
frames.

Peak HBM on any single device was 41,939 / 65,536 MB (63.99%). AICore
utilization reached 100%, load was balanced across the eight devices, and no
OOM occurred. Memory and utilization were sampled with `npu-smi` at a
2-second target interval (observed median 3 seconds).

## Builds with Magi2BasePipeline

The rest of this guide applies to [MAGI-2](https://huggingface.co/sand-ai/MAGI-2)
builds that register `Magi2BasePipeline`. The [MX examples](#quantization-config)
also require NPU MX support.

One server handles [T2V](#online-t2v) from a prompt,
[I2V](#online-i2v) from a first frame and [Ref2V](#online-ref2v) from
ordered reference videos. Send one request at a time.

| Setting | Example |
| --- | --- |
| Video | 1280×720, 25 fps, 10 seconds (250 frames) |
| Audio | 44.1 kHz stereo |
| Sampling | 16 denoising steps, seed 42 |
| Transformer | BF16 by default, [optional MX quantization](#quantization-config), eager execution, TP1, Ulysses 8 (USP8), MoE head parallelism 8 (HP8) |
| Text encoder | Qwen3.5-27B with tensor parallelism across the same eight ranks (TP8) |
| Video decoder | Turbo VAE with eight-way temporal tile parallelism (VAE8) |
| Weight offload | Rank-local DLO, zero resident transformer layers, 16 GiB pinned cache per rank for BF16 only |

## Hardware

Allocate eight NPUs on one host. The reference run used eight Ascend
950DT devices with 96 GiB of HBM each. The server streams transformer
layers from host memory using distributed layerwise offload (DLO).
For BF16, budget up to 128 GiB of pinned host memory for the cache alone
(16 GiB per worker), plus memory for weights, staging and the runtime.

## Software environment

Reuse the vLLM 0.35.0 container only to reproduce the early 950DT TP1
records. The A2 baseline pairs with vLLM 0.36.0; see its
[environment table](#ascend-910b-a2-end-to-end-baseline). The table below
records the historical 950DT reference environment. The combined text TP8
and VAE8 launch for `Magi2BasePipeline` on 950DT still needs end-to-end
validation. For A2, select a matching
[NPU image](../../../docs/getting_started/installation/npu.md)
and host driver. The eight-card A2 deployment with `Magi2VideoPipeline` is
covered in the
[Ascend 910B (A2) end-to-end baseline](#ascend-910b-a2-end-to-end-baseline).

| Component | Reference environment |
| --- | --- |
| Container image | `quay.io/ascend/vllm-omni:nightly-20261221-9946268-a5` |
| Host OS and driver | openEuler 24.03 LTS-SP3, Ascend driver `25.6.rc3.1` |
| Container OS and Python | Ubuntu 22.04.5 LTS, aarch64, Python 3.12.13 |
| CANN | `9.3.0.P253` |
| PyTorch and torch_npu | `2.13.0+cpu` and `2.13.0.post1` |
| vLLM and vLLM-Ascend | `0.35.0+empty` and `0.30.0.post2.dev232+ge1ee54b6c` |
| vLLM-Omni | This checkout installed in the server's Python environment |
| Transformers and Diffusers | `5.19.0` and `0.42.1` |
| Command-line tools | `curl`, `ffmpeg` and `ffprobe` |

Keep the image's CANN environment and matched PyTorch and `torch_npu`
packages. Native BF16 grouped matmul (GMM) works without MindIE-SD.

For MXFP8 experts and RainFusion on Ascend 950, install the latest
MindIE-SD `dev` branch inside the serving container. Use the same Python
environment as `vllm`, with Git, the CANN development environment and
[MindIE-SD dependencies](https://gitcode.com/Ascend/MindIE-SD/blob/dev/docs/en/installation.md)
already installed. The command builds against the container's PyTorch
and `torch_npu` and reinstalls MindIE-SD even if its version is unchanged.

```bash
python -m pip install --no-build-isolation --no-deps --force-reinstall \
  "mindiesd @ git+https://gitcode.com/Ascend/MindIE-SD.git@dev"
```

## Checkpoint and setup

Use an existing Base checkpoint or follow the
[weight download commands](README.md#prepare-the-checkpoint) to assemble
one. Allow about 955 GiB of disk space. The checkpoint directory should
contain the following subdirectories.

| Directory | Contents |
| --- | --- |
| `base/` and `turbo_vae/` | MAGI-2 transformer shards, audio latent statistics and Turbo video decoder |
| `text_encoder/` | Qwen3.5-27B weights, processor and tokenizer with a chat template |
| `vae/` | Wan2.2 image encoder weights (`Wan2.2_VAE.pth`) |
| `ear_vae/pretrained_weight/` | EAR audio codec weights (`ear_vae_44k.pyt`) |

Mount the repository checkout and the checkpoint in the container. Mount
the checkpoint read-only. If any weights are symlinks, make sure their
targets are also accessible inside the container. If the host provides an
HCCL topology file, mount it read-only where HCCL expects it in the container.

From the host, replace `YOUR_CONTAINER` with the running container name.

```bash
docker exec -it YOUR_CONTAINER bash
```

## Online serving

### Start the server

Replace the example paths with the repository and checkpoint directories
inside the container. Select the eight allocated devices. The settings below apply
only to this server and its workers. The HTTP request, model execution RPC and
background output each have a separate 600-second default timeout.
A ten-second video can take longer, so the example sets all three to
7,200 seconds.

Keep `pin_cpu_memory` at its default of `true` in all modes. Each
rank streams its own expert weights, so the launch disables weight
AllGather. Text TP8 and VAE8 reuse the transformer ranks. VAE8 distributes
video decoding only. Audio decoding stays on rank 0.

Choose one of the following commands. Both use the same BF16 checkpoint.

#### BF16

```bash
cd "/path/to/vllm-omni"
export MODEL_PATH="/path/to/MAGI-2"

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
VLLM_TARGET_DEVICE=npu \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 \
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=7200 \
vllm serve "$MODEL_PATH" \
  --omni \
  --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 \
  --port 8000 \
  --max-num-seqs 1 \
  --num-gpus 8 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 8 \
  --ring-degree 1 \
  --text-encoder-tp-size 8 \
  --vae-patch-parallel-size 8 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --enable-distributed-layerwise-offload \
  --dlo-no-use-allgather \
  --dlo-resident-layers 0 \
  --custom-pipeline-args '{"magi2_dlo_cache_gib":16}' \
  --init-timeout 7200 \
  --stage-init-timeout 7200
```

#### W8A8F8 with sparse attention

On Ascend 950, this command enables online MXFP8 for all experts and
the QKV and output projections. Keep `--dtype bfloat16`. RainFusion uses
`mix` precision independently of the weight quantization setting.

```bash
cd "/path/to/vllm-omni"
export MODEL_PATH="/path/to/MAGI-2"

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
VLLM_TARGET_DEVICE=npu \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 \
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=7200 \
vllm serve "$MODEL_PATH" \
  --omni \
  --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 \
  --port 8000 \
  --max-num-seqs 1 \
  --num-gpus 8 \
  --dtype bfloat16 \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}' \
  --diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"mix","sparsity":0.8,"dense_steps":[0,1,14,15]}}}' \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 8 \
  --ring-degree 1 \
  --text-encoder-tp-size 8 \
  --vae-patch-parallel-size 8 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --enable-distributed-layerwise-offload \
  --dlo-no-use-allgather \
  --dlo-resident-layers 0 \
  --init-timeout 7200 \
  --stage-init-timeout 7200
```

### Quantization config

The [BF16 command](#bf16) omits the quantization flag. The
[MXFP8 command](#w8a8f8-with-sparse-attention) includes it. To change modes,
use at most one `--diffusion-quantization-config` line per command.
For MXFP8 and Mixed, keep rank-local DLO enabled and omit
`magi2_dlo_cache_gib`. The checkpoint cache requires unquantized BF16 weights.

| Mode | Routed experts | Shared and modality experts, QKV and output projections |
| --- | --- | --- |
| BF16 (omit the flag) | BF16 | BF16 |
| MXFP8 | MXFP8 | MXFP8 |
| Mixed | MXFP4 | MXFP8 |

Use **MXFP8** for all experts and both attention projections.

```bash
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}' \
```

Use **mixed precision** to run only the routed experts in MXFP4.

```bash
  --diffusion-quantization-config '{"transformer":{"method":"mxfp4"},"transformer.shared_experts":{"method":"mxfp8"}}' \
```

The flag sets `quantization_config` at startup. `transformer` sets the
default format for the modules in the table. The mixed configuration
overrides `transformer.shared_experts` for both shared expert types and
the two projections (`linear_qkv` and `linear_proj`). Router weights stay
FP32, and Split/Merge stay BF16.

### Optional MoE chunking

Native MoE and NPU MHMoE process up to `250000` token rows per chunk by
default. Set `magi2_moe_chunk_rows` to a positive integer to change the
limit or to `0` to disable chunking.

On Ascend A2/A3, you may need to lower the limit to fit the available HBM.
Smaller chunks can reduce peak memory use during expert computation but
may increase latency.

For BF16, replace the `--custom-pipeline-args` line to try 125,000 rows
per chunk while keeping the 16 GiB cache.

```bash
  --custom-pipeline-args '{"magi2_dlo_cache_gib":16,"magi2_moe_chunk_rows":125000}' \
```

For MXFP8 and Mixed, add only the chunk limit.

```bash
  --custom-pipeline-args '{"magi2_moe_chunk_rows":125000}' \
```

### Optional RainFusion attention

RainFusion uses block-sparse attention to reduce computation during denoising.
The [MXFP8 command](#w8a8f8-with-sparse-attention) already includes this option.

```bash
--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"mix","sparsity":0.8,"dense_steps":[0,1,14,15]}}}'
```

| `block_sparse` parameter | Values |
| --- | --- |
| `precision` | Use `mix` on Ascend 950 and `bf16` on A2/A3. |
| `sparsity` | Video block drop rate in [0, 1). Default 0.8. Use 0 for full attention. |
| `dense_steps` | Zero-based steps that use all blocks. For 16 steps, `[0,1,14,15]` selects the first two and last two. |

### Optional mHC fusion

MAGI-2 Base enables mHC fusion by default for supported BF16 inputs on
Ascend 950. The fused mHC kernels use approximate computations that
may reduce numerical precision.

To preserve native mHC precision, set the following environment variable
before starting or restarting the server.

```bash
export MAGI2_BASE_MHC_FUSION=0
```

### Check readiness

Open a second shell in the same container. Wait for HTTP 200, then run
one request at a time in a writable directory. The synchronous endpoint
returns an MP4 directly. Set `seconds` to an integer from 1 to 30.

```bash
curl --noproxy '*' -fsS -o /dev/null -w 'HTTP=%{http_code}\n' http://127.0.0.1:8000/health
```

### Online T2V

```bash
curl --noproxy '*' -fsS --connect-timeout 10 --max-time 7500 \
  "http://127.0.0.1:8000/v1/videos/sync" -H 'Accept: video/mp4' \
  --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -w 'HTTP=%{http_code}\n' -o "online-t2v.mp4"
```

### Online I2V

Place `first.png` in the client directory or change the file path below.
The first frame accepts JPEG, PNG or WebP up to 30 MiB.

```bash
curl --noproxy '*' -fsS --connect-timeout 10 --max-time 7500 \
  "http://127.0.0.1:8000/v1/videos/sync" -H 'Accept: video/mp4' \
  --form-string 'prompt=The fox walks forward through the snow.' \
  -F "input_references=@first.png" \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -w 'HTTP=%{http_code}\n' -o "online-i2v.mp4"
```

### Online Ref2V

Place `clip1.mp4` and `clip2.mp4` in the client directory. Upload order
determines `ref_1` and `ref_2`. For a single video, omit the second
`input_references` field and refer only to `ref_1`. Each MP4 or MOV must
be 2–30 seconds and at most 50 MiB. Use at most 10 videos and 60 seconds total.

```bash
curl --noproxy '*' -fsS --connect-timeout 10 --max-time 7500 \
  "http://127.0.0.1:8000/v1/videos/sync" -H 'Accept: video/mp4' \
  --form-string 'prompt=A red fox like ref_1 walks through fresh snow while wind moves the pine branches as in ref_2.' \
  -F "input_references=@clip1.mp4" \
  -F "input_references=@clip2.mp4" \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -w 'HTTP=%{http_code}\n' -o "online-ref2v.mp4"
```

### Optional asynchronous requests

For longer requests, use the same multipart fields
with `POST /v1/videos`. Omit the MP4 accept header and save the returned
JSON response. Save one job file per request.

```bash
url="http://127.0.0.1:8000/v1/videos"
curl --noproxy '*' -fsS "$url" \
  --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -o "job.json"
```

To resume, read the saved ID and check the status without resubmitting.

```bash
id=$(python -c 'import json,sys; print(json.load(sys.stdin)["id"])' < "job.json")
job="http://127.0.0.1:8000/v1/videos/$id"
echo "$job"
curl --noproxy '*' -fsS "$job"
```

When the status is `completed`, download the MP4.

```bash
curl --noproxy '*' -fsS "$job/content" -o "async-t2v.mp4"
```
