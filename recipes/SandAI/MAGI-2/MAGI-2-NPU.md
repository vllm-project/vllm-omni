# MAGI-2 on Ascend NPUs

## Interactive recipe

Start with the [Ascend installation guide](../../../docs/getting_started/installation/npu.md)
and check which pipeline your vLLM-Omni build provides.
The interactive recipe uses `Magi2VideoPipeline` with BF16 weights. Select
your eight-device profile to generate the launch command.

| Hardware | Host memory settings |
| --- | --- |
| [Ascend 910B](https://recipes.vllm.ai/sand-ai/MAGI-2?hardware=ascend_910b) | Use unpinned staging and 16,384-row MoE chunks. Leave `magi2_dlo_cache_gib` unset. |
| [Ascend 910C (A3)](https://recipes.vllm.ai/sand-ai/MAGI-2?hardware=ascend_910c) | Use eight logical NPUs and reserve 16 GiB of pinned cache per worker. See the [tested A3 image command](#ascend-a3) for `Magi2BasePipeline`. |
| [Ascend 950PR](https://recipes.vllm.ai/sand-ai/MAGI-2?hardware=ascend_950pr_8x) | Use unpinned staging and 16,384-row MoE chunks. Leave `magi2_dlo_cache_gib` unset. |
| [Ascend 950DT](https://recipes.vllm.ai/sand-ai/MAGI-2?hardware=ascend_950dt) | Reserve 16 GiB of pinned cache per worker, in addition to weights and staging. |

All four profiles request text TP8 and VAE8 with rank-local offload.
These combinations still need end-to-end validation. Start with the
[asynchronous text request](MAGI-2-requests.md#text) and
[download the result](MAGI-2-requests.md#poll-and-download).

## ModelSlim checkpoints

On Ascend 950, use this checkout with `Magi2VideoPipeline`, vLLM 0.36.0
as pinned in the [NPU Dockerfile](../../../docker/Dockerfile.npu), and a
MindIE-SD build with D512 MX MHMoE and RainFusion support. The older vLLM
0.35.0 package lacks the KV cache planning API this checkout imports.

[Mount the export](#mount-the-checkpoint) at `/models/MAGI-2` in place of the
BF16 checkpoint. Both `base/` and `text_encoder/` should contain
`quant_model_description.json`, `quant_model_weights.safetensors.index.json`
and the indexed shards. Keep the tokenizer, processor, codecs and
`base/audio_latent_stats.safetensors`.

Omit `--diffusion-quantization-config` for automatic detection. The export
must use groups of 32. Routed experts can use W8A8 MXFP8 or W4A4 MXFP4.
Attention, shared and modality experts and the quantized text projections
use MXFP8 in both cases. An explicit configuration can validate the export
using only `transformer`, `transformer.shared_experts` and `text_encoder`.
The loader rejects other prefixes, including per-layer opt-outs set to
`null`. For MXFP4, keep `mxfp4_scale_alg=0` and `mxfp4_recipe="default"`.

Each worker assembles its local expert banks, attention projections and
E8M0 scales once on CPU during initialization. Rank-local distributed layerwise
offload (DLO) then packs the buffers in pinned host memory for asynchronous layerwise prefetch.
Budget pinned memory for the full local shard. Keep `pin_cpu_memory=true`
and `--dlo-no-use-allgather`. Omit `magi2_dlo_cache_gib` and
`magi2_dlo_retain_resident`. Disable HSDP, weight broadcast and LoRA.

### Offline MX with sparse attention

Run this command inside the container. Keep `--dtype bfloat16` and use TP1
for the quantized text encoder. RainFusion precision is independent of the
checkpoint format.

```bash
export MODEL_PATH=/models/MAGI-2

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
VLLM_TARGET_DEVICE=npu \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 \
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=7200 \
vllm serve "$MODEL_PATH" \
  --omni \
  --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 \
  --port 8000 \
  --max-num-seqs 1 \
  --num-gpus 8 \
  --dtype bfloat16 \
  --diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"mix","sparsity":0.8,"dense_steps":[0,1,14,15]}}}' \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 8 \
  --ring-degree 1 \
  --text-encoder-tp-size 1 \
  --vae-patch-parallel-size 8 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --enable-distributed-layerwise-offload \
  --dlo-no-use-allgather \
  --dlo-resident-layers 0 \
  --init-timeout 7200 \
  --stage-init-timeout 7200
```

## Builds with Magi2BasePipeline

The rest of this guide applies to [MAGI-2](https://huggingface.co/sand-ai/MAGI-2)
builds that register `Magi2BasePipeline`. The [MX examples](#quantization-config)
also require NPU MX support.

One server handles [T2V](#online-t2v) from a prompt,
[I2V](#online-i2v) from a first frame and [Ref2V](#online-ref2v) from
ordered reference videos. Send one request at a time.

On a single Ascend A3 host with eight 64 GiB NPUs, use the
[A3 BF16 command](#ascend-a3) for TP1 and Ulysses 8 (USP8).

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

Allocate eight NPUs on one host. The server streams transformer
layers from host memory using distributed layerwise offload (DLO).
For BF16, budget up to 128 GiB of pinned host memory for the cache alone
(16 GiB per worker), plus memory for weights, staging and the runtime.

## Software environment

### Choose an image

Run the pull command for your hardware on the host. Use the same image
tag when [starting the NPU container](../../../docs/getting_started/installation/npu.md)
with a compatible host driver.

| Hardware | Pull command |
| --- | --- |
| Ascend A2 | `docker pull quay.io/ascend/vllm-omni:magi-2` |
| Ascend A3 | `docker pull quay.io/ascend/vllm-omni:magi-2-a3` |
| Ascend A5 (950DT) | `docker pull quay.io/ascend/vllm-omni:magi-2-a5` |

The eight-device A2 setup and the combined text TP8 and VAE8 launch on 950DT still need end-to-end validation.

### Reference environment

The table records the 950DT reference run. Package versions may differ
between images.

| Component | 950DT reference environment |
| --- | --- |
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

The A3 command requires `Magi2BasePipeline` and MindIE-SD with RainFusion RF-v2 support for grouped query attention (GQA) and log-sum-exp (LSE) output.

## Checkpoint and setup

### Download the weights

On the host, choose a writable directory with at least 1 TiB of free space.
The five components take about 955 GiB. If you already have the complete
checkpoint, skip the download and [mount it in the container](#mount-the-checkpoint).

```bash
export MODEL_DIR=/data/MAGI-2
mkdir -p "$MODEL_DIR"
python -m pip install huggingface_hub

hf download sand-ai/MAGI-2 --local-dir "$MODEL_DIR/base"
hf download sand-ai/MAGI-2-TurboVAED --local-dir "$MODEL_DIR/turbo_vae"
hf download Qwen/Qwen3.5-27B --local-dir "$MODEL_DIR/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$MODEL_DIR/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$MODEL_DIR/ear_vae"
```

The `sand-ai/MAGI-2` repository stores the transformer shards at its root.
Download them into `base/` and pass the parent directory to `vllm serve`.
Check that the following files are present before starting the server.

| Directory | Contents |
| --- | --- |
| `base/` | 41 transformer shards, `model.safetensors.index.json` and `audio_latent_stats.safetensors` |
| `turbo_vae/` | `config.json` and `model.safetensors` for the Turbo video decoder |
| `text_encoder/` | Qwen3.5-27B weights, processor and tokenizer with a chat template |
| `vae/` | Wan2.2 image encoder weights (`Wan2.2_VAE.pth`) |
| `ear_vae/pretrained_weight/` | EAR audio codec weights (`ear_vae_44k.pyt`) |

### Mount the checkpoint

Run this example in Bash on the host. For A2 or A5, replace the A3 image with the [matching image](#choose-an-image).

- If you skipped the download, set `MODEL_DIR` to the directory containing all five components.
- If the checkpoint uses symlinks, mount their targets at the same paths inside the container.
- If the host provides `/etc/hccn.conf`, add `-v /etc/hccn.conf:/etc/hccn.conf:ro` to the command.

```bash
docker run --rm -it --name magi2 \
  --network host --shm-size 128g --ulimit memlock=-1:-1 \
  --device=/dev/davinci{0..7} \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "${MODEL_DIR:?Set MODEL_DIR to the checkpoint directory}:/models/MAGI-2:ro" \
  --entrypoint /bin/bash quay.io/ascend/vllm-omni:magi-2-a3
```

For RainFusion or MXFP8 experts, install MindIE-SD inside the container in the same Python environment as `vllm`.

```bash
pip install mindiesd
```

### Optional network interface selection

If the host has multiple interfaces, run `ip -br -4 addr` on the host. Set the interface name and IPv4 address in the container before starting the server.

```bash
export HCCL_SOCKET_IFNAME=eth0
export GLOO_SOCKET_IFNAME="$HCCL_SOCKET_IFNAME"
export HCCL_IF_IP=192.0.2.10
```

## Online serving

### Start the server

Run one command inside the container.

- **Ascend A2** — [BF16](#ascend)
- **Ascend A3** — [BF16 with RainFusion](#ascend-a3)
- **Ascend A5** — [BF16](#ascend) or [W8A8F8 with sparse attention](#ascend-a5)

#### Ascend

```bash
export MODEL_PATH=/models/MAGI-2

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

#### Ascend A3

```bash
export MODEL_PATH=/models/MAGI-2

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
  --diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"bf16","sparse_type":"rf_v2","sparsity":0.0,"image_sparsity":0.0}}}' \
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
  --custom-pipeline-args '{"magi2_dlo_cache_gib":16,"magi2_moe_chunk_rows":32768}' \
  --init-timeout 7200 \
  --stage-init-timeout 7200
```

#### Ascend A5

On Ascend 950, this command enables online MXFP8 for all experts and
the QKV and output projections. Keep `--dtype bfloat16`. RainFusion uses
`mix` precision independently of the weight quantization setting.

```bash
export MODEL_PATH=/models/MAGI-2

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

The [BF16 command](#ascend) omits the quantization flag. The
[MXFP8 command](#ascend-a5) includes it. To change modes,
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

The [A3 BF16 command](#ascend-a3) already lowers the limit to 32768.
On other devices, adjust the limit to fit the available HBM.
Smaller chunks can reduce peak memory use during expert computation but
may increase latency.

For the [general BF16 command](#ascend), replace the `--custom-pipeline-args` line to try 125,000 rows
per chunk while keeping the 16 GiB cache.

```bash
  --custom-pipeline-args '{"magi2_dlo_cache_gib":16,"magi2_moe_chunk_rows":125000}' \
```

For MXFP8 and Mixed, add only the chunk limit.

```bash
  --custom-pipeline-args '{"magi2_moe_chunk_rows":125000}' \
```

### Optional RainFusion attention

The following example uses `mix` precision on Ascend 950 and is included in the [MXFP8 command](#ascend-a5). On A3, keep the BF16 attention configuration in the [A3 command](#ascend-a3).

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

From the host, run `docker exec -it magi2 bash` to open a second shell. Wait for HTTP 200, then run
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
