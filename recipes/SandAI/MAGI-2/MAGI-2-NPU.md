# MAGI-2 online serving on Ascend NPUs

Serve [sand-ai/MAGI-2](https://huggingface.co/sand-ai/MAGI-2) on eight
NPUs and save a video with audio directly from a synchronous HTTP request.
Start one server, then try [text to video](#online-t2v),
[a locked first frame](#online-i2v) or [two video references](#online-ref2v).
Send one request at a time.

Use a build that includes `Magi2VideoPipeline` from
[the MAGI-2 implementation](https://github.com/vllm-project/vllm-omni/pull/13235).
For the Preview checkpoint, use the [Preview NPU recipe](../MAGI-2-preview/MAGI-2-preview-NPU.md).

## Choose a launch configuration

Use eight NPUs on one host. Both configurations use BF16, Ulysses 8 and
rank-local distributed layerwise offload (DLO). Each worker streams its
own expert weights, so keep weight AllGather disabled.

| Hardware | Host memory and launch settings |
| --- | --- |
| [8× Ascend 950DT](#start-the-server-on-950dt) | Keep host pinning enabled. The checkpoint cache needs 16 GiB per rank, or 128 GiB total, in addition to weights and staging buffers. |
| [8× Ascend 910B, 64 GB each](#start-the-server-on-910b) | Use unpinned staging, no checkpoint cache and 16,384 rows per MoE chunk. |

Both commands use text encoder TP8 and eight-way VAE tile parallelism
(VPP8). This combination still needs end-to-end validation. See
[Validation](#validation) for the configurations tested on each device.

### Expert precision

Use BF16 for MAGI-2 [multi-head experts](../../../vllm_omni/diffusion/models/magi2/layers/npu/mh_moe.py)
on Ascend. These experts do not support MXFP8. The `mix` setting for
[RainFusion](#optional-rainfusion-attention) controls attention precision only.

## Prepare the container and checkpoint

| Hardware | Reference software environment |
| --- | --- |
| 950DT | vLLM 0.35.0, Python 3.12.13, CANN `9.3.0.P253`, PyTorch `2.13.0+cpu` and `torch_npu` `2.13.0.post1` from the same image |
| 910B | vLLM 0.35.0, PyTorch `2.13.0`, `torch_npu` `2.13.0.post1` and Transformers `5.17.0` |

1. Set up [Ascend support](../../../docs/getting_started/installation/npu.md) and HCCL for the host.
2. [Assemble the checkpoint](README.md#prepare-the-checkpoint) on the host. Allow about 955 GiB for the five components.
3. Mount the repository at `/work` and the checkpoint read-only at `/models/MAGI-2`. Make any symlink targets visible to every worker. If the host supplies an HCCL topology file, mount it read-only where HCCL expects it.
4. Open a shell inside the container. The client examples use `curl`, Python and `ffprobe` in a second shell in the same container.

## Start the server on 950DT

Select the eight allocated devices and point `MODEL_PATH` at the directory
containing `base/`, `turbo_vae/`, `text_encoder/`, `vae/` and `ear_vae/`.
For optional [MindIE-SD operators](#optional-mindie-sd-operators-on-950dt),
set the operator paths before starting the server.
If the host cannot pin 128 GiB for the cache, omit the
`--custom-pipeline-args` line. Keep the other DLO settings.

```bash
cd /work
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_PATH="/models/MAGI-2"

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
VLLM_TARGET_DEVICE=npu \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 \
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=7200 \
vllm serve "$MODEL_PATH" --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 --ring-degree 1 \
  --text-encoder-tp-size 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 0 \
  --custom-pipeline-args '{"magi2_dlo_cache_gib":16}' \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 7200 --stage-init-timeout 7200
```

### Optional MoE chunking on 950DT

To reduce temporary device memory on 950DT, replace the
`--custom-pipeline-args` value with
`'{"magi2_dlo_cache_gib":16,"magi2_moe_chunk_rows":125000}'`.
This lowers the default limit of 250,000 rows for native MoE and MHMoE
while keeping the cache. If you disabled the cache, omit the cache key.

### Optional MindIE-SD operators on 950DT

For BF16 MHMoE, every head-parallel rank needs the PyTorch plugin,
the two-stage API (`prepare_mhmoe_weights` and `fused_mhmoe`),
`mindie_moe_gating_top_k` and `local_moe_ffn_bf16_d512`. Otherwise
all ranks use native MoE. Check the `MAGI-2 MoE backend` log entry.

Before initializing the NPUs, locate `ops/vendors/aie_ascendc` inside
the installed `mindiesd` package. Prepend its absolute path to
`ASCEND_CUSTOM_OPP_PATH` and its `op_api/lib` subdirectory to
`LD_LIBRARY_PATH`.

Eagle V2 QKV fusion requires FP32 gamma support. To disable mHC fusion,
set `MAGI2_MHC_FUSION=0` before launch.

## Start the server on 910B

Use eight 64 GB devices. The stage override disables host memory pinning,
so leave `magi2_dlo_cache_gib` at its default of zero. The smaller MoE
chunks limit temporary allocations.

```bash
cd /work
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_PATH="/models/MAGI-2"

VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
vllm serve "$MODEL_PATH" --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 --ring-degree 1 \
  --text-encoder-tp-size 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 0 \
  --custom-pipeline-args '{"magi2_moe_chunk_rows":16384}' \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}' \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 7200 --stage-init-timeout 7200
```

## Optional RainFusion attention

Keep eager BF16 execution and pure Ulysses. Install a MindIE-SD build
with GQA and LSE support. On 950DT it must also support mode 6.
For 80% sparsity, append the option for your device to its launch command.

### 950DT with mixed precision attention

```bash
--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"mix","sparsity":0.8}}}'
```

### 910B with BF16 attention

```bash
--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"bf16","sparsity":0.8}}}'
```

## Check readiness

Open a second shell in the same container. Wait for HTTP 200, then run
one request at a time in a writable directory. The synchronous endpoint
returns an MP4 directly.

```bash
curl --noproxy '*' -fsS -o /dev/null -w 'HTTP=%{http_code}\n' http://127.0.0.1:8000/health
```

## Online T2V

```bash
curl --noproxy '*' -fsS --connect-timeout 10 --max-time 7500 \
  "http://127.0.0.1:8000/v1/videos/sync" -H 'Accept: video/mp4' \
  --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -w 'HTTP=%{http_code}\n' -o "online-t2v.mp4"
```

## Online I2V

Place `first.png` in the client directory or change the file path below.
The `first_frame` index selects the first uploaded image as the opening frame.

```bash
curl --noproxy '*' -fsS --connect-timeout 10 --max-time 7500 \
  "http://127.0.0.1:8000/v1/videos/sync" -H 'Accept: video/mp4' \
  --form-string 'prompt=The fox walks forward through the snow.' \
  -F "input_references=@first.png" \
  -F 'extra_params={"first_frame":0}' \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -w 'HTTP=%{http_code}\n' -o "online-i2v.mp4"
```

## Online Ref2V

Upload two short videos in order. The two entries in `reference_groups`
map `clip1.mp4` to `ref_1` and `clip2.mp4` to `ref_2`. For a single clip,
use the [one-video request](MAGI-2-requests.md#video-ref).

```bash
curl --noproxy '*' -fsS --connect-timeout 10 --max-time 7500 \
  "http://127.0.0.1:8000/v1/videos/sync" -H 'Accept: video/mp4' \
  --form-string 'prompt=A red fox like ref_1 walks through fresh snow while wind moves the pine branches as in ref_2.' \
  -F "input_references=@clip1.mp4" \
  -F "input_references=@clip2.mp4" \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"video":0},{"video":1}]}' \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -w 'HTTP=%{http_code}\n' -o "online-ref2v.mp4"
```

## Check the output

Inspect the video dimensions, frame rate and audio stream. Change the
filename to check the result of another request.

```bash
ffprobe -v error -show_entries stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels \
  -of json online-t2v.mp4
```

## Optional asynchronous requests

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

For more examples, see [text requests](MAGI-2-requests.md#text),
[polling and downloading](MAGI-2-requests.md#poll-and-download) and
[experimental local editing](MAGI-2-requests.md#edit).

## Validation

| Hardware | Tested configuration | Still to validate |
| --- | --- | --- |
| 950DT | Text to video on eight devices with native BF16 MoE, DiT TP1, Ulysses 8, HP8, 16 GiB of DLO cache per worker, text encoder TP1 and a single decoder | The TP8/VPP8 launch above |
| 910B | Offline [D05](MAGI-2-requests.md#text-variations) on eight 910B2 devices on an Atlas 800T A2 with text encoder TP4 and decoder VPP4 | The TP8/VPP8 launch above, HTTP media requests and other 910B subtypes |
