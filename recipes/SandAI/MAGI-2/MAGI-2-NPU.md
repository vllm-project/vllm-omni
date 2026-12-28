# MAGI-2 online serving on Ascend NPUs

Serve [sand-ai/MAGI-2](https://huggingface.co/sand-ai/MAGI-2) on eight
NPUs and save a video with audio directly from a synchronous HTTP request.
Start one server, then try [text to video](#online-t2v),
[a locked first frame](#online-i2v) or [two video references](#online-ref2v).
Send one request at a time.

Use a build that includes `Magi2VideoPipeline` from
[the MAGI-2 implementation](https://github.com/vllm-project/vllm-omni/pull/13235).
For the Preview checkpoint, use the [Preview NPU recipe](../MAGI-2-preview/MAGI-2-preview-NPU.md).

## Choose the host memory settings

Both configurations use BF16, Ulysses 8 and rank-local distributed
layerwise offload (DLO). Each worker streams its own expert weights,
so keep weight AllGather disabled.

| Hardware | Host memory and launch settings |
| --- | --- |
| [8× Ascend 950DT](#start-the-server-on-950dt) | Keep host pinning enabled. The checkpoint cache needs 16 GiB per rank, or 128 GiB total, in addition to weights and staging buffers. |
| [8× Ascend 910B, 64 GB each](MAGI-2-NPU-910B.md#start-a-server) | Use the linked command with unpinned staging, no checkpoint cache and 16,384 rows per MoE chunk. Then continue at [Check readiness](#check-readiness). |

Both launch configurations use text encoder TP8 and eight-way VAE tile
parallelism. This combination still needs end-to-end validation. See
the [950DT validation notes](MAGI-2-NPU-950DT.md#validation) and
[910B validation notes](MAGI-2-NPU-910B.md#validation) for the configurations
that have been tested.

## Prepare the container and checkpoint

1. Set up [Ascend support](../../../docs/getting_started/installation/npu.md) and HCCL for the host. Use the matching [950DT](MAGI-2-NPU-950DT.md) or [910B](MAGI-2-NPU-910B.md) software environment.
2. [Assemble the checkpoint](README.md#prepare-the-checkpoint) on the host. Allow about 955 GiB for the five components.
3. Mount the repository at `/work` and the checkpoint read-only at `/models/MAGI-2`. Make any symlink targets visible to every worker. If the host supplies an HCCL topology file, mount it read-only where HCCL expects it.
4. Open a shell inside the container. The client examples use `curl`, Python and `ffprobe` in a second shell in the same container.

## Start the server on 950DT

Select the eight allocated devices and point `MODEL_PATH` at the directory
containing `base/`, `turbo_vae/`, `text_encoder/`, `vae/` and `ear_vae/`.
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
  --custom-pipeline-args '{"magi2_dlo_cache_gib":16}' \
  --init-timeout 7200 \
  --stage-init-timeout 7200
```

### Optional MoE chunking

To reduce temporary device memory on 950DT, replace the
`--custom-pipeline-args` value with
`'{"magi2_dlo_cache_gib":16,"magi2_moe_chunk_rows":125000}'`.
This lowers the default limit of 250,000 rows while keeping the cache.
For unpinned staging, omit the cache key.

### Optional RainFusion attention

Follow the MindIE-SD setup for [950DT](MAGI-2-NPU-950DT.md#optional-mindie-sd-operators)
before starting the server. Keep BF16 expert weights. RainFusion's
`mix` setting controls attention precision only. To use 80% sparsity,
add the following option to the 950DT command.

```bash
--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"mix","sparsity":0.8}}}'
```

On 910B, use [BF16 RainFusion](MAGI-2-NPU-910B.md#optional-rainfusion-attention).
For more options, see [MindIE-SD operators and mHC fusion](MAGI-2-NPU-950DT.md#optional-mindie-sd-operators).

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
