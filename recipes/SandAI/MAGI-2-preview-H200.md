# MAGI-2 Preview on NVIDIA H200 (SM90)

Serve the SandAI Preview checkpoint on four H200 GPUs
with vLLM-Omni and the FlashInfer BF16 routed MoE. This profile covers
one text-to-audio-video request at a time. Maintainer: Community.

For the current CUDA implementation, follow [Serve MAGI-2 Preview with FlashInfer](MAGI-2-preview-CUDA.md).
The timings and reproduction commands below use the pinned experimental adapter.

## Measured latency

The fastest warmed 540p, 100-step request on four GPUs took **247.15 s** end to end,
using FlashInfer BF16 MoE with NCCL exchange.
The two timed requests took 247.15 s / 247.17 s (mean **247.16 s**).
During the faster of those two requests, device memory reached **81,081 MiB** on one GPU (200 ms sampling interval).
[Fastest output MP4](https://github.com/lishunyang12/vllm-omni/blob/30fd6503480a3a5efff8335304bb3820285dcfda/h200/warmed/W1.mp4) · [Both timings and memory traces](https://github.com/lishunyang12/vllm-omni/tree/30fd6503480a3a5efff8335304bb3820285dcfda/h200/warmed)

To reproduce the warm measurement, start a fresh server, run the generation request below once
with `num_inference_steps=1` at the same resolution, then run it twice with
`num_inference_steps=100`. Give each output a separate filename and keep the server running.

An earlier run logged **295.53 s** for the first 540p request on four GPUs.
That run retained the client timing and ffprobe metadata only. Its MP4 and peak GPU memory are unavailable.
[Earlier timing and ffprobe output](https://github.com/lishunyang12/vllm-omni/tree/30fd6503480a3a5efff8335304bb3820285dcfda/h200/earlier/flashinfer-first-request).

## Model and deployment

| Item | Qualified configuration |
| --- | --- |
| Model | [sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b), Preview stage |
| Input | One text prompt, 540p preset, 100 denoising steps |
| Output | 10 seconds, 125 frames at 896 × 512 and 12.5 fps, stereo 44.1 kHz audio |
| Hardware | One node, 4 × NVIDIA H200 (143,771 MiB per GPU), fully connected NVLink |
| Host memory | 512 GiB allocated to the job, with the text encoder staged from host memory |
| Parallelism | BF16, TP1, [Ulysses SP4](../../docs/user_guide/diffusion/parallelism/sequence_parallel.md), three MoE heads per rank |
| Attention and MoE | Auto selected copy-engine for attention. Local FlashInfer MoE used NCCL for head dispatch and return. |

## Prepare the model and runtime

The commands fetch the [tested vLLM-Omni adapter](https://github.com/lishunyang12/vllm-omni/commit/82d95493c73b066e495c3ad5ee3e07d552056cc7)
and FlashInfer sources into a separate directory. The adapter is based on upstream
`c82879c8`. It provides the experimental `MAGI2_MOE_BACKEND=flashinfer` setting.
The pinned Docker image supplies vLLM 0.34.0 and Python 3.12 on Linux.
The first-request qualification used NVIDIA driver 620.70.10.

Set `MAGI2_WORK` to an absolute directory on a volume with room for the
approximately 274 GiB checkpoint. Install the Hugging Face CLI (`hf`),
Docker with NVIDIA GPU access, and FFmpeg (including `ffprobe`).

```bash
export MAGI2_WORK=/mnt/models/magi2
export OMNI_SRC="$MAGI2_WORK/omni"
export MAGI2_CKPT="$MAGI2_WORK/checkpoint"
export MAGI2_FI="$MAGI2_WORK/flashinfer"
export MAGI2_IMAGE=vllm/vllm-omni@sha256:9ebe23bf849e2cc2c0d474db6fbb964ca81ba0cee912b8c21b4bd38b5d1c0791

mkdir -p "$MAGI2_WORK"
git init -q "$OMNI_SRC"
git -C "$OMNI_SRC" fetch --depth 1 https://github.com/lishunyang12/vllm-omni.git \
  82d95493c73b066e495c3ad5ee3e07d552056cc7
git -C "$OMNI_SRC" checkout --detach FETCH_HEAD

hf download sand-ai/MAGI-2-preview \
  --revision 2dea51b64db47ee5b4402d36fd90829a0c58913b \
  --include 'preview/*' 'text_encoder/*' 'vae/*' 'turbo_vae/*' 'stable-audio-open-1.0/*' \
  --local-dir "$MAGI2_CKPT"

git init -q "$MAGI2_FI"
git -C "$MAGI2_FI" fetch --depth 1 https://github.com/lishunyang12/flashinfer.git \
  bd6d501c3e77f25bf04d7dbaf6843cd9ec8bceeb
git -C "$MAGI2_FI" checkout --detach FETCH_HEAD
```

## Start the four-GPU server

Confirm the checkout implements `MAGI2_MOE_BACKEND` before launching.
Set the device list to the four GPUs assigned to the service. The DiT stays
resident while the output rank streams the 64 text encoder blocks.

```bash
git -C "$OMNI_SRC" grep -q MAGI2_MOE_BACKEND -- \
  vllm_omni/diffusion/models/magi2/layers/cuda/mh_moe.py && \
docker run --rm --gpus '"device=0,1,2,3"' --ipc=host \
  -p 127.0.0.1:8091:8091 \
  -v "$OMNI_SRC:/opt/omni-src:ro" -v "$MAGI2_FI:/opt/fi-src:ro" \
  -v "$MAGI2_CKPT:/checkpoint:ro" \
  -e PYTHONPATH=/opt/omni-src:/opt/fi-src -e PYTHONDONTWRITEBYTECODE=1 \
  -e MAGI2_MOE_BACKEND=flashinfer -e VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800 \
  "$MAGI2_IMAGE" vllm serve /checkpoint --omni --model-class-name Magi2Pipeline \
  --num-gpus 4 --tensor-parallel-size 1 --ulysses-degree 4 --ulysses-a2a-backend auto \
  --diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}' \
  --host 0.0.0.0 --port 8091
```

## Generate and check a clip

From a second terminal, wait for `/health` to return HTTP 200. A one-step
request at the same resolution is sufficient for a startup check. Use the
following request for the qualified output and client-side elapsed time.

```bash
curl --fail --silent --show-error http://127.0.0.1:8091/health
curl --fail-with-body --silent --show-error --max-time 1800 \
  http://127.0.0.1:8091/v1/videos/sync \
  -F 'prompt=A red fox walks through fresh snow.' \
  -F 'seconds=10' -F 'size=896x512' -F 'num_frames=125' -F 'fps=12.5' \
  -F 'num_inference_steps=100' -F 'seed=42' -F 'extra_params={"resolution":"540p"}' \
  -o magi2-sm90.mp4 -w 'HTTP %{http_code}, %{time_total} seconds\n'

ffprobe -v error \
  -show_entries stream=codec_type,width,height,avg_frame_rate,nb_frames,sample_rate,channels \
  -of json magi2-sm90.mp4
```

Expect a video stream with `nb_frames=125` and `avg_frame_rate=25/2`,
and a two-channel audio stream with `sample_rate=44100`.

## Qualification

With [FlashInfer #10199](https://github.com/flashinfer-ai/flashinfer/pull/10199)
and NCCL MoE exchange, the first 100-step request after service startup took
**295.61 s** from the client, including first-use compilation.
The highest device memory usage sampled during this request was **80,543 MiB**
on one GPU (device-wide NVML samples every 200 ms). Both streams started at
zero and ran for 10 seconds.
[Output MP4](https://github.com/lishunyang12/vllm-omni/blob/30fd6503480a3a5efff8335304bb3820285dcfda/h200/cold/cold.mp4) · [Request timing, memory samples, and media metadata](https://github.com/lishunyang12/vllm-omni/tree/30fd6503480a3a5efff8335304bb3820285dcfda/h200/cold)

The 100-step result above qualifies #10199 with NCCL MoE exchange on SM90.
End-to-end qualification of [FlashInfer #10267](https://github.com/flashinfer-ai/flashinfer/pull/10267)
on this GPU is pending.

For comparison, SGLang reported **309.4 / 309.4 / 312.4 s** with its default
lossless path on four H200s at 896 × 512, 100 steps, seed 42, refiner off.
That benchmark used three prompts after a warm-up on a separate node.
On that same node and prompts, vLLM-Omni 0.34.0 with resident SP4 took
333.4 / 328.9 / 330.5 s. [SGLang benchmark and methodology](https://github.com/sgl-project/sglang/pull/53949)

Host peak memory was not measured. For the pipeline's other tasks
and feature combinations, see the [supported models](../../docs/models/supported_models.md),
[diffusion feature matrix](../../docs/user_guide/diffusion_features.md), and
[shared text-to-video example](../../examples/offline_inference/text_to_video/text_to_video.py).
