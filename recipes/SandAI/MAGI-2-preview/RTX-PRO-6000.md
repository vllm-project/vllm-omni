# MAGI-2 Preview on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120)

Serve the SandAI Preview checkpoint on four RTX PRO 6000 Blackwell Server Edition GPUs
with vLLM-Omni and the FlashInfer BF16 routed MoE. This profile covers
one text-to-audio-video request at a time. Maintainer: Community.

## Deploy on four RTX PRO 6000 Blackwell Server Edition GPUs

1. [Prepare the checkpoint and FlashInfer sources](CUDA.md#prepare-the-checkpoint-and-sources)
   on the host. Use the upstream FlashInfer pin for the released Preview checkpoint.
2. [Start the four-GPU service](CUDA.md#start-the-service) with TP1 and Ulysses SP4.
   Keep that terminal open and wait for the health endpoint on port 8091.
3. In a second terminal, [generate and check a clip](#generate-and-check-a-clip).
   Verify 125 frames at 12.5 fps and 44.1 kHz stereo audio.

On this four-GPU configuration, one 100-step 540p request took **716.08 s**
after a one-step warm-up. The measurements and launch commands for the earlier
pinned adapter are recorded below.

## Pinned adapter measurements

After a 540p warm-up, the fastest 100-step request on four GPUs took **601.52 s** end to end,
using FlashInfer BF16 MoE with NCCL exchange.
The two timed requests took 601.57 s / 601.52 s (mean **601.55 s**).
During the faster of those two requests, device memory reached **73,667 MiB** on one GPU (200 ms sampling interval).
[Fastest output MP4](https://github.com/lishunyang12/vllm-omni/blob/30fd6503480a3a5efff8335304bb3820285dcfda/rtx-pro-6000/warmed/W2.mp4) · [Both timings and memory traces](https://github.com/lishunyang12/vllm-omni/tree/30fd6503480a3a5efff8335304bb3820285dcfda/rtx-pro-6000/warmed)

An earlier run logged a faster **562.69 s** for one 100-step 540p request after a 272p, one-step warm-up.
That run retained the client timing and ffprobe metadata only. Its MP4 and peak GPU memory are unavailable.
[Client timing and media probe](https://github.com/lishunyang12/vllm-omni/tree/30fd6503480a3a5efff8335304bb3820285dcfda/rtx-pro-6000/earlier/flashinfer-272p-warmup).

To reproduce the warm measurement, start a fresh server, run the generation request below once
with `num_inference_steps=1` at the same resolution, then run it twice with
`num_inference_steps=100`. Give each output a separate filename and keep the server running.

## Model and deployment

| Item | Qualified configuration |
| --- | --- |
| Model | [sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b), Preview stage |
| Input | One text prompt, 540p preset, 100 denoising steps |
| Output | 10 seconds, 125 frames at 896 × 512 and 12.5 fps, stereo 44.1 kHz audio |
| Hardware | One node, 4 × NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB per GPU), PCIe |
| Host memory | 512 GiB allocated to the job, with the text encoder staged from host memory |
| Parallelism | BF16, TP1, [Ulysses SP4](../../../docs/user_guide/diffusion/parallelism/sequence_parallel.md), three MoE heads per rank |
| Attention and MoE | Auto selected NCCL for attention. Local FlashInfer MoE used NCCL for head dispatch and return. |

## Reproduce the pinned adapter environment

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

## Start the pinned adapter server

Confirm the checkout implements `MAGI2_MOE_BACKEND` before launching.
Set the device list to the four GPUs assigned to the service. The DiT stays
resident while the output rank streams the 64 text encoder blocks. Enable expandable
allocator segments for this 96 GB card and allow long diffusion-worker RPCs.

```bash
git -C "$OMNI_SRC" grep -q MAGI2_MOE_BACKEND -- \
  vllm_omni/diffusion/models/magi2/layers/cuda/mh_moe.py && \
docker run --rm --gpus '"device=0,1,2,3"' --ipc=host \
  -p 127.0.0.1:8091:8091 \
  -v "$OMNI_SRC:/opt/omni-src:ro" -v "$MAGI2_FI:/opt/fi-src:ro" \
  -v "$MAGI2_CKPT:/checkpoint:ro" \
  -e PYTHONPATH=/opt/omni-src:/opt/fi-src -e PYTHONDONTWRITEBYTECODE=1 \
  -e MAGI2_MOE_BACKEND=flashinfer -e VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800 \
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
  -o magi2-sm120.mp4 -w 'HTTP %{http_code}, %{time_total} seconds\n'

ffprobe -v error \
  -show_entries stream=codec_type,width,height,avg_frame_rate,nb_frames,sample_rate,channels \
  -of json magi2-sm120.mp4
```

Expect a video stream with `nb_frames=125` and `avg_frame_rate=25/2`,
and a two-channel audio stream with `sample_rate=44100`.

## Qualification

With [FlashInfer #10199](https://github.com/flashinfer-ai/flashinfer/pull/10199)
and NCCL MoE exchange, the first 100-step request after service startup took
**758.35 s** from the client, including first-use compilation.
The highest device memory usage sampled during this request was **74,541 MiB**
on one GPU (device-wide NVML samples every 200 ms). Both streams started at
zero and ran for 10 seconds.
[Output MP4](https://github.com/lishunyang12/vllm-omni/blob/30fd6503480a3a5efff8335304bb3820285dcfda/rtx-pro-6000/cold/cold.mp4) · [Request timing, memory samples, and media metadata](https://github.com/lishunyang12/vllm-omni/tree/30fd6503480a3a5efff8335304bb3820285dcfda/rtx-pro-6000/cold)

The 100-step result above qualifies #10199 with NCCL MoE exchange on SM120.
End-to-end qualification of [FlashInfer #10267](https://github.com/flashinfer-ai/flashinfer/pull/10267)
on this GPU is pending.

Host peak memory was not measured. For the pipeline's other tasks
and feature combinations, see the [supported models](../../../docs/models/supported_models.md),
[diffusion feature matrix](../../../docs/user_guide/diffusion_features.md), and
[shared text-to-video example](../../../examples/offline_inference/text_to_video/text_to_video.py).
