# MAGI-2 Preview on NVIDIA H200 (SM90)

Configure the SandAI Preview checkpoint for four H200 GPUs
with vLLM-Omni and the FlashInfer BF16 routed MoE. This profile covers
one text-to-audio-video request at a time. Maintainer: Community.

This is a configuration-only profile pending an archived H200 run.

## Model and deployment

| Item | Target configuration |
| --- | --- |
| Model | [sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b), Preview stage |
| Input | One text prompt, 540p preset, 100 denoising steps |
| Expected output | 10 seconds, 125 frames at 896 × 512 and 12.5 fps, stereo 44.1 kHz audio |
| Hardware | One node, 4 × NVIDIA H200 (143,771 MiB per GPU), fully connected NVLink |
| Host memory | 512 GiB allocated to the job, with the text encoder staged from host memory |
| Parallelism | BF16, TP1, [Ulysses SP4](../../docs/user_guide/diffusion/parallelism/sequence_parallel.md), three MoE heads per rank |
| Attention and MoE | On a fully connected group, the adapter selects the copy engine for attention and NCCL for MoE head exchange. |

## Prepare the model and runtime

The commands fetch the [tested vLLM-Omni adapter](https://github.com/lishunyang12/vllm-omni/commit/82d95493c73b066e495c3ad5ee3e07d552056cc7)
and FlashInfer sources into a separate directory. The adapter is based on upstream
`c82879c8`. It provides the experimental `MAGI2_MOE_BACKEND=flashinfer` setting.
The pinned Docker image supplies vLLM 0.34.0 and Python 3.12 on Linux.
Check that the host NVIDIA driver supports the pinned image before launch.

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
following request to generate the clip and record client-side elapsed time.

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

## Validation status

The launch above targets the local BF16 operator from
[FlashInfer #10199](https://github.com/flashinfer-ai/flashinfer/pull/10199)
with NCCL MoE exchange. A repeat run to archive the H200 MP4, audio/video
checks, client timing, and sampled device memory is pending. Direct head EP
from [FlashInfer #10267](https://github.com/flashinfer-ai/flashinfer/pull/10267)
also awaits H200 end-to-end validation.

For the pipeline's other tasks
and feature combinations, see the [supported models](../../docs/models/supported_models.md),
[diffusion feature matrix](../../docs/user_guide/diffusion_features.md), and
[shared text-to-video example](../../examples/offline_inference/text_to_video/text_to_video.py).
