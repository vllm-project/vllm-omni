# MAGI-2 Preview on NVIDIA B200 (SM100)

Serve the SandAI Preview checkpoint on four B200 GPUs
with vLLM-Omni and the FlashInfer BF16 routed MoE. This profile covers
one text-to-audio-video request at a time. Maintainer: Community.

For the current CUDA implementation, follow [Serve MAGI-2 Preview with FlashInfer](MAGI-2-preview-CUDA.md).
The timings and reproduction commands below use the pinned experimental adapter.

## Measured latency

The fastest warmed 540p, 100-step request on four GPUs took **140.09 s** end to end,
using the local FlashInfer BF16 MoE and direct head EP (one chunk).
The two timed requests took 140.14 s / 140.09 s (mean **140.12 s**).
During the faster of those two requests, device memory reached **82,306 MiB** on one GPU (200 ms sampling interval).
[Fastest output MP4](https://github.com/lishunyang12/vllm-omni/blob/30fd6503480a3a5efff8335304bb3820285dcfda/b200/paired/B2.mp4) · [Both timings and memory traces](https://github.com/lishunyang12/vllm-omni/tree/30fd6503480a3a5efff8335304bb3820285dcfda/b200/paired)

The [paired replay](#replay-the-paired-requests) runs one warm-up and two timed requests per path.

## Model and deployment

| Item | Qualified configuration |
| --- | --- |
| Model | [sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b), Preview stage |
| Input | One text prompt, 540p preset, 100 denoising steps |
| Output | 10 seconds, 125 frames at 896 × 512 and 12.5 fps, stereo 44.1 kHz audio |
| Hardware | One node, 4 × NVIDIA B200 (183,359 MiB per GPU), fully connected NVLink |
| Host memory | 512 GiB allocated to the job, with the text encoder staged from host memory |
| Parallelism | BF16, TP1, [Ulysses SP4](../../docs/user_guide/diffusion/parallelism/sequence_parallel.md), three MoE heads per rank |
| Attention and MoE | Auto selected copy-engine for attention. Local FlashInfer MoE used NCCL for head dispatch and return. |

## Prepare the model and runtime

The commands fetch the [tested vLLM-Omni adapter](https://github.com/lishunyang12/vllm-omni/commit/82d95493c73b066e495c3ad5ee3e07d552056cc7)
and FlashInfer sources into a separate directory. The adapter is based on upstream
`c82879c8`. It provides the experimental `MAGI2_MOE_BACKEND=flashinfer` setting.
The pinned Docker image supplies vLLM 0.34.0 and Python 3.12 on Linux.
The first-request qualification used NVIDIA driver 615.71.10.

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
MAGI2_REPLAY_MOUNTS=()
```

For the two-path experiment, complete [Replay the paired requests](#replay-the-paired-requests)
up to server startup before continuing.

## Start the four-GPU server

Confirm the checkout implements `MAGI2_MOE_BACKEND` before launching.
Set the device list to the four GPUs assigned to the service. The DiT stays
resident while the output rank streams the 64 text encoder blocks.

```bash
git -C "$OMNI_SRC" grep -q MAGI2_MOE_BACKEND -- \
  vllm_omni/diffusion/models/magi2/layers/cuda/mh_moe.py && \
docker run --rm --gpus '"device=0,1,2,3"' --ipc=host \
  "${MAGI2_REPLAY_MOUNTS[@]}" -p 127.0.0.1:8091:8091 \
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
magi2_clip() {
  curl --fail-with-body --silent --show-error --max-time 1800 \
    http://127.0.0.1:8091/v1/videos/sync \
    -F 'prompt=A red fox walks through fresh snow.' \
    -F 'seconds=10' -F 'size=896x512' -F 'num_frames=125' -F 'fps=12.5' \
    -F "num_inference_steps=$1" -F 'seed=42' -F 'extra_params={"resolution":"540p"}' \
    -o "$2" -w 'HTTP %{http_code}, %{time_total} seconds\n'
}
magi2_clip 100 magi2-sm100.mp4

ffprobe -v error \
  -show_entries stream=codec_type,width,height,avg_frame_rate,nb_frames,sample_rate,channels \
  -of json magi2-sm100.mp4
```

Expect a video stream with `nb_frames=125` and `avg_frame_rate=25/2`,
and a two-channel audio stream with `sample_rate=44100`.

## Qualification

With [FlashInfer #10199](https://github.com/flashinfer-ai/flashinfer/pull/10199)
and NCCL MoE exchange, the first 100-step request after service startup took
**197.78 s** from the client, including first-use compilation.
The highest device memory usage sampled during this request was **82,212 MiB**
on one GPU (device-wide NVML samples every 200 ms). Both streams started at
zero and ran for 10 seconds.
[Output MP4](https://github.com/lishunyang12/vllm-omni/blob/30fd6503480a3a5efff8335304bb3820285dcfda/b200/cold/cold.mp4) · [Request timing, memory samples, and media metadata](https://github.com/lishunyang12/vllm-omni/tree/30fd6503480a3a5efff8335304bb3820285dcfda/b200/cold)

### Incremental effect of FlashInfer head expert parallelism

A separate instrumented adapter called `MultiHeadLatentMoEEP.run()` from
[FlashInfer #10267](https://github.com/flashinfer-ai/flashinfer/pull/10267)
with `chunks=1` and `return_mode="direct"`. It used the local MoE from
`f2455338` (#10199) with the EP changes from `9ecb05d8` (#10267). The server
command above runs the NCCL profile. The experimental adapter replaces MoE
dispatch and return while retaining the same attention transport.

Each path received one 540p one-step warm-up. The same service then handled
four serial 100-step requests in direct, NCCL, NCCL, direct order with
identical weights, prompt, and seed. Sampler times use the slowest rank.

| MoE exchange | Request 1 | Request 2 | Mean end to end | Mean sampler | Highest sampled GPU usage |
| --- | ---: | ---: | ---: | ---: | ---: |
| NCCL | 141.95 s | 142.03 s | 141.99 s | 138.07 s | 82,152 MiB |
| FlashInfer direct | 140.14 s | 140.09 s | 140.12 s | 136.17 s | 82,306 MiB |

The mean client latency with direct exchange was **1.87 s (1.32%) lower**
across these two requests per path. All four ranks matched bitwise at the first
MoE layer in the verified warm-up and recorded 3,600 MoE calls per timed request.
The four timed MP4s were byte-identical.
[Paired MP4s, timings, memory samples, and rank logs](https://github.com/lishunyang12/vllm-omni/tree/30fd6503480a3a5efff8335304bb3820285dcfda/b200/paired).

### Replay the paired requests

The [B200 replay commit](https://github.com/lishunyang12/vllm-omni/commit/05b090c45dce369c864e15816040bb7c982c0d31)
contains the instrumented Omni source and the FlashInfer patch used in the experiment. In the setup terminal, prepare both
source trees and a read-only container mount for selecting the MoE path.
Run this block after preparing the checkpoint and before starting the server.

```bash
replay=$(mktemp -d "$MAGI2_WORK/ep-replay.XXXXXXXX")
ab_rev=05b090c45dce369c864e15816040bb7c982c0d31
git -C "$OMNI_SRC" fetch --depth 1 https://github.com/lishunyang12/vllm-omni.git "$ab_rev"
git -C "$OMNI_SRC" worktree add --detach "$replay/omni" "$ab_rev"
git -C "$MAGI2_FI" worktree add --detach "$replay/fi" bd6d501c3e77f25bf04d7dbaf6843cd9ec8bceeb
git -C "$replay/fi" apply "$replay/omni/qualification/flashinfer-ep.patch"
export OMNI_SRC="$replay/omni" MAGI2_FI="$replay/fi"
mkdir "$replay/control"
printf '%s\n' 'startup nccl plain' > "$replay/control/request-mode"
MAGI2_REPLAY_MOUNTS=(-v "$replay/control:/out:ro")
printf 'Control directory for the request terminal: %s\n' "$replay/control"
```

Start the server above. In the second terminal, define `magi2_clip` from
the request example and run the sequence below as the only client. The mode
file applies to the entire server. The verified warm-up compares the first
real layer on all four ranks before timing.

```bash
CONTROL_DIR=/path/printed/by/setup
(
  set -e
  for entry in warmA:nccl:1:plain warmB:ep:1:verify B1:ep:100:plain A1:nccl:100:plain A2:nccl:100:plain B2:ep:100:plain; do
    IFS=: read -r label mode steps check <<< "$entry"
    printf '%s %s %s\n' "$label" "$mode" "$check" > "$CONTROL_DIR/request-mode"
    magi2_clip "$steps" "$label.mp4"
  done
  sha256sum A1.mp4 A2.mp4 B1.mp4 B2.mp4
)
```

In the server logs, check for `EP_AB_LAYER` with `bitwise_equal=True` from
each rank and `EP_AB_RESULT` with the expected mode and 3,600 calls for each
100-step request. Compare the hashes across the four files from your run.

Host peak memory was not measured. For the pipeline's other tasks
and feature combinations, see the [supported models](../../docs/models/supported_models.md),
[diffusion feature matrix](../../docs/user_guide/diffusion_features.md), and
[shared text-to-video example](../../examples/offline_inference/text_to_video/text_to_video.py).
