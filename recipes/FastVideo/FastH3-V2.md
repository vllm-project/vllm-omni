# FastH3 V2

[FastH3 family](README.md) · [FastH3 Omni](FastH3-Omni.md)

Generate video and audio from a text prompt with
[FastH3 V2](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2).
No reference image is required. This eight-GPU deployment is experimental.
For reference-image generation, use [FastH3 Omni](FastH3-Omni.md).

## Install

Follow the [CUDA installation guide](../../docs/getting_started/installation/gpu.md)
and install `ffmpeg`. From the vLLM-Omni repository root:

```bash
uv pip install -e '.[cudnn-bsa]'
```

If Hugging Face requests access to MiniMax-H3 components, accept the model's
access terms and run `hf auth login` once.

## Start the server

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 \
vllm serve FastVideo/FastVideo-FastH3-8-Step-V2 --omni \
  --config recipes/FastVideo/fasth3-8step-8gpu.yaml
```

The configuration handles eight-GPU placement, eight inference steps, and
video decoding. Wait for `Application startup complete` before sending a
request.

## Generate video and audio

In a second terminal:

```bash
curl --fail-with-body -sS http://localhost:8000/v1/videos/sync \
  -F 'prompt=A red fox runs through snow at dawn, with pawsteps, wind and distant birds.' \
  -F 'size=1344x768' -F 'seconds=5' \
  -o output.mp4
```

Open `output.mp4` to play the video with audio. For a smaller output, use
`size=832x480`. Keep the configuration's sampling defaults; this model is
trained for eight steps.

## Intel Arc Pro B70 (XPU)

Use the B70 config to run the checkpoint with 4x Arc Pro B70, Ulysses-4,
layer offload, the XPU block-sparse provider (ARK executor), and regional
`torch.compile`:

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 \
vllm serve FastVideo/FastVideo-FastH3-8-Step-V2 --omni \
  --config recipes/FastVideo/fasth3-v2-b70-xpu.yaml
```

The checkpoint-pinned 80% VSA sparsity is unchanged. Compiled execution is
enabled by `enforce-eager: false`; the first request pays the compilation cost.
On 4x B70 at 832x480 and 5 seconds, measured warm latency was 43.45 s compiled
versus 46.54 s eager, with the first compiled request taking 73.81 s.

The current ARK package may fall back to its B70-qualified Q64 path and executes
partial edge blocks with zero-padded keys until `k_block_valid` support is
available.

## Ascend NPU (MindIE-SD)

Use the four-card Ulysses path with the MindIE-SD block-sparse attention kernel:

```bash
VLLM_OMNI_MINIMAX_H3_BASE_PATH=/path/to/MiniMax-H3 \
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 \
vllm serve FastVideo/FastVideo-FastH3-8-Step-V2 --omni \
  --served-model-name fasth3-v2 \
  --host 0.0.0.0 --port 4199 --trust-remote-code \
  --init-timeout 7200 --stage-init-timeout 7200 \
  --task-type fl2va \
  --num-gpus 4 --usp 4 --ring 1 --text-encoder-tp-size 4 \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 4 \
  --diffusion-attention-backend FASTVIDEO_VSA \
  --enable-distributed-layerwise-offload
```

`VLLM_OMNI_MINIMAX_H3_BASE_PATH` is optional when the Hugging Face base-VAE
download is reachable. Point it at a local MiniMax-H3 snapshot (the directory
containing `FL2VA/`, or `FL2VA/` itself) to reuse the native base video and audio
VAEs offline. The V2 text encoder comes from the checkpoint itself.

On Ascend NPU, `FASTVIDEO_VSA` resolves to the MindIE-SD provider and runs in
BF16. The checkpoint pins tile-64 VSA with 80% sparsity; do not pass
`--fastvideo-vsa-topk`. Ring and all-gather sequence parallelism are unsupported;
use pure Ulysses (`--usp 4 --ring 1`). The MindIE-SD wrapper zero-pads partial
tiles, so numerics can differ from the CUDA FastVideo kernel.
