# FastH3 Trim — Ascend NPU

[FastH3 family](README.md) · [FastH3 V2](FastH3-V2.md)

FastH3 Trim is an eight-step text-to-video-and-audio release with 42 of the
50 MiniMax-H3 transformer blocks and a shared rank-16 AdaLN basis. It serves the
same synthetic-video request contract as [FastH3 V2](FastH3-V2.md). This recipe
covers the Ascend NPU path using the MindIE-SD block-sparse attention kernel.

## Requirements

- An Ascend NPU environment with MindIE-SD installed. The measured path uses
  four NPUs (`ASCEND_RT_VISIBLE_DEVICES=4,5,6,7`) and Ulysses-4 sequence
  parallelism.
- A local MiniMax-H3 snapshot containing `FL2VA/text_encoder`,
  `FL2VA/tokenizer`, `FL2VA/processor`, `FL2VA/video_vae`,
  `FL2VA/audio_vae`, and `FL2VA/model_index.json`.
- The FastH3 Trim checkpoint (`FastVideo/FastVideo-FastH3-Trim-8-Step`).

The Trim release ships an NVFP4-packed text encoder and a lightweight 26-block
`AutoencoderKLMiniMaxH3` video VAE. The 0.35 MiniMax-H3 pipeline can run neither
component on Ascend, so this path explicitly uses the base MiniMax-H3 BF16 text
encoder (its first 50 layers) and the native base video/audio VAEs. Set
`VLLM_OMNI_MINIMAX_H3_BASE_PATH` to the base snapshot root (the directory that
contains `FL2VA/`) or to `FL2VA/`. On NPU, a missing base path is a hard error
for the NVFP4 text encoder; the runtime does not silently select another text
encoder. The native VAEs can still be resolved from the Hub when reachable, so
set this path for fully offline deployment.

The Trim release's `fastvideo_inference.json` omits `model_id`. The runtime
identifies it from `transformer/config.json`: 42 kept blocks out of the
50-block source, `source_num_layers=50`, `adaln_rank=16`, and the
`kept_block_indices` list. Keep the checkpoint's transformer configuration
unchanged.

## Start the server

```bash
VLLM_OMNI_MINIMAX_H3_BASE_PATH=/mnt/share/weight/MiniMax-H3 \
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 \
vllm serve /path/to/FastVideo-FastH3-Trim-8-Step --omni \
  --served-model-name fasth3-trim \
  --host 0.0.0.0 --port 4199 --trust-remote-code \
  --init-timeout 7200 --stage-init-timeout 7200 \
  --task-type fl2va \
  --num-gpus 4 --usp 4 --ring 1 --text-encoder-tp-size 4 \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 4 \
  --diffusion-attention-backend FASTVIDEO_VSA \
  --enable-distributed-layerwise-offload
```

`FASTVIDEO_VSA` resolves to the MindIE-SD provider on Ascend NPU. The checkpoint
pins tile-64 VSA with 80% sparsity; do not pass `--fastvideo-vsa-topk`. Ring and
all-gather sequence parallelism are unsupported; use pure Ulysses
(`--usp 4 --ring 1`). Wait for `Application startup complete` before sending a
request.

## Generate video and audio

```bash
curl --fail-with-body -sS http://127.0.0.1:4199/v1/videos/sync \
  -F 'prompt=A red fox runs through fresh snow at dawn, with pawsteps, winter wind and distant birds.' \
  -F width=832 -F height=480 -F fps=24 \
  -F num_inference_steps=8 -F flow_shift=10.0 -F audio_flow_shift=3.0 \
  -F guidance_scale=1 -F seed=1101 \
  -F 'extra_params={"task":"t2va","duration":5.0,"audio_flow_shift":3.0,"preencode_mp4":false}' \
  -o fasth3_trim.mp4
```

Use `num_inference_steps=8` and the default flow shifts (video 10, audio 3);
other values are rejected. The request uses H3's `fl2va` partition for `t2va`,
so `--task-type fl2va` is intentional.

## Limitations

- The text encoder and video/audio VAE are the explicit base-H3 components
  described above, not the Trim release's NVFP4 encoder and 26-block VAE.
- The MindIE-SD kernel uses zero-padded partial tiles; outputs can differ
  numerically from the CUDA reference implementation.
- This path was validated on four Ascend 950DT NPUs with BF16, distributed
  layerwise offload, and Ulysses-4. Other card counts and parallel layouts are
  not yet qualified.
- FastH3 Trim is an experimental eight-step checkpoint. Keep its trained
  eight-step schedule and do not apply the four-step FastH3 preview adapter.
