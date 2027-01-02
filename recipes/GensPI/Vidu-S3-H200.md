# Vidu S3 realtime video — NVIDIA H200

## Summary

- Vendor: Shengshu Technology (Vidu)
- Model: [`GensPI/Vidu-S3`](https://huggingface.co/GensPI/Vidu-S3)
- Tasks: Audio-driven Avatar Mini and reference-guided Editing Mini
- Mode: AR-Diffusion streaming over `/v1/realtime/video`
- Hardware: One NVIDIA H200
- Maintainer: Community

## Supported model contract

| Profile | Inputs | Stream |
| --- | --- | --- |
| `avatar-mini` | A text prompt, one portrait, driving audio, and 0–3 optional reference images | 24 fps video with 48 kHz AAC audio |
| `editing-mini` | A text prompt, a source video, and one or two ordered reference images | 24 fps video |

The server runs one active session. Avatar accepts 25 to 1441 frames in steps
of 12 and applies `session.interaction` prompt and `multi_modal_data.reference`
updates (0–3 reference images, or `[]` to clear) at generation window
boundaries. Editing uses one prompt for the session. Each request streams
fragmented MP4 as its windows complete.

## Hardware and software

Both Mini profiles were validated on one H200 with vLLM 0.34.0, PyTorch
2.14.0+cu130, the published INT8 checkpoints, and BF16 activations. The
default `stage_residency: auto` keeps the backbone and refiner on this GPU.
The AR-Diffusion runner reserves paged KV for the session.

Install vLLM-Omni using the [installation guide](../../docs/getting_started/installation/README.md)
and assemble the local Mini weights using [checkpoint preparation](Vidu-S3-RTX-5090.md#prepare-the-checkpoint).
Keep `ffmpeg` and `ffprobe` on `PATH`. Put the [official sample inputs](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets)
in the locations used by the commands below.

## Avatar Mini

Start the server from the repository root. Use your local checkpoint directory
in place of `/path/to/Vidu-S3`.

```bash
vllm serve /path/to/Vidu-S3 --omni --served-model-name vidu-s3-mini \
  --host 127.0.0.1 --deploy-config vllm_omni/deploy/vidu_s3_mini_realtime.yaml \
  --allowed-local-media-path /media
```

In a second terminal on the same host, send a request and save the resulting
audio and video. The server reads the Avatar inputs from `/media`.

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --model vidu-s3-mini --no-helios-distilled-preset \
  --fps 24 --num-frames 37 --width 768 --height 1376 --seed 42 \
  --prompt 'The person looks toward the camera and speaks naturally with small head movements.' \
  --extra-params '{"image_path":"/media/avatar_example_image.png",
                   "audio_path":"/media/avatar_example_audio.wav","backbone_resolution":"512"}' \
  --output avatar.mp4
```

The server accepts local media only under `--allowed-local-media-path`. Avatar
can also use an inline `image_reference`, `extra_params.audio_base64`, and
optional `extra_params.reference_image_paths`,
`extra_params.reference_image_references`, or `extra_params.reference_timeline`
(0–3 reference images); the full `session.start` JSON message is capped at
4 MiB, so longer uncompressed 48 kHz clips should use `audio_path` or a
compressed audio container.

## Editing Mini

Copy `vllm_omni/deploy/vidu_s3_mini_realtime.yaml` and set the stage's
`model_config.model_variant` to `editing-mini`. Start the server with that copy
as `--deploy-config` and `--allowed-local-media-path /media`. Pass the source
video via `extra_params.video_path` and the ordered reference images via
`extra_params.reference_image_paths` under `/media`.

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --model vidu-s3-mini --no-helios-distilled-preset \
  --fps 24 --num-frames 37 --width 832 --height 1248 --seed 42 \
  --prompt "$(cat /path/to/assets/editing_example_prompt.txt)" \
  --extra-params '{"video_path":"/media/editing_example_source.mp4",
                   "reference_image_paths":["/media/editing_example_subject.webp",
                                            "/media/editing_example_background.png"],
                   "backbone_resolution":"512"}' \
  --output editing.mp4
```

## Verification

```bash
for video in avatar.mp4 editing.mp4; do
  ffprobe -v error -count_frames \
    -show_entries stream=codec_type,width,height,avg_frame_rate,nb_read_frames,sample_rate \
    -of json "$video"
done
```

Both examples yield 37 video frames at 24 fps. The Avatar file also has a
48 kHz audio track. The Avatar validation exercised a prompt update in a
61-frame session and stopped a separate session after its first 13-frame
window. A new connection then completed a 37-frame session.

## Deployment parameters

| Field | Default | Effect |
| --- | --- | --- |
| `backbone_resolution` | `512` | Sets the input canvas area. The refiner doubles both axes. Presets above `512` (`480p` = 1600, `540p` = 2025, `768` = 2304, `720p` = 3600 grid tokens) require raising `ar_diffusion_max_grid_tokens` accordingly. |
| `model_config.ar_diffusion_max_grid_tokens` | `1152` | Bounds the canvas at one token per 16 × 16 pixels (covers up to `backbone_resolution: "512"` after 16-pixel rounding). Increasing it reserves more GPU memory before serving. |
| `model_config.stage_residency` | `auto` | Keeps both stages resident on GPUs with at least 64 GiB. `cpu_offload` moves the backbone and refiner between CPU and GPU and requires room for the active stage and AR KV together. |
| `model_config.expert_int8_weights` | `true` | On NVIDIA CUDA, expand Pro MoE expert weights to INT8 with resident stages (about 12 GiB extra per GPU). Set to `false` to keep the **experts** in packed W4. The video projections `x_qkv` and `x_proj` still use INT8. |
| `model_config.avatar_cuda_graph` | `false` | Enables reusable static KV buffers and `GraphedForward` capture for `avatar-mini` backbone conditioning and denoising steps (requires resident stages). |
| `model_config.refiner_cuda_graph` | `false` | Captures and replays the refiner transformer blocks with `GraphedForward` (requires resident stages; works with realtime serving and resident offline reuse). |
| `model_config.enable_vae_fast_path` | `true` (1-GPU non-NPU Mini) / `false` (multi-GPU Mini, Pro, NPU) | Applies Wan VAE decoder (`vae_fast_path`) and encoder (`vae_encode_fast_path`) fast-path hooks when loading the video codec. |
| `model_config.fp8_linear` | `off` | Convert eligible `Int8Linear` weights to per-channel W8A8 FP8 on NVIDIA SM89+ GPUs. This can reduce latency at the cost of quantization drift relative to INT8. |
| `model_config.sm90_int8_kernel` | `false` | Opt-in SM90 TMA+WGMMA groupwise INT8 GEMM extension compiled or loaded from the user vLLM cache at model load time (falls back to Triton when unavailable). |
| `ulysses_degree` | `1` | Sequence-parallel degree for Mini (`1`, `2`, `4`, or `8`, dividing Mini's 32 attention heads across all GPUs). Pro uses `tensor_parallel_size: 4` across four devices. |
| `vae_patch_parallel_size` | `1` | Mini only; Pro always shards the VAE over its four TP ranks and rejects any other value. On multi-GPU Mini, set it equal to `ulysses_degree` (`2`, `4`, or `8`) to shard VAE encode and decode spatially across all ranks. |

Choose `model_config.fp8_linear` according to the checkpoint precision.
The pipeline rejects incompatible combinations at startup.

- `all` requires a Mini INT8 backbone and an INT8 refiner.
- `refiner` converts only the INT8 refiner and leaves the backbone unchanged.
  Use this mode with `backbone_precision="bf16"` for a BF16 backbone and FP8 refiner.
- `off` keeps the checkpoint precisions and is required for a BF16 refiner.

Realtime resolves `stage_residency=auto` before loading the backbone. With
`cpu_offload`, experts stay packed. Offline loading leaves `auto` unresolved,
so expert expansion requires an explicit `stage_residency=resident` even when
`keep_models_resident=true`.

On NVIDIA CUDA, realtime Pro tunes packed W4A8 products at startup.
Pro also tunes eligible INT8 refiner products on first use outside Hopper.
Mini and ROCm skip both searches. Resident INT8 experts use a fixed tile. Keep Triton's disk cache (`~/.triton/cache` or `TRITON_CACHE_DIR`)
on persistent storage to reuse tuned tiles across launches. Cold starts can
take several minutes. Allow extra time with `--stage-init-timeout 900` and
`--init-timeout 1200`. New input shapes can still trigger tuning on first use.

For realtime Mini with default INT8 on one NVIDIA GPU, `cpu_offload` keeps the backbone and
refiner weights in host memory and loads only the active stage onto the GPU.
Switching stages discards the device copy without copying weights back to the
host. Budget host RAM for both stages throughout the worker lifetime. Host
pinning inherits stage `pin_cpu_memory` by default and can be overridden with
`model_config.pin_realtime_offload_memory` (`false` for pageable host memory,
`true` to opt in); if host pinning fails at startup, the worker falls back to
pageable CPU masters.
Multi-GPU deployments, other platforms, FP8 conversion and the opt-in
SM90 INT8 kernel retain the original two-way transfers.

The [Pro realtime configuration](../../vllm_omni/deploy/vidu_s3_pro_realtime.yaml)
uses TP4 (`tensor_parallel_size: 4`) across four devices and was validated at
`5f1beeb8a` on four NVIDIA L20X GPUs (`avatar-pro` 61-frame prompt-update across
5 windows with 0-sample audio drift, stop after window 1 plus clean 37-frame
restart, and `editing-pro` 37 frames across 10 windows). `avatar-mini` and
`editing-mini` were also validated with `ulysses_degree: 2` on two L20X GPUs in
addition to the single-H200 verification.
