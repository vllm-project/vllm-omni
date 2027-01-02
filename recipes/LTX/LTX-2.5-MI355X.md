# LTX-2.5 — AMD Instinct MI355X

> Text-to-video and first-frame image-to-video with synchronized audio on one AMD Instinct MI355X

## Summary

- Vendor: Lightricks
- Model: [`Lightricks/LTX-2.5-Diffusers`](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)
- Task: text-to-video (T2V) and first-frame image-to-video (I2V), with 48 kHz stereo audio
- Mode: offline (`examples/`) and online (`vllm serve --omni`)
- Hardware: 1x AMD Instinct MI355X 288 GB (gfx950), ROCm
- Maintainer: Community

## When to use this recipe

Use it to run any of the four LTX-2.5 video pipelines on a single MI355X,
including the 1920x1088 two-stage pipelines at the model's native output size.
For the model contract, licenses, pipeline semantics, and decoder options, see
the [main LTX-2.5 recipe](./LTX-2.5.md). This file records only the
MI355X-specific setup, the validated profiles, and their evidence.

> **1920x1088 two-stage needs the na3d int64 fix
> ([#11731](https://github.com/vllm-project/vllm-omni/pull/11731)).** Without
> it, the ROCm DiffVAE decode hits a GPU memory fault once its last-stage tensor
> exceeds 2**31 elements, i.e. when width x height x frames exceeds about 134M.
> 1920x1088x121 is 1.88x that limit; the one-stage 960x544x121 profiles (0.47x)
> do not need the fix.

## Supported model contract

Inputs, outputs, and pipeline schedules follow the
[main recipe](./LTX-2.5.md#choose-a-pipeline). Profiles validated on this
hardware, each with 121 frames at 24 fps and 48 kHz stereo audio:

| Pipeline | Size | Steps | T2V | I2V |
| --- | --- | ---: | --- | --- |
| `LTX2DistilledOneStagePipeline` | 960x544 | 8 | ✅ online and offline | ✅ online and offline |
| `LTX2DistilledTwoStagePipeline` | 1920x1088 | 8 + 3 | ✅ online and offline | ✅ online and offline |
| `LTX2Pipeline` | 960x544 | 30 | ✅ online and offline | ✅ offline; online not run |
| `LTX2TwoStagePipeline` | 1920x1088 | 30 + 3 | ✅ online and offline | ✅ offline; online not run |

## References

- [Main LTX-2.5 recipe](./LTX-2.5.md)
- [LTX-2.5-Diffusers model card](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)
- [Generic T2V example](../../examples/offline_inference/text_to_video/text_to_video.py)
- [Generic I2V example](../../examples/offline_inference/image_to_video/image_to_video.py)
- [ROCm installation guide](../../docs/getting_started/installation/gpu.md)
- [na3d int64 fix, #11731](https://github.com/vllm-project/vllm-omni/pull/11731)

## Hardware

- Accelerator model and per-device memory: AMD Instinct MI355X, 288 GB HBM3E (gfx950)
- Number of devices: 1
- Device interconnect: not used (single device)
- Host memory: not material; no CPU offload
- Qualification scope: runtime-qualified for the profiles in the contract table

## Software environment

- OS: Ubuntu 22.04.5 in the container (host Ubuntu 22.04.2)
- Python: 3.12.16
- Driver / runtime: amdgpu 6.16.13; ROCm 10.0 (`torch 2.13.0+rocm10.0.0`); Triton 3.8.0
- vLLM version: 0.34.0 (`vllm/vllm-openai-rocm:v0.34.0` base image)
- vLLM-Omni version or commit: `main` at `5dd51173a`, plus the #11731 kernel change (an equivalent variant); `docker/Dockerfile.rocm` image
- Diffusers: 0.42.1
- Checkpoint: `Lightricks/LTX-2.5-Diffusers` at revision `6c8059af7e66620e0c6bab3237cd591e2fdf61b7`;
  the commands below were validated at that revision

## Command

Build the image as in the
[ROCm installation guide](../../docs/getting_started/installation/gpu.md).
The `vllm/vllm-openai-rocm:v0.34.0` base image uses zstd-compressed layers and
the Dockerfile uses `COPY --link`, so use Docker Engine 23.0 or newer.

```bash
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.rocm -t vllm-omni-rocm .

docker run --rm -it \
  --group-add=video --ipc=host \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --device /dev/kfd --device /dev/dri \
  -e HIP_VISIBLE_DEVICES=0 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 8000:8000 \
  --entrypoint bash \
  vllm-omni-rocm
```

Inside the container, serve one pipeline:

```bash
vllm serve Lightricks/LTX-2.5-Diffusers \
  --omni \
  --model-class-name LTX2DistilledTwoStagePipeline \
  --host 0.0.0.0 \
  --port 8000 \
  --stage-init-timeout 900
```

T2V and I2V requests:

```bash
curl -sS --fail-with-body -X POST http://127.0.0.1:8000/v1/videos/sync \
  -F 'prompt=A cinematic shot of a red fox walking through a snowy forest at dawn, the camera tracking alongside, snow crunching underfoot.' \
  -F width=1920 -F height=1088 -F num_frames=121 -F fps=24 \
  -F num_inference_steps=8 -F seed=42 \
  -o ltx25-mi355x-t2v.mp4

curl -sS --fail-with-body -X POST http://127.0.0.1:8000/v1/videos/sync \
  -F "input_reference=@/absolute/path/to/first-frame.png;type=image/png" \
  -F 'prompt=The red fox walks forward while the camera tracks alongside.' \
  -F width=1920 -F height=1088 -F num_frames=121 -F fps=24 \
  -F num_inference_steps=8 -F seed=42 \
  -o ltx25-mi355x-i2v.mp4
```

For the other pipelines, change `--model-class-name` and use the size and step
count from the contract table. The offline commands are the same as in the
[main recipe](./LTX-2.5.md#offline-inference).

The legacy ConvVAE decoder works through the offline Python API
(`Omni(..., stage_overrides='{"0":{"extras":{"ltx2_use_conv_vae":true}}}')`);
see [Video decoder](./LTX-2.5.md#video-decoder).

## Verification

```bash
ffprobe -v error -select_streams v:0 -count_packets \
  -show_entries stream=width,height,r_frame_rate,nb_read_packets -of csv=p=0 ltx25-mi355x-t2v.mp4
ffprobe -v error -select_streams a:0 \
  -show_entries stream=sample_rate,channels -of csv=p=0 ltx25-mi355x-t2v.mp4
```

Expected output for the two-stage request:

```text
1920,1088,24/1,121
48000,2
```

## Notes

- Memory usage: one MI355X holds every profile. Peak HBM was not measured.
  Distilled one-stage weights load as 66.1 GiB.
- Key flags: no ROCm-specific flags are needed. With this image, an empty
  MIOpen cache adds at most about 3 s to the first request, so `MIOPEN_FIND_MODE` and a
  persistent `MIOPEN_USER_DB_PATH` are optional (see the evidence below).
- Known limitations:
    - 1920x1088 two-stage needs #11731 (see the note at the top).
    - Online I2V for the Full/SFT pipelines and online ConvVAE were not run.
    - ConvVAE was exercised only with distilled one-stage T2V at 960x544.
    - Multi-GPU (`--usp`, VAE patch parallel), FP8, and LoRA were not run on
      this hardware.
    - Other AMD GPUs, such as MI300X and MI325X, are not covered by this recipe.

## Supported features

| Feature | Status on 1x MI355X | Guide |
| --- | --- | --- |
| Online serving (`/v1/videos/sync`) | ✅ T2V on all four pipelines; I2V on the distilled pipelines | [Main recipe](./LTX-2.5.md#online-serving) |
| Offline examples | ✅ T2V and I2V on all four pipelines | [Main recipe](./LTX-2.5.md#offline-inference) |
| DiffVAE decoder (default) | ✅ | [Video decoder](./LTX-2.5.md#video-decoder) |
| ConvVAE decoder | ✅ offline Python API, distilled one-stage T2V 960x544; online not run | [Video decoder](./LTX-2.5.md#video-decoder) |
| Ulysses SP / VAE patch parallel | not run | [Main recipe](./LTX-2.5.md#multi-gpu-low-latency-path) |
| FP8 quantization | not run | [Main recipe](./LTX-2.5.md#h100-80-gb-fp8) |
| Text-to-audio (`LTX2TextToAudioPipeline`) | not run | [Main recipe](./LTX-2.5.md#choose-a-pipeline) |

## Qualification evidence

All measurements below are qualification evidence, not a benchmark.

### Online serving

- **Setup:**
    - Checkpoint `6c8059af`, BF16, 1x MI355X, otherwise idle.
    - One `vllm serve` process per pipeline, concurrency 1, seed 42, 121 frames.
    - Times are client wall time for `POST /v1/videos/sync`, including decode and
    MP4/audio muxing.
- **Samples:** request 1 includes in-process warm-up; "warm" is the range of
  requests 2-3 (T2V) or 2 (I2V).
- **Result:** 16/16 requests returned HTTP 200 with the expected geometry, frame
  count, and audio. Outputs were inspected visually: I2V frame 0 matches the
  input image, and T2V follows the prompt.

| Pipeline | Size | Steps | First request | Warm T2V | Warm I2V |
| --- | --- | ---: | ---: | ---: | ---: |
| `LTX2DistilledOneStagePipeline` | 960x544 | 8 | 22.3 s | 5.0 s | 5.0 s |
| `LTX2DistilledTwoStagePipeline` | 1920x1088 | 8 + 3 | 27.8 s | 16.0-16.1 s | 16.0 s |
| `LTX2Pipeline` | 960x544 | 30 | 55.1 s | 35.2-35.6 s | not run |
| `LTX2TwoStagePipeline` | 1920x1088 | 30 + 3 | 70.3 s | 45.9-46.2 s | not run |

- **Server startup** (to `/health`) was 45-275 s and depends mostly on how fast
  the checkpoint is read; the 275 s case read 66 GiB from network storage.

### Cold MIOpen cache

- **Setup:** offline distilled one-stage T2V, 960x544x121, 8 steps. Each case
  starts with an empty `MIOPEN_USER_DB_PATH` and `MIOPEN_CUSTOM_CACHE_DIR`, then
  runs again warm in a new process.
- **Time:** the example script's `Total generation time`, i.e. the first request
  in a fresh process. AITER JIT modules were already built.

| Decoder | MIOpen find mode | Cold | Warm |
| --- | --- | ---: | ---: |
| DiffVAE | default | 20.0 s | 16.9 s |
| DiffVAE | `FAST` | 18.6 s | 19.1 s |
| ConvVAE | default | 16.5 s | 13.3 s |
| ConvVAE | `FAST` | 16.7 s | 14.8 s |

### Offline

- All eight offline T2V/I2V profiles in the contract table completed with the
  expected geometry, frame count, and audio; I2V frame 0 matches the input
  image. Six of them ran while the GPU was shared with another job, so offline
  timings are not reported.
