# Vidu S3 — NVIDIA B200

> Offline audio-driven avatar video and reference-guided video editing on NVIDIA Blackwell B200

## Summary

- Vendor: Shengshu Technology (Vidu)
- Model: [`GensPI/Vidu-S3`](https://huggingface.co/GensPI/Vidu-S3)
- Task: Audio-driven Avatar (`avatar-mini`, `avatar-pro`) and reference-guided Editing (`editing-mini`, `editing-pro`)
- Mode: Offline inference through `Omni`; one request at a time
- Hardware: NVIDIA B200 (`sm_100`, 183,359 MiB per GPU; 1 GPU for Mini, 4 GPUs for Mini CP4 and Pro TP4)
- Maintainer: Community

## When to use this recipe

Use this recipe to run Vidu S3 Mini (Dense INT8) and Vidu S3 Pro (MoE W4A8, 125B–133B total parameters) offline on one or four NVIDIA B200 GPUs. A single 180 GiB B200 holds the 17 GiB T5Gemma encoder on the same device as the Mini video stages; four NVLink-connected B200 GPUs run Mini with Ulysses sequence parallelism (`ulysses_degree=4`) and Pro with tensor parallelism (`tensor_parallel_size=4`).

## Supported model contract

### Tasks and inputs

| Task | Text prompt | Media condition | Shared entrypoint |
| --- | --- | --- | --- |
| Avatar | Required; plain text or a JSON timeline | One portrait image plus driving audio, resampled to 48 kHz | `Omni` startup plus `Omni.generate` |
| Editing | Required; one static segment | One source video plus one or two ordered reference images | `Omni` startup plus `Omni.generate` |

### Output

| Category | Specification |
| --- | --- |
| Container | H.264 MP4 at 24 fps with the required `AI-generated` watermark |
| Duration | Avatar `num_frames = 1 + 12*N`, `25..1441` (1–60 s); Editing follows the source or leading `num_frames` |
| Geometry | `backbone_resolution` sets the backbone pixel area (default `512`); the refiner doubles both axes on a 16-pixel grid |
| Audio | Avatar muxes the driving audio as a 48 kHz AAC track with 1/24 s leading silence; Editing outputs video only |

### Profiles qualified on NVIDIA B200

| Profile | Devices | Topology | Qualification status |
| --- | ---: | --- | --- |
| `editing-mini`, `avatar-mini` | 1 | Single GPU (`text_encoder_device` on rank 0 GPU) | Runtime-qualified |
| `editing-mini`, `avatar-mini` | 4 | Ulysses sequence parallel (`ulysses_degree=4`) | Runtime-qualified |
| `editing-pro`, `avatar-pro` | 4 | Tensor parallel (`tensor_parallel_size=4`) | Runtime-qualified |
| `editing-mini`, `avatar-mini` | 2 | Ulysses sequence parallel (`ulysses_degree=2`) | Configuration-only (not repeated on B200) |

## References

- Model card and weights: <https://huggingface.co/GensPI/Vidu-S3>
- Technical report: <https://arxiv.org/abs/2612.05429>
- Community optimization tracker: <https://github.com/vllm-project/vllm-omni/issues/11935>
- Supported models: [`docs/models/supported_models.md`](../../docs/models/supported_models.md)
- Diffusion feature matrix: [`docs/user_guide/diffusion_features.md`](../../docs/user_guide/diffusion_features.md)
- Checkpoint layout and license details: [`recipes/GensPI/Vidu-S3-RTX-5090.md`](./Vidu-S3-RTX-5090.md)

## Hardware

| Item | Value |
| --- | --- |
| Accelerator | NVIDIA B200 (`sm_100`, 148 SMs, 1000 W power limit) |
| Per-device memory | 183,359 MiB (about 179.1 GiB HBM3e) |
| Device count | 1 (Mini) or 4 (Mini CP4 and Pro TP4) |
| Device interconnect | 18-lane NVLink (`NV18` full mesh across all 4 GPUs) |
| Qualification scope | Offline generation with official example inputs at `backbone_resolution="512"`, plus CUDA kernel unit tests |

## Software environment

| Item | Value |
| --- | --- |
| OS | Ubuntu 24.04 (`6.8.0-142-generic`, `x86_64`) |
| Python | `3.12.13` |
| Driver / CUDA runtime | NVIDIA driver `620.70.10`, PyTorch `2.14.0+cu132`, Triton `3.8.0`, cuDNN `9.25.1` |
| vLLM | `0.35.0` |
| vLLM-Omni | Source checkout measured at `e70f3fd63` |
| Extra packages | `av==16.1.0`, `soundfile==0.12.1`, `ffmpeg` on `PATH` |

## Prepare the checkpoint

Review the [Vidu S3 Community Model License](../../vllm_omni/diffusion/models/vidu_s3/LICENSE.model.txt) and accept the [`google/t5gemma-9b-9b-prefixlm-it`](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) terms on Hugging Face before downloading. Assemble a local snapshot for predictable offline startup (the runs below used `GensPI/Vidu-S3` revision `0031aea0f533417800f9f4e32f7bddf25110ae9f`):

```bash
export VIDU_S3_ROOT=/path/to/Vidu-S3

# Quantized Mini + Pro backbones, shared refiners, LightVAE and DAC audio VAE
hf download GensPI/Vidu-S3 --local-dir "$VIDU_S3_ROOT" --include \
  'model_index.json' 'lightvae/*' 'audio_vae/*' \
  'editing-mini/model_index.json' 'editing-mini/backbone/quantized/*' \
  'avatar-mini/model_index.json' 'avatar-mini/backbone/quantized/*' \
  'editing-pro/model_index.json' 'editing-pro/backbone/quantized/*' \
  'avatar-pro/model_index.json' 'avatar-pro/backbone/quantized/*' \
  'refiner/editing/quantized/*' 'refiner/avatar/quantized/*'

# Upstream video VAE, text encoder and speech encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$VIDU_S3_ROOT/local/video_vae"
hf download google/t5gemma-9b-9b-prefixlm-it --local-dir "$VIDU_S3_ROOT/local/text_encoder"
hf download facebook/wav2vec2-base-960h --local-dir "$VIDU_S3_ROOT/local/wav2vec"
```

## Command

For multi-GPU launches (`ulysses_degree=4` or `tensor_parallel_size=4`), keep `TMPDIR` on a short local directory such as `/tmp` so ZMQ `ipc://` socket paths stay within the 107-byte `sockaddr_un.sun_path` limit.

### Mini on 1x B200 or 4x B200 (`ulysses_degree=4`)

On B200, rank 0 has enough HBM to keep T5Gemma on its own GPU alongside the video stages, so `text_encoder_device` may be omitted.

```python
from pathlib import Path

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

if __name__ == "__main__":
    task = "avatar"  # or "editing"
    ulysses_degree = 4  # set to 1 for single-GPU B200

    omni = Omni(
        model="/path/to/Vidu-S3",
        model_config={"model_variant": f"{task}-mini"},
        ulysses_degree=ulysses_degree,
        task_type=task,
        enforce_eager=True,
    )
    sp = OmniDiffusionSamplingParams(seed=42)
    if task == "avatar":
        prompt = Path("assets/avatar_example_prompt.json").read_text(encoding="utf-8")
        sp.num_frames = 241
        sp.extra_args = {
            "image_path": "assets/avatar_example_image.png",
            "audio_path": "assets/avatar_example_audio.wav",
            "backbone_resolution": "512",
        }
    else:
        prompt = Path("assets/editing_example_prompt.txt").read_text(encoding="utf-8")
        sp.num_frames = 240
        sp.extra_args = {
            "video_path": "assets/editing_example_source.mp4",
            "reference_image_paths": [
                "assets/editing_example_subject.webp",
                "assets/editing_example_background.png",
            ],
            "backbone_resolution": "512",
        }
    try:
        out = omni.generate(prompt, sp, use_tqdm=False)
        Path(f"{task}_mini.mp4").write_bytes(out[0].images[0])
    finally:
        omni.close()
```

### Pro on 4x B200 (`tensor_parallel_size=4`)

```python
from pathlib import Path

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

if __name__ == "__main__":
    task = "avatar"  # or "editing"
    omni = Omni(
        model="/path/to/Vidu-S3",
        model_config={"model_variant": f"{task}-pro"},
        tensor_parallel_size=4,
        task_type=task,
        enforce_eager=True,
    )
    sp = OmniDiffusionSamplingParams(seed=42)
    if task == "avatar":
        prompt = Path("assets/avatar_example_prompt.json").read_text(encoding="utf-8")
        sp.num_frames = 241
        sp.extra_args = {
            "image_path": "assets/avatar_example_image.png",
            "audio_path": "assets/avatar_example_audio.wav",
            "backbone_resolution": "512",
        }
    else:
        prompt = Path("assets/editing_example_prompt.txt").read_text(encoding="utf-8")
        sp.num_frames = 240
        sp.extra_args = {
            "video_path": "assets/editing_example_source.mp4",
            "reference_image_paths": [
                "assets/editing_example_subject.webp",
                "assets/editing_example_background.png",
            ],
            "backbone_resolution": "512",
        }
    try:
        out = omni.generate(prompt, sp, use_tqdm=False)
        Path(f"{task}_pro.mp4").write_bytes(out[0].images[0])
    finally:
        omni.close()
```

## Verification

```bash
for video in avatar_mini.mp4 editing_mini.mp4 avatar_pro.mp4 editing_pro.mp4; do
  ffprobe -v error -count_frames \
    -show_entries stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,sample_rate \
    -of json "$video"
  ffmpeg -v error -xerror -i "$video" -f null -
done

pytest -v tests/diffusion/models/vidu_s3/test_kernels.py
```

## Qualification evidence

All measurements below were collected on one `umbriel-b200` host (4x NVIDIA B200, `NV18` interconnect) at `e70f3fd63` (with one stage loaded at a time, prior to `#11950` auto-residency and `#11951` chunked MP4 encoding) using `GensPI/Vidu-S3` revision `0031aea0f533417800f9f4e32f7bddf25110ae9f`, the official example assets from [`shengshu-ai/Vidu-S3`](https://github.com/shengshu-ai/Vidu-S3/tree/main/assets), `backbone_resolution="512"`, `seed=42`, concurrency 1, and `torch.profiler` disabled. Each row ran in a fresh process with 1 untimed warmup request followed by 3 timed requests (`Omni.generate` call to returned MP4 bytes). Peak HBM was sampled via `nvidia-smi` every 250 ms; rank 0 holds the 17 GiB T5Gemma encoder in non-TP Mini runs. In every row, all four requests (warmup plus three timed repeats) produced bit-identical `uint8` RGB frames prior to H.264 encoding.

| Variant and topology | Output | Warm median (ms) | 3 samples (ms) | Backbone denoise (ms) | Refiner + VAE (ms) | Stage reload + MP4 mux (ms) | Peak HBM, rank 0 / ranks 1–3 (MiB) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `editing-mini`, 1x B200 | `832x1248`, 48f (2.00 s) | 15,453 | `15,474 / 15,453 / 15,291` | 1,813 | 4,823 | 6,967 | `35,028` / — |
| `editing-mini`, 4x B200 (`ulysses_degree=4`) | `832x1248`, 48f (2.00 s) | 11,827 | `12,081 / 11,478 / 11,827` | 1,102 | 1,899 | 6,437 | `34,790` / `17,182` |
| `editing-pro`, 4x B200 (`tensor_parallel_size=4`) | `832x1248`, 48f (2.00 s) | 26,222 | `25,518 / 29,874 / 26,222` | 14,366 | 1,656 | 8,643 | `29,244` / `29,352` |
| `avatar-mini`, 1x B200 | `768x1376`, 49f + AAC (2.04 s) | 17,548 | `17,548 / 18,637 / 17,092` | 2,162 | 3,848 | 8,950 | `41,832` / — |
| `avatar-mini`, 4x B200 (`ulysses_degree=4`) | `768x1376`, 49f + AAC (2.04 s) | 14,803 | `15,604 / 13,699 / 14,803` | 830 | 1,476 | 10,356 | `40,338` / `22,510` |
| `avatar-pro`, 4x B200 (`tensor_parallel_size=4`) | `768x1376`, 49f + AAC (2.04 s) | 24,282 | `23,803 / 24,282 / 24,507` | 10,961 | 1,495 | 10,122 | `29,146` / `28,956` |
| `avatar-mini`, 4x B200 (`ulysses_degree=4`) | `768x1376`, 241f + AAC (10.04 s) | 33,165 | `33,165 / 32,890 / 37,112` | 4,584 | 7,455 | 16,726 | `41,412` / `23,590` |
| `avatar-pro`, 4x B200 (`tensor_parallel_size=4`) | `768x1376`, 241f + AAC (10.04 s) | 77,818 | `79,102 / 77,818 / 77,272` | 51,440 | 5,885 | 16,642 | `30,322` / `30,284` |
| `editing-mini`, 4x B200 (`ulysses_degree=4`) | `832x1248`, 240f (10.00 s) | 31,379 | `31,199 / 31,379 / 31,637` | 4,191 | 8,983 | 13,332 | `34,822` / `17,186` |
| `editing-pro`, 4x B200 (`tensor_parallel_size=4`) | `832x1248`, 240f (10.00 s) | 83,055 | `83,055 / 83,332 / 82,999` | 56,997 | 6,999 | 14,579 | `29,364` / `29,364` |

## Notes

- **Memory usage:** With one stage loaded at a time (`keep_models_resident=False`, the default for Pro), Pro TP4 peaks around 30 GiB per B200 GPU. On current `main`, Mini defaults `keep_models_resident` to `True` on 180 GiB B200 cards, keeping the VAE, backbone, and refiner resident across stages and requests.
- **Key flags:** `enforce_eager=True` is required at the `Omni` entrypoint; `ulysses_degree` applies to Mini only and `tensor_parallel_size=4` applies to Pro only.
- **Known limitations:** Realtime WebSocket streaming (`/v1/realtime/video`), `ulysses_degree=2`, and `backbone_resolution` presets above `512` were not exercised in this B200 qualification run.

## Supported features

See the [diffusion features guide](../../docs/user_guide/diffusion_features.md) for shared feature semantics.

| Feature | Status on B200 | Notes |
| --- | --- | --- |
| Sequence parallelism (Ulysses) | Supported (Mini) | `ulysses_degree` 1 or 4 runtime-qualified; `2` configuration-only; `ring_degree` and `allgather_degree` must stay `1` |
| Tensor parallelism | Supported (Pro) | `tensor_parallel_size=4` required for `avatar-pro` and `editing-pro`; spatial VAE and sequence refiner shard over the same 4-GPU world group |
| Pre-quantized checkpoints | Supported | Mini INT8 (`W8A8`), Pro calibrated `W4A8`; online quantization flags do not apply |
| Realtime step execution | Configuration-only on B200 | Supported by `ARDiffusionEngine` (see [`Vidu-S3-H200.md`](./Vidu-S3-H200.md)); not run in this offline qualification |
| Request batching, CFG/PP/HSDP, LoRA, CPU layerwise offload, engine-level `enforce_eager=False` | Unsupported | Rejected by `ViduS3Pipeline` at construction |
