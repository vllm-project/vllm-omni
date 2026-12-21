# Vidu S3 Mini on NVIDIA GeForce RTX 4090 (SM89)

This recipe runs `avatar-mini` and `editing-mini` offline through
`Omni.generate()` on **one or two NVIDIA GeForce RTX 4090 (24 GB, SM 8.9)**
GPUs. It uses the released INT8 Mini weights and compares keeping the T5Gemma
text encoder on CPU (`text_encoder_device="cpu"`) against placing it on the
second RTX 4090 (`text_encoder_device="cuda:1"`).

## Environment

| Component | Tested version |
| --- | --- |
| GPUs | 2× NVIDIA GeForce RTX 4090 (`24,564 MiB` / `23.99 GiB` each, SM 8.9) |
| Host CPU | 2× AMD EPYC 7542 32-Core (64 cores / 128 threads) |
| Host RAM | `125 GiB` (`8 GiB` swap) |
| Storage | OS: `953.9 GiB` NVMe (`SAMSUNG MZVL21T0HCLR-00B00`); weights (`/data/models`): `1.8 TiB` external USB SSD (`SN7100 2TB`) |
| NVIDIA driver | `595.112.07` |
| Python / CUDA | `3.12.3` / `13.2` |
| PyTorch / Triton | `2.14.0+cu132` / `3.8.0` |
| vLLM | `0.35.0` (`g4cc0dd4cb`) |
| vLLM-Omni | `7451c71b` (`vidu-s3-rtx4090` branch, editable checkout) |
| Transformers | `5.22.0` |
| PyAV / SoundFile | `16.1.0` / `0.12.1` |
| FFmpeg / FFprobe | `6.1.1-3ubuntu5` |

> **Compatibility notes observed on this stack**
>
> 1. **`text_encoder_device="cpu"` on vLLM `0.35.0` (fixed in this branch):**
>    `vllm_omni/diffusion/models/t5_encoder/t5_gemma_encoder.py` previously called
>    `self.rotary_emb.forward_native(positions, q, k)` when `q.device.type == "cpu"`.
>    In vLLM `0.35.0`, `RotaryEmbedding.forward_native()` dispatches to the
>    CUDA-only `ir.ops.rotary_embedding` (`_C::rotary_embedding_out`), raising
>    `NotImplementedError: Could not run '_C::rotary_embedding_out' with arguments from the 'CPU' backend.`
>    This branch routes CPU calls to `RotaryEmbedding.forward_static(...)`
>    directly (`46b7c99d`, verified with `test_t5_gemma_cpu_rope.py` and
>    unhooked runs of both `editing-mini` `te=cpu`: `86.78 s`, GPU 0 peak
>    `16,940 MiB`, `decode_ok=True`; and `avatar-mini` `te=cpu` via verbatim
>    `run_vidu_4090.py`: `74.36 s` run 0 / `67.41 s` warm 1, GPU 0 peak
>    `22,242 MiB`, `decode_ok=True`). On dual-GPU hosts, `text_encoder_device="cuda:1"` is
>    still recommended for lower text-encoding latency.
> 2. **cuDNN library search order (container images):**
>    If `test_kernels.py` reports `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`
>    looking for `libcudnn_engines_runtime_compiled.so.9.24.0`, prepend
>    PyTorch's bundled cuDNN directory ahead of any system override:
>
>    ```bash
>    export LD_LIBRARY_PATH="$(python3 -c 'import nvidia.cudnn, pathlib; print(pathlib.Path(next(iter(nvidia.cudnn.__path__))) / "lib")'):${LD_LIBRARY_PATH}"
>    ```
>
>    With that path prepended, 41 tests passed and 38 were skipped (NPU/SM90)
>    across `tests/diffusion/models/vidu_s3/test_kernels.py` and
>    `test_cuda_kernels.py`.

## Prepare weights and sample inputs

Assemble the local snapshot layout described in the
[RTX 5090 recipe](./Vidu-S3-RTX-5090.md#prepare-the-checkpoint), and download
the unmodified
[official example assets](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets).
All weight files used in the measurements below are SHA-256 verified against
their Hugging Face LFS digests:

- `GensPI/Vidu-S3`: `model_index.json`, `lightvae/*`, `audio_vae/*`,
  `editing-mini/backbone/quantized/*`, `refiner/editing/quantized/*`,
  `avatar-mini/backbone/quantized/*`, `refiner/avatar/quantized/*`
- `google/t5gemma-9b-9b-prefixlm-it`: config/tokenizer files and encoder shards
  `model-00001-of-00009.safetensors` through `model-00004-of-00009.safetensors`
  (saved under `$VIDU_S3_ROOT/local/text_encoder/`)
- `Wan-AI/Wan2.2-TI2V-5B`: `Wan2.2_VAE.pth` (under `$VIDU_S3_ROOT/local/video_vae/`)
- `facebook/wav2vec2-base-960h` (under `$VIDU_S3_ROOT/local/wav2vec/`)

## Run offline generation

Save the script below as `run_vidu_4090.py`:

```python
import argparse
import os
import subprocess
import threading
import time
from pathlib import Path

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


class GPUMemPoller:
    """Poll per-GPU driver memory used (MiB) via nvidia-smi."""

    def __init__(self, interval_s: float = 0.2) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peaks_mib: dict[str, int] = {}

    def _poll_once(self) -> None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=2,
            )
            for line in out.strip().splitlines():
                idx, used = (p.strip() for p in line.split(","))
                key = f"gpu{idx}"
                self.peaks_mib[key] = max(self.peaks_mib.get(key, 0), int(used))
        except Exception:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.peaks_mib = {}
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, int]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._poll_once()
        return dict(self.peaks_mib)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("avatar", "editing"))
    parser.add_argument("--te-device", choices=("cpu", "cuda:1"), default="cuda:1")
    parser.add_argument("--num-frames", type=int, default=37)
    parser.add_argument("--resolution", default="512")
    parser.add_argument("--conditioning-cache-size", type=int, default=4)
    parser.add_argument("--num-runs", type=int, default=2, help="1=run 0 only, 2=run 0 + warm repeat")
    args = parser.parse_args()

    assets = Path(os.environ["VIDU_S3_ASSETS"]).resolve()
    params = OmniDiffusionSamplingParams()
    params.seed = 42
    params.num_frames = args.num_frames

    if args.task == "avatar":
        prompt = (assets / "avatar_example_prompt.json").read_text(encoding="utf-8")
        params.extra_args = {
            "image_path": str(assets / "avatar_example_image.png"),
            "audio_path": str(assets / "avatar_example_audio.wav"),
        }
    else:
        prompt = (assets / "editing_example_prompt.txt").read_text(encoding="utf-8")
        params.extra_args = {
            "video_path": str(assets / "editing_example_source.mp4"),
            "reference_image_paths": [
                str(assets / "editing_example_subject.webp"),
                str(assets / "editing_example_background.png"),
            ],
        }
    params.extra_args["backbone_resolution"] = args.resolution

    poller = GPUMemPoller(interval_s=0.2)
    poller.start()
    t_init = time.perf_counter()
    omni = Omni(
        model=os.environ["VIDU_S3_ROOT"],
        model_config={
            "model_variant": f"{args.task}-mini",
            "text_encoder_device": args.te_device,
            "conditioning_cache_size": args.conditioning_cache_size,
        },
        task_type=args.task,
        enforce_eager=True,
    )
    startup_s = time.perf_counter() - t_init
    print(f"startup={startup_s:.2f}s nvml_peaks_mib={poller.stop()}")
    try:
        for i in range(args.num_runs):
            label = "run_0" if i == 0 else f"warm_{i}"
            poller.start()
            t0 = time.perf_counter()
            output = omni.generate(prompt, params, use_tqdm=False)
            elapsed_s = time.perf_counter() - t0
            peaks = poller.stop()
            te_tag = args.te_device.replace(":", "")
            out_path = Path(
                f"{args.task}_te-{te_tag}_r{args.resolution}_c{args.conditioning_cache_size}_{label}.mp4"
            )
            out_path.write_bytes(output[0].images[0])
            print(f"{label}: wall={elapsed_s:.2f}s nvml_peaks_mib={peaks} out={out_path}")
    finally:
        omni.close()


if __name__ == "__main__":
    main()
```

### Dual RTX 4090 (recommended: text encoder on `cuda:1`)

```bash
export VIDU_S3_ROOT=/data/models/Vidu-S3
export VIDU_S3_ASSETS=/data/models/Vidu-S3-assets
export CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 run_vidu_4090.py editing --te-device cuda:1 --num-frames 37 --resolution 512 --conditioning-cache-size 0 --num-runs 2
python3 run_vidu_4090.py editing --te-device cuda:1 --num-frames 37 --resolution 512 --conditioning-cache-size 4 --num-runs 2
python3 run_vidu_4090.py editing --te-device cuda:1 --num-frames 37 --resolution 768 --conditioning-cache-size 0 --num-runs 1
python3 run_vidu_4090.py avatar  --te-device cuda:1 --num-frames 37 --resolution 512 --conditioning-cache-size 0 --num-runs 2
```

### Single RTX 4090 (text encoder on CPU)

```bash
export VIDU_S3_ROOT=/data/models/Vidu-S3
export VIDU_S3_ASSETS=/data/models/Vidu-S3-assets
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 run_vidu_4090.py editing --te-device cpu --num-frames 37 --resolution 512 --conditioning-cache-size 0 --num-runs 2
python3 run_vidu_4090.py avatar  --te-device cpu --num-frames 37 --resolution 512 --conditioning-cache-size 0 --num-runs 2
```

### Verify output streams

```bash
for video in editing_te-cuda1_r512_c0_warm_1.mp4 avatar_te-cuda1_r512_c0_warm_1.mp4; do
  ffprobe -v error -count_frames -show_entries \
    stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,duration,sample_rate \
    -of json "$video"
  ffmpeg -nostdin -v error -xerror -i "$video" -map 0:v:0 -map '0:a?' -f null -
done
```

## Measured performance (`num_frames=37`, `backbone_resolution="512"`, `seed=42`)

All runs used `enforce_eager=True`, passed full `ffmpeg -v error -xerror`
decode verification, and polled per-GPU driver memory every `200 ms` with
`nvidia-smi`. Because 24 GB cards cannot keep the VAE, backbone, and refiner
resident together, every request reloads each stage once (two VAE loads).

### End-to-end latency and peak VRAM (profiled comparison, single warm observation per row)

| Task | TE device | Cache | Output | Startup | Run 0 (s) | Warm `req_1` (s) | GPU 0 NVML Peak | GPU 1 NVML Peak | Speedup (warm) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `editing-mini` | `cpu`* | `0` | `832×1248`, 37f, 24 fps | `26.32 s` | `67.19`† | `70.99` | `16,962 MiB` | `1 MiB` | `1.00×` |
| `editing-mini` | `cuda:1` | `0` | `832×1248`, 37f, 24 fps | `17.47 s` | `22.58`† | `21.65` | `16,962 MiB` | `18,232 MiB` | `3.28×` |
| `editing-mini` | `cuda:1` | `4` | `832×1248`, 37f, 24 fps | — | `22.82`† | `18.33` | `16,962 MiB` | `18,142 MiB` | `3.87×`‡ |
| `avatar-mini` | `cpu`* | `0` | `768×1376`, 37f + 48 kHz AAC | `31.32 s` | `142.91` | `80.43` | `22,242 MiB` | `1 MiB` | `1.00×` |
| `avatar-mini` | `cuda:1` | `0` | `768×1376`, 37f + 48 kHz AAC | `20.12 s` | `32.94` | `24.26` | `22,242 MiB` | `18,550 MiB` | `3.32×` |

\* Profiled comparison rows were measured with an equivalent `forward_static`
CPU RoPE hook before commit `46b7c99d` landed. Post-`46b7c99d` unhooked runs
are recorded immediately below.
† First-ever cold Triton compilation for `editing-mini` (`te=cuda:1`, initial
unprofiled run) was `110.93 s`; subsequent runs reused the persistent Triton
disk cache.
‡ **Combined gain** from both `te=cuda:1` placement (`3.28×` vs `te=cpu`) and
`conditioning_cache_size=4` warm cache hit (observed `1.18×` over `cache=0` on
`cuda:1`; note that the `cache=0` profiled run also wrote raw RGB24 dumps to
disk whereas `cache=4` only hashed them, so `1.18×` may include minor disk
I/O difference).

### Separate `backbone_resolution="768"` VRAM probe (single Run 0, no warm repeat)

| Task | TE device | Cache | Output | Run 0 (s) | GPU 0 NVML Peak | GPU 1 NVML Peak | Decode |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `editing-mini` (`768`) | `cuda:1` | `0` | `1248×1856`, 37f, 24 fps | `60.48`† | `22,642 MiB` | `18,232 MiB` | Pass |

### Verbatim `run_vidu_4090.py` verification (post-`46b7c99d`, no hook)

Running the exact `run_vidu_4090.py` script above with the documented cuDNN
`LD_LIBRARY_PATH` override produced:

- **`avatar-mini` (`te=cpu`, `cache=0`, `--num-runs 2`):**
  `startup=42.93 s`, `run_0=74.36 s` (`gpu0: 22,240 MiB`),
  `warm_1=67.41 s` (`gpu0: 22,242 MiB`); `768×1376` 37f + `48 kHz` AAC,
  `ffmpeg -v error -xerror` passed.
- **`editing-mini` (`te=cuda:1`, `cache=0`, `--num-runs 4`):**
  `startup=30.80 s`, `run_0=24.62 s` (`gpu0: 16,940 MiB`, `gpu1: 18,232 MiB`),
  3 warm samples: `20.55 s`, `20.49 s`, `20.66 s` (**mean `20.57 s`**,
  `gpu0: 16,962 MiB`, `gpu1: 18,232 MiB`); `832×1248` 37f,
  `ffmpeg -v error -xerror` passed.

**24 GB headroom note:** Avatar Mini's backbone shards total `24.49 GiB` on
disk, yet after CPU-side `precompute_adaln` pruning the module loads at
`16.87 GB` allocated and peaks at `21.73 GB` allocated (`22,242 MiB` NVML),
leaving about `2.3 GiB` free on an RTX 4090. Editing Mini at
`backbone_resolution="768"` (`1248×1856`) peaks at `22,642 MiB` NVML (about
`1.9 GiB` free).

### Stage-by-stage breakdown (warm `req_1`, `conditioning_cache_size=0`)

#### Editing Mini (`832×1248`, 37 frames)

| Stage | `te=cpu`* | `te=cuda:1` | GPU 0 Alloc Peak | Notes |
| --- | ---: | ---: | ---: | --- |
| `encode_text` | `50.02 s` | `0.13 s` | `0.01 GB` | `385×` faster on `cuda:1` (GPU 1 peak `18.59 GB`) |
| `stage_model(vae)` (1st) | `0.25 s` | `0.24 s` | `0.38 GB` | Reloaded per request |
| `prepare_rollout` (total) | `53.43 s` | `3.52 s` | `1.69 GB` | Includes text + VAE load + media encode |
| `stage_model(backbone)` | `3.16 s` | `3.55 s` | `11.58 GB` | Reloaded per request |
| `run_backbone` | `2.10 s` | `2.11 s` | `16.60 GB` | Identical compute time |
| `stage_model(refiner)` | `1.62 s` | `1.55 s` | `5.23 GB` | Reloaded per request |
| `stage_model(vae)` (2nd) | `0.22 s` | `0.23 s` | `5.61 GB` | Reloaded for decode |
| `mp4_encoder` (push / finish) | `0.21 / 0.58 s` | `0.19 / 0.45 s` | — | Chunked MP4 encode |
| `refine_to_mp4` (total) | `11.27 s` | `11.19 s` | `8.46 GB` | Identical compute time |
| **Total (`request_done`)** | **`70.99 s`** | **`21.65 s`** | — | **`3.28×` speedup** |

With the Mini default `conditioning_cache_size=4` on `te=cuda:1`, a repeated
request skips prompt and media encoding (`encode_text`: `0.00 s`,
`prepare_rollout`: `0.82 s`, total: `18.33 s`, `−3.32 s`) with bit-identical
output.

#### Avatar Mini (`768×1376`, 37 frames + 48 kHz AAC)

| Stage | `te=cpu`* | `te=cuda:1` | GPU 0 Alloc Peak | Notes |
| --- | ---: | ---: | ---: | --- |
| `encode_text` | `37.04 s` | `0.11 s` | `0.21 GB` | `337×` faster on `cuda:1` (GPU 1 peak `18.93 GB`) |
| `stage_model(vae)` (1st) | `0.26 s` | `0.25 s` | `0.58 GB` | Reloaded per request |
| `encode_avatar_audio` | `0.32 s` | `0.04 s` | `1.89 GB` | `8×` faster when DAC resides on `cuda:1` |
| `prepare_rollout` (total) | `39.61 s` | `2.26 s` | `1.89 GB` | Includes text + VAE + portrait + audio |
| `stage_model(backbone)` | `22.71 s` | `5.61 s` | `16.87 GB` | Higher host RAM pressure with 17 GiB TE on CPU |
| `run_backbone` | `2.37 s` | `2.37 s` | `21.73 GB` | Identical compute time |
| `stage_model(refiner)` | `4.82 s` | `3.21 s` | `10.52 GB` | Reloaded per request |
| `stage_model(vae)` (2nd) | `0.30 s` | `0.27 s` | `10.90 GB` | Reloaded for decode |
| `mp4_encoder` (push / finish) | `0.23 / 0.72 s` | `0.25 / 0.70 s` | — | Video `1.541667 s`, audio `1.541000 s` |
| `refine_to_mp4` (total) | `14.51 s` | `12.97 s` | `13.83 GB` | |
| **Total (`request_done`)** | **`80.43 s`** | **`24.26 s`** | — | **`3.32×` speedup** |

## Output parity (pre-encoder RGB24 frames)

`run_vidu_4090.py` reproduces end-to-end latency and per-GPU NVML peak memory.
The stage-by-stage timings above and the parity metrics below were captured
with an external `sitecustomize.py` hook wrapping `ViduS3Pipeline` stage
methods (with CUDA sync) and `ChunkedMP4Encoder.push` to hash/dump raw RGB24
`[T, H, W, 3]` frames before H.264 encoding. To compare two decoded MP4s
without the hook, extract raw RGB24 frames with `ffmpeg` and compute MSE/PSNR:

```bash
ffmpeg -i editing_te-cpu_r512_c0_warm_1.mp4 -f rawvideo -pix_fmt rgb24 a.rgb24
ffmpeg -i editing_te-cuda1_r512_c0_warm_1.mp4 -f rawvideo -pix_fmt rgb24 b.rgb24
python3 -c "
import math, numpy as np
a = np.fromfile('a.rgb24', np.uint8).astype(np.float64)
b = np.fromfile('b.rgb24', np.uint8).astype(np.float64)
mse = float(np.mean((a - b) ** 2))
print('PSNR:', float('inf') if mse == 0 else 10 * math.log10(255.0**2 / mse), 'dB')
"
```

Within each placement (`te=cpu` or `te=cuda:1`), repeated runs (`req_0` vs
`req_1`) are bit-identical. Moving T5Gemma-9B between CPU and `cuda:1`
introduces small BF16 reduction/RoPE differences that propagate through
diffusion:

| Task | Comparison | Shape | Bit-identical | Whole-clip PSNR | Min-frame PSNR | MAE (`/255`) | Nonzero diff |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `editing-mini` | `te=cpu` vs `te=cuda:1` | `37×1248×832×3` | No | `37.38 dB` | `31.32 dB` | `0.734` | `40.83%` |
| `editing-mini` | `cache=0` vs `cache=4` (`te=cuda:1`) | `37×1248×832×3` | Yes | `∞` | `∞` | `0.000` | `0.00%` |
| `avatar-mini` | `te=cpu` vs `te=cuda:1` | `37×1376×768×3` | No | `32.03 dB` | `25.41 dB` | `1.815` | `58.03%` |

## Limitations

- Single-GPU `text_encoder_device="cpu"` on vLLM `0.35.0` requires the CPU
  RoPE fix (`46b7c99d`) included on this branch.
- Measurements cover short offline Mini clips (`37 frames`). Longer clips,
  realtime WebSocket streaming, Ulysses sequence parallelism, and Pro TP4 are
  outside the scope of this recipe.
