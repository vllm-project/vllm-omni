# Vidu S3 Mini on NVIDIA GB10

Run the INT8 Mini checkpoints of [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3)
offline on **one NVIDIA GB10** (SM 12.1, 128 GB unified memory). Both tasks
use `Omni.generate()` with the T5Gemma text encoder on the same GPU. Leave
`keep_models_resident` unset to use the default automatic policy (Auto).

| Task | Official inputs | Generated video at 24 fps | Audio |
| --- | --- | --- | --- |
| Editing Mini | Source video, subject and background references, text prompt | 48 frames, 832 × 1248, H.264 | None |
| Avatar Mini | Portrait, driving audio, JSON prompt | 49 frames, 768 × 1376, H.264 | AAC, 48 kHz |

[This validation](https://github.com/vllm-project/vllm-omni/issues/11935#issuecomment-7799101808)
covers short clips with one request at a time. It excludes Pro, streaming,
longer clips and concurrent requests.

## Set up the tested environment

Use an empty working directory on Linux aarch64 with a CUDA 13.2 development
environment, Python 3.12 and its development headers, a C++ compiler, Git,
`uv`, `libsndfile`, `ffmpeg` and `ffprobe`. Run the commands in the same Bash shell.

| Component | Tested version |
| --- | --- |
| vLLM-Omni | [`333718286`](https://github.com/vllm-project/vllm-omni/commit/333718286ecb36263a1c7ffa0e6025b67a9cdf5c) |
| NVIDIA driver / CUDA / cuDNN | 595.99.02 / 13.2 / 9.25.1 |
| Python / vLLM / PyTorch | 3.12.3 / 0.36.0 (`770a0d5ea`) / 2.14.0+cu132 |
| Transformers / Triton | 5.25.1 / 3.8.0 |
| PyAV / SoundFile / FFmpeg | 19.1.0 / 0.14.0 / 6.1.1 |

Install the CUDA wheels and load the pinned cuDNN runtime from a separate
directory, following the [CUDA image at the tested revision](https://github.com/vllm-project/vllm-omni/blob/333718286ecb36263a1c7ffa0e6025b67a9cdf5c/docker/Dockerfile.cuda).

```bash
git clone --filter=blob:none --no-checkout https://github.com/vllm-project/vllm-omni.git omni
git -C omni switch --detach 333718286ecb36263a1c7ffa0e6025b67a9cdf5c
uv venv --python 3.12 .venv
source .venv/bin/activate
export VLLM_OMNI_TARGET_DEVICE=cuda CUDA_VISIBLE_DEVICES=0
uv pip install --index-strategy unsafe-first-match \
    --extra-index-url https://wheels.vllm.ai/770a0d5eab903ce8c34f7fd24334cb190dabae94/cu132 \
    --extra-index-url https://download.pytorch.org/whl/cu132 \
    'vllm==0.36.0' 'torch==2.14.0+cu132' 'torchvision==0.29.2+cu132' \
    'torchaudio==2.11.1+cu132' 'transformers==5.25.1' 'huggingface-hub==2.8.0' \
    'av==19.1.0' 'soundfile==0.14.0' -e ./omni
PYTHONPATH="$PWD/omni/tools" python -c 'import prepare_ci_telemetry as t; t.repair_cusparselt_wheel()'
uv pip check
dnn="$VIRTUAL_ENV/omni-cudnn-runtime"
uv pip install --target "$dnn" --no-deps --only-binary=:all: \
    --require-hashes -r omni/requirements/cudnn-runtime.txt
lib="$dnn/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$lib/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
python -c 'import torch; print(torch.cuda.get_device_name(0), torch.backends.cudnn.version())'
```

The last command should print `NVIDIA GB10 92501`.

## Download the checkpoints and inputs

Review the [Vidu S3 Community Model License](../../vllm_omni/diffusion/models/vidu_s3/LICENSE.model.txt)
and request access to [T5Gemma](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it)
before signing in. Download the shared components and the two Mini backbones
and refiners while online.

```bash
hf auth login
export VIDU_S3_ROOT="$PWD/Vidu-S3"
hf download GensPI/Vidu-S3 --revision 0031aea0f533417800f9f4e32f7bddf25110ae9f \
    --local-dir "$VIDU_S3_ROOT" --include 'model_index.json' --include 'lightvae/*' --include 'audio_vae/*' \
    --include 'editing-mini/model_index.json' --include 'editing-mini/backbone/quantized/*' \
    --include 'refiner/editing/quantized/*' --include 'avatar-mini/model_index.json' \
    --include 'avatar-mini/backbone/quantized/*' --include 'refiner/avatar/quantized/*'
hf download google/t5gemma-9b-9b-prefixlm-it --revision b72b180286acafe42287e8287684dd49e0a7b846 \
    --local-dir "$VIDU_S3_ROOT/local/text_encoder" \
    --include '*.json' --include '*.model' --include '*.safetensors'
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
    --local-dir "$VIDU_S3_ROOT/local/video_vae"
hf download facebook/wav2vec2-base-960h --revision 22aad52d435eb6dbaf354bdad9b0da84ce7d6156 \
    --local-dir "$VIDU_S3_ROOT/local/wav2vec" \
    --include '*.json' --include '*.safetensors' --include 'pytorch_model.bin' --include '*.txt'

git clone --filter=blob:none --no-checkout https://github.com/shengshu-ai/Vidu-S3.git examples
git -C examples sparse-checkout set assets
git -C examples switch --detach 8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85
export VIDU_S3_ASSETS="$PWD/examples/assets"
```

## Generate the clips

Save the following as `run_vidu_gb10.py` in the working directory. Each invocation
starts one engine. Repeating a command overwrites the corresponding output files.

```python
import argparse
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("editing", "avatar"))
    parser.add_argument("--runs", type=int, choices=(1, 4), default=1)
    args = parser.parse_args()
    assets = Path(os.environ["VIDU_S3_ASSETS"])
    if args.task == "editing":
        prompt = (assets / "editing_example_prompt.txt").read_text(encoding="utf-8")
        frames = 48
        inputs = {
            "video_path": str(assets / "editing_example_source.mp4"),
            "reference_image_paths": [
                str(assets / "editing_example_subject.webp"),
                str(assets / "editing_example_background.png"),
            ],
        }
    else:
        prompt = (assets / "avatar_example_prompt.json").read_text(encoding="utf-8")
        frames = 49
        inputs = {
            "image_path": str(assets / "avatar_example_image.png"),
            "audio_path": str(assets / "avatar_example_audio.wav"),
        }

    config = {
        "model_variant": f"{args.task}-mini",
        "text_encoder_device": "cuda:0",
        "conditioning_cache_size": 4,
    }
    elapsed = []
    start = perf_counter()
    engine = Omni(
        model=os.environ["VIDU_S3_ROOT"], model_config=config, task_type=args.task, enforce_eager=True
    )
    try:
        print(f"Startup {perf_counter() - start:.2f} s")
        for i in range(args.runs):
            params = OmniDiffusionSamplingParams()
            params.seed = 42
            params.num_frames = frames
            params.extra_args = {**inputs, "backbone_resolution": "512"}
            start = perf_counter()
            output = engine.generate(prompt, params, use_tqdm=False)
            elapsed.append(perf_counter() - start)
            path = Path(f"{args.task}-auto-{i}.mp4")
            path.write_bytes(output[0].images[0])
            del output
            print(f"{path} {elapsed[-1]:.2f} s")
    finally:
        engine.close()
    if len(elapsed) > 1:
        print(f"Warm median {median(elapsed[1:]):.2f} s")


if __name__ == "__main__":
    main()
```

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
python run_vidu_gb10.py editing
python run_vidu_gb10.py avatar
```

## Verify the output

Compare the stream properties with the table above. Both files should decode
to the end with no FFmpeg errors. Check the video stream's `nb_read_frames`
for the frame count and `avg_frame_rate` for `24/1`.

```bash
(
    set -e
    for clip in editing-auto-0.mp4 avatar-auto-0.mp4; do
        sha256sum "$clip"
        ffprobe -v error -count_frames -of json \
            -show_entries stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,sample_rate "$clip"
        ffmpeg -nostdin -v error -xerror -i "$clip" -map 0:v:0 -map '0:a?' -f null -
    done
)
```

## Reference timings

Use `--runs 4` to repeat an identical request four times in one process.
Startup measures engine construction. Each request measures wall time in
`Omni.generate()`, including MP4 encoding and excluding file writes and
verification. The first request can include compilation and autotuning.
The warm median covers requests 2–4 with conditioning reuse.

```bash
python run_vidu_gb10.py editing --runs 4
python run_vidu_gb10.py avatar --runs 4
```

| Task | Startup (s) | First (s) | Requests 2–4 (s) | Warm median (s) |
| --- | ---: | ---: | --- | ---: |
| Editing Mini Auto | 172.40 | 152.33 | 34.11, 34.07, 34.21 | 34.11 |
| Avatar Mini Auto | 173.72 | 185.65 | 169.24, 168.18, 170.09 | 169.24 |

The two tasks ran on separate GB10 hosts. Auto checks available device
memory on the first request. The Avatar pipeline logged
`Vidu S3 stage models stay resident on cuda:0: False` and loaded stages
one at a time. The Editing run did not record the decision.

All eight MP4s decoded successfully. Within each task, the four files had
identical SHA-256 hashes. These checks establish repeatability for the
tested requests. They do not assess visual quality or lip sync.
