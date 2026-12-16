# Vidu S3 Mini on NVIDIA RTX PRO 6000 Blackwell

This recipe runs `avatar-mini` and `editing-mini` offline through
`Omni.generate()` on one **NVIDIA RTX PRO 6000 Blackwell Server Edition
(96 GB, SM 12.0)**. It uses the released INT8 Mini weights and keeps the
T5Gemma text encoder on the same GPU.

## Environment

| Component | Tested version |
| --- | --- |
| vLLM-Omni | `6435c04434bc572723ea336556a4293ad2d63bec` |
| NVIDIA driver | `595.71.05` |
| Python | 3.12 |
| vLLM | `0.35.0` at `4cc0dd4cb95e7cbe783e2532778520cfda95b914`, CUDA 13.2 wheel |
| PyTorch | `2.14.0+cu132` |
| Transformers / Triton | `5.22.2` / `3.8.0` |
| PyAV / SoundFile | `19.0.2` / `0.14.0` |
| FFmpeg / FFprobe | `4.4.2` |

Start in a clean vLLM-Omni checkout on Linux x86-64 with Python 3.12, a
CUDA 13.2-compatible driver, and `ffmpeg` and `ffprobe` on `PATH`. Select the
Omni revision used for the measurements before installing the CUDA wheel. The
measured checkout was this `main` commit plus this recipe's documentation.

```bash
OMNI_COMMIT=6435c04434bc572723ea336556a4293ad2d63bec
git fetch --no-tags https://github.com/vllm-project/vllm-omni.git "$OMNI_COMMIT"
git switch --detach "$OMNI_COMMIT"
export CHECKOUT="$PWD"
export PYTHONPATH="$CHECKOUT"
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cu132 \
  --index-strategy unsafe-first-match \
  'vllm @ https://wheels.vllm.ai/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm-0.35.0-cp38-abi3-manylinux_2_28_x86_64.whl' \
  'torch==2.14.0+cu132' 'torchvision==0.29.2+cu132' 'torchaudio==2.11.1+cu132' \
  'transformers==5.22.2' 'av==19.0.2' 'soundfile==0.14.0' -e .
python -m pip check
```

Verify that `python -c 'import vllm_omni; print(vllm_omni.__file__)'` points
to the selected checkout.

## Prepare weights and sample inputs

Set `VIDU_S3_ROOT` to a local [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3)
snapshot. Review the [Vidu S3 Community Model License](../../vllm_omni/diffusion/models/vidu_s3/LICENSE.model.txt)
and obtain access to T5Gemma. Follow the [local snapshot layout](./Vidu-S3-RTX-5090.md#prepare-the-checkpoint).
For Mini, download the quantized backbone and task-specific refiner for each
task, along with `model_index.json`, `lightvae/`, and `audio_vae/` for Avatar.

| Files | Repository and tested revision |
| --- | --- |
| Mini weights and shared components | `GensPI/Vidu-S3@0031aea0f533417800f9f4e32f7bddf25110ae9f` |
| `local/text_encoder/` | `google/t5gemma-9b-9b-prefixlm-it@b72b180286acafe42287e8287684dd49e0a7b846` |
| `local/video_vae/Wan2.2_VAE.pth` | `Wan-AI/Wan2.2-TI2V-5B@921dbaf3f1674a56f47e83fb80a34bac8a8f203e` |
| `local/wav2vec/` | `facebook/wav2vec2-base-960h@22aad52d435eb6dbaf354bdad9b0da84ce7d6156` |

Set `VIDU_S3_ASSETS` to the unmodified
[official example assets](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets).
The Editing source is a 30-second 30 fps MP4. The pipeline reads it at
24 fps, yielding 720 frames when processing the whole clip.

## Run the official examples

Each invocation runs the primary request (A) once, with seed 42. For Editing,
`num_frames=1` selects the entire source clip. Save the script as
`run_vidu_mini.py`. Select one GPU with
`CUDA_VISIBLE_DEVICES` and keep `text_encoder_device="cuda:0"` so T5Gemma
runs on that GPU.

```python
import argparse
import os
from pathlib import Path

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("avatar", "editing"))
    args = parser.parse_args()
    assets = Path(os.environ["VIDU_S3_ASSETS"]).resolve()
    params = OmniDiffusionSamplingParams()
    params.seed = 42

    if args.task == "avatar":
        prompt = (assets / "avatar_example_prompt.json").read_text(encoding="utf-8")
        params.num_frames = 241
        params.extra_args = {
            "image_path": str(assets / "avatar_example_image.png"),
            "audio_path": str(assets / "avatar_example_audio.wav"),
        }
    else:
        prompt = (assets / "editing_example_prompt.txt").read_text(encoding="utf-8")
        params.num_frames = 1
        params.extra_args = {
            "video_path": str(assets / "editing_example_source.mp4"),
            "reference_image_paths": [
                str(assets / "editing_example_subject.webp"),
                str(assets / "editing_example_background.png"),
            ],
        }
    params.extra_args["backbone_resolution"] = "512"

    omni = Omni(
        model=os.environ["VIDU_S3_ROOT"],
        model_config={
            "model_variant": f"{args.task}-mini",
            "text_encoder_device": "cuda:0",
        },
        task_type=args.task,
        enforce_eager=True,
    )
    try:
        output = omni.generate(prompt, params, use_tqdm=False)
        Path(f"{args.task}.mp4").write_bytes(output[0].images[0])
    finally:
        omni.close()


if __name__ == "__main__":
    main()
```

```bash
export VIDU_S3_ROOT=/path/to/Vidu-S3
export VIDU_S3_ASSETS=/path/to/Vidu-S3-official-assets
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python run_vidu_mini.py avatar
python run_vidu_mini.py editing

for video in avatar.mp4 editing.mp4; do
  ffprobe -v error -count_frames -show_entries \
    stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,sample_rate \
    -of json "$video"
  ffmpeg -nostdin -v error -xerror -i "$video" -map 0:v:0 -map '0:a?' -f null -
done
```

## Primary request results

Both primary requests (A) completed on one RTX PRO 6000 Blackwell Server
Edition. FFmpeg decoded each MP4 in full. Both video streams were H.264 at
24 fps.

| Task | Frames | Video duration | Resolution | Audio |
| --- | ---: | ---: | --- | --- |
| Avatar Mini | 241 | 10.04 s | 768 × 1376 | 48 kHz AAC |
| Editing Mini | 720 | 30.00 s | 832 × 1248 | Video only |
