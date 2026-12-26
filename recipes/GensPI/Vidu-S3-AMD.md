# Vidu S3 Mini on AMD Instinct

## Summary

[`GensPI/Vidu-S3`](https://huggingface.co/GensPI/Vidu-S3) provides Avatar for
audio-driven character video and Editing for reference-guided editing of a
source video. This recipe runs the Mini variants (`avatar-mini`,
`editing-mini`, dense INT8 backbone) offline through `Omni` on one AMD
Instinct MI325X (`gfx942`, 256 GiB). The T5Gemma text encoder stays on the
same GPU. MI300X shares the `gfx942` code path; the end-to-end runs below
were not repeated on it. The Pro
variants (MoE W4A8, TP4) were not validated on ROCm.

ROCm uses the same Triton kernels and PyTorch scaled dot-product attention as
CUDA. On `gfx942` the INT8 GEMM selects its own launch configuration
automatically; no ROCm-specific setting is required.

On MI325X, `model_config={"avatar_cuda_graph": True}` makes Avatar Mini about 5% faster with byte-identical output and about 15 GB more peak memory; `refiner_cuda_graph` gives no further gain.

## Environment

The runs used an image built from `docker/Dockerfile.rocm`, which rebuilds
vLLM 0.35.0 from source (see the
[ROCm installation guide](../../docs/getting_started/installation/gpu/rocm.inc.md)),
with this checkout of vLLM-Omni on `PYTHONPATH`. The image below is the AMD CI
build of that Dockerfile.

| Component | Version |
| --- | --- |
| Image | `rocm/vllm-omni:e1d3986225697e7761eca14790f59b647bb4f704` |
| vLLM | `0.35.0` |
| PyTorch | `2.13.0+rocm10.0.0` |
| Triton | `3.8.0` |
| Transformers | `5.22.0` |

Make `av` and `soundfile` available inside the container. Editing also
requires `ffmpeg` on `PATH`. See the
[ROCm installation guide](../../docs/getting_started/installation/gpu/rocm.inc.md)
for the container setup.

## Prepare a local snapshot

Download `model_index.json`, the shared files, and the Mini paths for your
task from the [Hugging Face repository](https://huggingface.co/GensPI/Vidu-S3).
The runs used revision `7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6`. Review the
[Vidu S3 Community Model License](../../vllm_omni/diffusion/models/vidu_s3/LICENSE.model.txt)
before downloading. The snapshot layout, the `local/` encoders, and the
`precision` check are the same as in the
[Ascend recipe](./Vidu-S3-Ascend.md#prepare-a-local-snapshot); replace `<size>`
with `mini`.

## Generate a video

Set `model` to the local snapshot directory and replace the media paths. The
Editing reference images follow their order in the prompt.

```python
from pathlib import Path

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


if __name__ == "__main__":
    task = "avatar"  # Use "editing" for reference-guided video editing.
    params = OmniDiffusionSamplingParams(seed=42)
    if task == "avatar":
        prompt = (
            "The news anchor speaks naturally to the camera with expressive lip-sync, "
            "subtle head nods, and a warm professional demeanor."
        )
        params.num_frames = 49
        params.extra_args = {"image_path": "portrait.png", "audio_path": "speech_48k.wav"}
    else:
        prompt = (
            "Turn the presenter's navy blazer into the bright orange alpine hiking shell jacket "
            "with snowy mountains softly visible behind her, keeping smooth natural motion."
        )
        params.num_frames = 13
        params.extra_args = {"video_path": "source_24fps.mp4", "reference_image_paths": ["reference.png"]}
    params.extra_args["backbone_resolution"] = "384"

    omni = Omni(
        model="/path/to/Vidu-S3",
        model_config={"model_variant": f"{task}-mini"},
        task_type=task,
        enforce_eager=True,
    )
    try:
        output = omni.generate(prompt, params, use_tqdm=False)
        Path(f"{task}.mp4").write_bytes(output[0].images[0])
    finally:
        omni.close()
```

## Verify the output

Run `ffprobe` on the resulting MP4. Use `editing.mp4` for an Editing run.

```bash
ffprobe -v error -count_frames \
  -show_entries stream=codec_type,codec_name,avg_frame_rate,nb_read_frames,sample_rate \
  -of json avatar.mp4
ffmpeg -v error -xerror -i avatar.mp4 -f null -
```

The GPU kernel tests compare the INT8 GEMM, attention, and rotary kernels with
reference implementations. They need the `dev` extra of this checkout:

```bash
pip install -e ".[dev]"
pytest -v tests/diffusion/models/vidu_s3/test_kernels.py
```

## Validated output

The runs used the public A/B benchmark assets of
[#11900](https://github.com/vllm-project/vllm-omni/pull/11900)
([release](https://github.com/yeahdongcn/vllm-omni/releases/tag/vidu-s3-perf-evidence):
`portrait.png`, `speech_48k.wav`, `source_24fps.mp4`, `reference.png`), the
`384` backbone preset, and seed `42`. Each run produced a decodable H.264 MP4
at 24 fps.

| Task | Frames | Output size | Audio | Output inspection |
| --- | --- | --- | --- | --- |
| Avatar | 49 | 768 × 768 | 48 kHz AAC, same duration as the video | The mouth opens and closes with the speech, and the portrait keeps its appearance. |
| Editing | 13 | 768 × 768 | Video only | The navy blazer becomes an orange shell jacket, snowy mountains appear behind the presenter, and the motion follows the source. |

## Performance on MI325X

The `gfx942` INT8 GEMM launch was measured at the `512` preset with the same
assets and seed, with one warm-up request and three timed requests in one
process (median and range). The baseline is the same checkout with only the
`gfx942` launch selection disabled. The MP4s of both sides are byte-identical.

| Task | Frames | Default launch | `gfx942` launch |
| --- | --- | --- | --- |
| Editing | 13 | 1.68 s (1.67 to 1.78) | 1.60 s (1.60 to 1.61), -4.8% |
| Avatar | 49 | 4.84 s (4.83 to 4.86) | 4.79 s (4.78 to 4.91), -1.0% |

The Avatar ranges overlap, so its gain is within run-to-run noise.

The timed requests repeat the same inputs, so they reuse the cached
conditioning of the warm-up request; a request with new media also pays for
encoding it.

These runs cover short offline generation with the Mini variants. Longer
clips, the Pro variants, and real-time interaction require separate
validation.
