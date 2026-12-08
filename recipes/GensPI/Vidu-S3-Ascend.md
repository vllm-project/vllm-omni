# Vidu S3 Mini on Ascend 910B4

## Summary

[`GensPI/Vidu-S3`](https://modelscope.cn/models/GensPI/Vidu-S3) provides
`avatar-mini` and `editing-mini` with INT8 backbones and refiners. Both run
offline through `Omni`, one request at a time. The validated profile uses four
Ascend 910B4 devices with 32 GiB each, Ulysses degree 4, and the T5Gemma text
encoder on CPU.

## Environment

Follow the [NPU installation guide](../../docs/getting_started/installation/npu.md)
to expose four 910B4 devices to the Ascend A2 ARM64 container. The smoke tests
used the vLLM-Omni 0.34.0 image with vLLM 0.34.0, CANN 9.3, and this checkout
of vLLM-Omni. Make `av` and `soundfile` available inside the container. Editing
also requires `ffmpeg` on `PATH`.

## Prepare a local snapshot

Use the INT8 Mini weights from the [ModelScope repository](https://modelscope.cn/models/GensPI/Vidu-S3).
The smoke tests used revision `595ba31bc58e21a986de7093737e90f0488a8b99`.
Review the [Vidu S3 Community Model License](../../vllm_omni/diffusion/models/vidu_s3/LICENSE.model.txt)
before downloading.

Assemble the snapshot with the shared files and the paths for your task.

| Scope | Required paths |
| --- | --- |
| Both tasks | `model_index.json`, `lightvae/decoder.safetensors`, `local/video_vae/Wan2.2_VAE.pth`, `local/text_encoder/` |
| Avatar | `avatar-mini/backbone/quantized/`, `refiner/avatar/quantized/`, `audio_vae/`, `local/wav2vec/` |
| Editing | `editing-mini/backbone/quantized/`, `refiner/editing/quantized/` |

For an offline run, use the Wan2.2 VAE from
[`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B),
the text encoder from [`google/t5gemma-9b-9b-prefixlm-it`](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it),
and, for Avatar, [`facebook/wav2vec2-base-960h`](https://huggingface.co/facebook/wav2vec2-base-960h).
Place them under the `local/` paths in the table. Before downloading T5Gemma,
accept the Gemma terms on its model page and authenticate with `hf auth login`.

For each Mini backbone or refiner export, check `config.json` and
`export_manifest.json`. In a local export file with `"gemm_backend": "int8"`
and no `precision` field, add `"precision": "int8"` to that file before loading
the snapshot.

## Generate a video

Set `model` to the local snapshot directory. Choose a task and replace its
media paths in the example. For a 25-frame smoke test, supply driving audio
of at least one second for Avatar or a source with at least 25 frames at 24
fps for Editing. The Editing reference images follow their order in the prompt.

```python
from pathlib import Path

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


if __name__ == "__main__":
    task = "editing"  # Use "avatar" for audio-driven video.
    if task == "avatar":
        prompt = "The presenter looks toward the camera and speaks naturally."
        media = {"image_path": "portrait.png", "audio_path": "speech.wav"}
    else:
        prompt = "In <Video1>, replace the subject with <Image1> and the background with <Image2>."
        media = {
            "video_path": "source.mp4",
            "reference_image_paths": ["subject.png", "background.png"],
        }

    omni = Omni(
        model="/path/to/Vidu-S3",
        model_config={"model_variant": f"{task}-mini", "text_encoder_device": "cpu"},
        ulysses_degree=4,
        task_type=task,
        enforce_eager=True,
    )
    try:
        params = OmniDiffusionSamplingParams(num_frames=25, seed=42)
        params.extra_args = {"backbone_resolution": "384", **media}
        output = omni.generate(prompt, params, use_tqdm=False)
        Path(f"{task}.mp4").write_bytes(output[0].images[0])
    finally:
        omni.close()
```

## Verify the output

Run `ffprobe` on the resulting MP4. Use `avatar.mp4` for an Avatar run.

```bash
ffprobe -v error -count_frames \
  -show_entries stream=codec_type,codec_name,avg_frame_rate,nb_read_frames,sample_rate \
  -of json editing.mp4
```

The smoke tests generated 25 H.264 frames at 24 fps for each task. The Avatar
output also contains a 48 kHz AAC audio track. Editing exports video only.

## Pro follow-up validation

A separate Pro implementation (`70cad1af221e`) ran `avatar-pro` and
`editing-pro` with real W4A8 checkpoints on four Ascend 910B4 devices using
`tensor_parallel_size=4`. It sharded T5Gemma across the four ranks and used
the `384` backbone preset and seed `42`.

| Variant | Decodable output | Sampled frames |
| --- | --- | --- |
| `avatar-pro` | 576 × 1024 H.264 and 48 kHz AAC | The portrait retains its appearance and background, with visible speech motion, blinking, and slight head movement. |
| `editing-pro` | 640 × 928 H.264 | The reference character and beach replace the original subject and garden while retaining the hands-in-pockets pose, framing, and eye closure near the end. |

Both clips contain 25 frames at 24 fps, about 1.04 seconds. These results
cover short offline generation on the Pro implementation. This revision's
Ascend deployment supports the Mini variants described above.
