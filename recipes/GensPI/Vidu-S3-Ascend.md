# Vidu S3 on Ascend 910B4 and 910C

## Summary

[`GensPI/Vidu-S3`](https://modelscope.cn/models/GensPI/Vidu-S3) provides
Avatar for audio-driven character video and Editing for reference-guided
editing of a source video. Both tasks run offline with Mini and Pro on
910B4 and [910C (A3)](#offline-inference-on-910c).
The following 910B4 profiles use four Ascend 910B4 devices
with 32 GiB each and run one offline request at a time through `Omni`.

| Variants | Backbone | Parallelism | T5Gemma text encoder |
| --- | --- | --- | --- |
| `avatar-mini`, `editing-mini` | Dense INT8 | `ulysses_degree=4` | CPU |
| `avatar-pro`, `editing-pro` | MoE W4A8 | `tensor_parallel_size=4` | Sharded across the four TP ranks |

## Environment

Follow the [NPU installation guide](../../docs/getting_started/installation/npu.md)
to expose four 910B4 devices to the Ascend A2 ARM64 container. The smoke tests
used the vLLM-Omni 0.34.0 image with vLLM 0.34.0, CANN 9.3, and this checkout
of vLLM-Omni. Make `av` and `soundfile` available inside the container. Editing
also requires `ffmpeg` on `PATH`.

## Prepare a local snapshot

Use the quantized weights from the [ModelScope repository](https://modelscope.cn/models/GensPI/Vidu-S3).
The Mini smoke tests used revision `595ba31bc58e21a986de7093737e90f0488a8b99`.
Review the [Vidu S3 Community Model License](../../vllm_omni/diffusion/models/vidu_s3/LICENSE.model.txt)
before downloading.

Assemble the snapshot with the shared files and the paths for your task.

| Scope | Required paths |
| --- | --- |
| Both tasks | `model_index.json`, `lightvae/decoder.safetensors`, `local/video_vae/Wan2.2_VAE.pth`, `local/text_encoder/` |
| Avatar | `avatar-<size>/backbone/quantized/`, `refiner/avatar/quantized/`, `audio_vae/`, `local/wav2vec/` |
| Editing | `editing-<size>/backbone/quantized/`, `refiner/editing/quantized/` |

Replace `<size>` with `mini` or `pro` and include all shards for the selected
backbone. Each Pro export contains the weights for all four TP ranks.

For an offline run, use the Wan2.2 VAE from
[`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B),
the text encoder from [`google/t5gemma-9b-9b-prefixlm-it`](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it),
and, for Avatar, [`facebook/wav2vec2-base-960h`](https://huggingface.co/facebook/wav2vec2-base-960h).
Place them under the `local/` paths in the table. Before downloading T5Gemma,
accept the Gemma terms on its model page and authenticate with `hf auth login`.

Check `config.json` and `export_manifest.json` for both the backbone and
refiner. If either local file declares `gemm_backend` and omits `precision`,
copy that value into `precision`. The expected values are `int8` for Mini
backbones and both refiners, and `w4a8` for Pro backbones.

## Generate a video

Set `model` to the local snapshot directory. Choose the task and size and
replace the media paths in the example. For a 25-frame smoke test, supply
driving audio of at least one second for Avatar or a source with at least 25
frames at 24 fps for Editing. The Editing reference images follow their order
in the prompt.

```python
from pathlib import Path

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


if __name__ == "__main__":
    task = "editing"  # Use "avatar" for audio-driven video.
    size = "pro"  # Use "mini" for the INT8 backbone.
    if task == "avatar":
        prompt = "The person looks toward the camera and speaks naturally with small head movements."
        media = {"image_path": "portrait.png", "audio_path": "speech.wav"}
    else:
        prompt = (
            "# Multimodal Input Description\n"
            "<Video1>: Source performance and camera movement.\n"
            "<Image1>: Appearance reference for <Subject1>, a stylized 3D woman "
            "with a chin-length black bob, dark eyes, and a black crew-neck shirt.\n"
            "<Image2>: Background reference for <Scene1>, a sunny sandy beach "
            "with turquoise water, white foam, and a clear blue sky.\n\n"
            "# Shot Overview\n"
            "Replace the main person in <Video1> with <Subject1> from <Image1>. "
            "Replace the garden background across the shot with <Scene1> from <Image2>. "
            "Keep the source person's movement, pose, timing, position, and framing. "
            "Match the beach lighting to the character and blend the edges naturally."
        )
        media = {
            "video_path": "source.mp4",
            "reference_image_paths": ["subject.png", "background.png"],
        }

    model_config = {"model_variant": f"{task}-{size}"}
    if size == "mini":
        model_config["text_encoder_device"] = "cpu"
        parallelism = {"ulysses_degree": 4}
    else:
        parallelism = {"tensor_parallel_size": 4}

    omni = Omni(
        model="/path/to/Vidu-S3",
        model_config=model_config,
        task_type=task,
        enforce_eager=True,
        init_timeout=1800,
        **parallelism,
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
ffmpeg -v error -xerror -i editing.mp4 -f null -
```

## Validated output on 910B4

The Mini and Pro smoke tests used real quantized checkpoints, the `384`
backbone preset, and seed `42`. Each run produced a decodable MP4 with 25
H.264 frames at 24 fps, or about 1.04 seconds of video.

| Task | Output size | Audio | Pro output inspection |
| --- | --- | --- | --- |
| Avatar | 576 × 1024 | 48 kHz AAC | The portrait keeps its appearance and background while the mouth moves and the head shifts slightly. |
| Editing | 640 × 928 | Video only | The reference character and beach appear in the sampled frames. The hands-in-pockets pose, framing, and closing eye movement follow the source. |

These runs cover short offline generation. Longer clips and real-time
interaction require separate validation.

## Offline inference on 910C

On the tested A3 host, each physical card exposes two 64 GiB logical NPUs.
`torch_npu.npu.get_device_name(0)` reported `Ascend910_9382`.
The tests used the `v0.35.0rc1-a3` vLLM-Omni image, PyTorch 2.13.0 and
TorchNPU 2.13.0.post1, with one request at a time per engine.
Keep the image's CANN Python paths when running from a source checkout.

In the [generation example](#generate-a-video), choose the task and size,
then expose the corresponding logical NPUs. For Mini, set `ulysses_degree`
to the number of logical NPUs exposed and keep `text_encoder_device="cpu"`.
Pro uses four logical NPUs across two physical cards.

| Task | Size | Tested logical NPUs | Parallelism |
| --- | --- | --- | --- |
| `avatar` | `mini` | 1, 2 or 4 | Ulysses |
| `editing` | `mini` | 1 or 4 | Ulysses |
| `avatar` or `editing` | `pro` | 4 | `tensor_parallel_size=4` |

The tests used no `ascend_g16` cache. Set `OMP_NUM_THREADS=4` and
`VLLM_WORKER_MULTIPROC_METHOD=spawn`. For long requests set
`VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=3600` before starting the engine.
The 241-frame Avatar Pro run exceeded the default 600-second timeout.

### Offline Editing on 910C

Set `task = "editing"` and use the example prompt, seed 42, 25 frames and
the `384` preset. Use the [official Editing assets](https://github.com/shengshu-ai/Vidu-S3/tree/c03189aacaf4aed85d3cb26ef35ddae150c3086f/assets)
in the order referenced by the prompt.

```python
media = {
    "video_path": "editing_example_source.mp4",
    "reference_image_paths": ["editing_example_subject.webp", "editing_example_background.png"],
}
```

Editing uses the existing INT8 Mini and W4A8 Pro paths. In all three
configurations above, the [output checks](#verify-the-output) confirmed
25 H.264 frames at 24 fps with no audio track. For this 782 × 1174 source,
the pipeline rounds each scaled dimension down to a multiple of 16 and
the refiner doubles the resulting 304 × 464 canvas to 608 × 928.
Inspect the frames for the reference character and beach background.

### Offline Avatar on 910C

Set `task = "avatar"`. Only offline Avatar Mini on `Ascend910_9382` uses
the 910B4 acceleration path on A3. Pro retains the existing W4A8 path.
Other A3 device names retain their previous behavior.
On this A3 host, oneDNN dilated CPU convolutions in the DAC audio encoder
could produce non-finite values even on silence. CPU DAC encoding uses
native PyTorch convolutions on this SKU and restores the process-wide
backend setting when encoding finishes.

With the [official example assets](https://github.com/shengshu-ai/Vidu-S3/tree/main/assets)
(`avatar_example_image.png` and `avatar_example_audio.wav`), the plain prompt
above and seed 42, the following runs produced H.264 video at 24 fps
with 48 kHz AAC audio. The accelerated kernels can change the output.

| Variant | Logical devices | Preset | Frames | Output size |
| --- | --- | --- | --- | --- |
| Mini | 1 | `384` | 25 | 576 × 1024 |
| Mini | 1, 2 or 4 | `512` | 241 | 768 × 1376 |
| Pro | 4 | `384` | 25 | 576 × 1024 |
| Pro | 4 | `512` | 241 | 768 × 1376 |

Check the full video for black frames in addition to verifying the frame
count. For the example portrait, the following command should print no
`black_start` intervals.

```bash
ffmpeg -hide_banner -xerror -i avatar.mp4 -vf blackdetect=d=0.04:pix_th=0.02 -an -f null -
```

### Compare Mini with and without acceleration

Use the generation example above as `avatar.py`. Keep the same checkpoint,
device placement, prompt and media for both runs. To measure Mini without
acceleration while keeping the DAC fix, add the following test-only code at
module scope before the main guard so spawned workers also see it.

```python
import os
import time

if os.environ.get("MINI_CONTROL") == "1":
    from vllm_omni.platforms.npu.models import vidu_s3

    vidu_s3.supports_avatar_acceleration = lambda device, *, variant: False
```

Replace the contents of the `try` block with the following loop. Use
`25` and `"384"` for the shorter case. Keep the `finally` block.

```python
for i in range(4):
    params = OmniDiffusionSamplingParams(num_frames=241, seed=42)
    params.extra_args = {"backbone_resolution": "512", **media}
    start = time.perf_counter()
    output = omni.generate(prompt, params, use_tqdm=False)
    print(i, time.perf_counter() - start)
    Path(f"avatar-{os.environ['MINI_CONTROL']}-{i}.mp4").write_bytes(output[0].images[0])
```

```bash
MINI_CONTROL=1 python avatar.py
MINI_CONTROL=0 python avatar.py
ffmpeg -i avatar-1-1.mp4 -i avatar-0-1.mp4 -lavfi ssim -an -f null -
```

Check all clips for black frames before comparing latency. Discard request
zero and average requests one through three. Repeated inputs exercise
Mini's conditioning cache. These times exclude engine startup and file I/O.

## Avatar acceleration on 910B4

Avatar selects the accelerated path on 910B4. It uses BF16 activations with
the checkpoint's groupwise INT8 weights, runs AdaLN precomputation on the
device, and overlaps MP4 encoding with generation.
The optional Pro packed layout also uses BF16 activations with the original
4-bit weights and G16 scales. Outputs can differ from the original W8A8 and
W4A8 paths.

For Mini, set `task = "avatar"`, `size = "mini"`, and change the example
to `model_config["text_encoder_device"] = "npu:1"` and `parallelism = {}`.
Expose two 910B4 devices. One runs video generation and the other runs
T5Gemma and DAC audio conditioning.

When DAC and Wav2Vec2 share an NPU, the pipeline loads Wav2Vec2 first.
If DAC runs out of NPU memory while loading or encoding, it retries once
on CPU and stays there for subsequent requests. Wav2Vec2 stays on its
configured device and its errors propagate.

For Pro, expose four 910B4 devices and keep TP4. To enable the native G16
backbone, prepare its cache once from the local, indexed Avatar Pro
checkpoint. Run from the repository root with Python and NumPy.

```bash
python tools/vidu_s3/prepack.py \
  /path/to/Vidu-S3/avatar-pro/backbone/quantized
```

The tool creates an `ascend_g16/` directory next to the backbone's safetensors
index. Pro discovers that cache at load time. Without a cache, the backbone
uses the original W4A8 projection path. The cache needs approximately 67 GB
for the released weights and can be reused across process starts. Rebuild the
cache for a different checkpoint. Set `--workers` to change the default of
16 CPU threads.

To reproduce the long Avatar benchmark with the
[official example assets](https://github.com/shengshu-ai/Vidu-S3/tree/main/assets),
use `avatar_example_image.png`, `avatar_example_audio.wav`, and
`json.loads(Path("avatar_example_prompt.json").read_text())` as the image,
audio, and prompt. Set `num_frames=241`, `seed=42`, and
`backbone_resolution="512"`. Time `omni.generate` after engine startup and
validate the completed MP4 with both commands above. The resulting
768 × 1376 video has 241 frames at 24 fps and 48 kHz AAC.

## Streaming on Ascend 950DT (A5)

For Avatar and Editing over WebSocket, see the
[Ascend 950DT streaming recipe](./Vidu-S3-NPU-950DT.md).
