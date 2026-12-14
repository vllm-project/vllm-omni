# Vidu S3 on Ascend

## Summary

[`GensPI/Vidu-S3`](https://modelscope.cn/models/GensPI/Vidu-S3) provides
Avatar for audio-driven character video and Editing for reference-guided
editing of a source video. The offline profiles below use four Ascend 910B4 devices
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

## Validated 910B4 offline output

The Mini and Pro smoke tests used real quantized checkpoints, the `384`
backbone preset, and seed `42`. Each run produced a decodable MP4 with 25
H.264 frames at 24 fps, or about 1.04 seconds of video.

| Task | Output size | Audio | Pro output inspection |
| --- | --- | --- | --- |
| Avatar | 576 × 1024 | 48 kHz AAC | The portrait keeps its appearance and background while the mouth moves and the head shifts slightly. |
| Editing | 640 × 928 | Video only | The reference character and beach appear in the sampled frames. The hands-in-pockets pose, framing, and closing eye movement follow the source. |

These runs cover short offline generation. Longer clips and real-time
interaction require separate validation.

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

Mini uses one 950DT. Pro uses four 950DT devices with tensor parallelism.
Both Avatar and Editing use the released quantized weights. The A5 path uses
`npu_quant_matmul` for INT8 dot products with INT32 accumulation. Mini and
the shared refiners apply the checkpoint scales in A5-specific K-group tiles.
The Pro backbone unpacks its W4A8 weights before the dense and routed expert
projections.

To load a BF16 backbone, set `stages[0].model_config.backbone_precision` to
`bf16` in a copy of the deployment YAML. Offline callers can pass the same
field in `Omni(model_config=...)`. This selects `<variant>/backbone/bf16/`.
The refiner defaults to the released INT8 checkpoint. Set
`model_config.refiner_precision` to `bf16` only with a complete BF16 export
in `refiner/<task>/bf16/`.

### Start the server

Run one of the following commands from the repository root. Replace
`/path/to/Vidu-S3` with your checkpoint directory and put the
[official sample inputs](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets)
in `/media`. Both servers use the alias `vidu-s3` on port 8000.

For Avatar Mini on one device, run

```bash
ASCEND_RT_VISIBLE_DEVICES=0 vllm serve /path/to/Vidu-S3 --omni \
  --served-model-name vidu-s3 --host 127.0.0.1 \
  --deploy-config vllm_omni/deploy/vidu_s3_mini_realtime.yaml \
  --allowed-local-media-path /media
```

For Avatar Pro on four devices, run

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 vllm serve /path/to/Vidu-S3 --omni \
  --served-model-name vidu-s3 --host 127.0.0.1 \
  --deploy-config vllm_omni/deploy/vidu_s3_pro_realtime.yaml \
  --allowed-local-media-path /media
```

For Editing, copy the corresponding deployment YAML and change
`stages[0].model_config.model_variant` to `editing-mini` or `editing-pro`.
Start the server with that copy as `--deploy-config` and keep the same
`--served-model-name vidu-s3`. Editing requires FFmpeg on `PATH`.

### Send a WebSocket request

In a second terminal on the same host, run the client from the repository
root. Use the same request for Mini and Pro of the selected task.

For Avatar, run

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --model vidu-s3 --no-helios-distilled-preset \
  --fps 24 --num-frames 37 --width 768 --height 1376 --seed 42 \
  --prompt 'The person looks toward the camera and speaks naturally with small head movements.' \
  --extra-params '{"image_path":"/media/avatar_example_image.png",
                   "audio_path":"/media/avatar_example_audio.wav","backbone_resolution":"512"}' \
  --output avatar.mp4
```

For Editing, run

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --model vidu-s3 --no-helios-distilled-preset \
  --fps 24 --num-frames 37 --width 832 --height 1248 --seed 42 \
  --prompt "$(cat /media/editing_example_prompt.txt)" \
  --extra-params '{"video_path":"/media/editing_example_source.mp4",
                   "reference_image_paths":["/media/editing_example_subject.webp",
                                            "/media/editing_example_background.png"],
                   "backbone_resolution":"512"}' \
  --output editing.mp4
```

### Validated 950DT streaming output

In the original 950DT validation at `3a7b8f1`, with CANN 9.3.0,
PyTorch 2.10.0 and TorchNPU 2.10.0.post7, all four variants completed a
37-frame WebSocket request with seed 42 and backbone
preset 512. Full decoding produced 768 × 1376 H.264 video with 48 kHz AAC
for Avatar and 832 × 1248 H.264 video for Editing, both at 24 fps.
