# Vidu S3 on Ascend 910B4

## Summary

[`GensPI/Vidu-S3`](https://modelscope.cn/models/GensPI/Vidu-S3) provides
Avatar for audio-driven character video and Editing for reference-guided
editing of a source video. The profiles below use four Ascend 910B4 devices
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

## Validated output

The Mini and Pro smoke tests used real quantized checkpoints, the `384`
backbone preset, and seed `42`. Each run produced a decodable MP4 with 25
H.264 frames at 24 fps, or about 1.04 seconds of video.

| Task | Output size | Audio | Pro output inspection |
| --- | --- | --- | --- |
| Avatar | 576 × 1024 | 48 kHz AAC | The portrait keeps its appearance and background while the mouth moves and the head shifts slightly. |
| Editing | 640 × 928 | Video only | The reference character and beach appear in the sampled frames. The hands-in-pockets pose, framing, and closing eye movement follow the source. |

These runs cover short offline generation. Longer clips and real-time
interaction require separate validation.

## Avatar Mini VAE on Ascend A2

For Vidu S3 Avatar Mini, set `model_config.enable_vae_fast_path` to
`true` to opt in on Ascend. The development measurements used Ascend A2.
The encoder and decoder can be configured independently.

```yaml
model_config:
  model_variant: avatar-mini
  enable_vae_fast_path: true
vae_encode_fast_path: channels_last
vae_fast_path: channels_last
```

At the `channels_last` level, the encoder can use Conv2D for an uncached
single frame. The decoder can pass symmetric spatial padding to Conv3D.
Both keep channels-first storage on NPU. Rounding can differ from the
reference. The default `lossless` level skips both substitutions.
Use `off` to retain the reference forward for either component.

## Ascend 910B acceleration

On Ascend 910B devices, groupwise INT8 projections use BF16 activations with
the checkpoint's INT8 weights (`npu_weight_quant_batchmatmul`). Across Ascend
devices, AdaLN precomputation runs on the NPU and offline MP4 encoding overlaps
with generation.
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

## Eight-NPU Avatar Mini streaming (experimental)

Run a single 721-frame Avatar Mini INT8 session over `/v1/realtime/video` by
enabling `model_config.stage_parallel` on top of the shared
[`vidu_s3_mini_realtime.yaml`](../../vllm_omni/deploy/vidu_s3_mini_realtime.yaml)
deployment configuration. Ranks 0–3 run the Refiner and LightVAE while
ranks 4–7 run the Backbone for the next window; rank 0 encodes the portrait
once, shares the low-resolution latent across all ranks, and sends the
high-resolution reference only to the Refiner group. The Backbone leader
applies the Refiner's FP32 latent upscaler before handing each window to the
Refiner. Stage assignment preserves the platform settings for projections and
attention.

This profile runs with `step_execution: false`, so playback feedback
(`output_ack`) and mid-stream `session.interaction` prompt updates are not
supported; submit the full prompt timeline in `session.start` and send
`session.stop` to cancel an active session.

### Preparation

Follow the [NPU installation guide](../../docs/getting_started/installation/npu.md)
to expose all eight Ascend NPUs (`0`–`7`) to the Ascend container with `av`,
`soundfile`, `websockets`, and `ffmpeg`/`ffprobe` available. Review the
[Vidu S3 Community Model License](../../vllm_omni/diffusion/models/vidu_s3/LICENSE.model.txt),
accept the Gemma terms for `google/t5gemma-9b-9b-prefixlm-it`, and authenticate
with `hf auth login`, then download the Avatar Mini INT8 snapshot and official
sample inputs into local directories:

```bash
export VIDU_MODEL="$PWD/vidu-s3"
export VIDU_ASSETS="$PWD/vidu-s3-assets"
mkdir -p "$VIDU_MODEL" "$VIDU_ASSETS"

hf download GensPI/Vidu-S3 --local-dir "$VIDU_MODEL" \
  --include 'model_index.json' 'lightvae/*' 'avatar-mini/backbone/quantized/*' \
  'refiner/avatar/quantized/*' 'audio_vae/*'
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$VIDU_MODEL/local/video_vae"
hf download google/t5gemma-9b-9b-prefixlm-it --local-dir "$VIDU_MODEL/local/text_encoder"
hf download facebook/wav2vec2-base-960h --local-dir "$VIDU_MODEL/local/wav2vec"

for f in avatar_example_image.png avatar_example_audio.wav avatar_example_prompt.json; do
  curl -fsSL "https://raw.githubusercontent.com/shengshu-ai/Vidu-S3/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets/$f" \
    -o "$VIDU_ASSETS/$f"
done
```

### Start the server

Expose eight Ascend NPUs and opt into eight-device stage-parallel streaming via
`--stage-overrides` and `--default-sampling-params` while keeping
`vllm_omni/deploy/vidu_s3_mini_realtime.yaml`'s single-device step-mode default
unchanged:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 vllm serve "$VIDU_MODEL" --omni \
  --served-model-name vidu-s3-mini --host 127.0.0.1 --port 8000 \
  --deploy-config vllm_omni/deploy/vidu_s3_mini_realtime.yaml \
  --default-sampling-params '{"0": {"streaming_max_output_bytes": 268435456}}' \
  --stage-overrides '{"0": {"devices": "0,1,2,3,4,5,6,7", "ulysses_degree": 8, "engine_backend": "default", "step_execution": false, "model_config": {"stage_parallel": true, "text_encoder_device": "npu:0", "dac_device": "npu:0", "keep_models_resident": true}}}' \
  --allowed-local-media-path "$VIDU_ASSETS"
```

Set `model_config.dac_device` to `"cpu"` to reserve accelerator memory or omit
the key to use the platform default; an accelerator memory failure retries DAC
encoding on CPU. The `--default-sampling-params` override reserves 256 MiB for
unread decoded chunks buffered inside the diffusion engine stream before
handoff to the WebSocket encoder loop (admission checks two in-flight windows,
about 76 MiB at preset `512`).

### Send and verify a WebSocket stream

In a second terminal with `VIDU_ASSETS` exported, stream the 721-frame Avatar
session and inspect the saved MP4:

```bash
python3 examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --host 127.0.0.1 --port 8000 --model vidu-s3-mini \
  --prompt "$(cat "$VIDU_ASSETS/avatar_example_prompt.json")" \
  --num-frames 721 --fps 24 --seed 42 \
  --extra-params "{\"image_path\":\"$VIDU_ASSETS/avatar_example_image.png\",\"audio_path\":\"$VIDU_ASSETS/avatar_example_audio.wav\",\"backbone_resolution\":\"384\",\"video_codec_options\":{\"preset\":\"ultrafast\",\"tune\":\"zerolatency\",\"threads\":\"4\"}}" \
  --output avatar.mp4
ffprobe -v error -count_frames -show_streams avatar.mp4
```

For the official portrait, preset `384` outputs 576 × 1024 and preset `512`
outputs 768 × 1376. For warm measurements, run one warmup request before
timing subsequent runs and divide wall time (`session.start` to `session.done`)
by `721 / 24` to compute RTF.

### Benchmark results

Validated on **8 × Ascend 910B2C (64 GiB HBM each)** with Avatar Mini INT8,
721 frames at 24 fps, seed 42, and the official portrait, audio, and prompt
timeline (3 warm repeats after 1 warmup request). Verify memory capacity for
the resident stage models on your target Ascend devices before deployment.

| Backbone preset | Output size | Warm E2E median | Throughput | RTF | First A/V | Gap p95 | Realtime |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `384` | 576 × 1024 | 22.201 s | 32.48 fps | 0.7390 | 1.086 s | 406.6 ms | Yes |
| `512` | 768 × 1376 | 39.049 s | 18.46 fps | 1.2998 | 1.986 s | — | No |

Decoded audio PCM is bit-identical to Ulysses 8; decoded video is
non-pixel-identical vs Ulysses 8 due to 4+4 sharding.

## Streaming on Ascend 950DT (A5)

For Avatar and Editing over WebSocket, see the
[Ascend 950DT streaming recipe](./Vidu-S3-NPU-950DT.md).
