# SoulX-FlashHead Lite on one H20

## Summary

[Soul AI Lab's FlashHead Lite](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B)
animates a portrait using a recorded voice. The Python API can return the
opening frames while the model generates the rest. The synchronous HTTP API
returns a complete MP4. This recipe targets one NVIDIA H20.

## When to use this recipe

Use it when the audio is already available, for example to animate an
illustrated presenter reading a recorded line. For voice generated during playback,
use the [incremental audio example](../../examples/offline_inference/speech_to_video/README.md#incremental-flashhead-audio).

## Supported model contract

| Item | Contract |
| --- | --- |
| Model | `Soul-AILab/SoulX-FlashHead-1_3B`, `Model_Lite` and `VAE_LTX`, plus `facebook/wav2vec2-base-960h` |
| Image | One portrait. The pipeline takes a centered square crop and resizes to 512 × 512. Center the face before submission. |
| Audio | One finite clip. The Python example converts to mono 16 kHz. HTTP accepts up to 60 seconds. |
| Output | RGB at 512 × 512 and 25 fps with the original 16 kHz soundtrack. Each chunk has up to 24 frames. |
| Sampling | Four distilled steps, shift 5, no classifier-free guidance. A text prompt does not control the animation. |
| Deployment | One GPU, eager execution, BF16 denoiser and VAE, FP32 speech encoder. |

The audio determines the length. The pipeline keeps the final partial frame
so that video can outlast the audio by less than 40 ms. Silence used to fill
a model input window is excluded from the output audio. Leave `seconds` and
`num_frames` unset.

Use media you have permission to animate. Check the
[license terms for the checkpoint components](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B)
before deployment, including the Open RAIL-M terms for the Lite VAE.

## References

- [Official Lite inference](https://github.com/Soul-AILab/SoulX-FlashHead/blob/8ca0f753181ec972eb6eff8455638f0878a74317/inference_script_single_gpu_lite.sh)
- [Speech encoder](https://huggingface.co/facebook/wav2vec2-base-960h)
- [Speech-to-video examples](../../examples/offline_inference/speech_to_video/README.md)
- [Model request](https://github.com/vllm-project/vllm-omni/issues/10132)
  and [concurrent avatar sessions](https://github.com/vllm-project/vllm-omni/issues/6227#issuecomment-6967973552)

## Hardware

The verified configuration used one NVIDIA H20 (97,871 MiB), PCIe 5.0 ×16.
No multi-GPU interconnect or CPU offload was used.

## Software environment

Install [vLLM-Omni from source](../../docs/getting_started/installation/README.md)
with the matching CUDA dependencies. The tested checkout was based on
`69afc4e2` with the FlashHead changes, using vLLM 0.36.0, PyTorch 2.14.0+cu132,
Transformers 5.25.1 and Diffusers 0.42.1. The container used Ubuntu 24.04,
Python 3.14.10 and FFmpeg 6.1.1 with host driver 580.126.09.

## Command

From the repository root, point the two variables at local snapshots.
The first directory must contain `model_index.json`, `config.json`,
`Model_Lite/` and `VAE_LTX/`. Select the safetensors weights for both
snapshots. The Pro and Wan VAE files are unnecessary.

```bash
export FLASHHEAD_LITE_PATH=/models/SoulX-FlashHead-1_3B
export FLASHHEAD_WAV2VEC2_PATH=/models/wav2vec2-base-960h
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export IMAGE=portrait.png
export AUDIO=tests/assets/minicpmo_4_5/text_stream_number_16k.wav
```

### Generate locally

Save this as `animate.py` and run `python animate.py`. The main guard lets
each worker start without recursively constructing another engine.

```python
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from vllm.multimodal.media.audio import load_audio

from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def main(stream=True):
    with Image.open(os.environ["IMAGE"]) as image:
        portrait = ImageOps.exif_transpose(image).convert("RGB")
    wave, _ = load_audio(os.environ["AUDIO"], sr=16000, mono=True)
    prompt = {"prompt": "", "multi_modal_data": {"image": portrait, "audio": (wave, 16000)}}
    engine = Omni(
        model=os.environ["FLASHHEAD_LITE_PATH"],
        model_config={"wav2vec2_path": os.environ["FLASHHEAD_WAV2VEC2_PATH"]},
        dtype="bfloat16",
        enforce_eager=True,
        step_execution=stream,
        diffusion_streaming_output=stream,
    )
    videos, audio = [], []
    try:
        params = OmniDiffusionSamplingParams(seed=42)
        for output in engine.generate(prompt, params, py_generator=True):
            videos.append(output.images[0])
            audio.append(output.multimodal_output["audio"])
            print(f"Received {len(videos[-1])} frames")
    finally:
        engine.close()
    mp4 = mux_video_audio_bytes(np.concatenate(videos), np.concatenate(audio), fps=25, audio_sample_rate=16000)
    Path("flashhead.mp4").write_bytes(mp4)


if __name__ == "__main__":
    main()
```

Call `main(stream=False)` to return the whole clip in one response. In either mode
the example assembles and writes one MP4 after generation. To consume the
chunks as they arrive, handle `output.images[0]` and
`output.multimodal_output["audio"]` inside the generator loop.

### Serve a complete MP4

```bash
stage_overrides=$(python -c '
import json, os
print(json.dumps({"0": {"model_config": {"wav2vec2_path": os.environ["FLASHHEAD_WAV2VEC2_PATH"]}}}))
')
vllm serve "$FLASHHEAD_LITE_PATH" --omni --host 127.0.0.1 --port 18875 \
    --enforce-eager --stage-overrides "$stage_overrides"
```

In a second terminal with the same environment variables, send the short
speech fixture and the portrait.

```bash
curl --fail-with-body --silent --show-error http://127.0.0.1:18875/v1/videos/sync \
    --form-string 'prompt=Animate the reference portrait.' \
    -F "input_reference=@$IMAGE" \
    --form-string "audio_reference={\"audio_url\":\"data:audio/wav;base64,$(base64 -w0 "$AUDIO")\"}" \
    --form-string seed=42 -o flashhead.mp4
```

## Verification

```bash
ffprobe -v error -show_entries stream=codec_type,codec_name,duration,nb_frames -of compact flashhead.mp4
python -m pytest -q tests/e2e/offline_inference/test_flashhead_lite.py --run-level=full_model
```

The [synthetic speech fixture](../../tests/assets/minicpmo_4_5/text_stream_number.md)
has 36,819 samples. Expect 58 frames (2.32 seconds) and about 2.30 seconds
of audio. In streaming mode the three chunks contain 24, 24 and 10 frames.

During startup, Transformers may log an error parsing the root `wan`
configuration. The diffusion loader discovers `WanModelAudioProject` from
`model_index.json` and reads `Model_Lite/config.json` separately. Confirm
that generation completes and the output has both tracks.

## Notes

One warm 3.29-second single-request workload peaked at about 5 GiB of
PyTorch allocations. This excludes the CUDA context and serving processes.
Whole-video responses and the example hold decoded frames in host memory.
For long clips consume the Python generator incrementally.

Each step uses eight seconds of rolling speech context and generates 33
frames. The first nine provide motion continuity and are discarded. Later
steps re-encode the preceding chunk's last nine color-matched frames. The
first step uses the initial portrait. Each request carries its own motion
state, diffusion generator and VAE sampling generator.

The denoiser projects the audio keys and values once per chunk and reuses
them for all four iterations. The tensors expire before the next batch.
This reuse is exact and independent of Cache-DiT.

### Playback buffering

Measure chunk delivery at playback, including encoding and decoding. With
the same variables as above, run the [local benchmark](../../benchmarks/diffusion/bench_flashhead_lite.py).
By default the benchmark keeps the original clip, including a short final
chunk. Use `--chunks 10` to repeat or trim it to ten full chunks for the
measurements below. Each session uses a different audio offset and seed.
One request of up to two chunks warms up the engine before measurement.

```bash
python benchmarks/diffusion/bench_flashhead_lite.py \
    --model "$FLASHHEAD_LITE_PATH" --wav2vec2-path "$FLASHHEAD_WAV2VEC2_PATH" \
    --image "$IMAGE" --audio "$AUDIO" --chunks 10 --rounds 3 \
    --concurrency 3 --stagger-ms 310
```

Use `--concurrency 1 2 3 4 --stagger-ms 0` for simultaneous starts. In a
local `AsyncOmni` run on one H20, three streams started 310 ms apart. Each
stream used ten 960 ms chunks of synthetic speech. Each chunk was muxed into
MP4 and decoded on the same host. Across three runs, the p95 interval between
playable chunks was 1,011 ms. Six of 81 intervals exceeded 960 ms. A late
chunk only interrupted playback when the player had exhausted all earlier
frames. Replaying those timestamps with different initial delays produced
these estimates.

| Initial delay | p95 time to first playback | Streams with gaps | Total gap over nine streams |
| --- | --- | --- | --- |
| 0 ms | 1,608 ms | 3 | 171 ms |
| 50 ms | 1,658 ms | 3 | 21 ms |
| 100 ms | 1,708 ms | 0 | 0 ms |
| 200 ms | 1,808 ms | 0 | 0 ms |

These are simulations over one workload, with no network transfer. Four
simultaneous streams had gaps in all 12 cases even with 200 ms of initial
delay. A playback buffer cannot compensate for sustained throughput below
25 fps per stream. The example does not add a playback delay.

## Supported features

| Feature | Scope |
| --- | --- |
| [Step execution](../../docs/user_guide/diffusion_features.md) | Set both `step_execution=True` and `diffusion_streaming_output=True` for chunked Python output. A step runs all four denoising iterations for a chunk. |
| [Ulysses](../../docs/design/feature/sequence_parallel.md) | For two GPUs, set `parallel_config={"ulysses_degree": 2}`. Each rank processes part of the spatial grid of every frame. The degree must divide 256 spatial tokens and 12 heads. |
| [Cache-DiT](../../docs/design/feature/cache_dit.md) | Optional, one GPU, `max_num_seqs=1`. The four default warmup steps leave no cache hits. Shortening warmup and relaxing the threshold may degrade motion consistency. This recipe leaves it off. |
| [Feature combinations](../../docs/user_guide/feature_compatibility.md) | Tensor, pipeline and ring parallelism, LoRA, quantization and offload are unsupported. |
| Variants | This recipe uses Lite. Pro uses a separate transformer and Wan VAE. |
