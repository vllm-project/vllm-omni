# Duo 1.0 Distill audiovisual inference

This example runs one BF16 session with the standard vLLM-Omni Duplex Realtime
endpoint. It uses the four-step Duo 1.0 Distill Realization adapter, the matching
Intent model and tokenizer, and the native audio and video decoders. Supply a
fixed sequence of input frames and a text transcript for the smoke run.

## Prepare the model files

Use [Duo 1.0 Causal Base](https://huggingface.co/inclusionAI/Duo-1.0-causal-base)
and [Duo 1.0 Distill](https://huggingface.co/inclusionAI/Duo-1.0-distill). An
existing copy of these assets can be used directly. The Distill repository
contains the Realization adapter. Use the Intent, Intent adapter and protocol,
Realization backbone, and codec weights from the matching base release.

The public Duo codec bundle contains tensor files. The video modeling code and
codec configs come from the matching
[base architecture checkpoint](https://huggingface.co/MiniMaxAI/MiniMax-H3).
Download those small supporting files separately; the include patterns below
exclude that checkpoint's weights. The audio decoder uses Diffusers'
`AutoencoderKLMiniMaxH3Audio` directly.

From the repository root, assemble the runtime directory and export the
trusted Duo DCP adapter to a tensor-only file. No model assets are written to the
source checkout.

```bash
example=docs/user_guide/examples/online_serving/duo
hf download inclusionAI/Duo-1.0-causal-base --local-dir /models/duo-base
hf download inclusionAI/Duo-1.0-distill --local-dir /models/duo-distill
hf download MiniMaxAI/MiniMax-H3 \
  --include 'FL2VA/video_vae/*.py' 'FL2VA/video_vae/*.json' \
    'FL2VA/video_vae/*.yaml' 'audio_vae/config.json' \
  --local-dir /models/codec-components

mkdir -p /models/duo-runtime/{realization,codec/audio_vae}
ln -s /models/duo-base/realization/backbone /models/duo-runtime/realization/transformer
cp -R /models/codec-components/FL2VA/video_vae /models/duo-runtime/codec/
cp /models/codec-components/audio_vae/config.json /models/duo-runtime/codec/audio_vae/
mkdir -p /models/duo-runtime/codec/video_vae/source
cp /models/duo-base/codec/video_vae/model.safetensors /models/duo-runtime/codec/video_vae/source/
cp /models/duo-base/codec/audio_vae/diffusion_pytorch_model.safetensors /models/duo-runtime/codec/audio_vae/
printf '%s\n' '{"_class_name": "DuoPipeline"}' > /models/duo-runtime/realization/model_index.json
printf '%s\n' '{"_class_name": "DuoCodecPipeline"}' > /models/duo-runtime/codec/model_index.json
python tools/export_duo_distill_adapter.py /models/duo-distill \
  /models/duo-base/realization/backbone /models/duo-runtime/realization_adapter.safetensors

# Fixed public smoke input; replace these images for your own session.
curl --fail --location \
  https://raw.githubusercontent.com/inclusionAI/Duo/main/demo/assets/assistant-reference.jpg \
  --output reference.jpg
for index in 0 1 2; do cp reference.jpg "input-${index}.jpg"; done
```

Encode your 320 × 384 reference image with the matching video codec. The
session expects a BF16 tensor with shape `[24, 1, height/16, width/16]`
containing the channel-normalized FP32 posterior mean.

```python
import numpy as np
import torch
from PIL import Image

from vllm_omni.diffusion.models.duo.vae_bridge import load_codec

codec = load_codec("video", "/models/duo-runtime/codec", trust_remote_code=True).to("cuda")
image = Image.open("reference.jpg").convert("RGB").resize((320, 384))
pixels = torch.as_tensor(np.array(image), device="cuda").permute(2, 0, 1)[None, :, None].float() / 255
with torch.inference_mode():
    moments = codec._adaptive_encode(codec.processor.transform_tensor(pixels))
    mean = moments.chunk(2, dim=1)[0][0]
    normalized = (mean - codec.latents_mean[:, None, None, None]) / codec.latents_std[:, None, None, None]
torch.save(normalized.to(device="cpu", dtype=torch.bfloat16), "/models/duo-runtime/reference.pt")
```

## Serve and collect three blocks

The example configuration uses eight accelerators with sufficient memory for
the colocated stages. Edit the model paths and device allocation to fit the
deployment. This profile is for a short functional run.

The server-side `session.json` selects `realization_rope`: `new` (the default)
matches the Duo reference service, assigning consecutive temporal positions to
the shared and current Intent states. Select `old` for checkpoints using a
single temporal position per text group. Video and audio positions are unchanged.
Choose the policy before starting the session; its clean KV retains those positions.

```bash
export VLLM_OMNI_DUO_SESSION_CONFIG="$PWD/$example/session.json"
vllm serve /models/duo-base/intent --omni --served-model-name duo \
  --deploy-config vllm_omni/deploy/duo_duplex.yaml --trust-remote-code
```

Use the existing [Duplex Python client](../../../../serving/realtime_duplex_api.md)
with 32 kHz PCM16 output. For a deterministic smoke run, prepare three JPEG
images named `input-0.jpg` to `input-2.jpg`. The server expands one image into
one 17-frame observation. Supply the user's first transcript via
`initial_user_text`.

```python
import asyncio
import base64
from pathlib import Path

from vllm_omni.clients.duplex import AudioFormat, DuplexClient, SessionConfig


async def main():
    output = Path("duo-output")
    output.mkdir(exist_ok=True)
    config = SessionConfig(
        output_audio=AudioFormat("pcm16", 32000),
        extra_body={"duplex_initial_user_text": "你好，请介绍一下自己。"},
    )
    async with DuplexClient("ws://127.0.0.1:8000/v1/realtime", model="duo", config=config) as client:
        with (output / "audio.pcm").open("wb") as audio:
            for index in range(3):
                frame = base64.b64encode(Path(f"input-{index}.jpg").read_bytes()).decode("ascii")
                await client.append_audio(b"", video_frames=[frame], is_speech=False)
                await client.commit()
                event = await client.wait_for("response.output_audio.delta", "error", timeout_s=120)
                if event.type == "error":
                    raise RuntimeError(event.raw)
                video = event.raw["video"]
                assert video["chunk_index"] == index and event.raw["channels"] == 2
                assert len(video["frames"]) == 17
                audio.write(event.audio)
                for offset, jpeg in enumerate(video["frames"]):
                    (output / f"frame-{17 * index + offset:05d}.jpg").write_bytes(base64.b64decode(jpeg))


asyncio.run(main())
```

The WebSocket returns each block in order. `video.frames` contains JPEGs in
playback order and `video.chunk_index` identifies the block. The accompanying
`delta` is interleaved stereo PCM16 at 32 kHz. Each block spans 17 frames at
24 FPS. Audio sample boundaries are rounded from the cumulative frame count.
The resumable Intent request retains KV across input commits. Codec completion
releases the next commit through the existing session gate while the response
stays open. Cancelling the response resets the epoch; the next input starts at
block zero.

```bash
ffmpeg -framerate 24 -i duo-output/frame-%05d.jpg \
  -f s16le -ar 32000 -ac 2 -i duo-output/audio.pcm \
  -c:v libx264 -pix_fmt yuv420p -c:a aac duo-output/result.mp4
```
