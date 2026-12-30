# Vidu S3 Avatar Mini streaming on eight Ascend NPUs

> Experimental: validated on eight Ascend 910B2C NPUs (64 GiB each, 721
> frames at 24 FPS, seed 42). Measured warm medians: 576 × 1024 achieves
> realtime at 31.83 FPS (RTF 0.7539, first A/V 1.073 s, gap p95 402.6 ms);
> 768 × 1376 is non-realtime at 17.84 FPS (RTF 1.3454, first A/V 1.575 s).
> This profile runs with `step_execution: false`, so playback feedback and
> mid-stream prompt updates are not supported. Audio PCM matches Ulysses 8,
> while decoded video is non-pixel-identical vs Ulysses 8 due to 4+4 sharding.

## Hardware and operating mode

Use eight Ascend NPUs for one 721-frame Avatar Mini session. The reference
setup uses A2 devices with 64 GiB each. Verify memory capacity for the
resident models on each device before deployment.

Rank 0 encodes the portrait once and shares its low-resolution latent with
all ranks. Only the Refiner group receives the high-resolution reference.
Ranks 0–3 run the Refiner and LightVAE. Ranks 4–7 run the Backbone for
the next window while the current window is refined and decoded. The
profile uses INT8 Backbone and Refiner weights. The Backbone leader applies
the Refiner's FP32 latent upscaler before handing each window to the Refiner.
Stage assignment preserves the platform settings for projections and attention.

The example sets `model_config.dac_device` to `"npu:0"` for the DAC audio
encoder. Set it to `"cpu"` to reserve accelerator memory or omit the key to
use the platform default. The same stage groups and projection policy
apply in each case. An accelerator memory failure can move DAC encoding to
the CPU. Record the effective device from the server log when timing runs.

## Serve

Prepare the Avatar Mini snapshot using the [Vidu S3 weight layout](Vidu-S3-Ascend.md#prepare-a-local-snapshot).
Install the [Ascend runtime](../../docs/getting_started/installation/npu/npu.inc.md)
for your device and expose all eight NPUs. Point
`VIDU_MODEL` to the prepared local Avatar Mini snapshot and
`VIDU_ASSETS` to the official Vidu S3 samples' `assets` directory.

```bash
vllm serve "$VIDU_MODEL" --omni --host 127.0.0.1 --port 8000 \
  --deploy-config vllm_omni/deploy/vidu_s3_avatar_a2.yaml \
  --allowed-local-media-path "$VIDU_ASSETS"
```

## Verify the WebSocket stream

Send the official portrait, prerecorded driving audio and prompt timeline
to `/v1/realtime/video`. The request streams H.264/AAC fMP4 as each
0.5-second output window finishes. Submit the whole prompt timeline with
`session.start` for this deployment.

```bash
export VIDU_ASSETS
VIDU_BACKBONE_PRESET=384
params=$(python3 - "$VIDU_BACKBONE_PRESET" <<'PY'
import json
import os
import sys
from pathlib import Path

assets = Path(os.environ["VIDU_ASSETS"]).resolve()
print(json.dumps({
    "image_path": str(assets / "avatar_example_image.png"),
    "audio_path": str(assets / "avatar_example_audio.wav"),
    "backbone_resolution": sys.argv[1],
    "video_codec_options": {"preset": "ultrafast", "tune": "zerolatency", "threads": "4"},
}))
PY
)
python3 examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --host 127.0.0.1 --port 8000 --model "$VIDU_MODEL" \
  --prompt "$(cat "$VIDU_ASSETS/avatar_example_prompt.json")" \
  --num-frames 721 --fps 24 --seed 42 --extra-params "$params" \
  --output avatar.mp4
ffprobe -v error -count_frames -show_streams avatar.mp4
```

For the official portrait, backbone preset `384` produces a 576 × 1024
clip and `512` produces a 768 × 1376 clip. The deployment reserves 256 MiB for decoded
media in flight. Admission checks the fixed budget for two in-flight windows
(about 76 MiB at preset `512`, capped by the clip length).
Because request-mode streaming runs without playback feedback (`output_ack=False`),
`default_sampling_params.streaming_max_output_bytes` bounds unread decoded chunks
buffered inside the diffusion engine stream before handoff to the WebSocket encoder
loop (aborting the request if exceeded), rather than downstream socket or client
buffers after handoff. Adjust `default_sampling_params.streaming_max_output_bytes`
in the deployment YAML to change this engine-side budget.
Send `session.stop` to stop an active request.
The workers check for cancellation before each window. For warm measurements,
send one request before counting subsequent requests. Divide the wall time
from `session.start` to `session.done` by `721 / 24` to compute the
real-time factor.
