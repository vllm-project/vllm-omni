# Cosmos3-Edge

> Compact Nemotron-based Cosmos3 checkpoint for T2I / T2V / I2V and action-conditioned (Physical-AI) generation.

## Summary

- Vendor: NVIDIA
- Model: `nvidia/Cosmos3-Edge`
- Task: T2I, T2V, I2V, and action-conditioned generation (Physical-AI: `policy` / `forward_dynamics` / `inverse_dynamics`)
- Mode: Online (OpenAI-compatible image/video APIs) plus offline generation
- Maintainer: Community

## When to use

The small Cosmos3 checkpoint, for constrained deployments. It runs on the shared
`Cosmos3OmniDiffusersPipeline` but differs from Nano/Super in two ways:

- **Transformer**: `Cosmos3EdgeVFMTransformer` (Nemotron-based), auto-selected from
  `backbone_type: cosmos3_edge_nemotron_dense` — nothing to pass.
- **Defaults** differ. The offline examples auto-detect Edge (from `edge` in the model id /
  transformer class) and apply the Edge column below, so you can omit `--height` / `--width` /
  `--guidance-scale` / `--flow-shift` and still get native Edge output:

| | Edge | Nano / Super |
| --- | --- | --- |
| T2I | 640×640 | 1024² |
| T2V / I2V | 480×832 | 1280×720 |
| Video `guidance_scale` | 5.0 | 6.0 |
| Video `flow_shift` | 3.0 | 10.0 |

> **Important:** these auto-defaults live in the example CLIs
> (`text_to_video.py` / `image_to_video.py`). Do **not** pass the Nano/Super numbers
> (720p / `guidance_scale` 6.0 / `flow_shift` 10.0) to Edge — they produce degenerate output.

For the larger checkpoints see [Cosmos3-Nano](./Cosmos3-Nano.md) and [Cosmos3-Super](./Cosmos3-Super.md).

## Support notes

- **Rejected** (raise at request time): video-to-video, transfer V2V
  (`edge` / `blur` / `depth` / `seg` / `wsm`), sound (`generate_sound=true`).
- **Acceleration**: `--quantization fp8` and attention-backend selection are supported. Cache-DiT and
  Sequence Parallel are inherited from the base Cosmos3 transformer (Edge overrides neither) and act on
  the shared GEN pathway — not separately benchmarked here. Tensor Parallel is untested on this checkpoint.
- **T2I with `n > 1`** runs as one batched denoising loop, so images can differ from earlier releases
  for the same seed, usually slightly. Tensor, sequence, CFG or pipeline parallelism, HSDP and cache backends
  keep the serial per-image loop; data-parallel replicas still batch. With layerwise offload under
  `torch.compile`, batched images can also differ slightly from batched images without offload. Start the server with
  `--additional-config '{"cosmos3_batch_t2i_outputs": false}'` to keep the serial loop everywhere.

## Usage

Guardrails are on by default (gated `nvidia/Cosmos-1.0-Guardrail`; `pip install cosmos-guardrail` +
an `HF_TOKEN`). The examples pass `"guardrails": false` for a quick local run — you own license
compliance.

### Offline

```bash
# Text-to-image -> 640x640
python examples/offline_inference/text_to_image/text_to_image.py \
  --model nvidia/Cosmos3-Edge \
  --prompt "A photorealistic red sports car at golden hour, cinematic lighting." \
  --extra-body '{"guardrails": false}' --output t2i.png

# Text-to-video -> 480x832  (for I2V: use image_to_video.py + --image <ref>)
python examples/offline_inference/text_to_video/text_to_video.py \
  --model nvidia/Cosmos3-Edge \
  --prompt "A robot arm is cleaning a plate in the kitchen." \
  --num-frames 49 \
  --extra-body '{"max_sequence_length": 4096, "guardrails": false}' --output t2v.mp4
```

### Online

```bash
vllm serve nvidia/Cosmos3-Edge --omni --host 0.0.0.0 --port 8000 --init-timeout 1800
```

Add `--no-guardrails` to skip the safety checker. Request formats match the
[Cosmos3-Nano recipe](./Cosmos3-Nano.md#verification), minus the rejected modes above.

### Action (Physical-AI)

Action-conditioned generation uses the same shared pipeline — pass
`extra_params={"action_mode": ...}`:

- `forward_dynamics` — first frame/video **plus** an action trajectory → roll out the video
  (sync `POST /v1/videos/sync`).
- `policy` — first frame/video + a language instruction → **predict** the action trajectory
  (async `POST /v1/videos`; read the top-level `action` field).
- `inverse_dynamics` — a video → **recover** the action trajectory (async `POST /v1/videos`).

See the [Cosmos3-Nano action section](./Cosmos3-Nano.md) for request/response shapes. For a
DROID-specialized policy model, use `nvidia/Cosmos3-Edge-Policy-DROID`.

### Native LIBERO action schedules

For a compatible LIBERO checkpoint, set `policy_profile` in `extra_params` to
`libero10_native_nonstream_v1` for horizon-aware Euler (HAS) or
`libero10_native_constant_v1` for constant Euler. Omitting the profile keeps
the standard scheduler. Both profiles use one image, one output, 20 fps,
guidance 1, ten steps and sixteen 10D actions. Set `action_mode="policy"`,
`domain_name="libero"`, `action_chunk_size=16` and
`native_frame_size=[height, width, content_height, content_width]`.
Use `return_video=false` to skip video decoding. Omit `policy_profile` for
RoboLab requests using `robot_obs` or `observation`. That route uses its own
scheduler and rejects any supplied profile or `action_stream` before sampling.

The native LIBERO prompt describes the source observation, which can be
padded to a different canvas size. Both profiles therefore preserve the
JSON prompt's `aspect_ratio` for conditioning. For example, a 4:3 observation
on a 16:9 canvas keeps `"aspect_ratio": "4,3"`. Ordinary image and video
requests still use the canonical canvas ratio.

Both native schedules use a linear time grid. They default to `flow_shift=1`
and reject other values or conflicting schedule overrides.
For position fraction q, HAS uses hit time h = 0.9 * (1 - q^0.6) and local
time max(0, (t - h) / (1 - h)). Each action uses its own time embedding and
Euler step size. Once the local time is zero, subsequent updates leave the
action unchanged. Both schedules complete the full chunk.

For reproducibility, both profiles follow the [Cosmos Framework action noise
convention](https://github.com/NVIDIA/cosmos-framework/blob/6f42be0d98a3349bb692287d6ca915894b3a5535/cosmos_framework/trainer/pipelines/mot/action_generation.py#L25-L31).
Each modality starts a fresh NumPy `RandomState` with the same sample seed
modulo `2**32`. The raw video and action draws share a prefix before
conditioning and padding masks are applied. Supplying one initial latent
tensor leaves the other modality’s seeded draws unchanged.

### Progressive action delivery

Set `VLLM_OMNI_COSMOS3_ACTION_CALLBACK_BASE_URL` to the receiver's trusted
HTTP(S) origin before starting a single-rank worker. With the HAS profile,
include `action_stream={"version": 1, "token": "<32 lowercase hex digits>"}`
in `extra_params`. The worker posts newly finalized action rows in order to
`/internal/action_events/{token}`. Issue a fresh unguessable token per request.
The receiver must check the token before accepting actions and reply with a
2xx status. Redirects and retries are disabled. The sender waits for at most
one second after sampling for pending acknowledgements. Treat the final job
status as authoritative; earlier callbacks cannot be retracted on failure.

For a same-host client, start the worker with the origin
`http://127.0.0.1:39661`. The following uses the existing video job API.
The callback runs on the receiver thread: enqueue actions promptly and
check the terminal response before declaring success. The values are raw
model outputs, not robot commands.

```python
import json
import time

import requests

from vllm_omni.entrypoints.cosmos3.action_receiver import receive_actions

url = "http://127.0.0.1:8000/v1/videos"
with receive_actions(39661, lambda i, row: print(i, row, flush=True)) as receiver:
    extra = dict(
        action_mode="policy", domain_name="libero", action_chunk_size=16,
        policy_profile="libero10_native_nonstream_v1", native_frame_size=[256] * 4,
        action_stream=receiver.channel, return_video=False,
    )
    fields = dict(
        prompt="Place the bowl on the plate.", size="256x256", num_frames=17,
        fps=20, num_inference_steps=10, guidance_scale=1, flow_shift=1, seed=0,
        extra_params=json.dumps(extra),
    )
    with open("input.png", "rb") as image:
        response = requests.post(url, data=fields, files={"input_reference": image}, timeout=60)
    response.raise_for_status()
    job_url = url + "/" + response.json()["id"]
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        response = requests.get(job_url, timeout=30)
        response.raise_for_status()
        job = response.json()
        if job["status"] in {"completed", "failed", "cancelled"}:
            receiver.verify(job)
            break
        time.sleep(0.05)
    else:
        raise TimeoutError(job_url)
```

## Verification

```bash
python -c "from PIL import Image; im=Image.open('t2i.png'); print('image', im.size, im.mode)"
ffprobe -v error -select_streams v:0 -show_entries stream=codec_type,nb_frames,width,height -of csv=p=0 t2v.mp4
```

Expected: `image (640, 640) RGB` and `video,49,832,480`.

## References

- Model card: <https://huggingface.co/nvidia/Cosmos3-Edge>
- Pipeline: [`pipeline_cosmos3.py`](../../vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py)
- Edge transformer: [`transformer_cosmos3_edge.py`](../../vllm_omni/diffusion/models/cosmos3/transformer_cosmos3_edge.py)
