# LingBot-VLA 2.0 robot policy serving — H200 / RTX PRO 6000

Serve the [LingBot-VLA 2.0](https://github.com/Robbyant/lingbot-vla-v2) vision-language-action
policy (`lerobot/lingbot_vla_v2_robotwin` or `lerobot/lingbot_vla_v2_base`) over the OpenPI
realtime WebSocket endpoint (`/v1/realtime/robot/openpi`). Each stateless request builds a
Qwen3-VL prefix KV cache and runs multi-step flow-matching action denoising with fused
`AdaRMSNorm` and optional whole-loop CUDA graph capture.

## OpenPI request and response

| Field | RoboTwin checkpoint contract |
| --- | --- |
| Cameras | 1–3 of `observation.images.cam_high`, `observation.images.cam_left_wrist`, `observation.images.cam_right_wrist` (RGB uint8 HWC or float HWC/CHW in `[0, 1]`, resized to `256 x 256`) |
| `state` | `float32[14]` in robot units (server applies checkpoint normalization statistics) |
| `prompt` | Non-empty task instruction string (truncated to 72 tokens) |
| Output | `float32[50, 14]` continuous action chunk in robot units |
| Knobs | `seed`; `sampling_params.num_inference_steps` (default `10`) |

`lerobot/lingbot_vla_v2_base` uses 55-D canonical actions without calibration statistics; serve it
with `model_config.inputs_normalized: true` and 55-D OpenPI metadata.

## Serve

```bash
hf download lerobot/lingbot_vla_v2_robotwin \
  --revision 54f79a4b6e9166bda91b5010088097ff3191bca2 --local-dir ./lingbot-robotwin

vllm serve ./lingbot-robotwin --omni \
  --deploy-config vllm_omni/deploy/lingbot_vla_v2.yaml \
  --dtype float32
```

- Single-GPU FP32 checkpoint (~25 GB weights, ~30 GiB peak VRAM; keep >=40 GiB free).
- Pass `--enforce-eager` to disable action-loop CUDA graph capture.
- For offline deployments, set `model_config.tokenizer_path` to a local Qwen3-VL-4B-Instruct config.

## Verify

```python
import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy

policy = WebsocketClientPolicy(host="ws://127.0.0.1:8000/v1/realtime/robot/openpi")
obs = {
    name: np.zeros((256, 256, 3), dtype=np.uint8)
    for name in (
        "observation.images.cam_high",
        "observation.images.cam_left_wrist",
        "observation.images.cam_right_wrist",
    )
}
obs.update(state=np.zeros(14, dtype=np.float32), prompt="pick up the red block", seed=123)
actions = policy.infer(obs)
assert actions.shape == (50, 14) and actions.dtype == np.float32
```

Unit tests:

```bash
pytest tests/diffusion/models/lingbot_vla_v2
```

Known limitations: single-GPU (`max_num_seqs: 1`), FP32 only; BF16/FP16, quantization, RTC,
observation history, relative actions, and Cache-DiT/TeaCache are not supported.
