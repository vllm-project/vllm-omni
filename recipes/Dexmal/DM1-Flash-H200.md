# DM1-Flash for PiperX on one NVIDIA H200

[DM1-Flash](https://huggingface.co/Dexmal/DM1-Flash) predicts 50 absolute
dual-arm tool center point (TCP) targets from one PiperX observation. The
policy reuses the visual and text prefix across ten flow-matching steps.
This experimental integration serves one observation at a time on one device
in **Non-Thinking** mode. The OpenPI handshake advertises `supported_modes: [no_cot]`.
A request with `enable_cot=True` or `mode="cot"` returns an error without actions.
Use the synthetic replay below with robot control disconnected.

## OpenPI request and response

Use `ws://127.0.0.1:8000/v1/realtime/robot/openpi` with the following fields.

| Field | Contract |
| --- | --- |
| `images` | Mapping with `head`, `left_wrist`, `right_wrist`. Each is a synchronized HWC uint8 RGB array of shape `[480, 640, 3]`. |
| `prompt` | Task text. The processor constructs the model template. |
| `state` | 14 finite numbers, left arm then right. Each arm supplies six joint angles in radians followed by gripper opening in metres, in [0, 0.07]. |
| `state_space` | Default `joint`. With `tcp`, supply xyz in metres, rotation vector in radians and opening, in the corresponding arm's base frame. |
| `seed` | Optional integer. A fresh CPU generator draws 50 × 64 FP32 values before masking. |

The response is a float32 array of shape **[50, 14]** with absolute tool
center point targets. Each row contains seven values per arm in the same
order and units as `state_space=tcp`. Each predicted delta is relative to
the measured pose. The output is a prediction and includes no collision
checking, tracking control or inverse kinematics. The WebSocket returns only
actions. History, non-PiperX robots, single-arm and joint output, tensor
parallelism and batched observations are outside this version.

## Serve

From a vLLM-Omni checkout with the project installed, download the checkpoint
and the sample observation with the Hugging Face CLI. The deployment uses
BF16 projections and FP32 flow updates.

```bash
export MODEL="$PWD/dm1-flash"
hf download Dexmal/DM1-Flash --revision 2a7f293546d01119acc4af112e8034aa9ce34a82 --local-dir "$MODEL"
vllm serve "$MODEL" --omni --deploy-config vllm_omni/deploy/dm1_flash.yaml \
  --host 127.0.0.1 --port 8000
```

## Replay the sample

In a second terminal, use this checkout and the same `MODEL` path. Install
the [OpenPI client](https://github.com/Physical-Intelligence/openpi/tree/main/packages/openpi-client),
NumPy, Pillow and pytest in the client environment. The replay checks that the
server rejects Thinking mode and then returns two matching, finite action
chunks for the same observation and seed.

```bash
DM1_CHECKPOINT="$MODEL" DM1_ENDPOINT=ws://127.0.0.1:8000/v1/realtime/robot/openpi \
  python -m pytest --noconftest -o addopts= -q -s tests/e2e/online_serving/test_dm1_flash_openpi.py
```
