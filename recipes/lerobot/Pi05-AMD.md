# Pi0.5 (π0.5) VLA on AMD Instinct

## Summary

This recipe serves [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base)
over the OpenPI realtime websocket (`/v1/realtime/robot/openpi`) on one AMD
Instinct MI325X (`gfx942`, 256 GiB). The model, deploy config, request format
and protocol are the same as in the [CUDA recipe](./Pi05.md); this file covers
what is specific to ROCm and the MI325X evidence. MI300X shares the `gfx942`
code path; the runs below were not repeated on it.

ROCm runs the same eager PyTorch path as CUDA, and both `float32` and
`bfloat16` work with the stock `vllm_omni/deploy/pi05.yaml`. No ROCm-specific
setting is required.

## Environment

The runs used the vLLM-Omni AMD CI image with this checkout of vLLM-Omni.

| Component | Version |
| --- | --- |
| Image | `rocm/vllm-omni:e1d3986225697e7761eca14790f59b647bb4f704` |
| OS | Ubuntu 22.04 |
| vLLM | `0.35.0` |
| PyTorch | `2.13.0+rocm10.0.0` |
| Transformers | `5.22.0` |
| Python | `3.12.16` |

The image does not ship the OpenPI client. Install it without dependencies so
the image's packages stay untouched:

```bash
pip install --no-deps openpi-client
```

Accept the license of the gated tokenizer `google/paligemma-3b-pt-224` and log
in with `hf auth login`. See the
[ROCm installation guide](../../docs/getting_started/installation/gpu/rocm.inc.md)
for the container setup (`/dev/kfd` and `/dev/dri` passed through).

## Serve

```bash
vllm serve lerobot/pi05_base \
  --omni \
  --host 0.0.0.0 --port 8000 \
  --deploy-config vllm_omni/deploy/pi05.yaml \
  --enforce-eager --disable-log-stats
```

To serve in bfloat16, set `dtype: bfloat16` in the deploy config. The
observation format, camera keys and `sampling_params` are described in the
[CUDA recipe](./Pi05.md#verification).

## Verify

The OpenPI websocket e2e test is pinned to H100. Its client helpers run against
the server above from the repository root and check the handshake metadata and
the `[50, 32]` action chunks:

```python
from tests.helpers.runtime import pi0_openpi_run_policy_session, pi0_openpi_validate_session_result

result = pi0_openpi_run_policy_session(port=8000, num_steps=2, num_inference_steps=2)
pi0_openpi_validate_session_result(result)
print([a.shape for a in result["actions"]])  # [(50, 32), (50, 32)]
```

## Qualification evidence

### Correctness

The final action chunk was compared with LeRobot 0.6.1 `PI05Policy` on the same
observation tensors and fixed noise, with 1, 2 and 3 cameras and 10 denoising
steps. On the MI325X, vLLM-Omni and LeRobot gave identical actions
(`max|Δ| = 0`) in both `float32` and `bfloat16`. Against LeRobot `float32` on
CPU, vLLM-Omni `float32` on the MI325X stayed within `max|Δ| ≤ 1.92e-5`
(the `float32` tolerance of `tests/diffusion/models/pi05/test_pi05_parity.py`
is `1e-4`).

LeRobot 0.6.1 needs Transformers 5.5.4, under which `vllm_omni` does not import,
so the parity test cannot run as one process on this image. The comparison ran
the reference and vLLM-Omni in two processes that loaded the same inputs and
noise.

### Round trip and memory

Same measurement as the CUDA recipe: client E2E round trip over one OpenPI
websocket connection (msgpack pack, send, engine, denoise, unpack), eager,
batch 1, 10 denoising steps, synthetic 224×224 frames, p50 of 30 round trips
after 3 warmup. Device memory was sampled with `rocm-smi` every 0.5 s.

| GPU | dtype | Client E2E p50 (ms), 1 / 2 / 3 cameras | Device peak while serving (GiB) |
| --- | --- | ---: | ---: |
| MI325X 256 GB (gfx942) | float32 | 208 / 220 / 240 | 16.5 |
| MI325X 256 GB (gfx942) | bfloat16 | 195 / 212 / 235 | 10.1 |

With `dtype: bfloat16` the device briefly reaches 14.6 GiB while the weights
load, then settles at 9.2 GiB before the first request.

These numbers come from one bounded run per precision on a single MI325X.
Closed-loop task success, concurrency above 1, MEM and RTC were not evaluated.
