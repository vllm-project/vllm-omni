# Pi0.5 (π0.5) VLA on AMD Instinct

## Summary

- Vendor: Physical Intelligence (checkpoint redistributed by LeRobot)
- Model: `lerobot/pi05_base`
- Task: Vision-Language-Action, camera images, state and an instruction to a
  `[50, 32]` action chunk
- Mode: online serving over the OpenPI realtime robot API
- Hardware: 1x AMD Instinct MI325X, single device, no interconnect
- Maintainer: Community

This recipe serves [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base)
over the OpenPI realtime websocket (`/v1/realtime/robot/openpi`) on one AMD
Instinct MI325X (`gfx942`, 256 GiB). The model, deploy config, request format
and protocol are the same as in the [CUDA recipe](./Pi05.md); this file covers
what is specific to ROCm and the MI325X evidence. MI300X shares the `gfx942`
code path; the runs below were not repeated on it.

ROCm runs the same eager PyTorch path as CUDA. `float32` runs with the stock
`vllm_omni/deploy/pi05.yaml`, and `bfloat16` only changes its `dtype` key. No
ROCm-specific setting is required.

## Supported model contract

The contract is the one of the [CUDA recipe](./Pi05.md) and
`vllm_omni/deploy/pi05.yaml`; the table lists what was run on the MI325X.

| Task | Entrypoint | Input | Output |
| --- | --- | --- | --- |
| Policy inference | `vllm serve --omni`, OpenPI websocket `/v1/realtime/robot/openpi` | 1 to 3 camera frames at 224×224, state of up to 32 dims, one instruction of up to 200 tokens | one `[50, 32]` action chunk per observation, 10 denoising steps |

Deployment profile: 1x MI325X, `float32` or `bfloat16`, eager, batch 1.

## Supported features

| Feature | Status on MI325X | Guide |
| --- | --- | --- |
| `float32` | Tested | |
| `bfloat16` | Tested | |
| 1, 2 and 3 cameras | Tested | [CUDA recipe](./Pi05.md#verification) |
| Concurrency above 1 | Not tested | |
| MEM observation memory, RTC real-time chunking | Not implemented on any platform; checkpoints that declare them are rejected | [CUDA recipe](./Pi05.md#when-to-use-this-recipe) |

## Environment

The runs used the vLLM-Omni AMD CI image with vLLM-Omni at commit
`d4b49868fb56011b7a7281b8d8d09d314d472900`.

| Component | Version |
| --- | --- |
| Image | `rocm/vllm-omni:e1d3986225697e7761eca14790f59b647bb4f704` |
| OS | Ubuntu 22.04 |
| vLLM | `0.35.0` |
| PyTorch | `2.13.0+rocm10.0.0` |
| Transformers | `5.22.0` |
| Python | `3.12.16` |
| `lerobot/pi05_base` revision | `22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0` |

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

To serve in bfloat16, write a copy of the deploy config with its top-level
`dtype` set to `bfloat16` and pass the copy, so the tracked file stays
unchanged:

```bash
sed 's/^dtype: float32$/dtype: bfloat16/' vllm_omni/deploy/pi05.yaml > pi05_bf16.yaml
```

Then serve with `--deploy-config pi05_bf16.yaml`. The
observation format, camera keys and `sampling_params` are described in the
[CUDA recipe](./Pi05.md#verification).

## Verify

The OpenPI websocket e2e test is pinned to H100. Its client helpers run against
the server above from the repository root and check the handshake metadata and
the `[50, 32]` action chunks. This is a quick smoke check with two denoising
steps; the measurements below are reproduced with the scripts in
[Reproduce](#reproduce).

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

| GPU | dtype | Client E2E p50 (ms), 1 / 2 / 3 cameras | p90 (ms), 1 / 2 / 3 cameras | Device peak while serving (GiB) |
| --- | --- | ---: | ---: | ---: |
| MI325X 256 GB (gfx942) | float32 | 208 / 220 / 240 | 226 / 235 / 271 | 16.5 |
| MI325X 256 GB (gfx942) | bfloat16 | 195 / 212 / 235 | 211 / 230 / 250 | 10.1 |

With `dtype: bfloat16` the device briefly reaches 14.6 GiB while the weights
load, then settles at 9.2 GiB before the first request.

These numbers come from one bounded run per precision on a single MI325X.
Closed-loop task success, concurrency above 1, MEM and RTC were not evaluated.

### Reproduce

The scripts and raw records are in the
[`pi05-rocm-evidence` release](https://github.com/ZJLi2013/vllm-omni/releases/tag/pi05-rocm-evidence):
the reference and vLLM-Omni action tensors of every parity case with their
inputs and fixed noise, `parity.json`, the OpenPI session results of both
precisions, the 30 raw round-trip samples per camera count, the `rocm-smi`
memory samples, the server logs and `SHA256SUMS`. Run the commands below from
the repository root at the commit above. The measured checkpoint revision is the
`main` of `lerobot/pi05_base` as of 2026-12-11. `vllm serve lerobot/pi05_base`
loads the current `main`, so check that it still resolves to this revision
before comparing serving numbers. The parity runner loads the pinned snapshot
directly:

```bash
export PI05_PARITY_MODEL_PATH=$(hf download lerobot/pi05_base --revision 22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0)
```

Fetch the two scripts into the repository root and check them against the
release's `SHA256SUMS`:

```bash
BASE=https://github.com/ZJLi2013/vllm-omni/releases/download/pi05-rocm-evidence
for f in parity_split.py bench_client.py SHA256SUMS; do curl -fsSLO "$BASE/$f"; done
sha256sum --check --ignore-missing SHA256SUMS   # parity_split.py: OK, bench_client.py: OK
```

Parity. The LeRobot side runs in a virtual environment on top of the image's
packages, so PyTorch stays the image's ROCm build (LeRobot 0.6.1 pins an older
PyTorch, hence `--no-deps`); the vLLM-Omni side runs in the image itself:

```bash
python -m venv --system-site-packages lerobot-venv
pip list --format=freeze | grep -i -E "^(torch|torchvision|numpy)==" > constraints.txt
lerobot-venv/bin/pip install --no-deps lerobot==0.6.1
lerobot-venv/bin/pip install -c constraints.txt "transformers==5.5.4" "draccus>=0.11.6,<0.12" \
  "einops>=0.8,<0.9" "gymnasium>=1.1.1,<2" "scipy>=1.14,<2" "termcolor>=2.4,<4" "kernels>=0.12,<0.13"

# The image's OpenBLAS supports at most 96 threads; the CPU reference corrupts its heap beyond that.
export OPENBLAS_NUM_THREADS=32 OMP_NUM_THREADS=32
TEST=tests/diffusion/models/pi05/test_pi05_parity.py
lerobot-venv/bin/python parity_split.py ref $TEST parity_out   # LeRobot float32 CPU/GPU, bfloat16 GPU
PYTHONPATH=. python parity_split.py omni $TEST parity_out      # vLLM-Omni, compares and writes parity.json
```

`parity_split.py` reuses the model constructors, dummy batch, fixed noise and
tolerances of `test_pi05_parity.py`.

Round trip and memory, per precision. Memory sampling starts before the server
so it also records the weight-loading peak; the serving peak is the maximum after
the server reports healthy:

```bash
while true; do rocm-smi -d <gpu> --showmeminfo vram --json | tail -n 1 >> vram_float32.jsonl; sleep 0.5; done &
# Start the server of the Serve section on port 8000, then wait for it.
until curl -sf http://127.0.0.1:8000/health > /dev/null; do sleep 5; done
PYTHONPATH=. python bench_client.py 8000 bench_float32.json float32
```

`bench_client.py` opens one websocket, sends synthetic 224×224 frames for the
first 1, 2 and 3 camera keys of `tests/helpers/runtime.py`, and records 3 warmup
then 30 timed round trips per camera count.
