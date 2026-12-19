# Alpamayo 2 Edge — H100

> NVIDIA Alpamayo 2 Edge driving policy: chain-of-thought reasoning and ego
> trajectory prediction from multi-camera video and a navigation instruction
> on one H100

## Summary

- Vendor: NVIDIA
- Model: `nvidia/Alpamayo2-Edge`
- Task: Ego trajectory prediction with chain-of-thought reasoning
- Mode: Offline inference (`Omni`) and online serving (OpenPI)
- Hardware: 1x NVIDIA H100 NVL 94 GB
- Maintainer: Community

## When to use this recipe

Use this recipe to predict a 6.4-second ego trajectory, together with the
model's driving reasoning, from two seconds of six-camera driving video, the
recent ego motion and a navigation instruction.

## Supported model contract

The policy runs as two stages on one GPU. Stage 0 decodes the Cosmos3-Edge
reasoning natively in vLLM and ends the request after `<|traj_future_start|>`
by forcing `<|traj_future_end|>` (token 135086, the deploy config's stop token).
Its KV cache is handed to stage 1, a diffusion stage that runs the
flow-matching action expert over it and returns the trajectory. Requests that
reach stage 1 within 20 ms of each other (`request_batch_max_wait_ms`) share
one expert batch.

| Item | Contract |
| --- | --- |
| Images | 22 frames with capture timestamps: 5 each for the front wide (1) and front tele (6) cameras at −2, −1, −0.5, −0.1 and 0 s, 3 each for the cross left (0), cross right (2), rear left (3) and rear right (5) cameras at −1, −0.1 and 0 s; resized to 163,840–196,608 pixels (front cameras) or 81,920–98,304 pixels (the others) |
| Navigation | One instruction, for example `Turn right in 30m` |
| Ego history | 20 poses at 10 Hz ending at t0, in the ego frame at t0: `ego_history_xyz` `(20, 3)`, `ego_history_rot` `(20, 3, 3)` |
| Output | Stage 0: the reasoning tokens. Stage 1: `actions`, `(64, 3)` ego positions at 10 Hz in the same frame |
| Deployment | BF16, TP=1, both stages on one GPU, eager expert ([`alpamayo2_edge.yaml`](../../vllm_omni/deploy/alpamayo2_edge.yaml)) |

## References

- Model card: <https://huggingface.co/nvidia/Alpamayo2-Edge> (license
  `openmdw-1.1`; validated at revision `b92b6aa3`)
- Reference implementation and data loader: <https://github.com/NVlabs/alpamayo2-edge>
  (commit `02f55a7`)
- Dataset: <https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles>
- Supported models table: [`docs/models/supported_models.md`](../../docs/models/supported_models.md)
- Reasoning stage: [`vllm_omni/model_executor/models/alpamayo2_edge`](../../vllm_omni/model_executor/models/alpamayo2_edge)
- Expert stage: [`vllm_omni/diffusion/models/alpamayo2_edge`](../../vllm_omni/diffusion/models/alpamayo2_edge)
- Tests: [`tests/model_executor/models/test_alpamayo2_edge.py`](../../tests/model_executor/models/test_alpamayo2_edge.py),
  [`tests/diffusion/models/alpamayo2_edge`](../../tests/diffusion/models/alpamayo2_edge),
  [`tests/e2e/offline_inference/test_alpamayo2_edge.py`](../../tests/e2e/offline_inference/test_alpamayo2_edge.py)

## Hardware

- Accelerator model and per-device memory: NVIDIA H100 NVL, 94 GB
- Number of devices: 1
- Device interconnect: not used (single GPU)
- Qualification scope: BF16, both stages on one GPU

## Software environment

- OS: Linux (x86_64)
- Python: 3.12
- Driver / runtime: CUDA 13.0
- vLLM version: 0.34.0
- vLLM-Omni version or commit: `main` at `f0e6d4ec7` or later

## Command

### Input data

The examples load one scene from the PhysicalAI-AV dataset with the
NVlabs/alpamayo2-edge loader, which streams the clip from Hugging Face (accept
the dataset terms and run `hf auth login` first) and decodes the 22 frames
before `t0_us`. The package pins its own PyTorch and Transformers versions;
install it without dependencies, since only its data loader is used:

```bash
pip install --no-deps git+https://github.com/NVlabs/alpamayo2-edge@02f55a7
pip install physical-ai-av
```

The example passes the navigation instruction directly. PhysicalAI-AV has one
for each `splits/challenging_scenarios.parquet` event in
`navigation/navigation.parquet`.

### Offline inference

Save as a script and run it with `python`. The engine starts its stages as
separate processes, so the code runs under `if __name__ == "__main__":`.

```python
from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset
from transformers import AutoTokenizer
from vllm import SamplingParams

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.alpamayo2_edge import Alpamayo2EdgeConfig
from vllm_omni.model_executor.models.alpamayo2_edge.processing import build_trajectory_prompt

MODEL = "nvidia/Alpamayo2-Edge"


def main() -> None:
    scene = load_physical_aiavdataset(
        "ea7bbd31-b7a5-4972-8dbd-7089e6b53de4", t0_us=4_000_000, nav_text="Turn right in 30m"
    )
    history_xyz = scene["ego_history_xyz"].reshape(20, 3)
    history_rot = scene["ego_history_rot"].reshape(20, 3, 3)

    config = Alpamayo2EdgeConfig.from_pretrained(MODEL)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    prompt = build_trajectory_prompt(
        tokenizer,
        config,
        frames=scene["image_frames"][:, 0],
        camera_indices=scene["camera_indices"].tolist(),
        timestamps_us=scene["absolute_timestamps"].tolist(),
        nav_text=scene["nav_text"][0],
        ego_history_xyz=history_xyz,
    )
    reasoning_params = SamplingParams(
        temperature=0.6,
        top_p=0.98,
        max_tokens=256,
        seed=42,
        detokenize=False,
        stop_token_ids=[config.traj_ids["future_end"]],
    )
    expert_params = OmniDiffusionSamplingParams(
        seed=42,
        num_inference_steps=10,
        extra_args={"robot_obs": {"ego_history_xyz": history_xyz.tolist(), "ego_history_rot": history_rot.tolist()}},
    )

    omni = Omni(model=MODEL)
    generated = omni.generate(prompt, [reasoning_params, expert_params], use_tqdm=False)
    outputs = {output.stage_id: output for output in generated}
    omni.close()
    print(tokenizer.decode(outputs[0].outputs[0].token_ids, skip_special_tokens=True))
    trajectory = outputs[1].multimodal_output["actions"]
    print(trajectory[-1])

    assert trajectory.shape == (64, 3) and trajectory.isfinite().all()


if __name__ == "__main__":
    main()
```

Each request returns one trajectory. To sample K trajectories, submit K
requests with different seeds; requests in flight decode together and share
expert batches.

### Online serving (OpenPI)

Start the server; the deploy config declares the OpenPI handshake and the
prompt builder ([OpenPI API](../../docs/serving/openpi_api.md)):

```bash
vllm serve nvidia/Alpamayo2-Edge --omni --port 8091
```

Send observations with `openpi-client`. It pins an older NumPy, so in an
environment with vLLM-Omni install it without dependencies:

```bash
pip install --no-deps openpi-client
pip install dm-tree msgpack websockets
```

The 22 full-size frames exceed the client's 16 MiB message limit, so resize
them to their camera's budget first; the server keeps their size. `seed`
applies to both stages.

```python
from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset
from openpi_client.websocket_client_policy import WebsocketClientPolicy

from vllm_omni.model_executor.models.alpamayo2_edge.processing import resize_frame

scene = load_physical_aiavdataset(
    "ea7bbd31-b7a5-4972-8dbd-7089e6b53de4", t0_us=4_000_000, nav_text="Turn right in 30m"
)
policy = WebsocketClientPolicy(host="ws://127.0.0.1:8091/v1/realtime/robot/openpi")
trajectory = policy.infer(
    {
        "image_frames": [
            resize_frame(frame, int(camera)).numpy()
            for frame, camera in zip(scene["image_frames"][:, 0], scene["camera_indices"])
        ],
        "camera_indices": scene["camera_indices"].numpy(),
        "image_timestamps_us": scene["absolute_timestamps"].numpy(),
        "nav_text": scene["nav_text"][0],
        "ego_history_xyz": scene["ego_history_xyz"].reshape(20, 3).numpy(),
        "ego_history_rot": scene["ego_history_rot"].reshape(20, 3, 3).numpy(),
        "seed": 42,
    }
)
print(trajectory.shape)
```

### Reasoning-stage compilation and CUDA graphs

By default, stage 0 allows vLLM to compile the reasoning model and capture
CUDA graphs for supported shapes. The trajectory expert (stage 1) stays
eager. Compilation and capture can increase startup time and memory use.
Small numerical differences can change sampled reasoning and trajectories
even with a fixed seed. Check trajectory quality on representative inputs.

For short runs or comparisons with the original eager configuration,
override stage 0 when starting the server.

```bash
vllm serve nvidia/Alpamayo2-Edge --omni --port 8091 \
  --stage-overrides '{"0": {"enforce_eager": true}}'
```

For offline inference, replace the `Omni` constructor in the example:

```python
omni = Omni(model=MODEL, stage_overrides={"0": {"enforce_eager": True}})
```

## Verification

The offline script ends with its check: one `(64, 3)` trajectory of finite
positions. The decoded reasoning is one short driving sentence, for example
"Decelerate to stop at the stop line for the red traffic light ahead.", or
`<NOMINAL>` when the model finds nothing that needs explaining, and the last
position is a plausible distance ahead of the ego vehicle for the scene
(meters, x forward).

### Qualification evidence

Bounded runs, not a benchmark:

- Checkpoint `nvidia/Alpamayo2-Edge` at revision `b92b6aa3`, BF16, the
  original eager configuration, both stages on 1x H100 NVL 94 GB (host CPU AMD EPYC
  7313P), vLLM 0.34.0, vLLM-Omni `main` at `f0e6d4ec7` plus this change.
- Workload: the first 24 events of PhysicalAI-AV
  `splits/challenging_scenarios.parquet`, loaded with the
  NVlabs/alpamayo2-edge loader, with the navigation instruction at t0 from
  `navigation/navigation.parquet`; 10 expert steps; greedy reasoning (top-k 1,
  seed 42), and six requests per event with temperature 0.6, top-p 0.98 and
  seeds that differ per event.
- Correctness against the NVlabs/alpamayo2-edge reference (`02f55a7`) on the
  same inputs and seeds: identical prompt token ids for all 24 events; greedy,
  20 of 24 reasonings identical, a median largest waypoint difference of 3 cm
  where the reasoning matches, and mean minADE 1.232 m against 1.231 m.
- Open loop on all 1,434 events of the same split, six requests per event:
  minADE₆ at 5 s 0.519 m against 0.527 m for the reference (paired
  difference −0.008 m, 95% bootstrap interval −0.020 to +0.004 m).
- Online (OpenPI) replies match offline results for the same observations and
  seeds within 1.2 cm.
- Timing, warm, from the `AsyncOmni.generate` call to the trajectory with the
  prompt already built (reference: the `predict` call), median over 23 events:

  | | per request | per event, six requests | peak GPU memory |
  | --- | --- | --- | --- |
  | reference, one at a time | 0.73 s | 4.23 s | 6.9 GiB |
  | vLLM-Omni, one at a time | 0.62 s | 3.54 s | 14.7 GiB |
  | vLLM-Omni, six submitted together | 0.82 s | 1.16 s | 19.0 GiB |

  vLLM-Omni's memory includes stage 0's 4.5 GiB KV cache.
- These measurements used eager execution in both stages. Timing depends on the host
  CPU as well as the GPU.

## Notes

- Memory usage: about 5 GiB of BF16 weights for stage 0 plus a 4.5 GiB KV
  cache (`kv_cache_memory_bytes`), enough for six full-length sequences; stage 1
  uses the rest of the GPU for the expert and the prefixes of its current batch.
  Both stages share one GPU, so stage 0 needs this fixed budget: without it, vLLM
  gives stage 0's KV cache all free memory and stage 1 runs out. On a smaller GPU,
  `kv_cache_memory_bytes: 805306368` (one full-length sequence) peaks at about
  11 GiB one request at a time and 16 GiB with six candidates of one event
  submitted together; reasoning matches the 4.5 GiB setting in 24/24 greedy and
  144/144 sampled requests one at a time, 143/144 with six submitted together. Stage 0's `max_model_len: 6144`
  fits the 22 frames plus the reasoning.
- KV handoff: the deploy config uses `NixlConnector`, which moves each
  request's KV prefix (about 0.4 GB for 3.4k tokens) GPU to GPU with UCX's
  CUDA IPC transport. It sets `UCX_CUDA_IPC_ENABLE_GET_ZCOPY=y` for both
  stages; without it UCX falls back to TCP on GPUs without NVLink, and each
  handoff becomes far slower. NIXL with its UCX backend is required; the
  vLLM-Omni CUDA image includes it, otherwise install it with `pip install nixl`.
- The expert integrates the trajectory along the course (the rear axle's
  direction of travel) and returns positions only; the reference's decoded
  rotations are not returned.
- Known limitations: free-form visual question answering of the reference
  implementation is not served by this deploy config.

## Supported features

| Feature | Status | Guide |
| --- | --- | --- |
| Offline inference | Supported | This recipe |
| Online serving | Supported (OpenPI) | [OpenPI API](../../docs/serving/openpi_api.md) |
| Tensor parallelism | Not supported (TP=1) | [Stage configs](../../docs/configuration/stage_configs.md) |
| CUDA graphs | Stage 0 only, for supported shapes | [Stage configs](../../docs/configuration/stage_configs.md) |
| Quantization | Not supported (BF16) | [Quantization](../../docs/user_guide/quantization/overview.md) |
