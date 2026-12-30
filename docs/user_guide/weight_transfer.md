# Weight Transfer for RL Training

Weight transfer enables dynamic model weight updates during inference without restarting the engine. This is essential for Reinforcement Learning from Human Feedback (RLHF) and other RL-based training workflows that require frequent weight updates.

## Overview

Traditional approaches restart the inference engine for each weight update, causing significant overhead from model reloading and GPU initialization. vLLM-Omni's weight transfer feature enables in-place weight updates through a four-phase protocol aligned with upstream vLLM, across the pipeline's AR and diffusion stages.

## Configuration

Weight transfer is **opt-in**. Enable it with the pipeline-wide `weight_transfer_config` deploy field (or the `--weight-transfer-config` CLI flag, inherited from upstream vLLM `EngineArgs`):

```yaml
# deploy override
weight_transfer_config:
  backend: ipc
```

Restrict it to specific stages with a stage-level override; lifecycle RPCs are then routed only to the stages where the feature is enabled:

```yaml
stages:
  - stage_id: 0
    # Stage 0 is not configured; it will not receive weight-transfer RPCs
  - stage_id: 1
    weight_transfer_config:
      backend: ipc
```

### Supported transports

Omni uses upstream vLLM's engine factory and payload formats. AR stages retain
upstream backend support (`ipc`, `nccl`, and `sparse_nccl`). The diffusion path
validated here is unquantized Qwen-Image using `ipc` and upstream layerwise reload.
No separate apply-strategy setting is required.

CUDA IPC handles contain serialized Python objects. For HTTP IPC updates and
Python IPC updates to AR stages (including `omni_lora_ipc`), set
`VLLM_ALLOW_INSECURE_SERIALIZATION=1` before creating the client and engine so
the engine-core RPC can carry these handles. Use this opt-in only with trusted
trainers and restrict access to weight-transfer endpoints; it permits
pickle-based deserialization. The in-process diffusion path does not cross this
AR RPC boundary.

Other diffusion pipelines must explicitly enable `supports_weight_reload` after
validating their loading contract. See the [design document](../design/feature/weight_transfer.md#diffusion-loading-contract).

## Usage

### Trainer-side engine (recommended)

Payloads are backend-specific and are built by the trainer-side engines in upstream vLLM (`vllm.distributed.weight_transfer`). Do not hand-craft them:

```python
from vllm.distributed.weight_transfer.base import ModuleSource
from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient
from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory
from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo

client = HTTPVLLMWeightSyncClient(base_url="http://localhost:8000")
trainer_engine = WeightTransferTrainerFactory.trainer_init(
    IPCTrainerInitInfo(rank=0, packed=False),  # rank 0 is the sender
    client=client,
    source=ModuleSource(training_model),
)

# Each call drives the full round trip on the serving side:
# start_weight_update -> update_weights -> finish_weight_update
trainer_engine.send_weights()
```

In the upstream trainer API, `trainer_init` performs the HTTP init handshake (e.g. `{"init_info": {"packed": false}}` for IPC), and `send_weights` ships one payload per parameter chunk with CUDA IPC handles.

### HTTP API (what the server exposes)

The server mounts these routes only when weight transfer is enabled.
Use a single API server (`--api-server-count 1`). Startup rejects multiple API
servers because the session owner and committed version live in one frontend.

```text
POST /init_weight_transfer_engine   {"init_info": <backend handshake>}
POST /start_weight_update
POST /update_weights                {"update_info": <backend payload>}
POST /finish_weight_update
POST /abort_weight_update
GET  /get_weight_version
```

Pause and drain generation before starting. For a named update, send
`{"update_id": "A"}` to start. Include `"update_id": "A"` inside
`update_info` on **every** chunk. Send
`{"update_id": "A", "weight_version": "18"}` to finish. Use a fresh ID for
each attempt. Use the same ID to abort. A delayed start with an aborted
ID returns HTTP 409. Anonymous clients can omit the ID throughout.
Serialize chunks and avoid retrying an unacknowledged chunk.

Send one JSON object in `update_info`. Omni does not accept the per-rank
list of payloads supported by some vLLM workers.

Choose a fresh version for each publication, including anonymous updates.
The initial version and all previously published versions are reserved for
the lifetime of the frontend. If finish returns HTTP 409 for a reused version,
keep generation paused. Retry finish with a fresh version for the same active
session or abort and check recovery status. Do not resend the chunks.

If no acknowledged IPC chunk named a tensor, finish also returns HTTP 409.
Changing the version alone cannot resolve this conflict. Keep generation
paused and send the intended tensors in the same session, then retry finish.
Alternatively, abort and check readiness. A packed continuation can omit
new names when it carries more bytes of a previously named tensor.

After a lost HTTP response, query `GET /get_weight_version`. Check both the
committed `weight_version` and `inference_ready` before resuming. A conflict
returns HTTP 409. If `requires_recovery` is true, generation and new updates are
blocked. Recreate the rollout from a known checkpoint and verify the version
before dispatching more work. An abort cannot undo a partial dense write.

The `init_info` / `update_info` bodies are opaque to the HTTP layer; their schema is defined by the chosen backend (see `IPCWeightTransferInitInfo` / `IPCWeightTransferUpdateInfo` in upstream vLLM for the IPC shapes). Use the trainer-side engines above to produce them.

When weight transfer is enabled, Omni handles these routes even in vLLM
developer mode. The upstream weight checker, draft update, version setter
and transfer shutdown routes are disabled because they bypass the session.
`GET /weight_info` reports the committed version. Use
`GET /get_weight_version` to check readiness as well. Both generation and
stage-by-stage `/v1/run` requests are blocked during updates and recovery.
A missing replica at start returns HTTP 503 before any worker is contacted.
If the engine is still ready, retry start once the replica is available.

### Python API (orchestrator level)

`AsyncOmni` exposes the same four phases for in-process use (tests, colocated rollouts):

```python
engine = AsyncOmni(
    model="path/to/model",
    weight_transfer_config={"backend": "ipc"},
)
await engine.init_weight_transfer_engine({"packed": False})  # IPC handshake
await engine.start_weight_update()
await engine.update_weights(update_info)   # backend payload, as above
await engine.finish_weight_update()
version = await engine.get_weight_version()
```

## Error Semantics

- Lifecycle calls fan out to every stage with weight transfer enabled and **fail if any stage reports an error** — a failed HTTP call means the round failed, it never silently succeeds.
- Each worker enforces the protocol state machine: `update_weights` before `start_weight_update`, or a second `start_weight_update` without `finish_weight_update`, are rejected.
- Dense updates are not transactional. A failed update can leave partial values or meta tensors. Recreate the rollout after failure; resetting the update target does not restore the old weights.

## Engine-side LoRA merge

The experimental `omni_lora_ipc` backend accepts adapter-only updates and merges
them into live dense weights at `finish_weight_update`. Generate requests without
a `LoRARequest`. Runtime LoRA remains the default.

For an unquantized Qwen-Image diffusion stage:

```yaml
lora_application: merged
weight_transfer_config:
  backend: omni_lora_ipc
```

For the Qwen3-Omni thinker, configure only the trainable AR stage:

```yaml
stages:
  - stage_id: 0
    enable_lora: false
    weight_transfer_config:
      backend: omni_lora_ipc
```

AR merge supports ordinary linear projections, including separate q/k/v and
gate/up factors mapped into fused weights. Expert-routed MoE adapters and
quantized target layers are rejected. Do not set `enable_lora` for AR merged mode;
it uses the dense graph and has no Punica adapter slots in the forward.

Initialize IPC normally. Build tensor payloads with upstream's IPC trainer, then
attach adapter metadata to each chunk before calling the existing client's
`update_weights` method:

```python
update_info = {
    **ipc_update_info,
    "peft_config": peft_config,
    "lora_int_id": 1,
}
client.update_weights(update_info)
```

`ipc_update_info` is the upstream-produced IPC payload; `peft_config` is the
adapter's PEFT configuration. Send checkpoint-layout named A/B tensors, not full
merged model weights or already TP-sharded factors. Repeat the same configuration
and ID on every chunk. The native in-process representation is
`vllm_omni.lora.request.TensorLoRARequest` (`lora_tensors`, `peft_config`).
`add_lora` remains the runtime-adapter API; hot merged updates use the session.

Pause generation before start and resume only after finish succeeds. After a
malformed adapter update, check `GET /get_weight_version`. If `requires_recovery`
is true, recreate the rollout engine from a known checkpoint. Retry with a
new session only when the engine reports `inference_ready`. Configure one
trainable stage per session. There is no atomic transaction spanning multiple
stage engines. A chunk without
`peft_config` starts a full-base session and discards the old adapter bank.

The bank consumes an extra copy of targeted weights, with further temporary
copies during commit. GPU graph replay, actor/rollout numerical correlation,
Qwen-Image TP4 peak memory, and end-to-end step-time measurements are required
before production training. No speedup is claimed without these measurements.

Run the CPU regressions in a vLLM development environment:

```bash
pytest tests/diffusion/lora/test_merged_weights.py tests/diffusion/lora/test_merged_manager.py tests/diffusion/lora/test_merged_weight_transfer.py tests/model_executor/test_merged_lora.py -m 'core_model and cpu'
```

Run the graph-storage check on a supported CUDA/ROCm device:

```bash
pytest tests/diffusion/lora/test_merged_lora_graph.py -m core_model
```

## Policy rollout

`vllm_omni/deploy/pi05.yaml` defaults to mixed BF16. For RLinf OpenPI checkpoints without
`config.json`, the vision encoder and action expert use BF16, while action projections,
denoising states and transition log probabilities remain FP32. Set the top-level
`dtype: float32` for full-precision inference.

For BF16 same-chain log-probability replay, set `pytorch_numerics=True` on the RLinf
actor and match the SigLIP attention backend and batch width on both sides.
In the π0.5 stage's `model_config`, choose the switch that matches the **actor's**
`torch_compile` setting, independently of server compilation:

- Eager actor: `rlinf_eager_replay: true`.
- Compiled actor: `rlinf_compiled_replay: true`.

Both switches default to `false` and are mutually exclusive.

On a server running π0.5, check `GET /v1/rl/capabilities` for `raw_batch` (multiple raw observations), `train_trace`,
`weight_reload`, and the current `weight_version`. Pass the version expected
by the trainer to `POST /v1/realtime/batch_step`. This JSON example uses
synthetic, preprocessed inputs for a three-camera checkpoint:

```python
import numpy as np
import requests

url = "http://localhost:8000"
caps = requests.get(f"{url}/v1/rl/capabilities").json()
assert caps["train_trace"]
response = requests.post(f"{url}/v1/realtime/batch_step", json={
    "expected_policy_version": caps["weight_version"],
    "item_ids": ["left", "right"],
    "batched_response": True,
    "return_trajectory_latents": True,
    "num_inference_steps": 5,
    "preprocessed_inputs": {
        "images": [np.zeros((2, 3, 224, 224)).tolist() for _ in range(3)],
        "image_masks": [[True, True], [True, True], [False, False]],
        "lang_tokens": [[1, 2], [1, 2]],
        "lang_masks": [[True, True], [True, True]],
        "sigmas": [0, 0, 0.3, 0, 0],
    },
})
response.raise_for_status()
batch = response.json()
assert batch["actual_policy_version"] == caps["weight_version"]
```

Rows follow `item_ids` order. For batch size B, S steps, action horizon H and
action dimension D, the batched shapes are:

- `sigmas`: [S] or [B, S]. Optional `step_noises` requires `sigmas` and is step-first: [S, B, H, D].
- `chains`: [B, S+1, H, D], from initial noise to `model_actions`.
- `transition_logprobs`: [B, S, H, D]. Deterministic steps (zero sigma) use `0` as a placeholder.

With preprocessed inputs, `actions` is also in model space. For raw π0.5 `items` with `robot_obs`, `actions` includes
postprocessing. Use `application/msgpack` for binary tensor transport.

A stale version returns HTTP 409. If a failed update leaves the engine in
`requires_recovery`, inference returns HTTP 503. Recreate the engine with
known weights before resuming rollouts.

## Limitations

- Pause generation while updating weights. Resume only after every selected stage finishes successfully.
- Send complete weights for each updated layer, including all fused parameter shards. Untouched layers may be omitted.
- Diffusion quantization, HSDP, inference weight offloading, and diffusion cache acceleration are not supported with this reload path yet.
- IPC requires same-node CUDA IPC access and a compatible trainer/receiver GPU topology. HTTP control does not remove that requirement.
- Diffusion NCCL and sparse updates require separate validation; the Qwen-Image RL tests cover IPC.

## See Also

- [Design RFC](../design/feature/weight_transfer.md) - Architecture and design rationale
- [Pipeline Configuration](../configuration/stage_configs.md) - Deploy configuration reference
- Upstream vLLM `vllm/distributed/weight_transfer/` - engine and payload reference
