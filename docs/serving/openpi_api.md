# OpenPI Robot Policy WebSocket API

Use `WS /v1/realtime/robot/openpi` for low-latency robot-policy inference with
OpenPI-compatible clients. A persistent WebSocket carries observations to the
loaded policy model and returns action arrays.

Despite the `/realtime` prefix, this endpoint does not use the OpenAI Realtime
event schema. It uses binary MessagePack frames with NumPy extensions.

## Availability

The endpoint is available only when the loaded diffusion policy configuration
contains `policy_server_config`. The server sends that model-specific
configuration to the client as the first binary frame.

For example, DreamZero declares:

```yaml
policy_server_config:
  image_resolution: [180, 320]
  n_external_cameras: 2
  needs_wrist_camera: true
  needs_stereo_camera: false
  needs_session_id: true
  action_space: joint_position
  action_horizon: 24
  action_dim: 8
```

Without this configuration, the WebSocket returns `Robot policy not available`
and closes.

### Multi-stage policies

A policy can run as several stages, for example an autoregressive stage that
reasons before a diffusion stage that acts. The diffusion stage declares
`policy_server_config` as above and receives the observation; every other
stage gets its deploy `default_sampling_params`, and an observation `seed`
applies to all stages. The reply is the actions of the stage that returns
them.

An inference message can ask for several samples with
`"sampling_params": {"n": <int>}`, which sets the first stage's `n`. It
needs a policy whose first stage sends one KV cache per sample
(`omni_kv_config["per_sample_kv"]`, for example Alpamayo 2 Super); the reply
then stacks one action chunk per sample along a new leading axis, and sample
i uses seed `seed + i`. Other policies reject `n > 1`.

When the first stage needs a prompt built from the observation (token ids,
images), the diffusion stage's `model_config` also names
`openpi_prompt_builder`, a class following the `OpenPIPromptBuilder` protocol
in `vllm_omni/entrypoints/openpi/serving.py`. It is constructed with the
engine's vLLM `ModelConfig` and the `policy_server_config` values, and its
`build_prompt(obs)` returns the first stage's prompt. It is not sent to
clients. In the deploy config:

```yaml
stages:
  - stage_id: 1  # the diffusion stage
    model_config:
      policy_server_config:
        action_horizon: 64
        # ...
      openpi_prompt_builder: my_package.policy.MyOpenPIPrompt
```

## DreamZero Quick Start

Start the bundled DreamZero deployment:

```bash
vllm serve GEAR-Dreams/DreamZero-DROID --omni --port 8091 \
  --served-model-name dreamzero-droid \
  --deploy-config vllm_omni/deploy/dreamzero_tp1_cfg2.yaml \
  --enforce-eager --disable-log-stats
```

Install the optional client dependencies, download the sample camera inputs,
and run the client:

```bash
pip install openpi-client websockets opencv-python-headless

hf download YangshenDeng/vllm-omni-dreamzero-assets \
  --repo-type dataset \
  --local-dir outputs/dreamzero/assets

python examples/online_serving/dreamzero/openpi_client.py \
  --host 127.0.0.1 \
  --port 8091 \
  --video-dir outputs/dreamzero/assets
```

## FastWAM Quick Start

Serve CAE-FastWAM for LIBERO (one GPU, bfloat16):

```bash
vllm serve amd/CAE-FastWAM --omni --port 8091 \
  --deploy-config vllm_omni/deploy/cae_fastwam_libero.yaml
```

The handshake advertises two 224x224 cameras and a `[32, 7]` action chunk.
Observations use the OpenPI LIBERO client keys plus `task_suite`, which selects
CAE-FastWAM's per-suite normalisation statistics and action-codec embedding.
CAE-FastWAM rejects a request without `task_suite`, because the stock OpenPI
LIBERO client does not send it and the wrong suite gives wrong actions without
any error. To serve one suite to an unmodified client, pin it with
`model_config.task_suite` in the deploy config:

```python
import numpy as np
from openpi_client import websocket_client_policy

policy = websocket_client_policy.WebsocketClientPolicy(
    host="ws://127.0.0.1:8091/v1/realtime/robot/openpi"
)
actions = policy.infer({
    "observation/image": agentview,          # uint8 HxWx3, rotated upright
    "observation/wrist_image": wrist,        # uint8 HxWx3, rotated upright
    "observation/state": state,              # float32 [8]: eef pos, axis-angle, gripper qpos
    "prompt": "put the bowl on the plate",
    "task_suite": "libero_goal",             # required unless the deploy config pins a suite
    "seed": 42,                              # optional; deploy default 42
})  # float32 [32, 7]; LIBERO gripper convention (+1 close, -1 open)
```

See the [CAE-FastWAM recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/AMD/CAE-FastWAM-MI355X.md)
for the full contract.

## Protocol

The connection is request-response after an initial server handshake:

```text
connect
  <- msgpack(policy_server_config)

infer
  -> msgpack({"endpoint": "infer", "session_id": "...", "seed": <optional int>, ...observation})
  <- msgpack(ndarray | dict[str, ndarray])

reset
  -> msgpack({"endpoint": "reset"})
  <- msgpack({"status": "reset successful"})
```

If `endpoint` is omitted, the server treats the message as `infer`. Each
inference message produces one action response after the engine request
completes; action tokens or intermediate tensors are not streamed. Wait for
each reply before sending another request; pipelining closes the socket with
code 1008.

NumPy arrays use the marker format implemented by `openpi-client`. The server
also accepts the legacy vLLM NumPy marker representation on input. JSON text
frames are not observation messages.

## Sessions and Reset

- The API layer's current-session and first-call counters are scoped to each
  WebSocket connection.
- `session_id` identifies model-side state across observations on that
  connection. If omitted, it defaults to `default`.
- The first inference for a session is sent to the model with `reset=true`.
- Changing `session_id`, or sending the `reset` command, causes the next
  inference to start with `reset=true`.
- The policy pipeline owns observation transforms and persistent model state,
  normally keyed by `session_id`; the API layer forwards the raw observation
  dictionary.
- An optional integer `seed` in an inference message becomes the engine
  request's `sampling_params.seed`. A policy whose sampling consumes the
  request generator or seed (GR00T-N1.7, FastWAM) returns the same action chunk for the same
  observation and seed. If omitted, the stage's deploy
  `default_sampling_params.seed` applies; without one, the engine assigns a
  random per-request seed. The FastWAM deploy configs set `seed: 42` (the
  reference LIBERO evaluator's seed), so unseeded FastWAM requests use the
  same noise. "Same chunk" holds up to run-to-run GPU kernel variation (for
  FastWAM on ROCm, one non-deterministic convolution in the Wan VAE encoder;
  bitwise with `torch.use_deterministic_algorithms(True)`, which on ROCm needs
  `MIOPEN_DEBUG_CONV_DIRECT` and `MIOPEN_DEBUG_CONV_GEMM` unset; the
  `vllm/vllm-openai-rocm:v0.34.0` image sets both to 0). The API layer
  consumes `seed`; it is not forwarded inside the observation.

## Limits and Errors

- Maximum inbound payload size is 64 MiB. For robot-policy servers, the
  WebSocket transport defaults to the same limit so camera-history messages
  above 16 MiB reach the handler. Explicit server transport limits are preserved.
- The server closes an idle connection after 30 seconds.
- Invalid binary input returns a MessagePack
  `{"type":"error","message":"Invalid request payload"}` response.
- Inference failures return a generic `Internal inference error` without
  exposing an internal traceback.
- Unsupported NumPy object, structured, and complex dtypes are rejected.
- Decoding runs off the event loop, with bounded container lengths and total elements.
- A configured `openpi_prompt_builder` that cannot be imported fails server
  startup with an error naming the setting.

Observation keys, camera layout, state tensors, and action shapes are defined
by the loaded policy rather than by this transport. Read the handshake before
constructing observations. See the [DreamZero example](https://github.com/vllm-project/vllm-omni/tree/main/examples/online_serving/dreamzero)
for a complete OpenPI client and DROID simulation loop.

## Robot Policy Contract (Phase 1)

This contract implements the minimum serving boundary proposed in
[RFC #6069](https://github.com/vllm-project/vllm-omni/issues/6069). The optional
capability and output checks below refine that proposal; they do not require
existing policies to advertise new fields.

### Ownership and requests

Shared serving code owns transport, action discovery, and output validation.
Model pipelines own observation processing, prompts, action generation,
decoding, normalization, and session state. No universal VLA model class or
additional robot endpoint is required.

The semantic request consists of an instruction, camera observations, optional
robot state, optional session identity/reset, and model-specific extensions.
These describe the request rather than prescribe literal wire keys: a policy
may use `prompt`, `images`, or named observation fields. Serving continues to
forward the raw observation dictionary after consuming transport fields.
Reset follows the existing command/first-inference behavior described above;
this contract does not introduce a new reset field or session lifecycle.

### Static capabilities and dynamic metadata

`policy_server_config` is the connection-level capability advertisement. It
can declare the output layout and action semantics known for the loaded policy:

| Field | Meaning and validation when supplied |
| --- | --- |
| `action_horizon` | Fixed number of steps in each returned chunk; must equal actual H. Existing pi0 and GR00T declarations retain this meaning. |
| `max_action_horizon` | Optional upper bound on H; actual H may be smaller. A fixed horizon cannot exceed this bound. |
| `default_action_horizon` | Informational default; does not impose equality on an output. |
| `action_dim` | Final dimension D of a dense action array or the sole array in a single-key action dictionary, after model postprocessing. |
| `action_keys` | Exact set of named action components for dictionary output; order is not significant. |
| `action_space` | Model-defined, non-empty semantic label. If repeated in output metadata, the labels must agree. |

`max_action_horizon` and `default_action_horizon` are optional extensions in this
Phase 1 contract, not required fields from the RFC. Missing shape capabilities
do not cause serving to invent a horizon or dimension. Configured capabilities
should agree with the loaded checkpoint. The model loaders for GR00T, π0,
π0.5, Praxis-1 and DreamZero check advertised capabilities against the resolved
model configuration. Serving checks actual outputs against the advertised
constraints, but cannot establish that a configuration describes the checkpoint
correctly before inference.

Control interval/frequency may also be advertised as policy-specific
capabilities. Phase 1 does not require them, infer them from H, or define an
execution scheduler. Their units and semantics must be documented by the
policy. A generated chunk's horizon is distinct from how many steps a client
chooses to execute before observing and replanning.

Static capability types and consistency are checked when the serving layer is
initialized, so invalid configuration fails before requests are accepted.
Checks that require actual action arrays or per-inference metadata run on each
output.

Per-inference metadata describes the actual generated output:

| `metadata.actions` field | Meaning and validation when supplied |
| --- | --- |
| `horizon` | Actual returned H, a positive integer. |
| `action_dim` | Actual output D for dense or single-key actions, a positive integer. |
| `valid_steps` | Number of valid steps from the start of the chunk; integer in [0, H]. Does not prescribe how many steps to execute. |
| `action_space` | Optional repeated semantic label, checked against the handshake. |

Scalar `action_dim` applies to dense actions and to the sole array in a
single-key action dictionary, regardless of the key's name. For example,
a policy returning `{"default": actions}` with an array of shape `[1, 30, 80]`
can advertise `action_dim: 80` without unwrapping the dictionary.
Configured `action_keys`, when present, must still match exactly; a missing
component is not accepted just because only one key remains.

Multiple named components can have different dimensions. Scalar `action_dim`
is rejected for multi-key output, even when all components have the same D;
it is not interpreted as each component's dimension or their sum. Phase 1
uses `action_keys` and leaves a per-key dimension schema for future work.
Metadata fields `raw_action_dim`, `action_mode`,
`domain_id`, and unknown model extensions remain preserved by the formatter.
In particular, a raw model dimension need not equal the final action dimension.

### Pipeline output and formatter boundary

A policy postprocessor can produce the existing diffusion envelope:

```python
{
    "payload": {"actions": actions},
    "metadata": {
        "actions": {
            "horizon": 4,
            "action_dim": 3,  # dense or single-key actions
            "valid_steps": 4,
            "raw_action_dim": 32,
            "action_mode": "policy",
        }
    },
}
```

After formatter normalization, serving reads
`multimodal_output["actions"]` and optional
`multimodal_output["metadata"]["actions"]`. Legacy pipeline outputs such as
`DiffusionOutput(output={"actions": actions})` remain supported. Attach new
metadata through the envelope at the postprocess boundary, rather than assuming
a legacy payload dictionary has envelope semantics.

Dense chunks have layout `[H, D]` or `[B, H, D]`. Dictionary values use the same
layouts with independently sized D for each component. All named components
must share leading dimensions, including batch size when present. Serving
preserves batch dimensions: pi0 uses `[H, D]`, while GR00T retains `[B, H, D_k]`.
No automatic squeeze, flatten, or concatenation is performed. Historical dense
vectors remain accepted only when no explicit shape contract is supplied.

Serving converts action values to float32 as before, then rejects empty arrays,
empty dictionaries, non-finite values, unsupported layouts, inconsistent named
chunks, and contradictions with advertised capabilities or output metadata.
Optional integer fields reject booleans and floating-point values. Missing
metadata is accepted; supplied metadata groups must be mappings. Contract
failures use the existing generic inference error response.

### Compatibility and validation limits

The handshake and inference response remain unchanged:
`policy_server_config` first, then an ndarray or dictionary of ndarrays for each
inference. Output metadata is available internally for validation and in the
formatted engine result; the OpenPI response does not transmit it. Consequently,
clients cannot use dynamic `valid_steps` from this response, and serving neither
truncates nor executes a chunk. Policies requiring clients to consume dynamic
metadata need a separately negotiated protocol extension.

Phase 1 validation covers synthetic dense and named policy envelopes through
the formatter and OpenPI extraction, legacy outputs without metadata, and
invalid shape/metadata cases. These checks establish output consistency, not
policy accuracy, physical units, robot safety, closed-loop performance, or
model inference parity. Engine scheduling, offline endpoint integration, and
model-specific realtime backends remain outside this change.

The server namespaces client session IDs by WebSocket connection. Omitting
`session_id` reuses the current episode, or starts a connection-private default
episode if none exists. Reset and disconnect release that connection's owned worker sessions
when the policy declares `supports_close_session`; other adapters use their
existing session-drop hook. Reconnect with a fresh episode rather than resuming
state from another socket. Policies using worker-owned sessions require one
stage and one replica until replica affinity is supported.
