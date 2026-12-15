# Cosmos3-Edge action streaming

## Scope and prerequisites

Use the action policy service to execute ready actions while the worker continues
sampling the rest of a chunk. HAS publishes completed action positions after their
Euler update. Every request completes ten sampling steps and returns sixteen
10-dimensional actions. Video selection controls decoding and delivery only.

This recipe requires a converted Cosmos3-Edge checkpoint trained for the LIBERO
policy profile and matching action normalization statistics. The general-purpose
`nvidia/Cosmos3-Edge` checkpoint alone does not establish LIBERO task performance.
Obtain the trained checkpoint and record its immutable identity separately.

Install the inference runtime using the project's [Ascend installation guide](../../docs/getting_started/installation/npu.md).
Use matching vLLM, vLLM-Ascend and vLLM-Omni versions and load the CANN environment
before starting the worker. Record the actual package and driver versions alongside
the checkpoint hashes and the exact source revision for each run.

Install the lightweight client in its own Python 3.10–3.12 environment:

```bash
python -m pip install ./plugins/cosmos3_client
```

The client requires NumPy, Pillow, pybase64, requests and urllib3. Neither the
client nor the policy service requires a simulator or simulation assets.

## Start the worker

Run these commands from a checkout containing the model and policy service.
Choose a free NPU visible in the current host or container; device numbering is
relative to that environment.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export COSMOS3_MODEL=/path/to/converted/libero/checkpoint
export COSMOS3_STRICT_PRECISION=1
export VLLM_OMNI_COSMOS3_ACTION_CALLBACK_BASE_URL=http://127.0.0.1:8101

python -m vllm_omni.entrypoints.cli.main serve "$COSMOS3_MODEL" \
  --omni --host 127.0.0.1 --port 8100 --init-timeout 900 \
  --no-guardrails --dtype float32 --enforce-eager \
  --diffusion-attention-backend TORCH_SDPA
```

The callback origin is trusted worker startup configuration. It must reach the
policy service, including when the processes run in different network namespaces.
The public request supplies only a request-scoped token, never a destination URL.

## Start the policy service

In a second terminal with the same inference environment, wait for
`http://127.0.0.1:8100/v1/models` to become available, then run:

```bash
python -m vllm_omni.entrypoints.cosmos3.policy_server \
  --vllm-base-url http://127.0.0.1:8100 \
  --host 127.0.0.1 --port 8101 \
  --action-time-schedule has_euler --flow-shift 1 --seed 0
```

The packaged statistics describe LIBERO frame-wise relative actions with 6D
rotation. Use `--action-stats-path /path/to/matching/statistics.json` when the
checkpoint requires different quantiles in the same supported format. Do not
apply action denormalization again in the client.

Check the effective configuration before sending observations:

```bash
curl --fail http://127.0.0.1:8101/info
```

The service exposes synchronous `/predict` and `/predict_batch`, and streaming
`/predict_stream` and `/predict_batch_stream` on the same model and HAS schedule.
For a delivery comparison, keep that service unchanged and select the endpoint
in the client. `--disable-streaming` is available for a synchronous-only service;
`--action-time-schedule constant_euler` selects a different sampling algorithm
and therefore is not a delivery-only comparison.

## Send an observation

Use the same checkpoint-compatible observation and prompt for both modes:

```bash
vllm-omni-cosmos3-client --server-url http://127.0.0.1:8101 \
  --image observation.png --prompt 'pick up the object'

vllm-omni-cosmos3-client --server-url http://127.0.0.1:8101 \
  --image observation.png --prompt 'pick up the object' --stream
```

The CLI sends one image. For a checkpoint trained on multiple views, use
`ActionEnvironmentClient` with a list of RGB image arrays in the training camera
order. The client resizes each view before concatenating them; do not feed a
pre-concatenated multi-view image through the single-image CLI and expect the same
preprocessing. Apply the checkpoint's required camera orientation in the caller.

A partial event contains action indices and completed physical action rows; the
final event contains the complete chunk. Each row has three translation values,
six rotation values and one gripper value. A LIBERO consumer converts the 6D
rotation to its controller representation and maps the gripper convention before
stepping the environment. It must not treat these rows as already-converted
seven-dimensional simulator commands.

The streaming client checks finite 16×10 results, indices, duplicates, missing
actions, partial/final agreement and terminal-event ordering. Synchronous client
methods return the decoded response; consumers must validate its action shape
and finite values before execution. Streaming callbacks run on
the receiving thread. Keep callbacks short and pass ready actions to the control
loop so execution can overlap inference. See the [client API](../../plugins/cosmos3_client/README.md)
and [service contract](../../docs/serving/cosmos3_action_streaming.md) for single
and batched interfaces. The worker publishes through a single ordered sender.
An error or missing final event invalidates the stream. Stop consuming it and
do not retry actions that were already executed.

## Diagnostics and verification

Timing is disabled by default. To collect worker stages for a diagnostic run,
set these variables before starting the worker:

```bash
export COSMOS3_EXECUTION_TIMING=1
export COSMOS3_WORKER_TIMELINE=/path/to/new/output/worker_timeline.jsonl
```

Sampler timing adds device synchronization at its measurement boundaries. Use the
same timing configuration in both comparison arms. Under `performance.worker_metrics`,
`policy_infer_ms` ends before final callback verification and `callback_drain_ms`
reports the remaining wait for a streaming job. The HTTP response's top-level
`policy_timing.infer_ms` remains the full policy call, including that wait. See the
[action inference contract](../../docs/design/feature/cosmos3_action_inference.md).

The core contains a manual real-weight verification runner. Before running it,
stop the policy service and restart the worker with callback origin
`http://127.0.0.1:8102`; the runner owns that loopback receiver. With execution
timing enabled, matching checkpoint files, Pillow, NumPy, requests and PyAV:

```bash
python tests/e2e/online_serving/cosmos3/full_chunk_real_weights.py \
  --worker-url http://127.0.0.1:8100 --model "$COSMOS3_MODEL" \
  --input observation.png --output /path/to/new/output/functional \
  --revision "$(git rev-parse HEAD)" --callback-port 8102 \
  --worker-timeline /path/to/new/output/worker_timeline.jsonl \
  --checkpoint-root "$COSMOS3_MODEL"
```

This retains the input, four video/callback combinations, returned actions,
indexed callback traces, generated videos and checkpoint hashes. It checks full
sampling and output agreement. Its fixed prompt and resized test image make it
a functional check, not a closed-loop task-success or performance benchmark.

## External evaluation

LIBERO, remote rendering, machine-specific environment locks and rollout reports
belong to a separate evaluation environment. The inference service above can be
used by that evaluator without adding its assets or dependencies to the client.
Use the [LIBERO project](https://github.com/Lifelong-Robot-Learning/LIBERO) for
simulator installation and task data. Reproducing an adapted historical experiment
also requires its recorded adapter and resource revision; installing an arbitrary
LIBERO version does not reproduce those results.

Keep raw benchmark logs, action trajectories, videos and result JSON in linked PR
artifacts. Report the exact source and checkpoint identities, workload, seed,
initial states, horizon, sampling steps, warm-up and repetitions. A controlled
streaming comparison holds those settings and the HAS schedule fixed and varies
only delivery/execution mode. Publish failed episodes and partial-window counts
alongside latency and throughput; a local test summary is not upstream CI evidence.
