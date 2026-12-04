# Cosmos3-Edge on Ascend 910B

This recipe complements [Cosmos3-Edge](Cosmos3-Edge.md) with the LIBERO action
policy, regression checks and evaluation entrypoints. It requires a prepared
Cosmos3-Edge LIBERO Diffusers checkpoint and the current vLLM 0.34 Ascend runtime.
Follow [current runtime preparation](../../examples/cosmos3/CURRENT_RUNTIME.md);
the vLLM 0.33 install locks are historical and do not install this checkout.

## Script ownership

Policy adaptation and streaming transport live in `vllm_omni/entrypoints/cosmos3/`.
Smoke and protocol/pipeline regressions live under `tests/`; evaluation and host
timeline analysis live in `benchmarks/cosmos3/`. Environment and launch checks
live in `tools/cosmos3/`. The optional client plugin owns the LIBERO client,
renderer and shared evaluator implementation. The benchmark entrypoints reuse
that implementation. No Python compatibility entrypoints remain in
`examples/cosmos3/`; shell launchers and deployment documentation remain there.

## CPU regressions

Run from the repository root with the current Omni runtime and pytest installed.
Install `plugins/cosmos3_client` for evaluator tests, or add its source directory
to `PYTHONPATH`. These tests use deterministic local HTTP servers and CPU tensors;
they require no model weights. Optional native numerical comparisons require an
explicit `COSMOS3_FRAMEWORK_ROOT`; CUDA cases skip when unavailable.

```bash
export PYTHONPATH="$PWD:$PWD/plugins/cosmos3_client${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q tests/entrypoints/cosmos3/test_callback_destination.py
python -m pytest -q tests/entrypoints/cosmos3 -m 'core_model and cpu' --run-level core_model
```

## Server and real-model smoke

Set `VLLM_PYTHON` to the prepared current runtime's Python and `COSMOS3_MODEL` to
the prepared checkpoint. Select an available NPU using its runtime ordinal,
which may differ from its physical card number. From the repository root:

```bash
# Preserve CANN Python/compiler paths as well as the prepared Omni environment.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export VLLM_PYTHON=/path/to/current-runtime/bin/python
export COSMOS3_MODEL=/path/to/cosmos3-edge-libero10-diffusers
export COSMOS3_NPU_DEVICES=0
export COSMOS3_WORKER_PORT=8110 COSMOS3_POLICY_PORT=8111
export COSMOS3_LOG_DIR=/path/to/writable/cosmos3-validation
bash examples/cosmos3/run_server_faster.sh --device npu
```

Workers run with the writable log directory as their working directory, so backend
`runtime/` files do not require write access to the source checkout. With a
read-only source mount, set `COSMOS3_LOG_DIR` to a separate writable mount.

In another shell with the same runtime and source paths:

```bash
"$VLLM_PYTHON" tests/e2e/online_serving/cosmos3/smoke.py \
  --worker-url http://127.0.0.1:8110 --policy-url http://127.0.0.1:8111 \
  --output outputs/cosmos3_review_smoke/smoke.json
```

The smoke checks the real checkpoint, action shape and normalization, synchronous
and streaming results, and the timing contract. It is a manual script, not an
automatically collected test. A CPU regression pass does not establish NPU
runtime compatibility, numerical parity or benchmark performance.

## Server-owned callback destination

Only the worker administrator can configure
`VLLM_OMNI_COSMOS3_ACTION_CALLBACK_BASE_URL`. Its value must be an HTTP(S) origin,
for example `http://127.0.0.1:8111`, with no credentials, path prefix, query or
fragment. Managed server launchers set it to the local policy port before starting
the worker unless an administrator supplied an explicit value.

The policy service issues a request-scoped channel token. Video request metadata
carries only `action_stream={"version": 1, "token": "<32 lowercase hex characters>"}`.
The worker constructs `/internal/action_events/<token>` beneath its configured
origin. URL fields and unknown fields are rejected, callback redirects are not
followed, and callback failures propagate. Unknown or expired channels return
404. Tokens select a channel on the configured server; they cannot select a host.

For a separately launched worker or a remote policy frontend, set this variable
**in the worker environment before startup**, to the policy origin reachable from
that worker. All relevant worker processes must receive the configuration. The
frontend no longer accepts `--callback-base-url`; setting a frontend argument or
request URL cannot configure the worker. Streaming without a configured origin
fails before callback HTTP; nonstreaming requests do not require the variable.
Restart the worker and frontend together when changing this protocol.

## Evaluation and timeline commands

Install the optional client plugin and its rendering dependencies as described in
[client integration](../../examples/cosmos3/CLIENT_INTEGRATION.md). With a running
policy service, use the evaluator's CLI to select the task suite and trials:

```bash
python benchmarks/cosmos3/closed_loop_eval.py --help
python benchmarks/cosmos3/fair_eval.py --help
python benchmarks/cosmos3/compare_overlap.py \
  --baseline-client outputs/baseline_client \
  --baseline-server outputs/cosmos3_baseline \
  --faster-client outputs/faster_client \
  --faster-server outputs/cosmos3_faster \
  --output outputs/cosmos3_overlap
```

The timeline command consumes existing `client_timeline.jsonl`, worker timelines
and request records. See [paired evaluation commands](../../examples/cosmos3/FAIR_EVAL.md)
for the full checkpoint, normalization hash, renderer and evaluation arguments.
The source timeline and policy wall times have different boundaries; neither is
by itself a device-synchronized latency measurement.

Early stop is disabled for this deployment and is not part of its acceptance
commands. Validate full 16-action chunks with all 10 denoising steps. The smoke
above uses this full-horizon path for both synchronous and streaming requests.
Historical early-stop tooling and results do not establish deployment acceptance
or performance; see the [historical evidence limits](../../examples/cosmos3/EARLY_STOP.md).
