# Cosmos3 action streaming service

The policy frontend bridges the existing video job API to `/predict`,
`/predict_batch`, `/predict_stream` and `/predict_batch_stream`. It requires no
client plugin, LIBERO simulator or benchmark assets. The packaged action
normalization statistics and observation conversion are owned by the service.

Start a compatible Cosmos3 worker separately. Before starting that worker, set
`VLLM_OMNI_COSMOS3_ACTION_CALLBACK_BASE_URL=http://127.0.0.1:8101` (or an
administrator-selected policy origin reachable from the worker). Then start:

```bash
python -m vllm_omni.entrypoints.cosmos3.policy_server \
  --vllm-base-url http://127.0.0.1:8100 --port 8101 \
  --action-time-schedule has_euler --flow-shift 1
```

Use `--disable-streaming` for synchronous-only serving. `/info` advertises
streaming and timing-contract capabilities. All requests complete ten sampling
steps and return the full 16-action chunk. The frontend cannot
supply an arbitrary destination to a worker; it sends a request-scoped token.

Streaming responses use newline-delimited JSON. A `partial` event contains
`action_indices` and physical `actions`; batch partials contain `items` keyed by
`sample_index`. A `final` event includes complete action results and metrics.
Errors produce an `error` event. Clients must reject EOF without `final`.
The worker delivers snapshots in order off the sampling thread and requires
acknowledgement of every position before success. An HTTP failure or drain
timeout invalidates the stream; do not replay already executed actions.
The registry validates positions, duplicates and partial/final equality, rejects
unknown or expired tokens, and cleans up channels and backend jobs on completion
or failure. `/warmup` performs explicit synthetic warm-up requests.

The server tests use loopback HTTP and a deterministic fake backend. They live
under `tests/entrypoints/cosmos3/`, carry CPU/core-model marks, and are selected
by the existing Simple Test sweep. No third-layer client or simulation resource
is needed to run them.

See [worker callback ownership](../design/feature/cosmos3_action_inference.md).
