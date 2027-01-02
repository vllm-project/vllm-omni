# Draining a Stage Replica

Draining stops new requests from reaching one stage replica while its current
work finishes. Use it to scale a stage down without failing requests. The other
replicas and stages keep serving.

## Scale Down One Replica

These routes are on the server that runs the API and the orchestrator. If it
was started with `--api-key`, send the key as usual.

1. Find the replica. `stage_id` is optional.

    ```bash
    curl "$VLLM_OMNI_BASE_URL/v1/omni/replicas?stage_id=1"
    ```

    Replica IDs are local to a stage. A headless worker gets its ID when it
    registers and logs it, for example `[Headless] Stage 1 replica id=1 up`.

2. Stop new requests to it.

    ```bash
    curl -X POST "$VLLM_OMNI_BASE_URL/v1/omni/replicas/drain" \
      -H "Content-Type: application/json" \
      -d '{"stage_id": 1, "replica_id": 1}'
    ```

3. Repeat step 1 until the replica reports `"safe_to_remove": true`, then stop
   its worker. Don't act on the drain response alone: a request that was being
   assigned at that moment may show only in a later read. Set your own time limit: draining never aborts a request. If
   clients use `POST /v1/run`, see [Limits](#limits) first.

To keep the replica instead, send the same body to
`POST /v1/omni/replicas/undrain`. A drain or undrain that fails with HTTP 503
may still take effect later, so read the status before you act on it.

Each route returns the replica's status:

```json
{
  "stage_id": 1,
  "replica_id": 1,
  "draining": true,
  "in_flight_requests": 2,
  "bound_sessions": 0,
  "safe_to_remove": false
}
```

| Field | Meaning |
| ----- | ------- |
| `in_flight_requests` | Requests assigned to the replica. One counts until the whole pipeline finishes it, because a later stage may still read this replica's output. A `POST /v1/run` request counts until its own call returns. |
| `bound_sessions` | Diffusion sessions whose history is on the replica. |
| `safe_to_remove` | The replica is draining and both counts are zero. |

## What Still Reaches a Draining Replica

- Requests assigned before the drain, with their later updates and CFG companions.
- Requests that continue a diffusion session held by the replica.

A new `POST /v1/run` call that names a draining replica in `replica_id` fails
with HTTP 409.

## Limits

- `safe_to_remove` doesn't cover the time between two `POST /v1/run` calls of one
  chain. The head keeps no record of a stage result that it has returned to the
  caller, but the next stage may still fetch KV from the replica that produced
  it. Let such chains finish before you stop the worker.
- The last replica of a stage that takes new requests can't be drained (HTTP 409).
  If that replica goes down later, new requests fail until you undrain another one or
  a replacement attaches.
- A diffusion session stays bound until the replica is removed or the binding is
  evicted, even after the client closes the session. A replica that has served
  sessions may therefore never report `safe_to_remove`. If you know its sessions
  have ended, wait for `in_flight_requests` to reach zero instead.
- Full-duplex deployments and `--api-server-count` above 1 are not supported
  (HTTP 409).
- The drain state lives in the server's memory. It is lost when the server
  restarts or the replica reattaches.
