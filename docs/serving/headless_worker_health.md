# Headless worker readiness

Distributed serving headless workers can expose an optional HTTP readiness
probe. Add `--headless-health-port` to each headless command, using the same
model, deployment configuration, stage ID and master endpoint as usual.

```bash
vllm serve <model> --omni --headless --stage-id 1 \
    --omni-master-address <head-host> --omni-master-port 26000 \
    --headless-health-port 8092

curl -i http://localhost:8092/health
```

The probe binds to `--host`, defaulting to `0.0.0.0`. It is disabled when
`--headless-health-port` is omitted. The head keeps its existing serving
`/health` endpoint and does not need an additional HTTP port.

## Readiness contract

`GET /health` returns HTTP 200 with `{"ready":true}` only when the current
head reports that every replica launched by this headless process is UP in
the coordinator and attached to its stage's routing pool. With
`--omni-dp-size-local` greater than one, all local replicas must be routable.
A running process, a completed registration or another healthy replica in
the same stage is insufficient.

Startup, attachment in progress, membership loss, stale coordinator state,
an unavailable head and head deployment changes return HTTP 503 with
`{"ready":false}`. Queries to the head time out after one second. Ungraceful
worker loss is detected through the head's existing coordinator heartbeat
timeout, configured by `--omni-heartbeat-timeout` on the head. Readiness is
revoked before local replica shutdown.

The head and headless workers must both include readiness-query support.
An older head cannot confirm readiness and the probe remains unready. A
head restart changes the deployment ID, so existing headless workers must
be restarted to register with that deployment.

This option supports headless launchers that register stage replicas with
the head. Secondary nodes of a multi-node tensor-parallel replica
(`node_rank_within_dp > 0`) do not register an independent routing replica
and reject this option.

## Kubernetes readiness probe

Expose the selected port in the worker container and configure an HTTP
readiness probe.

```yaml
ports:
  - name: worker-health
    containerPort: 8092
readinessProbe:
  httpGet:
    path: /health
    port: worker-health
  periodSeconds: 5
  timeoutSeconds: 2
  failureThreshold: 1
```

Use this endpoint for readiness. A liveness probe against head-confirmed
readiness can restart workers during normal model loading or a head outage.
If multiple launchers share one network namespace, assign each a distinct
probe port. Keep the probe reachable only from trusted infrastructure,
using Kubernetes network policies or equivalent network controls.
