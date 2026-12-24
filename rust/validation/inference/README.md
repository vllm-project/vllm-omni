# Real inference capture (opt-in, GPU)

`capture.py` records a **local real trace**. It runs one short English CustomVoice
request ("Hello.", built-in speaker) through the real two-stage Qwen3-TTS pipeline
with `vllm_omni.Omni.generate`, on one host. From that run it writes
a v1 replay trace. This is not distributed inference: no Coordinator, hub, load
balancer or remote replica is involved or claimed. The script is not part of
`scripts/check.sh` or CI.

```bash
PYTHONPATH=/path/to/vllm-omni-1729151118 python3 validation/inference/capture.py \
    --model /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
    --deploy-config /path/to/single_gpu_eager_no_async_chunk.yaml \
    --example /path/to/vllm-omni-1729151118/examples/offline_inference/text_to_speech/qwen3_tts/end2end.py \
    --output qwen3_tts_real.trace.json
cargo run --locked -p omni-orchestrator --features replay --bin omni-replay -- qwen3_tts_real.trace.json
```

For online comparison during the same request, see the
[live shadow command](../shadow/README.md#observe-one-real-request).
It uses the same Python pin and deployment.

## Deployment for a single GPU

Use the pinned checkout and its model dependencies. Start with a copy of
`vllm_omni/deploy/qwen3_tts.yaml`. Remove the top-level `platforms` overrides,
set `async_chunk` to `false` and set these fields on both stages. Keep the
connector and sampling configuration from the original file.

```yaml
devices: "0"
max_num_seqs: 1
enforce_eager: true
async_scheduling: false
```

The capture script executes the example and loads the checkpoint. Use trusted
sources and weights. Only the orchestrator must share the recorder's process.

## Source verification

The pinned sources may be a plain archive without Git metadata. Before anything
runs, the script hashes the files it actually uses and compares them with the
digests from upstream commit `1729151118ce95b3afc69bbd3cee8d4f0759d5b9`:

| File | SHA-256 |
| --- | --- |
| `vllm_omni/engine/stage_pool.py` | `7deefa0b129fe2ab33fd7e840c6a022cca94ffcdd35500b39deab9259ab75820` |
| `vllm_omni/engine/orchestrator.py` | `4ddfe70c097757e25719da052c49e2083b81c3bfade6b080c3990f7486ed5f74` |
| `examples/offline_inference/text_to_speech/qwen3_tts/end2end.py` | `de1df74bd7c326dcacf35aa5c22b289f075eff46d1ab5b93874094fdecae07fa` |

The engine files are the `__file__` of the imported modules. The example is run from
the same bytes that were hashed, and only its `_estimate_prompt_len` is reused. If a
digest differs, the run is rejected.

## What is observed

While `generate` runs, these pinned methods are wrapped in-process:

- `StagePool.select_replica_id`: request, stage, prior binding, `live_replica_ids()`,
  the entry-time `is_replica_available` filter, the returned replica and the resulting
  binding. The call is also tagged with the `submit_initial` call that encloses it, if
  any.
- `StagePool._select_talker_replica`: receives the actual candidate list that
  `select_replica_id` passes in (live replicas filtered by `is_replica_available`).
  It is only called when a fresh selection takes place.
- `StagePool.submit_initial`: the returned replica, which routing kwargs were set, and
  the binding.
- `OrchestratorBase._release_request_bindings`: bindings before and after cleanup.

Only calls that return without error are recorded.

`select_replica_id` can run more than once for the same request and stage, for
example when it is preselected before admission and then called again in
`submit_initial`. Per stage, the script accepts only this pattern:

- The first call is a fresh selection. It has no prior binding and no affinity or
  session. Its candidate list was observed exactly once and equals the entry-time
  filter.
- Each later call reuses that binding without consulting candidates.
- The last call is the one inside that stage's `submit_initial`. The submit returns
  the chosen replica and was not pinned or explicitly requested.
- If the decision happened outside `submit_initial`, it must come before the Stage 0
  submit. The trace then gets a `bind` step before `start`.

It also requires:

- one request, submitted to Stage 0 and then Stage 1, on local pools
  (`is_distributed` false);
- exactly one live, available replica per stage, which is the candidate list;
- one cleanup for that request after every selection and submit, with the Stage 1
  binding still present. The abort path drops bindings earlier. Both bindings are
  gone afterwards;
- exactly one final output with non-empty audio.

Any other pattern, including a missing observation, exits with status 1 and writes
nothing. If the trace is written, the run passed.

## Trace mapping

The route candidates and the selection in the trace come from the measured values. A
local replica `R` of stage `S` gets the alias `tcp://stageS-replicaR.invalid:0`. Its
output address uses port `1`. These aliases become the snapshot entries, `attached`
entries, route `candidates`, `selected` and any `bind` address. Submit actions carry
the real local replica ids. `time_ms` is the monotonic offset from `generate` entry to
the return of each call. Expected actions are a projection of the observed calls.
They are not an independent oracle.

## Provenance sidecar

`<output>.provenance.json` exists because the trace envelope rejects unknown keys. It
records:

- the pin and the verified digests;
- the scope (`local real trace; not distributed inference`);
- per stage, the measured membership: live replica ids, available candidates, prior
  binding, selected and submitted replica, whether the decision was made at
  preselection or in `submit_initial`, and how many calls reused the binding;
- the alias map;
- a `synthetic` map that names every value the run did not produce.

Synthetic values are the snapshot frame itself (a local run has no Coordinator
broadcast), the alias addresses, `status: up`, zero `queue_length`, heartbeat,
registration and timestamp, request id `r1`, and zero round-robin cursors.

No prompt text, audio, paths, model names or real request ids are written.

## Limitations

- One host and one replica per stage. Workers can run in child processes. Round-robin cursors, multi-replica
  routing and Coordinator preselection are not exercised.
- Only one successful request is covered. Cancellation, failure and replica loss are
  not exercised.
- The orchestrator must run in the capturing process. If no calls are observed, the
  run is rejected.
