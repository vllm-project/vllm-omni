# Prefill-Decode (PD) Disaggregation (experimental)

!!! warning "Experimental design reference"
    The Qwen3-Omni path described below remains experimental. HunyuanImage-3.0
    has a single-host 1P1D deployment described in the next section. Its AR
    continuation, single-request PD/non-PD image and KV consistency, and
    fixed-resolution performance have been exercised on Ascend NPU;
    concurrent-batch image-hash equality is not claimed.

## HunyuanImage-3.0

Use `vllm_omni/deploy/pd_greedy_mc.yaml` for the PD deployment (AR prefill P,
stage 0; AR decode D, stage 1; DiT, stage 2), and
`vllm_omni/deploy/pd_random_mc.yaml` for the fixed-seed random-mode variant
(temperature=1.0, seed=43). The NPU layout uses four devices per stage:
4-7, 8-11, and 12-15. P and D transfer the prompt KV over MooncakeStoreConnector
(single-host master at 127.0.0.1:50051); D and DiT use SharedMemoryConnector on
the same host. The non-PD counterpart is `vllm_omni/deploy/nonpd_greedy.yaml`
(plus `nonpd_random.yaml`, and the performance variants
`pd_perf_c32.yaml` / `nonpd_perf_c32.yaml`).

This deployment uses the Omni connector plane only. Native vLLM KV connectors
are not supported: their engine-to-engine handshake does not fit the Omni
stage orchestrator, and this change adds no NPU adapter for them.

On current main, Mooncake keys are soft-pinned until expiration and the
connector does not delete them after receive. The supplied examples use a 1 GiB
segment, which is sufficient for the short validation runs but can fill after
roughly 40 long-lived PD requests. For load tests or long-running deployments,
raise `segment`/`localbuf` and clear or expire the store between runs.

The decode configuration enables `extra_args.pd_resume_from_prefill`. P samples
the first output token with the logical generation parameters, then stops at a
scheduler execution boundary. D receives the original prompt KV and imports
that token as output history. The imported token counts toward `max_tokens`,
penalties and stop conditions, and is emitted exactly once. D admits its first
decode step only after a worker-side receive confirms that P's prompt KV is in
D's physical block table, as a separate receive-only admission step. If y1
already terminates generation, D does not forward y1's KV; it forwards exactly
P's prompt KV to DiT, matching the non-PD behavior of omitting the final sampled
token's KV. The normal terminal path completes after the receive-only admission
step and emits only y1; if a forward fallback is taken, its successor sample is
discarded and only P's prompt KV is exported.

Receive-only admission is bounded by the decode worker's free request slots. If
all slots are occupied by ordinary decode, D keeps decoding those requests and
defers pending continuations until a slot frees, rather than overfilling the
worker's request-state pool.

Set logical AR sampling defaults, including `seed`, only on D. P derives a copy
of D's effective parameters after request overrides. For random sampling,
`temperature > 0` requires a fixed seed. vLLM MRv2 sampling uses a pure
`(seed, position)` Philox stream, so P and D share the configured seed and D
continues at the correct sampling position without per-rank generator-state
handoff. The shipped PD configs pin D's default seed (42 for greedy/perf, 43
for random), and the non-PD example configs also pin default seeds. An explicit
request seed (including 0) overrides the configured default.

P and D require `async_scheduling: false`. Continuation supports one completion (`n=1`), matching TP layouts
and device types, PP/CP size 1, and non-resumable input. Speculative decoding,
logprobs and structured-output grammar continuation are not supported. Prefix
caching is disabled and chunked prefill enabled in both supplied deployments.
The D receive runs in a background future. The continuation's first scheduled
step is still receive-only so its runner state and block table exist before any
forward; after the worker reports the receive as started, later steps poll the
future while ordinary decode continues. The worker writes the received payload
on the model execution thread and forwards a continuation only after its KV is
ready. Pending rows remain out of the forward, and timeout/failure ends the
request instead of leaving it pending. Background receives use a bounded
executor (`omni_kv_config.pd_receive_max_workers`, default 4) so one stalled
request does not queue all later continuations; the configured connector must
support concurrent `get` calls. A preempted pending continuation clears its
block-table/admission state but keeps an already-started receive, then starts a
fresh receive-only admission when it is scheduled again; the retained payload
is consumed once or dropped when the request finishes.

## Qwen3-Omni design reference

Prefill-decode disaggregation splits the Qwen3-Omni Thinker into two logical
stages: a prefill worker that processes the prompt and produces KV cache, and a
decode worker that imports that cache and generates tokens. The Talker and
Code2Wav stages remain downstream; PD does not disaggregate the entire
Qwen3-Omni pipeline.

## Current design

### Runtime topology

```mermaid
flowchart LR
    client["Client request"] --> orchestrator["Omni Orchestrator"]
    orchestrator -->|"original prompt<br/>max_tokens = 1"| prefill["Thinker prefill<br/>KV producer"]
    prefill -->|"KV blocks"| connector[("vLLM KV connector")]
    prefill -->|"KV routing metadata"| orchestrator
    orchestrator -->|"original prompt<br/>remote KV parameters"| decode["Thinker decode<br/>KV consumer"]
    connector -->|"remote KV load"| decode
    decode -->|"generated text"| client
```

The orchestrator owns the request lifecycle, while the vLLM KV connector owns
the bulk KV transfer. The original prompt is submitted to both Thinker stages:
the decode worker still needs the request tokens and multimodal features to
construct its request, while the imported KV cache prevents it from repeating
the completed prefill computation.

For the full Qwen3-Omni pipeline, splitting the Thinker adds one logical stage:

| Stage | Role | Output or handoff |
| --- | --- | --- |
| 0 | Thinker prefill | Saves prompt KV and prompt-side multimodal output |
| 1 | Thinker decode | Loads remote KV, generates text, and produces decode-side conditioning |
| 2 | Talker | Converts combined Thinker conditioning into codec codes |
| 3 | Code2Wav | Converts codec codes into audio |

Text remains a final output of the decode stage, and audio remains a final
output of Code2Wav.

### Request lifecycle

1. At startup, PD detection looks for one stage marked `is_prefill_only` and
   one downstream stage marked `is_decode_only`. The decode stage must list the
   prefill stage as an input source.
2. The orchestrator clones the Thinker sampling parameters for prefill, forces
   `max_tokens=1`, clears stop conditions, and sets producer-side
   `kv_transfer_params`. This makes prefill finish by length after exporting KV.
3. When prefill finishes, the orchestrator captures its KV routing metadata and
   Qwen multimodal output under the original request ID.
4. The orchestrator submits the original prompt to decode with consumer-side
   `kv_transfer_params`. Those parameters identify the transfer, prefill engine,
   bootstrap endpoint, and, when required by the connector, remote request.
5. The decode engine imports the KV cache and continues generation. The normal
   Omni stage path then carries Thinker conditioning through Talker and
   Code2Wav.

### Control and data paths

PD uses two different connector layers. They solve different handoffs and are
not interchangeable.

| Path | Payload | Owner |
| --- | --- | --- |
| PD control path | Request ID, original prompt, `transfer_id`, bootstrap address, engine ID, and connector-specific request metadata | Omni Orchestrator |
| PD data path | Thinker attention KV blocks | vLLM KV connector |
| Downstream model path | Thinker hidden states and embeddings, Talker codec codes, and audio tensors | vLLM-Omni stage connectors and processors |

### Detection and validation

The current runtime accepts one logical prefill/decode pair per pipeline. Each
stage may use tensor parallelism, but both sides of the pair must satisfy these
invariants:

- both stages define `kv_transfer_config`
- prefill uses `kv_producer` or `kv_both`
- decode uses `kv_consumer` or `kv_both`
- both stages use the same KV connector
- `kv_buffer_device` and `kv_buffer_size` agree when set on both stages
- both stages use the same `tensor_parallel_size`

These checks happen before request processing so an inconsistent PD topology
fails during engine initialization.

## What is implemented today

| Area | Current state |
| --- | --- |
| Pair detection and topology validation | Implemented in the shared PD helper |
| Prefill sampling preparation | Implemented for sync and async entrypoints |
| Prefill-to-decode routing | Implemented in the current Orchestrator |
| Deploy-based configuration | Not yet migrated; the supported `stages:` deploy schema cannot currently expand Qwen3-Omni into the four-stage PD topology |
| Qwen3 Thinker-to-Talker handoff | Bridge state and embedding-merge helpers exist, but the merge is not wired into the live stage processor |
| Connector compatibility | Incomplete; the Orchestrator currently requires `remote_request_id`, while the pinned Mooncake connector completes prefill without returning that metadata |
| Validation coverage | PD entrypoint tests and the PD deploy overlay in online end-to-end tests are temporarily disabled during migration |
| Performance | No non-regression or throughput/latency result is established for the current path |

Because these pieces are still converging, the previous legacy `stage_args` YAML
and `vllm serve` command have been removed. The serve CLI now accepts the
deploy-based `stages:` schema, so retaining the legacy recipe would imply a
launch path that current `main` rejects.

## Configuration contract under development

The intended deploy integration starts from the
[default Qwen3-Omni deploy config](gh-file:vllm_omni/deploy/qwen3_omni_moe.yaml)
and expands its frozen three-stage pipeline into the four stages shown above.
A complete integration must:

- split the Thinker definition without duplicating the Talker or Code2Wav model
  contracts
- remap downstream stage IDs, input sources, and stage connectors
- inject producer and consumer `kv_transfer_config` values into the two Thinker
  stages
- allocate separate device sets for prefill and decode
- preserve both final outputs: decode text and Code2Wav audio
- provide connector-specific routing metadata without hard-coding one connector
  contract

The required number of GPUs depends on tensor-parallel sizes and whether Talker
and Code2Wav share a device. A basic TP=1 layout uses one device for prefill, one
for decode, and one for the two downstream audio stages.

## Implementation map

- PD detection, validation, and sampling-parameter preparation:
  [`PDDisaggregationMixin`](gh-file:vllm_omni/entrypoints/pd_utils.py)
- startup detection and connector metadata:
  [`AsyncOmniEngine`](gh-file:vllm_omni/engine/async_omni_engine.py)
- request-scoped prefill-to-decode routing:
  [`Orchestrator`](gh-file:vllm_omni/engine/orchestrator.py)
- Qwen3 downstream conditioning helpers:
  [Qwen3-Omni stage input processor](gh-file:vllm_omni/model_executor/stage_input_processors/qwen3_omni.py)
