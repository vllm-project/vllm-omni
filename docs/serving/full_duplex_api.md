# Full-Duplex WebSocket API

vLLM-Omni provides a full-duplex runtime for models that can
continue receiving speech while producing speech. It adds persistent session
state, model-specific turn policy, overlap handling, playback acknowledgement,
and optional session resume.

Full duplex is distinct from the turn-based [Realtime Audio API](realtime_openai_duplex_api.md).

This page is the endpoint overview. For the complete wire contract, the
`vllm_omni.clients.duplex.DuplexClient` Python library, and the per-model
capability gates, see the [Realtime Duplex API guide](realtime_duplex_api.md).

## Run the duplex runtime in a separate process

The default `DuplexOmni` backend runs the orchestrator on a background thread
in the frontend process. Use `--duplex-engine-backend-as-process` to give the
native runtime its own Python process and GIL:

```bash
vllm serve "$MODEL" --omni \
  --deploy-config "$DEPLOY_CONFIG" \
  --duplex-engine-backend-as-process
```

Set `MODEL` to the checkpoint and `DEPLOY_CONFIG` to its deployment YAML.
The deployment must resolve to `session_mode: duplex`. The option is independent
of the model plugin, stage count, and stage worker backend.

Enabling this option makes the deployment **session-only**, including when the
model also supports chat. It serves the Realtime WebSocket, `/v1/models`,
`/health`, and metrics. Chat and other generation routes are unavailable.
The model's reported `DuplexCapabilities` remain unchanged. Keep the default
`duplex_engine_backend_as_process=False` to serve chat alongside sessions.

For embedded Python use, pass `duplex_engine_backend_as_process=True` to
`DuplexOmni`. Protect the program entrypoint for Python's `spawn` start method:

```python
import asyncio
import os

from vllm_omni.entrypoints.duplex_omni import DuplexOmni


async def main():
    omni = DuplexOmni(
        model=os.environ["MODEL"],
        deploy_config=os.environ["DEPLOY_CONFIG"],
        duplex_engine_backend_as_process=True,
    )
    try:
        async with await omni.open_session() as session:
            # Use the same session.submit(), session.events(), and resume APIs.
            await session.heartbeat()
    finally:
        await omni.aclose()


if __name__ == "__main__":
    asyncio.run(main())
```

Process mode currently requires a POSIX host and an importable program
entrypoint. Model registrations must be available in the child through the
normal `vllm.general_plugins` mechanism; parent-only registry mutations are
not inherited. Startup options must be compatible with `spawn`, and session
commands/configuration must contain MessagePack-compatible data. The frontend
receives stage IDs, types, and effective context limits, not full stage
configurations or processors. Generation, tokenization, profiling, sleep/wake,
and weight-transfer administration are outside this session-only interface.

`DuplexOmni` retains session handles and lifecycle behavior;
`ProcessDuplexEngineClient` owns spawning, IPC, and child teardown. The child
owns the native orchestrator thread and stage clients. The processes exchange
MessagePack data over a private socketpair using asyncio, without reader or
writer threads. Both backends share the frontend output pump and engine-death
handling.

Each process keeps bounded per-session output buffers. Each IPC direction
admits at most 2048 queued messages and 16 MiB of encoded queued data; larger
individual messages are rejected. The active write and socket buffers are
additional to this budget. Frontend output overflow closes the affected session;
worker or transport failure fails pending controls and closes local buffers.
`await omni.aclose()` requests graceful worker cleanup; synchronous `shutdown()`
provides bounded process-group termination. Serialization and buffering add
costs, so benchmark the target workload.

Invalidations share the event stream: the frontend removes matching queued
audio and rejects stale epochs, but cannot revoke audio committed while the
notification was in transit. Resume leases and replay control IDs remain owned
by the native engine; process mode adds no cross-frontend session ownership or
resume support.

## Choose an Endpoint

| Endpoint | Protocol | Recommended use |
| --- | --- | --- |
| `WS /v1/realtime?duplex=1` | OpenAI Realtime-style events (the normative contract) | Applications and browser clients |
| Python: `DuplexOmni` / `InlineDuplexClient` | Typed commands and events through local session handles | Embedding the model without a server |

If your client used `/v1/duplex`, change the WebSocket URL to
`/v1/realtime?duplex=1`. Keep any other query parameters, for example
`/v1/realtime?duplex=1&autostart=0`. With `autostart=0`, the server waits
for the first client event even when the URL includes `model`. Send
`session.update` to start a session or `session.resume` to reconnect.
The session events are unchanged.

## Enable Full Duplex

A model is served full duplex when its registered pipeline declares a
`duplex_plugin` (the model's `DuplexModelPlugin`) and its deploy configuration
sets `session_mode: duplex`. `vllm serve --omni` constructs `DuplexOmni`
instead of `AsyncOmni`. It serves
`/v1/realtime` (optionally with `?duplex=1`),
`POST /v1/chat/completions`, `/v1/models` and `/health`; every other
turn-based HTTP route (speech, batch, embeddings, video, ...) answers "not
available". Set `session_mode: turn` to select the ordinary online serving
stack instead. The model's supported tasks and endpoint restrictions still apply.

`DuplexOmni` servers disable WebSocket `permessage-deflate` by default
(`ws_per_message_deflate=False`) to reduce CPU work on the frontend event
loop. This can increase bandwidth use because compression can shrink base64
audio and repeated JSON fields even when the underlying media compresses
poorly. If bandwidth is limited, programmatic callers can enable compression
by passing `ws_per_message_deflate=True` to `omni_run_server_worker` unless
`--disable-websocket-compression` is set.

`/v1/chat/completions` is the ordinary chat service running on the duplex
engine: a request is a turn-based generation on the same stages, served
alongside the live websocket sessions, with the request options the chat
service supports. It is wired only when the model's plugin declares
`DuplexCapabilities.supports_chat_completions`; on any other duplex model the
route reports "not available". A model that should not serve the route at all
lists it in the deploy configuration's `endpoint_restrictions`.

The deploy configuration of such a model must agree:

```yaml
session_mode: duplex
```

A duplex-capable model must explicitly set `session_mode` to `duplex` or `turn`
in its deploy configuration, possibly through `base_config` inheritance.
Missing or invalid values fail at startup. The default MiniCPM-o deployment
continues to use duplex mode.

To run MiniCPM-o 4.5 with the turn-based engine:

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni \
  --deploy-config vllm_omni/deploy/minicpmo_4_5_turn.yaml \
  --trust-remote-code \
  --port 8091
```

This profile selects the turn engine for ordinary HTTP requests and inherits
the default CUDA MRv2 Talker with K-step. Mode selection happens at startup.
WebSocket query parameters cannot switch engines.

!!! warning

    Use `/v1/realtime?duplex=1` when your client requires full duplex.
    A turn-based deployment returns an `unsupported` error and closes the
    WebSocket with code `1008`. A bare `/v1/realtime` connection uses the
    deployment's default mode.

**MiniCPM-o 4.5** (`vllm_omni/deploy/minicpmo_4_5.yaml`),
**Realtime-Venus Omni** (`vllm_omni/deploy/realtime_venus_omni.yaml`, the default), **Qwen3-Omni**
(`vllm_omni/deploy/qwen3_omni_duplex.yaml`), and **Nemotron VoiceChat**
(`vllm_omni/deploy/nemotron_labs_voicechat_duplex.yaml`) are served
over this endpoint today. Qwen3-Omni's duplex profile selects Model Runner V2
on every platform.
**PersonaPlex** uses `vllm_omni/deploy/personaplex.yaml` and its
`PersonaPlexDuplexPlugin` on CUDA, with duplex mode and `async_chunk` enabled.

For Nemotron VoiceChat Python clients, use
`vllm_omni.clients.nemotron_voicechat.create_duplex_session_config()` with
`DuplexClient`. The preset selects 16 kHz float32 input, 22.05 kHz PCM16 output,
and automatic responses. Append 1,280-sample (80 ms) input frames; when using
`stream_pcm`, set `chunk_ms=80`. Pass `instructions` and optional `tools` to
the preset before opening the session.

For **JoyAI-VL-Interaction**, select `joyai_vl_interaction_duplex.yaml` for
camera observations or `joyai_vl_interaction_asr_duplex.yaml` to add speech input.
See the [JoyAI recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/JD/JoyAI-VL-Interaction.md#unified-realtime-session-textvideo)
for the deployment commands and client events.

## Run a separate Qwen3-Omni encoder

On CUDA, the Qwen3-Omni Thinker can send stateless media to a separate
encoder process. This example uses GPU 0 for the encoder and GPUs 1 and 2
for the duplex service. Run both commands on the same host as the same
user, with the same checkpoint, revision and dtype.

In the first terminal, create a private directory for the Unix socket and
start the encoder.

```bash
mkdir -m 700 /tmp/qwen3-e
CUDA_VISIBLE_DEVICES=0 python -m vllm_omni.distributed.ec_transfer.server \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct --model-stage thinker \
  --trust-remote-code --dtype bfloat16 --socket-path /tmp/qwen3-e/encoder.sock
```

Once the socket exists, start the duplex service in a second terminal with
Stage 0's `external_encoder` enabled (either in a deployment YAML overlay or
via `--stage-overrides`):

```bash
CUDA_VISIBLE_DEVICES=1,2 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
  --trust-remote-code --dtype bfloat16 --deploy-config vllm_omni/deploy/qwen3_omni_duplex.yaml \
  --stage-overrides '{"0":{"external_encoder":{"enabled":true,"endpoints":["/tmp/qwen3-e/encoder.sock"]}}}'
```

Both `qwen3_omni_moe.yaml` and `qwen3_omni_duplex.yaml` declare Stage 0
`external_encoder` with `enabled: false` by default and preset tuning
(`config.gpu_memory_utilization: 0.08`, `prefetch: true`,
`prefetch_batch_tokens: 3584`, `defer_seconds: 0.08`, `rpc_timeout_s: 10.0`).
To launch a managed colocated encoder on the single-rank Thinker's GPU instead,
flip `external_encoder.enabled` to `true` (keeping `endpoints` unset) and budget
GPU memory for both processes. Setting `endpoints` in an overlay or override
replaces the inherited managed `config`. Set `prefetch: false` in Stage 0's
`external_encoder` to run encoding synchronously. With prefetch enabled,
`prefetch_batch_tokens` limits each background encoder batch to 3584 embedding
rows by default for Qwen3-Omni; an individual input above this limit runs
synchronously. Direct Stage 0 `additional_config` keys
(`duplex_encoder_config`, `duplex_encoder_endpoints`, `duplex_encoder_prefetch`,
`duplex_encoder_prefetch_batch_tokens`, `duplex_encoder_defer_seconds`,
`duplex_encoder_rpc_timeout_s`) remain supported for compatibility.

## MiniCPM-o Quick Start

Start the duplex deployment:

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni \
  --deploy-config vllm_omni/deploy/minicpmo_4_5.yaml \
  --trust-remote-code \
  --port 8091
```

All encoder modes use the standard `minicpmo_4_5.yaml`.

### Run MiniCPM-o E and PD on one GPU

By default, `minicpmo_4_5.yaml` keeps both audio and vision towers inside the
Thinker: Stage 0 sets `external_encoder.enabled: false` (alongside the preset
managed encoder options) and CUDA `additional_config_defaults` sets
`minicpmo_duplex_early_cpu_preprocessing: false` and
`minicpmo_duplex_split_prefill_decode: false`.

To opt in to a managed audio/vision encoder (E) alongside the Thinker (PD) on
one CUDA GPU (and optionally enable early CPU frame preparation and local P/D
rotation), flip those flags in a deployment overlay or via `--stage-overrides`:

```yaml
base_config: minicpmo_4_5.yaml
stages:
  - stage_id: 0
    external_encoder:
      enabled: true
    additional_config:
      minicpmo_duplex_early_cpu_preprocessing: true
      minicpmo_duplex_split_prefill_decode: true
```

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5.yaml --port 8091 \
  --stage-overrides '{"0":{"external_encoder":{"enabled":true},"additional_config":{"minicpmo_duplex_early_cpu_preprocessing":true,"minicpmo_duplex_split_prefill_decode":true}}}'
```

Each setting can be enabled independently. Turning on `external_encoder.enabled`
uses the preset `config` declared in `minicpmo_4_5.yaml` (`max_num_seqs: 1`,
`max_num_batched_tokens: 16384`, `gpu_memory_utilization: 0.15`,
`rpc_timeout_s: 10.0`). Setting `external_encoder.endpoints` replaces the
inherited managed `config` and selects external encoders instead. Keep
`external_encoder.enabled: false` (or `external_encoder: null`) to keep both
towers inside the Thinker. Direct `additional_config` keys
(`duplex_encoder_config`, `duplex_encoder_endpoints`,
`duplex_encoder_rpc_timeout_s`) remain accepted for backward compatibility.

The managed child inherits Stage 0's packed vision, fused layer, vision
batch size, resampler limit, audio batching and tower attention settings.
An explicit engine attention setting takes precedence for vision. Packed
vision defaults to enabled when unset. The managed encoder also inherits
Stage 0's `enforce_eager`, vision and audio CUDA graph settings, and session
capacity for sizing streaming audio graph batches. Set `enforce_eager: true`
on Stage 0 to disable graph capture in the managed encoder. Separately
launched encoder engines keep their eager default.

An explicit `external_encoder: {enabled: true, config: {}}` (or legacy
`"duplex_encoder_config": {}`) selects the underlying E engine defaults shown
below. A partial object in a fresh config also uses these values for omitted
keys.

| Encoder option | Default | Effect |
| --- | --- | --- |
| `max_num_seqs` | `16` | Maximum number of encoder requests scheduled together. A request may already contain multiple sessions. |
| `max_num_batched_tokens` | `16384` | Token budget for an encoder step. A single duplex batch must fit this budget. |
| `gpu_memory_utilization` | `0.2` | Memory fraction passed to the E engine. Leave headroom for the other stages on the same GPU. |
| `ec_transfer_config` | Automatic CUDA IPC with host fallback | Set an explicit `ECExampleConnector` producer configuration to use host storage only. |

These settings apply only to E. The default deployment still governs session
admission and PD scheduling. Both engines use TP1 and the same model,
revision, dtype and CUDA device. By default, each of the scheduled and
background vision channels can use one 16 MiB CUDA IPC buffer. CUDA events
order the GPU copies. An unavailable channel or oversized output falls back
to the host-backed EC connector under `/dev/shm` (or the system temporary
directory if `/dev/shm` is unavailable). Vision can run ahead of prefill,
and managed single-rank PD can pipeline the next complete streaming audio
unit per session while deferring admission for up to 40 ms when other PD
requests are running. Streaming audio stays ordered and PD joins any
in-flight work before building the language input.

The default CUDA deployment sets `cuda_mps: true`. The stage launcher tries
to start a private NVIDIA MPS daemon for colocated stages and continues
without MPS if it is unavailable. Check the startup log for
`Started private MPS` to verify that the daemon started.

Restart the service to change these settings, reload weights, or recover
from an encoder process failure. Keep `duplex_encoder_endpoints` unset in
this mode.

### Run independent MiniCPM-o encoder engines

Start E first. Use a private socket directory accessible only to the user
running both processes. In one terminal, run

```bash
mkdir -m 700 /tmp/minicpmo-e
CUDA_VISIBLE_DEVICES=0 python -m vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_engine \
  --model openbmb/MiniCPM-o-4_5 --trust-remote-code \
  --socket-path /tmp/minicpmo-e/0.sock
```

Once the socket exists, run the combined prefill/decode service in a second
terminal with the standard deployment file.

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5.yaml --port 8091 \
  --stage-overrides '{"0":{"external_encoder":{"enabled":true,"endpoints":["/tmp/minicpmo-e/0.sock"]}}}'
```

E uses one CUDA GPU per process. Set its `--max-num-seqs`,
`--max-num-batched-tokens` and `--gpu-memory-utilization` independently.
These limits govern encoder work. The deployment's duplex session limit
still governs admission. To add a replica, launch another E with its own
device and socket and add that absolute socket path to the list. Use the
same model, revision and dtype on both sides. Restart the service and its
encoders together when changing weights or the endpoint list. If E goes
down, restore it at the same socket path and reopen affected audio
sessions. Remove a stale socket file only after confirming the old E
process has stopped. The PD worker reconnects on the next request. A
failed connection loses its audio history, while sessions owned by other
healthy replicas keep their history.

For either encoder deployment, Stage 0 waits up to 10 seconds per online
encoder RPC by default. Set `external_encoder.rpc_timeout_s` (or legacy
`additional_config.duplex_encoder_rpc_timeout_s`) to a positive number of
seconds. Increase it for slow
encoders or large media batches. A stalled replica can delay other rows
until the timeout. Stateless work can then try another replica. Audio is
never replayed after a timeout. The managed encoder has a separate
600-second startup timeout.

This mode uses vLLM's `ECExampleConnector` on a single host. The default
cache root is `/dev/shm`. To use another shared directory, pass E
`--ec-transfer-config '{"ec_connector":"ECExampleConnector","ec_role":"ec_producer","ec_connector_extra_config":{"shared_storage_path":"/path/to/cache"}}'`.
The PD worker connects as the consumer. Both processes need access to the
cache directory. Allow space for concurrent embedding batches. The connector
copies through host memory, so a second GPU may add transfer latency.

### Stream audio to MiniCPM-o

Stream a mono, PCM16, 16 kHz WAV file with the provided client:

```bash
python examples/online_serving/minicpmo/realtime_duplex_demo.py \
  --url 'ws://localhost:8091/v1/realtime?duplex=1' \
  --model openbmb/MiniCPM-o-4_5 \
  --input-wav input_16k_mono.wav \
  --ref-audio reference_voice.wav \
  --output-dir /tmp/minicpmo-duplex
```

## Realtime Event Lifecycle

A typical `/v1/realtime?duplex=1` session follows this lifecycle:

1. Send `session.update` with the model, modalities, audio formats, and session
   options.
2. Wait for `session.created`; inspect `session.capabilities` instead of
   assuming every model supports the same controls.
3. Send `input_audio_buffer.append` events while microphone audio arrives.
4. Send `input_audio_buffer.commit` at a user-turn boundary when required by
   the model policy.
5. Consume `response.created`, transcript deltas, `response.output_audio.delta`, and
   `response.done` or `response.listen` events.
6. Send `playback.ack` after audio has been played when the session advertises
   playback acknowledgement support.
7. Send `session.close` and wait for `session.closed`.

Unlike the turn-based realtime endpoint, input may continue while a response
is active. The server can emit `overlap.decision` to describe whether input was
deferred, treated as a short acknowledgement, or used to interrupt output.

## Capabilities and Model Differences

The `session.created` payload includes capability fields such as
`supports_barge_in`, `supports_playback_ack`, `supports_multi_session`,
`supports_session_resume`, and `chunk_period_ms`. Treat this payload as the
runtime contract and branch on the flags, never on the model name: a model
that supports native overlapping speech may still advertise
`supports_barge_in=false` when destructive output interruption and model-state
rewind are not validated for it. Capacity and session-resume behavior also
depend on the selected deployment configuration. The per-model table lives in
the [Realtime Duplex API guide](realtime_duplex_api.md#capability-negotiation-by-model).

## Python API

`vllm_omni.entrypoints.duplex_omni.DuplexOmni` runs the same engine-resident
sessions in-process: `open_session()` returns a `DuplexSessionHandle` whose
`submit()` takes typed `DuplexCommand` objects and whose `events()` yields
typed `DuplexEvent` objects (each with a `to_realtime()` wire rendering).
`vllm_omni.clients.inline_duplex.InlineDuplexClient` exposes that handle
behind the `DuplexClient` API. See the
[Realtime Duplex API guide](realtime_duplex_api.md#using-the-python-api).

See the [MiniCPM-o example](https://github.com/vllm-project/vllm-omni/tree/main/examples/online_serving/minicpmo)
and the [full-duplex runtime design](../design/fullduplex.md)
for model-specific validation and architecture details.

## MiniCPM-o CPU frame preprocessing

For native MiniCPM-o duplex, Stage 0 can prepare incoming video frames on CPU
threads before their scheduled model step. Set this independent option on
Stage 0 in your deployment overlay (merged onto the platform defaults under
`platforms.cuda.stages`):

```yaml
stages:
  - stage_id: 0
    additional_config:
      minicpmo_duplex_early_cpu_preprocessing: true
```

This boolean defaults to `false`. It also works with the encoders inside the Thinker.
It changes CPU preparation timing and preserves encoder placement, model
precision and the API protocol. Turn mode is unchanged.
Early preparation requires the in-process executor (`uni`, or a subclass of
`UniProcExecutor`) and a CPU budget of at least four cores. Enabling it on
turn mode, non-Thinker stages, unsupported executors such as `mp`, or CPU
budgets below four cores logs a warning once and leaves the hook unbound,
keeping scheduled preparation.
Unfinished, failed or mismatched work falls back to scheduled preparation.
An independent encoder also requests CPU frame prefetch when workers are
available, even when this boolean is `false`.
Measure first-audio latency, throughput, busyRTF and output quality for the
target workload before enabling it in production.

## MiniCPM-o local P/D rotation

In native duplex, the Stage 0 deployment overlay can additionally set:

```yaml
stages:
  - stage_id: 0
    additional_config:
      minicpmo_duplex_early_cpu_preprocessing: true
      minicpmo_duplex_split_prefill_decode: true
```

The second option rotates prefill and decode batches inside the existing
Thinker/PD worker without additional P or D services or KV transfer. It
defaults to `false`. CPU preprocessing and encoder placement are independent
of rotation.

Rotation applies only while the Thinker has exclusively native duplex work.
If an ordinary `/v1/chat/completions` request is running or queued, the
Thinker uses its normal scheduling policy for both chat and WebSocket
requests. Rotation resumes when only native duplex requests remain.

Note that the default CUDA Stage 0 profile enables AR generation coalescing
(`ar_default_generation_min_batch_size: 4`, `generation_max_wait_ms: 8`),
which counts combined prefill and decode readiness before rotation splits the
step into a single phase; under moderate concurrency this can increase stall
time if the remaining phase drops below the target batch size. Validate
correction quality as well as busyRTF, first-audio latency and throughput
before recommending this experimental combination.
