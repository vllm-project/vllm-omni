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

## MiniCPM-o Quick Start

Start the duplex deployment:

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni \
  --deploy-config vllm_omni/deploy/minicpmo_4_5.yaml \
  --trust-remote-code \
  --port 8091
```

All modes use the standard `minicpmo_4_5.yaml`. The default runs both
encoders inside the Thinker.

### Run MiniCPM-o E and PD on one GPU

To give the audio and vision encoder its own vLLM scheduler on the Thinker's
GPU, set `duplex_encoder_config` in Stage 0's `additional_config`. This single
command starts and stops both engines along with Talker and Code2Wav.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5.yaml --port 8091 \
  --stage-overrides '{"0":{"additional_config":{"duplex_encoder_config":{"max_num_seqs":8,"max_num_batched_tokens":8192,"gpu_memory_utilization":0.15}}}}'
```

Use `"duplex_encoder_config": {}` for the encoder defaults. Omit the key
to return to integrated encoding.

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
to the host-backed EC connector under `/dev/shm`. Vision can run ahead of
prefill. Streaming audio stays ordered and PD waits for the corresponding
reply before building the language input.

Restart the service to change these settings or recover
from an encoder process failure. Keep `duplex_encoder_endpoints` and
`duplex_encoder_instance` unset in this mode.

### Other single-GPU options

For the following options, append one override to the original quick start
command. Both require a single-rank CUDA Thinker.

To run audio and vision in a child process on the Thinker's GPU, use

```bash
--stage-overrides '{"0":{"hf_overrides":{"duplex_encoder_instance":true}}}'
```

The child requires a standard Hugging Face safetensors checkpoint loaded
with `auto` or `safetensors`. Unsupported configurations keep the encoders in
the Thinker. The child shares Stage 0's device and session limit. It has no
separate stage ID or independent parallelism settings.

Scheduled work and speculative vision each use up to 16 MiB of CUDA IPC
memory. Allow space in `/dev/shm` for embedding batches if IPC memory or
events are unavailable or a batch exceeds its slot. If the worker cannot create a
directory there, it uses the system temporary directory.

To keep both encoders in the Thinker and prefetch packed vision on a
dedicated CUDA stream, use

```bash
--stage-overrides '{"0":{"hf_overrides":{"duplex_encoder_instance":"stream"}}}'
```

The stream mode disables vision graph capture and keeps audio in scheduled
order. Restart the deployment to change weights in either opt-in mode.
Omit the override or set it to `false` to restore the default.

The default CUDA deployment sets `cuda_mps: true`. The stage launcher tries
to start a private NVIDIA MPS daemon for colocated stages and continues
without MPS if it is unavailable. Check the startup log for
`Started private MPS` to verify that the daemon started.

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
  --stage-overrides '{"0":{"additional_config":{"duplex_encoder_endpoints":["/tmp/minicpmo-e/0.sock"]}}}'
```

E uses one CUDA GPU per process. Set its `--max-num-seqs`,
`--max-num-batched-tokens` and `--gpu-memory-utilization` independently.
These limits govern encoder work. The deployment's duplex session limit
still governs admission. To add a replica, launch another E with its own
device and socket and add that absolute socket path to the list. Use the
same model, revision and dtype on both sides. Leave `duplex_encoder_instance`
unset. Restart the service and its encoders together when changing weights
or the endpoint list. If E goes down, restore it at the same socket path
and reopen affected audio sessions. Remove a stale socket file only after
confirming the old E process has stopped. The PD worker reconnects on the
next request. A failed connection loses its audio history. Other connections
stay open. A scheduled batch containing a failed audio request must be
resubmitted as new sessions.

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

The option defaults to `false` and accepts a boolean. It also works with the
encoders inside the Thinker process. It changes CPU preparation timing, not
encoder placement, model precision or the API protocol; turn mode is unchanged.
Early preparation requires the in-process executor (`uni`, or a subclass of
`UniProcExecutor`) and a CPU budget of at least four cores. Enabling it on
turn mode, non-Thinker stages, unsupported executors such as `mp`, or CPU
budgets below four cores logs a warning once and leaves the hook unbound,
keeping scheduled preparation.
Unfinished, failed or mismatched work falls back to scheduled preparation.
Existing deployment-specific prefetch behavior remains enabled.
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
Thinker/PD worker; it creates no additional P or D service and requires no
KV transfer. It defaults to `false`; the audio/vision encoders stay inside
the Thinker. CPU preprocessing can be enabled independently of rotation.
Encoder staging is not included.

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
