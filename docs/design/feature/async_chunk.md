# Async Chunk

## Table of Contents

1. [Overview](#overview)
2. [Performance](#performance)
3. [Architecture](#architecture)
4. [Configuration](#configuration)
5. [Related Files](#related-files)

## Overview

The `async_chunk` feature enables asynchronous, chunked processing of data across multiple stages in a multi-stage pipeline (e.g., Qwen3-Omni with Thinker → Talker → Code2Wav stages). Instead of waiting for a complete stage output before forwarding to the next stage, this feature allows stages to process and forward data in chunks as it becomes available, significantly reducing latency and improving throughput.

### Early prompt transfer for Qwen3-Omni

An opt-in, single-rank CUDA Thinker can send the merged prompt tensor
through the native MRv2 output worker as soon as the configured Talker
accept layer is available. The transfer owns its host buffer. The worker
waits for the copy event and checks request identity before sending.
The normal output follows in the same queue and owns the sample.

The first packet carries `meta.prefill_fragment` and only the prompt
embeddings. An AR receiver accumulates it without exposing it as a model
input or publishing a scheduler notification. The next packet contributes
the sampled embedding, token IDs, and speech metadata. The Talker then
receives the same complete prompt layout as the ordinary handoff.
A cancellation or a turn with no spoken token terminates silently. A full
output queue falls back to the ordinary handoff before any fragment is sent.

### Chunk Size Definition

- **Prefill Phase**: `chunk_size = num_scheduled_tokens` for chunked prefill processing
- **Decode Phase**: `chunk_size = num_scheduled_tokens = 1` for per-token streaming

For qwen3-omni:

- **Thinker → Talker**: Per decode step (typically chunk_size=1)
- **Talker → Code2Wav**: Accumulated to `codec_chunk_frames` (default=25) before sending. During the initial phase, a dynamic initial chunk size (IC) is automatically selected based on server load to reduce TTFP. Use the per-request `initial_codec_chunk_frames` API field to override.
- **Code2Wav**: Streaming decode with code2wav chunk_size

With `async_chunk`:

- Stages can start processing as soon as chunks are available
- Overlapping execution across stages
- Reduced latency and improved throughput
- Better resource utilization
- Async scheduling: Chunk IO (get/put) overlaps with compute via background threads so the scheduler is not blocked waiting for chunks

## Performance

1. **Reduced Latency**: Next stage can start processing immediately
2. **Streaming Support**: Enables streaming for audio generation
3. **IO-Compute Overlap**: Chunk retrieval happens asynchronously while other requests compute
4. **Non-blocking Scheduler**: Requests waiting for chunks don't block the entire scheduler
5. **Code2Wav Batch Inference**: Supports batched processing in code2wav stage

| Input | Output | Async_chunk enabled | Code2Wav batch size | Max_Concurrency | Prompts | Mean E2E | Mean TTFT | Mean TPOT | Mean TTFP | Mean RTF | Mean ITL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text 100 | text 100+audio | False | 1 | 1 | 50 | 6581.80 | 43.22 | 8.31 | 6459.34 | 0.24 | 8.22 |
| text 100 | text 100+audio | False | 1 | 4 | 50 | 7398.63 | 67.57 | 9.14 | 7285.35 | 0.27 | 9.05 |
| text 100 | text 100+audio | False | 1 | 10 | 50 | 13522.99 | 131.82 | 12.72 | 13410.44 | 0.49 | 12.60 |
| text 100 | text 100+audio | False | 64 | 1 | 50 | 6505.13 | 43.14 | 8.52 | 6395.40 | 0.24 | 8.44 |
| text 100 | text 100+audio | False | 64 | 4 | 50 | 7668.15 | 51.15 | 9.36 | 7562.37 | 0.28 | 9.27 |
| text 100 | text 100+audio | False | 64 | 10 | 50 | 9516.18 | 138.06 | 14.75 | 9409.26 | 0.34 | 14.60 |
| text 100 | text 100+audio | True | 1 | 1 | 50 | 6179.79 | 44.58 | 8.69 | 522.99 | 0.22 | 8.60 |
| text 100 | text 100+audio | True | 1 | 4 | 50 | 7692.69 | 103.96 | 10.22 | 785.85 | 0.29 | 10.12 |
| text 100 | text 100+audio | True | 1 | 10 | 50 | 11152.71 | 685.60 | 17.64 | 1628.88 | 0.41 | 17.62 |

Performance data collected on H800 GPUs through comprehensive benchmarking with cudagraph enabled. text input uses random dataset.

Enabling **async_chunk** (False→True) sharply reduces time-to-first-audio (TTFP)—e.g. ~92% at concurrency 1 (6.5s→0.52s)—and improves E2E latency (e.g. ~6% at conc 1, ~17% at conc 10). RTF (Real Time Factor) also improves with async_chunk on (e.g. ~8% at conc 1: 0.24→0.22, ~16% at conc 10: 0.49→0.41). Enabling **Code2Wav batch size 64** (vs 1) improves E2E and TTFP at higher concurrency when async_chunk is off (e.g. ~30% at conc 10: 13.5s→9.5s E2E, 13.4s→9.4s TTFP).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/performance/qwen3-omni_ttfp_performance.png">
    <img alt="TTFP Performance Data Comparison" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/performance/qwen3-omni_ttfp_performance.png" width=100%>
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/performance/qwen3-omni_rtf_performance.png">
    <img alt="RTF Performance Data Comparison" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/performance/qwen3-omni_rtf_performance.png" width=100%>
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/performance/qwen3-omni_e2e_performance.png">
    <img alt="E2E Performance Data Comparison" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/performance/qwen3-omni_e2e_performance.png" width=100%>
  </picture>
</p>

## Architecture

### Async Chunk Pipeline Overview

The following diagram illustrates the **Async Chunk Architecture** for multi-stage models (e.g., Qwen3-Omni with Thinker → Talker → Code2Wav), showing how data flows through the 4-stage pipeline with parallel processing and dual-stream output:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/architecture/qwen3-omni-async-chunk.png">
    <img alt="Async Chunk Pipeline Architecture" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/architecture/qwen3-omni-async-chunk.png" width=100%>
  </picture>
</p>

**Diagram Legend:**

| Step | Stage Type | Description |
| --- | --- | --- |
| `prefill` | Initialization | Context processing, KV cache initialization |
| `decode` | Autoregressive | Token-by-token generation in AR stages |
| `codes` | Audio Encoding | RVQ codec codes from Talker stage |
| `output` | Final Output | Text chunks or audio waveforms |

### Data Flow

#### Stage 0: Thinker (Multimodal Understanding + Text Generation)

- **Prefill**: Processes multimodal input (text/image/audio/video), initializes KV cache
- **Decode Loop**: Generates text tokens autoregressively
- **Chunk Triggers**: Each decode step (typically `chunk_size=1`) can trigger downstream processing
- **Dual Output**:
    - **Text Stream**: `text_0`, `text_1`, `text_2`... `text_n` streamed to output
    - **Hidden States**: Passed to Talker stage for audio synthesis

#### Stage 1: Talker (Text → RVQ Audio Codes)

- **Prefill**: Receives hidden states from Thinker as semantic condition
- **Decode Loop**: Generates RVQ codec codes autoregressively
- **Accumulation**: Codes accumulate to `codec_chunk_frames` (default=25) before forwarding
- **Dynamic IC**: Initial chunk size auto-selected based on server load to optimize TTFP
- **Output**: `codes` blocks (chunk 0, 1, ... n) sent to Code2Wav

#### Stage 2: Code2Wav (Vocoder Decoder)

- **Non-Autoregressive**: Processes RVQ codes in parallel batches
- **Streaming Decode**: Converts codes to audio waveforms chunk-by-chunk
- **Batching**: Supports batched inference for multiple concurrent requests
- **Output**: Audio segments `audio_0`, `audio_1`, ... `audio_n`

#### Stage 3: Output (Dual Stream)

- **Text Streaming**: `text_0` → `text_1` → `text_2` → ... (user sees response in real-time)
- **Audio Streaming**: `audio_0` → `audio_1` → ... (user hears audio progressively)

### Execution Timeline

```text
Timeline: Parallel vs Sequential

Sequential (async_chunk=false):
[Thinker: ████████████████████]  (2.0s)
                            [Talker: ████████████████████]  (3.0s)
                                                        [Code2Wav: ████]  (1.0s)
Total: 6.0s, TTFP: 6.0s

Async Chunk (async_chunk=true):
[Thinker: ████░░░░████░░░░████]  (2.0s, streaming)
     [Talker: ░░████░░░░████░░]  (3.0s, parallel)
         [Code2Wav: ░░░░████░░]  (1.0s, batched)
Total: ~3.5s, TTFP: ~0.5s

█ = Active computation  ░ = Waiting/idle
```

#### Sequential Flow (for comparison)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/architecture/qwen3-omni-non-async-chunk.png">
    <img alt="Sequential Data Flow" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/architecture/qwen3-omni-non-async-chunk.png" width=100%>
  </picture>
</p>

In sequential mode, each stage must wait for the previous stage to complete entirely before starting.

### Async Chunk System Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/architecture/async-chunk-architecture.png">
    <img alt="Async Chunk Architecture" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/architecture/async-chunk-architecture.png" width=100%>
  </picture>
</p>

### Key Components

1. **OmniConnector**: Inter-stage data transport only
   - Shared memory or other IPC mechanisms
   - **Transport-only API**: `put(from_stage, to_stage, put_key, data)` and `get(from_stage, to_stage, get_key)` (optionally with timeout)
   - **No request-specific state**: Connector does not track put_requests, get_requests, request_payload, finished_requests, or other request-bound metadata; it only performs put/get operations

2. **Runner data plane**
   - `OmniRunnerDataPlane` owns connector I/O, request snapshots and per-request chunk sequence numbers. Keys have the form `{external_req_id}_{stage_id}_{chunk_id}`.
   - The producer publishes outputs in order and releases request state after outstanding sends drain. For resumable speech, the scheduler confirms accepted tokens and segment boundaries with `OmniChunkCommit`.
   - The receiver registers requests from the scheduler, polls the connector and reports readiness and typed prompt updates in `OmniConnectorOutput`. Tensor payloads stay on the worker.

3. **Stage input processors**
   - Processors such as `thinker2talker_async_chunk` and `talker2code2wav_async_chunk` receive the data plane as `transfer_manager`, a request snapshot and model output. They buffer model-specific state by external request ID.
   - Generation processors can supply `meta.next_stage_prompt_ids` when the decoder consumes the full tensor directly (for example, one placeholder token per nonempty acoustic block). An empty list clears the previous prompt. Without this field, the runner derives prompt IDs from `codes.audio`.

4. **Schedulers**
   - `OmniARScheduler` and `OmniGenerationScheduler` share `OmniSchedulingCoordinator`. Before scheduling, it parks requests waiting for input and queues receive registrations. After scheduling, it restores parked requests and clears readiness for consumed inputs.
   - Only downstream stages with an incoming chunk edge wait for chunks. A positive `active_stream_window` limits concurrent receivers. Queued streams begin their input timeout when admitted.
   - Streaming stages use runner transport automatically. A non-streaming worker-to-worker edge still requires `supports_native_mrv2_data_plane` at both ends and `requires_full_payload_input` on the consumer.
   - A chunk processor that derives deltas from cumulative token IDs declares `_requires_full_token_history = True`. This keeps token-only decode steps eligible for publication and preserves the complete prefix after the first emitted chunk, including the terminal flush. Processors consuming per-step codec tensors or explicit token deltas do not need this capability.
   - A processor that sends a cumulative field rather than a delta marks that field in `meta.override_keys`. For example, Nemotron VoiceChat marks `("ids", "all")` so AR receive accumulation replaces its text timeline on each chunk, including the independent terminal flush, instead of concatenating repeated prefixes.
   - Native MRv2 publishes EOF after deferred outputs drain, independently of the last model payload. Chunk processors retain any unsent tail in per-request state and flush it on this empty terminal call. If every frame was already emitted, they publish an empty terminal marker without replaying audio. Connector dispatch prefers the processor's explicit `pooling_output` or `multimodal_output` parameter over a `**kwargs` fallback.
   - A native MRv2 producer can mark its only payload with `meta.finished` and `meta.skip_generation` when the remaining stages have no work. Each receiver completes normally without scheduling a model step and relays the marker to the next stage. Ordinary EOF still allows a coalesced prompt to run. Qwen3-Omni uses this for non-resumable responses that start with `<tool_call>`. A spoken preface still goes to the Talker. Non-streaming Chat Completions omits explicitly skipped audio when the same choice has text or tool calls. Missing audio without a skip marker remains an error.
   - Generation request slots may be released between chunks. Conditioning needed by later chunks must either travel with each chunk (CosyVoice3) or be retained by the decoder under the external request ID (GLM-TTS); the runner's intermediate buffer is not a persistent conditioning cache.
   - The generation scheduler executes each received chunk in one step. When a chunk exceeds the remaining budget, the scheduler defers it intact, even with chunked prefill enabled.
   - A ready chunk larger than the full step budget (`max_num_scheduled_tokens`) can never run. The scheduler checks only the coordinator's `requests_with_ready_chunks`, frees the failed request and emits one terminal error. Placeholder prompts are exempt.
   - A ready AR connector input must also fit the receiving stage's per-request `max_model_len`. Validate the delivered prompt IDs or resized prompt length before applying the metadata and admitting model work. An oversized input produces one request-local terminal ERROR through normal cleanup, with the received length and configured limit. Placeholder lengths remain provisional until input readiness. The scheduler keeps pending error outputs alive through an otherwise empty step so the client receives the failure.
   - Native requests retain the in-flight execution fence: a ready chunk must neither be admitted nor rejected as oversized while a previous execution still owns that request's state. Preserve readiness, deliver the previous execution's valid output first, and reject an oversized chunk on a later scheduling step after the fence clears. Budget deferral must likewise preserve readiness so the unchanged chunk remains eligible for a later step.
   - Budget-based deferral stops scanning the current queue rather than skipping a ready chunk to pack smaller chunks behind it. This preserves queue order at that admission point, but can reduce step utilization under mixed chunk sizes; it does not guarantee priority for the deferred chunk in the next step.
   - Non-chunk prompt inputs, including orchestrator-fed sender-only stages and full-payload inputs, retain their existing scheduling behavior rather than acquiring async-chunk atomicity.

5. **Model Runners**: Handle chunk processing
   - Stage zero has no upstream connector payload to receive. Its output drain must skip receive-side TP broadcasts: native MRv2 materializes output on the reply rank only, so other ranks cannot consume such broadcasts. Downstream async-chunk stages retain receive payload fanout.
   - `OmniARModelRunner` publishes AR outputs through the runner data plane.
   - `OmniGenerationModelRunner` supplies per-request token counts and splits batched multimodal outputs by request.

6. **Qwen3-Omni codec batching**
   - `Qwen3OmniMoeForConditionalGeneration` splits the flat codec input using `seq_token_counts` and pads the codes to `[batch_size, num_quantizers, max_seq_len]`.
   - `Qwen3OmniMoeCode2Wav` returns one waveform per request. Streaming decode uses each request's code length and left context to trim padding and previously decoded samples.

7. **Request status**: `RequestStatus.WAITING_FOR_CHUNK` is added via patch (e.g. in `vllm_omni/patch.py`) so requests waiting for a chunk are not scheduled by the base vLLM scheduler until the chunk is ready.

### Placeholder prewarm

When a request arrives, `Orchestrator._prewarm_async_chunk_stages` submits every downstream stage that receives chunks right away, before any chunk exists. An LLM stage gets a placeholder request:

- its `prompt_token_ids` are zeros of the expected prompt length (`compute_talker_prompt_ids_length`, or `hf_overrides.async_chunk_prewarm_prompt_len` if the stage sets it);
- it carries no multimodal data;
- it waits in `WAITING_FOR_CHUNK` until chunk 0 arrives.

As a result, the downstream request already exists when the first chunk lands. Stages that only send chunks are not prewarmed, because their first real input comes from the orchestrator.

#### Prewarm payload

A stage can also receive data derived from the original request together with its placeholder, and use its idle steps to prepare for chunk 0. MiniCPM-o's Code2Wav uses this to prepare the reference audio (see the MiniCPM-o recipe). The contract spans four layers:

| Layer            | Touchpoint                                             | Behavior                                                                                                                                                                                                                                                                                                                                                                    |
| ---------------- | ------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pipeline config  | `StagePipelineConfig.async_chunk_prewarm_payload_func` | Dotted path to a function taking `prompt` and returning a flat dict of tensors/scalars or `None`. It is resolved in `stage_init_utils` and exposed on the stage client.                                                                                                                                                                                                     |
| Orchestrator     | `_attach_async_chunk_prewarm_payload`                  | Runs on the initial add only. It is skipped on a streaming re-prewarm and for session-owned or resumable requests. It calls the function with the original prompt and adds the result to the placeholder's `additional_information` under flat keys `f"{ASYNC_CHUNK_PREWARM_NS}.{name}"`. If the function fails or returns nothing, the placeholder is submitted unchanged. |
| Scheduler        | `OmniSchedulerMixin._take_async_chunk_prewarm`         | In `add_request`, it pops those keys off a new request, so they never reach the runner's per-request buffer. The payload is delivered once, as an `OmniRequestPrewarm` in `OmniSchedulerOutput.pending_request_prewarms`. Finish and abort drop payloads that were never delivered.                                                                                         |
| Runner and model | `on_requests_added(prewarms)`, `run_idle_prefetch()`   | Optional model hooks in the GPU and NPU generation runners. `on_requests_added` runs right after `on_requests_finished`. `run_idle_prefetch` runs only on a zero-token step that follows another zero-token step, and the runner ignores its return value. A hook exception is logged and never reaches the EngineCore.                                                     |

Constraints for a new integration:

- Return a flat `{name: Tensor | scalar}` dict. The orchestrator turns each name into its own dotted key so that tensor values cross the wire as top-level values in `additional_information`, and the scheduler rebuilds the dict. Do not nest tensors inside containers.
- Treat the payload as a hint. Chunk 0 must still carry everything the stage needs, because the payload is absent after a re-prewarm, for session-owned and resumable requests, and whenever the payload function fails.
- Keep hook work bounded. The hooks run on the forward thread, so a chunk that becomes ready during a hook call waits for it to return.

## Configuration

Enable async chunk mode in the deploy YAML:

```yaml
async_chunk: true
```

The registered `PipelineConfig` owns the async handoff processor functions.
For Qwen3-Omni these are `thinker2talker_async_chunk` and
`talker2code2wav_async_chunk`; deploy YAML only selects the mode and runtime
sizing.

### Configuration ownership

- `async_chunk: bool`: Enable/disable async chunk mode
- `async_chunk_process_next_stage_input_func: str`: Pipeline-owned chunk processor path
- `execution_type: StageExecutionType`: Pipeline-owned runtime family
- `connectors: dict`: Deploy-owned connector definitions
- `max_num_seqs: int`: Maximum number of sequences for concurrent processing in the stage

### Connector Configuration

```yaml
connectors:
  connector_of_shared_memory:
    name: SharedMemoryConnector

stages:
  - stage_id: 0
    output_connectors:
      to_stage_1: connector_of_shared_memory
  - stage_id: 1
    input_connectors:
      from_stage_0: connector_of_shared_memory
```

### Scheduling Under Load

Connector `extra` keys tune when a chunked AR stage admits new requests:

```yaml
connectors:
  connector_of_shared_memory:
    name: SharedMemoryConnector
    extra:
      # AR stage: while >= 32 requests run, a new request waits until 6
      # requests wait or the oldest has waited 100 ms.
      ar_prefill_admission_min_batch: 6
      ar_prefill_admission_max_wait_ms: 100
      ar_prefill_admission_min_running: 32
```

- `ar_prefill_admission_min_batch` / `ar_prefill_admission_max_wait_ms` / `ar_prefill_admission_min_running`: arrivals share one prefill / mixed step instead of each turning a decode step into one. Off unless `ar_prefill_admission_min_batch` > 1, which requires a positive `ar_prefill_admission_max_wait_ms`; below `ar_prefill_admission_min_running` running requests, arrivals are admitted at once. The wait counts against time to first audio, so keep it well under the first chunk's latency (Fish Audio Drama 3 at 128 streams: RTF 0.578 -> 0.513 with the values above).

Single-stage pipelines without a connector set the same three keys in the
stage's `additional_config`. When both sources are present, connector `extra`
overrides `additional_config` per key. The policy remains disabled by default.

#### Coalescing AR Execution Batches

To coalesce both admissions and ongoing AR work, use these settings instead
of `ar_prefill_admission_*`:

```yaml
generation_min_batch_size: 16
generation_max_wait_ms: 6
generation_always_wait_target_batch: false
```

Both AR and generation schedulers accept these keys in stage
`engine_extras.additional_config` or connector `extra`, with connector values
taking precedence for compatibility. Waiting is disabled by default and requires
a batch target greater than one and a positive wait bound. Enabling it together
with active prefill admission batching (`ar_prefill_admission_min_batch > 1`)
or `coalesce_kstep_refill: true` raises a configuration error on AR
stages. Inactive prefill admission settings do not conflict.
The legacy admission-only policy retains its existing behavior when execution
coalescing is disabled. The Ascend two-card MiniCPM-o deployment explicitly
enables K-step refill for its Talker. The policy can defer admission for one
decode step when the batch is nearly full.

For both AR and generation schedulers, a numeric `generation_min_batch_size`
must be in `[1, max_num_seqs]`, including when batch waiting is disabled.
Use `auto` to target up to four requests, bounded by the effective
`max_num_seqs`. The default target is one.
An AR deployment can supply `ar_default_generation_min_batch_size` as a
fallback. The fixed coalescing policy uses this target at TP1/PP1 when it fits
the resolved capacity and neither prefill admission batching nor Talker refill coalescing
is active. Otherwise it runs ready work immediately. An explicit
`generation_min_batch_size` takes precedence and follows the validation above.

The AR gate counts distinct input-ready streams, runnable waiting requests,
and running requests with outstanding token work. In-flight execution alone
does not disqualify an async AR continuation. Input-blocked and finished requests
do not count. This is a candidate count: upstream token budgets and allocation
constraints can produce a smaller execution batch.

Ready work executes when the target is reached or a monotonic wait bound
expires. Below the configured target population, work executes immediately
unless `generation_always_wait_target_batch: true` caps the target at the
registered request count and retains the wait. The deadline does not restart
when more requests become ready; an empty candidate set clears it. Final inputs
share the bounded window.

The V2 AR runner supports this policy with TP1/PP1 and
`generation_coalescing_policy: fixed`. It revisits readiness on scheduler ticks,
so dispatch includes tick granularity and does not block the scheduler thread.
Input/control processing continues during the wait, and deferred steps schedule
zero tokens before any allocation. AR does not support the generation
scheduler's `idle_wait`, regular-batch cap or express scheduling features.

Seeded-request isolation takes precedence: coalescing is bypassed and its
deadline cleared during isolation-controlled solo or drain steps. Only explicit
client seeds marked by upstream's `omni_user_seed` opt into isolation; deployment
default seeds retain normal batching. Streaming text waits and isolation-hidden
queues are excluded from the candidate count. Deferred steps retain upstream's
chunk commits, receiver resumes, terminal cleanup and duplex carry operations.

The default readiness hook supports chunk receivers and orchestrator-fed
Stage 0. For Stage 0 without a connector receive path, queued `WAITING` and `PREEMPTED` requests count as
input-ready; streams parked for another append do not. Unsupported input sources
disable AR batch waiting with a warning. Other input sources can override
`OmniSchedulerMixin._get_coalescing_ready_request_ids()`; it must return a set,
including an empty set before input arrives, and be safe during initialization.

### Code2Wav Batch Configuration

Generation stages use the same `generation_*` settings, configuration precedence,
and batch-target/timeout policy described in
[Coalescing AR Execution Batches](#coalescing-ar-execution-batches). Generation
counts ready requests with no execution in flight. Batch waiting requires TP1/PP1.

- Stateful connector receivers can wait for readiness notifications using
  `fixed` or `idle_wait`.
- Stateless chunk receivers and orchestrator-fed stages check readiness on
  scheduler ticks and support `fixed`.

Inputs yielding `pending_generation` continue without another batch wait.
`generation_max_regular_batch` caps execution batch size.

For optimal performance with async_chunk, the code2wav stage should be configured with batching:

```yaml
stages:
  - stage_id: 2  # code2wav stage
    devices: "1"
    max_num_seqs: 64  # Enables batched audio generation
```

## Related Files

- `vllm_omni/model_executor/stage_input_processors/qwen3_omni.py`: Chunk processing functions (receive `transfer_manager` as first param)
- `vllm_omni/worker/omni_data_plane.py` owns runner publication and cleanup.
- `vllm_omni/core/sched/omni_scheduling_coordinator.py` manages readiness, timeouts and queue restoration.
- `vllm_omni/distributed/omni_connectors/connectors/shm_connector.py`: SharedMemoryConnector (transport-only put/get)
- `vllm_omni/core/sched/omni_ar_scheduler.py` schedules autoregressive stages.
- `vllm_omni/core/sched/omni_generation_scheduler.py`: Generation scheduler with same async chunk pattern
- `vllm_omni/worker/omni_model_runner.py`: V2 model runner with chunk handling
- `vllm_omni/worker/omni_ar_model_runner.py`: V2 autoregressive model runner with native async-chunk output staging
- `vllm_omni/worker/omni_generation_model_runner.py`: V2 generation runner with batch output handling
- `vllm_omni/model_executor/models/qwen3_omni/qwen3_omni.py`: Model implementation with code2wav batching
- `vllm_omni/model_executor/models/qwen3_omni/qwen3_omni_code2wav.py`: Code2wav decoder with batch support
- `vllm_omni/engine/arg_utils.py`: Configuration definitions (async_chunk, worker_type)
- `vllm_omni/config/model.py`: Model config with async_chunk field

Ready AR connector prompts must leave room for one sampling step, including
speculative sampling width. Native generation scheduler outputs carry segment
completion separately from input termination: Code2Wav parks an open resumable
session after a payload-bearing or marker-only segment, and releases it only
after true request termination.

MRv2 request admission carries the scheduler's resumable segment generation to
the native data plane. Re-admitting the same generation preserves the live
ledger and output holds after preemption. A new generation refreshes prompt IDs
and metadata even when computed tokens are nonzero, without releasing pending
output reservations or replacing the uncommitted payload queue.

When a same-generation native resumable request is re-admitted with zero
computed tokens after preemption, discard its unpublished Thinker prefill
accumulator before replaying prompt rows. Retain accepted token history,
output reservations and queued commits; recomputed rows must appear once.
