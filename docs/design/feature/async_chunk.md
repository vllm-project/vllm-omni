# Async Chunk

## Table of Contents

1. [Overview](#overview)
2. [Performance](#performance)
3. [Architecture](#architecture)
4. [Configuration](#configuration)
5. [Related Files](#related-files)

## Overview

The `async_chunk` feature enables asynchronous, chunked processing of data across multiple stages in a multi-stage pipeline (e.g., Qwen3-Omni with Thinker → Talker → Code2Wav stages). Instead of waiting for a complete stage output before forwarding to the next stage, this feature allows stages to process and forward data in chunks as it becomes available, significantly reducing latency and improving throughput.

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
   - Chunk keys and request/chunk lifecycle are managed by **OmniChunkTransferAdapter**

2. **Transfer Adapter Layer**: Extensible abstraction for managing data transfer via connectors
   - **OmniTransferAdapterBase**: Base class with background **recv_loop** and **save_loop** threads;
   - **OmniChunkTransferAdapter**: Chunk-specific implementation that owns the full chunk lifecycle when async_chunk is enabled
     - **Chunk ID and key construction**: Builds keys like `{req_id}_{stage_id}_{chunk_id}` for put/get
     - **Async get**: `load_async(request)` enqueues the request; background **recv_loop** polls the connector (non-blocking); when data is available, updates the request and marks it in `_finished_load_reqs`; scheduler calls `get_finished_requests()` to learn which requests have chunks ready
     - **Async put**: `save_async(pooling_output, request)` admits the request and enqueues a save task; background **save_loop** runs `custom_process_next_stage_input_func` to build the payload (chunk accumulation, e.g. code2wav chunk_size, lives in the processor's per-request state) and performs `connector.put()`
     - **Batched put**: when the processor module also defines `<func>_batch(transfer_manager, pooling_outputs, requests, is_finished) -> list[payload | None]`, the batch form opts in with `per_step_batch = True`, and the stage needs no per-step token updates, `OmniARScheduler` hands a whole step's saves to `save_async_batch`: one queued task and one processor call per step, with payloads in request order. Requests are not snapshotted for it, so an opted-in batch form reads nothing of a request but its ids and takes finishing from the flags it is given; while it runs, every live request is marked in flight as around the single processor, so a cancel's sender cleanup defers to the save loop

3. **Stage Input Processors**: Custom functions that process stage outputs into chunks for different models
   - Receive **transfer_manager** (OmniChunkTransferAdapter)
   - Qwen3-omni reference: `thinker2talker_async_chunk`, `talker2code2wav_async_chunk`

4. **Schedulers**: Modified to handle chunk-based scheduling with async IO-compute overlap
   - `OmniARScheduler`: For autoregressive stages
   - `OmniGenerationScheduler`: For generation stages
   - On the legacy receive path, both schedulers use **OmniChunkTransferAdapter** and **before/after** hooks around scheduling:
     - **Before** `super().schedule()`: `process_pending_chunks(waiting, running)` moves requests waiting for chunks to `WAITING_FOR_CHUNK`, enqueues load tasks for background polling
     - **After** `super().schedule()`: `restore_queues(waiting, running)` restores requests with ready chunks back to waiting/running, `postprocess_scheduler_output(scheduler_output)` attaches cached additional_information and clears chunk-ready flags. Generation stages declaring `supports_pending_generation` retain the ready input until their runner stops reporting it as pending. This capability also serializes executions of that input on the legacy path; ordinary stateless legacy stages retain their existing overlap.
   - **put_chunk** `save_async(pooler_output, request)`; **get_chunk** / **get_chunk_for_generation** `load_async(request)`
   - On the native MRv2 receive path, `chunk_transfer_adapter` is `None`; **OmniSchedulingCoordinator** tracks input readiness from the runner's connector events instead. Its public `receives_chunks` property defines the receive predicate used by both chunk processing and generation scheduling, matching the legacy adapter's public contract. An async coordinator on stage zero is bookkeeping, not evidence of a downstream chunk receiver; sender-only stages and full-payload coordinators are not async-chunk receivers.
   - Both endpoints of a worker-to-worker payload edge must declare `supports_native_mrv2_data_plane`; otherwise the MRv2 runner creates no transport owner. This applies to async chunks and non-async full payloads. A full-payload consumer also declares `requires_full_payload_input` so it waits for the payload before executing its placeholder prompt.
   - A chunk processor that derives deltas from cumulative token IDs declares `_requires_full_token_history = True`. This keeps token-only decode steps eligible for publication and preserves the complete prefix after the first emitted chunk, including the terminal flush. Processors consuming per-step codec tensors or explicit token deltas do not need this capability.
   - A processor that sends a cumulative field rather than a delta marks that field in `meta.override_keys`. For example, Nemotron VoiceChat marks `("ids", "all")` so AR receive accumulation replaces its text timeline on each chunk, including the independent terminal flush, instead of concatenating repeated prefixes.
   - Native MRv2 publishes EOF after deferred outputs drain, independently of the last model payload. Chunk processors retain any unsent tail in per-request state and flush it on this empty terminal call. If every frame was already emitted, they publish an empty terminal marker without replaying audio. Connector dispatch prefers the processor's explicit `pooling_output` or `multimodal_output` parameter over a `**kwargs` fallback.
   - Generation request slots may be released between chunks. Conditioning needed by later chunks must either travel with each chunk (CosyVoice3) or be retained by the decoder under the external request ID (GLM-TTS); the runner's intermediate buffer is not a persistent conditioning cache.
   - **OmniGenerationScheduler atomic scheduling contract**: Connector-delivered async chunks are indivisible scheduling units on both the legacy adapter and native MRv2 coordinator receive paths. Atomicity follows the async-chunk receive contract, not the presence of a legacy adapter. The generation scheduler must either admit a ready chunk in its entirety or defer it intact with its codes and metadata unchanged. This applies to waiting and running requests, including when chunked prefill is enabled. It must never slice a chunk to fit the remaining step token budget, because consumers such as the Qwen3-TTS ICL first chunk validate received chunks against their declared metadata.
   - Oversized rejection inspects only chunks already handed to the scheduler, using the adapter's `requests_with_ready_chunks` on the legacy path or the coordinator's set on the native path. A ready chunk larger than the full step budget (`max_num_scheduled_tokens`) can never be admitted in any step. Such a request is terminated through the standard cleanup path with `FINISHED_ERROR` and exactly one terminal ERROR engine output carrying the rejection reason. Placeholders and requests still waiting for a chunk must not be rejected based on their prompt length.
   - A ready AR connector input must also fit the receiving stage's per-request `max_model_len`. Validate the delivered prompt IDs or resized prompt length before applying the metadata and admitting model work. An oversized input produces one request-local terminal ERROR through normal cleanup, with the received length and configured limit. Placeholder lengths remain provisional until input readiness. The scheduler keeps pending error outputs alive through an otherwise empty step so the client receives the failure.
   - An AR receiver that gets the finish marker before any consumable chunk (metadata-only chunks do not count) has no input to run: the upstream request ended before producing any (an empty Thinker answer, for example). The receiver marks it with `terminal_without_input` in every session mode. For a non-resumable request (`request.resumable` is false, including ordinary requests on a `turn` deployment), the scheduler must finish the unstarted request with `FINISHED_STOPPED` and one zero-token `STOP` output instead of running its placeholder prompt; a finish without its own output would be reported as `ABORT`. Resumable sessions keep their per-segment handling, except that an empty final segment now ends through the same zero-token `STOP` output instead of a synthesized `ABORT`. This happens before the `max_model_len` check, since only the placeholder length is known. The request's own terminal is still published downstream, although the request never held a model slot. If the downstream stage waits on a placeholder prompt, the chunk processor must send that terminal as an explicit empty payload, which clears the placeholder; omitted fields do not (Qwen3-Omni's Talker sends empty codes to Code2Wav).
   - Native requests retain the in-flight execution fence: a ready chunk must neither be admitted nor rejected as oversized while a previous execution still owns that request's state. Preserve readiness, deliver the previous execution's valid output first, and reject an oversized chunk on a later scheduling step after the fence clears. Budget deferral must likewise preserve readiness so the unchanged chunk remains eligible for a later step.
   - Budget-based deferral stops scanning the current queue rather than skipping a ready chunk to pack smaller chunks behind it. This preserves queue order at that admission point, but can reduce step utilization under mixed chunk sizes; it does not guarantee priority for the deferred chunk in the next step.
   - Non-chunk prompt inputs, including orchestrator-fed sender-only stages and full-payload inputs, retain their existing scheduling behavior rather than acquiring async-chunk atomicity.

5. **Model Runners**: Handle chunk processing
   - Stage zero has no upstream connector payload to receive. Its output drain must skip receive-side TP broadcasts: native MRv2 materializes output on the reply rank only, so other ranks cannot consume such broadcasts. Downstream async-chunk stages retain receive payload fanout.
   - `OmniGPUModelRunner`: Processes chunks in AR stages
   - `GPUGenerationModelRunner`: Processes chunks in generation stages
     - Uses `ubatch_slices` from `get_forward_context()` to track per-request sequence lengths in batched inference
     - Reuses `ubatch_slices_padded` for code2wav batching to properly split batch outputs
     - Handles list-type multimodal outputs: iterates through requests and assigns corresponding tensor to each
     - Improved request state management: removes unscheduled and finished requests from input batch

6. **Model Implementation**: Model-specific chunk handling
   - `Qwen3OmniMoeForConditionalGeneration`: Main model with async_chunk support
     - **Code2Wav stage batching**: Uses `ubatch_slices` to construct batched codec codes tensor `[batch_size, 16, max_seq_len]`
     - **Batch output handling**: `generate_audio()` returns `list[torch.Tensor]`, one audio tensor per request
     - **Multimodal outputs**: Returns list of audio tensors for batch processing instead of single concatenated tensor
   - `Qwen3OmniCode2WavDecoder`: Audio generation model
     - `chunked_decode()` and `chunked_decode_streaming()`: Return `list[torch.Tensor]` (one per request)
     - Uses `ubatch_slices` to split batched waveform output into per-request audio chunks
     - Each request gets correctly sized audio based on its code sequence length: `waveform[:, :, :code_seq_len * total_upsample]`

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

The default readiness hook supports legacy async-chunk receivers, native
async-chunk coordinators, and orchestrator-fed Stage 0. For Stage 0 without a
connector receive path, queued `WAITING` and `PREEMPTED` requests count as
input-ready; streams parked for another append do not. Unsupported input sources
disable AR batch waiting with a warning. Other input sources can override
`OmniSchedulerMixin._get_coalescing_ready_request_ids()`; it must return a set,
including an empty set before input arrives, and be safe during initialization.

### Code2Wav Batch Configuration

Generation stages use the same `generation_*` settings, configuration precedence,
and batch-target/timeout policy described in
[Coalescing AR Execution Batches](#coalescing-ar-execution-batches). Generation
counts input-ready requests with no execution in flight. Transport support differs:

- **V2 with legacy transport:** stateful and stateless TP1/PP1 stages support the `fixed` policy.
  Readiness is polled on scheduler ticks without blocking or consuming deferred
  inputs. Async-chunk receivers and orchestrator-fed Stage 0 are supported;
  other input sources can use the readiness hook described above.
- **Native MRV2:** requires a stateful TP1/PP1 stage and retains notification-inbox
  waiting, including the MRV2-only `idle_wait` policy.

Legacy-transport inputs yielding `pending_generation` continue without another batch wait
for the same input. `generation_max_regular_batch` caps execution batch size;
first-chunk express scheduling retains its native MRV2 scope.

For optimal performance with async_chunk, the code2wav stage should be configured with batching:

```yaml
stages:
  - stage_id: 2  # code2wav stage
    devices: "1"
    max_num_seqs: 64  # Enables batched audio generation
```

## Related Files

- `vllm_omni/model_executor/stage_input_processors/qwen3_omni.py`: Chunk processing functions (receive `transfer_manager` as first param)
- `vllm_omni/distributed/omni_connectors/transfer_adapter/base.py`: OmniTransferAdapterBase (recv_loop, save_loop, load_async, save_async)
- `vllm_omni/distributed/omni_connectors/transfer_adapter/chunk_transfer_adapter.py`: OmniChunkTransferAdapter (process_pending_chunks, restore_queues, postprocess_scheduler_output)
- `vllm_omni/distributed/omni_connectors/connectors/shm_connector.py`: SharedMemoryConnector (transport-only put/get)
- `vllm_omni/core/sched/omni_ar_scheduler.py`: AR scheduler with chunk_transfer_adapter
- `vllm_omni/core/sched/omni_generation_scheduler.py`: Generation scheduler with same async chunk pattern
- `vllm_omni/worker_v2/omni_model_runner.py`: V2 model runner with chunk handling
- `vllm_omni/worker_v2/omni_generation_model_runner.py`: V2 generation runner with batch output handling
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
