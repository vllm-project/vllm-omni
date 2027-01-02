# Async Omni Output Materialization

Omni AR and generation stages use Model Runner V2. The former V1 background
builder and its GPU/NPU/XPU runners have been removed. Model-owned flags from
that implementation do not enable a V1 fallback.

V2 snapshots and materializes stage outputs through `OmniAsyncOutput` and the
native output worker. Model states preserve request-local payload ownership
before graph or persistent buffers can be reused. Output snapshots retain the
storage and copy events required until CPU outputs become available.

## MRv2 native output ownership

Both `NativeOutputWorker` and the runner's inline finalizer used by multi-rank
executors call `OmniRunnerDataPlane.publish_output()` to publish materialized
inter-stage payloads. The data plane owns enqueueing and alias cleanup. After
enqueueing succeeds, it clears `pooler_output` only when a native send path
exists and that field aliases the same inter-stage payload list. Otherwise,
the scheduler would serialize those tensors again alongside text output.
Independent pooling results, client-facing `multimodal_outputs`, and inline
payloads for stages without a native send path remain available. Terminal
ordering and payload delivery stay owned by the native data plane.

`OmniAsyncOutput.get_output()` assigns the same list to `pooler_output` and
`inter_stage_outputs` in both full-payload branches, including model-owned
snapshots. Producer tests protect this identity contract. Async-chunk output
already leaves `pooler_output` empty. Publication does not compare tensor
contents or discard separately constructed pooling lists.

Enqueueing transfers a reference to `_NativeOutputBatch`; it does not wait for
downstream delivery. Clearing a field on the returned model output neither
clears the queued list nor its per-request entries. The queue retains those
objects until the output worker consumes them, including batches with absent
payloads for some requests. Delivery completion and terminal cleanup retain
their existing ordering; publication adds no synchronous delivery wait.

## AR and generation stage behavior

The AR runner can publish model-declared client keys even for a text stage.
For sparse audio it routes rows by request ID. Requests absent from the sparse
declaration receive no payload. On audio stages, a request whose declared
waveform field is missing (`None`) or omitted due to list misalignment keeps
valid metadata such as the sample rate while omitting its hidden states so
later stages cannot interpret them as audio.
The generation runner publishes final audio through `multimodal_outputs` only.
Returning the same audio through the pooling channel can duplicate it during
output accumulation.

MRv2 AR output also honors the model's `omni_pooler_payload_include_hidden`
contract, in conjunction with the sampler's `include_hidden_states` flag.
Opting out omits hidden-state output copies, while logits and sampling continue
to receive the original hidden states. Models without the flag retain the
existing hidden-state payload behavior.

Preprocessing exposes each request's one-dimensional device positions as
`_omni_positions` so learned embeddings can follow the corrected decode
position after a rejection. For multi-axis rotary positions the slice comes
from the input batch's sequential positions.
If adaptive verification compacts the batch, preprocessing resolves the
request boundaries once, before any rejection counts exist. Positions,
token IDs, embeddings and writes back to the input buffers use the same
boundaries. Only a nonzero redistributed draft budget requires reading
device offsets, and only when a request needs preprocessing. Identity
decode skips that read.

During speculative verification, each request keeps the leading
`query_start_loc[i + 1] - query_start_loc[i] - num_rejected[i]` rows.
Adaptive verification can redistribute drafts on device. The CPU schedule is
an upper bound and CPU offsets can reflect a different split. The runner saves
the device offsets with the rejection counts before reusing the input buffers.
`OmniAsyncOutput` reads that snapshot after the copy event for both full
payloads and async chunks. Output hooks that ignore `request_token_spans`
can package conditioning without reading compacted offsets back to the host
before sampling.

The same spans apply to hidden states, batch-flat token tensors and request
lists of token deltas such as `codes.mel`, `hidden_states.latent` and the
latent position ledger, including tensors nested in a request's list.
A request-local `codes.audio` tensor carries token rows when paired with a
token-aligned `meta.codec_frame_valid` vector. The vector can come from a
list inside `meta` or from the request's own metadata dictionary.
Without that ledger it can be a cumulative snapshot whose consumer reads
only the new tail. Preserve that history, static conditioning and client
media even when their lengths equal the query width. Full-payload stages
snapshot pre-step `req_states.num_computed_tokens.gpu` before
`postprocess_sampled()` advances device progress so `full_payload_token_ranges`
remain aligned across draft rejections. Models using base
`OmniModelState.run_postprocess` with `postprocess_batch_mrv2` (or opting in via
`postprocess_after_spec_sample = True`) defer `run_postprocess` from
`execute_model()` to `sample_tokens()` so per-step state updates exclude
rejected draft rows.

Qwen2.5-Omni excludes the closing token from Talker conditioning at a
stop or length limit. Speculative verification can produce a hidden row
for that token even though ordinary decoding finishes before its next
forward pass. The Talker uses text EOS followed by PAD, including when the
length limit leaves no reply rows.

A request can also opt into its own last-layer hidden states with
`SamplingParams.extra_args["return_hidden_states"]`, which the engine-core
side lifts onto `OmniEngineCoreRequest.return_hidden_states`. RL teacher
rollouts use the tensor for on-policy distillation. The AR runner returns the
request's prefill rows once, on the step that completes its prefill, under
`multimodal_output["teacher_hidden_states"]`; requests that did not opt in pay
no copy. The key is separate from the reserved `hidden_states` payload nest,
so pooler entries in the same slot are untouched. A later prefill chunk or a
prefix-cache hit lacks rows of that step's tensor and raises instead of
returning a partial payload: engines serving the opt-in run with chunked
prefill and prefix caching disabled.

Async-chunk output splits each request payload between the inter-stage and
client channels using fixed allowlists of final-output roots in
`vllm_omni/utils/mm_outputs.py`. A model whose client-side consumer reads other
per-step outputs declares them in `omni_client_multimodal_output_keys`, a tuple
of unique, non-empty, complete flattened keys (`codes.audio`, not `codes`).
Those keys are copied to the client channel for every request and remain in
the inter-stage payload. Nemotron
VoiceChat declares its function-call token and tool-result acknowledgement
this way; without the declaration, the duplex data plane never sees a call.

The MRv2 generation runner has its own control-only fast path. Both its
control-only and cached-request zero-token paths deliver pending request
prewarms after finished-request cleanup and run optional idle prefetch only on
consecutive idle steps. Dummy/profile runs do not enqueue or execute prewarms,
but a dummy run with scheduled tokens clears the idle flag so the next real
idle step cannot prefetch while that work may still be in flight.
Warmup uses the forward thread, stream and inference mode; failures log once
per hook at warning level (subsequent failures at debug) and leave the inline
reference preparation path available. Connector and auxiliary-output work
still runs on every idle step.

## Native resumable Qwen3-Omni output

For native MRv2 resumable requests, the connector sender rank retains completed
step payloads until the scheduler returns accepted token IDs and the segment
decision. The data plane publishes committed payloads in order. Other TP ranks
participate in request cleanup without retaining unpublished output queues.

A segment marker pauses receiver polling until the current segment has been
processed. This prevents the next Talker prompt or Code2Wav chunk from
overwriting unconsumed data. Resumable DFlash speech requires async chunks,
synchronous AR scheduling, disabled Thinker prefix caching, PP=1, and eager
Thinker and drafter execution. The optional
`qwen3_omni_moe_resumable` pipeline uses the same runner transport and segment commits.

The CUDA TP1/TP2 hardware results used vLLM 0.33.0 and require revalidation on
the current vLLM 0.34 runtime. See the
[configuration requirements](../../user_guide/examples/online_serving/qwen3_omni.md#dflash-thinker-decoding)
and [validation report](../qwen3_omni_dflash_validation.md).

## Related files

- `vllm_omni/worker/omni_ar_model_runner.py`: AR output snapshots and materialization.
- `vllm_omni/worker/omni_generation_model_runner.py`: Generation output and idle steps.
- `vllm_omni/worker/native_output_worker.py`: Native output worker lifecycle.
- `vllm_omni/worker/omni_data_plane.py`: Payload publication and delivery ownership.
- `vllm_omni/platforms/npu/worker/npu_generation_model_runner.py`: NPU generation outputs.
- `tests/worker/test_omni_ar_model_runner.py`: AR output ownership tests.
- `tests/worker/test_omni_generation_model_runner.py`: Generation and idle-step tests.
- [Async Chunk](async_chunk.md): Inter-stage chunking and scheduling design.
- [Automatic Prefix Caching](prefix_caching.md#implementation): Stage-output cache lifecycle.
