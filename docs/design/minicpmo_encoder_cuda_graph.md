# MiniCPM-o 4.5 input encoder CUDA graphs

The vision transformer and stateless audio encoder reuse vLLM's encoder graph
manager for exact input shapes. Each encoder retains at most four graphs by
default, and captures on the second call with the same shape and CUDA stream.
Startup profiling can consume slots. Graphs are never evicted: once the cache
is full, other shapes run eagerly for the lifetime of the model.

On CUDA the native duplex profile also enables packed SigLIP and resampler
graphs via `hf_overrides.vision_cuda_graph`. That path retains up to 16 graph
managers and does not consult `encoder_cuda_graph_max_graphs` or
`encoder_cuda_graph_min_free_bytes`. Set `vision_cuda_graph: false` in the
stage 0 HF overrides to disable packed capture. The MiniCPM-o, Realtime-Venus
and Sage-Interaction turn profiles use the checkpoint's vision settings unless
the deployment supplies its own stage 0 HF overrides.

On a singleton append with camera frames and audio, `duplex_overlap_encoders`
lets streaming Whisper run on a side stream while the packed vision encoder
runs on the owner stream. Whisper uses an isolated graph pool. Its static
buffers accept one host submission at a time. A CUDA event orders their reuse
after the previous replay has copied the output embeddings and KV history.

The default MiniCPM-o, Realtime-Venus and Sage-Interaction deployments each
admit up to 16 live sessions and use two Code2Wav replicas on CUDA. The
native MiniCPM-o Talker keeps up to the stage scheduler's maximum number of
sequences in decoder graph views, capped at 16. Each captured view retains its
CUDA graph and buffers. Different metadata or backing storage can use distinct
entries at the same row count.
Start the MiniCPM-o deployment with:

```bash
vllm-omni serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5.yaml
```

This profile uses a one-token minimum for n-gram proposals. On a step with a
native duplex request, the Thinker scheduler drops the proposed drafts before
booking tokens.

The following `--stage-overrides` JSON configures both encoders on stage 0.

```json
{
  "0": {
    "hf_overrides": {
      "encoder_cuda_graph": true,
      "encoder_cuda_graph_max_graphs": 4,
      "encoder_cuda_graph_min_capture_calls": 2,
      "encoder_cuda_graph_min_free_bytes": 1073741824,
      "encoder_cuda_graph_share_pools": true
    }
  }
}
```

`max_graphs` is a nonnegative integer per encoder; zero disables capture.
`min_capture_calls` is an integer of at least two. Increasing it reduces capture
of short-lived shapes. Admission history is bounded to four times `max_graphs`,
so an evicted history entry must accumulate its calls again. Increasing the
graph cap can improve coverage but retains more GPU memory. Existing graphs
are not replaced, avoiding repeated capture costs when traffic changes.

By default, graphs in the same encoder on the same device and replay stream
share a memory pool and capture stream. Different encoders and replay streams
remain isolated. Graph inputs and output buffers are allocated outside capture;
only transient capture allocations share the pool. Returned outputs remain
cloned. A late capture waits for earlier replay work and output clones before
reusing the pool. Set `encoder_cuda_graph_share_pools` to `false` for an A/B
comparison with a separate pool and capture stream per graph.

By default, capture uses vLLM's garbage-collection guard so finalizers cannot
release older CUDA graphs or kernels while a new graph is being recorded. The
guard restores the previous GC enabled state on exit, including when capture
raises.

The graph count is **not a byte limit**. Sharing pools reuses intermediate
storage but does not eliminate per-shape static input and output buffers.
Before a new capture, the adapter checks device-free memory against
`min_free_bytes`, a nonnegative integer (default: 1 GiB; zero disables the check).
Below this floor the call runs eagerly, and a later call may try admission
again. Existing graphs can still replay. This check is conservative about
reusable allocator memory and does not predict capture allocations, reserve
memory, or guarantee that capture fits. Size the floor for the deployment;
disable encoder graphs when their additional memory cannot be accommodated.

Each adapter exposes `get_cumulative_stats()`: graph hits, total misses, hit
rate, graph count, and separate ineligible, capacity, warmup and memory misses.
These include calls rejected before the upstream manager, so a full cache's
lost coverage is visible. Vision uses `vpm._encoder_graph`; audio uses
`_audio_encoder_graph` on the model. The counters are per adapter, not global.

Capture failures propagate the original exception and make that adapter
unusable. Subsequent calls raise without retrying capture or running CUDA eager
work. Restart the worker, optionally with encoder graphs disabled. This is a
fatal contract, not automatic recovery: a failed CUDA capture can leave the
device context unusable. `capture_failures` records this terminal state.

`--enforce-eager` always disables these graphs. CPU, grad/autocast, stateful
streaming audio and the other model-specific eager fallbacks remain unchanged.
The adapter clones graph outputs through upstream postprocessing so retained
embeddings survive later replays.

## Ascend MiniCPM-o duplex vision graphs

On a supported single-device duplex deployment, Thinker gives the unmasked
signatures with one or two 1032-patch slices priority in the existing vision
graph cache, within the configured vision batch limit. The worker captures
them before accepting requests, on the
normal encoder stream, using the configured per-encoder graph limit.
Other vision signatures can still occupy slots left in the cache.

Disabling the NPU encoder graphs, setting their graph limit to zero, or
enforcing eager execution bypasses this startup path.

## Ascend duplex streaming audio graphs

The [dual-910C MiniCPM-o 5.5 profile](../../recipes/OpenBMB/MiniCPM-o-5_5-910C.md)
sets `duplex_audio_encoder_batching` and `duplex_audio_encoder_cuda_graph`
in the Thinker's HF overrides. The streaming encoder captures steady audio
units on Ascend using the configured batch and cache buckets. Other shapes
use eager execution. The colocated duplex path keeps its native audio cache
and encoder.

An NPU failure inside capture requires restarting the stage worker. To
restart in eager mode, set `duplex_audio_encoder_cuda_graph: false` in the
Thinker's HF overrides.
