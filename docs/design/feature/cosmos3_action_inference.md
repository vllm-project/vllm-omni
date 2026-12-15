# Cosmos3 action inference and readiness

The Cosmos3 pipeline supports opt-in HAS Euler and constant Euler action schedules.
The existing scheduler and full-chunk return path remain the default. Per-action
local times reach zero at different sampling steps; completed positions receive
zero subsequent updates. All requested sampling steps execute and the full
action chunk is returned. Readiness is checked after the Euler update.

The worker-side publisher lives in
`vllm_omni/diffusion/models/cosmos3/action_ready_stream.py`. It accepts only
`{"version": 1, "token": "<32 lowercase hexadecimal characters>"}`. The destination
comes from the trusted startup setting
`VLLM_OMNI_COSMOS3_ACTION_CALLBACK_BASE_URL`, an HTTP(S) origin without credentials,
path, query or fragment. The worker appends `/internal/action_events/<token>`.
Requests cannot select an origin. A single request-local sender delivers immutable
CPU snapshots in FIFO order, with at most 16 non-empty events and one cancellation
marker. Sampling does not wait for HTTP. Connect and read timeouts are 200 and
500 ms. Redirects, non-2xx responses and transport errors fail the stream without
retry. The worker waits at most one second after sampling for all acknowledgements.
On failure it cancels pending events; an in-flight POST may already have arrived.
The sender owns and closes its session. Token format validation does not prove
that a channel has been issued; the receiving service owns that check.

Both native LIBERO profiles accept one sample and one output per request.
Batched conditioning and multiple requested outputs are rejected before latent
preparation; the sampler also rejects unexpected batched latents. The batch-one
NumPy noise sequence is unchanged for synchronous and streaming calls.

Both native profiles preserve the JSON prompt's aspect ratio in text conditioning
even if the padded canvas or requested ratio differs. This does not resize the
canvas. Ordinary generation still resolves conflicting metadata to the canvas.

The core has no dependency on the policy HTTP frontend, client plugin or LIBERO
installation. A separate frontend may create channels and consume these callbacks.
Non-streaming inference does not require callback configuration. Callback
streaming requires a single distributed rank. Multi-rank requests fail before
publisher construction on every rank, so a failed rank-zero HTTP callback cannot
leave peers waiting in the next model collective.

The platform initialization hook accepts optional `od_config`, including the ROCm
override. Existing one-argument calls remain valid. Strict FP32 is opt-in and
retains existing GPU precision defaults when disabled. Shared transformer input
dtypes are preserved independently of projection-weight dtypes, including the
timestep embedding output dtype. Request preparation and GEN projection use the
upstream attention-context split; action timesteps still reach the HAS embedding.

Regression coverage lives in `tests/diffusion/models/cosmos3/` and
`tests/platforms/test_rocm_diffusion_worker_env.py`. These CPU-marked cases are
selected by the existing Simple Test sweep; optional CUDA and native-reference
checks require their respective environments.

The native sampler uses `moh_sample_actions_v3`. With `COSMOS3_EXECUTION_TIMING=1`,
worker `policy_timing.infer_ms` runs from action latent preparation through the
last denoising update, synchronizing the device at both boundaries. It includes
in-loop snapshot and enqueue work, but not input transfer, output conversion or
the final callback wait. Streaming workers report the remaining acknowledgment
wait as `policy_timing.callback_drain_ms`, not the total time spent sending HTTP
requests. Earlier contracts do not guarantee this separation.

With timing disabled (the default), no timing synchronization is added and the
diffusion pipeline profiler remains available. When enabled, sampler timing and
the pipeline profiler are mutually exclusive.

Worker traces use a null `clock_domain` when the host boot ID is unavailable.
Do not correlate such timestamps across processes. Trace write failures are
logged without replacing the inference result or original exception.

`return_video` controls video decoding and delivery only. Both video-enabled and
action-only requests finish the full sampling grid and return all 16 actions in
the native profiles. Ready actions may be published during sampling while later
actions continue denoising. Native profiles map the public
signed seed deterministically into NumPy's unsigned 32-bit seed range by modulo
`2**32`; seeds already in that range retain their existing noise sequence.

The first-layer `Cosmos3 · core CPU contracts` lane in
`.buildkite/cuda/test-ready.yml` runs the model and platform regressions and
uploads the checked-out SHA, package versions and JUnit report. It does not
require the later policy HTTP lane, client package or benchmark installation.
The existing Simple Test sweep also selects the CPU-marked cases.
Project CI admission and its result are separate from author-run reports.

A manual real-weight runner is available at
`tests/e2e/online_serving/cosmos3/full_chunk_real_weights.py`. It submits the same
saved image to the core video job API with video on/off and callbacks on/off,
retains the raw action payloads, indexed callback trace and generated MP4s, and
checks full sampling through worker traces. It requires an existing model worker,
checkpoint files and a fixed startup callback origin. The output is a functional
comparison of the four modes, not a closed-loop success or speedup benchmark.
