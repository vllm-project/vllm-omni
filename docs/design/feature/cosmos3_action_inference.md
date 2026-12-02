# Cosmos3 action inference and readiness

The Cosmos3 pipeline supports opt-in HAS Euler and constant Euler action schedules.
The existing scheduler and full-chunk return path remain the default. Per-action
local times reach zero at different sampling steps; completed positions receive
zero subsequent updates. The optional completed-prefix stop returns only valid
completed actions. Readiness is checked after the Euler update.

The worker-side publisher lives in
`vllm_omni/diffusion/models/cosmos3/action_ready_stream.py`. It accepts only
`{"version": 1, "token": "<32 lowercase hexadecimal characters>"}`. The destination
comes from the trusted startup setting
`VLLM_OMNI_COSMOS3_ACTION_CALLBACK_BASE_URL`, an HTTP(S) origin without credentials,
path, query or fragment. The worker appends `/internal/action_events/<token>`.
Requests cannot select an origin. Redirects and non-2xx responses fail; publishers
close their sessions when inference exits. Token format validation does not prove
that a channel has been issued; the receiving service owns that check.

The core has no dependency on the policy HTTP frontend, client plugin or LIBERO
installation. A separate frontend may create channels and consume these callbacks.
Non-streaming inference does not require callback configuration.

The platform initialization hook accepts optional `od_config`, including the ROCm
override. Existing one-argument calls remain valid. Strict FP32 is opt-in and
retains existing GPU precision defaults when disabled.

Regression coverage lives in `tests/diffusion/models/cosmos3/` and
`tests/platforms/test_rocm_diffusion_worker_env.py`. These CPU-marked cases are
selected by the existing Simple Test sweep; optional CUDA and native-reference
checks require their respective environments.

The native sampler uses `moh_sample_actions_v2`; v1 values do not establish
this completed-device timing contract. Native sampler wall timing synchronizes the worker device before its start and
end timestamps. Input transfer and output conversion remain outside the interval.
Legacy action requests retain support for the diffusion pipeline profiler.

When `return_video` is true (the default), completed-prefix requests run the full
sampling grid so that video latents finish denoising. The returned actions are
still sliced to the requested prefix. Set `return_video=false` to allow the joint
sampler to stop as soon as that prefix completes. Native profiles map the public
signed seed deterministically into NumPy's unsigned 32-bit seed range by modulo
`2**32`; seeds already in that range retain their existing noise sequence.

The existing CPU Simple Test lane selects `tests/` with `core_model and cpu`,
including the model tests in this first layer. It does not require the later
policy HTTP lane, client package or benchmark installation.
