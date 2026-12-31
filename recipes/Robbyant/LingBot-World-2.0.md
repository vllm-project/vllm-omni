# LingBot-World 2.0

> Offline and streaming interactive world generation

## Summary

- Vendor: Robbyant
- Model: `robbyant/lingbot-world-v2-14b-causal-fast-diffusers`
- Task: image-conditioned interactive world generation
- Modes: offline trajectory replay and stepwise one-request streaming
- Hardware validated: NVIDIA H200 and B200
- Maintainer: Community

The checkpoint is separately licensed under CC BY-NC-SA and restricted to
non-commercial use. The vLLM-Omni integration code remains Apache-2.0.

## Which path to use

There are two ways to drive this model, each documented in its own section
below.

- **Realtime stepwise** — see [Streaming video serving](#streaming-video-serving).
  The suggested path: one `WS /v1/realtime/video` session produces the whole
  rollout, one video chunk per AR block. Mid-session camera control uses
  structural SE3 `session.interaction` payloads; optional
  `camera_action_script` remains for request-scoped WASD scripts.
- **Offline** — see [Offline generation](#offline-generation). Replays a fixed
  pose/intrinsics trajectory in one request and writes an MP4. Use it when the
  camera path is known up front and streaming is not needed.

## Offline generation

The offline path consumes one source image and an action directory containing
`poses.npy` with shape `[frames, 4, 4]` and `intrinsics.npy` with shape
`[frames, 4]`.

```bash
python examples/offline_inference/diffusion/lingbot_world_v2.py \
  --prompt "The camera moves slowly forward through the scene." \
  --image /path/to/first_frame.png \
  --action-dir /path/to/actions/forward \
  --num-frames 81 \
  --output lingbot_world_v2.mp4
```

The current causal-fast checkpoint uses four DMD sampling steps. Raw frame
counts must be `9 + 12k` for a non-negative integer `k`; for example, 129 frames
produce eleven AR blocks. Both camera files must contain the same number of
source frames, at least as many as requested and at most 4096. The runtime
consumes only the prefix needed by the request. Longer rollouts also require
sufficient device memory. Finite requests have a 512 MiB limit per rank
for the FP32 initial noise buffer. Reduce the frame count if the pipeline
rejects a request over this limit. Conditioning and KV caches use additional
memory.

Finite offline and stepwise requests draw their complete initial noise
before denoising and take one slice per chunk. Re-noising uses the same
generator. The request owns a temporary FP32 buffer proportional to its
latent frame count (about 18.8 MiB per rank for the 201-frame, 464×832
Example 03 workload). The buffer is released after use or request cleanup.

## Experimental SM90 serving

The [stepwise deployment](../../vllm_omni/deploy/lingbot_world_v2_stepwise.yaml)
selects a profile from the visible devices. A single visible GPU uses eager BF16
without SageAttention. On CUDA the optimized profiles require every selected
device to be SM90 and the SageAttention and Gluon dependencies to be available.
Automatic A2 selection requires every visible NPU to report an Ascend 910B model.

Explicit topology takes precedence over automatic selection. Device assignments,
parallel settings and parallel strategies set in the deploy YAML, including a
`base_config` overlay, or on the command line are preserved as written. On CUDA,
automatic selection falls back to `single` (eager BF16) if the NVML capability
lookup fails or FlashAttention resolves to FA2.
It also keeps `single` when stage 0 sets a LoRA adapter, weight transfer, CPU offload,
a size other than 480x832 or KV reuse, which the SM90 profiles would override or reject.

| Visible devices | Automatic profile | Execution |
| --- | --- | --- |
| 2 or 4 compatible SM90 GPUs | `sm90_sp2` or `sm90_sp4` | Compiled, selective FP8, SageAttention |
| 2 ROCm GPUs | `bf16_sp2` | Compiled BF16 |
| 4 Ascend A2 devices | `a2_sp4` | Eager BF16, text encoder offload |
| 8 Ascend A2 devices | `a2_sp8` | Eager BF16, resident weights |
| Other counts, unsupported devices, missing dependencies, failed NVML lookup or FA2 | `single` | One device, eager BF16 |

Each three-latent block uses four denoising probes and a full clean KV
writeback. The SM90 profiles reject last-step KV reuse.

The tested stack used vLLM 0.35.0, torch 2.14.0+cu132, Triton 3.8.0
with Gluon, and [SageAttention](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5)
built for SM90. Install the matching `_fused` and `_qattn_sm90`
extensions in each worker's Python environment. Check them before starting
the server.

```bash
python -c 'import torch; from sageattention import _fused, _qattn_sm90; from triton.experimental import gluon'
vllm serve robbyant/lingbot-world-v2-14b-causal-fast-diffusers \
  --omni --deploy-config vllm_omni/deploy/lingbot_world_v2_stepwise.yaml
```

To pin a profile regardless of how many cards are visible, append this option.
For a one-GPU launch on a larger host use `single`. The historical two-GPU BF16
control uses `bf16_sp2` on CUDA as well as ROCm.

```bash
--stage-overrides '{"0":{"lingbot_profile":"sm90_sp4"}}'
```

The optimized path requires local multiprocessing,
resident immutable weights, width-sharded VAE decoding and 160-token pages.
An SM90 profile requires FA3 or FA4 and effective 160-token KV pages at
startup. It fails with an explicit error if either is incompatible, instead of
reducing the page size or changing profile.
Automatic selection keeps `single` on CUDA when a LoRA adapter or weight transfer is configured.
Startup rejects a configured LoRA adapter, and requests with LoRA fail before
generation. The deployment uses online FP8 projections with BF16 camera injectors and C2WS layers.
Persistent KV stays BF16. Steady attention packs fresh temporary INT8 Q/K
and FP8 V on each forward. Expect numerical differences from BF16.
The four-entry camera history adds about 5.45 GiB per session per rank.
Use regional block compilation or eager execution. Full-transformer compilation
is unsupported. Validate quality and memory on the intended trajectories and
session lengths before deployment.

## Ascend A2 stepwise serving

Use the same `--deploy-config vllm_omni/deploy/lingbot_world_v2_stepwise.yaml`
on four A2 devices. The `platforms.npu` section selects BF16 Ulysses SP4
and eager execution. It offloads the text encoder before denoising and
reserves a smaller KV budget to leave space for VAE activations. Each block
retains three latent frames and a full clean KV writeback. The standard
width-sharded decoder runs without the CUDA optimizations.

## Experimental Ascend A5 block-sparse attention

On eight Ascend A5 devices, explicitly select `a5_sp8` for eager BF16
stepwise inference. The profile keeps 832x480 and dense self-attention by
default. To enable MindIE-SD block-sparse attention (BSA) at 1280×768, run:

```bash
vllm serve robbyant/lingbot-world-v2-14b-causal-fast-diffusers \
  --omni --deploy-config vllm_omni/deploy/lingbot_world_v2_stepwise.yaml \
  --stage-overrides '{"0":{"lingbot_profile":"a5_sp8","model_config":{"ar_diffusion_width":1280,"ar_diffusion_height":768,"lingbot_bsa_keep_ratio":0.5}}}'
```

Send requests with explicit width and height matching the stage. For a
dense comparison, keep the same dimensions and omit `lingbot_bsa_keep_ratio`
as in the benchmark below, or set it to `1.0`.
Use the NPU requirements with MindIE-SD's explicit block-mask
operator. Disable WorldKV, first-block sharing, last-step reuse, superpages
and leased post-attention. The streaming decoder independently checks
pixel output eligibility and falls back to native output when needed.

BSA requires the checkpoint's recent window and sink size. Leave
`ar_diffusion_kv_config.window_chunks` and `sink_chunks` at their defaults
and keep `reset_at_boundary` disabled. The pipeline checks the effective
settings after superpage fallback and before KV allocation.

The keep ratio must be in `(0, 1]`. Multiply it by the total number of
128-token KV blocks and round up. Always keep the blocks covering the
first latent frame and the three frames of the current chunk, even if
they exceed this budget. At 1280×768 a full window has 540 blocks.
A ratio of 0.5 keeps 30 first-frame blocks, 90 current blocks and 150
history blocks per query block and local head.

The first five chunks use dense attention. From the sixth chunk onward,
each local head ranks the remaining history blocks for each query block
by the dot product of their mean K and Q vectors. Each layer recomputes
the top-k selection and mask on every denoising probe and clean KV
writeback. MindIE-SD applies a single softmax over all retained tokens.
BSA keeps the full KV cache and can change generated frames.

We ran upstream LingBot-World v2 examples 00, 02 and 03 with the forward
camera preset and seed 42 on eight Ascend A5 devices (BF16, SP8, TP1).
Both modes used the same valid-page gather path. Each row covers a separate
run on these three selected inputs, with one successful 40-chunk session
per input and mode. We measured client-side inter-chunk intervals for
chunks 13–39 (one-based) and averaged the three case medians equally.

| Resolution | Measured revision | Dense | BSA (0.5) | Latency change |
| --- | --- | ---: | ---: | ---: |
| 1280×768 | `082257bdf` | 2,321.4 ms | 1,623.3 ms | −30.07% |
| 1280×768 | `9679fe92f` | 2,297.4 ms | 1,586.0 ms | −30.96% |

At 1280×768, start with a ratio of 0.5 and check output quality. The
latest run achieved a 1.45× speedup. Its steady-state real-time factor
was 2.11 at 16 fps (750 ms per 12-frame chunk), so generation was still
slower than playback.

Other resolutions are unvalidated. Set both `ar_diffusion_width` and
`ar_diffusion_height` in the stage's `model_config` and restart the worker.
Both dimensions must be multiples of 16 and the three-frame token count
must divide evenly across eight ranks. The deployment-only
`lingbot_max_pixel_area` defaults to 399360 and is 983040 in `a5_sp8`.
At startup, both dense and sparse stepwise deployments require positive
cache dimensions that fit the effective area limit.
Raising this ceiling requires A5 BF16 eager SP8 TP1 step execution.
Implicit aspect-ratio sizing and the offline area limit stay unchanged.
Check memory admission, operator support, quality and latency for each
new shape and ratio.

## Experimental KV writeback reuse

To reuse KV from the final denoising step instead of running the additional
clean-latent writeback, pass this option in the `model_config` supplied to
`Omni` or `AsyncOmni`:

```python
model_config = {"lingbot_reuse_last_step_kv": True}
```

The default is `False`. The value must be a boolean, not a string or integer.
It is validated and fixed when the pipeline instance is constructed; changing
it requires a new instance. It is not a per-request `extra_args` option.
The previous `VLLM_OMNI_LINGBOT_REUSE_LAST_STEP_KV` environment variable is no
longer read.

This experimental mode stores the final noisy probe's KV rather than clean
`x0` KV, so generated outputs can differ. The four denoising steps, chunk
boundaries, and paged-context finalization remain the same.

## NPU host lengths

LingBot paged attention on NPU uses the valid query and KV lengths already
available to the forward, avoiding per-layer device reads.

## Optional Ascend Q/K RMSNorm fusion

LingBot supports Ascend Q/K RMSNorm fusion **only in eager mode**. Leave
`lingbot_npu_fused_rmsnorm` disabled when using `torch.compile`.

To enable fusion for the self-attention and cross-attention Q/K projections,
use these settings on the streaming stage.

```yaml
enforce_eager: true
model_config:
  lingbot_npu_fused_rmsnorm: true
```

`lingbot_npu_fused_rmsnorm` defaults to `false`. The pipeline validates and
applies this option at construction time. Requests cannot override it.
The fused operator requires TP1 and NPU tensors. FP16 and BF16 inputs accept
weights of the same dtype or FP32; FP32 inputs require FP32 weights. Other
devices, tensor-parallel sizes and dtype combinations use the original
normalization implementation.

The NPU adapter calls `torch_npu.npu_rms_norm` over the full projected feature
dimension before splitting attention heads. Fused arithmetic can change
generated outputs, so bitwise equivalence is not guaranteed. Validate output
quality and measure off/on performance on the target deployment before
enabling this option.

## Experimental Ascend SP8 output paths

Two independent, default-disabled options are available for the eight-rank
streaming path. They are candidates for device validation and do not establish
a measured speedup or realtime acceptance. A working NPU attention backend is
a prerequisite; the NPU enablement work is tracked in
[#8112](https://github.com/vllm-project/vllm-omni/pull/8112).

Set these on the streaming stage's `model_config`, rather than per-request
`extra_args`:

```yaml
model_config:
  lingbot_npu_pixel_output_mode: native
  lingbot_npu_leased_post_attention: false
```

`lingbot_npu_pixel_output_mode` accepts:

| Mode | Final output behavior |
| --- | --- |
| `native` | Existing floating-point All-Gather and pixel conversion on every rank. |
| `root_float` | Preserve the floating-point All-Gather; only group rank zero assembles, converts and copies pixels to CPU. |
| `root_uint8_allgather` | Convert each spatial shard to uint8 before the final All-Gather; rank zero assembles and copies the result. |
| `root_uint8_p2p` | Convert each shard to uint8, then use batched point-to-point send/receive to collect only on rank zero. |

The non-native modes require eight-rank NPU width sharding, a streaming VAE
with `patch_size: null`, and a request-owned decode cache. Unsupported geometry selects
the native path before decoder execution. Every rank still runs the complete
local decoder, halo exchange and temporal-cache update. Non-output ranks
return chunk metadata without a video payload. VAE attention collectives,
frame counts, encoding FPS and camera sampling stay on their existing paths.
Pixel conversion retains the original clamp, decoder-precision arithmetic,
FP32 scaling and rounding order.

`lingbot_npu_leased_post_attention: true` requires SP8, TP1 and the native
BF16 `self.o` projection. It captures projection, residual, camera affine and
normalization using two independent buffer slots and graph pools. The reverse
All-to-All reassembly writes the fixed projection input; cross-attention reads
borrowed graph outputs until its residual has been submitted. Completion events
prevent slot reuse while any consumer remains in flight. The graph does not
capture communication, KV writeback or VAE-cache advancement.

Changed parameter owners, callable code, LayerNorm backend settings, or an
execution failure abort the candidate; there is no mid-execution fallback.
After a submitted operation fails, failure handling retains active tensor owners
until process teardown, and the caller propagates the original exception.

Failure handling is local to the LingBot model implementation and requires no
environment variables or file-reporting channel. The serving deployment remains
responsible for terminating its eight-worker launch and starting fresh workers
before admitting another request after an irrecoverable execution failure.
Automatic worker restart is not part of these experimental output paths.

These experimental modes require eight-rank correctness, paired model timing
and lifecycle validation before enabling them in a serving deployment. CPU
ownership tests alone do not provide that acceptance.

Validate each pixel mode independently against `native`, with leased graphs
disabled. Validate leased graphs separately with native pixel output before
testing a combination. Use consecutive chunks and compare latent tensors,
pre-encoding RGB bytes, frame counts, and PTS; also exercise cancellation,
disconnect, close/reopen, window sliding, and prompt changes. All eight ranks
must retain their decoder and temporal-cache work throughout these checks.

The CPU contracts can be run without weights or NPU initialization:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 python -m pytest \
  --noconftest -c pyproject.toml -o addopts='' \
  tests/diffusion/models/lingbot_world/test_lingbot_pixel_output.py \
  tests/diffusion/models/lingbot_world/test_lingbot_leased_post_attention.py \
  tests/diffusion/models/lingbot_world/test_lingbot_world_imports.py -q
```

This isolated command omits the repository's integration fixtures. In a full
development environment, run the same files with the normal fixtures and
`-m "core_model and diffusion and cpu" --run-level=core_model` instead. Neither
command establishes eight-rank HCCL or model-performance acceptance.

## Streaming video serving

The stepwise path keeps AR-Diffusion paged KV but issues **one** request for
the whole rollout: `prepare_encode` runs once, then every AR block is four DMD
steps followed by one streamed chunk. Identity metadata uses
`session_id = request_id` with contiguous `chunk_index` values from zero.
Camera motion can be request-scoped (`camera_action_script` / `action_path`) or
updated mid-session via `session.interaction`.

With one visible GPU the command below runs in eager BF16 without SageAttention.
The same command [selects a profile](#experimental-sm90-serving) on multi-device hosts.

```bash
vllm serve robbyant/lingbot-world-v2-14b-causal-fast-diffusers \
  --omni \
  --deploy-config vllm_omni/deploy/lingbot_world_v2_stepwise.yaml \
  --port 8000
```

`--deploy-config` is required: the `lingbot_world` pipeline deliberately
registers no default deploy config, so offline replay keeps its request-mode
topology when no deploy config is given, and the
stepwise serving topology is only ever an explicit choice.

Clients then use the generic WebSocket protocol documented in
[`docs/serving/streaming_video_output_api.md`](../../docs/serving/streaming_video_output_api.md):
`session.start` begins one rollout and each AR block arrives as a binary video
chunk. The model is image-conditioned, so the first frame is required
at `image_reference` as an `http(s)` or `data:` URL; an optional request-scoped
pre-scripted list of WASD actions can be provided in `extra_params`:

```json
{"type": "session.start", "model": "robbyant/lingbot-world-v2-14b-causal-fast-diffusers",
 "prompt": "The camera moves slowly forward through the scene.",
 "image_reference": {"image_url": "data:image/png;base64,<first frame>"},
 "width": 832, "height": 480, "num_frames": 33,
 "extra_params": {"flow_shift": 5.0,
                  "camera_action_script": [[["w"], ["w"], ["w"]], [["a"], [], []], [[], [], []]]}}
```

`camera_action_script` must hold exactly one action list per generated
chunk, and a request generates `((num_frames - 1) // 4 + 1) // 3` chunks:
three for `num_frames: 33`, seven for `num_frames: 81`.

Mid-session camera control uses structural SE3 on `session.interaction`
(Unity frame: `+X` right, `+Y` up, `+Z` forward). WASD key tokens belong in
clients and are required to be converted before submitting to the service:

```json
{"type": "session.interaction",
 "interaction": {
   "event_id": "forward-1",
   "event": {
     "multi_modal_data": {
       "camera": {
         "mode": "velocity",
         "data": {"translation": [0.0, 0.0, 0.05], "rotation": [0.0, 0.0, 0.0, 1.0]}
       }
     }
   }
 }}
```

The bundled client helps translate the protocol, converting `--camera-updates` keystrokes to corresponding SE3 matrices:

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --model robbyant/lingbot-world-v2-14b-causal-fast-diffusers \
  --prompt "The camera moves slowly forward through the scene." \
  --image-reference /path/to/first_frame.png \
  --width 832 --height 480 --num-frames 33 --fps 16 --seed 42 \
  --camera-updates '[{"at": 1.0, "actions": ["w"]}, {"at": 3.0, "actions": ["a"]}]' \
  --output lingbot_world_v2_stream.mp4
```

A served request may instead point at a pose/intrinsics trajectory with
`extra_params.action_path`, which is resolved inside the trusted root set by
`model_config.lingbot_action_root` or `VLLM_OMNI_LINGBOT_ACTION_ROOT`; a server
started without that root configured accepts only `camera_action_script` or
mid-session camera interaction.

Requested `width`/`height` must match `ar_diffusion_width`/`ar_diffusion_height`
in the deploy config, because the AR cache geometry is fixed at load time.
`post_decode` reuses per-session causal VAE temporal state keyed by
`state.request_id`, emitting 9 frames for the first chunk and 12 frames for
each subsequent chunk by default. Independent per-chunk decoding is used only
on the no-session or tiled-VAE fallback path.

## Chunk identity

Every streamed chunk carries engine output `metadata["ar_diffusion"]` with
`session_id`, `request_id`, and `chunk_index`. The request is the session, so
the two ids are equal and `chunk_index` is contiguous from zero for the whole
rollout; `applied_event_ids` is always empty on this path. Over
`WS /v1/realtime/video`, clients read `video.chunk_metadata.generation_chunk_index`
for the corresponding chunk index.

## Online FP8 linear layers (experimental)

Pass `quantization_config={"method": "fp8"}` to the existing `AsyncOmni`
construction to use vLLM's online FP8 linear implementation. On the tested
Hopper-class GPU this dispatches to CUTLASS FP8 GEMM with online per-tensor
activation scaling; no LingBot-specific quantization kernel is introduced.

Only the transformer's existing vLLM parallel linear layers are eligible:
self-attention, cross-attention, FFN, camera injectors, and C2WS projections.
The ordinary PyTorch linear layers (including the output head and
time/text embeddings), normalization, convolutions, VAE, text encoder, and
AR KV cache are not converted to FP8 by this option.

Quality-sensitive projections can remain BF16 through fully qualified
`ignored_layers` names. For example, the following configuration tests
retaining the camera/C2WS path in BF16:

```python
quantization_config = {
    "method": "fp8",
    "ignored_layers": [
        f"transformer.blocks.{i}.cam_injector_layer{j}"
        for i in range(40)
        for j in (1, 2)
    ]
    + [
        "transformer.c2ws_hidden_states_layer1",
        "transformer.c2ws_hidden_states_layer2",
    ],
}
```

Use `transformer.blocks.<i>.self_attn.qkv` to exclude the fused Q/K/V
projection as a unit. The example exclusion list is an ablation, not a
universal quality guarantee or a default. Validate the intended scene, seed,
camera trajectory, and session length against BF16 before selecting a policy.
An FP8 kernel speedup alone is not an end-to-end performance claim.
The long-session E8 quality gate in
[#7074](https://github.com/vllm-project/vllm-omni/issues/7074) remains required
for Tier-2 acceptance.

## Validation

Real-checkpoint validation uses 480x832 output, four DMD steps, and seed 42.
The exercised matrix includes:

- TP=1 and TP=2 execution;
- camera action scripts;
- seven contiguous chunks crossing the sink plus recent rolling window;
- direct versus paged replay;
- CUDA Graph execution;
- abort cleanup and exact chunk metadata matching; and
- nine-frame VAE decode.

Official `generate.py` accuracy and performance numbers, together with
generation artifacts, are recorded in the PR validation section for the exact
tested commit.

### Multi-card realtime perf-test deployments

The H100 scaling comparison uses two cases from
`tests/dfx/perf/tests/test_lingbot_world_realtime.json`. Both use
`vllm_omni/deploy/lingbot_world_v2_stepwise.yaml`. The two cases pin `sm90_sp2` and
`sm90_sp4` respectively. Only the devices and parallel degrees differ.

| Case | Devices | Ulysses degree | Attention |
| --- | --- | --- | --- |
| `test_lingbot_world_realtime_cuda_usp2_fast_clean_kv` | `0,1` | 2 | SageAttention |
| `test_lingbot_world_realtime_cuda_usp4_fast_clean_kv` | `0,1,2,3` | 4 | SageAttention |
| `test_lingbot_world_realtime_npu_a2_usp8` | `0,...,7` | 8 | Ascend |

Both H100 cases use the SM90 fast path with selective FP8, SageAttention,
grouped width-sharded VAE decoding and 160-token pages. Each three-latent
block runs four probes and a full clean KV update with last-step reuse off.
The two-card case uses all seven metrics from
[build 22405](https://buildkite.com/vllm/vllm-omni/builds/22405). The four-card
case keeps five metrics from [build 22406](https://buildkite.com/vllm/vllm-omni/builds/22406).
To account for variability across three four-card runs at `3461b2463`, it uses
the highest steady P95 (692.404436 ms) from [build 22881](https://buildkite.com/vllm/vllm-omni/builds/22881)
and the lowest FPS (18.794632) from [build 22913, attempt 2](https://buildkite.com/vllm/vllm-omni/builds/22913/list?jid=01a28453-0e0a-4abd-9b6b-0adbc2345b52).
Both nightly jobs run with `--assert-baseline`, so the runner applies the 10%
tolerance once against the baseline for the runtime hardware. A missing or
unmatched hardware baseline logs a warning and skips the comparison instead of
failing the job; pass `--require-baseline` instead to make that case fail.

The existing 2x H100 control `test_lingbot_world_realtime_cuda` keeps its
compiled BF16 settings through the shared `bf16_sp2` profile
and speed gate. The 8x Ascend 910B3 baseline comes from Buildkite NPU build
13872 at `90551671b`. Throughput and FPS use a factor of 0.90, and latency,
interval and RTF use 1.10 except for mean TTFC and P95 interval. Those use
1.25, with the worse of the two attempts supplying the P95 interval. These A2
values are limits that already include their margin, so the case sets
`baseline_tolerance` to 0 and the runner compares against them directly instead
of adding its default 10%. The comparison is inclusive, so a value equal to the
limit passes and anything beyond it fails. The eight-card nightly job currently runs without
`--assert-baseline` and only records measurements, pending an 8x910B3 run on
the landed eight-card runtime. Launch, session and missing-measurement failures
still fail that job.

`devices` is the rank-to-card map inside the reserved set, so it stays
`0,...,N-1` whichever physical cards are visible. The LingBot pipeline requires
pure Ulysses parallelism (`sequence_parallel_size == ulysses_degree`, ring 1),
and `vae_patch_parallel_size` is not set because the pipeline rejects values
above 1; the VAE decode is sharded across the SP ranks instead. Both pin
checkpoint revision `59cccf49f2d2dd27418ae7a04b82b10868d455c2` and use the
existing workload: 832x480, concurrency 1,
three prompts of 40 measured chunks after an 8-chunk session warmup, seed 42.

Both H100 cases use compiled execution with CUDA graph warmup, a KV memory
fraction of 0.6, 160-token KV superpages and fused VAE decode. Online FP8
linear layers keep the 80 camera injectors and both C2WS projections in BF16.
The separate warmup session absorbs compilation and graph capture. These
performance cases have no quality gate.

The 8x910B case uses the following settings.

- The stepwise deploy already runs eager (`enforce_eager: true`), which the NPU
  needs: the NPU platform has no torch-inductor support.
- `enable_multithread_weight_load: false` makes each rank read one safetensors
  shard at a time from the shared checkpoint filesystem instead of eight ranks
  each loading eight whole shards concurrently.
- The KV pool uses the same per-rank sizing as the 4-card A2 config
  (`gpu_memory_fraction: 0.1`, no CUDA graph warmup): the KV manager raises the
  budget to admit one session and leaves headroom for activations.
- All weights stay resident (no `diffusion_offload_config`). Weights are still
  replicated per rank; SP-8 halves each rank's activation and KV share compared
  with the 4-card config. If the resident deployment runs out of memory on the
  ~61 GiB A2 runner, release the text encoder before denoising, as the 4-card
  config does, by adding this to the stage-0 overrides:
  `"diffusion_offload_config": {"mode": "module", "components": ["text_encoder"], "pin_memory": false}`.
- The experimental NPU options `lingbot_npu_pixel_output_mode` and
  `lingbot_npu_leased_post_attention` keep their pipeline defaults.
- No quantization, last-step KV reuse, fused VAE decode or KV superpages
  (see above).

To serve a topology outside the perf runner, pass the same overrides, for
example for 8x910B:

```bash
vllm serve robbyant/lingbot-world-v2-14b-causal-fast-diffusers --omni \
  --deploy-config vllm_omni/deploy/lingbot_world_v2_stepwise.yaml --port 8000 \
  --revision 59cccf49f2d2dd27418ae7a04b82b10868d455c2 \
  --stage-overrides '{"0":{"lingbot_profile":"a2_sp8"}}'
```

Run the paired H100 cases on the corresponding two- and four-card hosts.
For the four-card run, substitute `usp4_fast_clean_kv` and `cards_4` in the command.
For the historical two-card control, use `-k "not clean_kv"`. All three H100 jobs
use `--assert-baseline`; swap in `--require-baseline` to also fail when the
runtime hardware has no matching baseline.

```bash
bash .buildkite/cuda/scripts/install_lingbot_sage.sh
pytest -s -v tests/dfx/perf/scripts/run_benchmark.py --assert-baseline -k usp2_fast_clean_kv \
  --test-config-file tests/dfx/perf/tests/test_lingbot_world_realtime.json \
  -m "full_model and diffusion and cuda and H100 and cards_2" --run-level full_model
```

Each result record reports `dataset_name: test_lingbot_world_realtime.json`
(the benchmark backend stays `realtime-video`, kept as `dataset_backend`) with
the card count, platform, parallel sizes, dtype, step count, and VAE sharding
flag as typed fields. These fields describe the launched topology: the record
applies the case's `stage_overrides` to the deploy file before reading them,
and stores the overrides (including each H100 scaling case's `quantization_config`
and option flags) next to `deploy_config`. The record also carries
`enforce_eager`. The existing 2x H100 and 4x A2 cases in the same file also set
`result_record`, so their records get the same `dataset_name` label,
`dataset_backend: realtime-video`, and typed fields.

## Current limitations

- The paired H100 and 8x Ascend 910B benchmark cases exercise Ulysses SP2,
  SP4 and SP8 for speed measurements only. They provide no functional support
  guarantee or quality gate for either topology.
- Only the 14B causal-fast checkpoint is supported.
- The public transport is the stepwise `WS /v1/realtime/video` path with structural SE3 mid-session camera interaction.
- Stepwise serving requires an explicit
  `--deploy-config vllm_omni/deploy/lingbot_world_v2_stepwise.yaml`; there is
  no default deploy config for this model.
- AR-Diffusion stages currently require one replica because session-affine
  routing across replicas is not implemented.
- Stepwise mode generates many AR blocks in one request; `max_num_seqs` must
  be one.
- The multi-device profiles use width-sharded streaming VAE decode with
  Ulysses SP2 or SP4 on CUDA, SP2 on ROCm and SP4 or SP8 on Ascend A2.
  Other parallel layouts, pipeline/CFG parallelism, HSDP, quantization methods other than online FP8,
  Cache-DiT, TeaCache, causal-pretrain, and the 1.3B checkpoint are not claimed.
- The Ascend A2 configuration is experimental. The ROCm profile targets MI325. No Intel GPU support is claimed.

## References

- Checkpoint: <https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers>
- Official implementation: <https://github.com/robbyant/lingbot-world-v2>
- Offline example: [`examples/offline_inference/diffusion/lingbot_world_v2.py`](../../examples/offline_inference/diffusion/lingbot_world_v2.py)
- Streaming serving client: [`examples/online_serving/streaming_video_generation/`](../../examples/online_serving/streaming_video_generation/README.md)
- Streaming serving end-to-end test: [`tests/e2e/online_serving/test_lingbot_world_v2_stepwise.py`](../../tests/e2e/online_serving/test_lingbot_world_v2_stepwise.py)
- Stepwise latent-level end-to-end test: [`tests/e2e/offline_inference/test_lingbot_world_v2_stepwise.py`](../../tests/e2e/offline_inference/test_lingbot_world_v2_stepwise.py)
- AR-Diffusion pipeline contract: [`docs/design/ar_diffusion_pipeline_capability.md`](../../docs/design/ar_diffusion_pipeline_capability.md)
