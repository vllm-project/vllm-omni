# LingBot-World 2.0

> Offline and experimental realtime interactive world generation

## Summary

- Vendor: Robbyant
- Model: `robbyant/lingbot-world-v2-14b-causal-fast-diffusers`
- Task: image-conditioned interactive world generation
- Modes: offline trajectory replay, stepwise one-request streaming, and in-process realtime AR-Diffusion ticks (deprecated)
- Hardware validated: NVIDIA H200 and B200
- Maintainer: Community

The checkpoint is separately licensed under CC BY-NC-SA and restricted to
non-commercial use. The vLLM-Omni integration code remains Apache-2.0.

## Which path to use

There are three ways to drive this model, each documented in its own section
below.

- **Realtime stepwise** — see [Streaming video serving](#streaming-video-serving).
  The suggested path: one `WS /v1/realtime/video` session produces the whole
  rollout, one video chunk per AR block. Mid-session camera control uses
  structural SE3 `session.interaction` payloads; optional
  `camera_action_script` remains for request-scoped WASD scripts.
- **Realtime tick** *(deprecated)* — see
  [Realtime in-process generation](#realtime-in-process-generation-deprecated).
  Older one-block-per-`generate()` control plane with JSONL WASD frames; will be removed in the future.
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
sufficient device memory.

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

## Realtime in-process generation (deprecated)

Prefer [Streaming video serving](#streaming-video-serving) for mid-session
camera control. This tick example still works and emits no runtime warning;
removal is tracked as B4 of the LingBot World 2.0 roadmap
([#6672](https://github.com/vllm-project/vllm-omni/issues/6672)).

The realtime example keeps AR-Diffusion KV and model-owned state across
requests. Each JSONL line describes the prompt and/or three latent-frame camera
actions applied at the next chunk boundary:

```json
{"event_id":1,"prompt":"A road through a forest","frames":[["j"],[],[]]}
{"event_id":2,"frames":[["w"],["w"],["w"]]}
{"event_id":3,"prompt":"The road enters a snowy valley","frames":[[],[],[]]}
```

Run:

```bash
python examples/offline_inference/diffusion/lingbot_world_v2_realtime.py \
  --image /path/to/first_frame.png \
  --events /path/to/events.jsonl \
  --output-dir /tmp/lingbot-realtime \
  --gpu-memory-fraction 0.6
```

The example writes one latent tensor and one metadata JSON file per chunk. It
exercises the same `ARDiffusionSessionManager -> ARDiffusionOmniTickConsumer
-> AsyncOmni -> ARDiffusionEngine` path used by a future HTTP or WebSocket
transport.

Realtime serving now goes through the generic `WS /v1/realtime/video`
transport, which exposes no LingBot-specific event fields; the tick loop above
stays available only for the older control plane.

## Streaming video serving

The stepwise path keeps AR-Diffusion paged KV but issues **one** request for
the whole rollout: `prepare_encode` runs once, then every AR block is four DMD
steps followed by one streamed chunk. Identity metadata uses
`session_id = request_id` with contiguous `chunk_index` values from zero.
Camera motion can be request-scoped (`camera_action_script` / `action_path`) or
updated mid-session via `session.interaction`.

Serve it with the AR-Diffusion deploy config, which selects the AR-Diffusion
engine and enables streamed step execution:

```bash
vllm serve robbyant/lingbot-world-v2-14b-causal-fast-diffusers \
  --omni \
  --deploy-config vllm_omni/deploy/lingbot_world_v2_stepwise.yaml \
  --port 8000
```

`--deploy-config` is required: the `lingbot_world` pipeline deliberately
registers no default deploy config, so offline replay and the tick example
keep their request-mode topology when no deploy config is given, and the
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
Blocks are decoded independently, so seams between chunks are possible; a
session-owned streaming decoder is tracked separately.

The deprecated tick example remains available for the older
one-block-per-`generate()` control plane.

## Realtime identity and controls

- `session_id` identifies the persistent world and its worker-owned state.
- `event_id` identifies a prompt/control update and remains monotonic across reset.
- `chunk_index` is contiguous from zero and restarts from zero after reset.
- `request_id` correlates one chunk snapshot with its output metadata.
- AsyncOmni uses a separate UUID-suffixed internal engine routing ID.

The generic runtime transports controls as opaque snapshots. LingBot's adapter
accepts:

- `lingbot.camera_actions.v1` for per-latent-frame key states such as `w`, `a`,
  `s`, `d`, `i`, `j`, `k`, and `l`;
- `lingbot.camera_trajectory.v1` for explicit pose/intrinsics trajectories.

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
- two interleaved resident sessions;
- action input and prompt switching;
- seven contiguous chunks crossing the sink plus recent rolling window;
- direct versus paged replay;
- CUDA Graph execution;
- reset, close, failure cleanup, and exact metadata matching; and
- nine-frame VAE decode.

Official `generate.py` accuracy and performance numbers, together with
generation artifacts, are recorded in the PR validation section for the exact
tested commit.

### Multi-card realtime perf-test deployments

Two DFX realtime perf cases cover the larger topologies. Each case baseline
derives from one primary recorded Buildkite measurement (three 40-chunk
sessions at concurrency 1 after an 8-chunk warmup session): build 22179 at
`ddc5b6add` for 4x H100, with the four options below active, and build 13872
at `90551671b` for 8x910B. Most limits are the measured value x 0.90
(throughput, FPS) or x 1.10 (latency, interval, RTF); the case descriptions in
`tests/dfx/perf/tests/test_lingbot_world_realtime.json` list the exceptions.
Mean TTFC uses x 1.25 in both cases, and the 8x910B p95 chunk-interval limit
is the worse value from a retry of the build 13872 job (2682 ms) x 1.25. Treat
these runs as reference measurements for those commits and hardware, not as a
guarantee for later revisions.
The 2x H100 case `test_lingbot_world_realtime_cuda` now also runs with the
four options below; its H100 baseline is still the earlier default-path limit
until a run with the options active is recorded.

| Case | Build | Mean TTFC | Mean video RTF | Mean steady chunk interval | Mean e2e |
| --- | --- | --- | --- | --- | --- |
| `test_lingbot_world_realtime_cuda_usp4` (4x H100), with the four optimizations below | `vllm-omni` 22179 (`ddc5b6add`) | 2045 ms | 0.639 | 580 ms | 25.4 s |
| `test_lingbot_world_realtime_cuda_usp4` (4x H100), earlier default-path run for comparison (no baseline) | `vllm-omni` 21993 (`90551671b`) | 2339 ms | 0.838 | 776 ms | 33.3 s |
| `test_lingbot_world_realtime_npu_a2_usp8` (8x Ascend 910B3) | `vllm-omni-npu-ci` 13872 (`90551671b`) | 4646 ms | 1.855 | 1754 ms | 73.7 s |

The 4x H100 and 8x910B cases start from the stepwise deploy
`vllm_omni/deploy/lingbot_world_v2_stepwise.yaml` and set their topology with
the case's `server_params.stage_overrides`, which the perf runner passes to the
server as `--stage-overrides`. The existing 2x H100 case
`test_lingbot_world_realtime_cuda` keeps its deploy
`tests/e2e/accuracy/lingbot_world/configs/usp2_compiled.yaml` (devices and SP=2
come from that file) and uses `stage_overrides` only to add the same four
options as the 4x H100 case; the YAML itself is unchanged, so the accuracy lane
that launches from it still runs the default path:

| Case | Hardware | Stage overrides on the deploy | Resulting settings |
| --- | --- | --- | --- |
| `test_lingbot_world_realtime_cuda` (deploy `usp2_compiled.yaml`) | 2x H100 | `quantization_config: {method: fp8, ignored_layers: [<80 camera injectors and 2 C2WS projections>]}`, `model_config: {lingbot_reuse_last_step_kv: true, lingbot_vae_decode_fast_path: fused, ar_diffusion_kv_config: {superpage_tokens: 160}}` | Ulysses SP=2, TP=1, compiled, `lingbot_vae_spatial_sharding: true` (pipeline default), KV `gpu_memory_fraction: 0.6` with CUDA graph warmup, BF16 with online FP8 linears (camera/C2WS layers kept BF16), last-step KV reuse, fused VAE decode, 160-token KV superpages, resident weights |
| `test_lingbot_world_realtime_cuda_usp4` | 4x H100 | `devices: "0,1,2,3"`, `enforce_eager: false`, `parallel_config: {sequence_parallel_size: 4, ulysses_degree: 4}`, `quantization_config: {method: fp8, ignored_layers: [<80 camera injectors and 2 C2WS projections>]}`, `model_config: {lingbot_reuse_last_step_kv: true, lingbot_vae_decode_fast_path: fused, ar_diffusion_kv_config: {superpage_tokens: 160}}` | Ulysses SP=4, TP=1, compiled, `lingbot_vae_spatial_sharding: true`, KV `gpu_memory_fraction: 0.6`, BF16 with online FP8 linears (camera/C2WS layers kept BF16), last-step KV reuse, fused VAE decode, 160-token KV superpages, resident weights |
| `test_lingbot_world_realtime_npu_a2_usp8` | 8x Ascend 910B (A2) | `devices: "0,...,7"`, `enable_multithread_weight_load: false`, `parallel_config: {sequence_parallel_size: 8, ulysses_degree: 8}`, `model_config.ar_diffusion_kv_config: {gpu_memory_fraction: 0.1, warmup_cudagraph: false}` | Ulysses SP=8, TP=1, eager, `lingbot_vae_spatial_sharding: true`, BF16, resident weights |

`devices` is the rank-to-card map inside the reserved set, so it stays
`0,...,N-1` whichever physical cards are visible. The LingBot pipeline requires
pure Ulysses parallelism (`sequence_parallel_size == ulysses_degree`, ring 1),
and `vae_patch_parallel_size` is not set because the pipeline rejects values
above 1; the VAE decode is sharded across the SP ranks instead. Both pin
checkpoint revision `59cccf49f2d2dd27418ae7a04b82b10868d455c2` and use the
existing workload: 832x480, concurrency 1,
three prompts of 40 measured chunks after an 8-chunk session warmup, seed 42.

The 2x H100 and 4x H100 cases both enable four opt-in options that change the
generated output, so their video is not bit-identical to the default path and
their numbers measure the optimized configuration, not the default one. For the
2x H100 case this changes an existing nightly case that previously measured the
default path:

- online FP8 linear layers (`quantization_config.method: fp8`), with the 80
  `transformer.blocks.<i>.cam_injector_layer1/2` layers and
  `transformer.c2ws_hidden_states_layer1/2` listed in `ignored_layers` so the
  camera path stays BF16 (the exclusion list from
  [Online FP8 linear layers](#online-fp8-linear-layers-experimental));
- last-step KV reuse (`lingbot_reuse_last_step_kv: true`, see
  [Experimental KV writeback reuse](#experimental-kv-writeback-reuse));
- the fused VAE decode fast path (`lingbot_vae_decode_fast_path: fused`);
- 160-token KV superpages (`ar_diffusion_kv_config.superpage_tokens: 160`, the
  FlashAttention 3 key tile on H100).

These perf cases check speed only; they do not gate output quality for these
options. The 8x910B case keeps all four at their defaults: the FP8 path uses a
CUDA kernel and superpages require FlashAttention 3/4.

On 2x and 4x H100, `enforce_eager: false` selects the compiled block runner (regional
`torch.compile` with CUDA graph step marking), so the first session pays the
compile and capture cost; the case's separate warmup session absorbs it.

The 8x910B overrides differ from the CUDA case for these reasons:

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
  --stage-overrides '{"0": {"devices": "0,1,2,3,4,5,6,7", "enable_multithread_weight_load": false, "parallel_config": {"sequence_parallel_size": 8, "ulysses_degree": 8}, "model_config": {"ar_diffusion_kv_config": {"gpu_memory_fraction": 0.1, "warmup_cudagraph": false}}}}'
```

Run a case on a host with the matching cards:

```bash
pytest -s -v tests/dfx/perf/scripts/run_benchmark.py --assert-baseline \
  --test-config-file tests/dfx/perf/tests/test_lingbot_world_realtime.json \
  -m "full_model and diffusion and cuda and H100 and cards_4" --run-level full_model
# 2x H100: -m "full_model and diffusion and cuda and H100 and cards_2"
# 8x910B: -m "full_model and diffusion and npu and A2 and cards_8"
```

Each result record reports `dataset_name: test_lingbot_world_realtime.json`
(the benchmark backend stays `realtime-video`, kept as `dataset_backend`) with
the card count, platform, parallel sizes, dtype, step count, and VAE sharding
flag as typed fields. These fields describe the launched topology: the record
applies the case's `stage_overrides` to the deploy file before reading them,
and stores the overrides (including the 2x and 4x H100 cases'
`quantization_config` and option flags) next to `deploy_config`. The record
also carries `enforce_eager`. The 2x H100 and 4x A2 cases in the same file also
set `result_record`, so their records get the same `dataset_name` label,
`dataset_backend: realtime-video`, and typed fields.

## Current limitations

- Only the 14B causal-fast checkpoint is supported.
- The tick control plane is internal; the public transport is the stepwise
  `WS /v1/realtime/video` path with structural SE3 mid-session camera
  interaction (WASD remains a client-side or `camera_action_script` convenience).
- Stepwise serving requires an explicit
  `--deploy-config vllm_omni/deploy/lingbot_world_v2_stepwise.yaml`; there is
  no default deploy config for this model.
- AR-Diffusion stages currently require one replica because session-affine
  routing across replicas is not implemented.
- Tick mode generates one AR block per request. Stepwise mode generates many
  AR blocks in one request. `max_num_seqs` must be one in both cases.
- Stateful streaming VAE decode is not implemented; the realtime example emits
  latent chunks.
- Pipeline/CFG parallelism, HSDP, VAE parallelism (`vae_patch_parallel_size` above 1),
  quantization methods other than online FP8, Cache-DiT, TeaCache,
  causal-pretrain, and the 1.3B checkpoint are not claimed. Ulysses SP is
  exercised by the multi-card perf cases above; online FP8 (with last-step KV
  reuse, fused VAE decode and KV superpages) is measured for speed on 2x and
  4x H100 only, with no quality gate.
- No AMD GPU or Intel GPU support is claimed. On Ascend NPU, the 8x910B case
  above measures speed only; no functional or quality support is claimed from
  it.

## References

- Checkpoint: <https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers>
- Official implementation: <https://github.com/robbyant/lingbot-world-v2>
- Offline example: [`examples/offline_inference/diffusion/lingbot_world_v2.py`](../../examples/offline_inference/diffusion/lingbot_world_v2.py)
- Streaming serving client: [`examples/online_serving/streaming_video_generation/`](../../examples/online_serving/streaming_video_generation/README.md)
- Streaming serving end-to-end test: [`tests/e2e/online_serving/test_lingbot_world_v2_stepwise.py`](../../tests/e2e/online_serving/test_lingbot_world_v2_stepwise.py)
- Stepwise latent-level end-to-end test: [`tests/e2e/offline_inference/test_lingbot_world_v2_stepwise.py`](../../tests/e2e/offline_inference/test_lingbot_world_v2_stepwise.py)
- Realtime design: [`docs/design/feature/realtime_ar_diffusion.md`](../../docs/design/feature/realtime_ar_diffusion.md)
