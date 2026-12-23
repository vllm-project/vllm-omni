# MAGI-2 Preview — NPU

## Summary

- Vendor: SandAI
- Model: `sand-ai/MAGI-2-preview`
- Runtime: Native vLLM-Omni `Magi2Pipeline`; no SandAI runtime import
- Task and mode: Online text-to-video-and-audio (T2VA)
- Hardware: Four NPU devices, 112 GiB per device
- Deployment: Resident BF16, TP1/SP4 (Ulysses), eager execution
- Maintainer: Community

## Supported model contract

This recipe covers the released Preview stage and the bounded NPU profile
below. It does not expand the qualification scope of the separate
[CUDA recipe](MAGI-2-preview-L20X.md).

| Contract | Provided profile |
| --- | --- |
| Task | T2VA through `POST /v1/videos/sync` |
| Input | One text prompt; no image, video, or audio condition |
| Video | `272p`: 448x256, 125 frames, 12.5 fps, 10 seconds |
| Audio | Generated with the video; 44.1 kHz stereo |
| Sampling | 100 denoising steps, seed 42, one request |
| Deployment | Four devices; TP=1, SP=4; BF16; `--enforce-eager` |
| Refiner | The separate 1080p refiner is not included |

## Optional Ascend optimizations

These options target the released MAGI-2 Preview checkpoint. Its mHC
blocks use four streams and 4×4 residual gates. Fused PRE additionally
requires a single modality. BF16 RMSNorm and Ulysses overlap depend on
dtype and attention layout, respectively. Other MAGI-2 variants have
not been qualified. The separate QKV post-processing option below is
read at import time.

Settings are resolved once at pipeline construction. The five boolean
options in table order are `mhc_pre`, `sinkhorn`, `mhc_post`, `rms_norm_bf16`
and `ulysses_overlap`. Set them in `custom_pipeline_args` or `additional_config`
(in that order of precedence). The environment variables below are startup
fallbacks. All ranks in a replica must agree.

All paths below default to off. Start with the resident BF16 eager profile
above (TP1, DP1, CFG1, Ulysses SP4). Enable one path at a time and compare
latency, video and audio against the same revision with all five options off.

**Quality warning.** Treat mHC PRE, mHC POST and Sinkhorn as experimental
approximations. Each can change both the generated video and the soundtrack.
Keep all three off for quality-sensitive deployments until you have evaluated
representative prompts and seeds. Neither lossless output nor perceptual
equivalence has been established. Closer agreement with FP64 for individual
PRE and POST operations does not establish end-to-end quality.

Across three test prompts, none of the 12 comparisons against all-off
(PRE alone, POST alone, Sinkhorn alone or all five together) met all three
exploratory signal thresholds. These thresholds measure similarity and cannot
determine which output people prefer. BF16 RMSNorm alone and Ulysses overlap
alone each reproduced the all-off MP4 byte for byte on these three prompts.
That observation is limited to the tested inputs and software stack.

| Startup setting | Effect and prerequisites |
| --- | --- |
| `MAGI2_NPU_MHC_PRE=1` | Fuse four-stream projection and gating for single-modality BF16 layers. The transposed projection cache is retained only after a successful PRE call. |
| `MAGI2_NPU_MHC_SINKHORN=1` | Use the FP32 4×4 Sinkhorn operator with either PRE or ordinary gating. See the numerical checks below. |
| `MAGI2_NPU_MHC_POST=1` | Fuse the four-stream residual mix independently of PRE and Sinkhorn. |
| `MAGI2_NPU_RMS_NORM_BF16=1` | Use BF16 inputs for eligible BF16 RMSNorm outputs. The default uses FP32 inputs. |
| `MAGI2_ULYSSES_OVERLAP=1` | Split attention into two head chunks, overlap QKV communication with computation, request CCU when supported and validate each layout on first use. |

Leave `MAGI2_ULYSSES_OVERLAP` unset or set it to `0` for ordinary unchunked
attention. Enabling it requires a Ulysses degree greater than one. Each Q/K/V
head count must be divisible by twice the Ulysses group size. Unsupported
layouts use ordinary attention. Allow memory for both outputs on first use.

**Sinkhorn accuracy trade-off.** Leave `MAGI2_NPU_MHC_SINKHORN` unset or
set it to `0` to use eager normalization with the configured epsilon.
Setting it to `1` opts into the Ascend operator for eligible inputs with
finite epsilon in `[0, 1e-9]`, including the model default of `1e-12`.
The operator runs with `eps=0` even when the configured epsilon is positive.
Other epsilon values use the eager path.

Set the switch consistently on every participating rank. The sampler
accumulates non-finite output flags on device during each transformer
forward. All participating ranks vote once before consuming the prediction,
including ranks that used eager fallback. A NaN or infinity fails the
request on all ranks before the schedulers advance. Intermediate values
can be affected within the forward. Standalone calls without a step check
retry non-finite operator outputs eagerly and fail if the retry is invalid.

If input packing, the transformer or output type validation raises before
the distributed vote, the failing worker exits without starting another
collective. Setup and vote errors also retire the worker. Unpacking starts
only after a successful vote. An unpacking error retires the worker before
peers can be left waiting in the next step.
The executor shuts down the replica. Restart it before serving again.
A 60-second Python watchdog guards teardown only on failure. A completed
vote reporting NaN or infinity rejects just that request.

There is no near-zero denominator check. Finite outputs can differ
substantially from eager on underflowing rows or columns. Leave the switch
off if you require eager normalization.

**Overlap validation.** The first check for each Ulysses group and layout
starts a 60-second Python watchdog before the overlapped exchange. It covers
the reference computation, group vote and cache update. A mismatch on any
rank selects ordinary attention for that layout across the group. Validated
layouts skip the reference, validation vote and watchdog on subsequent calls.
A partial exchange retires the worker without a recovery collective, even
after validation and with Sinkhorn disabled. Restart the replica after a
worker failure. The watchdog needs the Python GIL to run, so keep backend
timeouts enabled.

Overlap automatically requests CCU when Ulysses spans the full world.
Subgroups and graph capture use the original communicator. If any rank
cannot prepare CCU options, the group keeps the original communicator and
still overlaps the two chunks. If communicator creation fails, resolve the
HCCL error or turn off overlap before restarting the replica.
The optional paths above are scoped to this
resident profile. DP4 and DP2/SP2 AllGather offload are tested with flags off.

At startup, MAGI-2 on NPU rejects mHC PRE with AllGather distributed layer-wise
offload (DLO). The FP32 projection cache lives outside the offloaded parameters
and can remain on device after layer eviction. Set `mhc_pre` to false in the
pipeline configuration or unset `MAGI2_NPU_MHC_PRE` if using environment
variables. Use resident weights to enable PRE.

AllGather DLO also requires fused Sinkhorn to be off. A world-wide vote would
reject unrelated requests, while a replica exiting alone could strand peers
at the next weight AllGather. Set `sinkhorn` to false or unset
`MAGI2_NPU_MHC_SINKHORN` when using environment variables. The resident
path still checks fused outputs once per transformer forward.

## References

- [Official model card](https://huggingface.co/sand-ai/MAGI-2-preview)
- [Shared online video examples](../../examples/online_serving/text_to_video/README.md)
- [Supported models](../../docs/models/supported_models.md)
- [Diffusion feature matrix](../../docs/user_guide/diffusion_features.md)
- [NPU support issue](https://github.com/vllm-project/vllm-omni/issues/8119)
- [Operator-boundary RFC](https://github.com/vllm-project/vllm-omni/issues/6305)

## Checkpoint and setup

Use a complete local `sand-ai/MAGI-2-preview` checkpoint containing
`preview/`, `text_encoder/`, `vae/`, `turbo_vae/`, and
`stable-audio-open-1.0/`. The refiner directory is not required. The PR uses
pre-existing local assets; their Hub revision was not recorded. Pin and
record the checkpoint revision when preparing a new deployment rather than
assuming that a later download is identical.

Use the matched Ascend environment below with the PR checkout installed.
Keep its PyTorch, `torch_npu`, CANN, driver, and vLLM-Ascend stack matched;
these commands do not install or replace that stack. Make `ffmpeg` and
`ffprobe` available for muxing and media verification.

```bash
export REPO_DIR=/path/to/vllm-omni
export MODEL_PATH=/path/to/MAGI-2-preview
export OUTPUT_DIR=/path/to/validation-output
export NPU_DEVICES=0,1,2,3  # Replace with an allocated, idle four-device group.
export PORT=8091
mkdir -p "$OUTPUT_DIR"
```

## Hardware

| Item | Value |
| --- | --- |
| Accelerator | NPU |
| Per-device memory | 112 GiB |
| Device count | 4 |
| Device interconnect | Not recorded; no interconnect-specific performance claim |
| Host memory | About 1.48 TiB total capacity; not a peak-PSS measurement |
| Scope | One bounded online T2VA configuration, not a throughput benchmark |

Native auxiliary-component CPU staging remains active. The launch disables
pinned CPU staging with `pin_cpu_memory=false`; it does not enable
transformer layerwise offload.

## Software environment

| Item | Value |
| --- | --- |
| Container image | `quay.io/ascend/vllm-omni:nightly-20261021-24f0cf3-a5` |
| Image ID | `sha256:b67691b85280a9d59cbef51cced3f721a599fd6f1cae2e1b134adf3f4f122f24` |
| Container OS | Ubuntu 22.04.5 LTS |
| Host OS | openEuler 24.03 LTS-SP2 |
| Python | 3.12.13 |
| Ascend runtime | CANN 9.1.0; driver supplied by the host |
| PyTorch / torch_npu | 2.10.0+cpu / 2.10.0.post4 |
| vLLM | 0.32.0+empty, commit `5df63a72` |
| vLLM-Ascend | Commit `450e55698` |
| vLLM-Omni | This PR; merged upstream `main` commit `0da1d831` |

The `+cpu` suffix is the PyTorch wheel version in the Ascend image; NPU
execution uses `torch_npu`.

## Online serving

Run from a shell initialized for the matched CANN environment. Retain its
CANN Python paths, but never include a CPU-test bootstrap in service paths.
The server binds only to localhost.

```bash
cd "$REPO_DIR"
TASK_CANN_PATHS=$(python -c 'import os; print(":".join(p for p in os.environ.get("PYTHONPATH", "").split(":") if "Ascend" in p))')
export PYTHONPATH="$REPO_DIR${TASK_CANN_PATHS:+:$TASK_CANN_PATHS}"
export VLLM_TARGET_DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES="$NPU_DEVICES"
export LD_PRELOAD=${JEMALLOC_PATH:-/lib/x86_64-linux-gnu/libjemalloc.so.2}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MAGI2_DETERMINISTIC=0

vllm serve "$MODEL_PATH" --omni --model-class-name Magi2Pipeline \
  --num-gpus 4 --tensor-parallel-size 1 --ulysses-degree 4 \
  --enforce-eager --host 127.0.0.1 --port "$PORT" \
  --stage-init-timeout 3600 --init-timeout 3600 \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}' \
  > "$OUTPUT_DIR/server.log" 2>&1
```

After `/health` returns HTTP 200, send the request from another shell with
the same `PORT` and `OUTPUT_DIR`:

```bash
curl --noproxy '*' --fail --silent --show-error \
  "http://127.0.0.1:$PORT/health" > /dev/null
curl --noproxy '*' --fail --silent --show-error \
  --connect-timeout 10 --max-time 7200 \
  --dump-header "$OUTPUT_DIR/video.headers" \
  --write-out 'HTTP=%{http_code}\nTIME_TOTAL=%{time_total}\nSIZE_DOWNLOAD=%{size_download}\n' \
  -X POST "http://127.0.0.1:$PORT/v1/videos/sync" \
  -H 'Accept: video/mp4' \
  --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
  --form-string 'seconds=10' --form-string 'size=448x256' \
  --form-string 'num_frames=125' --form-string 'fps=12.5' \
  --form-string 'num_inference_steps=100' --form-string 'seed=42' \
  --form-string 'extra_params={"resolution":"272p"}' \
  --output "$OUTPUT_DIR/magi2_272p_100steps_seed42.mp4" \
  > "$OUTPUT_DIR/client.log" 2>&1
```

## Verification

```bash
ffprobe -v error -count_frames \
  -show_entries stream=codec_type,width,height,avg_frame_rate,nb_read_frames,sample_rate,channels:format=duration \
  -of json "$OUTPUT_DIR/magi2_272p_100steps_seed42.mp4"
ffmpeg -v error -i "$OUTPUT_DIR/magi2_272p_100steps_seed42.mp4" \
  -f null -
```

Require HTTP 200, a completed 100-step generation in the server log, full
media decoding, 125 video frames at 448x256 and 12.5 fps, 10-second duration,
and a 44.1 kHz stereo audio stream. A valid media container alone does not
establish visual accuracy or prove that all denoising steps ran.

## Supported features and qualification boundary

| Feature | NPU profile in this recipe | Guide |
| --- | --- | --- |
| Online T2VA | 272p, 100 steps, one request | [Video examples](../../examples/online_serving/text_to_video/README.md) |
| Ulysses sequence parallel | Four-device resident SP4 with TP1 | [Sequence parallel](../../docs/user_guide/diffusion/parallelism/sequence_parallel.md) |
| Auxiliary CPU staging | Active; pinned staging disabled | [CPU offload](../../docs/user_guide/diffusion/cpu_offload.md) |
| Offline / I2VA / 540p | Not qualified by this NPU run | [Shared example](../../examples/offline_inference/text_to_video/text_to_video.py) |
| Other TP/SP/DP/CFG/HSDP/DLO layouts | Not qualified by this NPU run | [Parallelism](../../docs/user_guide/diffusion/parallelism/overview.md) |
| Cache, quantization, graph execution | Not qualified by this NPU run | [Feature matrix](../../docs/user_guide/diffusion_features.md) |

## Qualification evidence

Record the tested revision, commands, results, and generated video for the
workload above. Do not substitute historical test counts or timings for a
changed revision's results. No peak-HBM, peak-host-PSS,
steady-state performance, or GPU-runtime claim is made by this NPU recipe.
Generated output is a functional example, not an independent ground-truth
reference. Unqualified profiles remain outside this recipe's support claim.

## Optional fused QKV post-processing on Ascend 950

Set `MAGI2_NORM_ROPE=1` before starting the server to try the built-in Triton Ascend
kernel. The default is off. In eager BF16 inference with TP1, it reads the
grouped QKV projection, restores token order, normalizes each Q/K head in
FP32 and rotates its first 96 of 128 channels. V is only reordered. The gate stays in grouped order.
The kernel uses the maps from `ModalityDispatcher` directly on the device.
For more than 65,535 tokens per rank, successive launches write separate
output ranges while reading from the full QKV projection.

This path requires 24 Q and KV heads, FP32 norm weights and angles, and
Triton Ascend with CANN slice intrinsics. Unsupported layouts, deterministic
mode and installations without those intrinsics use the existing operators.
Validate generated audio and video for the target workload before deployment.
