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

## References

- [Official model card](https://huggingface.co/sand-ai/MAGI-2-preview)
- [Shared online video examples](../../../examples/online_serving/text_to_video/README.md)
- [Supported models](../../../docs/models/supported_models.md)
- [Diffusion feature matrix](../../../docs/user_guide/diffusion_features.md)

## Checkpoint and setup

### Ascend 950 Preview expert operators

The original BF16 profile works without the d256 operators. Preview
selects fused BF16 only when every rank reports a usable operator.
Otherwise it uses the native NPU MoE and separate shared projections.
Mixed precision requires the public MindIE-SD d256 operators. The tested
[SD snapshot](https://gitcode.com/Ascend/MindIE-SD/tree/d82eda8123b861ea3e43b3848aa5672799d05830)
used CANN 9.3.0.P253, PyTorch 2.13.0+cpu and torch_npu 2.13.0.post1.
The 3.3.4 wheel alone lacks these fused kernels.

In an isolated matching development image with the Ascend toolkit
environment loaded, build the two kernels and their PyTorch plugin.
The commands below use the source checkout as the Python package.

```bash
git clone https://gitcode.com/Ascend/MindIE-SD.git
export SD_ROOT="$PWD/MindIE-SD"
git -C "$SD_ROOT" checkout --detach d82eda8123b861ea3e43b3848aa5672799d05830
(
  cd "$SD_ROOT/build"
  export ASCEND_COMPUTE_UNIT=ascend950
  export ASCEND_OP_NAME='local_moe_ffn_mixed_w4a4_w8a8;local_moe_ffn_bf16'
  bash build_ascendc_ops.sh -n "$ASCEND_OP_NAME" -c ascend950
  bash build_plugin.sh
)
export PYTHONPATH="$SD_ROOT:${PYTHONPATH:-}"
export SD_OPS="$SD_ROOT/mindiesd/ops/vendors/aie_ascendc"
export ASCEND_CUSTOM_OPP_PATH="$SD_OPS:${ASCEND_CUSTOM_OPP_PATH:-}"
export LD_LIBRARY_PATH="$SD_OPS/op_api/lib:${LD_LIBRARY_PATH:-}"
```

For fused execution, set the operator paths before starting Python on every worker. From
the vLLM-Omni checkout, check registration and run the numerical tests
on an allocated Ascend 950 device.

```bash
python -c 'from vllm_omni.diffusion.models.magi2.sd import check_local_moe_backend as check; check(False); check(True)'
python -m pytest -q --run-level=core_model tests/diffusion/models/magi2/{test_sd_local_moe_npu,test_sd_mx_npu}.py
```

See the [Preview quantization guide](../../../docs/user_guide/quantization/mxfp4.md#magi-2-preview-on-ascend-950)
for the mixed policy and serialized weight layout. For an experimental
two-rank BF16 run with limited memory, use SP=2 and distributed layerwise
offload without AllGather. The four-device profile below stays unchanged.

### Preview assets

Use a complete local `sand-ai/MAGI-2-preview` checkpoint containing
`preview/`, `text_encoder/`, `vae/`, `turbo_vae/`, and
`stable-audio-open-1.0/`. The refiner directory is not required.

Use the isolated Ascend 950 environment from the operator setup above.
Keep PyTorch, `torch_npu`, CANN, the driver and vLLM-Ascend compatible.
Make `ffmpeg` and `ffprobe` available for muxing and media verification.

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

## Historical software environment

These versions describe the original four-device run using native BF16 MoE.

| Item | Value |
| --- | --- |
| Container image | `quay.io/ascend/vllm-omni:nightly-20261021-24f0cf3-a5` |
| Container OS | Ubuntu 22.04.5 LTS |
| Host OS | openEuler 24.03 LTS-SP2 |
| Python | 3.12.13 |
| Ascend runtime | CANN 9.1.0; driver supplied by the host |
| PyTorch / torch_npu | 2.10.0+cpu / 2.10.0.post4 |
| vLLM | 0.32.0+empty |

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
| Online T2VA | 272p, 100 steps, one request | [Video examples](../../../examples/online_serving/text_to_video/README.md) |
| Ulysses sequence parallel | Four-device resident SP4 with TP1 | [Sequence parallel](../../../docs/user_guide/diffusion/parallelism/sequence_parallel.md) |
| Auxiliary CPU staging | Active; pinned staging disabled | [CPU offload](../../../docs/user_guide/diffusion/cpu_offload.md) |
| Offline / I2VA / 540p | Not qualified by this NPU run | [Shared example](../../../examples/offline_inference/text_to_video/text_to_video.py) |
| Other TP/SP/DP/CFG/HSDP/DLO layouts | Not qualified by this NPU run | [Parallelism](../../../docs/user_guide/diffusion/parallelism/overview.md) |
| Cache, quantization, graph execution | Not qualified by this NPU run | [Feature matrix](../../../docs/user_guide/diffusion_features.md) |

## Qualification evidence

This profile covers one 100-step text-to-video request with stereo audio.
Peak memory and steady-state latency are unavailable.

## Optional BF16 RMSNorm and Ulysses overlap

Both options default to off. Set them consistently on all NPU ranks before
startup. Pipeline settings take precedence over additional configuration
and then environment variables.

| Environment variable | Pipeline key | Effect when enabled |
| --- | --- | --- |
| `MAGI2_NPU_RMS_NORM_BF16=1` | `rms_norm_bf16` | Pass BF16 inputs directly to NPU RMSNorm when the output is also BF16. Gamma stays FP32. |
| `MAGI2_ULYSSES_OVERLAP=1` | `ulysses_overlap` | Split eligible QKV heads into two chunks and overlap the second exchange with attention on the first. Requires Ulysses degree greater than one. |

Overlap requires contiguous packed QKV with head counts divisible by twice
the Ulysses group size. Unsupported layouts and graph capture use the
ordinary path. On first use, ranks compare with the synchronous result
and disable overlap for that layout on any mismatch. A full-world group
uses CCU when HCCL supports the required options. Subgroups retain their
original communicator. A partial communication failure retires the worker.

These options are independent of the existing QKV and mHC fusion switches.
Unset the variables and remove pipeline overrides to restore the defaults.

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

## Optional mHC fusion on Ascend 950

Set `MAGI2_MHC_FUSION=1` on every rank **before starting the server** to
enable the three mHC operators together. The default is off. Unset the
variable and restart to return to native mHC. This switch is independent
of QKV fusion and does not change attention, MoE routing or communication.

The fast path targets eager BF16 inference with four residual streams and
3,072 features per stream. It covers both attention and MLP branches of the
shared layers (2–37 in Preview). The first and last two layers keep their
modality-specific weights and native operations. Compiled regions,
deterministic algorithms, unsupported layouts and missing operators use
the native path.

- `npu_mhc_pre` computes the gates. The read gate is rounded to BF16 before
  mixing the four streams, matching the native rounding point.
- `npu_mhc_sinkhorn` normalizes the transposed 4 × 4 matrix for 20 iterations.
  Its zero epsilon approximates the native denominator epsilon of 1e-12.
  The adapter checks the small coefficients before use. This scalar check
  synchronizes the device once per eligible branch. Non-finite coefficients
  trigger native recomputation of the branch preparation.
- `npu_mhc_post` combines the branch output and residual streams in FP32
  before the final BF16 cast. Native mHC rounds both terms separately.
  An unsupported Post interface or incompatible output layout uses the
  native mix with the prepared coefficients.

The adapter requires `torch_npu` with the optional Pre read gate
(`out_flag=1`), Sinkhorn and Post interfaces. Device execution failures and
out-of-memory errors propagate. The fused and native paths can generate
different motion, image details and audio even with a fixed seed. Compare
generated clips and request latency with the switch unset and enabled
using the same prompt, seed, hardware and serving settings before deployment.
