# MAGI-2 routed experts with FlashInfer NVFP4

This branch adds an opt-in mixed activation path to vLLM-Omni's existing MAGI-2 FlashInfer backend. It uses the public [FlashInfer PR #11630](https://github.com/flashinfer-ai/flashinfer/pull/11630) implementation for generated video and a FlashInfer CuTe DSL W4A16 runner for the remaining tokens. It has no SGLang or private expert library dependency.

| Mode | Generated video | Audio, text and padding | Weight preparation |
| --- | --- | --- | --- |
| `bf16` | BF16 | BF16 | FlashInfer BF16 |
| `nvfp4` | W4A4 | W4A4 | FlashInfer NVFP4 |
| `mixed` | W4A4 | W4A16 | FlashInfer NVFP4 plus a W4A16 layout |

The `mixed` mode uses 4-bit weights for both paths. The audio and text inputs retain BF16 precision. Shared experts, modality experts, split and merge projections, the attention backend and the sampler keep their vLLM-Omni settings. The mixed path is disabled by default.

## Measured on eight B200 GPUs

This test used the MAGI-2 release image (vLLM-Omni `b2c3ad414`, vLLM 0.35.0, PyTorch 2.14.0+cu132, FlashInfer 0.7.6.post1 with the PR overlay below). The two expert modules were staged in the older worker tree. Their executable Python matches this branch. The current source tree was tested separately with the MAGI-2 FlashInfer unit tests.

Each profile ran one warmup and two timed requests on the same node. The airport prompt, seed 42, 720p, 16 steps and 25 fps produced 102 frames for a four-second request. Only the routed expert configuration changed. Both profiles used the default attention path with no Cache-DiT or Sol Attention 2.

| Metric | FlashInfer BF16 | Mixed NVFP4 | Speedup |
| --- | ---: | ---: | ---: |
| Generation through decode | 31.100 s | 28.041 s | 1.11× |
| Server inference | 31.792 s | 28.751 s | 1.11× |
| Rank-local experts | 4.301 s | 1.916 s | 2.24× |

Generation took 31.064 s and 31.137 s with BF16 and 27.929 s and 28.153 s in mixed mode. Pipeline timing includes the benchmark hooks and excludes startup, warmup, MP4 encoding and transport. The timings overlap. The maximum PyTorch allocation on any rank from the first routed layer through decode was 158.22 GiB for BF16 and 110.97 GiB for mixed mode.

All eight ranks recorded 576 fused video calls each per mixed request. Every call used W4A4 on 93,600 generated video rows and W4A16 on the remaining 200 rows. Comparing decoded luma for the first timed clip in each profile gave 19.93 dB PSNR and 0.7407 SSIM relative to BF16. This measures pixel agreement on one prompt. It does not establish perceptual parity or isolate the effect of protecting non-video activations.

## Serving

Use the release BF16 checkpoint, a compatible vLLM-Omni environment with this checkout, eight B200, B300 or GB300 GPUs (SM100 or SM103), TP1, Ulysses 8, eager execution and the FlashInfer revision below. This experiment targets the two local heads per rank of MAGI-2 Base. It requires a build with `scaled_fp4_grouped_quantize` and the CuTe DSL W4A16 MoE wrapper.

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn MAGI2_NVFP4_PROTECT_NONVIDEO=1
vllm serve "$MODEL" --omni --model-class-name Magi2VideoPipeline \
  --num-gpus 8 --tensor-parallel-size 1 --ulysses-degree 8 \
  --text-encoder-tp-size 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --moe-backend flashinfer_cutedsl --init-timeout 2400 --stage-init-timeout 1800 \
  --diffusion-quantization-config '{"moe":"nvfp4_per_token"}'
```

Unset `MAGI2_NVFP4_PROTECT_NONVIDEO` for all-token NVFP4, including on SM120. The mixed mode requires the SM100 or SM103 W4A16 kernel. Omit the quantization argument as well for FlashInfer BF16. Restart the workers to change the weight layout.

## Reproduce the benchmark

The benchmark supports this checkout and the older `vllm/vllm-omni:magi-2` release image. For the older image it stages a temporary worker tree with the updated adapter, passes the video boundary through both communication paths and uses `Magi2BasePipeline`. It checks the legacy model source before making that change. The installed package stays untouched.

Use the resulting `fi_mounts` value in Pyxis `--container-mounts` alongside the model, checkout and output mounts. Check out the exact FlashInfer sources. In a compatible image with FlashInfer installed, mount the two paths read-only over the matching package paths in the image. The example uses a Python 3.12 image. Set `FI` to a new directory on the host.

```bash
git init "$FI"
git -C "$FI" fetch --depth=1 https://github.com/flashinfer-ai/flashinfer.git 09d7b8cda95d53a1cdbcbba37bad7186979c3125
git -C "$FI" checkout --detach FETCH_HEAD
site=/usr/local/lib/python3.12/dist-packages/flashinfer
moe=fused_moe/multi_head_latent_moe
trace=trace/templates/multi_head_latent_moe.py
fi_mounts="$FI/flashinfer/$moe:$site/$moe:ro,$FI/flashinfer/$trace:$site/$trace:ro"
```

Run the following from the repository root inside the container. Set `MODEL` and `OUT` to absolute paths visible to every worker. The output directory must have space for both sets of videos. Each server runs one warmup followed by two measured requests with the same airport prompt, seed 42, 720p, 25 fps, 16 steps and a requested duration of 4 seconds. The measured frame count comes from the video response.

```bash
export MODEL=/model
export OUT=/out
B=benchmarks/diffusion/magi2_flashinfer
bash "$B/run.sh" mixed "$OUT/mixed"
bash "$B/run.sh" bf16 "$OUT/bf16"
python3 "$B/summarize.py" "$OUT/bf16" "$OUT/mixed"
```

The report uses `magi2_e2e` for generation through audio and video decode, and `inference_time_s` for server timing. Local expert time sums CUDA event intervals around the rank-local expert call and takes the median of the eight sums per request. These intervals include routing and output assembly, and exclude the EP exchange, outer projections and shared branches. Each output directory contains the video clips, rank records and requests. The verifier checks the MP4 hashes, request identity, shape, precision and 36 × 16 = 576 routed calls per rank.

## Execution and memory

The loader splits vLLM-Omni's two contiguous gate and up halves, then packs the two local heads before releasing the BF16 expert weights. The video kernel uses its own weight layout. The protected runner groups 64 up rows with 64 gate rows, quantizes in groups of 64 experts, and keeps separate per-expert scales. The global FP32 scales are stored as bytes to preserve precision across dtype changes. The runner builds the strided MMA views from the current buffers after a device move. Its additional steady-state weight storage is about 30.38 GiB per rank for the 36 layers, excluding temporary buffers.

After the sequence-to-head exchange, the generated video prefix stays contiguous because the input shards are consecutive and each rank uses a stable modality sort. The adapter takes the global prefix length from the request. It routes the suffix with the native router, offsets the second head's local expert IDs by 256, and restores token order before the reverse exchange. This split is within a single forward pass. The benchmark uses all 16 steps and does not enable Cache-DiT or Sol Attention 2.
