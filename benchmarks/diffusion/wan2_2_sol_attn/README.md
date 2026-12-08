# Wan2.2 TI2V-5B Sol-Attn on Ascend 910B3

On a 50-step text-to-video request, default Sol reduced generation latency from 439.30 s to 266.90 s (1.65×) and DiT time from 401.60 s to 230.65 s (1.74×). Relative to FlashAttention, mean per-frame PSNR was 21.37 dB and SSIM was 0.8200.

## Configuration

The benchmark used vLLM-Omni `5cdb2dd42`, vLLM 0.34.0, torch-npu 2.10.0.post7 and CANN 9.3.0. The MindIE-SD wheel was built from the merged [PR 929](https://gitcode.com/Ascend/MindIE-SD/pull/929) at `3ec1e2ba`. The tested PyPI 3.3.3 aarch64 wheel lacks the Python entry point, so a worker with that wheel uses the Flash fallback. [Usage, build requirements and reproduction commands](../../../docs/user_guide/diffusion/attention_backends/sol_attn.md)

Every timed run used the same 910B3, BF16 weights, text prompt, 1280 × 704 resolution, 121 frames at 24 fps, UniPC, CFG 5, flow shift 5 and seed 1024. Each configuration was timed once after engine warm-up. Sol applies only to video self-attention. The default uses diagonal thresholding, `tau=1.0`, four initial dense steps and one initial dense layer. [Full prompt and wheel checksum](https://github.com/Ea510chan/vllm-omni/blob/934307bbf06ee7f8eae154ba036cec2931598f5b/review/wan2.2-sol-attn/merged-929/environment.json)

## 50-step comparison

| Stage | Flash (s) | Default Sol (s) | Full dense (s) |
| --- | ---: | ---: | ---: |
| Weight loading | 41.540 | 42.906 | 36.795 |
| Prompt and negative prompt | 0.139 | 0.139 | 0.138 |
| DiT (100 forwards) | 401.603 | 230.654 | 403.304 |
| Denoising loop, including DiT | 401.969 | 231.045 | 403.715 |
| VAE decode | 30.083 | 30.194 | 30.199 |
| Warmed generation request | 439.299 | 266.900 | 442.164 |
| MP4 export | 6.488 | 6.058 | 6.082 |
| Launch through MP4, including warm-up | 573.428 | 403.429 | 572.149 |

The intervals overlap. Generation request time excludes weight loading, warm-up and media export. Quality metrics use the 121 uncompressed FP32 frames. The full-dense control produced exactly the same frames as explicit Flash, with zero Sol calls and zero Morton reorders.

In the default Sol run, 2,668 of 3,000 self-attention calls reached the sparse kernel. The pooled approximation covered 68.97% of block pairs inside Sol calls and 61.34% across all calls. Routing was measured independently on another 910B3 with the same fused device binary. Each routing video's decoded RGB matched its timed counterpart. [Stage timings and routing evidence](https://github.com/Ea510chan/vllm-omni/blob/934307bbf06ee7f8eae154ba036cec2931598f5b/review/wan2.2-sol-attn/merged-929/README.md)

![Model-generated Flash and default Sol outputs at frames 1, 61 and 121](https://raw.githubusercontent.com/Ea510chan/vllm-omni/934307bbf06ee7f8eae154ba036cec2931598f5b/review/wan2.2-sol-attn/merged-929/frame-comparison.png)

The top row shows Flash; the bottom row shows default Sol. [Side-by-side generated video, Flash on the left](https://github.com/Ea510chan/vllm-omni/blob/934307bbf06ee7f8eae154ba036cec2931598f5b/review/wan2.2-sol-attn/merged-929/flash-vs-sol.mp4)

## Dense-step sweep

The sweep varies the dense prefix from 0 to 50 in five-step increments. At 30 initial dense steps, the request took 366.04 s (1.20×) with 37.32 dB PSNR and 0.9819 SSIM. Two attempts each at 20 and 25 steps encountered co-tenancy. The reported replacements had no observed co-tenancy. [Results for every configuration](https://github.com/Ea510chan/vllm-omni/blob/934307bbf06ee7f8eae154ba036cec2931598f5b/review/wan2.2-sol-attn/merged-929/results.csv)

![Generation request latency and mean frame PSNR versus initial dense steps](https://raw.githubusercontent.com/Ea510chan/vllm-omni/934307bbf06ee7f8eae154ba036cec2931598f5b/review/wan2.2-sol-attn/merged-929/dense-steps.png)

## Validation

The measured integration passed 277 Omni unit tests, five upstream operator reference cases and two offline NPU tests. The sparse smoke test crosses the dense-to-Sol boundary. The fallback test compares a worker missing Sol capability with explicit Flash. [Unit tests](../../../tests/diffusion/models/wan2_2/test_wan22_sol_attn.py) · [Offline tests](../../../tests/e2e/offline_inference/test_wan22_t2v.py)
