# Diffusion Advanced Features

<!-- markdownlint-disable MD028 MD060 -->

## Table of Contents

- [Overview](#overview)
- [Supported Features](#supported-features)
- [Supported Models](#supported-models)
- [Feature Compatibility](#feature-compatibility)
- [Learn More](#learn-more)

## Overview

vLLM-Omni supports various advanced features for diffusion models:

- Acceleration: **cache methods**, **parallelism methods**, **startup optimizations**
- Memory optimization: **cpu offloading**, **quantization**
- Extensions: **LoRA inference**, **frame interpolation**
- Execution modes: **step execution**

## Supported Features

### Acceleration

#### Lossy Acceleration

Cache methods trade minimal quality for significant speedup. Quality loss is typically imperceptible with proper tuning.

| Method | Description | Best For |
|--------|-------------|----------|
| **[TeaCache](diffusion/cache_acceleration/teacache.md)** | Adaptive caching using modulated inputs | Quick setup, balanced quality/speed on single GPU |
| **[Cache-DiT](diffusion/cache_acceleration/cache_dit.md)** | Multiple caching techniques: DBCache, TaylorSeer, SCM | Fine-grained control, tunable quality-speed tradeoff |

#### MiniMax-H3 LiteVAE Decoder

[LiteVAE](diffusion/light_vae.md) uses a smaller video decoder to reduce
MiniMax-H3 decode latency. It preserves the video encoder and audio VAE but
can change generated pixels. Enable it with `additional_config.lightvae_decoder_path`.

#### MiniMax-H3 VAE Encoder Fast Path

The [encoder fast path](diffusion/minimax_h3_vae_encoder_fast_path.md) speeds up
the Ref2VA / I2VA reference encode on CUDA, ROCm and XPU. It is on by default in
FP32; `VLLM_OMNI_H3_VAE_ENCODE_BF16=1` adds a faster, lossy bf16 encode.

#### Experimental MiniMax-H3 Reference Isolation

`--kv-isolate` changes MiniMax-H3's bidirectional attention: visual-reference
queries read only visual-reference K/V, while other valid queries can read all
valid K/V. A fixed reference condition timestep allows one reference-KV capture
per denoising pass. Reuse uses pinned Host INT8 storage and asynchronous prefetch
into a two-layer device ring.

```bash
vllm serve /path/to/MiniMax-H3 --omni --task-type ref2va --kv-isolate
```

| Configuration | Behavior |
|---------------|----------|
| Neither KV flag | Existing model path |
| Only `--kv-offload-config` | Existing periodic reference-KV refresh policy |
| Only `--kv-isolate` | Isolation, one-time capture, Host INT8 and asynchronous prefetch |
| Both flags | Same as isolation alone; the entire offload configuration is ignored |

Reference isolation requires a fixed reference layout and rejects `keep_steps`
reference-layout switching.

This option defaults to off and does not use an environment-variable switch. **Isolation changes the learned model computation. It is not a lossless optimization.**

#### Diffusion KV Prefix Caching

[KV prefix caching](../design/feature/prefix_caching.md#diffusion-kv-prefix-caching)
reuses stable context KV across requests, rather than approximating denoise
steps. Enable `diffusion_kv_mode: paged_scheduler` and `enable_prefix_caching: true`
on the HunyuanImage3 standalone DiT stage. This is separate from the AR stage-output
cache, TeaCache and Cache-DiT.

| Model / combination | Scope |
|---------------------|-------|
| HunyuanImage3 standalone DiT | Stable text/reference-image prefix reuse; dynamic image tokens are excluded |
| TP4/SP1 + EP, CFGP1 | Validated reference-image prefix hits |
| TP2/SP2 (Ulysses) + EP, CFGP1 | Validated reference-image prefix hits; CFG guidance does not require CFG parallelism |
| Other SP/TP combinations, CFGP>1 | Prefix-hit E2E accuracy not yet validated |
| AR-imported KV / cross-stage missing-page transfer | Not covered by local prefix caching |
| Sleep mode | Rejected with prefix caching; discarded KV pages would leave stale cache hits |
| TeaCache / Cache-DiT, offload, quantization | Not validated with prefix hits |
| Step execution | Not supported with HunyuanImage3 paged KV; use request-level execution |
| Other diffusion models | No prefix-cache model adapter yet |

This table describes prefix-cache scope; the general parallelism tables below do
not establish prefix-hit compatibility. Floating-point kernel differences still
require accuracy validation. `dense_legacy` remains the default.

#### Lossless Acceleration

Parallelism methods distribute computation across GPUs without quality loss (mathematically equivalent to single-GPU).

| Method                                                                    | Description                                                                | Best For                                                            |
| ------------------------------------------------------------------------- | -------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| **[Ulysses-SP](diffusion/parallelism/sequence_parallel.md)**              | Sequence parallelism via all-to-all communication                          | High-resolution images (>1536px) or long videos with 2-8 GPUs       |
| **[Ring-Attention](diffusion/parallelism/sequence_parallel.md)**          | Sequence parallelism via ring-based communication                          | Videos, very long sequences, memory-constrained, with 2-8 GPUs      |
| **[CFG-Parallel](diffusion/parallelism/cfg_parallel.md)**                 | Splits CFG positive/negative branches across devices                       | Image editing with CFG guidance (true_cfg_scale > 1) on 2 GPUs      |
| **[Tensor Parallelism](diffusion/parallelism/tensor_parallel.md)**        | Shards model weights across devices                                        | Large models that don't fit in single GPU, with 2+ GPUs             |
| **[Pipeline Parallelism](diffusion/parallelism/pipeline_parallel.md)**    | Splits the denoising transformer block-wise across sequential GPU stages   | Large diffusion transformers that need lower per-GPU model memory   |
| **[HSDP](diffusion/parallelism/hsdp.md)**                                 | Weight sharding via FSDP2, redistributed on-demand at runtime              | Very large models (14B+) on limited VRAM, combinable with SP        |
| **[Expert Parallelism](diffusion/parallelism/expert_parallel.md)**        | Shards MoE expert MLP blocks across devices                                | MoE diffusion models (e.g., HunyuanImage3.0)                        |
| **[Cross-Card MoE Experts](diffusion/parallelism/mh_moe_head_groups.md)** | Shares the experts of each MoE head group between two devices              | Multi-head MoE models (e.g., MAGI-2-preview)                        |

#### Startup Optimization

| Method | Description | Best For |
|--------|-------------|----------|
| **[Multi-Thread Weight Loading](diffusion/startup_and_loading.md)** | Loads safetensors shards in parallel using a thread pool | All diffusion models; reduces startup from minutes to seconds |

**Note:** Some acceleration methods can be combined together for optimized performance. See [Feature Compatibility Table](#feature-compatibility) and [Feature Compatibility Tutorial](feature_compatibility.md) for detailed configuration examples.

### Memory Optimization

Memory optimization methods help reduce GPU memory usage, enabling inference on resource-constrained hardware or larger models.

| Method | Description | Best For |
|--------|-------------|----------|
| **[CPU Offload](diffusion/cpu_offload.md)** | Offloads model components to CPU memory | Limited VRAM, large models on consumer GPUs |
| **[Quantization](quantization/overview.md)** | Reduces transformer stages from BF16 to FP8/INT8/etc. | Limited VRAM, minimal accuracy loss    |
| **[VAE Parallelism](diffusion/parallelism/vae_parallelism.md)** | Distributes VAE decode work across GPUs | High-resolution generation with reduced VAE memory peak |

#### Release idle memory at the end of a diffusion stage

When a DiT stage shares devices with a separate VAE decoder stage, idle
memory in the DiT workers' allocator caches can leave too little memory for
decoding. To release unused blocks, set `additional_config.empty_cache_before_stage_end`
on the DiT stage. For example, if stage 1 runs the DiT, add the setting to
its existing deploy configuration:

```yaml
stages:
  - stage_id: 1
    additional_config:
      empty_cache_before_stage_end: true
```

You can also enable it at launch with `--stage-overrides`. If you already
use this argument, add the key to the DiT stage's `additional_config`.

```bash
vllm serve "$MODEL" --omni --deploy-config "$DEPLOY_CONFIG" \
  --stage-overrides '{"1":{"additional_config":{"empty_cache_before_stage_end":true}}}'
```

The option defaults to `false`. Each worker independently attempts to
release idle blocks before handing off a successful batch. In stepwise
execution, the worker does this for each completed request, even when
several finish in the same step. A runtime error during cache release logs
a warning and the worker continues the handoff.

The next request may spend more time allocating memory. If denoising and
decoding run in the same stage, the release happens after decoding.

### Extensions

Extension methods add specialized capabilities to diffusion models beyond standard inference.

| Method | Description | Best For |
|--------|-------------|----------|
| **[LoRA Inference](diffusion/lora.md)** | Enables inference with LoRA adapter weights, including stacking multiple adapters in one request | Reinforcement learning extensions |
| **[Frame Interpolation](diffusion/frame_interpolation.md)** | Inserts intermediate video frames after generation for smoother motion | Video generation pipelines that need higher temporal smoothness |

### Execution Modes

Execution modes control how the diffusion pipeline processes requests and
denoise steps.

| Method | Description | Best For |
|--------|-------------|----------|
| **[Diffusion Execution Modes](diffusion/execution_modes.md)** | Configures serial requests, request batching, step execution, continuous batching, and streaming output | Matching latency, throughput, cancellation, and output-delivery requirements |

**Note:** Request-level batching and step execution are capability-based.
Consult the execution guide and the selected pipeline's documentation for
current support.

### Quantization Methods

| Method | Configuration | Description | Best For |
|--------|--------------|-------------|----------|
| **[FP8](quantization/fp8.md)** | `quantization="fp8"` | FP8 W8A8 on validated transformer stages | Memory reduction, inference speedup |
| **[INT8](quantization/int8.md)** | `quantization="int8"` | INT8 W8A8 on validated transformer stages | Memory reduction, broad GPU compatibility |
| **[GGUF](quantization/gguf.md)** | `quantization="gguf"` | Native GGUF transformer-only weights (Q4, Q8, etc.) | Memory reduction on consumer GPUs |

## Supported Models

The following tables show which models support each feature:

- **🔀SP (Ulysses & Ring)**: Includes both Ulysses-SP and Ring-Attention methods
- ✅ = Fully supported
- ✅* = Supported with the constraint listed below the table
- ❌ = Not supported
- ❓ = Not verified; not recommended

> Notes:

> 1. CPU Offload has three strategies: model-level, layerwise, and distributed
>    layerwise. The tables below show **layerwise support** only. Split models
>    like Cosmos3 swap their reasoner/generator components for model-level
>    offload; see the [CPU Offload Guide](diffusion/cpu_offload.md).
> 2. The **💾Quantization** column is collapsed for readability. See [Quantization](quantization/overview.md) for per-method and per-model support details.

### ImageGen

| Model                    | ⚡TeaCache | ⚡Cache-DiT | 🔀SP (Ulysses & Ring) | 🔀CFG-Parallel | 🔀Tensor-Parallel | 🔀Pipeline-Parallel | 🔀HSDP | 💾CPU Offload (Layerwise) | 💾VAE-Patch-Parallel | 💾Quantization | 🔄Step Execution |
|--------------------------|:---------:|:----------:|:---------------------:|:--------------:|:-----------------:|:-------------------:|:------:|:-------------------------:|:--------------------:|:--------------:|:----------------:|
| **Bagel**                |     ✅     |     ✅      |           ✅           |       ✅        |         ✅         |          ❌          |   ✅    |             ✅             |          ❌           |       ❌        |        ✅         |
| **Boogu-Image**          |     ❌     |     ❌      |           ❌           |       ✅        |         ❌         |          ❌          |   ❌    |             ❌             |          ❌           |       ❌        |        ❌         |
| **FLUX.1-dev**           |     ✅     |     ✅      |           ❌           |       ✅        |         ✅         |          ❌          |   ✅    |             ❌             |          ❌           |       ✅        |        ❌         |
| **FLUX.1-schnell**       |     ❌     |     ✅      |           ❌           |       ✅        |         ✅         |          ❌          |   ✅    |             ❌             |          ❌           |       ✅        |        ❌         |
| **FLUX.2-klein**         |     ✅     |     ✅      |           ✅           |       ✅        |         ✅         |          ❌          |   ✅    |             ❌             |          ❌           |       ✅        |        ❌         |
| **FLUX.1-Kontext-dev**   |     ❌     |     ✅      |           ❌           |       ❌        |         ✅         |          ❌          |   ✅    |             ❌             |          ❌           |       ❌        |        ❌         |
| **FLUX.2-dev**           |     ✅     |     ✅      |           ✅           |       ✅        |         ✅         |          ❌          |   ✅    |             ✅             |          ✅           |       ❌        |        ❌         |
| **GLM-Image**            |     ❌     |     ❌      |           ❌           |       ✅        |         ✅         |          ❌          |   ✅    |             ❌             |          ❌           |       ❌        |        ❌         |
| **HiDream-O1-Image**     |     ❌     |     ✅      |           ❌           |       ❌        |         ✅         |          ❌          |   ❌    |             ❌             |          ❌           |       ❌        |        ❌         |
| **HunyuanImage3**        |     ❌     |     ✅      |           ❌           |       ❌        |         ✅         |          ❌          |   ❌    |             ❌             |          ❌           |       ✅        |        ✅*        |
| **Krea 2**               |     ❌     |     ✅      |           ❌           |       ❌        |         ❌         |          ❌          |   ✅    |             ✅             |      ✅ (decode)      |       ❌        |        ❌         |
| **LongCat-Image**        |     ✅     |     ✅      |           ✅           |       ✅        |         ✅         |          ❌          |   ❌    |             ✅             |          ❌           |       ❌        |        ❌         |
| **LongCat-Image-Edit**   |     ✅     |     ✅      |           ✅           |       ✅        |         ✅         |          ❌          |   ❌    |             ✅             |          ❌           |       ❌        |        ❌         |
| **MammothModa2(T2I)**    |     ✅     |     ✅      |           ❌           |       ❌        |         ❌         |          ❌          |   ❌    |             ❌             |          ❌           |       ✅*       |        ❌         |
| **Nextstep_1(T2I)**      |     ❓     |     ❓      |           ❌           |       ✅        |         ✅         |          ❌          |   ❌    |             ✅             |          ❌           |       ❌        |        ❌         |
| **OmniGen2**             |     ❌     |     ✅      |           ✅           |       ❌        |         ✅         |          ❌          |   ❌    |             ❌             |          ❌           |       ❌        |        ❌         |
| **Ovis-Image**           |     ❌     |     ✅      |           ❌           |       ✅        |         ❌         |          ❌          |   ❌    |             ✅             |          ❌           |       ❌        |        ❌         |
| **P-Image-OSS**          |     ❌     |     ❌      |           ❓           |       ❌        |         ❓         |          ❌          |   ❌    |             ❓             |          ❌           |       ❓        |        ❌         |
| **Qwen-Image**           |     ✅     |     ✅      |           ✅           |       ✅        |         ✅         |          ❌          |   ✅    |             ✅             |      ✅ (decode)      |       ✅        |        ✅         |
| **Qwen-Image-2512**      |     ✅     |     ✅      |           ✅           |       ✅        |         ✅         |          ❌          |   ✅    |             ✅             |      ✅ (decode)      |       ✅        |        ✅         |
| **Qwen-Image-Edit**      |     ✅     |     ✅      |           ✅           |       ✅        |         ✅         |          ❌          |   ✅    |             ✅             |      ✅ (decode)      |       ❌        |        ❌         |
| **Qwen-Image-Edit-2509** |     ✅     |     ✅      |           ✅           |       ✅        |         ✅         |          ❌          |   ✅    |        ✅ (decode)         |          ✅           |       ❌        |        ❌         |
| **Qwen-Image-Layered**   |     ✅     |     ✅      |           ✅           |       ✅        |         ✅         |          ❌          |   ✅    |             ✅             |      ✅ (decode)      |       ❌        |        ❌         |
| **Qwen-Image-2.1**       |     ❌     |     ✅      |           ❓           |       ✅        |         ✅         |          ❌          |   ❓    |             ❓             |      ✅ (decode)      |       ✅        |        ✅         |
| **SenseNova-U1**         |     ❌     |     ✅      |           ❌           |       ✅        |         ✅         |          ❌          |   ❌    |             ✅             |          ❌           |       ❌        |        ❌         |
| **SenseNova-U1.5**       |     ❌     |     ✅      |           ❌           |       ✅        |         ✅         |          ❌          |   ❌    |             ✅             |          ❌           |       ✅        |        ❌         |
| **SenseNova-U1-A3B**     |     ❌     |     ❌      |           ❌           |       ✅        |         ✅         |          ❌          |   ❌    |             ❌             |          ❌           |       ❌        |        ❌         |
| **Stable-Diffusion-XL**  |     ❌     |     ❌      |           ✅           |       ✅        |         ✅         |          ❌          |   ✅    |             ✅             |      ✅ (decode)      |       ❌        |        ❌         |
| **Stable-Diffusion3.5**  |     ❌     |     ✅      |           ❌           |       ✅        |         ✅         |          ❌          |   ❌    |             ✅             |      ✅ (decode)      |       ❌        |        ❌         |
| **Z-Image**              |     ✅     |     ✅      |           ✅           |       ❓        |   ✅ (TP=2 only)   |          ❌          |   ✅    |             ❌             |      ✅ (decode)      |       ✅        |        ❌         |
| **ERNIE-Image**          |     ❌     |     ✅      |           ✅           |       ❓        |         ✅         |          ❌          |   ✅    |             ✅             |          ❌           |       ❌        |        ❌         |
| **Cosmos3**              |     ❌     |     ✅      |           ✅           |       ✅        |         ✅         |    ❓    |   ✅    |             ✅             |      ✅ (decode)      |       ✅        |        ❌         |

> Notes:
>
> 1. Nextstep_1(T2I) does not support cache acceleration methods such as TeaCache or Cache-DiT.
> 2. `Tongyi-MAI/Z-Image-Turbo` is a distilled model with minimal NFEs; CFG-Parallel is not necessary.
> 3. Cosmos3 T2I uses `Cosmos3OmniDiffusersPipeline` with `modalities=["image"]`. Model-level CPU offload swaps the nested UND reasoner and GEN generator pathways; layerwise offload remains available for blockwise GEN/UND offload.
> 4. Krea 2 currently supports single-GPU inference plus LoRA, Cache-DiT, HSDP, CPU/layerwise offload, and VAE-patch-parallel (decode). TP/SP/CFG-Parallel are not yet wired. The few-step distilled (Turbo) checkpoint uses `is_distilled=true` (fixed timestep shift `mu=1.15`); generate at 2048x2048 by default with `num_inference_steps≈8` and `guidance_scale=0`. The Raw checkpoint uses 1024x1024, `num_inference_steps=28`, and `guidance_scale=4.5`.
> 5. HunyuanImage3 supports step execution. Multi-request step execution requires `TORCH_SDPA`; see [Diffusion Execution Modes](diffusion/execution_modes.md#step-execution).
> 6. BAGEL step execution supports image generation with `bagel.yaml`, `bagel_think.yaml`, and `bagel_single_stage.yaml`; two-stage Thinker execution and explicit single-stage text output remain on their existing complete-request paths. Image requests require `num_inference_steps >= 2`. BAGEL step execution cannot currently be combined with sequence parallelism or a diffusion cache backend; see [Diffusion Execution Modes](diffusion/execution_modes.md#step-execution).
> 7. MammothModa2 runs its DiT stage on the diffusion runner (`StageExecutionType.DIFFUSION`). Online FP8 is supported for the DiT stage only: set `quantization: fp8` on `stage_id: 1` in the deploy YAML and keep the stage-0 AR model in BF16. Cache-DiT is enabled through the standard diffusion-stage knobs on the same stage entry (`cache_backend: cache_dit`, plus optional `cache_config` / `enable_cache_dit_summary`). The runner installs the backend at startup and the pipeline adopts it per request. Only the repeated main-layer stack is cached; requests with `text_guidance_scale = 1.0` bypass the cache hooks.
> 8. Qwen-Image-2.1 (`QwenImage21Pipeline`) handles both text-to-image and image-conditioned generation (up to 10 condition images) and supports LoRA through `QwenImageLoraLoaderMixin`. Ulysses sequence parallelism is wired and ring attention is not supported, but multi-GPU padding e2e and a parity number are not in this PR's H200 results, so SP stays ❓. Cache-DiT is available through the pipeline's `supports_cache_dit` opt-in and the full-forward path (it preserves the transformer's built-in prefix KV cache; step execution cannot be combined with a diffusion cache backend). While Cache-DiT is active, CUDA decode graphs are bypassed and model-level CPU offload does not retain fixed DiT staging for them. TeaCache remains unavailable. The built-in prefix KV cache for the text/condition prefix is a separate feature from those cache backends. Online FP8 is documented in the quantization guide with H200 numbers.
> 9. SenseNova-U1-A3B: `--cfg-parallel-size 2` and TP=2 both complete. CFG-P covers t2i 2-branch (`cond`+`uncond`), img2img 2-branch (`cond`+`img_cond` when `img_cfg_scale=1`), and img2img 3-branch (`cond`+`img_cond`+`uncond` when `img_cfg_scale` is neither 1 nor equal to `cfg_scale`; 3 branches on 2 ranks dispatch as `[[0, 2], [1]]`). Cache-DiT does not: the adapter is declared on `SenseNovaU1Model`, but discovery walks `_dit_modules` (`language_model` / `SenseNovaU1ForCausalLM`) and raises. Layerwise CPU offload is a no-op for the same reason — that class has no `_layerwise_offload_blocks_attrs`, so the 72.2 GiB expert weights stay resident.
> 10. Cosmos3 Pipeline-Parallel is validated for T2V/I2V with PP=2. T2I remains ❓ because an image-generation PP run was not included in the validation evidence. Cosmos3 rejects every cache backend (TeaCache, SeaCache, Cache-DiT) and model-level CPU offload (`--enable-cpu-offload`) together with PP at startup; the PP/SP path re-shards GEN states at each stage boundary.
> 11. Cache-DiT cannot be combined with CFG-Parallel when sequence or tensor parallelism is also enabled; see the [Cache-DiT guide](diffusion/cache_acceleration/cache_dit.md#parallelism-compatibility).

### VideoGen

| Model                        | ⚡TeaCache | ⚡Cache-DiT | 🔀SP (Ulysses & Ring) | 🔀CFG-Parallel | 🔀Tensor-Parallel | Pipeline-Parallel | 🔀HSDP | 💾CPU Offload (Layerwise) | 💾VAE-Patch-Parallel | 💾Quantization | 🔄Step Execution |
|------------------------------|:---------:|:----------:|:---------------------:|:--------------:|:-----------------:|:-----------------:|:------:|:-------------------------:|:--------------------:|:--------------:|:----------------:|
| **Wan2.2**                   |     ❌     |     ✅      |           ✅           |       ✅        |         ✅         |         ✅         |   ✅    |             ✅             |  ✅ (encode/decode)   |       ❌        |        ❌         |
| **Vidu S3 (Mini/Pro)**      |     ❌     |     ❌      | ✅ (Mini, Ulysses only) |       ❌        | ✅ (Pro, TP4)      |         ❌         |   ❌    |             ❌             |  ✅ (Mini, encode/decode)   | ✅ (A5 MXFP8) | ✅ (AR Diffusion) |
| **[Matrix-Game 4.0](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Skywork/Matrix-Game-4.0.md)** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❓ (online FP8) | ❌ |
| **ABot-World**               |     ❌     |     ❌      |           ❌           |       ❌        |         ✅         |         ❌         |   ❌    |             ❓             |          ❌           |       ❌        |   ✅ (one request) |
| **ABot-World 0.5 Iris**      |     ❌     |     ❌      |           ❌           |       ❌        |         ❓         |         ❌         |   ❌    |             ❓             |          ❌           |       ❌        |   ✅ (one request) |
| **Praxis-1**                 |     ❌     |     ❌      |           ❌           |       ❌        |         ❌         |         ❌         |   ❌    |             ❌             |          ❌           |       ❌        |        ❌         |
| **Invoker-Render 1.0**       | ❌ | ❌ | ❓ (Ulysses only) | ❌ | ✅* (TP4) | ❓ | ❓ | ❓ | ❓ | ✅* (FP8) | ✅* (one request) |
| **Wan2.2-S2V**               |     ❌     |     ✅      |           ✅           |       ✅        |         ✅         |         ❌         |   ✅    |             ✅             |  ✅ (encode/decode)   |       ❌        |        ❌         |
| **Wan2.1-VACE**              |     ❌     |     ✅      |           ✅           |       ✅        |         ✅         |         ❌         |   ✅    |             ✅             |      ✅ (decode)      |       ❌        |        ❌         |
| **LTX-2**                    |     ❌     |     ✅      | ✅ (Ulysses only) |       ✅        |         ✅         |         ❌         |   ✅    |             ✅             |      ✅ (decode)      |       ❌        |        ❌         |
| **LTX-2.3**                  |     ❌     |     ✅      | ✅ (Ulysses only) |       ✅        |         ✅         |         ❌         |   ✅    |             ✅             |      ✅ (decode)      |       ❌        |        ❌         |
| **LTX-2.5**                  |     ❌     | ❓ (one-stage) | ✅* (Ulysses only) | ✅ (Full only) |         ❓         |         ❌         |   ✅    |             ✅             |      ✅ (decode)      |    ❓ (FP8)     |        ❌         |
|  **SANA-Video-2B T2V I2V**   |     ❌     |     ❌      |   ✅ (`--usp`, frame-sharded)   |       ✅       |  ✅ (TP=2 only)   |         ❌         |   ❌   |            ❌             |          ❌          |       ❌       |        ❌        |
| **Helios**                   |     ❌     |     ✅      |           ✅           |       ✅        |         ✅         |         ❌         |   ✅    |             ✅             |          ❌           |       ❌        |        ✅*        |
| **HunyuanVideo-1.5 T2V I2V** |     ❌     |     ✅      |           ✅           |       ✅        |         ✅         |         ❌         |   ✅    |             ✅             |  ✅ (encode/decode)   |       ✅        |        ❌         |
| **Kandinsky 6 TI2VA**        | ✅* (uncalibrated) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ (decode) | ✅ (FP8) | ✅ (1 request) |
| **Kandinsky S2V 1.0 (base and distilled)** |     ❌     |     ❌      | ✅ (Ulysses only)<sup>9</sup> |       ❌        |         ✅         |         ❌         |   ❌    |             ✅             |          ❌           |       ❌        |        ❌         |
| **Cosmos3**                  |     ❌     |     ✅      |           ✅           |       ✅        |         ✅         |     ✅     |   ✅    |             ✅             |  ✅ (encode/decode)   |       ✅        |        ❌         |
| **Cosmos3-Nano-Transfer-Auto**      |     ❌     |     ❌      | ✅ (strict Ulysses) | ✅ (2-way) | ❓ | ❌ | ❓ | ❓ | ❌ | ❓ | ❌ |
| **Cosmos3-Nano-Sim-Transfer**       |     ❌     |     ❌      | ❌ | ❌ | ❓ | ❌ | ❓ | ❓ | ❌ | ❓ | ❌ |
| **LingBot-Video**            |     ❌     |     ❌      |           ❌           |       ❌        |         ❌         |         ❌         |   ❌    |             ✅             |          ❌           |       ❌        |        ❌         |
| **LongCat-Video-Avatar-1.5** |     ❌     |     ❌      |           ❌           |       ❌        |         ❌         |         ❌         |   ❌    |             ❌             |          ❌           |       ❌        |        ❌         |
| **MiniMax-H3** ([FastH3 single-card guide](https://github.com/vllm-project/vllm-omni/blob/main/recipes/FastVideo/FastH3%20RefOmni%20Single%20Card.md)) | ✅ (FL2VA) | ✅ | ✅ | ❌ | ✅ (DiT/TE) | ❌ | ✅ | ✅ | ✅ (tile) | ✅ (DiT) | ❌ |
| **[Regenerate IC](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Efficient-Large-Model/Open-H3-Regenerate-2K-IC-B300.md)** | ❌ | ❌ | ❓ | ❌ | ❓ | ❓ | ❓ | ❌ (DiT) | ❓ | ❌ | ❌ |
| **PAN 2 T2V I2V**            |     ❌     |     ✅      | ✅ (Ulysses only)<sup>6</sup> |       ✅        |         ✅         |         ❌         |   ✅    |             ✅             |      ✅ (decode)      |       ❓        |        ❌         |
| **[MAGI-2](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-B300.md)** · [MUSA](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-MUSA-MTTS5000.md) · [950DT](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-NPU-950DT.md) · [910B](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-NPU-910B.md) · [AMD](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-ROCm.md) | ❌ | ✅ (1 request) | ✅ (Ulysses, Ring or AllGather-KV) | ❌ | ✅ (DiT/TE) | ❌ | ✅ (see HSDP limits) | ✅ (rank-local DLO) | ✅ (Turbo decode) | ✅ (routed experts) | ✅ (1 request) |
| **MAGI-2 Preview**           |     ❌     |     ✅      |      ✅ (Ulysses)       |    ✅ (2-way)   |         ✅         |         ❌         |   ✅    | ✅ (1-GPU/LW; DLO DP-AG/SP no-AG) |       ✅ (tile)       |       ❌        |        ❌         |
| **SANA-WM**                  |     ❌     |     ❌      |          ❌<sup>5</sup> |       ✅        |         ✅         |         ❌         |   ❌    |             ❌             |          ❌           |       ❌        |        ❌         |
| **[Hy-Nomas](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Tencent/Hy-Nomas.md)** (Diffusers-format weights) | ❌ | ❌ | ✅ (Ulysses only) | ❌ | ❌ | ❌ | ❌ | ✅ (module only) | ❌ | ✅ (PixelUMM FP8 only) | ❌ |

> Notes:
> Cosmos3-Nano-Transfer-Auto runs CFGP and strict Ulysses CP on GB200; HSDP and TP are configuration-only;
> see the [Cosmos3-Nano-Transfer-Auto recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/cosmos3/Cosmos3-Nano-Transfer-Auto-GB200.md).
> It supports opt-in SeaCache (`--cache-backend sea_cache`); other cache backends are rejected at startup.
> HSDP and TP are alternative memory modes and cannot be combined.
>
> Cosmos3-Nano-Sim-Transfer is qualified on one GB200 with the default dense deployment. It rejects
> SP, PP, and VAE-patch parallelism at load time, and its distilled inference requires guidance 1.0;
> see the [Cosmos3-Nano-Sim-Transfer recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/cosmos3/Cosmos3-Nano-Sim-Transfer-GB200.md).
>
> 5\. SANA-WM cannot support sequence parallelism: its bidirectional gated delta
> recurrence carries state across frames, so a rank cannot denoise a slice of
> the token sequence in isolation. Doing so would need a distributed scan or
> an all-gather before every GDN block. The remaining ❌ columns are simply
> unvalidated on this model, not known-broken.
> 6. PAN 2 rejects ring and all-gather sequence parallelism at startup: its padded
> joint video/text sequence needs an attention mask those modes do not carry. Use
> Ulysses (`--usp`), CFG-Parallel, and Tensor-Parallel, alone or combined. Under
> Ulysses, PAN 2 always masks the padding sequence parallelism adds, whatever
> `mask_sp_padding` is set to, so the output matches one GPU; attention backends
> that cannot take a mask, such as `SAGE_ATTN` and `SAGE_ATTN_3`, fail when that
> padding is needed (for example 704x1248 at `--usp 4`). Layerwise and
> distributed layerwise offload combine with all three; HSDP does not reduce memory
> together with distributed layerwise offload, so use one or the other.
>
> 7\. Vidu S3 Mini uses Ulysses only (`ulysses_degree` 1, 2, 4 or 8, no ring
> or allgather). Pro uses TP4 across four devices. On Ascend, MindIE-SD can
> distribute Pro experts with static EP4 over those same four ranks while
> attention stays on TP4. When Mini runs on multiple devices, it shards VAE
> encoding and decoding spatially if `vae_patch_parallel_size` equals
> `ulysses_degree`. Pro always shards its VAE over its four TP ranks and requires
> `vae_patch_parallel_size` to stay at 1. Both variants default to pre-quantized
> backbones (Mini INT8 W8A8, Pro W4A8). On Ascend A5, the backbone and refiner
> independently support online MXFP8. See
> the [950DT recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/GensPI/Vidu-S3-NPU-950DT.md#online-mxfp8-quantization)
> for component settings and MindIE-SD expert placement. The realtime
> profiles run one active session with AR-Diffusion paged KV and stream each
> generated window through `/v1/realtime/video`. See the
> [B200 offline recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/GensPI/Vidu-S3-B200.md),
> [H200 realtime recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/GensPI/Vidu-S3-H200.md),
> and the [RTX 5090 offline recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/GensPI/Vidu-S3-RTX-5090.md).

> 8\. Invoker-Render uses full forwards for files and step execution for live proxy frames.
> Earlier H200 runs covered BF16 TP4 file generation and FP8 streaming. The current streaming
> profiles still need real-weight validation with standard diffusion TP. See the
> [H200 recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/inclusionAI/Invoker-Render-H200.md).

> 9\. Kandinsky S2V rejects ring and all-gather sequence parallelism, CFG-Parallel (base CFG runs sequentially and
> distilled checkpoints run without guidance), pipeline parallelism, text encoder tensor
> parallelism, HSDP, VAE patch parallelism, cache backends, quantization and LoRA at startup. With `--enforce-eager` and
> `DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA`, Ulysses matches one GPU bit for bit at the
> model's resolution buckets; a custom size that needs SP padding is masked, which moves
> SDPA to another kernel, and backends that cannot take a mask (`SAGE_ATTN`,
> `SAGE_ATTN_3`) fail there. Tensor parallelism does not guarantee bitwise equality.
> Under any parallel layout each rank decodes a share of the 5-second chunks
> and sends its frames to rank 0 over the CPU group.

> Helios and MAGI-2 require `max_num_seqs=1` for step execution.

> On MUSA, MAGI-2 loads BF16, W8A8-FP8 (Block-128) and W4A16 (INT4, group size 128) checkpoints.
> For W4A16, use the BF16 command with DiT TP1, rank-local offload and `magi2_dlo_cache_gib=0`.
> Each rank unpacks its weights to BF16 on the host and keeps the router in FP32. See the
> [MUSA recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-MUSA-MTTS5000.md).

> MAGI-2 can select [RainFusion](diffusion/attention_backends/rainfusion.md)
> through `--diffusion-attention-config` for BF16 sparse attention on A2/A3 or
> mixed-precision attention on Ascend 950. The default path is unchanged.
> See the 910B and 950DT recipes under `recipes/SandAI/` for device requirements.

#### Frame Interpolation Support

- **Supported**: Wan2.2 text-to-video, image-to-video, and TI2V pipelines; SANA-Video-2B native text-to-video and image-to-video pipelines
- **Not supported**: Wan2.1-VACE, LTX-2, LTX-2.3, LTX-2.5, Helios, HunyuanVideo-1.5, DreamID-Omni, SANA-WM, Invoker-Render; SANA-Video-2B Diffusers-adapter text-to-video and image-to-video pipelines

### AudioGen

| Model                 | ⚡TeaCache | ⚡Cache-DiT | 🔀SP (Ulysses & Ring) | 🔀CFG-Parallel | 🔀Tensor-Parallel | 🔀Pipeline-Parallel | 🔀HSDP | 💾CPU Offload (Layerwise) | 💾VAE-Patch-Parallel | 💾Quantization | 🔄Step Execution |
|-----------------------|:---------:|:----------:|:---------------------:|:--------------:|:-----------------:|:-------------------:|:------:|:-------------------------:|:--------------------:|:--------------:|:----------------:|
| **LongCat-AudioDiT2-AR-2.5B** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❓ | ❌ | ❌ | ❌ |
| **Stable-Audio-Open** |     ✅     |     ❌      |           ❓           |       ❓        |         ❌         |          ❌          |   ✅    |             ✅             |          ❌           |       ✅        |        ❌         |

LongCat-AudioDiT2 uses eager FP32 on A3 for non-streaming speech synthesis and voice cloning. [A3 recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/meituan-longcat/LongCat-AudioDiT2-AR-2.5B-Ascend-A3.md)

## Feature Compatibility

**Legend:**

- ✅: Functionality is supported
- ❌: No support plan
- ❓: Not verified yet and Not Recommended

|  | ⚡TeaCache | ⚡Cache-DiT | 🔀Ulysses-SP | 🔀Ring-Attn | 🔀CFG-Parallel | 🔀Tensor Parallel | 🔀HSDP | 🔀Expert Parallel | 💾CPU Offloading (Layerwise) | 💾CPU Offloading (Module-wise) | 💾VAE Patch Parallel | 💾FP8 Quant | 🔧LoRA Inference | 🔄Step Execution |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **⚡TeaCache** | | | | | | | | | | | | | | |
| **⚡Cache-DiT** | ❌ | | | | | | | | | | | | | |
| **🔀Ulysses-SP** | ✅ | ✅ | | | | | | | | | | | | |
| **🔀Ring-Attn** | ✅ | ✅ | ✅ | | | | | | | | | | | |
| **🔀CFG-Parallel** | ✅ | ✅ | ✅ | ✅ | | | | | | | | | | |
| **🔀Tensor Parallel** | ✅ | ✅ | ✅ | ✅ | ✅ | | | | | | | | | |
| **🔀HSDP** | ❓ | ❓ | ✅ | ❓ | ✅ | ❌ | | | | | | | | |
| **🔀Expert Parallel** | ❓ | ❓ | ❓ | ❓ | ❓ | ❓ | ❓ | | | | | | | |
| **💾CPU Offloading (Layerwise)** | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | | | | | | |
| **💾CPU Offloading (Module-wise)** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❓ | ❓ | ❌ | | | | | |
| **💾VAE Patch Parallel** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ | | | | |
| **💾FP8 Quant** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❓ | ❓ | ✅ | ✅ | ✅ | | | |
| **🔧LoRA Inference** | ❓ | ❓ | ❓ | ❓ | ❓ | ❓ | ❓ | ❓ | ❓ | ❓ | ❓ | ❓ | | |
| **🔄Step Execution** | ❌ | MAGI-2 only | ✅ | ✅ | ✅ | ✅ | ❓ | ❓ | ✅ | ❓ | ✅ | ✅ | ✅ | |

!!! info

    1. HSDP can be combined with Ulysses-SP or CFG-Parallel. Tensor Parallel
       and HSDP are not compatible; other HSDP combinations in the table
       remain unverified.
    2. TeaCache and Cache-DiT are not compatible.
    3. CPU Offloading (Layerwise) and CPU Offloading (Module-wise) are not compatible.
    4. The CPU Offloading (Layerwise) row describes local layerwise offload.
       Multi-device Distributed Layerwise Offload has a separate topology and
       compatibility matrix in the [Distributed Layerwise Offloading guide](diffusion/offloader/distributed_layerwise_offload.md).
    5. The compatibility matrix uses FP8 as the representative quantization method.
    6. MAGI-2 can use Cache-DiT in single-request step execution.
       Other step pipelines require diffusion cache backends to be disabled.
       For LoRA, each scheduled batch activates a single adapter, which may
       combine multiple LoRAs. Requests with different `lora_request` combinations
       or `lora_scale` values run in separate batches.
    7. Cache-DiT rejects CFG parallelism combined with sequence or tensor parallelism in the same run: `cfg_parallel_size > 1` with `sequence_parallel_size > 1` or `tensor_parallel_size > 1` raises an error. Disable Cache-DiT or set `sequence_parallel_size=1` and `tensor_parallel_size=1`. See the [Cache-DiT guide](diffusion/cache_acceleration/cache_dit.md#parallelism-compatibility).

## Multi-Thread Weight Loading

The loading guide now lives at [Diffusion Startup and
Loading](diffusion/startup_and_loading.md). This heading remains so existing
links to this section continue to work.

## Learn More

The Diffusion Acceleration navigation groups the remaining guides as follows:

| Area | Guide |
| --- | --- |
| Compatibility | [Feature Compatibility](feature_compatibility.md) |
| CPU offloading | [CPU Offloading](diffusion/cpu_offload.md) |
| Cache acceleration | [TeaCache](diffusion/cache_acceleration/teacache.md), [Cache-DiT](diffusion/cache_acceleration/cache_dit.md) |
| KV cache paging | [Scheduler-Managed Paged KV Cache](diffusion/paged_kv_cache.md) |
| Parallelism | [Parallelism Overview](diffusion/parallelism/overview.md) |
| Attention | [Attention Backends](diffusion/attention_backends.md) |
| Compilation | [Regional Compilation](diffusion/regional_compilation.md) |
| Device graphs | [Denoise Step Graphs](diffusion/denoise_graph.md) |
| VAE decode | [Wan VAE Decoder Fast Path](diffusion/vae_fast_path.md) |
| VAE encode | [MiniMax-H3 VAE Encoder Fast Path](diffusion/minimax_h3_vae_encoder_fast_path.md) |
| Video extension | [Frame Interpolation](diffusion/frame_interpolation.md) |
| Startup | [Startup and Loading](diffusion/startup_and_loading.md) |
| Adapters | [LoRA](diffusion/lora.md) |

Related cross-model and runtime features are documented separately:

- [Quantization](quantization/overview.md) covers diffusion-only models,
  multi-stage omni/TTS models, and multi-stage diffusion models.
- [Execution Modes and Streaming](diffusion/execution_modes.md) covers the
  diffusion runtime, including batching, step execution, and streaming output.
