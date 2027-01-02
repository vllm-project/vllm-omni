# Cache-DiT

This section describes how to add cache-dit acceleration to a new diffusion pipeline. We use the Qwen-Image pipeline and LongCat-Image pipeline as reference implementations.

---

## Table of Contents

- [Overview](#overview)
- [Standard Models: Automatic Support](#standard-models-automatic-support)
- [Custom Architectures: Writing Custom Implementation](#custom-architectures-writing-custom-implementation)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Reference Implementations](#reference-implementations)
- [Summary](#summary)

---

## Overview

### What is Cache-DiT?

Cache-DiT is an acceleration library for Diffusion Transformers (DiT) that caches intermediate computation results across denoising steps. The core insight is that adjacent denoising steps often produce similar intermediate features, so we can skip redundant computations by reusing cached results.

The library supports three main caching strategies:

- **DBCache:** Dynamic block-level caching that selectively computes or caches transformer blocks based on residual differences
- **TaylorSeer:** Calibration-based prediction that estimates block outputs using Taylor expansion
- **SCM (Step Computation Masking):** Dynamic step skipping based on configurable policies

### Architecture

vLLM-omni integrates cache-dit through the `CacheDiTBackend` class, which provides a unified interface for managing cache-dit acceleration on diffusion models.

Code outside `vllm_omni/diffusion/cache` must import Cache-DiT symbols from the
package-level API: `vllm_omni.diffusion.cache.cachedit`. Model integrations
should use the re-exported `ForwardPattern` and `is_cached()` helpers from that
API instead of importing them from `cache_dit` directly.

| Method/Class             | Purpose                      | Behavior                                                  |
| ------------------------ | ---------------------------- | --------------------------------------------------------- |
| `CacheDiTBackend`        | Unified backend interface    | Automatically handles enabler selection and cache refresh |
| `enable_cache_for_dit()` | Apply caching to transformer | Configures DBCache on transformer blocks                  |
| `is_cached(target)`      | Detect a wrapped transformer | Returns `True` when Cache-DiT currently wraps `target`    |

**Key APIs from Cache-DiT:**

[Cache-DiT API Reference](https://cache-dit.readthedocs.io/en/latest/user_guide/CACHE_API/)

| API | Description |
| ----- | ------------- |
| `BlockAdapter` | Core abstraction for applying cache-dit to transformers. Specifies transformer module(s), block list(s), and forward signature pattern(s). |
| `ForwardPattern` | Defines block forward signature patterns; re-exported through the Omni package API. Qwen-Image-2.1 uses `Pattern_3`. |
| `ParamsModifier` | Per-transformer or per-block-list cache configuration customization |
| `DBCacheConfig` | Configuration for DBCache parameters (warmup steps, cached steps, thresholds) |
| `refresh_context()` | Update cache context; called at every generation boundary. |

---

## Standard Models: Automatic Support

Most DiT models follow this pattern:

- Single transformer with one `ModuleList` of blocks
- Standard forward signature
- Compatible with cache-dit's automatic detection

**Examples:** Qwen-Image, Z-Image

For standard single-transformer models, **no code changes are needed**. The `CacheDiTBackend` automatically uses `enable_cache_for_dit()`:

```python
from vllm_omni import Omni

# Works automatically for standard models
omni = Omni(
    model="Qwen/Qwen-Image",  # Standard single-transformer model
    cache_backend="cache_dit",
    cache_config={
        "Fn_compute_blocks": 1,
        "Bn_compute_blocks": 0,
        "max_warmup_steps": 4,
    }
)
```

**What happens automatically:**

```python
def enable_cache_for_dit(pipeline: Any, cache_config: Any) -> Callable[[int], None]:
    """Default enabler for standard single-transformer DiT models."""

    # Build cache configuration
    db_cache_config = DBCacheConfig(
        num_inference_steps=None,  # Will be set during first inference
        Fn_compute_blocks=cache_config.Fn_compute_blocks,
        Bn_compute_blocks=cache_config.Bn_compute_blocks,
        max_warmup_steps=cache_config.max_warmup_steps,
        max_cached_steps=cache_config.max_cached_steps,
        max_continuous_cached_steps=cache_config.max_continuous_cached_steps,
        residual_diff_threshold=cache_config.residual_diff_threshold,
    )

    # Enable cache-dit on transformer
    cache_dit.enable_cache(
        pipeline.transformer,
        cache_config=db_cache_config,
    )

    # Return refresh function for dynamic num_inference_steps updates
    def refresh_cache_context(pipeline: Any, num_inference_steps: int, verbose: bool = True):
        cache_dit.refresh_context(pipeline.transformer, num_inference_steps=num_inference_steps, verbose=verbose)

    return refresh_cache_context
```

---

## Custom Architectures: Writing Custom Implementation

Some models require custom handling:

- **Single or dual-transformer:** Models that may use one or two transformers (e.g., Wan2.2)
- **Multi-block-list:** Models with multiple block lists in one transformer (e.g., LongCatImage with `transformer_blocks` + `single_transformer_blocks`)
- **Special forward patterns:** Models with non-standard block execution patterns

### Example 1: Single or Dual-Transformer Model (Wan2.2)

Wan2.2 can use either a single transformer or two transformers (one for high-noise steps and one for low-noise steps). The implementation automatically detects the mode based on the presence of `transformer_2`.

**Key difference:** Use `BlockAdapter` to wrap multiple transformers with separate configurations.

```python
# Standard: cache_dit.enable_cache(pipeline.transformer, ...)
# Custom: Use BlockAdapter to handle multiple transformers
cache_dit.enable_cache(
    BlockAdapter(
        transformer=[pipeline.transformer, pipeline.transformer_2],  # Multiple transformers
        blocks=[pipeline.transformer.blocks, pipeline.transformer_2.blocks],
        forward_pattern=[ForwardPattern.Pattern_2, ForwardPattern.Pattern_2],
        params_modifiers=[
            ParamsModifier(...),  # Config for high-noise transformer
            ParamsModifier(...),  # Config for low-noise transformer (different params)
        ],
    ),
    cache_config=db_cache_config,
)
```

**Key difference:** `refresh_context` must be called on each transformer separately.

```python
# Standard: cache_dit.refresh_context(pipeline.transformer, num_inference_steps=N)
# Custom: Refresh each transformer with its own step count
def refresh_cache_context(pipeline, num_inference_steps, verbose=True):
    high_steps, low_steps = _split_inference_steps(num_inference_steps)
    cache_dit.refresh_context(pipeline.transformer, num_inference_steps=high_steps, ...)
    cache_dit.refresh_context(pipeline.transformer_2, num_inference_steps=low_steps, ...)
```

### Example 2: Multi-Block-List Model (LongCatImage)

LongCatImage has a single transformer with two block lists: `transformer_blocks` and `single_transformer_blocks`.

**Key difference:** Use `BlockAdapter` to specify multiple block lists within one transformer.

```python
# Standard: cache_dit.enable_cache(pipeline.transformer, ...)
#   - Automatically detects single block list
# Custom: Use BlockAdapter to specify multiple block lists
cache_dit.enable_cache(
    BlockAdapter(
        transformer=pipeline.transformer,  # Single transformer
        blocks=[
            pipeline.transformer.transformer_blocks,        # Block list 1
            pipeline.transformer.single_transformer_blocks, # Block list 2
        ],
        forward_pattern=[ForwardPattern.Pattern_1, ForwardPattern.Pattern_1],
        params_modifiers=[modifier],
    ),
    cache_config=db_cache_config,
)
```

> **Note:** For single transformer with multiple block lists, `refresh_context` works the same as standard models.

### Example 3: Sequential-CFG Diffusion Pipeline (MammothModa2)

MammothModa2's DiT stage runs on the diffusion runner, which enables the
configured backend at startup and transfers ownership to the pipeline through
the request-scoped protocol (`adopt_cache_dit_backend` / `is_cache_dit_enabled`);
`forward()` then reconciles per-request state through
`RequestScopedCacheDiTRuntime` (MiniMax H3 precedent).

**Key difference:** The enabler caches only the repeated main-layer stack and
marks the pipeline as requiring paired CFG forwards, because cache-dit's
separate-CFG accounting distinguishes cond/uncond passes purely by forward
parity:

```python
pipeline._cache_dit_requires_paired_cfg = True
block_adapter = BlockAdapter(
    transformer=pipeline.gen_transformer,
    blocks=[pipeline.gen_transformer.layers],  # Refiners stay outside
    forward_pattern=[ForwardPattern.Pattern_3],
    has_separate_cfg=True,
    check_forward_pattern=True,
)
```

Per request, the pipeline calls `runtime.prepare(spec)` for CFG requests
(refreshing the step context) and `runtime.prepare(None)` for `guidance=1.0`
requests (disabling hooks — their single forward per step cannot be expressed
by the parity accounting).

### Example 4: Per-Request CFG on a Standard Model (Stable Diffusion 3.5)

Stable Diffusion 3.5 uses the default enabler, but how many transformer
forwards a denoise step runs depends on the request: two with sequential CFG
(`guidance_scale > 1`), one without CFG, and one per rank with CFG parallel. A
static `has_separate_cfg` is wrong for some of these requests, and disabling
the hooks for no-CFG requests would give up their speed-up.

**Key difference:** the hooks stay installed and the pipeline sets the flag
for every request, after the runner's step refresh and before the denoise loop:

```python
do_cfg = self.guidance_scale > 1
set_separate_cfg(self.transformer, do_cfg)
```

`set_separate_cfg` turns `enable_separate_cfg` on only for sequential CFG,
since under CFG parallel each rank runs one forward per step. It only changes
that field in the installed cache context. The value stays until the next call,
so it has to be called for every request, not only for CFG ones.

### Registering Custom Implementations

After writing your custom enabler, register it in
`CUSTOM_DIT_ENABLERS` via `register_custom_dit_enablers()` in
`vllm_omni/diffusion/cache/cachedit/model_specific.py`:

```python
CUSTOM_DIT_ENABLERS.update(
    {
        "Wan22Pipeline": enable_cache_for_wan22,
        "Cosmos3OmniDiffusersPipeline": enable_cache_for_cosmos3,
        "Krea2Pipeline": enable_cache_for_krea2,
        "Magi2Pipeline": enable_cache_for_magi2,
        "Magi2VideoPipeline": enable_cache_for_magi2,
        "MammothModa2DiTPipeline": enable_cache_for_mammothmoda2,
        "YourCustomPipeline": enable_cache_for_your_model,  # Add here
    }
)
```

---

## Testing

After adding cache-dit support, test with:

```python
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

# Test your custom model
omni = Omni(
    model="your-model-name",
    cache_backend="cache_dit",
    cache_config={
        "Fn_compute_blocks": 1,
        "Bn_compute_blocks": 0,
        "max_warmup_steps": 4,
        "residual_diff_threshold": 0.24,
    }
)

images = omni.generate(
    "a beautiful landscape",
    OmniDiffusionSamplingParams(num_inference_steps=50),
)
```

**Verify:**

1. Cache is applied (check logs for "Cache-dit enabled successfully on xxx")
2. Performance improvement (should be around 1.5x-2x faster)
3. Image quality (compare with `cache_backend=None`)

---

## Troubleshooting

### Issue: Cache not applied

**Symptoms:** No speedup observed, no cache-related log messages.

**Causes & Solutions:**

- **Enabler not registered:**

**Problem:** Pipeline name not in `CUSTOM_DIT_ENABLERS` registry.

**Solution:** Verify `pipeline.__class__.__name__` matches the registry key and add your enabler to `CUSTOM_DIT_ENABLERS`.

### Issue: Quality degradation

**Symptoms:** Generated images have artifacts or lower quality compared to non-cached inference.

**Causes & Solutions:**

- **Cache parameters too aggressive:**

**Solution:**

```python
cache_config={
    "residual_diff_threshold": 0.12,  # Lower from 0.24 (try 0.12-0.18)
    "max_warmup_steps": 6,            # Increase from 4 (try 6-8)
    "max_continuous_cached_steps": 2, # Reduce if higher
}
```

Check the [user guide for cache_dit](../../user_guide/diffusion/cache_acceleration/cache_dit.md) for more adjustable parameters.

---

## Reference Implementations

Complete examples in the codebase:

| Model | Path | Pattern | Notes |
| ------- | ------ | --------- | ------- |
| **MAGI-2** | `cachedit.model_specific::enable_cache_for_magi2` | Nested Pattern 3 stack | Cache only `transformer.block.layers`. Refresh at admission and clear residuals on cancellation. Step mode requires one active request. |
| **Standard DiT** | `cachedit.backend::enable_cache_for_dit` | Default enabler | Single transformer, automatic |
| **Wan2.2** | `cachedit.model_specific::enable_cache_for_wan22` | Single or dual-transformer | Auto-detects mode based on transformer_2 presence |
| **LongCat** | `cachedit.config::CacheDiTAdapterConfig` | Declarative block adapter | Two block lists in one transformer |
| **BAGEL** | `cachedit.model_specific::BagelCachedAdapter` | Custom cached adapter | Complex architecture |
| **MammothModa2** | `cachedit.model_specific::enable_cache_for_mammothmoda2` | Sub-stack + paired CFG | Generation-runner pipeline; lifecycle owned by `pipeline_mammothmoda2_dit.py` |
| **Stable Diffusion 3.5** | `cachedit.backend::set_separate_cfg` | Per-request CFG flag | Default enabler; `pipeline_sd3.py` sets the flag for every request |

For MAGI-2 Base text-to-video, `magi2_cache_mode="recompute"` requires an explicit
static [step mask](../../user_guide/diffusion/cache_acceleration/cache_dit.md#3-scm-step-computation-masking)
and nonempty front, middle and back blocks. Before a run of cache hits,
each Ulysses rank saves its video KV heads after RoPE and head exchange.
On a hit, the last rank broadcasts the audio and text rows from the front
blocks. All ranks run the middle blocks on these rows against the saved
video KV. The last rank replaces the predicted audio and text rows before
the back blocks. The packed request metadata owns the KV buffers and
releases them after each run of hits or when the request is discarded.

With 40 layers, two front and two back blocks, a static mask of
`1111111101001001` uses all layers on 11 steps. Steps 8, 10, 11, 13 and
14 (counting from zero) reuse video from steps 7, 9, 9, 12 and 12.
The middle 36 blocks use second-order TaylorSeer for video. The first
and last two blocks always update all modalities.

Before the first capture, all ranks check whether video KV fits on their
devices. If any rank lacks space, every rank switches to the split policy
for the request. This predicts audio with first-order TaylorSeer and reuses
the last text residual. The default keeps KV transfers off the host.
Set `magi2_kv_offload="fallback"` to allow per-layer CPU staging instead.
For controlled comparisons, `magi2_cache_mode="split"` forces the split
policy and `"unified"` uses the regular Cache-DiT predictor for all rows.

---

## Summary

Adding cache-dit support:

1. ✅ **Check model type** - Standard models work automatically, custom architectures need enablers
2. ✅ **Write enabler** (if needed) - Use `BlockAdapter` for complex architectures
3. ✅ **Register enabler** (if needed) - Add to `CUSTOM_DIT_ENABLERS` dictionary
4. ✅ **Return refresh function** (if needed) - Handle `num_inference_steps` changes
5. ✅ **Test** - Verify with `cache_backend="cache_dit"`

For most models, the default enabler is sufficient. Only write custom enablers for complex architectures!
