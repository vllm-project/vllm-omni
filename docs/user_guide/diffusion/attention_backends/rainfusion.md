# RainFusion Attention

`RAINFUSION_ATTN` runs MindIE-SD RainFusion (`rf_v2`) block-sparse video
attention on Ascend NPU. It pools 128-token key blocks, ranks them per query
block, and attends to the highest-scoring blocks after arranging video tokens
in `(t, h, w)` order.

Only the video segment is sparse. Prefix rows such as text, visual conditions,
and audio, plus first-frame blocks, remain dense. RainFusion uses dense
attention during warmup, on excluded layers, when video geometry is missing,
and for video segments below 32 blocks. By default `FLASH_ATTN` uses the
input dtype for dense calls (typically BF16 on MiniMax-H3).

## Configuration

| Key | Valid values | Meaning |
| --- | --- | --- |
| `sparsity` | finite, `[0, 1]` | Nominal dropped-key-block fraction; default `0.8`; `0` disables sparsity |
| `start_step` | integer, `>= 0` | Number of early denoise steps kept dense |
| `end_step` | integer, `>= 0` | Number of final denoise steps kept dense (tail fallback) |
| `precision` | `"bf16"`, `"fp16"`, `"fp8"`, `"mix"`, `"mxfp8"` | Kernel precision mode; default `"bf16"`. The distributed executor supports only the combinations below |
| `sparse_type` | `"rf_v2"`, `"rf_v3"` | BF16 sparse algorithm; default `"rf_v2"`; quantized modes use `"rf_v3"` |
| `bsa_backend` | `"cann"`, `"eagle"`, optional | Sparse provider; the distributed executor resolves and validates it from algorithm and precision |
| `parallel` | typed object, optional | MiniMax-H3 full MindIE-SD distributed executor controls |
| `skip_layers` | selector such as `"0-3,38"` | DiT blocks kept dense |
| `fallback_quant` | object | MindIE-SD quantization for dense fallback calls |

```bash
vllm-omni serve MiniMaxAI/MiniMax-H3 \
  --diffusion-attention-config '{
    "default": {"backend": "RAINFUSION_ATTN", "block_sparse": {
      "sparsity": 0.8, "start_step": 10, "end_step": 5, "precision": "mix",
      "fallback_quant": {"precision": "fp8", "fp8_fa_mode": "C8V16_TILING512"}
    }}
  }'
```

On Ascend 950PR/950DT, set `fallback_quant.precision` to `"fp8"`, `"mxfp8"`,
or `"mxfp4"` to use the [MindIE-SD quantized FlashAttention path](../../quantization/quantized_kvcache.md)
for dense calls. Sparse calls keep `block_sparse.precision`. FP8 requires a
batch size of one and accepts `fp8_fa_mode` (`C8V16_TILING512` requires head
dimension 128). MXFP4 accepts `mxfp4_scale_alg` and `mxfp4_dst_type_max`.
When a stage-level `diffusion_kv_cache_dtype` selects quantization, omit
`fallback_quant.precision` and supply only the desired execution options.
The stage's quantization skip steps and layers select floating-point execution.

Quantized dense calls require noncausal, unmasked 4D Q/K/V with a
power-of-two head dimension. Packed padding is supported for a single BSND row.
Scheduler-managed paged KV layers reject a fallback precision. Step-dependent
fallback quantization disables denoise graph replay.

```python
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, BlockSparseSpec

config = AttentionConfig(
    default=AttentionSpec(
        backend="RAINFUSION_ATTN",
        block_sparse=BlockSparseSpec(
            sparsity=0.8,
            start_step=0,
            skip_layers="0-1",
        ),
    ),
)
```

Tune `start_step`, then `sparsity`, then `skip_layers`. Increasing the dense
early-step window is usually the cheapest way to recover global structure;
use layer exclusions only after a same-seed dense comparison identifies
sensitive blocks.

## Requirements and compatibility

RainFusion requires Ascend NPU and `mindiesd`. Layers that run Ring attention
bypass the configured backend. Use Ulysses with `ring_degree=1` for those
layers. Local layers such as MiniMax-H3's `minimax_h3.token_refiner` can use
quantized dense fallback even when the main DiT uses Ring.

The `precision` knob requires a MindIE-SD release whose `sparse_attention`
accepts `precision=`; older releases accept it through `**kwargs` but
silently ignore it and run the BF16 path. `RAINFUSION_ATTN` raises at runtime
when a non-`bf16` precision is requested without that support, so pin a
compatible MindIE-SD release when using `precision="mix"` or `"fp8"`.

## Geometry handling

RainFusion handles arbitrary video grids by rearranging video spatially and,
when necessary, promoting a real-video suffix to the always-kept prefix. It
does not pad because `rf_v2` does not consume a padding attention mask.

For MiniMax-H3 at 1344x768, grid `(62, 24, 42)` produces 62,496 video rows.
The implementation promotes 2,976 rows and leaves 59,520 sparse rows
(`465 x 128`) so the mask and kernel tiling remain aligned.

Spatial grids aligned to 8x8 are still preferable. A latent height or width
not divisible by 8 creates an always-kept suffix and reduces realized
sparsity. At the image level, that means width and height divisible by 256.
Protected video tails require a compatible MindIE-SD release.

For common configuration and selector behavior, see the
[attention backend overview](../attention_backends.md) and the
[backend selection design](../../../design/feature/attention_backend_selection.md).
For MiniMax-H3, `block_sparse.parallel` selects the [MindIE-SD executor](../parallelism/mindiesd.md).

## Wan2.2 T2V quantization on Ascend

`RAINFUSION_ATTN` accepts `diffusion_kv_cache_dtype: fp8` or `mxfp4` for
Wan2.2 T2V A14B.
MindIE-SD must expose `sparse_attention` with `rf_v3` and an explicit `precision`
argument. Omni passes the selected precision directly to this API; the installed
native operators must support that precision. Unsupported inputs or an
incompatible Python API raise an actionable error; Omni does not change BSA
precision automatically. Update `diffusion_kv_cache_dtype` to a precision
supported by the installed MindIE-SD, or unset it. Native execution errors also
propagate without retry.
BSA FP8 and MXFP4 retain MindIE-SD's default rotation policy.

`diffusion_kv_cache_skip_layers`/`diffusion_kv_cache_skip_steps` explicitly
select floating-point BSA and keep attention sparse. The existing `block_sparse`
warmup/layer exclusions and short-sequence threshold instead select Dense
attention, using the configured Dense precision. Leave `block_sparse.precision`
at its default when using `diffusion_kv_cache_dtype` as the shared Dense/BSA
precision setting.

Configure BSA quantization in the model's existing deployment YAML with
`backend: RAINFUSION_ATTN` and stage-level `diffusion_kv_cache_dtype: fp8` or
`mxfp4`. The precision and skip selectors are siblings of
`diffusion_attention_config`; they are not per-role `quant` fields.
For 40 denoising steps, `diffusion_kv_cache_skip_steps: "0,1,38,39"` and
`diffusion_kv_cache_skip_layers: "0,39"` are recommended starting points. These
fixed step indices do not automatically follow a changed step count. Selected
forwards remain floating-point BSA; unsupported BSA precision is an error rather
than an automatic fallback. See
[quantized attention](../../quantization/quantized_kvcache.md#wan22-t2v-quantized-attention-on-ascend)
for the shared configuration structure and index semantics.
