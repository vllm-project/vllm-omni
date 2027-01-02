# RainFusion Attention

`RAINFUSION_ATTN` runs MindIE-SD RainFusion block-sparse video
attention on Ascend NPU. It pools 128-token key blocks, ranks them per query
block, and attends to the highest-scoring blocks after arranging video tokens
in `(t, h, w)` order.

Only the video segment is sparse. Prefix rows such as text, visual conditions,
and audio, plus first-frame blocks, remain dense. In the generic backend, calls including
warmup steps, skipped layers, missing video geometry, and video segments below
32 blocks delegate to `FLASH_ATTN`, so compatible models can select RainFusion
globally.

## Configuration

| Key | Valid values | Meaning |
| --- | --- | --- |
| `sparsity` | finite, `[0, 1]` | Nominal dropped-key-block fraction for video; default `0.8` |
| `image_sparsity` | finite, `[0, 1]` | Reference-image block sparsity for MiniMax-H3 and MAGI-2. Default `0` keeps image blocks dense. See [packet KV](../parallelism/mindiesd.md#minimax-h3-reference-images-and-packet-kv). |
| `dense_steps` | list of non-negative integers or a selector such as `"0-1,7,14-15"` | Zero-based dense steps. A nonempty selection overrides both counts. Ranges include both ends. |
| `start_step` | integer, `>= 0` | Number of early denoise steps kept dense |
| `end_step` | integer, `>= 0` | Number of final denoise steps kept dense (tail fallback) |
| `precision` | `"bf16"`, `"fp16"`, `"fp8"`, `"mix"`, `"mxfp8"` | Kernel precision mode; default `"bf16"`. The distributed executor supports only the combinations below |
| `sparse_type` | `"rf_v2"`, `"rf_v3"` | BF16 sparse algorithm; default `"rf_v2"`; quantized modes use `"rf_v3"` |
| `bsa_backend` | `"cann"`, `"eagle"`, optional | Sparse provider; the distributed executor resolves and validates it from algorithm and precision |
| `parallel` | typed object, optional | MiniMax-H3 full MindIE-SD distributed executor controls |
| `skip_layers` | selector such as `"0-3,38"` | DiT blocks kept dense |

```bash
vllm-omni serve MiniMaxAI/MiniMax-H3 \
  --diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN",\
    "block_sparse":{"sparsity":0.8,"start_step":0}}}'
```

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

RainFusion requires Ascend NPU and `mindiesd`. Selecting it on another
platform raises. It is incompatible with ring sequence parallelism because
the kernel needs the complete key sequence for ranking; use Ulysses sequence
parallelism with `ring_degree=1`.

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

## MAGI-2

MAGI-2 keeps its custom attention kernel and Ulysses communication.
It shares `rainfusion_attention` in `rainfusion_attn.py` with MiniMax-H3 and
Wan. The shared call accepts valid BSND rows and reads the local head counts
after communication. Only the MAGI-2 adapter requests grouped attention with LSE. The generic
backend still requires equal Q/K/V shapes, restores padding and returns one
tensor. Its dense fallback remains unchanged.

Select `RAINFUSION_ATTN` with `block_sparse.precision` set to `bf16` on
A2/A3 or `mix` on Ascend 950. BF16 defaults to RF-v2 and accepts explicit
`sparse_type="rf_v3"`. Mixed precision requires RF-v3. Leave `bsa_backend`
unset. MindIE-SD selects the kernel. Install a build with [GQA and
LSE](https://gitcode.com/Ascend/MindIE-SD/pull/1299) in `sparse_attention`.
External sinks with `mix` require [mode 6](https://gitcode.com/Ascend/MindIE-SD/pull/1295)
on both full and sparse steps. Set `sparsity` in [0, 1).
Zero selects all blocks in
original token order. The model applies each head's attention sink once
using the LSE of the same visible keys. This path has no Flash fallback.
Reference images and clips stay dense by default. With positive
`sparsity`, setting `image_sparsity` above zero enables separate reference
grids. Images use that rate and clips use the video rate. Audio and text
remain protected.

### Full blocks on selected steps

For `Magi2VideoPipeline` on Ascend 950, add this option to the serve command.

```bash
--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"mix","sparsity":0.8,"dense_steps":[0,1,14,15]}}}'
```

With 16 steps, `"dense_steps":[0,1,14,15]` and `"start_step":2,"end_step":2`
both select the first two and last two steps. With 8 steps, the list selects
only 0 and 1, while the counts select 0, 1, 6 and 7. A nonempty list or
selector overrides both counts even if every index falls outside the request.
Omit `dense_steps` or leave it empty to use the counts.

On each selected step MAGI-2 keeps the same RainFusion precision, grouped
heads and sink correction. It uses all target and reference blocks in original
token order. These settings apply in both request and step execution.
The separate `diffusion_attention_schedule` profile API remains unsupported
for MAGI-2. See the [Ascend recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-NPU.md#optional-rainfusion-attention).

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
