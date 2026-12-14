# AITER MHA v4

`AITER_MHA_V4` runs AITER MHA v4 attention kernels, in BF16 or low precision, on
supported AMD Instinct GPUs. See the
[AITER MHA v4 documentation](https://github.com/ROCm/aiter/blob/main/aiter/ops/mha_v4.md)
for details about the upstream kernels and quantization recipes.

For common selection and per-role configuration, see the
[attention backend overview](../attention_backends.md).

## Requirements

Selecting `AITER_MHA_V4` requires:

- a ROCm environment;
- a gfx942 or gfx950 GPU;
- `head_dim=128`;
- a `bfloat16` model dtype; and
- an AITER build that includes
  [ROCm/aiter#5335](https://github.com/ROCm/aiter/pull/5335) or newer, which
  provides the `aiter.ops.mha_v4` scale-mode API and the FP6/FP4 recipes.

Key-padding masks run in MHA v4 only with an AITER build whose `mha_v4` takes
per-batch key lengths (`seqlens_k`), and `kv_splits` has an effect only with one
whose `mha_v4` takes `kv_splits`.

An incompatible explicit selection raises an error instead of silently
falling back to another backend.

## Supported formats

| Architecture | Formats |
| --- | --- |
| gfx942 | `fp8`, `i8fp8` |
| gfx950 | `bf16`, `fp8`, `i8fp8`, `mxfp8`, `mxfp4`, `mxfp6`, `f6f4`, `f8f6` |

The default format is `bf16`, which keeps the operands unquantized. gfx942 has
no `bf16` recipe, so select `fp8` or `i8fp8` there.

## Configuration

Omitting `aiter_mha_v4` selects the default BF16 recipe:

```bash
vllm-omni serve <model> \
  --diffusion-attention-backend AITER_MHA_V4
```

Choose a format with structured attention configuration:

```bash
vllm-omni serve Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --omni \
  --diffusion-attention-config \
  '{"default":{"backend":"AITER_MHA_V4","aiter_mha_v4":{"format":"mxfp4"}}}'
```

`"kv_splits": "auto"` lets AITER split the keys of each call into ranges when
that fills the GPU better, for example when the batch and head count are small.
AITER keeps one range for the calls that it cannot split. Omitting `kv_splits`
keeps the AITER default of one range. Calls with key-padding masks do not split
the keys.

```bash
vllm-omni serve <model> \
  --omni \
  --diffusion-attention-config \
  '{"default":{"backend":"AITER_MHA_V4","aiter_mha_v4":{"format":"bf16","kv_splits":"auto"}}}'
```

The same configuration is available through the Python API:

```python
from vllm_omni.diffusion.data import (
    AiterMhaV4Spec,
    AttentionConfig,
    AttentionSpec,
    OmniDiffusionConfig,
)

config = OmniDiffusionConfig(
    diffusion_attention_config=AttentionConfig(
        default=AttentionSpec(
            backend="AITER_MHA_V4",
            aiter_mha_v4=AiterMhaV4Spec(format="mxfp4"),
        ),
    ),
    ...,
)
```

## Attention paths

The backend supports head dimension 128 and GQA ratios 1, 2, 4, 8, and 16.
Each attention call runs on one of these paths:

| Call | Path |
| --- | --- |
| Non-causal, no mask | MHA v4 in the selected format |
| Key-padding mask (`[B, S_k]` of any dtype, or boolean `[B, 1, 1, S_k]`) on gfx950 | MHA v4 in the selected format; the valid keys move to the front and the kernel reads per-batch key lengths |
| Key-padding mask on gfx942, or with an AITER build without `seqlens_k` | PyTorch SDPA in BF16 |
| Any other mask | PyTorch SDPA in BF16 |
| Causal | AITER flash attention in BF16 (PyTorch SDPA when AITER flash attention is not available) |

Calls with full-attention spans are split into causal and non-causal parts
that take the paths above. As in `TORCH_SDPA`, a `[B, S_k]` mask marks the
valid keys with nonzero values. The first call on each BF16 path logs a warning.
Masks on causal layers are not supported and raise an error.

Ulysses sequence parallelism is supported because its Q/K/V exchange completes
before the selected local attention backend runs. Ring attention has no
`AITER_MHA_V4` path: selecting the backend explicitly with Ring attention
raises an error.

## Quality considerations

Low-precision formats trade numerical accuracy for attention throughput.
Compare output against `TORCH_SDPA` with the same prompt, seed, and sampling
settings before deploying a quantized format. Performance and quality depend
on the model, sequence length, GPU architecture, and selected recipe.
