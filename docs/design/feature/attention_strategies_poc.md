# Cosmos3 Nano mixed attention

The mixed60 recipe switches generation attention from dense to block-sparse as denoising
progresses. Both layouts share the model weights and select the `FLASH_ATTN` provider.
Cosmos3 selects the layout before entering compiled execution. Repeated guidance evaluations
at the same denoising step use the same layout. Configure the schedule inside
`diffusion_attention_config`. Setting a separate `diffusion_attention_schedule` alongside
a strategy raises a configuration error.

## Usage

From the repository root, load the recipe and pass it to the diffusion engine as
`diffusion_attention_config`:

```python
import json
from pathlib import Path

recipe = Path("recipes/attention/cosmos3-nano-mixed60.json")
diffusion_attention_config = json.loads(recipe.read_text())
```

The serving CLI accepts the same recipe as JSON:

```bash
vllm serve nvidia/Cosmos3-Nano --omni \
  --diffusion-attention-config "$(cat recipes/attention/cosmos3-nano-mixed60.json)"
```

Cosmos3 transfer uses `additional_schedules.transfer` when present, including for small requests.
The bundled recipe keeps transfer dense at every step. A transfer schedule shares the default
schedule's layouts and supports the same `step_index` and `step_fraction` coordinates.
Omitting it lets transfer follow the default schedule and small-request rule.
The pipeline rejects unsupported mode names at startup.

The recipe targets Hopper (SM90) and datacenter Blackwell (SM100 and SM103).
Requests below 20,000 generation tokens use dense FlashAttention for every step.
Cosmos3 counts video latent patches before sequence sharding. At 20,000 tokens or more,
the following schedule applies. Steps and layer indices are zero-based.

| Denoising steps | Generation attention |
| --- | --- |
| 0–9 | All 36 layers use dense FlashAttention. |
| 10 onward | Layers 1, 2, 22, 31, 32, and 33 stay dense. The other 30 use FA4 with 256×128 blocks and 60% target sparsity. |

Understanding and multi-control attention stay dense throughout.

Dense FlashInfer presets can pin a kernel while retaining the input precision.
For example, two layouts can select different presets for the same attention operation:

```json
{
  "presets": {
    "fa2": {"backend": "FLASHINFER_ATTN", "quant": {"flashinfer_backend": "fa2"}},
    "fa3": {"backend": "FLASHINFER_ATTN", "quant": {"flashinfer_backend": "fa3"}}
  },
  "layouts": {"first": {"default": "fa2"}, "later": {"default": "fa3"}},
  "schedule": {
    "coordinate": "step_index",
    "phases": [{"until": 10, "layout": "first"}, {"until": null, "layout": "later"}]
  }
}
```

A FlashInfer preset uses the same kernel options as a default `FLASHINFER_ATTN` spec.
An explicit `quant.flashinfer_backend` selects the FlashInfer implementation.
Omit it or use `auto` for device-specific selection. Dense presets can also set `dtype_qk`
and `dtype_vo`. For BF16 Q/K and FP8 V on datacenter Blackwell, use
`{"backend": "FLASHINFER_ATTN", "quant": {"flashinfer_backend": "cute-dsl", "dtype_qk": "bfloat16", "dtype_vo": "fp8_e4m3"}}`.
FlashInfer kernel, device, and mask restrictions still apply. TRTLLM strategy presets support plain dense attention.

## Execution options

- **Single GPU.** Use eager, regional, or full compilation. Regional compilation captures
  repeated decoder blocks. Full compilation creates a transformer callable for each layout.
- **Multiple GPUs.** Strict Ulysses supports eager or regional execution and requires the
  query and KV head counts to be divisible by the Ulysses degree. CFG parallelism can run
  one complete guidance branch per group. Cosmos3 supports eager execution and regional or full compilation with
  Ring per CFG branch (`ring_degree > 1`, `ulysses_degree=1`). Sharded attention operations can
  switch between plain `TORCH_SDPA` and `FLASH_ATTN` presets. The generation sequence
  length must be divisible by the Ring degree. Pure tensor parallelism supports the same execution modes
  and requires query and KV head counts divisible by the TP size.
- **CPU offload and caching.** Model-level offload, layerwise offload, and SeaCache support
  eager or regional execution. SeaCache hits can reuse residuals across a layout transition.

## Verify the recipe

On one supported GPU with the project's FA4 dependency installed, run the recipe test.
It checks the layer assignments across step 10 and compares sparse output with an FP32
masked-attention reference.

```bash
python -m pytest -q tests/diffusion/models/cosmos3/test_cosmos3_attention_strategy.py::test_nano_mixed60_recipe
```
