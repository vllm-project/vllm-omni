# Layerwise Offloading

Layerwise, or blockwise, offloading keeps one transformer block on the
accelerator and prefetches the next block while the current block computes.
It is best suited to compute-heavy video DiTs whose block execution can hide
host-to-device transfers.

## Execution flow

Each block has a pre-forward and post-forward hook. Parameters are consolidated
in pinned host tensors and rematerialized for execution on a dedicated copy
stream.

| Block | Pre-forward hook | Forward | Post-forward hook |
| --- | --- | --- | --- |
| block 0 | Prefetch block 1 | Compute block 0 | Free block 0 |
| block 1 | Prefetch block 2 | Compute block 1 | Free block 1 |
| ... | ... | ... | ... |
| last block | Prefetch block 0 | Compute last block | Free last block |

Selected, plan-declared text-encoder blocks can use the same rank-local
streaming mechanism. Image encoders, VAEs, and non-block DiT modules remain
device resident.

## Usage

```python
from vllm_omni import Omni

omni = Omni(
    model="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    diffusion_offload_config={
        "mode": "layer",
        "components": ["dit"],
    },
)
```

```bash
vllm serve Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --omni \
  --diffusion-offload-config '{"mode":"layer","components":["dit"]}'
```

## Component selection

Add `dit`, `text_encoder`, or both to the `components` list. Omitting
`layer_options` uses safe rank-local defaults:

- `["dit"]` streams only DiT blocks.
- `["text_encoder"]` streams only declared text-encoder blocks.
- Listing both streams both components.

```bash
# DiT-only layer offload
vllm serve /path/to/model --omni \
  --diffusion-offload-config \
  '{"mode":"layer","components":["dit"]}'

# Stream a model-declared text encoder while keeping the DiT resident
vllm serve /path/to/model --omni \
  --diffusion-offload-config \
  '{"mode":"layer","components":["text_encoder"]}'
```

Encoder categories are resolved from `OffloadPlan.encoder_component_types`
first. A name-based fallback is retained for pipelines that predate
`OffloadPlan`.

## Limit pinned weights per component

If pinned memory is scarce, set `layer_options.<component>.pin_memory_budget_bytes`
to a non-negative integer. For example, reserve up to 8 GiB per worker for
DiT blocks and keep text encoder blocks pageable.

```json
{
  "mode": "layer",
  "components": ["dit", "text_encoder"],
  "pin_memory": true,
  "layer_options": {
    "dit": {"pin_memory_budget_bytes": 8589934592},
    "text_encoder": {"pin_memory_budget_bytes": 0}
  }
}
```

The budget covers the layerwise hooks' CPU block weight buffers for all stacks of
that component on one rank. Large buffers can use several power-of-two
allocations to reduce allocator rounding. The budget includes padding.
Groups that do not fit stay pageable and may transfer more slowly.
Zero keeps those block buffers pageable. Omit the field to preserve the
existing single-buffer policy for that component.
The budget limits the capacity requested by the hooks. The host allocator
may round small allocations up further. A loaded component must have
streamable blocks to use a budget.

MiniMax-H3-Image streams the encoder's vision blocks and language layers.
Its separate stager handles non-block weights such as embeddings outside
the block budget. When created, the stager takes its pinning setting from
the first block hook. A zero budget disables new pinning there. A positive
budget can allow pinning even if no block fits. The stager can reuse
already pinned storage.

A loaded encoder that only stages weights and has no streamable blocks
rejects a block budget, including zero. Omit the option for that encoder.

Only ordinary layerwise offload supports this option. Positive budgets
require pinning to be enabled. AllGather and resident layers use a different
backend. Allow extra memory for other ranks, loading, temporary buffers,
allocator caches and the rest of the process.

## Model integration

Transformer classes declare containers of executable blocks:

```python
class WanTransformer3DModel(nn.Module):
    _layerwise_offload_blocks_attrs = ["blocks"]


class Flux2Transformer2DModel(nn.Module):
    _layerwise_offload_blocks_attrs = [
        "transformer_blocks",
        "single_transformer_blocks",
    ]
```

Auxiliary components use declarative pipeline metadata:

```python
from vllm_omni.diffusion.offloader import OffloadPlan


class MyPipeline(nn.Module):
    _encoder_modules = ["prompt_model"]
    _offload_plan = OffloadPlan(
        encoder_component_types={"prompt_model": "text_encoder"},
        encoder_block_attrs={"prompt_model": ("encoder.layers",)},
    )
```

See the [layerwise design](../../../design/feature/offloader/layerwise_offload.md)
for the discovery and hook invariants. Both ordinary and distributed layerwise
offload consume the same `OffloadPlan` metadata.

## Limitations

- The default weight transfer is `rank-local`. Set a selected component's
  `weight_transfer` to `allgather` to shard its host weights across a
  compatible multi-device group; backend selection is automatic.
- Setup consolidates and pins block parameters, increasing cold-start time.
- Performance depends on block compute time and host-to-device bandwidth;
  lightweight blocks may not hide transfers.
