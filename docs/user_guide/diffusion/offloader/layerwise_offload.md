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
device resident, unless the pipeline's `OffloadPlan` lists them in
`on_demand_component_paths` and the server uses the `--enable-layerwise-offload`,
`--enable-distributed-layerwise-offload` or `--enable-submodule-offload`
compatibility flag. Such a component waits in host memory, pinned unless
`pin_cpu_memory` is off, and its pipeline loads it only while it runs.
`Cosmos3MultiviewPipeline` declares its camera VAE and its LiDAR encoder and
decoder this way: each is on the device only while a rank encodes or decodes
with it.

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

## Sharing the host copy between engines

Independent engines of the same model on one node, for example one engine per
GPU, each pin their own host copy of the streamed blocks. Point them at one
directory and they share a single copy:

```bash
mkdir /dev/shm/offload-weights
export VLLM_OMNI_LAYERWISE_SHARED_STORE=/dev/shm/offload-weights
```

The first engine to reach a block writes it into the directory; every engine
maps the file and streams from the mapping. The stored bytes are the layout
that layerwise offload would have pinned privately, so quantized checkpoints
work like any other.

- The directory must be on a memory-backed filesystem (tmpfs) that all engines
  see, with room for the streamed blocks.
- Whoever starts the engines owns the directory: create it empty for each
  deployment and remove it afterwards. Entries are keyed by block and layout,
  not by model, so do not reuse a directory for another model.
- An engine compares its own loaded weights with an entry before using it.
  `VLLM_OMNI_LAYERWISE_SHARED_STORE_VERIFY=0` skips the comparison.
- If the device runtime cannot page-lock the shared mappings, the engine keeps
  a private pinned copy and logs a warning.
- Every engine still loads the checkpoint, and streamed text-encoder blocks
  stay private to each engine.

## Limitations

- The default weight transfer is `rank-local`. Set a selected component's
  `weight_transfer` to `allgather` to shard its host weights across a
  compatible multi-device group; backend selection is automatic.
- Setup consolidates and pins block parameters, increasing cold-start time.
- Performance depends on block compute time and host-to-device bandwidth;
  lightweight blocks may not hide transfers.
