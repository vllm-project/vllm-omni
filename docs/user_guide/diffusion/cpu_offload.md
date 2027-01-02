# CPU Offloading for Diffusion Models

The default weight backend is `legacy`. The [strategy guides](#choose-a-strategy)
and [model table](#supported-models) below describe that backend. Supported pipelines
can opt into unified loading and CPU offload. Workers in the same process
must use the same backend.

## Unified weight management

Native MiniMax H3 (FL2VA) supports unified loading and CPU offload. See the
[H3 launch example](../../../recipes/MiniMaxAI/MiniMax-H3.md#two-gpus-with-unified-weight-management).

Set `--weight-backend unified` and choose a preset with `--diffusion-offload`
or supply JSON with `--diffusion-offload-policy`. Python and stage YAML use
`weight_backend`, `diffusion_offload` and `diffusion_offload_policy`.
Supply at most one preset or policy per source. A selection from a source
with higher priority replaces the entire earlier selection. Use `none` to
disable offload explicitly.

| Preset | What moves to the CPU |
| --- | --- |
| `none` | Nothing. All components stay on the device. |
| `module` | Whole DiT, text encoder and image encoder components where present |
| `layerwise` | DiT blocks, with each rank streaming its own weights |
| `distributed-layerwise` | DiT layers use AllGather among replicas of the same shard. Unique shards transfer locally. |

**All presets leave VAEs on the device.** To stream the DiT and move the
text encoder and codecs as whole modules, use the following policy.

```bash
--weight-backend unified \
--diffusion-offload-policy '{"components":{"dit":{"mode":"layer"},"text_encoder":{"mode":"module"},"vae":{"mode":"module"}}}'
```

### Custom policy reference

| JSON field | Meaning |
| --- | --- |
| `components` | Nonempty object keyed by role or exact component name |
| `mode` | `module` or `layer`. A top-level value supplies the default for each component. |
| `weight_transfer` | `rank-local` by default. Only layer mode accepts `allgather`. |
| `resident_layers` | Nonnegative integer. Keep the first N blocks of a role on the device while it runs. Positive counts require rank-local layer mode. |
| `units` | A group name or list of names declared by the model. Named groups require layer mode and zero resident layers. |

Each selected component needs a mode. Exact names override the entire role
setting. For example, `"vae":{"mode":"module"}` with `"image_vae":null`
leaves the image VAE resident. Unselected components also stay resident.
Omitting `units` or using `[]` selects the usual repeated blocks in layer
mode. The [JSON schema](diffusion-offload-policy.schema.json) describes the
format. Startup checks names and groups against the pipeline.

### Host memory controls

The server enables `--pin-cpu-memory` by default. Use `--no-pin-cpu-memory`
to skip registration and use unpinned staging. To bound registration per
worker, enable pinning and offload and set `--diffusion-host-registration-limit-gib`
to a value representing at least one byte. The default of zero leaves registration
uncapped. The limit counts merged page-aligned ranges and does not cap
total host memory. Transfers use staging when a range exceeds the budget
or registration is unavailable. Check the
[startup log](startup_and_loading.md#unified-startup) for the transfer path.

### Legacy flag translation

When you opt into `unified` without a new selection, the backend translates
existing offload flags. Remove these flags when supplying a new policy to
avoid conflicts.

| Existing option | Unified selection |
| --- | --- |
| `--enable-cpu-offload` | Same components as the `module` preset |
| `--enable-layerwise-offload` | Rank-local DiT and text encoder blocks where available |
| `--enable-distributed-layerwise-offload` | Same blocks, with AllGather for the DiT unless `--dlo-no-use-allgather` is set |
| `--diffusion-offload-config` | Component roles and settings from the legacy configuration |

When multiple enable flags are set, distributed layerwise takes precedence,
followed by layerwise, then module. Neither layerwise flag adds VAE offload.

## Legacy CPU offloading

vLLM-Omni provides three CPU-offload strategies for diffusion models. Choose
the coarsest strategy that meets your memory target: finer-grained streaming
saves more device memory but adds more transfer and setup overhead.

For the shared factory, discovery, and lifecycle contract, see the
[CPU Offloading design](../../design/feature/offloader/README.md).

## Choose a strategy

| Strategy | Device residency | Parallel scope | Guide |
| --- | --- | --- | --- |
| Model-level (sequential) | One pipeline component group at a time | Single device | [Model-Level Offloading](offloader/module_offload.md) |
| Layerwise (blockwise) | One transformer block, with next-block prefetch | Single device | [Layerwise Offloading](offloader/layerwise_offload.md) |
| Distributed layerwise | Fixed two-block device buffer; optional host-weight sharding and AllGather | Multiple GPU/NPU ranks | [Distributed Layerwise Offloading](offloader/distributed_layerwise_offload.md) |

All strategies use pinned host memory for faster transfers where applicable.
Configuration priority is:

1. Distributed layerwise offloading.
2. Layerwise offloading.
3. Model-level offloading.

Treat the flags as mutually exclusive. If more than one is enabled, the
higher-priority strategy is selected.

## Quick selection

- Use [model-level offloading](offloader/module_offload.md) when swapping whole
  encoders and DiTs is enough to fit and phase-boundary transfers are
  acceptable.
- Use [layerwise offloading](offloader/layerwise_offload.md) for compute-heavy video
  DiTs where block transfers can overlap computation.
- Use [distributed layerwise offloading](offloader/distributed_layerwise_offload.md)
  when a multi-rank deployment also needs bounded device residency and,
  optionally, sharded host weights.

## Supported models

| Architecture | Example models | DiT class | Model-level | Layerwise | Distributed layerwise | Layerwise block attributes |
| --- | --- | --- | :---: | :---: | :---: | --- |
| Flux2Pipeline | `black-forest-labs/FLUX.2-dev` | `Flux2Transformer2DModel` | yes | yes | — | `transformer_blocks`, `single_transformer_blocks` |
| LongCatImagePipeline | `meituan-longcat/LongCat-Image` | `LongCatImageTransformer2DModel` | — | yes | — | `transformer_blocks`, `single_transformer_blocks` |
| NextStep11Pipeline | `stepfun-ai/NextStep-1.1` | `NextStepModel` | — | yes | — | `layers` |
| OvisImagePipeline | `AIDC-AI/Ovis-Image-7B` | `OvisImageTransformer2DModel` | — | yes | — | `transformer` |
| QwenImagePipeline | `Qwen/Qwen-Image` | `QwenImageTransformer2DModel` | yes | yes | — | `transformer_blocks` |
| StableDiffusionXLPipeline | `stabilityai/stable-diffusion-xl-base-1.0` | `SDXLUNet2DConditionModel` | yes | yes | — | `down_blocks`, `up_blocks` |
| StableDiffusion3Pipeline | `stabilityai/stable-diffusion-3.5-medium` | `SD3Transformer2DModel` | — | yes | — | `transformer_blocks` |
| Wan22I2VPipeline | `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | `WanTransformer3DModel` | yes | yes | — | `blocks` |
| Wan22Pipeline | `Wan-AI/Wan2.2-T2V-A14B-Diffusers` | `WanTransformer3DModel` | yes | yes | — | `blocks` |
| LingBotVideoPipeline | `robbyant/lingbot-video-dense-1.3b`, `robbyant/lingbot-video-moe-30b-a3b` | `LingBotVideoTransformer3DModel` | yes | yes | — | `blocks`; text encoder `model.visual.blocks`, `model.language_model.layers` |
| BagelPipeline | `ByteDance-Seed/BAGEL-7B-MoT` | `Qwen2MoTModel` | — | yes | — | `layers`, customized modules |
| Cosmos3OmniDiffusersPipeline | `nvidia/Cosmos3-Nano`, `nvidia/Cosmos3-Super` | `Cosmos3VFMTransformer`, `Cosmos3LanguageModel` | yes | yes | yes | `layers`, `gen_layers` |
| HyNomasModularPipeline | `tencent/Hy-Nomas-Diffusers` | reference `CPTHYNomasDiffusionTransformer` | yes | — | — | — |
| PAN2ModularPipeline | `IFM/PAN2` | `PAN2Transformer3DModel` | yes | yes | yes | `context_refiner`, `transformer_blocks` |

Model-level support requires discoverable DiT and encoder components.
Layerwise support requires transformer block topology. Distributed support
reuses that topology but still requires validation for the model, checkpoint,
and parallel configuration.

## Compatibility anchors

These headings preserve links to sections that moved into dedicated guides.

## Model-level (Sequential) Offloading

See [Model-Level Offloading](offloader/module_offload.md).

## Layerwise (Blockwise) Offloading

See [Layerwise Offloading](offloader/layerwise_offload.md).

## Distributed Layerwise Offloading

See [Distributed Layerwise Offloading](offloader/distributed_layerwise_offload.md).
