# Quantization

This document describes the quantization architecture in vLLM-Omni and the
extension points for contributors. For user-facing configuration, supported
hardware, and method-specific instructions, see the
[quantization user guide](../../user_guide/quantization/overview.md).

## Goals and scope

The design has four goals:

1. Provide one `quantization_config` entry point for diffusion-only,
   multi-stage omni/TTS, and multi-stage diffusion models.
2. Reuse vLLM's quantization registry and `QuantizationConfig` contract where
   a vLLM backend already provides the required behavior.
3. Allow different components of one pipeline to use different quantization
   configurations.
4. Preserve the distinction between online quantization of a BF16/FP16
   checkpoint and loading a pre-quantized checkpoint with serialized scales.

This document covers configuration resolution, component routing, model
integration, backend extension, and validation. Kernel implementations and
user-facing support matrices are outside its scope.

## Architecture

The quantization path is split across the following layers:

| Layer | Responsibility | Source |
| --- | --- | --- |
| Public API | Exposes `build_quant_config`, component routing, and backend registration | `vllm_omni/quantization/__init__.py` |
| Factory | Normalizes method names, selects Omni overrides or vLLM registry backends, detects ModelOpt configs, and reconciles checkpoint metadata | `vllm_omni/quantization/factory.py` |
| Component router | Resolves a quantization config from a layer prefix using longest-prefix matching | `vllm_omni/quantization/component_config.py` |
| Method configs | Implement `QuantizationConfig` and select the platform-specific linear method | `vllm_omni/quantization/*_config.py` |
| Diffusion configuration | Stores the canonical runtime config and propagates checkpoint configuration | `vllm_omni/diffusion/data.py` |
| Worker and model integration | Passes the resolved config into vLLM's model configuration and model layers | `vllm_omni/diffusion/worker/diffusion_worker.py` and `vllm_omni/diffusion/models/` |

The runtime contract remains vLLM's `QuantizationConfig`:

```text
user/CLI or model config
          |
          v
OmniDiffusionConfig.quantization_config
          |
          +--> build_quant_config()
          |        |
          |        +--> Omni override
          |        +--> vLLM registry backend
          |        +--> ComponentQuantizationConfig
          |
          +--> checkpoint metadata reconciliation
          |
          +--> diffusion worker / vLLM config
          |
          +--> model layers call get_quant_method(layer, prefix)
```

The model layer receives either a method implementation or `None`. Returning
`None` leaves that layer unquantized.

## Configuration resolution

`build_quant_config()` accepts the following forms:

| Input | Resolution |
| --- | --- |
| `None` or `"none"` | Disable quantization. |
| Method string, such as `"fp8"` | Resolve an Omni override first, then the vLLM quantization registry. |
| Flat dictionary with `method` or `quant_method` | Normalize the method and construct its `QuantizationConfig`. |
| Per-component dictionary | Construct a `ComponentQuantizationConfig`. |
| Existing `QuantizationConfig` | Pass through without rebuilding it. |

Method aliases are normalized case-insensitively, with `-` and `_` treated as
equivalent. `auto-round` and `auto_round` use the Omni INC/AutoRound adapter.
ModelOpt checkpoint metadata is detected from its method, producer metadata, or
`quant_algo`, then mapped to the corresponding vLLM ModelOpt configuration.

Unless the input is a per-component dictionary, the resolved configuration is
passed unchanged to every quantization-aware component constructed by the
pipeline. It affects only layers supported by that component's quantization
method; it does not rewrite arbitrary `torch.nn` modules. A per-component
dictionary narrows this global scope through runtime layer-prefix routing.

The factory uses Omni-specific overrides for methods whose diffusion behavior
or platform dispatch is not provided by the vLLM registry. The current override
set includes INT8, BitsAndBytes, MXFP8, MXFP4, MXFP4 dual-scale, INC/AutoRound,
and TorchAO. Other methods, such as FP8, GGUF, and ModelOpt, are resolved through
vLLM's registry when their configuration is compatible.

## Per-component routing

Multi-stage models do not necessarily want one quantization policy for every
module. A component map expresses that policy without requiring each pipeline
to construct separate vLLM configurations:

```python
quantization_config = {
    "transformer": {"method": "fp8"},
    "vae": None,
    "default": None,
}
```

`ComponentQuantizationConfig` applies the following rules:

1. Component keys are interpreted as runtime layer-prefixes.
2. The longest matching prefix wins.
3. `None` disables quantization for the matching component.
4. `default`, when present, handles prefixes with no explicit match.
5. A matching child config delegates to its normal
   `get_quant_method(layer, prefix)` implementation.

Prefix matching happens after the model's weight-name mapping. New model
integrations must verify the actual runtime prefixes, especially when a
`WeightsMapper` changes checkpoint names. A prefix mismatch can silently route
a layer to the default configuration, so component-routing tests should cover
both positive matches and fall-through behavior.

MiniMax H3 uses an explicit `video_vae` component for its native Ascend A5
decoder. It eagerly quantizes the decoder block projections from a floating
checkpoint before offload snapshots and uses the same component selection for
eligible MXFP8 attention. The global configuration and component default do not
activate this path. An explicit non-null component configuration must select
Omni online MXFP8. The native decoder rejects non-null `video_vae.*` entries
and also rejects `null` child entries when this path is enabled. See the
[MXFP8 guide](../../user_guide/quantization/mxfp8.md) for supported checkpoints
and residency modes.

## Online and pre-quantized checkpoints

The same method name can represent two different loading paths:

- **Online**: the source checkpoint contains BF16/FP16 weights; the method
  creates quantized weights or scales while the model is loaded.
- **Pre-quantized**: the checkpoint contains quantized weights and the metadata
  required by the method; the loader consumes those serialized tensors.

Method configuration owns the mode flag, for example
`is_checkpoint_int8_serialized` or `is_checkpoint_mxfp8_serialized`. The
configuration's `get_quant_method()` selects the corresponding linear method.

For pipelines with transformer-specific `config.json` files, such as cascade
models, `resolve_quant_config_from_disk()` reconciles the active configuration
with each transformer's checkpoint metadata. Its invariants are:

- If no active configuration exists, valid checkpoint metadata can be used for
  auto-detection.
- A method mismatch is an error rather than an implicit conversion.
- An active MXFP4 recipe survives storage-policy rebuilds. An explicitly
  different checkpoint recipe is rejected; omitted recipe metadata preserves
  the active recipe, while disk auto-detection still uses the disk recipe.
- Serialized-checkpoint flags rebuild an online configuration into the
  matching offline configuration.
- Checkpoint-specific `ignored_layers` are preserved by rebuilding the active
  configuration when they differ.
- AutoRound MXFP8 metadata (`data_type="mx_fp"`) selects its offline path.

This prevents a model from interpreting serialized weights with an online
loader or silently applying the wrong method to one transformer in a
multi-transformer pipeline.

For MiniMax-H3 `startup-merge`, LoRA fusion consumes original floating
checkpoint matrices before TP slicing and before any online quantization.
On NPU, the final fused floating tensor remains on its layer's load device and
enters the existing online quantizer directly, without a floating-weight D2H
round trip. The same parameter loaders retain TP slicing and quantization
completion tracking. The quantizer computes its scales from the fused policy. This mode
rejects pre-quantized checkpoints and never reconstructs quantized base weights.
See the [LoRA guide](../../user_guide/diffusion/lora.md#fixed-startup-fusion-before-quantization-minimax-h3).

MiniMax H3's `additional_config.offline_quantization` overrides component weight
sources (`transformer`, `video_vae`, `audio_vae`) with ModelSlim MXFP8/MXFP4 or
dynamic INT4/INT8 deliveries while keeping the original architecture (`dequantize`
reconstructs on CPU; `native_auto` selects A5 `native_mx` or A3 `native_int` and
rejects mismatches without implicit conversion; `native_mx` encodes
once into plain ND uint8 bytes via `vllm_omni/quantization/npu_mx.py` for native
MX GEMM without floating fallback, compatible with DLO AllGather and bypassing
direct mmap; HSDP/HWR rejected). Offline native MX VAE layers are installed on
CPU before resident transfer or staging, storing `packed_weight` so floating
activation-dtype helpers stay unchanged alongside instance-local audio QKV
adapters; split `vae_decode` rejects offline VAE overrides. On Ascend A3,
`native_int` similarly dispatches serialized `W4A4_DYNAMIC`/`W8A8_DYNAMIC` codes
and FP32 per-channel scales via `vllm_omni/quantization/npu_int.py` and
`vllm_omni/platforms/npu/quant/minimax_h3_int.py` (with bounded INT4 FP16
epilogue scaling and `packed_weight` VAE layers). See the
[MXFP8 guide](../../user_guide/quantization/mxfp8.md#minimax-h3-offline-mx-checkpoints)
and [INT8 guide](../../user_guide/quantization/int8.md#minimax-h3-offline-int4int8-checkpoints).

## Model and layer integration

Diffusion model constructors receive the resolved configuration and pass it to
quantizable vLLM layers. Each method configuration is responsible for:

- identifying supported layers in `get_quant_method()`;
- creating the correct parameter shapes and loaders;
- processing weights after loading when conversion is required; and
- applying the platform-specific quantized operation at runtime.

Model code must keep precision-sensitive or unsupported modules unquantized.
The shared `safe_quant_config()` helper is used by model integrations for
normalization and modulation layers where a generic FP8 configuration would be
unsafe. Encoders exposed through the quantization factory receive a global
configuration just like the main transformer, but only their supported vLLM
quantizable layers are affected. Ordinary `torch.nn` encoder layers, VAEs,
schedulers, and tokenizers are not rewritten automatically. A component map can
select a narrower scope, but it cannot add quantization support to a layer.

Hy-Nomas can select Tencent's serialized PixelUMM checkpoint through
`custom_pipeline_args.pixelumm_fp8_checkpoint`. The decoder validates the file's
layer manifest and constructs vLLM block-FP8 linear layers for its Q, O and MLP
projections. The weight source filters out the encoder before tensor
materialization and loads the original BF16 K/V shards into a separate projection.
The Diffusers configuration continues to provide the decoder architecture.
See the [Hy-Nomas recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Tencent/Hy-Nomas.md).

For checkpoints using `modelopt_fp4`, a transformer module may intentionally
keep a full-precision parameter even when the checkpoint stores a packed
`uint8` weight of shape `[N, K/2]`. The checkpoint adapter dequantizes matching
weights at load time using a per-16-element `weight_scale` and scalar
`weight_scale_2`; both scales are required and may arrive in any order. Block
scales must be `float8_e4m3fn` values or their raw `uint8` byte representation;
other dtypes are rejected. A replicated target has shape `[N, K]`. A
column-parallel target already holds one rank's `[N/tp, K]` shard; the adapter
still dequantizes the global packed tensor, and the existing weight loader
shards the rows. This conversion does not cover `modelopt_mixed` checkpoints,
row-parallel shards, or fused full-precision targets whose checkpoint tensors
do not match one parameter. Quantized targets retain their packed weights and
scale tensors.

Weight quantization and quantized KV cache are separate paths. The former is
resolved through `quantization_config`; runtime attention/KV-cache quantization
is configured by the diffusion attention configuration and must be validated
independently.

MiniMax-H3's initial serialized MXFP4 integration consumes native H3 tensor
names with the shared single-scale or DualScale storage layouts. It resolves
the transformer's disk metadata before construction, preserves fine/coarse
scale alignment through QKV permutation and gate/up sharding, and rejects
missing required tensors. Runtime LoRA and Diffusers-named serialized MX
artifacts are rejected by this initial path. Floating SLA projections remain
model-owned parameters; four-step schedule metadata remains release-owned.
See the [H3 QAT/SLA design](minimax_h3_qat_sla.md) for composition and validation.

The explicit NPU `mxfp4` recipe `mxfp4_c7` encodes floating weights and
activations into native E2M1/E8M0 operands. It preserves C7 input-dtype
arithmetic, requires local K divisible by 64, and currently requires DLO to
be disabled. Default OCP/UOS behavior is unchanged.

The opt-in `mxfp4_fake` method provides explicit E2M1-reference and supplied C7 QDQ recipes through
ordinary floating weight storage and GEMM. It reuses vLLM linear weight loading,
applies weight fake quantization after loading and activation fake quantization
on each call. It requires no serialized scales and is not native W4A4 execution
or full training/runtime C7 parity. H3 requires adapters to be merged first and keeps SLA
projections outside this route. See the
[reference configuration](../../user_guide/quantization/mxfp4.md#explicit-fake-quantization-reference).

### Grouped MX weight preparation on Ascend

Custom grouped projections and expert layers can opt in by implementing
`create_grouped_quant_method(prefix, spec)`. The hook returns the layer's
`QuantizeMethodBase` implementation. The MX config checks `ignored_layers`
first and returns `None` for a skipped group. Standard `LinearBase` and
`RoutedExperts` keep their existing dispatch and layouts.

The hook receives a `GroupedMXWeightSpec`. The method determines
the pair of formats. `mxfp4` uses FP4 weights and FP4 activations.
`mxfp8` uses FP8 weights and FP8 activations. Both support floating
and serialized checkpoints. The layer checks which policies it supports.

When `resolve_quant_config_from_disk()` auto-detects a serialized
`mxfp4` checkpoint or rebuilds an online config for it, the constructor
rejects `act_quant="fp8"` before grouped dispatch. The resolver can also
reuse a matching active config, for example with a floating checkpoint.
In that case the grouped hook still receives W4A4 because `spec.act_quant`
comes from the method. Model loaders that read activation metadata must
reject conflicting values before calling the resolver.

The layer owns sharding and passes a local
`[N, K]` or `[groups, N, K]` matrix to `spec.prepare`. Each K shard must
contain complete pairs of 32-element MX blocks. `spec.storage_shapes`
returns the data and scale shapes for allocating checkpoint parameters.
MXFP4 stores two values per uint8 byte. MXFP8 stores one
`float8_e4m3fn` value per element. Both formats use one uint8
E8M0 scale per 32 inputs in row order.

For online loading, pass BF16 or FP16 weights on Ascend 950 to
`prepare(weight)` once per local shard. Offline conversion can reuse
the same call before deployment. Save both returned tensors in logical
row order. At load time, set `is_checkpoint_mxfp4_serialized` or
`is_checkpoint_mxfp8_serialized` for the selected method and pass
`prepare(weight, weight_scale)` the serialized tensors. This checks
the stored dtypes, device and shapes without requantizing.
Execution, activation quantization and any runtime-specific
packing belong to the layer's backend.

## Platform and parallelism boundaries

Platform checks belong in the method implementation rather than in the common
factory. This keeps configuration parsing portable while allowing CUDA, ROCm, NPU,
and XPU methods to select different kernels or reject unsupported execution at
model construction time. The user guide is the source of truth for the current
hardware support matrix.

ROCm online FP8 requires each linear layer's local contracted and output
dimensions to be divisible by 16. When tensor-parallel sharding leaves either
local dimension non-aligned, that layer remains in its original precision and
emits an explicit warning; aligned layers in the same model remain quantized.
CUDA and pre-quantized FP8 paths retain their existing behavior.

Diffusion INT8 routes CUDA and ROCm to the shared vLLM linear methods for both
online and serialized weights. Omni adapts batched activations to a matrix at
the kernel boundary and restores the leading dimensions; kernel selection and
matrix multiplication remain upstream-owned. This backend enablement does not
change weight quantization or synchronize tensor-parallel weight scales.

Online CUDA MXFP8 reuses vLLM's online linear method for weight loading,
quantization, scale layout and kernel selection. Omni supplies the diffusion
activation reshape and checks for SM100, SM103 or SM107 before constructing
the method. CUDA native serialized MXFP8 checkpoints are rejected explicitly;
this path does not add CUDA MXFP8 MoE support. See the
[MXFP8 guide](../../user_guide/quantization/mxfp8.md) for runtime prerequisites.

Quantization methods must also respect the weight layout produced by the
configured parallelism strategy:

- Tensor-parallel layers may receive partitioned weight shapes and loaders.
- Sequence-parallel execution changes activation movement but does not by
  itself change the quantization configuration.
- Data-parallel replicas build their own method state; quantization metadata
  must be available consistently on every rank.
- `WeightsMapper` transformations must be applied before matching ignored-layer
  lists or component prefixes.

Distributed layerwise offload has an additional boundary: direct checkpoint
mmap cannot prepare online-quantized tensors because it bypasses the ordinary
loader that creates their runtime weights and scales. Per-tensor online FP8
linears can still use DLO AllGather through the ordinary loader: each rank first
finalizes the FP8 tensors, then DLO shards those runtime tensors for
reconstruction during prefetch. Other online methods remain limited to
`--dlo-no-use-allgather` until their packing and scale layouts are validated.
See the [DLO design document](offloader/distributed_layerwise_offload.md) for
the full compatibility matrix.

## Adding a quantization backend

Contributors should follow this sequence:

1. Check whether an existing vLLM backend can provide the required weight
   format and kernel behavior. Prefer reuse over a duplicate Omni backend.
2. If Omni-specific behavior is required, implement a `QuantizationConfig` and
   its `QuantizeMethodBase`/linear method in `vllm_omni/quantization/`.
3. Implement `get_name()`, supported activation dtypes, minimum capability,
   checkpoint parsing, ignored-layer handling, and `get_quant_method()`.
4. Add a lazy factory override in `factory.py`. Keep optional platform
   dependencies out of package import paths and normalize aliases to one
   canonical method name.
5. If the method is pre-quantized, define the checkpoint metadata and the
   serialized loading path before adding an online path.
6. Add model-specific component routing only when the model contains stages
   that must use different policies.
7. Document user-visible configuration in the quantization user guide and keep
   implementation rationale here.

The public factory registration hook,
`register_quantization_override(method, builder)`, is intended for integrations
that need to register an Omni-compatible builder without changing the vLLM
registry.

## Validation

Validation should cover the complete path, not only whether a config object can
be instantiated:

| Area | Required checks |
| --- | --- |
| Factory | Strings, aliases, flat dictionaries, invalid inputs, passthrough, and component maps |
| Method config | Online/offline selection, ignored layers, platform guards, and weight loading |
| Checkpoint metadata | Auto-detection, method mismatch errors, serialized flags, and per-transformer metadata |
| Model integration | Correct quantization scope, unquantized components, and parallel weight layouts |
| Numerical quality | Same-seed BF16 versus quantized output comparison at representative resolutions and step counts |
| Performance | Peak device memory, generation latency, and any backend-specific throughput metric |

The unit tests live under `tests/diffusion/quantization/`. The trajectory
similarity tool in
`vllm_omni/quantization/tools/compare_diffusion_trajectory_similarity.py`
provides a repeatable quality and memory comparison for diffusion models.
Method support and feature combinations remain model- and hardware-dependent;
passing factory tests alone does not establish production support.

## Design invariants

- `quantization_config` is the single runtime source of truth after config
  normalization, except for MiniMax H3 offline transformer overrides where
  `additional_config.offline_quantization` requires resolved transformer
  `quantization_config=None` (`native_mx` and `native_int` enable per-layer
  native methods from delivery metadata).
- A checkpoint method mismatch fails loudly instead of risking weight
  corruption.
- Components without an explicit supported quantization path remain in their
  original precision.
- Optional backend dependencies are imported lazily.
- Method implementations own platform-specific capability checks and kernels.
- User-facing support claims require model, hardware, numerical, and memory
  validation in addition to configuration-level tests.
