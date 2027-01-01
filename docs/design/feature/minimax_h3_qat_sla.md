# MiniMax-H3 QAT and SLA Inference

## Objective

Compose a four-step H3 transformer with the existing Ascend MXFP4 linear
methods and MindIE-SD SLA attention. Training and LoRA training are outside
this change. Both merged BF16 weights and serialized MX weights use native H3
checkpoint names; the actual QAT recipe must be checked against the artifact.

PR [#11024](https://github.com/vllm-project/vllm-omni/pull/11024) is reference
material, not a dependency or an imported implementation. This implementation
uses the shared MXFP4 methods already present in this repository and the
[in-tree SLA backend](../../user_guide/diffusion/attention_backends/sla_attn.md),
introduced in [PR #11089](https://github.com/vllm-project/vllm-omni/pull/11089).

The quantization and transformer-loading paths work independently with ordinary
attention and do not require MindIE-SD. SLA composition requires the optional
MindIE-SD stack described in the
[SLA prerequisites](../../user_guide/diffusion/attention_backends/sla_attn.md#prerequisites).
Select `SLA_ATTN` for H3 main attention using the
[role-scoped configuration](../../user_guide/diffusion/attention_backends/sla_attn.md#configuration);
keep the text refiner dense. Independent CPU/NPU QDQ parity cases do not
require SLA.

## Artifact ownership

The transformer is the only component replaced. Tokenizers, the text encoder,
audio and video VAEs keep the official partition layout. Prepare a separate
model directory and preserve the official files rather than editing a shared
base installation.

For a separate merged artifact, set
`--additional-config '{"transformer_checkpoint":"/models/h3-qat/transformer"}'`
with an explicit native `fl2va` or `ref2va` task. The directory contains
`config.json` and safetensors shards; its parent contains `model_index.json`.
Only the transformer component source is redirected. The delivered architecture
must match the official model; the artifact supplies its tasks, distilled
schedule and positive video/audio shift scales. Missing metadata fails before
weight loading. Combined partitions, modular checkpoints, control adapters and
runtime LoRA are initially unsupported with this override. Startup and dynamic
LoRA loading both reject adapters to prevent merging the four-step adapter twice.

The producer merges only adapters absent from the selected base. If the base
already includes the four-step adapter, merge only the QAT adapter. Preserve
the parent partition's release metadata when packaging the transformer.

Offline LoRA merging and offline quantization are separate operations. A merge
script may emit a complete BF16 transformer without FP4 values or scales.
Such an artifact can use the existing load-time MXFP4 method once its runtime
quantization rules match training. It must not be mislabeled as serialized MX.
Alternatively, an exporter can produce the serialized storage contract below.
In combined mode each DiT reads quantization metadata from its own transformer
configuration. An explicit runtime quantization request is checked against each
partition's checkpoint metadata.
A component map resolving `transformer` to `None` disables transformer
quantization for both partitions, including a `default: null` fallback.
If either partition then resolves a checkpoint quantization policy, startup
rejects the conflict before constructing either DiT. With no runtime
configuration, checkpoint auto-detection remains enabled. Training-only fake
quantization metadata on floating weights can still leave the baseline dense.

ControlNet requires dense DiT weights. This gate is checked again after resolving
the final checkpoint quantization policy, including serialized NVFP4 weights,
even without a runtime quantization override, before constructing either DiT or
the encoder/VAE components. Native FL2VA and Ref2VA ControlNet startup regressions
cover disk-detected C7 and NVFP4 rejection and the unchanged dense initialization.
Before resolving recipes, ControlNet rejects every nonempty checkpoint
`quantization_config`, including unknown methods and incomplete metadata.
Absent or empty metadata remains eligible for dense ControlNet initialization.
Runtime LoRA is rejected for that serialized path, including dynamically
loaded adapters, to avoid applying an adapter to already quantized weights.
The same offline-merge requirement applies to H3 fake MXFP4 and native C7.
Startup validates the resolved policy, including disk auto-detection. Each DiT
retains its resolved adapter restriction; either partition can reject a load.
The common manager calls H3's optional `_validate_diffusion_lora_load()` hook
before file or tensor adapter parsing and before adapter-state mutation.
The H3 file loader also checks direct calls. Pipelines without this hook keep
the existing load path; ordinary dense H3 adapters remain supported.

A training-only scheme name such as `mxfp4_c7` or `use_torch_fake_quant=true`
does not define a runtime format. It must not be assumed equivalent to OCP MX
or UOS. Confirm the paired fake-quant implementation, scale calculation,
rounding, grouping and exclusion policy before selecting a runtime method.
Training-only metadata leaves an unquantized BF16 baseline dense; requesting
quantization against that metadata fails with a diagnostic instead of silently
choosing an algorithm.

Training markers mixed with a declared `mxfp4_recipe` or a true serialized
storage flag require an explicit compatible runtime config; they cannot fall
back to dense inference. An explicit native C7 config also rejects a different
checkpoint `mxfp4_recipe` before loading, while an omitted recipe inherits C7.
Matched floating training metadata remains supported by explicit native C7
and fake-quant reference modes.

Both explicit modes validate a declared checkpoint exclusion list before
loading. A nonempty `ignored_layers` takes precedence over
`modules_to_not_convert`; otherwise the alias supplies the list, matching the
shared MXFP4 parser. When either field is present and neither supplies a
nonempty list, the checkpoint declares no excluded layers.
Method-only metadata without either field leaves runtime exclusions
unchanged. A declared policy must match the active config.

An explicit `mxfp4_fake` override selects a named floating QDQ recipe even
when the BF16 checkpoint carries C7 training metadata. This is an opt-in
mode, not C7 auto-detection. It uses the shared quantization factory,
ordinary vLLM TP weight loaders, load-time weight fake quantization and per-call
activation fake quantization followed by floating GEMM. Recipes are `e2m1_rne` and the supplied `mxfp4_c7` formula; unsupported names
fail. The tensor-to-tensor `fake_quantize_mxfp4` dispatch is the numerical
boundary. C7 preserves input-dtype intermediates, with no BF16-to-FP32 cast. No runtime LoRA or serialized low-bit checkpoint is accepted
on this H3 path. Checkpoint exclusions must explicitly match the runtime policy.
SLA projections remain ordinary floating `nn.Linear` parameters.

The `e2m1_rne` reference groups 32 contiguous K elements, chooses exponent
`clamp(floor(log2(amax))-2, -127, 127)`, and rounds to signed E2M1 levels
`0, .5, 1, 1.5, 2, 3, 4, 6` with nearest-even ties before dequantization.
Every local TP input shard must have K divisible by 32. This preserves group
boundaries on row shards; the initial path rejects partial groups. Temporary
FP32 tensors are chunked, while persistent weights and GEMM remain floating.
It requires no serialized scale tensors and makes no memory/speedup or C7-parity
claim. Use the component-scoped configuration in the
[MXFP4 guide](../../user_guide/quantization/mxfp4.md#explicit-fake-quantization-reference).

The supplied C7 recipe uses shared exponent
`clamp(ceil(log2(clamp(amax, min=1.17e-38)/7)), -127, 127)` per 32 K elements,
private exponent clamped below at zero, and half-away-from-zero rounding of
the twice-scaled significand. Elements clamp to `[-6, 6]` before rescaling.
The QDQ reference accepts BF16/FP32 and rejects FP16 epsilon underflow.
The fake C7 linear method validates the weight dtype before allocation and
loading; the default `e2m1_rne` recipe continues to support FP16.
Row chunking preserves group boundaries. The recipe uses exponent bounds
-127/127 and applies to both weights and activations without an outer
BF16-to-FP32 cast. Exact exclusions and checkpoint numerical behavior remain
to be validated.
Within `mxfp4_fake`, the default remains `e2m1_rne`; training-only metadata
does not select a recipe. Native `mxfp4` can also be selected from its runtime
checkpoint contract, which must declare the matching `mxfp4_recipe`.

Stage-two SLA can change backbone weights as well as `proj_l`. There is no
general rule for combining two independently fine-tuned full backbones.
Loading the QAT backbone with SLA projections establishes an executable
combination, not equivalence to the SLA stage-two model. The producer must
identify the intended combined backbone and validate its numerical behavior.

## Transformer storage contract

Use `transformer/config.json` with `quantization_config` and the matching
[shared MXFP4 storage layout](../../user_guide/quantization/mxfp4.md):

| Method | Serialized flag | Per-linear tensors |
| --- | --- | --- |
| `mxfp4` | `is_checkpoint_mxfp4_serialized=true` | numeric FP4 `weight`, E8M0-byte `weight_scale`, optional calibrated `mul_scale` |
| `mxfp4_dualscale` | `is_checkpoint_serialized=true` | numeric FP4 `weight`, fine `weight_scale`, coarse `weight_dual_scale`, calibrated `mul_scale` |

Both methods preserve the exported scale scheme. This integration does not
dequantize an artifact and requantize it into another scheme. INT4, packed
FP4 bytes, different group sizes and unrelated QAT export layouts require
conversion by the producer or an independently validated adapter.

Native QKV checkpoint rows are interleaved by head. H3 converts weight, fine
scale and coarse scale with the same permutation before the existing TP loader
receives them. Input-channel `mul_scale` keeps its original order. Native FFN
`fc1` weight and both output-channel scales split into gate/up shards; its
input-channel Smooth tensor remains replicated for the merged linear.

The initial serialized path rejects Diffusers tensor naming. Independent
Q/K/V Smooth tensors cannot be assumed equivalent to one fused QKV Smooth
tensor. This needs a separate format adapter if the delivered export uses it.

Checkpoint metadata is reconciled with the active transformer quantization
config before model construction. Method mismatches fail. Serialized metadata
owns the BF16 `ignored_layers` policy. H3 also checks that every required
transformer parameter was supplied, including coarse and Smooth scales.

## Four-step sampling and SLA

The combined model must retain the four-step release's exact
`model_index.json` fields under `_minimax_h3`: `base_schedule` and
`sigma_shift_scales`. These values come from the delivered four-step artifact;
they must not be guessed from the requested number of steps. The existing
schedule reader and request validator remain the execution path.

Every SLA block registers floating `sla_module.proj_l.weight` and `.bias` as
part of the transformer. They are ordinary `nn.Linear` parameters and remain
outside the shared quantizable `LinearBase` routing. Include them in the
checkpoint shards and index. Missing projections fail unless explicit
`sla.zero_init=true` is used for a synthetic chain test.

H3 main attention uses `SLA_ATTN`, while the text refiner uses dense attention.
The attention boundary uses BF16 inputs and outputs, one packed request,
`ring=1`, and the existing pure-Ulysses dispatcher. To compose W4A4 with FP8
SLA, select `sla.precision="fp8"` in the
[in-tree backend configuration](../../user_guide/diffusion/attention_backends/sla_attn.md#fp8-sla).
Its sparse branch uses block-scaled E4M3 FP8 Q/K/V; the learned linear correction remains
BF16. Linear quantization does not select attention precision or supply the
SLA backend. The configured `topk=0.05` is a block-selection policy, not a
measured end-to-end sparsity or speedup.

## Validation

CPU regression tests cover QKV weight/scale alignment, FFN gate/up scale
shards, unchanged input Smooth ordering, required tensors, storage-policy
resolution, method mismatches and rejected artifact combinations. They also
cover disk-detected C7, startup and file/tensor LoRA admission on either DiT,
rejected updates preserving the active merged adapter, explicit component
disablement and MXFP4 recipe preservation through Wan's shared resolver.
The existing SLA tests cover projection loading, zero defaults and dispatch.

The A5 integration test constructs real H3 QKV/output parallel linears,
loads native weights and scales, and records FP4 kernel dtype arguments. It
executes MindIE-SD SLA through normal H3 attention dispatch and checks an
independently calculated representable-value reference plus padding zeros.
It covers BF16 load-time and serialized single-scale MXFP4 for OCP and UOS.
These synthetic weights establish kernel composition, not C7 equivalence or
quality with delivered QAT weights.

The same A5 integration also exercises floating fake-quant linears with real
H3 checkpoint loading and MindIE-SD SLA. CPU reference tests use an independent
scalar codebook oracle and a hand-calculated GEMM with nonrepresentable inputs
to prove that both weight and activation quantization affect the result.

With project test dependencies and vLLM installed, run the weight-free CPU
regression below. It explicitly selects vLLM's CPU platform and uses only
repository tests, without supplemental model fixtures:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS='' python - <<'PY'
import pytest
import vllm.platforms as platforms
from vllm.platforms.cpu import CpuPlatform

platforms.current_platform = CpuPlatform()
raise SystemExit(pytest.main([
    "-p", "pytest_mock", "-q",
    "tests/diffusion/quantization/test_mxfp4_config.py",
    "tests/diffusion/quantization/test_mxfp4_fake.py",
    "tests/diffusion/quantization/test_mxfp4_c7_packed.py",
    "tests/diffusion/quantization/test_component_routing.py",
    "tests/diffusion/models/minimax_h3/test_minimax_h3_qat.py",
    "tests/diffusion/models/minimax_h3/test_adaln_cache.py",
    "tests/diffusion/models/minimax_h3/test_minimax_h3_vae_decode_revert.py",
    "tests/diffusion/models/minimax_h3/test_streaming_decoder_residency.py",
    "tests/diffusion/models/minimax_h3/test_minimax_h3_quantization.py",
    "tests/diffusion/models/minimax_h3/test_minimax_h3_contract.py::test_pipeline_loads_task_selected_components_with_encoder_ownership",
    "tests/diffusion/models/minimax_h3/test_file_backed_offload.py",
    "tests/diffusion/models/wan2_2/test_create_transformer_quant.py",
    "tests/diffusion/lora/test_lora_manager.py",
    "tests/diffusion/lora/test_merged_manager.py",
    "tests/diffusion/lora/test_merged_capability.py",
    "-m", "core_model and cpu",
    "--run-level", "core_model",
]))
PY
```

On an idle Ascend A5 device with compatible torch-npu and MindIE-SD, run:

```bash
python -m pytest -q \
  tests/diffusion/quantization/test_mxfp4_c7_npu.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_qat_npu.py \
  -m 'core_model and npu and A5 and cards_1' --run-level core_model
```

CPU tests are collected by the existing ready CPU sweep.

For SLA composition on Ascend A5, run the real SLA tests and
HCCL AllReduce/AllToAll checks, then a complete FL2VA request with fixed
conditioning frames, prompt, seed and sampling configuration. Record the
actual SLA call, topology, HTTP response and decoded video/audio. Zero
projections may validate the chain only; quality evaluation requires the
intended trained weights.

With delivered QAT and SLA weights, compare BF16 four-step, QAT four-step,
SLA four-step and their combination using the same request and seed. Report
quality, memory and latency separately. Delivered-checkpoint compatibility,
FP8 SLA composition and end-to-end speedup need matching device-run evidence;
CPU configuration tests do not establish these results.

## Source and tests

- `vllm_omni/diffusion/models/minimax_h3/qat.py`: storage-policy resolution.
- `pipeline_minimax_h3.py`: transformer-only integration.
- `minimax_h3_transformer.py`: native tensor transformations and completeness.
- `vllm_omni/quantization/mxfp4_config.py`: existing linear execution methods.
- `tests/diffusion/models/minimax_h3/test_minimax_h3_qat.py`: CPU regressions.
- `tests/diffusion/models/minimax_h3/test_minimax_h3_qat_npu.py`: real MXFP4/SLA composition.
- `tests/diffusion/attention/test_sla_attn_npu.py`: real MindIE-SD SLA tests.

## Native C7 W4A4 execution

Select transformer `quant_method=mxfp4` and `mxfp4_recipe=mxfp4_c7` for
floating, offline-merged weights. Weights and activations use the C7 encoder
to produce low-nibble-first E2M1 bytes and biased E8M0 exponents. The existing
NPU single-scale method executes `npu_quant_matmul` with FP4 operand dtype
codes. Local K shards must be divisible by 64. Serialized weights, W4A8
fallback and a conflicting scale algorithm are rejected for this recipe.
C7 packing and floating QDQ share `c7_elements_and_exponents` for grouping,
exponent selection and rounding; only packing and reconstruction differ. The
independent numerical test references do not call this shared implementation.
Default OCP/UOS methods remain unchanged. Encoding uses chunked PyTorch
operations; native GEMM alone is not an end-to-end speedup claim.

The shared MXFP4 dtype list is the union of its recipes, not a promise that
C7 accepts FP16. C7 rejects FP16 weights before lazy allocation and FP16
activations before quantization; it never silently promotes them. BF16 is the
validated H3 execution type. The codec also accepts FP32 for numerical reference
tests, which does not establish FP32 native-GEMM support.

H3 rejects transformer layerwise, distributed layerwise and submodule offload
after resolving both partitions' quantization policies, including disk-detected
C7. Text-encoder-only offload is retained. Nonzero
storage offsets in pooled packed-byte weights require a separate C7
compatibility change. It is not included here.

SLA remains optional; the in-tree backend requires MindIE-SD when selected.
With `sla.precision="fp8"`, the native linears can compose with the FP8 sparse
attention branch. Existing QDQ recipes remain floating numerical references.
Quality validation must use the delivered QAT weights and their quantization
exclusions, task adapters and sampling metadata.

The nonconstant A5 composition test uses independent C7 QDQ GEMMs, native
checkpoint row permutation, per-head Q/K RMS normalization and the SLA
test-only sparse/linear oracle before the output projection. It checks both
FP4 GEMM calls, FP8 sparse dispatch and suffix padding. RoPE is explicitly
disabled in this small test; it does not establish position-encoding parity.
The fixture skips if `torch_npu` is unavailable or the device is not an Ascend
A5. The SLA backend and numerical reference are in-tree; composition still
requires compatible MindIE-SD kernels.

## Selector and dispatch evidence

The nonconstant A5 test has separate fixed-map and production-selector cases.
The fixed map isolates sparse-kernel numerics. The production case runs
MindIE-SD pooling, K centering and top-k on the native C7 projections, checks
indices against an independent CPU reference and requires a score margin
greater than one. Both cases check FP4/FP8 dispatch counts and padding.

For composition evidence, record the repository revision and the compatible
torch-npu and MindIE-SD versions. Retain the JUnit report and require zero
failures and zero skipped cases. An optional-dependency skip is not a passing
composition result.

```bash
python -m pytest -q -rA \
  tests/diffusion/quantization/test_mxfp4_c7_npu.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_qat_npu.py \
  -m 'core_model and npu and A5 and cards_1' --run-level core_model \
  --junitxml=c7-sla-npu.xml -o junit_family=legacy
```

For a complete FL2VA request, save the fixed conditioning input, prompt, seed,
checkpoint recipe, software versions and decoded audio/video output. Record
operator dispatch counts with the existing profiler's `/start_profile` and
`/stop_profile` endpoints. Enable the diagnostic service with
`--profiler-config '{"profiler":"torch","torch_profiler_dir":"/path/to/traces"}'`
and stop profiling after the complete request returns.

Some torch-npu builds record inside daemon workers but cannot automatically
export parsed traces there. Decode the saved framework records in a separate
process using the same torch-npu build. Preserve each rank's raw-record hash,
exact operator names and filtered CPU events. Count `npu::npu_quant_matmul`
and `mindiesd::block_sparse_attention` separately; nested ACLNN events can
corroborate dispatch but must not be added to the same call count.

These are CPU operator-dispatch counts, not device-kernel counts. A once-only
execution log cannot provide them. Keep profiled diagnostic requests outside
unprofiled latency statistics.
