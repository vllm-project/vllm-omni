# LoRA (Low-Rank Adaptation) Guide

LoRA (Low-Rank Adaptation) enables fine-tuning diffusion models by adding trainable low-rank matrices to existing model weights. vLLM-Omni supports two LoRA backends: **PEFT** for PEFT-style adapters, and **Distill** usually for few-steps inference. **PEFT** backend allows you to customize model behavior without modifying the base model weights. **Distill** backend fuses LoRA weights into the base model at initialization.

## Overview

LoRA adapters are lightweight, model-specific fine-tuning weights that can be applied to diffusion models in two ways:

- **PEFT backend** (`--lora-backend peft`, default): Loads a PEFT-format adapter folder via `DiffusionLoRAManager`. Adapters are cached (LRU) and activated per request via `LoRARequest`. It uses a unified LoRA handling mechanisms similar to vLLM with LRU cache management.
- **Distill backend** (`--lora-backend distill`): Calls `pipeline.load_lora_weights` once at initialization to fuse one or more concrete checkpoint files directly into the base weights. Typically used for distilled few-step LoRAs (e.g. Lightning, LightX2V).

### MoE expert adapters

MoE diffusion stages keep expert LoRA **off by default** so vLLM can select native
MoE kernels for base-model serving. Expert LoRA is enabled when either:

- a startup `--lora-path` / `lora_path` is set, or
- `--enable-moe-lora` is set before model load, or `enable_moe_lora: true` is
  set under the diffusion stage in the deploy YAML's `stages` list.

Use `--enable-moe-lora` when the server starts without an adapter but must
accept request-time expert `LoRARequest`s later. Use `--no-enable-moe-lora`
to turn a stage YAML opt-in back off. Dense-only adapters need neither flag. On XPU,
`--enable-moe-lora` alone does not install `LoRAConfig`: a startup
`--lora-path` is still required, and without it the experts stay on the native
XPU backend instead of moving to EMULATION.

**Why a separate flag?** On AR/LLM stages, vLLM's `--enable-lora` enables
runtime LoRA for the whole stage. On diffusion stages, the PEFT backend
wraps dense layers when an adapter is loaded, so existing dense-only requests
work without a startup flag. Routed experts need LoRA support before model
loading because it affects kernel selection and token buffer allocation.
Reusing `--enable-lora` would either disable dense adapters by default or
give the same flag a different meaning on diffusion stages. The
`--enable-moe-lora` flag controls only routed experts.

!!! note "Migration"
    Before this change, a MoE stage on the PEFT backend installed `lora_config`
    by default, so request-time expert adapters worked with no flag. That
    default covered non-quantized MoE, including BF16, and quantized MoE other
    than native online MXFP4 or native ModelOpt NVFP4. Those FP4 paths also
    installed `lora_config` when `moe_backend` was `marlin` on non-XPU devices.
    XPU already left expert LoRA off unless a startup adapter was set, and it
    still does: `--enable-moe-lora` alone does not opt XPU in. After
    this change, request-time expert adapters on other platforms need
    `--enable-moe-lora` or a startup `--lora-path` / `lora_path`. Sending one
    without either raises
    `MOE_LORA_UNAVAILABLE_ERROR`. `moe_backend`, including `marlin`, does not
    enable expert LoRA.

### Global merged policy

`--lora-application merged` with `--lora-backend peft` merges a single startup
`--lora-path` into unquantized dense weights. Requests use the merged policy
without attaching a `LoRARequest`; per-request adapter selection is rejected.
Removing the adapter restores the exact base weights. Runtime application is
the default. Fixed-model adapters, MoE, HSDP and inference weight offloading are
not supported by this generic path.

For adapter-only RL updates and memory/validation requirements, see
[engine-side LoRA merge](../weight_transfer.md#engine-side-lora-merge).

#### MAGI-2

For a global policy, pass a PEFT adapter targeting the native BF16 matrices
of the transformer. Use resident weights and `--lora-application merged`.
Each TP rank selects its input columns of A or output rows of B before
merging. SP can still distribute the expert banks. A key such as
`base_model.model.transformer.block.layers.0.attention.linear_qkv.lora_B.weight`
must span all packed QKV output rows across all modalities. Use the corresponding
`lora_A.weight` for the input side. The dense and shared MLP projections
also use their checkpoint row order. The loader rejects separate Q, K and V
keys, per-expert factors and updates to the FP32 gates or routers.

### Fixed startup fusion before quantization (MiniMax-H3)

Set `--lora-backend peft --lora-application startup-merge` with one `--lora-path`
and a finite `--lora-scale`. Use a native H3 pipeline, an original floating
checkpoint and one partition (`--task-type fl2va` or `ref2va`). With separately
launched split stages, configure the adapter on the DiT process or its deploy
stage. Frontend-only `--stage-id none` rejects the top-level flags.

Startup normalizes the base QKV and MLP layout, applies
`lora_scale * target_scaling * (B @ A)` in FP32, and casts once to the target
weight dtype before TP or online quantization. PEFT scaling follows the loaded
adapter, including `alpha/r` and rsLoRA's `alpha/sqrt(r)`. Ascend performs the
FP32 update in 4,096-row tiles on the layer's load device and then calls the
existing loader on that device. Other backends perform CPU fusion.

For a single-stage FL2VA deployment with online DiT MXFP8, set `MODEL` to the
original H3 checkpoint and `LORA` to the FlashGen adapter file:

```bash
vllm-omni serve "$MODEL" --omni --task-type fl2va \
  --lora-backend peft \
  --lora-application startup-merge \
  --lora-path "$LORA" \
  --lora-scale 1.0 \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}'
```

To launch the encoder, DiT, and VAE decoder together from a checkout, use
`minimax_h3_disaggregated_decode.yaml`. Set the partition on each stage and
scope MXFP8 to the DiT on stage 1. The topology routes the fixed LoRA flags
to stage 1. This example uses a four-step FlashGen adapter.

```bash
vllm-omni serve "$MODEL" --omni \
  --deploy-config vllm_omni/deploy/minimax_h3_disaggregated_decode.yaml \
  --lora-backend peft \
  --lora-application startup-merge \
  --lora-path "$LORA" \
  --lora-scale 1.0 \
  --default-sampling-params '{"1":{"num_inference_steps":4}}' \
  --stage-overrides '{
    "0":{"task_type":"fl2va"},
    "1":{"task_type":"fl2va","quantization_config":{"transformer":{"method":"mxfp8"}}},
    "2":{"task_type":"fl2va"}
  }'
```

Requests omit `lora`. Change the fixed adapter or scale by restarting. Native
FlashGen, LightX2V Turbo, and Pika Flex Turbo keep their task, schedule and
sampling constraints. Startup rejects a nonzero Turbo adapter whose required
step count conflicts with the checkpoint's pinned `base_schedule`. The standard
split deployment YAMLs keep their 50-step DiT default. If the adapter requires a
different count, set it for stage 1 as shown above or in each request.

Pass the published Pika Flex Turbo filename or a directory containing just that file;
its name selects the partition, step count and flow shifts. PEFT directories use
`adapter_config.json` and A/B factors with native or Diffusers H3 target names. PEFT bias, `modules_to_save`, PiSSA, aLoRA, prequantized
and already fused checkpoints, HSDP, sleep mode, shared backbones, weight transfer,
and Host Weight Runtime are unsupported. Request-mode DLO uses the ordinary
loader. Module and layer offload can select the text encoder alone. Startup
fusion skips original-weight AdaLN sidecars.

In a historical four-step FlashGen benchmark on eight Ascend 950PR NPUs
with online DiT MXFP8, runtime LoRA (`d896cbae`) and startup fusion
(`11538506`) generated 15-second, 1344x768 videos in 18.020 s and 16.326 s,
respectively (median of three requests after two warmups). Rank 0's peak
reserved memory was 59,304 MiB and 57,986 MiB, respectively.

Under MXFP8, startup fusion changed the paired output for the same prompts
and seeds. Historical video SSIM was approximately 0.59–0.67 and mono audio
cosine similarity was approximately 0.23–0.49. The
[benchmark records](https://github.com/vllm-project/vllm-omni/pull/11494#historical-benchmark)
include the revisions, request IDs, seeds, and timings.

## LoRA Adapter Format

### PEFT (Parameter-Efficient Fine-Tuning) format (default)

A typical PEFT-format LoRA adapter directory structure:

```text
lora_adapter/
├── adapter_config.json
└── adapter_model.safetensors
```

The `adapter_config.json` file contains metadata about the LoRA adapter, including:

- `r`: LoRA rank
- `lora_alpha`: LoRA alpha scaling factor
- `target_modules`: List of module names to apply LoRA to

Every module supplied by a PEFT adapter must bind successfully when the adapter
is activated. If any module cannot bind, activation raises an error naming the
unbound modules and resets the LoRA layers to avoid leaving the adapter partly
active. An adapter may still target only some projections of a fused layer, such
as Q and V without K, as long as all supplied modules bind.

Previously, some adapters activated even when unmatched modules were silently
dropped. Those adapters now fail at activation. For example, in-memory tensor
adapters for Qwen-Image, Boogu-Image, and Wan can contain checkpoint keys such
as `to_out.0` where the engine expects `to_out`. PEFT checkpoints with extra
unbound keys also fail at activation if those keys pass the loader's earlier
validation; unsupported module suffixes may already fail during loading.
Checkpoint-to-engine name mapping is tracked in [#8001](https://github.com/vllm-project/vllm-omni/issues/8001);
until it is available, adapter keys must resolve to supported engine modules.

### Qwen-Image-2.1 packed and split adapters

Both the distill backend and the default PEFT runtime accept Qwen-Image-2.1
checkpoints with a packed `img_mlp.gate_up` or separate `img_mlp.gate_layer`
and `img_mlp.proj` targets. The packed format shares A between both projections
and stores gate rows followed by up rows in B. Each projection is split for TP
after the loader resolves its global rows.

For PEFT, pass an adapter directory or a local A/B `.safetensors` file with a
matching `adapter_config.json`. Split directories with engine-native names use
the shared PEFT loader. The Qwen-Image-2.1 loader handles packed directories
and local files. It also handles split directories that need `attn.to_out.0`
mapped to `attn.to_out` or a `diffusion_model.` prefix mapped to `transformer.`.

For either original
[Doodle-in-LoRA checkpoint](https://huggingface.co/ML-Intern-lab/Qwen-Image-2.1-doodle-in-LoRA/tree/cd3fe4d2d568d7224e18d06a732c3b49e55defad),
keep the author's `config.yaml` alongside the file. Its plain AI Toolkit LoRA
recipe supplies rank and alpha when `adapter_config.json` is absent. In that
case, you can pass the directory itself if it contains just one `.safetensors`
file with the author's original filename. If you downloaded both packed and
split files, pass the file you want explicitly.

To load the packed file on the first edit request, start the engine with the
base model alone. Use the same edit prompt and parameters for the base reference:

```python
from PIL import Image
from vllm.lora.request import LoRARequest
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.lora.utils import stable_lora_int_id
from vllm_omni.model_extras.qwen_image_21 import build_image_to_image_prompt

path = "/data/adapters/doodle_in_lora_qwen21.safetensors"
model_path = "/data/models/Qwen-Image-2.1"
with Image.open("reference.png") as reference:
    prompt = build_image_to_image_prompt(
        "<doodle> Turn the magenta scribble into a brown leather armchair.",
        None, reference.convert("RGBA"), 512, 512,
    )
settings = dict(height=512, width=512, num_inference_steps=20, true_cfg_scale=1.0, seed=42)
engine = Omni(model=model_path)
adapter = LoRARequest("doodle", stable_lora_int_id(path), path)
try:
    edited = engine.generate(prompt, OmniDiffusionSamplingParams(**settings, lora_request=adapter))
    base = engine.generate(prompt, OmniDiffusionSamplingParams(**settings))
finally:
    engine.close()
```

To preload the runtime adapter, also pass `lora_path=path`
to `Omni`. For startup fusion, use
`Omni(model=model_path, lora_backend="distill", lora_path=path)` and generate
with ordinary sampling parameters. Distill uses its existing checkpoint scaling
rules, including embedded alpha tensors. The sidecar configuration described
above is used by the PEFT runtime.

## LoRA scale semantics

The request-level `lora_scale` is a multiplier applied on top of the adapter's
own PEFT scaling, not a replacement for it. The applied weight delta is:

```text
delta = lora_scale × (lora_alpha / r) × (B @ A)
```

At load time the `lora_alpha / r` factor is folded into the adapter weights
(upstream `LoRALayerWeights.optimize`); `lora_scale` is applied when the adapter
is activated. This is the same convention as diffusers'
`cross_attention_kwargs={"scale": s}` and LightX2V's `--lora-scale`: to
reproduce a reference invocation, pass the same numeric value here.

Do **not** pass the already-multiplied effective strength `scale × alpha /
rank`. That applies `alpha / r` a second time and shrinks the adapter by that
factor.

!!! example "MiniMax-H3 Turbo"
    LightX2V's reference script drives
    `minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors` (rank 128,
    declared `alpha` 8) with `--lora-scale 1.3`, an effective strength of
    `1.3 × 8 / 128 = 0.08125`. Passing `0.08125` as vLLM-Omni's `lora_scale`
    yields `0.08125 × 8 / 128 ≈ 0.005` — 1/16 of the intended strength. An
    8-step distilled sampler running at 1/16 adapter strength produces blurred
    output. Pass `1.3`, the same number the reference uses. See the
    [Turbo LoRA table](https://github.com/vllm-project/vllm-omni/blob/main/recipes/MiniMaxAI/MiniMax-H3.md#turbo-lora)
    for the declared `alpha` of every published artifact.

### MiniMax-H3 FL2VA on Ascend 910B2

On Ascend 910B2, runtime LoRA expansion for the standard unquantized BF16 FL2VA
transformer (DiT tensor parallel size 1) is row-tiled automatically for 4,256 and
4,312 flattened rows. Pass `--additional-config '{"minimax_h3_npu_lora_expand": false}'`
to `vllm serve` to restore the original single `addmm`. Passing `true` widens tiling to
4,096-6,144 rows that are divisible by 8; every other row count still uses the single
`addmm`. Tiling also needs output slice widths of 5,376, 7,168 or 14,336 and a physical
shrink buffer of 128 columns, which a smaller adapter can reach by occupying a slot
allocated for a larger rank. Other shapes, compiled execution, epilogue-scaled
projections and fused adapters keep the existing path; a request scale folded into B
stays eligible, because MiniMax-H3 does not set `diffusion_lora_scale_in_epilogue`.
Tiling can change BF16 rounding; verify output quality on your workload.

## Quick Start

### Offline Inference

#### PEFT backend: pre-loaded LoRA

Load a PEFT-format LoRA adapter at initialization. The adapter is pre-loaded into the cache and can be activated per request:

```python
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.lora.request import LoRARequest

lora_path = "/path/to/lora_adapter"

omni = Omni(
    model="stabilityai/stable-diffusion-3.5-medium",
    lora_path=lora_path,
    lora_backend="peft",  # default, can be omitted
)

lora_request = LoRARequest(
    lora_name="preloaded",
    lora_int_id=1,
    lora_path=lora_path
)

outputs = omni.generate(
    "A piece of cheesecake",
    OmniDiffusionSamplingParams(
        lora_request=lora_request,
        lora_scale=2.0,  # optional arg, default 1.0
    ),
)
```

#### PEFT backend: stacking multiple LoRAs in one request

A single request can activate several LoRA adapters at once, each with its own
scale. The adapters are composed into a single adapter whose per-layer rank is
the sum of the individual ranks; the composed adapter is cached and activated
like any other adapter, and requests with different LoRA combinations (or
different scales) are scheduled into separate batches.

Constraints:

- The rank of one adapter, and the summed rank of stacked adapters, must not
  exceed **1024** per layer. Two or three typical LoRAs (rank 4-64) fit
  comfortably. Per-layer LoRA buffers are allocated at the largest rank seen so
  far, rounded up to 1, 8, 16, 32, 64, 128, 256, 320, 512, 768 or 1024, so one
  high-rank adapter raises the memory every wrapped layer reserves.
- Adapters with a scale of approximately 0 are skipped.
- Packed-projection stacking requires a compatible loader and packed-module mapping; MiniMax-H3 supports its fused QKV and MLP projections.
- MiniMax-H3 accepts ordinary adapter stacks and at most one compatible Turbo adapter. Native distilled adapters such as FlashGen and PDD acceleration adapters cannot be composed with other adapters.
- FastH3 Omni accepts ordinary adapters with independent scales, including under distributed layerwise offload; Turbo and native distilled adapters remain unsupported with this checkpoint.

Offline: pass a list of `LoRARequest` objects together with a matching list of
scales:

```python
outputs = omni.generate(
    prompt="A piece of cheesecake",
    lora_request=[lora_request_a, lora_request_b],
    lora_scale=[0.8, 0.6],
)
```

Online: the `lora` request field accepts an array of objects instead of a
single object (a single object remains valid):

```json
"lora": [
  {"name": "style", "local_path": "/path/to/style.safetensors", "scale": 0.8, "int_id": 1},
  {"name": "character", "local_path": "/path/to/character.safetensors", "scale": 0.6, "int_id": 2}
]
```

`int_id` is optional; when omitted it is derived from `local_path`.

#### Distill backend: fuse distilled LoRA at init

For distilled few-step LoRAs, pass `lora_backend="distill"` together with one or more concrete `.safetensors` files. The weights are fused into the base model once at init; subsequent `generate()` calls do not need a `LoRARequest`.

For Qwen-Image pipelines, single-file `lora_A`/`lora_B` weights may include the `.default` adapter suffix (for example `<module>.lora_A.default.weight`). Bias deltas are named `<module>.bias` and do not use the `.default` suffix. Both may omit the `transformer.` prefix. These names are normalized before fusion. If no weights match the transformer, loading raises an error instead of registering the adapter as fused.

With tensor parallelism, the fusion loader selects each rank's portion of the
adapter delta to match the base linear weights. Packed QKV and merged column
projections are split per projection before being packed for each rank.
Replicated weights and row-parallel biases keep the full delta. Unloading an
adapter uses the same partitioning.

##### Supported pipelines

For Qwen-Image and Wan pipelines, the distill backend calls `pipeline.load_lora_weights(...)` during worker initialization.

For Diffusers-format Wan adapters, each pair of `lora_A.weight` and `lora_B.weight`
must have the same floating-point dtype in the checkpoint, regardless of the scale.
A layer's finite, scalar `.alpha` scales its weight update
and any matching `lora_B.bias` by `alpha / rank`. Standalone bias deltas are independent.
Layers without `.alpha` use a scale of 1. The loader checks the shapes of all active
adapters before fusion. For files with a non-unit Diffusers scale, it also checks the fused
values in the target precision before updating either transformer.

| Pipeline | Supported distilled LoRA repo | Notes |
| ---------- | -------------------------------- | ------- |
| `QwenImagePipeline` | `lightx2v/Qwen-Image-2512-Lightning` | Used with Qwen-Image-2512 Lightning-style few-step inference. |
| `Wan22Pipeline` | `lightx2v/Wan2.1-Distill-Loras`, `lightx2v/Wan2.2-Distill-Loras` | Wan2.1 uses one LoRA file. For dual-transformer Wan2.2 MoE, pass high-noise then low-noise LoRA files. |
| `Wan22I2VPipeline` | `lightx2v/Wan2.2-Distill-Loras` | For dual-transformer Wan2.2 MoE, pass high-noise then low-noise LoRA files. |

Other diffusion pipelines are not currently listed as supporting distilled LoRA. Use the PEFT backend for request-time adapters, or bake converted weights into a local Diffusers directory before serving.

Single-file example (Qwen-Image-Lightning):

```python
from vllm_omni import Omni

omni = Omni(
    model="Qwen/Qwen-Image-2512",
    lora_path="/path/to/Qwen-Image-2512-Lightning.safetensors",
    lora_backend="distill",
)

outputs = omni.generate("A piece of cheesecake")
```

Multi-file example (Wan2.2 MoE, high + low noise):

```python
from vllm_omni import Omni

omni = Omni(
    model="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    lora_path=[
        "/path/to/wan2.2_high_noise_lora.safetensors",   # -> transformer
        "/path/to/wan2.2_low_noise_lora.safetensors",    # -> transformer_2
    ],
    lora_backend="distill",
)
```

The CLI examples under `examples/offline_inference/` accept the same flags, e.g.:

```bash
python examples/offline_inference/text_to_video/text_to_video.py \
  --model Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --lora-backend distill \
  --lora-path /path/to/high.safetensors /path/to/low.safetensors \
  --prompt "A cat playing with yarn"
```

##### Online serving

Distilled LoRAs can also be fused when an online diffusion server starts. The
adapter remains active for the lifetime of that server, so requests do not pass
a per-request `lora` field.

```bash
vllm serve Qwen/Qwen-Image-2512 \
  --omni \
  --port 8091 \
  --lora-backend distill \
  --lora-path /path/to/Qwen-Image-2512-Lightning-4steps.safetensors
```

Then send a normal generation request with the sampling settings expected by
the distilled checkpoint:

```bash
curl -s http://localhost:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "A Chinese female college student, around 20 years old, with a very short haircut that conveys a gentle, artistic vibe. Her hair naturally falls to partially cover her cheeks, projecting a tomboyish yet charming demeanor. She has cool-toned fair skin and delicate features, with a slightly shy yet subtly confident expression—her mouth crooked in a playful, youthful smirk. She wears an off-shoulder top, revealing one shoulder, with a well-proportioned figure. The image is framed as a close-up selfie: she dominates the foreground, while the background clearly shows her dormitory—a neatly made bed with white linens on the top bunk, a tidy study desk with organized stationery, and wooden cabinets and drawers. The photo is captured on a smartphone under soft, even ambient lighting, with natural tones, high clarity, and a bright, lively atmosphere full of youthful, everyday energy."}
    ],
    "extra_body": {
      "height": 1024,
      "width": 1024,
      "num_inference_steps": 4,
      "true_cfg_scale": 1.0,
      "seed": 42
    }
  }' | jq -r '.choices[0].message.content[0].image_url.url' | cut -d',' -f2 | base64 -d > qwen_image_distill_lora_output.png
```

For Wan2.2 MoE serving, pass the high-noise checkpoint first and the low-noise
checkpoint second to `--lora-path`.

!!! note "Server-side Path Requirement"
    The LoRA adapter path (`local_path`) must be readable on the **server** machine. If your client and server are on different machines, ensure the LoRA adapter is accessible via a shared mount or copied to the server.

## Wan2.2 LightX2V Offline Assembly

This workflow is LoRA-adjacent: it uses external LightX2V conversion plus
`Wan2.2-Distill-Loras` to bake converted Wan2.2 I2V checkpoints into a local
Diffusers directory, instead of loading LoRA adapters at runtime.

### Required assets

- Base model: `Wan-AI/Wan2.2-I2V-A14B`
- Diffusers skeleton: `Wan-AI/Wan2.2-I2V-A14B-Diffusers`
- Optional external converter from the LightX2V project (not shipped in this repository)
- Optional LoRA weights: `lightx2v/Wan2.2-Distill-Loras`

### Step 1: Optional - convert high/low-noise DiT weights with LightX2V

Install or clone LightX2V from the upstream repository
(`https://github.com/ModelTC/LightX2V`). After cloning, the converter used
below is available at `<lightx2v_root>/tools/convert/converter.py`.

```bash
python /path/to/lightx2v/tools/convert/converter.py \
  --source /path/to/Wan2.2-I2V-A14B/high_noise_model \
  --output /tmp/wan22_lightx2v/high_noise_out \
  --output_ext .safetensors \
  --output_name diffusion_pytorch_model \
  --model_type wan_dit \
  --direction forward \
  --lora_path /path/to/wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors \
  --lora_key_convert auto \
  --single_file

python /path/to/lightx2v/tools/convert/converter.py \
  --source /path/to/Wan2.2-I2V-A14B/low_noise_model \
  --output /tmp/wan22_lightx2v/low_noise_out \
  --output_ext .safetensors \
  --output_name diffusion_pytorch_model \
  --model_type wan_dit \
  --direction forward \
  --lora_path /path/to/wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors \
  --lora_key_convert auto \
  --single_file
```

If you are not using LightX2V, skip this step and either keep the original
Diffusers weights from the skeleton or point Step 2 at any other converted
`transformer/` and `transformer_2/` checkpoints.

### Step 2: Assemble a final Diffusers-style directory

```bash
python tools/wan22/assemble_wan22_i2v_diffusers.py \
  --diffusers-skeleton /path/to/Wan2.2-I2V-A14B-Diffusers \
  --transformer-weight /tmp/wan22_lightx2v/high_noise_out \
  --transformer-2-weight /tmp/wan22_lightx2v/low_noise_out \
  --output-dir /path/to/Wan2.2-I2V-A14B-Custom-Diffusers \
  --asset-mode symlink \
  --overwrite
```

`--transformer-weight` and `--transformer-2-weight` are optional. If you omit
them, the tool keeps the original weights from the Diffusers skeleton.

### Step 3: Run offline inference

```bash
python examples/offline_inference/image_to_video/image_to_video.py \
  --model /path/to/Wan2.2-I2V-A14B-Custom-Diffusers \
  --image /path/to/input.jpg \
  --prompt "A cat playing with yarn" \
  --num-frames 81 \
  --num-inference-steps 4 \
  --tensor-parallel-size 4 \
  --height 480 \
  --width 832 \
  --flow-shift 12 \
  --sample-solver euler \
  --guidance-scale 1.0 \
  --guidance-scale-high 1.0 \
  --boundary-ratio 0.875
```

Notes:

- This route avoids runtime LoRA loading changes in vLLM-Omni when you choose to bake converted weights into a local Diffusers directory.
- Output quality and speed depend on the replacement checkpoints and sampling params you choose.
- If you only need to fuse distilled LoRAs into a Wan2.2 checkpoint at load time (without the full LightX2V convert + assemble pipeline), you can instead pass them directly via `--lora-backend distill --lora-path <high>.safetensors <low>.safetensors`. See the [Distill backend](#distill-backend-fuse-distilled-lora-at-init) section above.

## MiniMax-H3 adapter-declared schedules

MiniMax-H3 counts `num_inference_steps` as denoising updates: requesting `8`
produces eight updates using nine sigma boundaries, including the terminal zero.
Earlier uniform-schedule requests counted boundaries instead; to reproduce an
old N-point schedule, request N-1 steps. This also changes Turbo requests from
`5`/`9` to `4`/`8`, preserving their sampling grids. Checkpoint-pinned and native
LoRA schedules already count updates and are unchanged.

MiniMax-H3 supports the following few-step mechanisms:

- **Checkpoint-pinned schedule**: a merged release writes `base_schedule` into
  `model_index.json`. Requests must pass `num_inference_steps` as the interval
  count (for example `4` for `[1.0, 0.7, 0.4, 0.15, 0.0]`).
- **Runtime Turbo LoRA**: each LightX2V Turbo artifact carries its own contract,
  read from its filename. A four-step artifact requests `num_inference_steps=4`
  and an eight-step one requests `8`; the scheduler adds the terminal sigma
  boundary. The 768p retrains enforce `flow_shift=6` and the
  544p artifacts `flow_shift=12`. `audio_flow_shift=3` across the family. A
  request that does not match the loaded artifact is rejected by name. Alpha
  comes from the artifact's metadata, or 8 when it declares none. `ref2v`
  artifacts require `--task-type ref2va`; `fl2v` artifacts serve T2VA and FL2VA.
  The ComfyUI exports use a fused-QKV layout and are not supported.
- **Runtime native LoRA**: FlashGen-style artifacts declare
  `key_format=minimax-h3-native` and embed `base_schedule` in safetensors
  metadata. When active, the adapter schedule overrides the base checkpoint and
  requests must use the interval-count contract (`num_inference_steps=4`).
  Request-mode generation may omit the field and take the count from the adapter
  schedule; step execution requires it explicitly, because the step scheduler
  derives the total step count from the request before the adapter schedule is
  known.
- **Pika H3 Flex adapter**: the `ref2va/` or `fl2va/` directory of
  [Pika-Labs/Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex)
  (`manifest.json` next to `adapter.safetensors`), given as the only
  `--lora-path` of a server started with the same `--task-type`, becomes the
  server's fixed startup adapter at scale 1 and brings its own re-noising
  sampler. `ref2va/` serves Ref2VA requests and `fl2va/` T2VA requests.
  Requests run six transformer forwards and may send `num_inference_steps=6`
  or omit it. The
  adapter runs only as a runtime LoRA: `merged` and `startup-merge`
  application, model-level CPU offload, layerwise offload and request-level
  LoRAs are refused. See the
  [MiniMax-H3 recipe](gh-file:recipes/MiniMaxAI/MiniMax-H3.md#pika-h3-flex-six-step-adapter).

FlashGen native adapters support `--lora-application runtime` (the default)
and `startup-merge`.
The loader rejects `merged` application before reading adapter tensors,
because a globally merged policy does not select the adapter-declared schedule
or validate its request contract. Native adapters cannot be stacked with other
active adapters, including cold-loaded sources that are used transiently
for composition without entering the adapter cache.

Native v2 FL2VA/Ref2VA exports require scale 1.0, `flow_shift=12`
and `audio_flow_shift=3`. Set the scale in the request for runtime adapters
or through `--lora-scale` for startup fusion. A zero scale disables the adapter
and its sampling constraints. See the [MiniMax-H3 recipe](gh-file:recipes/MiniMaxAI/MiniMax-H3.md#flashgen-native-lora)
for base partitions and the validated conditioning scope.

Native artifacts also declare `qkv_layout=grouped`. The H3 loader reorders fused
`qkv_proj` LoRA rows with the same `_reorder_grouped_qkv_to_qkv` helper used for
base-weight loading, then binds the packed Q/K/V slices through the PEFT
manager.

Both runtime adapters run with distributed layerwise offload in request-mode
generation, where the manager keeps the LoRA A/B buffers resident on the compute
device while DLO streams the base blocks. MiniMax-H3 step execution still
rejects DLO, so `--step-execution` cannot be combined with
`--enable-distributed-layerwise-offload`. Model-level CPU offload and standard
layerwise offload are rejected in every mode, because the dynamic LoRA tensors
are neither parameters nor registered buffers and therefore do not participate
in those weight lifecycles.

## See Also

- [Text-to-Image Offline Example](../examples/offline_inference/text_to_image.md#lora) - Complete offline LoRA example
- [Text-to-Image Online Example](../examples/online_serving/text_to_image.md#lora) - Complete online LoRA example
