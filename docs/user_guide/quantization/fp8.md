# FP8 Quantization

## Overview

FP8 quantization converts BF16/FP16 weights to FP8 at model load time. Online
activation scaling is the default and does not require calibration. Static
activation scaling is supported when calibrated scale information is available.
For ModelOpt-produced pre-quantized checkpoints, see
[ModelOpt Quantization](modelopt.md).

Some architectures can quantize all linear layers. Others have
quality-sensitive layers that should stay in BF16 through `ignored_layers`.
Image-stream MLPs (`img_mlp`) are a common sensitive target because denoising
latent ranges shift across timesteps and small per-layer errors can compound
in deep DiT blocks.

### MAGI-2 routed experts

On the original BF16 release, `--diffusion-quantization-config
'{"transformer":{"method":"fp8"}}'` enables weight-only FP8. The loader
slices the local experts first and converts `W_gate_up` and `W_down` to
E4M3 with one FP32 scale per output row. The native CUDA path applies
those scales to the selected expert weights before BF16 matrix multiplication.
Activations stay BF16. Routers, dense projections, the text encoder and codecs retain
their original precision. The 36 expert layers occupy 432 GiB of E4M3
weights plus 2.53 GiB of scales globally, down from 864 GiB of BF16
weights. These figures exclude dense layers and working memory.

Rank-local distributed layerwise offload uses CPU conversion and keeps
the resulting banks and scales in host memory. With SP and HSDP, choose
`--hsdp-weight-load-strategy full`. The pre-sharded loader needs the
checkpoint and runtime dtypes to match. No calibration file,
`ignored_layers` or block-size override is used for this model.

On MUSA, MAGI-2 also supports the serialized W8A8-FP8 (Block-128)
checkpoint; attention QKV/output projections and routed experts run the
W8A8-FP8 (Block-128) path, while dense MLP and other 2D MoE projections use
reference block-128 dequantization. See the
[MUSA recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-MUSA-MTTS5000.md#w8a8-fp8-block-128).

#### Serialized per-row FP8 on CUDA

For MAGI-2 Base, convert the routed experts once to skip reading and
quantizing their BF16 weights at each startup. Keep both `W_gate_up` and
`W_down` in global head-major order. Each E4M3FN bank has a matching
`W_gate_up_scale` or `W_down_scale` tensor of shape `bank.shape[:-1]` with
one positive, finite FP32 multiplier per output row.

Run this conversion from the directory containing `MAGI-2/`. It writes
one shard at a time to a new `base/`, preserving all other indexed tensors.
For a bitwise comparison, match the device used for online conversion.
For GPU-resident loading, set `device = "cuda"` in the example below.
Keep `device = "cpu"` for CPU-staged offload. The two devices can round
row scales differently. Loading preserves the saved bytes.

```python
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from vllm_omni.diffusion.models.magi2.weight_loading import load_fp8_bank

device = "cpu"
src, dst = Path("MAGI-2/base"), Path("MAGI-2-FP8/base")
dst.mkdir(parents=True)
index = "model.safetensors.index.json"
data = json.loads((src / index).read_text())
weights = data["weight_map"]
total = 0
for shard in sorted(set(weights.values())):
    tensors = load_file(src / shard)
    for name in list(tensors):
        if name.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down")):
            bank = torch.empty_like(tensors[name], dtype=torch.float8_e4m3fn)
            scale = torch.empty(bank.shape[:-1], dtype=torch.float32)
            for start in range(0, len(bank), 2):
                rows = slice(start, start + 2)
                q = torch.empty_like(bank[rows], device=device)
                s = torch.empty_like(scale[rows], device=device)
                load_fp8_bank(q, s, tensors[name][rows])
                bank[rows].copy_(q)
                scale[rows].copy_(s)
            tensors[name] = bank
            tensors[name + "_scale"] = scale
            weights[name + "_scale"] = shard
    save_file(tensors, dst / shard)
    total += sum(t.nbytes for t in tensors.values())
data.setdefault("metadata", {})["total_size"] = total
(dst / index).write_text(json.dumps(data, indent=2))
shutil.copy2(src / "audio_latent_stats.safetensors", dst)
```

Copy or link the unchanged `text_encoder/`, `turbo_vae/`, `vae/` and
`ear_vae/` directories into `MAGI-2-FP8/`. Serve that directory with
`--diffusion-quantization-config '{"method":"fp8","is_checkpoint_fp8_serialized":true}'`.
Use native CUDA W8A16 without a block size. FlashInfer W8A8 and MUSA
Block-128 use different formats.

With distributed layerwise offload, set `--dlo-no-use-allgather`. The
ordinary loader validates and copies each rank's expert rows and scales to
host memory. Budget RAM for those tensors. This path does not use direct
checkpoint mmap for staging.

## Hardware Support

| Device | Support |
| -------- | --------- |
| NVIDIA Blackwell GPU (SM 100+) | ✅ |
| NVIDIA Ada/Hopper GPU (SM 89+) | ✅ |
| NVIDIA Ampere GPU (SM 80+) | ✅ |
| AMD ROCm | ✅ ([configurable online blocks](rocm_online_fp8.md) are available for quality-sensitive models) |
| Intel XPU | ⭕ |
| Ascend NPU | ❌ |

Legend: `✅` supported, `❌` unsupported, `⭕` not verified in this
guide. FP8 on Ampere may use a weight-only path where available.

### Online blockwise FP8

The upstream `fp8_per_block` method is also available through Omni's
quantization factory. It quantizes checkpoint weights in 128×128 blocks and
uses dynamic activation scales for groups of 128 elements. For DiT-only
quantization, use:

```bash
vllm serve <model> --omni \
  --diffusion-quantization-config '{"transformer":{"method":"fp8_per_block"}}'
```

The Python equivalent is
`quantization_config={"transformer": {"method": "fp8_per_block"}}` when
constructing `Omni`. Kernel availability depends on the installed vLLM runtime
and GPU. This path reuses vLLM's online blockwise FP8 implementation; it does
not require the CUDA MXFP8 adapter. MXFP8 uses a different scaling format and
is selected with `mxfp8`.

For the separate ROCm-specific `online_block_size` option, which exposes
32/64/128-element groups through the `fp8` method, see
[Online FP8 Block Scaling](rocm_online_fp8.md).

### Faster FP8 GEMM on Blackwell (quack)

On Blackwell (SM 100+), vLLM runs FP8 linears through the FlashInfer kernel, which
applies the bias as a separate kernel after the GEMM. On the small GEMMs in video
DiTs this bias add is a significant overhead. Installing the optional `quack` kernel
lets vLLM-Omni fuse `alpha * (A @ B) + bias` into a single CuteDSL GEMM, recovering
that overhead (e.g. HunyuanVideo-1.5 FP8 goes from slower-than-BF16 to faster).

```bash
# CUDA 12.9
pip install vllm-omni[quack]

# CUDA 13.x
pip install 'quack-kernels[cu13]' --extra-index-url https://download.pytorch.org/whl/cu130
```

It is enabled automatically once installed (no flag needed) and is **datacenter
Blackwell only** (`sm_100` / `sm_101` / `sm_103`, compute capability `10.x`, e.g.
B200): quack's CuteDSL GEMM uses the 5th-gen `tcgen05` tensor-core MMA, which exists
only on those parts. On Hopper/Ada the CUTLASS FP8 kernel already fuses bias, and on
workstation/consumer Blackwell (`sm_120` / `sm_121`, compute capability `12.x`, e.g.
RTX PRO 6000 / RTX 50-series) `tcgen05` is absent — so quack is **not** auto-enabled
there and FlashInfer's native FP8 path is used instead. Set
`VLLM_OMNI_USE_QUACK_FP8=1` to force quack on, or `VLLM_OMNI_USE_QUACK_FP8=0` to force
the FlashInfer path. If `quack-kernels` is not installed, FP8 still works — it just
keeps the unfused FlashInfer path.

#### Compile cache and warmup

quack JIT-compiles its kernel once per distinct GEMM shape (tens of seconds, longer
the first time across all autotuned configs). The compiled `.o` files are cached on
disk and reused on later runs, so this is a one-time cost — **not** per request.

vLLM-Omni points that cache at `~/.cache/vllm_omni/quack` (override with
`QUACK_CACHE_DIR`) instead of quack's default under `/tmp`, so it survives restarts.
In containers, set `QUACK_CACHE_DIR` to a mounted/persistent path — or bake it into
the image — so the first cold start does not recompile. The engine's startup dummy
run exercises the kernels, but new shapes, layouts, dtypes, or bias settings may
still need compilation or tuning. The warmup helper uses inference mode and
transposed weights without bias. Daemon workers compile candidates in-process
while retaining autotuning and caching.

Scale validation and Quack/FlashInfer dispatch run inside a PyTorch custom op.
This keeps layer-specific scale addresses and validation-cache updates out of
Dynamo tracing without introducing a graph break. Unpopulated scales and Quack
failures still fall back to FlashInfer at runtime. CUDA graph capture additionally
requires warming the dispatch with populated scales; Python validation and
dispatch do not rerun during CUDA graph replay.

To pre-warm specific shapes (e.g. at image build time):

```python
from vllm_omni.quantization.quack_fp8 import warmup_quack_fp8
# (M, K, N) per linear; M = number of tokens for your resolution/frame count
warmup_quack_fp8([(14040, 2048, 6144), (14040, 2048, 2048)])
```

> The PyPI package is `quack-kernels` (imported as `quack`); plain `pip install
> quack` is an unrelated statistics library. Requires CUDA 12.9+ and Python 3.12.

### FlashInfer autotune for diffusion stages

On SM100+ vLLM runs some quantized linears through FlashInfer: MXFP8 linears
(`FlashInferCutedslMxfp8LinearKernel`, e.g. AutoRound MXFP8 checkpoints) and FP8
linears with per-tensor activation scales (`FlashInferFP8ScaledMMLinearKernel`).
FlashInfer picks their GEMM tactic by heuristic unless it is autotuned, and vLLM
autotunes FlashInfer only in its LLM worker warm-up. Diffusion stages therefore
autotune FlashInfer themselves, by default on CUDA SM100+ with FlashInfer
installed (on SM90 FlashInfer's heuristic already matches the tuned tactic).
Online `--quantization fp8` is not affected: it uses dynamic per-token
activation scales on CUTLASS, so nothing is tuned.

```bash
vllm serve <mxfp8-checkpoint> --omni                                  # SM100+: on by default
vllm serve <mxfp8-checkpoint> --omni --no-diffusion-flashinfer-autotune  # off
vllm serve <mxfp8-checkpoint> --omni --diffusion-flashinfer-autotune     # force on (e.g. SM90)
```

On one B200, Wan2.2-T2V-A14B MXFP8 (832x480, 81 frames, 40 steps) went from
112 s to 95 s per request with identical output.

The first forward of each new batch runs under FlashInfer's autotune context,
which profiles the GEMM shapes it has not seen; with step execution that covers
every step of the requests in that batch, since prefill and decode differ. That
forward is slower, so send a warm-up request at the measured shape and batch
size before timing. A batch is identified by the scheduler's
batch-compatibility key of each request it batches -- output size, frame count,
outputs per prompt, CFG, LoRA and the pipeline's own condition key (for example
Qwen-Image-2.1's reference-image sizes) -- so two requests of one shape count
as a new batch after a single one, and a new reference-image geometry is tuned
again. Rows that depend on the prompt text are not covered: text embeddings are
padded to the longest prompt in the batch, so no request predicts them at
admission, and those GEMMs keep FlashInfer's heuristic tactic. A request that
fails or is cancelled part way through leaves its batch untuned, so a retry
tunes the steps it never reached. Later requests
run in FlashInfer's normal mode and use the tuned tactics: tune mode is not kept
on, because it adds host time to every FlashInfer call even when the tactic is
cached. Tactics are cached per rank under
`$VLLM_CACHE_ROOT/flashinfer_autotune/diffusion/<key>/rank<N>.json`, keyed on the
model, quantization, dtype and parallel layout, and are reused after a restart.
A tactic is only valid for the GPU and library versions it was tuned on;
FlashInfer rejects such a file and will not overwrite it, so the worker then
writes `rank<N>.env-<fingerprint>.json` next to it instead of re-tuning on every
start.
Captured CUDA graphs are compatible: their eager warm-up runs before capture, so
the capture only sees cached tactics. The flag is a no-op off CUDA or without
FlashInfer.

## Model Type Support

### Diffusion Models

| Model | HF models | Online | Pre-calibrated | Recommendation | `ignored_layers` | Text-Encoder quantization |
| ------- | ----------- | :-------: | :------: | ---------------- | ------------------ | ------------------ |
| Qwen-Image | `Qwen/Qwen-Image`, `Qwen/Qwen-Image-2512` | Yes | Yes | Skip sensitive image-stream MLPs when quality regresses | `img_mlp` | |
| Qwen-Image-2.1 | `Qwen/Qwen-Image-2.1` | Yes | Not validated | Skip image-stream MLPs for best fidelity; all-layer FP8 is loadable. On H200 (1024×1024, teapot prompt) DiT FP8-all is ~30.4 GB / 6.06 s vs BF16 ~36.9 GB / 7.34 s (~33 dB vs BF16). Text encoder FP8 covers the language model only — the vision tower and LM head stay BF16 | `img_mlp` | ✅︎ (language model only) |
| Wan2.2 | Wan2.2 diffusion pipelines | Not validated | Not validated | Validate against BF16 before documenting as supported | TBD | |
| LTX-2 | `Lightricks/LTX-2` | Yes | Not validated | Transformer only; use dynamic phase LoRA for ordinary two-stage | None | |
| LTX-2.3 | `diffusers/LTX-2.3-Diffusers`, `diffusers/LTX-2.3-Distilled-Diffusers` | Yes | Not validated | Transformer only; use dynamic phase LoRA for ordinary two-stage | None | |
| Z-Image | `Tongyi-MAI/Z-Image-Turbo` | Yes | Yes | Use the checked-in quality-test exclusions; ROCm additionally uses `online_block_size=64` | See the quality configuration | ✅︎ |
| FLUX.1 | `black-forest-labs/FLUX.1-dev`, `black-forest-labs/FLUX.1-schnell` | Yes | Yes | All layers | None | ✅︎ |
| FLUX.2-dev | `black-forest-labs/FLUX.2-dev` | Yes | Not validated | All layers | None | ✅︎ |
| FLUX.2-klein | `black-forest-labs/FLUX.2-klein-4B` | Yes | Yes | All layers | None | |
| HunyuanImage-3.0 | `tencent/HunyuanImage-3.0`, `tencent/HunyuanImage-3.0-Instruct` | Yes | Yes | All layers; use the Hunyuan deploy config for multi-stage runs | None | |
| HunyuanVideo-1.5 | `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v`, `720p_t2v`, `480p_i2v` | Yes | Yes | All layers | None | |
| Cosmos3 | `nvidia/Cosmos3-Nano`, `nvidia/Cosmos3-Super` | Yes | Not validated | All layers | None | |
| DreamZero | `GEAR-Dreams/DreamZero-DROID` | Yes (measured on ROCm gfx950 only; against BF16 over 141 decoded frames with `step_cache` off: PSNR 23.3 dB, MAE 7.2, SSIM 0.89, which passes the smoke thresholds in the quantization overview but misses the stricter target) | Not validated | Component key `transformer`. Quantizes the DiT blocks' `self_attn.qkv`/`o`, `cross_attn.q`/`k`/`v`/`o`/`k_img`/`v_img` and `ffn.0`/`ffn.2`; `img_emb` and plain `nn.Linear` projections stay in checkpoint precision | None | |
| MAGI-2 | [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) | W8A16 | No | Routed expert banks only, validate output against BF16 before rollout | None | No |
| MiniMax-H3 | `MiniMaxAI/MiniMax-H3` (`FL2VA` / `Ref2VA`) | Yes | Not validated | `quantization="fp8"` quantizes eligible DiT and text-encoder linears; mixed-precision input/output heads stay FP32 | None | ✅︎ |
| MiniMax-H3-Image | `MiniMaxAI/MiniMax-H3-Image` (`t2i` / `edit`) | Yes | Not validated | DiT linears only; fused PDD heads stay FP32 and the text encoder stays BF16. On 4× RTX PRO 6000 (USP 4) median latency drops 16–20%; edits stay close to BF16 (~32 dB) while t2i layouts can shift (16–19 dB), so validate output quality before enabling | None | |
| SenseNova-U1.5 | `sensenova/SenseNova-U1.5-8B-MoT` | Yes | Not validated | UND/GEN language-model linears only | None | |

### Multi-Stage Omni/TTS Model (Qwen3-Omni, Qwen3-TTS)

| Model      | Scope                        | Format                                   | Status                              |
| ---------- | ---------------------------- | ---------------------------------------- | ----------------------------------- |
| Qwen3-Omni | Thinker language-model stage | [ModelOpt](modelopt.md) `quant_algo=FP8` | Tested for thinker memory reduction |
| Qwen3-TTS  | TTS language-model stage     | Checkpoint config                        | Not validated                       |

Audio encoder, vision encoder, talker, and code2wav stay in BF16 unless a
model-specific guide says otherwise.

### Multi-Stage Diffusion Model (BAGEL, GLM-Image, MammothModa2)

| Model        | Scope                                    | Status               | Notes                                                                           |
| ------------ | ---------------------------------------- | -------------------- | ------------------------------------------------------------------------------- |
| BAGEL        | Stage-specific transformer or DiT module | Not validated        | Route FP8 to the intended stage before enabling                                 |
| GLM-Image    | Stage-specific transformer or DiT module | Not validated        | Validate quality against BF16 baseline                                          |
| MammothModa2 | DiT stage (`stage_id: 1`) only           | Validated online FP8 | Use `quantization: fp8` on stage 1; run the AR stage in BF16                    |

## Configuration

Python API:

```python
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(model="<your-model>", quantization="fp8")

omni_with_skips = Omni(
    model="<your-model>",
    quantization_config={
        "method": "fp8",
        "ignored_layers": ["img_mlp"],
    },
)

outputs = omni.generate(
    "A cat sitting on a windowsill",
    OmniDiffusionSamplingParams(num_inference_steps=50),
)
```

### Global and per-component scope

A plain, global quantization configuration is passed unchanged to every
quantization-aware component constructed by a pipeline. This includes an
eligible encoder when that encoder is implemented with vLLM quantizable
layers; it does not rewrite arbitrary `torch.nn` modules. A structured
component map is the only way to narrow that scope. Pipeline integrations that
do not yet expose an encoder through the quantization factory remain DiT-only.

For a pipeline that exposes both a transformer and a quantization-aware text
encoder, the scope is:

| Configuration | Transformer | Text encoder | Components without supported quantizable layers |
| --------------- | ------------- | -------------- | ------------------------------------------------- |
| `quantization="fp8"` | FP8 | FP8 | checkpoint precision |
| `{"transformer": {"method": "fp8"}}` | FP8 | checkpoint precision | checkpoint precision |
| `{"text_encoder": {"method": "fp8"}}` | checkpoint precision | FP8 | checkpoint precision |

Use `quantization_config` for component-selective Python configuration. For
example, quantize only the text decoder:

```python
omni = Omni(
    model="<your-model>",
    quantization_config={"text_encoder": {"method": "fp8"}},
)
```

Component keys are runtime prefixes exposed by the pipeline integration; common
keys include `transformer` and `text_encoder`. Entries may be combined, and
`ignored_layers` can keep named eligible layers in checkpoint precision. Check
the model recipe for supported components and their runtime prefixes.

CLI:

```bash
python text_to_image.py --model <your-model> --quantization fp8
python text_to_image.py --model <your-model> --quantization fp8 --ignored-layers "img_mlp"
vllm serve <your-model> --omni --quantization fp8
```

### Distributed layerwise offload

Per-tensor online FP8 linears can be combined with DLO's default AllGather path:

```bash
vllm serve <your-model> \
  --omni \
  --quantization fp8 \
  --enable-distributed-layerwise-offload
```

Direct checkpoint mmap is not used for this combination. Each rank runs the
ordinary loader to create the final FP8 weights and scales before DLO shards
them, so startup temporarily materializes the complete FP8 model in host memory
on every rank. Runtime DLO host residency is sharded normally. Use
`--dlo-no-use-allgather` when the synchronized AllGather request-wave contract
does not fit the workload.

This DLO path supports per-tensor online FP8 only. Configurable
`online_block_size` layouts fail closed for DLO AllGather and HSDP until their
weight and scale sharding contracts are qualified.

## Parameters

| Parameter | Type | Default | Description |
| ----------- | ------ | --------- | ------------- |
| `method` | str | - | Quantization method (`"fp8"`) |
| `ignored_layers` | list[str] | `[]` | Layer name patterns to keep in BF16 |
| `activation_scheme` | str | `"dynamic"` | `"dynamic"` selects online activation scaling, or `"static"` when scales are available |
| `weight_block_size` | list[int] \| None | `None` | Block size for block-wise weight quantization |
| `online_block_size` | int \| None | `None` | ROCm-only online weight/activation group size (`32`, `64`, or `128`); see [Online FP8 Block Scaling](rocm_online_fp8.md) |

The available `ignored_layers` names depend on the model architecture, for
example `to_qkv`, `to_out`, `img_mlp`, or `txt_mlp`.

An entry names a layer's **full prefix** by default, so a short module name
covers nothing on its own. A pipeline that documents short names as patterns
raises the match mode for its own components — Qwen-Image-2.1 does, which is
what makes `img_mlp` there stand for every block's `img_mlp.*` and keeps whole
subtrees such as the text encoder's vision tower out of FP8. Check the model
recipe before relying on a short name, and give the full prefix
(`transformer_blocks.3.attn.to_qkv`) for a model that does not document one.

## Validation and Notes

FP8 quantization can be combined with cache acceleration:

```python
omni = Omni(
    model="<your-model>",
    quantization="fp8",
    cache_backend="tea_cache",
    cache_config={"rel_l1_thresh": 0.2},
)
```

Compare generated outputs with a BF16 baseline before adding a new model to the
supported table. GLM-Image and Helios are not listed as FP8-supported diffusion
models until they have method-specific validation.
