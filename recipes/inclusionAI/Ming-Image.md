# Ming-Image 0.1 Design

> Text-to-image, image editing, and layer decomposition.

## Summary

- Vendor: inclusionAI
- Models: `inclusionAI/Ming-Image-0.1-Design` and `inclusionAI/Ming-Image-0.1-Design-Layer`
- Runtime: vLLM-Omni two-stage online serving
- API: OpenAI-compatible chat completions

## Architecture

Stage 0 uses a Qwen2.5-VL vision tower plus a 20-layer BailingMoeV2 language model.
It appends 256 learned image-query tokens and exports the final query states plus direct VLM states from layers 5, 12, and 20.
The query-token checkpoint is in the root sibling `mlp/` directory, so remote stage-0 materialization downloads both `mllm/` and `mlp/`.

Stage 1 projects those conditions through the checkpoint connector and runs a 30-layer Z-Image DiT with a Qwen-Image RGBA VAE.

For Design-Layer, the first returned image is the reconstructed composite and the remaining images are the requested layers.

## CUDA

### Environment

- OS: Linux
- Python: 3.10+
- CUDA: 13.0
- vLLM version: 0.29.0
- vLLM-Omni version or commit: 6daf5b30f
- 2x H100 80GB (1xH100 to be validated)

### Commands

```bash
MODEL=inclusionAI/Ming-Image-0.1-Design
vllm serve "$MODEL" --omni --deploy-config vllm_omni/deploy/ming_image.yaml --port 8091
```

For layer decomposition, set `MODEL` to `inclusionAI/Ming-Image-0.1-Design-Layer`.

### Attention Backend

On 2x H100, FlashAttention is the recommended default for both Design and Design-Layer.

This recommendation was measured on 2x H100 NVL 94GB with vLLM 0.31.0,
PyTorch 2.13.0+cu130, using 1024x1024 images, 12 steps and serial requests (`max_num_seqs: 1`, edge `max_inflight: 1`).

To select it explicitly:

```bash
vllm serve "$MODEL" --omni \
  --deploy-config vllm_omni/deploy/ming_image.yaml \
  --diffusion-attention-backend FLASH_ATTN \
  --port 8091
```

SageAttention (`SAGE_ATTN`) 2.2.0 can produce black or corrupted images ([#8660](https://github.com/vllm-project/vllm-omni/issues/8660)).
Use `FLASH_ATTN` as above or `TORCH_SDPA` with the default compilation settings instead.

## NPU

The Ascend profile runs one BF16 request at a time for `Ming-Image-0.1-Design`
text-to-image, with eager execution on both stages and `TORCH_SDPA` on the
diffusion stage. The validated A3 environment exposed two logical devices
(`Ascend910_9382`, 64 GiB HBM each) on one physical card, with Stage 0 on
device 0 (~52.1 GiB HBM) and Stage 1 on device 1 (~22.9 GiB HBM).

### Environment (Ascend A3)

- Image: `quay.io/ascend/vllm-omni:v0.34.0-a3` (Ubuntu 22.04.5 LTS, aarch64)
- CANN / driver: CANN 9.3.0, driver 25.5.0
- Stack: Python 3.12.13, PyTorch 2.10.0, torch-npu 2.10.0.post7, vLLM 0.34.0,
  Transformers 5.19.0, Diffusers 0.42.0, vLLM-Ascend `19c063b54`

In the A3 container, initialize CANN and ATB before starting the server:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
vllm serve inclusionAI/Ming-Image-0.1-Design --omni \
  --revision c57c49689d12ef7d4e24a170014f1dc43d3ce258 \
  --deploy-config vllm_omni/deploy/ming_image.yaml --port 8091
```

Use the text-to-image request below. For the serving smoke test, run:

```bash
pytest -s -v tests/e2e/online_serving/test_ming_image.py \
  -m 'full_model and npu and A3' --run-level full_model
```

Set `MING_IMAGE_TEST_MODEL` to use a local copy of the pinned checkpoint.

### Validation measurements

The prompt (`A clean editorial botanical poster`), revision, seed (`42`),
resolution (`1024x1024`), guidance scale (`1.0`), and 12 denoising steps
matched on both platforms. Each median covers three sequential requests after
one warmup.

> **Comparison caveat:** This table is a cross-platform reference check, not a
> pure hardware-only delta. The H100 NVL baseline ran co-located stages on a
> single GPU with vLLM 0.32.0 (`5917730a`) and a compatibility
> `model_index.json`; the Ascend A3 run used the default two-device
> `ming_image.yaml` profile on vLLM 0.34.0 with the native checkpoint layout.

| Median | H100 NVL (vLLM 0.32.0, 1x co-located) | Ascend A3 (vLLM 0.34.0, 2-device) |
| --- | ---: | ---: |
| Client end-to-end latency (s) | 3.083 | 4.169 |
| Stage 0 generation (ms) | 85.843 | 116.734 |
| Stage 1 generation (ms) | 2697.153 | 3806.727 |
| Stage 1 duration divided by 12 (ms, includes VAE and stage overhead) | 224.763 | 317.227 |

All four A3 requests produced byte-identical 1024x1024 RGBA PNG files (matching
earlier A3 validation byte for byte). Against the H100 NVL reference image, the
repository RGB image helpers measured SSIM 0.899985, PSNR 19.7015 dB, mean
absolute pixel difference 0.049394, and P99 0.545098 on the `[0, 1]` scale.
Current NPU coverage is limited to `Ming-Image-0.1-Design` text-to-image in
eager mode; image editing, Design-Layer, and stage-1 `torchair`/GE execution
remain follow-up work.

## Text-to-image

Note that a prompt refiner is expected to describe the prompts with details; we will refine with more example inputs soon.

```bash
curl -s http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inclusionAI/Ming-Image-0.1-Design",
    "messages": [{"role": "user", "content": "A clean editorial botanical poster"}],
    "modalities": ["image"],
    "extra_body": {
      "height": 1024, "width": 1024,
      "num_inference_steps": 12, "guidance_scale": 1.0, "seed": 42
    }
  }' \
  | jq -r '.choices[0].message.content[0].image_url.url | split(",")[1]' \
  | base64 -d > ming_design_smoke.png
```

## Image editing

Pass one input image and an editing instruction. The deployment leaves the
diffusion seed unset so requests without an explicit seed draw fresh noise.
When editing an image generated by this model, reusing its generation seed at
the same output size can produce severe streaking and posterization
([#11200](https://github.com/vllm-project/vllm-omni/issues/11200)). For repeatable
edits, explicitly choose a different seed from the one used to generate the
input. Explicit seeds are used as provided.

```bash
MODEL=inclusionAI/Ming-Image-0.1-Design
INPUT_IMAGE=/path/to/input.png

jq -n \
  --arg model "$MODEL" \
  --rawfile image <(base64 -w0 "$INPUT_IMAGE") \
  '{
    model: $model,
    messages: [{role: "user", content: [
      {type: "image_url", image_url: {url: ("data:image/png;base64," + $image)}},
      {type: "text", text: "Change the background to blue"}
    ]}],
    modalities: ["image"],
    extra_body: {
      height: 1024, width: 1024,
      num_inference_steps: 12, guidance_scale: 1.0, seed: 43
    }
  }' |
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  --data-binary @- \
  | jq -r '.choices[0].message.content[0].image_url.url | split(",")[1]' \
  | base64 -d > ming_edit.png
```

## Layer decomposition

Use the Design-Layer checkpoint and set `INPUT_IMAGE` to a local flattened design image.
Note that the prompt should better depict each layer to be decomposed, we will refine with more example inputs soon.

The default `ming_image.yaml` uses two GPUs and decodes without tiling. For
1024x1024 output with six layers, choose one of these VAE configurations:

```bash
# Two GPUs: Stage 0 on GPU 0, Stage 1 and tiled VAE on GPU 1.
vllm serve inclusionAI/Ming-Image-0.1-Design-Layer --omni \
  --deploy-config vllm_omni/deploy/ming_image_layer_tiled.yaml --port 8091

# Three GPUs: Stage 0 on GPU 0, Stage 1 on GPUs 1 and 2;
# the VAE distributes spatial tiles across the two Stage 1 ranks.
vllm serve inclusionAI/Ming-Image-0.1-Design-Layer --omni \
  --deploy-config vllm_omni/deploy/ming_image_layer_tile_parallel.yaml --port 8091

# Three GPUs: Stage 0 on GPU 0, Stage 1 on GPUs 1 and 2;
# the VAE shards decoder features along height and exchanges boundary halos.
vllm serve inclusionAI/Ming-Image-0.1-Design-Layer --omni \
  --deploy-config vllm_omni/deploy/ming_image_layer_spatial_shard.yaml --port 8091
```

The four layer-decomposition presets keep Stage 1 in eager mode
(`enforce_eager: true`), matching the tested configuration. The spatial-shard
configuration uses `tensor_parallel_size: 1`, `ulysses_degree: 2`, and
`vae_patch_parallel_size: 2` for Stage 1. The VAE parallel size must equal the
VAE executor process-group size (two ranks here), and distributed initialization
is required for multiple ranks. Invalid configurations raise an error without
falling back to tile decoding. To shard along width, use the shipped
`vllm_omni/deploy/ming_image_layer_spatial_shard_width.yaml`, which uses the
same GPU layout and parallel sizes. A VAE instance is bound to its spatial-shard direction, process
group, and parallel size after its first multi-rank spatial-shard decode;
restart with a fresh instance to change them or return to tile mode.

Tile mode (`ming_image_layer_tiled.yaml` and
`ming_image_layer_tile_parallel.yaml`) sets `vae_use_tiling: true` for both
reference-image encoding and latent decoding, blending overlapping spatial tiles
independently. Treat both tiled profiles as a **memory/quality trade-off**: they
cut Stage 1 peak device memory most aggressively (54.89 GiB to 21.29–21.41 GiB
in the three-GPU serving check), but can degrade editable-layer transparency
even when the composite looks close. On the official Card poster, both tiled
profiles lost the Layer 3 bottom-left paint palette relative to Full (5,230
pixels with `|Δα| >= 200` and max alpha difference 255/255, while the composite
remained 51.61 dB / 39/255). **Use Full or Height/Width spatial sharding when
editable-layer alpha fidelity matters.** Spatial-shard mode sets
`vae_use_tiling: false`, exchanges boundary features between decoder layers, and
gathers the complete valid feature map for global attention. It preserves the
full decoding algorithm for the same latent, including small inputs below the
tiling threshold, with floating-point numerical differences allowed. It does not
introduce tile cropping or blending approximations. Single-rank spatial-shard
mode performs full, non-tiled decoding without collectives. These equivalence
claims apply to latent decoding, not reference image encoding.

Run one command at a time, then use the request below with the same input
image, prompt, seed, `num_layers=6`, 1024x1024 dimensions, and 12 steps.
Warm up the same shape and layer count before timing. Record request latency,
`vae.decode` stage duration with `enable_diffusion_pipeline_profiler`, and peak
GPU memory for each configuration. Inspect the composite and **all six editable
layers** (including their alpha channels) in order—composite first, then layers
1 through 6—because checking the composite alone can miss editable-layer alpha
regressions. Compare spatial-shard and tiled outputs against untiled Full
decoding on the same input. `vae_patch_parallel_size` controls the VAE parallel
size for both distributed tile and spatial-shard modes. In eager online HTTP
serving at commit `b9b5a0355` on three RTX PRO 6000 Blackwell Server Edition
GPUs (where `vae_fast_path="lossless"` accelerates Full decode and is skipped
for multi-rank spatial sharding), median seven-output VAE decode dropped from
499 ms (Full) to 406–407 ms (Height, 1.23×) and 424–425 ms (Width, 1.17–1.18×),
Stage 1 peak device memory dropped from 54.89 GiB to 36.97 GiB (−32.6%), and
every editable layer stayed within 3/255 (Height) and 2/255 (Width) max alpha
difference vs. Full; total ~22 s eager HTTP latency shortened by 0.08–0.16 s.
[PR #8397](https://github.com/vllm-project/vllm-omni/pull/8397) includes the raw
HTTP timings, paired per-layer RGBA outputs, and full end-to-end serving latency
measurements (these VAE-only timings are not an end-to-end speedup guarantee).

Spatial sharding is intentionally available to all pipelines using
`DistributedAutoencoderKLQwenImage`, including Qwen-Image, Krea2, and Anima,
when explicitly selected. Checkpoint quality and performance on those sibling
pipelines have not been validated by the Ming-Image results. The same strict
configuration checks and instance binding described above apply to them.
Set `enable_diffusion_pipeline_profiler: true` under Stage 1 in a temporary
copy of each deployment config when collecting decode durations.

```bash
MODEL=inclusionAI/Ming-Image-0.1-Design-Layer
INPUT_IMAGE=/path/to/input.png
PROMPT="Decompose this image into 6 layers with the following specifications: Number of layers: 6 \nLayer 1: Central text ... Layer 2: ... Layer 6: ..."

jq -n \
  --arg model "$MODEL" \
  --rawfile image <(base64 -w0 "$INPUT_IMAGE") \
  --arg prompt "$PROMPT" \
  '{
    model: $model,
    messages: [{role: "user", content: [
      {type: "image_url", image_url: {url: ("data:image/png;base64," + $image)}},
      {type: "text", text: $prompt}
    ]}],
    modalities: ["image"],
    extra_body: {
      num_layers: 6,
      height: 1024, width: 1024,
      num_inference_steps: 12, guidance_scale: 2.0, seed: 42
    }
  }' |
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  --data-binary @- > response.json

jq -r '.choices[0].message.content[].image_url.url | split(",")[1]' response.json |
  nl -v 0 |
  while read -r index data; do
    printf "%s" "$data" | base64 -d > "ming_layer_${index}.png"
  done
```

## Notes

- The default deployment keeps Stage 0 eager and enables dynamic regional
  compilation with CUDA Graph Trees for the repeated Stage 1 DiT blocks.
  The first request for each new image shape or layer count pays compilation
  and graph-capture cost; warm up every production shape before measuring or
  serving latency-sensitive traffic.
- Only one reference image and one request at a time are currently supported.
- Design-Layer requires a reference image except during warmup.
- A non-empty `negative_prompt` is rejected; Ming-Image uses zero negative conditioning.
- Height and width must be divisible by 16.
- Returned images retain the checkpoint's four RGBA channels.

## Step caching

Step caching is disabled by default. To enable it for serving, pass the cache backend and its JSON threshold configuration on the command line. The step cache runs in the diffusion stage.

```bash
# Design: TeaCache 0.30
vllm serve inclusionAI/Ming-Image-0.1-Design --omni \
  --deploy-config vllm_omni/deploy/ming_image.yaml \
  --cache-backend tea_cache \
  --cache-config '{"rel_l1_thresh":0.3}' \
  --port 8091

# Design: Cache-DiT 0.16
vllm serve inclusionAI/Ming-Image-0.1-Design --omni \
  --deploy-config vllm_omni/deploy/ming_image.yaml \
  --cache-backend cache_dit \
  --cache-config '{"residual_diff_threshold":0.16}' \
  --port 8091

# Design-Layer: TeaCache 0.13
vllm serve inclusionAI/Ming-Image-0.1-Design-Layer --omni \
  --deploy-config vllm_omni/deploy/ming_image.yaml \
  --cache-backend tea_cache \
  --cache-config '{"rel_l1_thresh":0.13}' \
  --port 8091

# Design-Layer: Cache-DiT 0.16
vllm serve inclusionAI/Ming-Image-0.1-Design-Layer --omni \
  --deploy-config vllm_omni/deploy/ming_image.yaml \
  --cache-backend cache_dit \
  --cache-config '{"residual_diff_threshold":0.16}' \
  --port 8091
```

In these measured runs, Design TeaCache 0.30 reduced E2E latency by 6.8%, Design Cache-DiT 0.16 by 23.5%, Design-Layer TeaCache 0.13 by 18.7%, and Design-Layer Cache-DiT 0.16 by 23.3% versus no cache.

Representative online runs on 2×H100 80 GB (vLLM 0.30.0, 1024×1024, 12 steps, concurrency 1):

For Design, all profiles use one shared no-cache control: the same 1024×1024 botanical-poster prompt, CFG 1.0, 12 steps, and seed 42.

### Design

| Profile | E2E s | Stage 1 ms | req/s | SSIM / PSNR dB / LPIPS |
| --- | ---: | ---: | ---: | ---: |
| No cache | 2.219 | 1,596 | 0.451 | — |
| TeaCache 0.30 | 2.068 | 1,465 | 0.484 | 0.948 / 24.51 / 0.021 |
| Cache-DiT 0.16 | 1.698 | 1,289 | 0.589 | 0.853 / 19.11 / 0.095 |

### Design-Layer

One fixed reference image and prompt, CFG 2.0, one warmup and three measured runs per profile, sharing one no-cache control.

| Profile | E2E s | Stage 1 ms | req/s | SSIM / PSNR dB / LPIPS |
| --- | ---: | ---: | ---: | ---: |
| No cache | 12.723 | 10,813 | 0.079 | — |
| TeaCache 0.13 | 10.343 | 8,547 | 0.097 | 0.988 / 22.06 / 0.011 |
| Cache-DiT 0.16 | 9.764 | 7,986 | 0.102 | 0.991 / 28.06 / 0.007 |
