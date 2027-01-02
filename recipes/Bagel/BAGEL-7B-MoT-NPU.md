# BAGEL-7B-MoT on Ascend NPU

> Text-to-image and image-to-image with BAGEL-7B-MoT on Atlas 800I A2
> (Ascend 910B3) — single NPU, 64 GB HBM

## Summary

- Vendor: ByteDance Seed
- Model: [`ByteDance-Seed/BAGEL-7B-MoT`](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT)
- Tasks: text-to-image, image-to-image (single-stage also carries the internal
  LLM / ViT / VAE for understanding and text output)
- Mode: offline inference (verified below); online NPU serving is **unverified**
  (not exercised)
- Hardware: Atlas 800I A2, 1x Ascend 910B3, 64 GB HBM
- Maintainer: Community

This recipe adapts [BAGEL-7B-MoT.md](BAGEL-7B-MoT.md) for Ascend NPU. The
differences from the GPU path:

- Runs on a CPU-only (aarch64) PyTorch build with `torch_npu`; no CUDA runtime
  is present.
- Diffusion attention defaults to `TORCH_SDPA` when MindIE-SD is absent; install
  `mindiesd` to use the native Ascend `FLASH_ATTN` backend (see
  [Attention backend](#attention-backend)).
- The MoT fused GEMM kernel is CUDA-only. On NPU the layer automatically takes
  the safe gather/scatter fallback (`_mot_fallback`); results are correct, but no
  Ascend-tuned MoT kernel exists yet.
- 64 GB HBM fits BAGEL comfortably in the **single-stage** topology. The default
  two-stage `bagel.yaml` loads two models and is not recommended on one card.

For the NPU toolchain, follow
[NPU installation](../../docs/getting_started/installation/npu.md) and use the
vLLM-Omni / vLLM-Ascend versions matching your checkout.

## When to use this recipe

Use this recipe to run BAGEL on Ascend NPU through the shared image examples.
The generic examples format BAGEL text-to-image / image-to-image prompts, select
the output modality, attach reference images, and forward BAGEL-specific
generation parameters through the pipeline-declared `extra_args` contract, so no
model-specific example client is needed.

## Prerequisites

### Checkpoint

Download the weights once and pass the local path to the examples:

```bash
export MODEL=/path/to/BAGEL-7B-MoT
hf download ByteDance-Seed/BAGEL-7B-MoT --local-dir "${MODEL}"
```

The checkpoint is ~29.6 GB: `ema.safetensors` (29.2 GB, the LLM / DiT / ViT
weights) plus `ae.safetensors` (0.3 GB, the FLUX-style VAE). The
`model.safetensors.index.json` maps both files.

### Environment

The numbers in this recipe were verified with a **source install pinned to the
0.30.0 release line** on a CPU-only (aarch64) `torch` + `torch_npu` base. Use the
same pins below, or the official vLLM-Omni NPU image for the same release line
(A2 image tag), as described in the
[NPU installation](../../docs/getting_started/installation/npu.md).

| Component | Verified version |
| --- | --- |
| Hardware | Atlas 800I A2, 1x Ascend 910B3, 64 GB |
| CANN / driver | 9.2.1 / 26.1.1 |
| Python | 3.12 |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post7 |
| vLLM | 0.30.0 |
| vLLM-Ascend | 0.30.0 |
| vLLM-Omni | 0.30.0 (tag `v0.30.0`) |
| transformers / diffusers | 5.14.1 / 0.40.0 |

Verified install / checkout used for the commands and numbers in this recipe:

```bash
# vLLM-Omni checkout used for the measurements below
git clone -b v0.30.0 https://github.com/vllm-project/vllm-omni.git
cd vllm-omni

# Run inside an environment that already has CANN 9.2.1, torch 2.10.0+cpu,
# torch_npu 2.10.0.post7, vLLM 0.30.0 and vLLM-Ascend 0.30.0 installed:
VLLM_OMNI_TARGET_DEVICE=npu python -m pip install -e . --no-build-isolation
```

> These commands and numbers are verified **only** on the v0.30.0 stack pinned
> above. They have **not** been verified on v0.34.0 or on any newer vLLM-Omni /
> vLLM-Ascend release line; treat them as unverified on those stacks until an
> offline request is validated there. This stays true regardless of which release
> line the NPU installation guide currently points at.

Notes for a source install on NPU:

- Keep `numpy==1.26.4` — `triton-ascend` is built against the numpy 1.x C-API.
- `mindiesd==3.3.4` is optional; install it only if you want `FLASH_ATTN`.
- Set `VLLM_WORKER_MULTIPROC_METHOD=spawn` as in the NPU installation guide.

## Deploy topology

Use `vllm_omni/deploy/bagel_single_stage.yaml`. Stage 0 contains the full
`Qwen2-MoT` LLM, ViT, VAE and tokenizer, so a single stage serves text-to-image
and image-to-image; the same stage also carries the LLM for text output, but
text-to-text / image-to-text is **unverified** in this recipe.

## Offline Commands

Run text-to-image with the shared offline example from the repository root.
Forward BAGEL generation parameters as a JSON object through `--extra-body`:

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
  --model "${MODEL}" \
  --deploy-config vllm_omni/deploy/bagel_single_stage.yaml \
  --prompt "A beautiful sunset over mountains" \
  --height 1024 \
  --width 1024 \
  --num-inference-steps 50 \
  --seed 42 \
  --extra-body '{"timestep_shift": 3.0, "cfg_text_scale": 4.0, "cfg_interval": [0.4, 1.0], "cfg_renorm_type": "global", "cfg_renorm_min": 0.0}' \
  --output /tmp/bagel_text2img_single.png
```

Run image-to-image with the shared image-to-image example:

```bash
python examples/offline_inference/image_to_image/image_edit.py \
  --model "${MODEL}" \
  --deploy-config vllm_omni/deploy/bagel_single_stage.yaml \
  --prompt "Make the scene look like a watercolor painting" \
  --image /tmp/bagel_text2img_single.png \
  --height 512 \
  --width 512 \
  --num-inference-steps 10 \
  --seed 42 \
  --output /tmp/bagel_img2img.png
```

`--seed` makes generation reproducible. On the verified stack, two 1024x1024
`TORCH_SDPA` text-to-image runs with seed 42 and 10 requested inference steps
produce byte-identical PNGs. The image-to-image path is not guaranteed
byte-identical across runs: its conditioning image is VAE-encoded with a
stochastic sample (`DiagonalGaussian` / `torch.randn_like`) **before** `--seed`
is applied, so two runs with the same seed can differ.

## Attention backend

The diffusion attention backend is resolved per platform:

- Without `mindiesd`, NPU falls back to `TORCH_SDPA` (torch_npu SDPA).
- With `mindiesd` installed, NPU defaults to the native `FLASH_ATTN` backend.

Select explicitly for benchmarking or reproducibility:

```bash
export DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA   # or FLASH_ATTN
```

Both backends agree: on 1024x1024 / 10 requested steps / seed 42 the two outputs
are byte-identical (MAE 0/255, full-image correlation 1.0000).

## Benchmarks (Atlas 800I A2, 1x 910B3)

Offline generation wall time, batch size 1; model load is 27.4897 GiB and
10.76–13.96 s (`Model loading took`, median 11.60 s). Single-stage topology,
BF16, verified on the 0.30.0 pins above (vLLM-Omni checkout `a8576cc`, measured
2026-12-21). The timing column is the examples' reported **total generation
time**: the example timer starts before prompt and sampling setup and stops
after generation, so it includes that setup plus `omni.generate()` and
**excludes** model load and PNG writing; it is not a denoise-only measurement.
The `Steps` column is the requested `--num-inference-steps` value; BAGEL drops
the terminal timestep, so N requested steps perform N-1 Euler updates.
Peak memory is the allocator peak reserved memory (`OmniRequestOutput.peak_memory_mb`,
`max_memory_reserved() / 1024**2`) in MiB, not total device HBM usage; the `—`
entry (I2I peak memory) was not captured in this run. The two T2I runs are
reproducible with the commands and `--seed` above; sample outputs and raw run
records are available in the
[evidence branch](https://github.com/hereisaway/vllm-omni/tree/2013de8eaed7adfed79fbc37bd026664c091321a/evidence/bagel-7b-mot-ascend-npu).

| Task | Resolution | Steps (`--num-inference-steps`) | Backend | Example-reported total generation time | Peak reserved memory |
| --- | --- | --- | --- | --- | --- |
| T2I | 512x512 | 4 | SDPA | 1.22 s | 30,096 MiB |
| T2I | 1024x1024 | 10 | SDPA | 10.90 s | 32,390 MiB |
| T2I | 1024x1024 | 10 | FLASH_ATTN | 10.65 s | 32,390 MiB |
| T2I | 1024x1024 | 50 | SDPA | 54.88 s | 32,390 MiB |
| I2I | 512x512 | 10 | SDPA | 7.13 s | — |

## Verification

- Weight loading keeps 1467/1467 tensors (no shape mismatch).
- Two 1024x1024 `TORCH_SDPA` text-to-image runs with seed 42 and 10 requested
  inference steps produce byte-identical images (sha256 match); the
  image-to-image path is not guaranteed byte-identical because its conditioning
  image is VAE-encoded stochastically before `--seed` is applied.
- `TORCH_SDPA` and `FLASH_ATTN` outputs are byte-identical on the verified
  stack (MAE 0/255, correlation 1.0000, computed by a pixel-wise comparison of
  the two output PNGs generated with the same seed).
- Generated images contain no NaN/Inf and have expected size and value range.
- I2I conditioning image `t2i_1024_50_sdpa.png` sha256:
  `24210eb34f4eb5f064f1a7f39f830af30ed4452ac8e1509120f9f0e4958130a0`.

## Known limitations

- Single 64 GB card: use the single-stage topology. 1024x1024 reserves ~32,390 MiB
  of allocator memory; larger canvases or the two-stage config can exceed HBM.
- The `NVML init failed, will use profiling fallback` warning is expected on NPU
  and does not affect generation.
- The MoT fused GEMM path is CUDA-only; NPU uses the gather/scatter fallback.
  This is correct but leaves performance on the table for a future Ascend MoT
  kernel.
- No CUDA reference is available in this environment, so parity is asserted via
  run-to-run determinism and cross-backend agreement rather than a reference
  image comparison.
- **Unverified in this recipe:** online NPU serving, text-to-text / image-to-text,
  the two-stage `bagel.yaml` topology, and any stack other than the verified
  v0.30.0 pins above (including v0.34.0 and newer).

## Additional resources

- CUDA recipe: [BAGEL-7B-MoT.md](BAGEL-7B-MoT.md)
- NPU installation: [../../docs/getting_started/installation/npu.md](../../docs/getting_started/installation/npu.md)
- Another NPU diffusion recipe: [../MiniMaxAI/MiniMax-H3-NPU.md](../MiniMaxAI/MiniMax-H3-NPU.md)
- Upstream model: [`ByteDance-Seed/BAGEL-7B-MoT`](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT)
