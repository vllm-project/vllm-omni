# Qwen-Image-2.1 / 2.1-Turbo on Ascend A3

> Text-to-image and multi-image edit serving on one 16-card Atlas 800I A3 node with vLLM-Omni v0.34.0.

## Summary

- Vendor: Qwen
- Model: [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1), [`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (8-step distilled)
- Task: text-to-image and multi-image edit (up to 10 condition images)
- Mode: OpenAI-compatible online serving (`/v1/images/generations`, `/v1/images/edits`)
- Hardware: Atlas 800I A3, Ascend 910B family, 64 GB HBM per die
- Maintainer: Community
- Measurement scope: A3 only, image `quay.io/ascend/vllm-omni:v0.34.0-a3`. The 910B1 / vLLM 0.32.0 numbers in `Qwen-Image-2.1-NPU.md` are historical references and are **not measurements from this image**; A2/A5 are out of scope.

## When to use this recipe

Use it to evaluate Qwen-Image-2.1 serving latency and scaling on one A3 node: base versus Turbo, TP1/TP2/SP2/SP4 (1/2/4-die tensor or sequence parallelism), and the effect of resolution and condition-image count.

## Supported model contract

| Item | Contract |
| - | - |
| Tasks | Text-to-image (t2i), multi-image edit (i2i) |
| Endpoint | `/v1/images/generations`, `/v1/images/edits` |
| Pipeline | `QwenImage21Pipeline` |
| Condition images | 1–10 per request; this test uses the 1/2/3/4 ladder |
| Output size | Multiples of 32; this test uses 512x512, 1024x1024, 1280x704, 1536x1536, plus a 2048x2048 extreme probe |
| Steps | base 50; Turbo fixed 8-step distilled grid (`sample_sigmas`, omit `num_inference_steps`) |
| CFG | `true_cfg_scale=1.0`; Turbo is not meaningful above 1 |
| Deployment profiles | TP1 (1 die), TP2 (2-die TP), SP2/SP4 (Ulysses SP) |
| Server | `vllm serve <model> --omni --enforce-eager --trust-remote-code` |

### Fixed inputs and sample counts

| Workload group | Input file | Seeds | Measured N |
| - | - | - | -: |
| T2I resolution ladder (512x512, 1024x1024, 1280x704, 1536x1536) | `t2i.jsonl` (20) | 42–61 | 20 |
| 2048x2048 extreme probe | `t2i.jsonl` (first 5) | 42–46 | 5 |
| Multi-image edit, 1 image | `edit1.jsonl` (5) | 1234–1238 | 10 |
| Multi-image edit, 2 images | `edit2.jsonl` (3) | 1334–1336 | 10 |
| Multi-image edit, 3 images | `edit3.jsonl` (3) | 2334–2336 | 10 |
| Multi-image edit, 4 images | `edit4.jsonl` (3) | 2234–2236 | 10 |

Concurrency is 1. Each workload sends one discarded warmup request. Base workloads use the benchmark client's default 2-step warmup; Turbo omits `num_inference_steps` and follows the checkpoint's fixed 8-step `sample_sigmas` grid. Edit manifests contain 3–5 prompts, so `N=10` cycles prompts; the T2I ladder uses `t2i.jsonl` (20 rows) and the 2048x2048 probe uses its first 5 rows. The prompts and condition images used for the tables are internal test assets; the automation harness is not synced to the repository.

## References

- GPU recipe: [`Qwen-Image-2.1.md`](./Qwen-Image-2.1.md)
- NPU recipe (910B1 historical reference): [`Qwen-Image-2.1-NPU.md`](./Qwen-Image-2.1-NPU.md)
- Benchmark client: [`diffusion_benchmark_serving.py`](../../benchmarks/diffusion/diffusion_benchmark_serving.py)
- Supported models: [`supported_models.md`](../../docs/models/supported_models.md)
- Diffusion feature matrix: [`diffusion_features.md`](../../docs/user_guide/diffusion_features.md)

## Hardware

| Item | A3 |
| - | - |
| Accelerator / physical cards | Ascend A3 / 16; HCCS interconnect |
| Dies per card / HBM per die | 2 / 64 GB |
| Visible dies per profile | 1 (TP1), 2 (TP2/SP2), 4 (SP4) |
| Qualification scope | Single node; exclusive selected dies; align `npu-smi` before/after on shared hosts |

## Software environment

| Item | Value |
| - | - |
| Hardware | Atlas 800I A3 |
| Image | `quay.io/ascend/vllm-omni:v0.34.0-a3` (sha256:584e105786b352505427ef81b9080b90267e12114462221f3db41b7988eb044b) |
| OS | Ubuntu 22.04.5 LTS |
| Python | 3.12.13 |
| vLLM / vLLM-Ascend | vLLM 0.34.0; vLLM-Ascend 0.19.1rc2.dev3635+g19c063b54 |
| vLLM-Omni | 0.34.0+npu; tag v0.34.0; commit 06a28821a7f7 |
| Runtime | CANN 9.3.0; torch_npu 2.10.0.post7; PyTorch 2.10.0+cpu; triton_ascend 3.6.0.post2 |
| Driver | Ascend HDK 25.5.0 |
| Environment | PYTORCH_NPU_ALLOC_CONF=expandable_segments:True; VLLM_WORKER_MULTIPROC_METHOD=spawn |
| Measured at | 2026-12-07 (Turbo 8-step); 2026-12-17 (base 50-step refresh) |

## Command

### Checkpoint

```bash
pip install -U huggingface_hub

# Optional: pre-cache the pinned base revision in the standard HF cache.
hf download Qwen/Qwen-Image-2.1 --revision b3179ad355be050328e483a9dfdd9e60cd62adfa

# Turbo comparison (optional):
hf download Qwen/Qwen-Image-2.1-Turbo --revision fc13ba1986fcb905854dc8de2f52eee395f49b5b
```

These commands can run on the host before the container starts; the HF-cache mount below makes them visible to `vllm serve`. `vllm serve` resolves the public model ID from the cache or downloads it when online; with `HF_HUB_OFFLINE=1`, pre-cache the pinned revision first.

### Environment

```bash
export IMAGE=quay.io/ascend/vllm-omni:v0.34.0-a3

docker run --rm --name vllm-omni-npu --shm-size=64g \
  --device /dev/davinci0 --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v /data:/data -p 8091:8091 -it "$IMAGE" bash
```

The HF-cache mount exposes host downloads to `vllm serve`; `/data` is an optional workspace. For TP2/SP2/SP4, recreate the container with matching `--device /dev/davinciN` flags (SP4 needs `davinci0`–`davinci3`).

### Start the server (TP1)

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# ASCEND_RT_VISIBLE_DEVICES: comma-separated die ids matching docker --device; TP1=0, TP2/SP2=0,1, SP4=0,1,2,3.
export ASCEND_RT_VISIBLE_DEVICES=0

export PORT=8091

vllm serve Qwen/Qwen-Image-2.1 --revision b3179ad355be050328e483a9dfdd9e60cd62adfa \
  --omni --host 0.0.0.0 --port "$PORT" \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --num-gpus 1 --enforce-eager --trust-remote-code
```

This is the 50-step base model. For the Turbo comparison, replace the model with `Qwen/Qwen-Image-2.1-Turbo`, use revision `fc13ba1986fcb905854dc8de2f52eee395f49b5b`, update `--served-model-name`, and **omit `num_inference_steps`**: the checkpoint's `sample_sigmas` executes the fixed 8-step distilled grid automatically; keep `true_cfg_scale=1.0`.

### Scale out

| Profile | Example visible dies | `--num-gpus` | Additional flags |
| - | - | -: | - |
| TP1 | `0` | 1 | — |
| TP2 | `0,1` | 2 | `--tensor-parallel-size 2` |
| SP2 | `0,1` | 2 | `--ulysses-degree 2 --ulysses-mode strict` |
| SP4 | `0,1,2,3` | 4 | `--ulysses-degree 4 --ulysses-mode strict` |

Use `npu-smi` to pick free dies; set `ASCEND_RT_VISIBLE_DEVICES` to those visible dies and recreate the container with matching `--device /dev/davinciN` flags.

## Verification

With the TP1 server running, smoke-test base T2I and decode `b64_json` to `verify.png`:

```bash
curl -sS http://127.0.0.1:8091/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen-Image-2.1", "prompt": "A ceramic vase on a wooden table", "size": "1024x1024", "num_inference_steps": 50, "true_cfg_scale": 1.0, "seed": 42, "response_format": "b64_json"}' \
  | python -c 'import base64, json, sys; open("verify.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

For Turbo, change `"model"` to `"Qwen/Qwen-Image-2.1-Turbo"` and omit `"num_inference_steps"`; the checkpoint's `sample_sigmas` runs the fixed 8-step grid, keeping `"true_cfg_scale": 1.0`.

Smoke-test multi-image edit through the multipart endpoint and decode the result to `verify_edit.png`; repeat `-F 'image=@...'` for multiple condition images:

```bash
curl -sS http://127.0.0.1:8091/v1/images/edits \
  -F 'model=Qwen/Qwen-Image-2.1' -F 'prompt=A ceramic vase on a wooden table' \
  -F 'size=1024x1024' -F 'num_inference_steps=50' -F 'true_cfg_scale=1.0' \
  -F 'seed=42' -F 'response_format=b64_json' -F 'image=@ref1.png' \
  | python -c 'import base64, json, sys; open("verify_edit.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

## Reproducibility

- **Image and versions**: tag `quay.io/ascend/vllm-omni:v0.34.0-a3`, digest in the Software environment table; vLLM-Omni is the upstream `v0.34.0` tag (`06a28821a`), vLLM 0.34.0. Collect the pullable manifest digest with:

  ```bash
  docker image inspect quay.io/ascend/vllm-omni:v0.34.0-a3 --format '{{index .RepoDigests 0}}'
  ```

  `RepoDigests` is the immutable registry digest; Docker's `.Id` is a local config hash, not comparable across machines.
- **Model revisions**: pin `Qwen/Qwen-Image-2.1@b3179ad355be050328e483a9dfdd9e60cd62adfa` and `Qwen/Qwen-Image-2.1-Turbo@fc13ba1986fcb905854dc8de2f52eee395f49b5b` for comparable measurements, alongside the image digest.
- **Scope**: only A3 was remeasured on v0.34.0; A2/A5 and the 910B1 numbers in `Qwen-Image-2.1-NPU.md` are historical and must not be read as measurements from this image.

## Benchmarks (measured)

This section reports measured online-serving performance on one A3 node with 16 physical cards; each profile uses 1, 2, or 4 visible dies. It covers Qwen-Image-2.1 (50 steps) and Qwen-Image-2.1-Turbo (fixed 8-step distilled grid) across T2I and multi-image edit workloads.

**Purpose**: quantify T2I and multi-image edit latency and SP4-versus-TP1 speedups across TP1/TP2/SP2/SP4, verify the Turbo-versus-base gain, and show how resolution and condition-image count affect latency.

**Method**: prompts and condition images are fixed; warmup, N, and concurrency are specified under Fixed inputs and sample counts. The client records end-to-end latency and reports the median; P95/P99 and QPS are recorded with the results. A fresh server is started for each profile (TP1, TP2, SP2, SP4).

**Steps**:

1. Start the server per profile with the command above, adding the profile flags from Scale out, and wait for the port;
2. Send each workload via `/v1/images/generations` (T2I) or `/v1/images/edits` (1–4 condition images);
3. Record the latency and memory summaries.

**How values are computed**: latency is the client-side end-to-end median over the N measured requests after one discarded warmup, in seconds (s). `SP4 vs TP1` is the TP1 median divided by the SP4 median. Peak HBM/die is the mean per-die `npu-smi` maximum during a memory run, in GB (1 GB = 1024 MB). Only rows with collected `npu-smi` measurements are listed.

### Reproducing a workload

Manifests are JSONL files with one JSON object per line. T2I rows supply `prompt` (required) and optionally `seed`; edit rows also supply `image_paths` (a list of condition-image paths):

```json
{"prompt": "A ceramic vase on a wooden table", "seed": 42}
{"prompt": "A ceramic vase on a wooden table", "seed": 1234, "image_paths": ["ref1.png", "ref2.png"]}
```

Let the manifest have L rows. Request i (zero-based) uses row i mod L; when N is at most L this is the first N rows, and when N exceeds L the rows cycle in order. Row `width`, `height`, `num_inference_steps`, and `seed` override CLI values; the measured manifests contain no width/height/steps, so the CLI controls them. Other keys are passed through unchanged via `extra_body`; `--seed 42` in the commands below is used only when the manifest has no `seed` field.

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --endpoint /v1/images/generations --dataset custom --dataset-path <t2i-manifest.jsonl> \
  --task t2i --model Qwen/Qwen-Image-2.1 --host 127.0.0.1 --port 8091 \
  --num-prompts 20 --max-concurrency 1 --warmup-requests 1 --warmup-num-inference-steps 2 \
  --width 1024 --height 1024 --num-inference-steps 50 --seed 42 --extra-body '{"true_cfg_scale": 1.0}'
```

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --endpoint /v1/images/edits --dataset custom --dataset-path <edit-manifest.jsonl> \
  --task i2i --model Qwen/Qwen-Image-2.1 --host 127.0.0.1 --port 8091 \
  --num-prompts 10 --max-concurrency 1 --warmup-requests 1 --warmup-num-inference-steps 2 \
  --width 1024 --height 1024 --num-inference-steps 50 --seed 42 --extra-body '{"true_cfg_scale": 1.0}'
```

For Turbo, replace `--model` with `Qwen/Qwen-Image-2.1-Turbo` and omit `--num-inference-steps`; the checkpoint's `sample_sigmas` decides the fixed 8-step grid. For the 2048x2048 T2I probe, use `--width 2048 --height 2048 --num-prompts 5`. The measured manifests and condition images are internal test assets and are not distributed with this repository, so the table values are reproducible only with those same inputs; the commands above reproduce the method with any manifest in this format.

### Text-to-image latency (s, median)

| Model | Workload | Steps | TP1 | TP2 | SP2 | SP4 | SP4 vs TP1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen-Image-2.1 | 512x512 | 50 | 4.19 s | 3.06 s | 3.22 s | 3.14 s | 1.33x |
| Qwen-Image-2.1 | 1024x1024 | 50 | 15.38 s | 9.51 s | 9.55 s | 5.78 s | 2.66x |
| Qwen-Image-2.1 | 1280x704 | 50 | 12.98 s | 8.37 s | 8.15 s | 5.01 s | 2.59x |
| Qwen-Image-2.1 | 1536x1536 | 50 | 41.91 s | 23.88 s | 23.44 s | 12.20 s | 3.44x |
| Qwen-Image-2.1 | 2048x2048 | 50 | 95.75 s | 53.01 s | 50.89 s | 26.15 s | 3.66x |
| Qwen-Image-2.1-Turbo | 512x512 | 8 | 0.77 s | 0.66 s | 0.70 s | 0.78 s | 0.99x |
| Qwen-Image-2.1-Turbo | 1024x1024 | 8 | 2.71 s | 1.88 s | 1.89 s | 1.28 s | 2.12x |
| Qwen-Image-2.1-Turbo | 1280x704 | 8 | 2.29 s | 1.70 s | 1.67 s | 1.12 s | 2.04x |
| Qwen-Image-2.1-Turbo | 1536x1536 | 8 | 7.27 s | 4.47 s | 4.40 s | 2.60 s | 2.80x |
| Qwen-Image-2.1-Turbo | 2048x2048 | 8 | 16.37 s | 9.65 s | 9.35 s | 5.32 s | 3.08x |

### Multi-image edit latency (s, median)

| Model | Workload | Steps | TP1 | TP2 | SP2 | SP4 | SP4 vs TP1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen-Image-2.1 | 1024x1024, 1 img | 50 | 19.05 s | 11.51 s | 11.73 s | 7.19 s | 2.65x |
| Qwen-Image-2.1 | 1024x1024, 2 img | 50 | 23.00 s | 13.64 s | 14.08 s | 8.68 s | 2.65x |
| Qwen-Image-2.1 | 1024x1024, 3 img | 50 | 27.03 s | 15.91 s | 16.47 s | 10.16 s | 2.66x |
| Qwen-Image-2.1 | 1024x1024, 4 img | 50 | 31.08 s | 18.36 s | 18.93 s | 11.78 s | 2.64x |
| Qwen-Image-2.1-Turbo | 1024x1024, 1 img | 8 | 3.77 s | 2.66 s | 2.88 s | 2.10 s | 1.80x |
| Qwen-Image-2.1-Turbo | 1024x1024, 2 img | 8 | 4.93 s | 3.38 s | 3.71 s | 2.93 s | 1.68x |
| Qwen-Image-2.1-Turbo | 1024x1024, 3 img | 8 | 6.17 s | 4.39 s | 4.76 s | 3.78 s | 1.63x |
| Qwen-Image-2.1-Turbo | 1024x1024, 4 img | 8 | 7.50 s | 5.30 s | 5.90 s | 4.58 s | 1.64x |

### Peak HBM per die (npu-smi)

| Model | Task | Parallelism | Workload | NPU dies | Peak HBM/die |
| --- | --- | --- | --- | ---: | ---: |
| Qwen-Image-2.1 | Multi-image edit | TP1 | 1024x1024, 4 img | 1 | 47.4 GB |
| Qwen-Image-2.1 | Multi-image edit | TP2 | 1024x1024, 4 img | 2 | 37.3 GB |
| Qwen-Image-2.1 | Multi-image edit | SP2 | 1024x1024, 4 img | 2 | 48.9 GB |
| Qwen-Image-2.1 | Multi-image edit | SP4 | 1024x1024, 4 img | 4 | 48.2 GB |
| Qwen-Image-2.1 | Text-to-image | TP1 | 1024x1024 | 1 | 39.7 GB |
| Qwen-Image-2.1 | Text-to-image | TP1 | 2048x2048 | 1 | 56.4 GB |
| Qwen-Image-2.1 | Text-to-image | TP2 | 1024x1024 | 2 | 33.3 GB |
| Qwen-Image-2.1 | Text-to-image | TP2 | 2048x2048 | 2 | 50.2 GB |
| Qwen-Image-2.1 | Text-to-image | SP2 | 1024x1024 | 2 | 40.2 GB |
| Qwen-Image-2.1 | Text-to-image | SP2 | 2048x2048 | 2 | 57.2 GB |
| Qwen-Image-2.1 | Text-to-image | SP4 | 1024x1024 | 4 | 40.3 GB |
| Qwen-Image-2.1 | Text-to-image | SP4 | 2048x2048 | 4 | 57.1 GB |
| Qwen-Image-2.1-Turbo | Multi-image edit | TP1 | 1024x1024, 4 img | 1 | 47.4 GB |
| Qwen-Image-2.1-Turbo | Multi-image edit | TP2 | 1024x1024, 4 img | 2 | 37.3 GB |
| Qwen-Image-2.1-Turbo | Multi-image edit | SP2 | 1024x1024, 4 img | 2 | 48.9 GB |
| Qwen-Image-2.1-Turbo | Multi-image edit | SP4 | 1024x1024, 4 img | 4 | 48.2 GB |
| Qwen-Image-2.1-Turbo | Text-to-image | TP1 | 1024x1024 | 1 | 39.8 GB |
| Qwen-Image-2.1-Turbo | Text-to-image | TP1 | 2048x2048 | 1 | 56.5 GB |
| Qwen-Image-2.1-Turbo | Text-to-image | TP2 | 1024x1024 | 2 | 33.3 GB |
| Qwen-Image-2.1-Turbo | Text-to-image | TP2 | 2048x2048 | 2 | 50.3 GB |
| Qwen-Image-2.1-Turbo | Text-to-image | SP2 | 1024x1024 | 2 | 40.2 GB |
| Qwen-Image-2.1-Turbo | Text-to-image | SP2 | 2048x2048 | 2 | 57.2 GB |
| Qwen-Image-2.1-Turbo | Text-to-image | SP4 | 1024x1024 | 4 | 40.3 GB |
| Qwen-Image-2.1-Turbo | Text-to-image | SP4 | 2048x2048 | 4 | 57.2 GB |

## Notes

- **TP2 observation**: on this A3 node TP2 is about 1.5× faster than TP1, which differs from the 910B1 recipe's historical "TP2 ≈ TP1" result; treat it as a hardware/version observation and re-measure on one machine before drawing a conclusion.
- **Memory**: the NPU response does not provide `usage.peak_memory_mb`; memory is not taken from the response. Use the per-die `npu-smi` peak described above.
- **Memory table**: `Peak HBM/die` is the mean per-die `npu-smi` maximum across the dies used by one test; `NPU dies` is the die count. On shared cards the peak includes baseline/neighbour memory.
- **Base vs Turbo memory**: measured peaks were close in most rows and can round to the same 0.1 GB. The checkpoints share the same architecture and input shapes, but this measurement does not isolate the inference schedule as the cause; for example, 2048x2048 TP1 reports 56.4 GB for base and 56.5 GB for Turbo, and SP4 reports 57.1 GB vs 57.2 GB.
- **Memory vs parallelism**: Ulysses (SP) shards the sequence/tokens, not the weights; every rank still holds the full text encoder/DiT/VAE. At batch 1 the activation share is small, so SP4's per-die peak HBM is close to TP1, while TP2 is clearly lower because it shards weights. SP4 buys latency, not per-die memory.
- **512x512 Turbo**: at 512x512 Turbo's SP4 median (0.78 s) is slightly above TP1 (0.77 s; `SP4 vs TP1 = 0.99x`), reflecting SP communication overhead on the smallest workload.
- **2048x2048 extreme tier**: run separately. SP4 is the fastest profile at 2048x2048; memory is reported from the per-die `npu-smi` peak.
- **Quality scope**: this recipe covers latency, speedup, and memory only; no PSNR/LPIPS or paired input/output quality check is claimed.
- **Limits**: single machine, single measurement session, shared host; differences below about 5% are noise, especially the 512x512 four-card cell.
- **Reference baseline (historical)**: the Turbo TP1 2.67 s, SP4 1.47 s and base TP1 6.25 s, SP4 2.87 s in [`Qwen-Image-2.1-NPU.md`](./Qwen-Image-2.1-NPU.md) come from 910B1 / vLLM 0.32.0, not from this image.

## Supported features

| Capability | Status | Notes |
| - | - | - |
| Text-to-image serving | Supported | OpenAI-compatible `/v1/images/generations` via `QwenImage21Pipeline` |
| Multi-image edit (1–4 condition images; pipeline up to 10) | Supported | OpenAI-compatible `/v1/images/edits` via `QwenImage21Pipeline` |
| TP1 / TP2 / SP2 / SP4 serving | See the latency table above | TP2 is tensor-parallel; SP2/SP4 are Ulysses |
| Turbo fixed 8-step schedule (`sample_sigmas`) | Supported | Omit `num_inference_steps`; the checkpoint grid runs the fixed 8-step schedule |
| FP8 | Not supported | Ascend 910B family has no FP8 datatype |
| Cache-DiT / TeaCache | Not supported | `QwenImage21Pipeline` registers no cache acceleration |
| Diffusion CUDA / NPU graph | Not supported | Runs eager via `--enforce-eager` |

See [`diffusion_features.md`](../../docs/user_guide/diffusion_features.md) for the shared feature guide.

## Additional resources

- [Qwen-Image-2.1.md](./Qwen-Image-2.1.md) — GPU guide (CUDA graphs, FP8, prefix KV cache)
- [Qwen-Image-2.1-NPU.md](./Qwen-Image-2.1-NPU.md) — 910B1 historical NPU reference
- [NPU installation](../../docs/getting_started/installation/npu.md)
