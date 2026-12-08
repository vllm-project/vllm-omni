# Qwen-Image-2.1 / 2.1-Turbo on Ascend A3

> Text-to-image and multi-image edit serving on one 16-card Atlas 800I A3 node with vLLM-Omni v0.34.0.

## Summary

- Vendor: Qwen
- Model: [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1),
  [`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (8-step distilled)
- Task: text-to-image and multi-image edit (up to 10 condition images)
- Mode: OpenAI-compatible online serving (`/v1/images/generations`, `/v1/images/edits`)
- Hardware: Atlas 800I A3, Ascend 910B family, 64 GB HBM per device
- Maintainer: Community
- Measurement scope: A3 only, image `quay.io/ascend/vllm-omni:v0.34.0-a3`. The
  910B1 / vLLM 0.32.0 numbers in `Qwen-Image-2.1-NPU.md` are historical
  references and are **not measurements from this image**; A2/A5 are out of scope.

## When to use this recipe

Use it to evaluate Qwen-Image-2.1 serving latency and scaling on one A3 node:
base versus Turbo, 1/2/4-card tensor or sequence parallelism, and the effect of
resolution and the condition-image count.

## Supported model contract

| Item | Contract |
| - | - |
| Tasks | Text-to-image (t2i), multi-image edit (i2i) |
| Condition images | 1–10 per request; this test uses the 1/2/3/4 ladder |
| Output size | Multiples of 32; this test uses 512², 1024², 1280×704, 1536², plus a 2048² extreme probe |
| Steps | base 20 (plus a 50-step anchor); Turbo's fixed 8-step distilled grid |
| CFG | `true_cfg_scale=1.0`; Turbo is not meaningful above 1 |
| Deployment profiles | TP1 (1 card), TP2 (2-card TP), SP2, SP4 (Ulysses) |
| Server | `vllm serve <model> --omni --enforce-eager --trust-remote-code` |

### Fixed inputs and sample counts

| Workload group | Input file | Seeds | Measured N | Warmup |
| - | - | - | -: | -: |
| T2I resolution ladder (512²/1024²/1280×704/1536²) | `t2i.jsonl` (20) | 42–61 | 20 | 1 |
| 2048² extreme probe (separate run) | `t2i.jsonl` (first 5) | 42–46 | 5 | 1 |
| Teapot anchor | `anchor_teapot.jsonl` (1) | 42 | 5 | 1 |
| Teapot 50-step anchor (base only) | `anchor_teapot.jsonl` | 42 | 5 | 1 |
| Multi-image edit, 1 image | `edit1.jsonl` (5) | 1234–1238 | 10 | 1 |
| Multi-image edit, 2 images | `edit2.jsonl` (3) | 1334–1336 | 10 | 1 |
| Multi-image edit, 3 images | `edit3.jsonl` (3) | 2334–2336 | 10 | 1 |
| Multi-image edit, 4 images | `edit4.jsonl` (3) | 2234–2236 | 10 | 1 |

The fixed prompts and condition images are included in the evidence bundle attached
to the PR; the automation harness is internal.

## References

- GPU recipe: [`Qwen-Image-2.1.md`](/recipes/Qwen/Qwen-Image-2.1.md)
- NPU recipe (910B1 historical reference): [`Qwen-Image-2.1-NPU.md`](/recipes/Qwen/Qwen-Image-2.1-NPU.md)
- Benchmark client: [`diffusion_benchmark_serving.py`](/benchmarks/diffusion/diffusion_benchmark_serving.py)
- Supported models: [`supported_models.md`](/docs/models/supported_models.md)
- Diffusion feature matrix: [`diffusion_features.md`](/docs/user_guide/diffusion_features.md)

## Hardware

| Item | A3 |
| - | - |
| Accelerator | Ascend A3 |
| HBM per device | 64 GB |
| Devices | 16 (the test uses a set of free cards) |
| Interconnect | HCCS |
| Qualification scope | Single node, exclusive selected cards; align `npu-smi` before/after on shared hosts |

## Software environment

| Item | Value |
| - | - |
| Image | `quay.io/ascend/vllm-omni:v0.34.0-a3` (digest in the measured environment) |
| OS | Ubuntu from the image |
| vLLM / vLLM-Ascend | 0.34.0 (in the image) |
| vLLM-Omni | v0.34.0 (upstream `vllm-project/vllm-omni` tag `v0.34.0`, commit `06a28821a`) |
| Runtime | CANN 9.3.0, `torch_npu` 2.10.0.post7, PyTorch 2.10.0+cpu, `triton_ascend` 3.6.0.post2 |
| Driver | Ascend HDK 25.5.0 |
| Environment | `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` |

## Command

```bash
export IMAGE=quay.io/ascend/vllm-omni:v0.34.0-a3
export CARDS="<free-card-ids>"   # replace with the ids of the free devices
DEVICE_ARGS=()
for d in $CARDS; do DEVICE_ARGS+=(--device "/dev/davinci$d"); done

docker run --rm --name vllm-omni-npu --shm-size=64g \
  "${DEVICE_ARGS[@]}" --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /data:/data -p 8091:8091 -it "$IMAGE" bash

# Inside the container: install vLLM-Omni v0.34.0
git clone -b v0.34.0 https://github.com/vllm-project/vllm-omni.git /data/vllm-omni
cd /data/vllm-omni && VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e . --no-build-isolation
```

Set `CARDS` to the free devices on the host before starting the container.

The in-repo benchmark client also needs a few Python packages:

```bash
pip install pandas pillow aiohttp tqdm requests
```

### Serve profiles

| Profile | Devices | Key flags |
| - | - | - |
| TP1 | 1 | `--num-gpus 1` |
| TP2 | 2 | `--num-gpus 2 --tensor-parallel-size 2` |
| SP2 | 2 | `--num-gpus 2 --ulysses-degree 2 --ulysses-mode strict` |
| SP4 | 4 | `--num-gpus 4 --ulysses-degree 4 --ulysses-mode strict` |

Common flags: `--enforce-eager --trust-remote-code`. Before each command, select
the free devices with `ASCEND_RT_VISIBLE_DEVICES`; `--num-gpus` is their count.

```bash
export ASCEND_RT_VISIBLE_DEVICES="<free-card-ids>"   # replace

# TP1 (single card)
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 1 --enforce-eager --trust-remote-code

# TP2 (2-card tensor parallel)
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 2 --tensor-parallel-size 2 \
  --enforce-eager --trust-remote-code

# SP2 (2-card Ulysses)
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 2 --ulysses-degree 2 --ulysses-mode strict \
  --enforce-eager --trust-remote-code

# SP4 (4-card Ulysses)
vllm serve /data/models/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 4 --ulysses-degree 4 --ulysses-mode strict \
  --enforce-eager --trust-remote-code
```

For the base model, change the checkpoint path and `--served-model-name
Qwen/Qwen-Image-2.1`, and set `num_inference_steps` per request (20 or 50).

```bash
vllm serve /data/models/Qwen-Image-2.1 --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --num-gpus 1 --enforce-eager --trust-remote-code
```

Replace `/data/models/...` with the local checkpoint path or the Hugging Face
repository id (`Qwen/Qwen-Image-2.1-Turbo`).

### Benchmark client

The client reads one request per JSONL line. A minimal text-to-image file:

```jsonl
{"prompt": "A ceramic teapot on a wooden table", "seed": 42, "true_cfg_scale": 1.0}
```

For edits add `image_paths`; paths are resolved from `<repo>/tests` (the
perf runner's working directory), so use repo-relative paths or absolute paths:

```jsonl
{"prompt": "Picture 1 is the subject, Picture 2 is the background. Combine them.", "seed": 42, "image_paths": ["/abs/path/ref1.png", "/abs/path/ref2.png"]}
```

Measure 1024² text-to-image (20 prompts, one warmup discarded):

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --host 127.0.0.1 --port 8091 --model Qwen/Qwen-Image-2.1-Turbo \
  --endpoint /v1/images/generations --task t2i \
  --dataset custom --dataset-path "tests/qwen2.1 temp/prompts/t2i.jsonl" \
  --num-prompts 20 --warmup-requests 1 \
  --width 1024 --height 1024 --num-inference-steps 8 --seed 42 \
  --output-file t2i_1024_metrics.json
```

Measure 4-image edit (10 prompts, one warmup discarded):

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --host 127.0.0.1 --port 8091 --model Qwen/Qwen-Image-2.1-Turbo \
  --endpoint /v1/images/edits --task i2i \
  --dataset custom \
  --dataset-path "tests/qwen2.1 temp/prompts/edit4.jsonl" \
  --num-prompts 10 --warmup-requests 1 \
  --width 1024 --height 1024 --num-inference-steps 8 --seed 42 \
  --output-file edit4_metrics.json
```

Run the commands from the repository root. The replay edit manifests use
repo-root-relative `image_paths` (`tests/qwen2.1 temp/assets/...`).

The exact replay inputs are in the evidence bundle:

| Workload | Manifest | Condition images |
| - | - | - |
| Text-to-image | `replay/tests/qwen2.1 temp/prompts/t2i.jsonl` | — |
| Teapot anchor | `replay/tests/qwen2.1 temp/prompts/anchor_teapot.jsonl` | — |
| Multi-image edit 1–4 | `replay/tests/qwen2.1 temp/prompts/edit1.jsonl` … `edit4.jsonl` | `replay/tests/qwen2.1 temp/assets/ref1.png` … `ref4.png` |

Copy `replay/tests/qwen2.1 temp/` into `<repo>/tests/` before running.
Both `--dataset-path` and the replay `image_paths` are resolved from the
repository root. Without these exact inputs, the commands reproduce the
method but not the table numbers.

## Verification

```bash
# Wait for the server, then check the health endpoint
until curl -sf http://127.0.0.1:8091/health; do sleep 5; done

curl -sS -X POST http://127.0.0.1:8091/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen-Image-2.1-Turbo",
       "prompt":"A ceramic teapot on a wooden table",
       "size":"1024x1024","seed":42,"true_cfg_scale":1.0}' \
  | jq -r '.data[0].b64_json' | base64 -d > out.png

# Multi-image edit
curl -sS -X POST http://127.0.0.1:8091/v1/images/edits \
  -F model=Qwen/Qwen-Image-2.1-Turbo \
  -F 'prompt=Picture 1 is the subject, Picture 2 is the background. Combine them into one coherent image.' \
  -F image=@ref1.png -F image=@ref2.png -F seed=42 \
  | jq -r '.data[0].b64_json' | base64 -d > edit.png
```

Replace `ref1.png`/`ref2.png` with any two local images. Expected results:
`out.png` and `edit.png` are non-empty PNG files (`test -s out.png`), and
the API returns `200` with `data[0].b64_json`.

## Reproducibility

- **Image and versions**: tag `quay.io/ascend/vllm-omni:v0.34.0-a3`, digest in the
  measured-environment table; vLLM-Omni is the upstream `v0.34.0` tag
  (`06a28821a`), vLLM 0.34.0. Collect the digest with:

  ```bash
  docker image inspect quay.io/ascend/vllm-omni:v0.34.0-a3 \
    --format '{{.Id}} {{index .RepoDigests 0}}'
  ```

- **Measurement definition**: one warmup request per workload (dropped; absorbs
  first-use compilation), then N measured requests from the fixed-input table at
  concurrency 1. The primary metric is the client-side end-to-end median, with
  P95/P99 and QPS; engine-side `OmniTiming ... engine=` values are extracted
  separately and never mixed with the client basis. Only fully successful
  (`failed=0`) records are used.
- **Evidence bundle**: the PR attaches a tar archive with:
    - `raw/*.json` — benchmark-client records behind the latency, speedup, and
      detail tables (N=20/10/5);
    - `evidence/per_request_*.jsonl` — a 5-request probe per profile/workload,
      with `i`, `status`, and `latency_s`;
    - `evidence/npu_mem_*.json` — per-device `baseline_mb`, `peak_mb`, and
      `delta_mb`;
    - `evidence/omni_timing_*.txt` — server-side `OmniTiming` lines;
    - `evidence/sample_*.jpg` — output previews at the original dimensions;
    - `replay/tests/qwen2.1 temp/` — fixed prompts and condition images
      (`t2i`, anchor, `edit1`–`edit4`, `ref1`–`ref4`);
    - `replay/clean_checkout/` — clean-worktree edit replay: command,
      log, metrics, and output image (`1/1` successful);
    - `environment.json`, `image_digest.txt`, `model_base.txt`,
      `model_turbo.txt`, and `SHA256SUMS`.

- **How to check**: verify `sha256sum -c SHA256SUMS`; compare `image_digest.txt`
  and the model revisions with the measured-environment table; for each table
  cell, pick the newest `raw/*.json` entry with `failed_requests == 0` and compare
  `result.latency_median`; for the probe, confirm each JSONL has five
  `status=200` rows (its median is a spot check, not the table N); confirm
  `delta_mb = peak_mb - baseline_mb`; check that sample dimensions match the
  workload resolution; and copy `replay/tests/qwen2.1 temp/` into `<repo>/tests/`
  to rerun any table cell with the exact prompts and condition images. The
  `replay/clean_checkout/` log records the public CLI edit replay from a
  detached worktree with no tracked changes.
- **Without the bundle**: rerun the Command and Benchmark client with the same
  image digest and inputs. Table values are comparable within the limits above.
- **Scope**: only A3 was remeasured on v0.34.0; A2/A5 and the 910B1 numbers are
  historical and must not be read as measurements from this image.

## Benchmarks (measured)

This section reports measured online-serving performance on one A3 node (16 Ascend
NPUs; the test uses a subset of free cards) for Qwen-Image-2.1 (20 steps) and Qwen-Image-2.1-Turbo (fixed 8-step
distilled schedule).

**Purpose**: quantify text-to-image and multi-image edit latency and speedups
across TP1, TP2, SP2, and SP4, verify the Turbo-versus-base gain, and show how
resolution and the condition-image count affect latency.

**Method**: prompts and condition images are fixed. Each workload sends one
warmup request (dropped; it absorbs first-use kernel compilation), then N
measured requests at concurrency 1. Client-side end-to-end latency (median as
the primary metric, plus P95/P99), QPS, and peak memory are recorded. The server
is started separately for TP1, TP2, SP2, and SP4; table values are medians for
that configuration.

**Steps**:

1. Start the server: `vllm serve <model> --omni --enforce-eager --trust-remote-code`,
   adding `--num-gpus`, `--tensor-parallel-size`, or the Ulysses flags for the
   chosen profile, and wait for the port;
2. Send requests per workload: text-to-image via `/v1/images/generations`,
   multi-image edit via `/v1/images/edits` (1–4 condition images);
3. After one warmup per workload, measure N requests and write the raw result
   records;
4. Aggregate into the latency, speedup, and detail tables; only fully successful
   (`failed=0`) records are used, and failed requests are excluded.

### Measured environment

| Hardware | Image | digest | vllm-omni tag | commit | CANN | torch_npu | Measured at |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 910 | quay.io/ascend/vllm-omni:v0.34.0-a3 | sha256:584e105786b3 | v0.34.0 | 06a28821a7f7 | CANN 9.3.0 | 2.10.0.post7 | 2026-12-07 |

### Text-to-image latency (s, median)

| Model | Workload | Steps | N | TP1 | TP2 | SP2 | SP4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 1024x1024 | 50 | 5 | 15.35 | 9.37 | 9.39 | 5.62 |
| base | 512x512 | 20 | 20 | 1.75 | 1.35 | 1.37 | 1.40 |
| base | 1024x1024 | 20 | 20 | 6.34 | 4.06 | 4.04 | 2.52 |
| base | 1280x704 | 20 | 20 | 5.35 | 3.55 | 3.49 | 2.24 |
| base | 1536x1536 | 20 | 20 | 17.19 | 9.99 | 9.80 | 5.31 |
| base | 2048x2048 | 20 | 5 | 39.06 | 22.09 | 21.28 | 11.47 |
| turbo | 512x512 | 8 | 20 | 0.77 | 0.66 | 0.70 | 0.78 |
| turbo | 1024x1024 | 8 | 20 | 2.71 | 1.88 | 1.89 | 1.28 |
| turbo | 1280x704 | 8 | 20 | 2.29 | 1.70 | 1.67 | 1.12 |
| turbo | 1536x1536 | 8 | 20 | 7.27 | 4.47 | 4.40 | 2.60 |
| turbo | 2048x2048 | 8 | 5 | 16.37 | 9.65 | 9.35 | 5.32 |

### Multi-image edit latency (s, median)

| Model | Workload | Steps | N | TP1 | TP2 | SP2 | SP4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 1024x1024, 1 img | 20 | 10 | 8.14 | 5.21 | 5.21 | 3.55 |
| base | 1024x1024, 2 img | 20 | 10 | 10.09 | 6.39 | 6.46 | 6.16 |
| base | 1024x1024, 3 img | 20 | 10 | 12.13 | 7.74 | 7.93 | 7.11 |
| base | 1024x1024, 4 img | 20 | 10 | 14.23 | 9.03 | 9.47 | 8.79 |
| turbo | 1024x1024, 1 img | 8 | 10 | 3.77 | 2.66 | 2.88 | 2.10 |
| turbo | 1024x1024, 2 img | 8 | 10 | 4.93 | 3.38 | 3.71 | 2.93 |
| turbo | 1024x1024, 3 img | 8 | 10 | 6.17 | 4.39 | 4.76 | 3.78 |
| turbo | 1024x1024, 4 img | 8 | 10 | 7.50 | 5.30 | 5.90 | 4.58 |

### base/turbo speedup (base median ÷ turbo median; >1 means turbo is faster)

| Workload | Task | TP1 speedup | TP2 speedup | SP2 speedup | SP4 speedup |
| --- | --- | --- | --- | --- | --- |
| 512x512 | Text-to-image | 2.28× | 2.05× | 1.95× | 1.80× |
| 1024x1024 | Text-to-image | 2.34× | 2.16× | 2.14× | 1.97× |
| 1280x704 | Text-to-image | 2.33× | 2.09× | 2.09× | 2.00× |
| 1536x1536 | Text-to-image | 2.36× | 2.24× | 2.23× | 2.04× |
| 2048x2048 | Text-to-image | 2.39× | 2.29× | 2.28× | 2.15× |
| 1024x1024, 1 img | Multi-image edit | 2.16× | 1.96× | 1.81× | 1.69× |
| 1024x1024, 2 img | Multi-image edit | 2.05× | 1.89× | 1.74× | 2.10× |
| 1024x1024, 3 img | Multi-image edit | 1.97× | 1.76× | 1.66× | 1.88× |
| 1024x1024, 4 img | Multi-image edit | 1.90× | 1.71× | 1.60× | 1.92× |

### TP1 ÷ TP2/SP speedup (>1 means multi-card is faster)

| Model | Task | Workload | TP2 speedup | SP2 speedup | SP4 speedup |
| --- | --- | --- | --- | --- | --- |
| base | Text-to-image | 512x512 | 1.30× | 1.28× | 1.25× |
| base | Text-to-image | 1024x1024 | 1.56× | 1.57× | 2.51× |
| base | Text-to-image | 1280x704 | 1.51× | 1.54× | 2.39× |
| base | Text-to-image | 1536x1536 | 1.72× | 1.76× | 3.24× |
| base | Text-to-image | 2048x2048 | 1.77× | 1.84× | 3.40× |
| base | Multi-image edit | 1024x1024, 1 img | 1.56× | 1.56× | 2.30× |
| base | Multi-image edit | 1024x1024, 2 img | 1.58× | 1.56× | 1.64× |
| base | Multi-image edit | 1024x1024, 3 img | 1.57× | 1.53× | 1.71× |
| base | Multi-image edit | 1024x1024, 4 img | 1.58× | 1.50× | 1.62× |
| turbo | Text-to-image | 512x512 | 1.16× | 1.09× | 0.98× |
| turbo | Text-to-image | 1024x1024 | 1.44× | 1.44× | 2.12× |
| turbo | Text-to-image | 1280x704 | 1.35× | 1.37× | 2.05× |
| turbo | Text-to-image | 1536x1536 | 1.63× | 1.65× | 2.79× |
| turbo | Text-to-image | 2048x2048 | 1.70× | 1.75× | 3.08× |
| turbo | Multi-image edit | 1024x1024, 1 img | 1.42× | 1.31× | 1.79× |
| turbo | Multi-image edit | 1024x1024, 2 img | 1.46× | 1.33× | 1.68× |
| turbo | Multi-image edit | 1024x1024, 3 img | 1.41× | 1.30× | 1.63× |
| turbo | Multi-image edit | 1024x1024, 4 img | 1.42× | 1.27× | 1.64× |

### Memory usage (npu-smi baseline/peak)

| Par. | Model | Task | Resolution | Devices | Avg baseline (MB) | Avg peak (MB) | Avg delta (MB) | Total delta (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TP1 | base | Multi-image edit | 1024x1024 | 1 | 3176 | 48583 | 45407 | 45407 |
| TP2 | base | Multi-image edit | 1024x1024 | 2 | 8556 | 38205 | 29649 | 59298 |
| SP2 | base | Multi-image edit | 1024x1024 | 2 | 5632 | 50040 | 44408 | 88816 |
| SP4 | base | Multi-image edit | 1024x1024 | 4 | 3684 | 49320 | 45636 | 182544 |
| TP1 | base | Text-to-image | 1024x1024 | 1 | 3174 | 40716 | 37542 | 37542 |
| TP1 | base | Text-to-image | 1536x1536 | 1 | 3540 | 48005 | 44465 | 44465 |
| TP1 | base | Text-to-image | 2048x2048 | 1 | 3175 | 57819 | 54644 | 54644 |
| TP1 | base | Text-to-image | 512x512 | 1 | 3175 | 35923 | 32748 | 32748 |
| TP2 | base | Text-to-image | 1024x1024 | 2 | 8520 | 34084 | 25564 | 51127 |
| TP2 | base | Text-to-image | 1536x1536 | 2 | 8306 | 41536 | 33229 | 66458 |
| TP2 | base | Text-to-image | 2048x2048 | 2 | 8570 | 51465 | 42895 | 85790 |
| TP2 | base | Text-to-image | 512x512 | 2 | 3034 | 29646 | 26612 | 53225 |
| SP2 | base | Text-to-image | 1024x1024 | 2 | 4607 | 41159 | 36552 | 73104 |
| SP2 | base | Text-to-image | 1536x1536 | 2 | 4092 | 48615 | 44522 | 89045 |
| SP2 | base | Text-to-image | 2048x2048 | 2 | 4607 | 58564 | 53957 | 107914 |
| SP2 | base | Text-to-image | 512x512 | 2 | 3033 | 36674 | 33641 | 67282 |
| SP4 | base | Text-to-image | 1024x1024 | 4 | 3309 | 41241 | 37932 | 151727 |
| SP4 | base | Text-to-image | 1536x1536 | 4 | 3083 | 48592 | 45510 | 182038 |
| SP4 | base | Text-to-image | 2048x2048 | 4 | 5165 | 59576 | 54411 | 217644 |
| SP4 | base | Text-to-image | 512x512 | 4 | 3027 | 36717 | 33690 | 134760 |
| TP1 | turbo | Multi-image edit | 1024x1024 | 1 | 3176 | 48583 | 45407 | 45407 |
| TP2 | turbo | Multi-image edit | 1024x1024 | 2 | 8478 | 38204 | 29727 | 59454 |
| SP2 | turbo | Multi-image edit | 1024x1024 | 2 | 3037 | 50041 | 47004 | 94008 |
| SP4 | turbo | Multi-image edit | 1024x1024 | 4 | 4590 | 49362 | 44773 | 179091 |
| TP1 | turbo | Text-to-image | 1024x1024 | 1 | 3169 | 40712 | 37543 | 37543 |
| TP1 | turbo | Text-to-image | 2048x2048 | 1 | 3176 | 57821 | 54645 | 54645 |
| TP2 | turbo | Text-to-image | 1024x1024 | 2 | 8015 | 34080 | 26066 | 52131 |
| TP2 | turbo | Text-to-image | 2048x2048 | 2 | 8230 | 51467 | 43237 | 86474 |
| SP2 | turbo | Text-to-image | 1024x1024 | 2 | 5116 | 41158 | 36042 | 72085 |
| SP2 | turbo | Text-to-image | 2048x2048 | 2 | 3784 | 58564 | 54779 | 109558 |
| SP4 | turbo | Text-to-image | 1024x1024 | 4 | 4588 | 41240 | 36652 | 146608 |
| SP4 | turbo | Text-to-image | 2048x2048 | 4 | 4078 | 58522 | 54444 | 217775 |

### Detail (all completed cells)

| Model | Par. | Task | Workload | N | Median (s) | Mean (s) | P95 (s) | P99 (s) | QPS | Peak mem (MB) | Completed | Failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | sp2 | Text-to-image | 1024x1024 | 5 | 3.98 | 4.00 | 4.07 | 4.08 | 0.250 | 0 | 5 | 0 |
| base | sp2 | Text-to-image | 1024x1024 | 5 | 9.39 | 9.40 | 9.42 | 9.42 | 0.106 | 0 | 5 | 0 |
| base | sp2 | Multi-image edit | 1024x1024, 1 img | 10 | 5.21 | 5.21 | 5.25 | 5.25 | 0.192 | 0 | 10 | 0 |
| base | sp2 | Multi-image edit | 1024x1024, 2 img | 10 | 6.46 | 6.47 | 6.53 | 6.55 | 0.155 | 0 | 10 | 0 |
| base | sp2 | Multi-image edit | 1024x1024, 3 img | 10 | 7.93 | 7.91 | 8.06 | 8.10 | 0.126 | 0 | 10 | 0 |
| base | sp2 | Multi-image edit | 1024x1024, 4 img | 10 | 9.47 | 9.46 | 9.56 | 9.58 | 0.106 | 0 | 10 | 0 |
| base | sp2 | Text-to-image | 1024x1024 | 20 | 4.04 | 4.04 | 4.14 | 4.15 | 0.247 | 0 | 20 | 0 |
| base | sp2 | Text-to-image | 1280x704 | 20 | 3.49 | 3.48 | 3.52 | 3.55 | 0.287 | 0 | 20 | 0 |
| base | sp2 | Text-to-image | 1536x1536 | 20 | 9.80 | 9.80 | 9.89 | 9.91 | 0.102 | 0 | 20 | 0 |
| base | sp2 | Text-to-image | 2048x2048 | 5 | 21.28 | 21.28 | 21.37 | 21.38 | 0.047 | 0 | 5 | 0 |
| base | sp2 | Text-to-image | 512x512 | 20 | 1.37 | 1.38 | 1.46 | 1.51 | 0.727 | 0 | 20 | 0 |
| base | sp4 | Text-to-image | 1024x1024 | 5 | 2.47 | 2.48 | 2.54 | 2.56 | 0.403 | 0 | 5 | 0 |
| base | sp4 | Text-to-image | 1024x1024 | 5 | 5.62 | 5.62 | 5.68 | 5.69 | 0.178 | 0 | 5 | 0 |
| base | sp4 | Multi-image edit | 1024x1024, 1 img | 10 | 3.55 | 3.52 | 3.73 | 3.74 | 0.284 | 0 | 10 | 0 |
| base | sp4 | Multi-image edit | 1024x1024, 2 img | 10 | 6.16 | 5.84 | 6.64 | 6.67 | 0.171 | 0 | 10 | 0 |
| base | sp4 | Multi-image edit | 1024x1024, 3 img | 10 | 7.11 | 6.94 | 8.32 | 8.52 | 0.144 | 0 | 10 | 0 |
| base | sp4 | Multi-image edit | 1024x1024, 4 img | 10 | 8.79 | 8.79 | 9.85 | 9.88 | 0.114 | 0 | 10 | 0 |
| base | sp4 | Text-to-image | 1024x1024 | 20 | 2.52 | 2.53 | 2.58 | 2.58 | 0.396 | 0 | 20 | 0 |
| base | sp4 | Text-to-image | 1280x704 | 20 | 2.24 | 2.25 | 2.31 | 2.31 | 0.445 | 0 | 20 | 0 |
| base | sp4 | Text-to-image | 1536x1536 | 20 | 5.31 | 5.32 | 5.39 | 5.42 | 0.188 | 0 | 20 | 0 |
| base | sp4 | Text-to-image | 2048x2048 | 5 | 11.47 | 11.46 | 11.56 | 11.57 | 0.087 | 0 | 5 | 0 |
| base | sp4 | Text-to-image | 512x512 | 20 | 1.40 | 1.40 | 1.50 | 1.50 | 0.714 | 0 | 20 | 0 |
| base | tp1 | Text-to-image | 1024x1024 | 5 | 6.29 | 6.29 | 6.29 | 6.29 | 0.159 | 0 | 5 | 0 |
| base | tp1 | Text-to-image | 1024x1024 | 5 | 15.35 | 15.35 | 15.35 | 15.35 | 0.065 | 0 | 5 | 0 |
| base | tp1 | Multi-image edit | 1024x1024, 1 img | 10 | 8.14 | 8.15 | 8.15 | 8.15 | 0.123 | 0 | 10 | 0 |
| base | tp1 | Multi-image edit | 1024x1024, 2 img | 10 | 10.09 | 10.09 | 10.10 | 10.10 | 0.099 | 0 | 10 | 0 |
| base | tp1 | Multi-image edit | 1024x1024, 3 img | 10 | 12.13 | 12.13 | 12.14 | 12.14 | 0.082 | 0 | 10 | 0 |
| base | tp1 | Multi-image edit | 1024x1024, 4 img | 10 | 14.23 | 14.23 | 14.24 | 14.24 | 0.070 | 0 | 10 | 0 |
| base | tp1 | Text-to-image | 1024x1024 | 20 | 6.34 | 6.34 | 6.34 | 6.34 | 0.158 | 0 | 20 | 0 |
| base | tp1 | Text-to-image | 1280x704 | 20 | 5.35 | 5.35 | 5.36 | 5.36 | 0.187 | 0 | 20 | 0 |
| base | tp1 | Text-to-image | 1536x1536 | 20 | 17.19 | 17.18 | 17.20 | 17.20 | 0.058 | 0 | 20 | 0 |
| base | tp1 | Text-to-image | 2048x2048 | 5 | 39.06 | 39.06 | 39.07 | 39.07 | 0.026 | 0 | 5 | 0 |
| base | tp1 | Text-to-image | 512x512 | 20 | 1.75 | 1.75 | 1.75 | 1.75 | 0.572 | 0 | 20 | 0 |
| base | tp2 | Text-to-image | 1024x1024 | 5 | 4.00 | 4.02 | 4.08 | 4.08 | 0.249 | 0 | 5 | 0 |
| base | tp2 | Text-to-image | 1024x1024 | 5 | 9.37 | 9.38 | 9.40 | 9.41 | 0.107 | 0 | 5 | 0 |
| base | tp2 | Multi-image edit | 1024x1024, 1 img | 10 | 5.21 | 5.21 | 5.28 | 5.30 | 0.192 | 0 | 10 | 0 |
| base | tp2 | Multi-image edit | 1024x1024, 2 img | 10 | 6.39 | 6.39 | 6.51 | 6.52 | 0.156 | 0 | 10 | 0 |
| base | tp2 | Multi-image edit | 1024x1024, 3 img | 10 | 7.74 | 7.73 | 7.81 | 7.82 | 0.129 | 0 | 10 | 0 |
| base | tp2 | Multi-image edit | 1024x1024, 4 img | 10 | 9.03 | 9.01 | 9.15 | 9.15 | 0.111 | 0 | 10 | 0 |
| base | tp2 | Text-to-image | 1024x1024 | 20 | 4.06 | 4.06 | 4.13 | 4.17 | 0.247 | 0 | 20 | 0 |
| base | tp2 | Text-to-image | 1280x704 | 20 | 3.55 | 3.56 | 3.63 | 3.64 | 0.281 | 0 | 20 | 0 |
| base | tp2 | Text-to-image | 1536x1536 | 20 | 9.99 | 9.99 | 10.09 | 10.09 | 0.100 | 0 | 20 | 0 |
| base | tp2 | Text-to-image | 2048x2048 | 5 | 22.09 | 22.05 | 22.13 | 22.14 | 0.045 | 0 | 5 | 0 |
| base | tp2 | Text-to-image | 512x512 | 20 | 1.35 | 1.36 | 1.44 | 1.45 | 0.735 | 0 | 20 | 0 |
| turbo | sp2 | Text-to-image | 1024x1024 | 5 | 1.84 | 1.84 | 1.89 | 1.89 | 0.543 | 0 | 5 | 0 |
| turbo | sp2 | Multi-image edit | 1024x1024, 1 img | 10 | 2.88 | 2.87 | 2.91 | 2.92 | 0.349 | 0 | 10 | 0 |
| turbo | sp2 | Multi-image edit | 1024x1024, 2 img | 10 | 3.71 | 3.70 | 3.79 | 3.80 | 0.271 | 0 | 10 | 0 |
| turbo | sp2 | Multi-image edit | 1024x1024, 3 img | 10 | 4.76 | 4.75 | 4.87 | 4.89 | 0.210 | 0 | 10 | 0 |
| turbo | sp2 | Multi-image edit | 1024x1024, 4 img | 10 | 5.90 | 6.13 | 7.00 | 7.06 | 0.163 | 0 | 10 | 0 |
| turbo | sp2 | Text-to-image | 1024x1024 | 20 | 1.89 | 1.89 | 1.96 | 1.97 | 0.530 | 0 | 20 | 0 |
| turbo | sp2 | Text-to-image | 1280x704 | 20 | 1.67 | 1.67 | 1.71 | 1.71 | 0.600 | 0 | 20 | 0 |
| turbo | sp2 | Text-to-image | 1536x1536 | 20 | 4.40 | 4.40 | 4.50 | 4.51 | 0.227 | 0 | 20 | 0 |
| turbo | sp2 | Text-to-image | 2048x2048 | 5 | 9.35 | 9.35 | 9.46 | 9.48 | 0.107 | 0 | 5 | 0 |
| turbo | sp2 | Text-to-image | 512x512 | 20 | 0.70 | 0.71 | 0.79 | 0.79 | 1.410 | 0 | 20 | 0 |
| turbo | sp4 | Text-to-image | 1024x1024 | 5 | 1.22 | 1.22 | 1.24 | 1.24 | 0.817 | 0 | 5 | 0 |
| turbo | sp4 | Multi-image edit | 1024x1024, 1 img | 10 | 2.10 | 2.10 | 2.17 | 2.18 | 0.477 | 0 | 10 | 0 |
| turbo | sp4 | Multi-image edit | 1024x1024, 2 img | 10 | 2.93 | 2.96 | 3.14 | 3.19 | 0.338 | 0 | 10 | 0 |
| turbo | sp4 | Multi-image edit | 1024x1024, 3 img | 10 | 3.78 | 3.78 | 3.90 | 3.90 | 0.265 | 0 | 10 | 0 |
| turbo | sp4 | Multi-image edit | 1024x1024, 4 img | 10 | 4.58 | 4.62 | 4.82 | 4.83 | 0.216 | 0 | 10 | 0 |
| turbo | sp4 | Text-to-image | 1024x1024 | 20 | 1.28 | 1.29 | 1.36 | 1.38 | 0.777 | 0 | 20 | 0 |
| turbo | sp4 | Text-to-image | 1280x704 | 20 | 1.12 | 1.12 | 1.17 | 1.18 | 0.893 | 0 | 20 | 0 |
| turbo | sp4 | Text-to-image | 1536x1536 | 20 | 2.60 | 2.60 | 2.65 | 2.65 | 0.385 | 0 | 20 | 0 |
| turbo | sp4 | Text-to-image | 2048x2048 | 5 | 5.32 | 5.40 | 5.64 | 5.67 | 0.185 | 0 | 5 | 0 |
| turbo | sp4 | Text-to-image | 512x512 | 20 | 0.78 | 0.78 | 0.88 | 0.90 | 1.285 | 0 | 20 | 0 |
| turbo | tp1 | Text-to-image | 1024x1024 | 5 | 2.67 | 2.67 | 2.67 | 2.67 | 0.375 | 0 | 5 | 0 |
| turbo | tp1 | Multi-image edit | 1024x1024, 1 img | 10 | 3.77 | 3.77 | 3.77 | 3.77 | 0.265 | 0 | 10 | 0 |
| turbo | tp1 | Multi-image edit | 1024x1024, 2 img | 10 | 4.93 | 4.93 | 4.94 | 4.94 | 0.203 | 0 | 10 | 0 |
| turbo | tp1 | Multi-image edit | 1024x1024, 3 img | 10 | 6.17 | 6.17 | 6.18 | 6.19 | 0.162 | 0 | 10 | 0 |
| turbo | tp1 | Multi-image edit | 1024x1024, 4 img | 10 | 7.50 | 7.50 | 7.51 | 7.51 | 0.133 | 0 | 10 | 0 |
| turbo | tp1 | Text-to-image | 1024x1024 | 20 | 2.71 | 2.71 | 2.72 | 2.72 | 0.369 | 0 | 20 | 0 |
| turbo | tp1 | Text-to-image | 1280x704 | 20 | 2.29 | 2.29 | 2.30 | 2.30 | 0.436 | 0 | 20 | 0 |
| turbo | tp1 | Text-to-image | 1536x1536 | 20 | 7.27 | 7.27 | 7.28 | 7.28 | 0.138 | 0 | 20 | 0 |
| turbo | tp1 | Text-to-image | 2048x2048 | 5 | 16.37 | 16.36 | 16.38 | 16.38 | 0.061 | 0 | 5 | 0 |
| turbo | tp1 | Text-to-image | 512x512 | 20 | 0.77 | 0.77 | 0.77 | 0.77 | 1.306 | 0 | 20 | 0 |
| turbo | tp2 | Text-to-image | 1024x1024 | 5 | 1.87 | 1.87 | 1.88 | 1.88 | 0.536 | 0 | 5 | 0 |
| turbo | tp2 | Multi-image edit | 1024x1024, 1 img | 10 | 2.66 | 2.65 | 2.70 | 2.72 | 0.377 | 0 | 10 | 0 |
| turbo | tp2 | Multi-image edit | 1024x1024, 2 img | 10 | 3.38 | 3.40 | 3.50 | 3.51 | 0.294 | 0 | 10 | 0 |
| turbo | tp2 | Multi-image edit | 1024x1024, 3 img | 10 | 4.39 | 4.40 | 4.61 | 4.65 | 0.227 | 0 | 10 | 0 |
| turbo | tp2 | Multi-image edit | 1024x1024, 4 img | 10 | 5.30 | 5.24 | 5.42 | 5.43 | 0.191 | 0 | 10 | 0 |
| turbo | tp2 | Text-to-image | 1024x1024 | 20 | 1.88 | 1.88 | 1.92 | 1.92 | 0.533 | 0 | 20 | 0 |
| turbo | tp2 | Text-to-image | 1280x704 | 20 | 1.70 | 1.69 | 1.76 | 1.77 | 0.593 | 0 | 20 | 0 |
| turbo | tp2 | Text-to-image | 1536x1536 | 20 | 4.47 | 4.46 | 4.50 | 4.52 | 0.224 | 0 | 20 | 0 |
| turbo | tp2 | Text-to-image | 2048x2048 | 5 | 9.65 | 9.61 | 9.74 | 9.75 | 0.104 | 0 | 5 | 0 |
| turbo | tp2 | Text-to-image | 512x512 | 20 | 0.66 | 0.67 | 0.72 | 0.75 | 1.501 | 0 | 20 | 0 |

## Notes

- **TP2 observation**: on this A3 node TP2 is about 1.5× faster than TP1, which
  differs from the 910B1 recipe's historical "TP2 ≈ TP1" result; treat it as a
  hardware/version observation and re-measure on one machine before drawing a
  conclusion.
- **Memory**: the NPU response does not provide `usage.peak_memory_mb`; the
  detail column cannot support memory claims. Use the `npu-smi` baseline/peak
  method described in Reproducibility.
- **Memory table**: values are averaged across the dies used by one test; `Devices` is the die count; `avg delta = avg peak − avg baseline`, and delta is the number to use on shared cards; Total delta is the sum across the dies of a test.
- **Memory vs parallelism**: Ulysses (SP) shards the sequence/tokens, not the weights; every rank still holds the full text encoder/DiT/VAE. At batch 1 the activation share is small, so SP4's per-die delta is close to TP1, while TP2 is clearly lower because it shards weights. SP4 buys latency, not per-die memory; by total delta, SP2/SP4 are higher.
- **2048² extreme tier**: run separately. SP4 remains the fastest tier at 2048²; memory is reported from `npu-smi` baseline/peak.
- **Quality scope**: this evidence covers latency, speedup, and memory only;
  no PSNR/LPIPS or paired input/output quality check is claimed.
- **Limits**: single machine, single measurement session, shared host;
  differences below about 5% are noise, especially the 512² four-card cell.
- **Reference baseline (historical)**: the Turbo TP1 2.67 s, SP4 1.47 s and base
  TP1 6.25 s, SP4 2.87 s in `Qwen-Image-2.1-NPU.md` come from 910B1 / vLLM
  0.32.0, not from this image.

## Supported features

| Capability | Status | Notes |
| - | - | - |
| TP1 / TP2 / SP2 / SP4 serving | ✅ measured on A3 | TP2 is the tensor-parallel reference; SP2/SP4 are Ulysses |
| Multi-image edit with 1–4 condition images | ✅ measured on A3 | Pipeline accepts up to 10 |
| Turbo fixed 8-step schedule | ✅ measured on A3 | Executed from the checkpoint's `sample_sigmas` |
| FP8 | ❌ | No FP8 on 910B family |
| Cache-DiT / TeaCache | ❌ | This pipeline registers no cache acceleration |

See [`diffusion_features.md`](/docs/user_guide/diffusion_features.md) for the shared
feature guide.

## Additional resources

- [Qwen-Image-2.1.md](/recipes/Qwen/Qwen-Image-2.1.md) — GPU guide (CUDA graphs, FP8, prefix KV cache)
- [Qwen-Image-2.1-NPU.md](/recipes/Qwen/Qwen-Image-2.1-NPU.md) — 910B1 historical NPU reference
- [NPU installation](/docs/getting_started/installation/npu.md)
