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

Edit manifests contain 3–5 prompts; `N` counts requests, so the client cycles
the prompts when `N` is larger than the manifest size.

The prompts and condition images are under `/path/to/Qwen-Image-2.1/examples/`; the
automation harness is internal and is not synced to the repository.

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
| Physical cards | 16 |
| HBM per die | 64 GB |
| Visible dies per profile | 1 (TP1), 2 (TP2/SP2), 4 (SP4) |
| Interconnect | HCCS |
| Qualification scope | Single node; exclusive selected dies; align `npu-smi` before/after on shared hosts |

## Software environment

| Item | Value |
| - | - |
| Image | `quay.io/ascend/vllm-omni:v0.34.0-a3` (digest `sha256:584e105786b352505427ef81b9080b90267e12114462221f3db41b7988eb044b`) |
| OS | Ubuntu from the image |
| vLLM / vLLM-Ascend | 0.34.0 (in the image) |
| vLLM-Omni | v0.34.0 (upstream `vllm-project/vllm-omni` tag `v0.34.0`, commit `06a28821a`) |
| Runtime | CANN 9.3.0, `torch_npu` 2.10.0.post7, PyTorch 2.10.0+cpu, `triton_ascend` 3.6.0.post2 |
| Driver | Ascend HDK 25.5.0 |
| Environment | `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` |

## Command

Required tools: `git`, `docker`, `curl`, `tar`, `jq`, `base64`, `python3`.

### 1. Start the container (TP1 example)

```bash
docker run --rm --name vllm-omni-npu --shm-size=64g \
  --device /dev/davinci0 --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /data:/data -p 8091:8091 -it quay.io/ascend/vllm-omni:v0.34.0-a3 bash
```

This is the single-die TP1 example. For TP2/SP2/SP4, add the matching
`--device /dev/davinciN` flags; see the profile table below.

### 2. Install vLLM-Omni and client dependencies

```bash
git clone -b v0.34.0 https://github.com/vllm-project/vllm-omni.git /data/vllm-omni
cd /data/vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e . --no-build-isolation
pip install pandas pillow aiohttp tqdm requests
```

### 3. Start the server (TP1)

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0

vllm serve Qwen/Qwen-Image-2.1-Turbo --omni --host 0.0.0.0 --port 8091 \
  --served-model-name Qwen/Qwen-Image-2.1-Turbo \
  --num-gpus 1 --enforce-eager --trust-remote-code
```

`Qwen/Qwen-Image-2.1-Turbo` is the public model ID. To serve the base model,
use `Qwen/Qwen-Image-2.1` and set 20 steps per request.

To pre-download the exact checkpoints used here:

```bash
pip install -U huggingface_hub

export QWEN21_MODEL=/path/to/Qwen-Image-2.1
export QWEN21_TURBO=/path/to/Qwen-Image-2.1-Turbo

hf download Qwen/Qwen-Image-2.1 \
  --revision b3179ad355be050328e483a9dfdd9e60cd62adfa \
  --local-dir "$QWEN21_MODEL"

hf download Qwen/Qwen-Image-2.1-Turbo \
  --revision fc13ba1986fcb905854dc8de2f52eee395f49b5b \
  --local-dir "$QWEN21_TURBO"
```

If you use the local checkpoints, replace `Qwen/Qwen-Image-2.1-Turbo` in the
serve command with `"$QWEN21_TURBO"` and keep `--served-model-name`.

### Serve profiles

| Profile | Example visible dies | `--num-gpus` | Additional flags |
| - | - | -: | - |
| TP1 | `0` | 1 | — |
| TP2 | `0,1` | 2 | `--tensor-parallel-size 2` |
| SP2 | `0,1` | 2 | `--ulysses-degree 2 --ulysses-mode strict` |
| SP4 | `0-3` | 4 | `--ulysses-degree 4 --ulysses-mode strict` |

The die ids above are examples. Use `npu-smi` to pick free dies, set
`ASCEND_RT_VISIBLE_DEVICES` to those visible dies, and add the matching
`--device /dev/davinciN` flags to `docker run`.

Set the replay paths once:

```bash
export QWEN21_MODEL=/path/to/Qwen-Image-2.1
export ASSETS="$QWEN21_MODEL/examples/assets"
export PROMPTS="$QWEN21_MODEL/examples/prompts"
```

`QWEN21_MODEL/examples` is user-provided and must contain `assets/` and
`prompts/`. The exact fixtures used here are in the evidence bundle under
`replay/examples/Qwen-Image-2.1/`. Run the client commands from the repository root.

### Benchmark client

Text-to-image (20 prompts, one warmup discarded):

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --host 127.0.0.1 --port 8091 --model Qwen/Qwen-Image-2.1-Turbo \
  --endpoint /v1/images/generations --task t2i \
  --dataset custom --dataset-path "$PROMPTS/t2i.jsonl" \
  --num-prompts 20 --warmup-requests 1 \
  --width 1024 --height 1024 --num-inference-steps 8 --seed 42 \
  --output-file t2i_1024_metrics.json
```

Multi-image edit (10 requests over 3 prompts, one warmup discarded):

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --host 127.0.0.1 --port 8091 --model Qwen/Qwen-Image-2.1-Turbo \
  --endpoint /v1/images/edits --task i2i \
  --dataset custom \
  --dataset-path "$PROMPTS/edit4.jsonl" \
  --num-prompts 10 --warmup-requests 1 \
  --width 1024 --height 1024 --num-inference-steps 8 --seed 42 \
  --output-file edit4_metrics.json
```

The full matrix and derived speedup tables are in the evidence bundle
(`raw/*.json`); this recipe keeps the latency and memory summaries.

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
  -F image=@"$ASSETS/ref1.png" -F image=@"$ASSETS/ref2.png" -F seed=42 \
  | jq -r '.data[0].b64_json' | base64 -d > edit.png
```

The edit images come from `$ASSETS`. Run this from the repository root.
the repository root. Expected results: `out.png` and `edit.png` are non-empty
PNG files, and the API returns `200` with `data[0].b64_json`. Representative
outputs are in `evidence/sample_*.jpg` in the evidence bundle.

## Reproducibility

- **Image and versions**: tag `quay.io/ascend/vllm-omni:v0.34.0-a3`, digest in the
  measured-environment table; vLLM-Omni is the upstream `v0.34.0` tag
  (`06a28821a`), vLLM 0.34.0. Collect the digest with:

  ```bash
  docker image inspect quay.io/ascend/vllm-omni:v0.34.0-a3 \
    --format '{{.Id}} {{index .RepoDigests 0}}'
  ```

- **Model revisions**: the quickstart uses public IDs. Exact replay pins
  `Qwen/Qwen-Image-2.1@b3179ad355be050328e483a9dfdd9e60cd62adfa` and
  `Qwen/Qwen-Image-2.1-Turbo@fc13ba1986fcb905854dc8de2f52eee395f49b5b`,
  alongside the image digest.
- **Measurement definition**: one warmup request per workload (dropped; absorbs
  first-use compilation), then N measured requests from the fixed-input table at
  concurrency 1. The primary metric is the client-side end-to-end median, with
  P95/P99 and QPS; engine-side `OmniTiming ... engine=` values are extracted
  separately and never mixed with the client basis. Only fully successful
  (`failed=0`) records are used.
- **Evidence bundle**: the PR attaches a tar archive with:
    - `raw/*.json` — full benchmark records (N=20/10/5), including the matrix
      and derived speedups;
    - `evidence/per_request_*.jsonl` — a 5-request probe per profile/workload,
      with `i`, `status`, and `latency_s`;
    - `evidence/npu_mem_*.json` — per-device `baseline_mb`, `peak_mb`, and
      `delta_mb`;
    - `evidence/omni_timing_*.txt` — server-side `OmniTiming` lines;
    - `evidence/sample_*.jpg` — output previews at the original dimensions;
    - `replay/examples/Qwen-Image-2.1/` — fixed prompts and condition images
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
  workload resolution. The replay inputs are under `$QWEN21_MODEL/examples/`.
  to rerun any table cell with the exact prompts and condition images. The
  `replay/clean_checkout/` log records the public CLI edit replay from a
  detached worktree with no tracked changes.
- **Without the bundle**: rerun the Command and Benchmark client with the same
  image digest and inputs. Table values are comparable within the limits above.
- **Scope**: only A3 was remeasured on v0.34.0; A2/A5 and the 910B1 numbers are
  historical and must not be read as measurements from this image.

## Benchmarks (measured)

This section reports measured online-serving performance on one A3 node with 16
physical cards; each profile uses 1, 2, or 4 visible dies. It covers
Qwen-Image-2.1 (20 steps) and Qwen-Image-2.1-Turbo (fixed 8-step schedule).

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
4. Record the latency and memory summaries; the full per-cell records and
   derived speedups are kept in the evidence bundle.

### Measured environment

| Hardware | Image | digest | vllm-omni tag | commit | CANN | torch_npu | Measured at |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 910 | quay.io/ascend/vllm-omni:v0.34.0-a3 | sha256:584e105786b352505427ef81b9080b90267e12114462221f3db41b7988eb044b | v0.34.0 | 06a28821a7f7 | CANN 9.3.0 | 2.10.0.post7 | 2026-12-07 |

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

The full per-cell records and derived speedup tables are in the evidence
bundle (`raw/*.json`); the tables above are the latency and memory summaries.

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
