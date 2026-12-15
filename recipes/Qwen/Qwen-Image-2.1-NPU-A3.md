# Qwen-Image-2.1 / 2.1-Turbo on Ascend A3

> Text-to-image and multi-image edit serving on one 16-card Atlas 800I A3 node with vLLM-Omni v0.34.0.

## Summary

- Vendor: Qwen
- Model: [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1),
  [`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (8-step distilled)
- Task: text-to-image and multi-image edit (up to 10 condition images)
- Mode: OpenAI-compatible online serving (`/v1/images/generations`, `/v1/images/edits`)
- Hardware: Atlas 800I A3, Ascend 910B family, 64 GB HBM per die
- Maintainer: Community
- Measurement scope: A3 only, image `quay.io/ascend/vllm-omni:v0.34.0-a3`. The
  910B1 / vLLM 0.32.0 numbers in `Qwen-Image-2.1-NPU.md` are historical
  references and are **not measurements from this image**; A2/A5 are out of scope.

## When to use this recipe

Use it to evaluate Qwen-Image-2.1 serving latency and scaling on one A3 node:
base versus Turbo, 1/2/4-die tensor or sequence parallelism, and the effect of
resolution and the condition-image count.

## Supported model contract

| Item | Contract |
| - | - |
| Tasks | Text-to-image (t2i), multi-image edit (i2i) |
| Condition images | 1–10 per request; this test uses the 1/2/3/4 ladder |
| Output size | Multiples of 32; this test uses 512², 1024², 1280×704, 1536², plus a 2048² extreme probe |
| Steps | base 20 (plus a 50-step anchor); Turbo's fixed 8-step distilled grid |
| CFG | `true_cfg_scale=1.0`; Turbo is not meaningful above 1 |
| Deployment profiles | TP1 (1 die), TP2 (2-die TP), SP2/SP4 (Ulysses SP) |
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

The teapot anchor is a **fixed-input control**, not a prompt-diversity or
quality sample: one prompt (`A ceramic teapot on a wooden table`), seed 42,
1024×1024. Because every TP/SP profile sees the same input, latency changes
can be attributed to the parallel configuration rather than prompt content;
it also provides the direct link to the historical 910B1 recipe numbers. The
50-step base variant measures step-count sensitivity. Both anchors use N=5
because they are controls, not the headline latency distribution.

The prompts and condition images used for the tables are internal test assets;
the automation harness is not synced to the repository.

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
| Dies per card (count) | 2 |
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

### Checkpoint

```bash
pip install -U huggingface_hub

# Optional: pre-cache the pinned base revision in the standard HF cache.
hf download Qwen/Qwen-Image-2.1 \
  --revision b3179ad355be050328e483a9dfdd9e60cd62adfa

# Turbo comparison (optional):
hf download Qwen/Qwen-Image-2.1-Turbo \
  --revision fc13ba1986fcb905854dc8de2f52eee395f49b5b
```

These commands can run on the host before the container starts; the
HF-cache mount below makes them visible to `vllm serve`.

`vllm serve` resolves the public model ID from the standard HF cache or
downloads it when online. If `HF_HUB_OFFLINE=1`, the cache must already
contain the pinned revision; otherwise unset it or pre-download the model
first.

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

The HF-cache mount makes host downloads visible to `vllm serve`. For
TP2/SP2/SP4, recreate the container with the matching
`--device /dev/davinciN` flags; SP4 needs `davinci0` through `davinci3`.
The `/data` mount is an optional workspace; the public-ID quickstart does
not read models from it.

### Start the server (TP1)

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# ASCEND_RT_VISIBLE_DEVICES: comma-separated die ids matching docker --device; TP1=0, TP2/SP2=0,1, SP4=0,1,2,3.
export ASCEND_RT_VISIBLE_DEVICES=0

export PORT=8091

vllm serve Qwen/Qwen-Image-2.1 \
  --revision b3179ad355be050328e483a9dfdd9e60cd62adfa \
  --omni --host 0.0.0.0 --port "$PORT" \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --num-gpus 1 --enforce-eager --trust-remote-code
```

This is the 20-step base model. For the Turbo comparison, replace the model
with `Qwen/Qwen-Image-2.1-Turbo`, use revision
`fc13ba1986fcb905854dc8de2f52eee395f49b5b`, update
`--served-model-name`, and set 8 steps per request.

### Scale out

| Profile | Example visible dies | `--num-gpus` | Additional flags |
| - | - | -: | - |
| TP1 | `0` | 1 | — |
| TP2 | `0,1` | 2 | `--tensor-parallel-size 2` |
| SP2 | `0,1` | 2 | `--ulysses-degree 2 --ulysses-mode strict` |
| SP4 | `0,1,2,3` | 4 | `--ulysses-degree 4 --ulysses-mode strict` |

Use `npu-smi` to pick free dies; set `ASCEND_RT_VISIBLE_DEVICES` to those
visible dies and recreate the container with the matching
`--device /dev/davinciN` flags.

## Verification

```bash
set -euo pipefail

# Wait for the server, then check the health endpoint.
healthy=0
for i in $(seq 1 60); do
  if curl -sf --max-time 3 http://127.0.0.1:8091/health; then
    healthy=1
    break
  fi
  sleep 5
done
if [ "$healthy" -ne 1 ]; then
  echo "server did not become healthy" >&2
  exit 1
fi

resp=$(curl -fsS -X POST http://127.0.0.1:8091/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen-Image-2.1",
       "prompt":"A ceramic teapot on a wooden table",
       "size":"1024x1024","seed":42,"true_cfg_scale":1.0,
       "num_inference_steps":20}')

b64=$(printf '%s' "$resp" | jq -er '.data[0].b64_json')
printf '%s' "$b64" | base64 -d > out.png
test -s out.png

# Multi-image edit
resp=$(curl -fsS -X POST http://127.0.0.1:8091/v1/images/edits \
  -F model=Qwen/Qwen-Image-2.1 \
  -F 'prompt=Picture 1 is the subject, Picture 2 is the background. Combine them into one coherent image.' \
  -F image=@ref1.png -F image=@ref2.png -F seed=42 \
  -F num_inference_steps=20)

b64=$(printf '%s' "$resp" | jq -er '.data[0].b64_json')
printf '%s' "$b64" | base64 -d > edit.png
test -s edit.png
```

Place `ref1.png`/`ref2.png` in the current directory (or adjust the paths).
Use any two local PNG images; the measured run used fixed reference images
from the evidence bundle.
Expected results: `out.png` and `edit.png` are non-empty PNG files; HTTP
errors, a missing `data[0].b64_json`, or an empty output make the commands
fail.

## Reproducibility

- **Image and versions**: tag `quay.io/ascend/vllm-omni:v0.34.0-a3`, digest in the
  measured-environment table; vLLM-Omni is the upstream `v0.34.0` tag
  (`06a28821a`), vLLM 0.34.0. Collect the pullable manifest digest with:

  ```bash
  docker image inspect quay.io/ascend/vllm-omni:v0.34.0-a3 \
    --format '{{index .RepoDigests 0}}'
  ```

  `RepoDigests` is the immutable registry digest; use it to confirm the image
  matches the one used for the measurements. Docker's `.Id` is a local config
  hash and is not comparable across machines.

- **Model revisions**: the quickstart uses public IDs. Pin
  `Qwen/Qwen-Image-2.1@b3179ad355be050328e483a9dfdd9e60cd62adfa` and
  `Qwen/Qwen-Image-2.1-Turbo@fc13ba1986fcb905854dc8de2f52eee395f49b5b`
  for comparable measurements, alongside the image digest.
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
measured requests at concurrency 1. Client-side end-to-end latency is recorded
with the median as the primary metric; P95/P99 and QPS are retained in the
evidence bundle, and peak memory is summarized below. The server is started
separately for TP1, TP2, SP2, and SP4; table values are medians for that
configuration.

**Steps**:

1. Start the server: `vllm serve <model> --omni --enforce-eager --trust-remote-code`,
   adding `--num-gpus`, `--tensor-parallel-size`, or the Ulysses flags for the
   chosen profile, and wait for the port;
2. Send requests per workload: text-to-image via `/v1/images/generations`,
   multi-image edit via `/v1/images/edits` (1–4 condition images);
3. After one warmup per workload, measure N requests and write the raw result
   records;
4. Record the latency and memory summaries.

**How values are computed**: latency is the client-side end-to-end median over
the measured requests after one discarded warmup, in seconds (s). Peak HBM/die
is the mean per-die `npu-smi` maximum during the run, in GB (1 GB = 1024 MB).
Only rows with collected `npu-smi` evidence are listed.

### Measured environment

| Hardware | Image | digest | vllm-omni tag | commit | CANN | torch_npu | Measured at |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Atlas 800I A3 | quay.io/ascend/vllm-omni:v0.34.0-a3 | sha256:584e105786b352505427ef81b9080b90267e12114462221f3db41b7988eb044b | v0.34.0 | 06a28821a7f7 | CANN 9.3.0 | 2.10.0.post7 | 2026-12-07 |

### Text-to-image latency (s, median)

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th rowspan="2">Workload</th>
<th rowspan="2">Steps</th>
<th colspan="4" align="center">Latency (s)</th>
</tr>
<tr>
<th>TP1</th>
<th>TP2</th>
<th>SP2</th>
<th>SP4</th>
</tr>
</thead>
<tbody>
<tr><td rowspan="6">Qwen-Image-2.1</td><td>1024x1024</td><td>50</td><td align="right">15.35 s</td><td align="right">9.37 s</td><td align="right">9.39 s</td><td align="right">5.62 s</td></tr>
<tr><td>512x512</td><td>20</td><td align="right">1.75 s</td><td align="right">1.35 s</td><td align="right">1.37 s</td><td align="right">1.40 s</td></tr>
<tr><td>1024x1024</td><td>20</td><td align="right">6.34 s</td><td align="right">4.06 s</td><td align="right">4.04 s</td><td align="right">2.52 s</td></tr>
<tr><td>1280x704</td><td>20</td><td align="right">5.35 s</td><td align="right">3.55 s</td><td align="right">3.49 s</td><td align="right">2.24 s</td></tr>
<tr><td>1536x1536</td><td>20</td><td align="right">17.19 s</td><td align="right">9.99 s</td><td align="right">9.80 s</td><td align="right">5.31 s</td></tr>
<tr><td>2048x2048</td><td>20</td><td align="right">39.06 s</td><td align="right">22.09 s</td><td align="right">21.28 s</td><td align="right">11.47 s</td></tr>
<tr><td rowspan="5">Qwen-Image-2.1-Turbo</td><td>512x512</td><td>8</td><td align="right">0.77 s</td><td align="right">0.66 s</td><td align="right">0.70 s</td><td align="right">0.78 s</td></tr>
<tr><td>1024x1024</td><td>8</td><td align="right">2.71 s</td><td align="right">1.88 s</td><td align="right">1.89 s</td><td align="right">1.28 s</td></tr>
<tr><td>1280x704</td><td>8</td><td align="right">2.29 s</td><td align="right">1.70 s</td><td align="right">1.67 s</td><td align="right">1.12 s</td></tr>
<tr><td>1536x1536</td><td>8</td><td align="right">7.27 s</td><td align="right">4.47 s</td><td align="right">4.40 s</td><td align="right">2.60 s</td></tr>
<tr><td>2048x2048</td><td>8</td><td align="right">16.37 s</td><td align="right">9.65 s</td><td align="right">9.35 s</td><td align="right">5.32 s</td></tr>
</tbody>
</table>

### Multi-image edit latency (s, median)

<table>
<thead>
<tr>
<th rowspan="2">Model</th>
<th rowspan="2">Workload</th>
<th rowspan="2">Steps</th>
<th colspan="4" align="center">Latency (s)</th>
</tr>
<tr>
<th>TP1</th>
<th>TP2</th>
<th>SP2</th>
<th>SP4</th>
</tr>
</thead>
<tbody>
<tr><td rowspan="4">Qwen-Image-2.1</td><td>1024x1024, 1 img</td><td>20</td><td align="right">8.14 s</td><td align="right">5.21 s</td><td align="right">5.21 s</td><td align="right">3.55 s</td></tr>
<tr><td>1024x1024, 2 img</td><td>20</td><td align="right">10.09 s</td><td align="right">6.39 s</td><td align="right">6.46 s</td><td align="right">6.16 s</td></tr>
<tr><td>1024x1024, 3 img</td><td>20</td><td align="right">12.13 s</td><td align="right">7.74 s</td><td align="right">7.93 s</td><td align="right">7.11 s</td></tr>
<tr><td>1024x1024, 4 img</td><td>20</td><td align="right">14.23 s</td><td align="right">9.03 s</td><td align="right">9.47 s</td><td align="right">8.79 s</td></tr>
<tr><td rowspan="4">Qwen-Image-2.1-Turbo</td><td>1024x1024, 1 img</td><td>8</td><td align="right">3.77 s</td><td align="right">2.66 s</td><td align="right">2.88 s</td><td align="right">2.10 s</td></tr>
<tr><td>1024x1024, 2 img</td><td>8</td><td align="right">4.93 s</td><td align="right">3.38 s</td><td align="right">3.71 s</td><td align="right">2.93 s</td></tr>
<tr><td>1024x1024, 3 img</td><td>8</td><td align="right">6.17 s</td><td align="right">4.39 s</td><td align="right">4.76 s</td><td align="right">3.78 s</td></tr>
<tr><td>1024x1024, 4 img</td><td>8</td><td align="right">7.50 s</td><td align="right">5.30 s</td><td align="right">5.90 s</td><td align="right">4.58 s</td></tr>
</tbody>
</table>

### Peak HBM per die (npu-smi)

<table>
<thead>
<tr><th>Model</th><th>Task</th><th>Parallelism</th><th>Resolution</th><th>NPU dies</th><th>Peak HBM/die</th></tr>
</thead>
<tbody>
<tr><td rowspan="12">Qwen-Image-2.1</td><td rowspan="4">Multi-image edit</td><td>TP1</td><td>1024x1024</td><td align="right">1</td><td align="right">47.4 GB</td></tr>
<tr><td>TP2</td><td>1024x1024</td><td align="right">2</td><td align="right">37.3 GB</td></tr>
<tr><td>SP2</td><td>1024x1024</td><td align="right">2</td><td align="right">48.9 GB</td></tr>
<tr><td>SP4</td><td>1024x1024</td><td align="right">4</td><td align="right">48.2 GB</td></tr>
<tr><td rowspan="8">Text-to-image</td><td rowspan="2">TP1</td><td>1024x1024</td><td align="right">1</td><td align="right">39.8 GB</td></tr>
<tr><td>2048x2048</td><td align="right">1</td><td align="right">56.5 GB</td></tr>
<tr><td rowspan="2">TP2</td><td>1024x1024</td><td align="right">2</td><td align="right">33.3 GB</td></tr>
<tr><td>2048x2048</td><td align="right">2</td><td align="right">50.3 GB</td></tr>
<tr><td rowspan="2">SP2</td><td>1024x1024</td><td align="right">2</td><td align="right">40.2 GB</td></tr>
<tr><td>2048x2048</td><td align="right">2</td><td align="right">57.2 GB</td></tr>
<tr><td rowspan="2">SP4</td><td>1024x1024</td><td align="right">4</td><td align="right">40.3 GB</td></tr>
<tr><td>2048x2048</td><td align="right">4</td><td align="right">58.2 GB</td></tr>
<tr><td rowspan="12">Qwen-Image-2.1-Turbo</td><td rowspan="4">Multi-image edit</td><td>TP1</td><td>1024x1024</td><td align="right">1</td><td align="right">47.4 GB</td></tr>
<tr><td>TP2</td><td>1024x1024</td><td align="right">2</td><td align="right">37.3 GB</td></tr>
<tr><td>SP2</td><td>1024x1024</td><td align="right">2</td><td align="right">48.9 GB</td></tr>
<tr><td>SP4</td><td>1024x1024</td><td align="right">4</td><td align="right">48.2 GB</td></tr>
<tr><td rowspan="8">Text-to-image</td><td rowspan="2">TP1</td><td>1024x1024</td><td align="right">1</td><td align="right">39.8 GB</td></tr>
<tr><td>2048x2048</td><td align="right">1</td><td align="right">56.5 GB</td></tr>
<tr><td rowspan="2">TP2</td><td>1024x1024</td><td align="right">2</td><td align="right">33.3 GB</td></tr>
<tr><td>2048x2048</td><td align="right">2</td><td align="right">50.3 GB</td></tr>
<tr><td rowspan="2">SP2</td><td>1024x1024</td><td align="right">2</td><td align="right">40.2 GB</td></tr>
<tr><td>2048x2048</td><td align="right">2</td><td align="right">57.2 GB</td></tr>
<tr><td rowspan="2">SP4</td><td>1024x1024</td><td align="right">4</td><td align="right">40.3 GB</td></tr>
<tr><td>2048x2048</td><td align="right">4</td><td align="right">57.2 GB</td></tr>
</tbody>
</table>

## Notes

- **TP2 observation**: on this A3 node TP2 is about 1.5× faster than TP1, which
  differs from the 910B1 recipe's historical "TP2 ≈ TP1" result; treat it as a
  hardware/version observation and re-measure on one machine before drawing a
  conclusion.
- **Memory**: the NPU response does not provide `usage.peak_memory_mb`; memory is
  not taken from the response. Use the per-die `npu-smi` peak described above.
- **Memory table**: `Peak HBM/die` is the mean per-die `npu-smi` maximum across the dies used by one test; `NPU dies` is the die count. On shared cards the peak includes baseline/neighbour memory.
- **Base vs Turbo memory**: measured peaks were close in most rows and can
  round to the same 0.1 GB. The checkpoints share the same architecture and
  input shapes, but this measurement does not isolate the inference schedule
  as the cause; for example, 2048² SP4 reports 58.2 GB for base and 57.2 GB
  for Turbo. The TP1 edit rows are backed by separate run receipts in the
  evidence supplement.
- **Memory vs parallelism**: Ulysses (SP) shards the sequence/tokens, not the weights; every rank still holds the full text encoder/DiT/VAE. At batch 1 the activation share is small, so SP4's per-die peak HBM is close to TP1, while TP2 is clearly lower because it shards weights. SP4 buys latency, not per-die memory.
- **2048² extreme tier**: run separately. SP4 remains the fastest tier at 2048²; memory is reported from the per-die `npu-smi` peak.
- **Quality scope**: this recipe covers latency, speedup, and memory only;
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
