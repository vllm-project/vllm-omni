# Qwen-Image-Edit-2511 on Ascend A3

> Multi-image edit serving on one 16-card Atlas 800I A3 node with vLLM-Omni v0.34.0.

## Summary

- Vendor: Qwen
- Model: [`Qwen/Qwen-Image-Edit-2511`](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
- Task: multi-image edit
- Mode: OpenAI-compatible online serving (`/v1/images/edits`)
- Hardware: Atlas 800I A3, Ascend 910B family, 64 GB HBM per die
- Maintainer: Community
- Measurement scope: A3 only, image `quay.io/ascend/vllm-omni:v0.34.0-a3`. Other
  hardware and images are out of scope.

## When to use this recipe

Use it to evaluate Qwen-Image-Edit-2511 multi-image edit serving latency and
scaling on one A3 node: TP1/TP2/SP2/SP4, 1024x1024 (native reference size) and
2048x2048 (extreme tier), and 1/2/3 condition images.

## Supported model contract

| Item | Contract |
| - | - |
| Tasks | Multi-image edit (i2i) |
| Endpoint | `/v1/images/edits` |
| Pipeline | `QwenImageEditPlusPipeline` (accepts up to 4 condition images) |
| Condition images | 1–3 per request in this test (`ref1.png`, `ref2.png`, `ref3.png`, each 1024x1024) |
| Resolutions | 1024x1024 (native reference-image size), 2048x2048 (extreme tier) |
| Steps | 40 |
| CFG | `true_cfg_scale=4.0`, `guidance_scale=1.0`; no negative prompt |
| Deployment profiles | TP1 (1 die), TP2 (2-die TP), SP2/SP4 (Ulysses SP) |
| Server | `vllm serve <model> --omni --enforce-eager --trust-remote-code` |

### Fixed inputs and sample counts

| Workload group | Input file | Seeds | Measured N | Warmup |
| - | - | - | -: | -: |
| Multi-image edit, 1 image | `edit1.jsonl` (5) | 1234–1238 | 10 | 1 |
| Multi-image edit, 2 images | `edit2.jsonl` (3) | 1334–1336 | 10 | 1 |
| Multi-image edit, 3 images | `edit3.jsonl` (3) | 2334–2336 | 10 | 1 |

Each workload uses one warmup request and concurrency 1. Peak HBM/die is
measured separately: for each memory-table row, a fresh server runs one warmup
request and two measured requests of that workload. Each resolution runs the
1-, 2-, and 3-condition-image workloads. `N` counts requests, so the client
cycles the prompts when `N` is larger than the manifest size. Condition images
are 1024x1024. The prompts and condition images used for the tables are
internal test assets; the automation harness is not synced to the repository.

## References

- GPU recipe (Qwen-Image-Edit family): [`Qwen-Image-Edit.md`](/recipes/Qwen/Qwen-Image-Edit.md)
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

<!-- fill:begin software-env -->
<table>
<thead>
<tr>
<th>Item</th>
<th>Value</th>
</tr>
</thead>
<tbody>
<tr><td>Image</td><td>quay.io/ascend/vllm-omni:v0.34.0-a3 (sha256:584e105786b352505427ef81b9080b90267e12114462221f3db41b7988eb044b)</td></tr>
<tr><td>OS</td><td>Ubuntu 22.04.5 LTS</td></tr>
<tr><td>vLLM / vLLM-Ascend</td><td>vLLM 0.34.0; vLLM-Ascend 0.19.1rc2.dev3635+g19c063b54</td></tr>
<tr><td>vLLM-Omni</td><td>0.34.0+npu (06a28821a7f72bdb436c3df656b10f67fded0846)</td></tr>
<tr><td>Runtime</td><td>CANN 9.3.0; torch_npu 2.10.0.post7; PyTorch 2.10.0+cpu</td></tr>
<tr><td>Driver</td><td>25.5.0</td></tr>
<tr><td>Environment</td><td>PYTORCH_NPU_ALLOC_CONF=expandable_segments:True; VLLM_WORKER_MULTIPROC_METHOD=spawn</td></tr>
</tbody>
</table>
<!-- fill:end software-env -->

## Command

### Checkpoint

```bash
pip install -U huggingface_hub

# Optional: pre-cache the pinned revision in the standard HF cache.
hf download Qwen/Qwen-Image-Edit-2511 \
  --revision 6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9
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

vllm serve Qwen/Qwen-Image-Edit-2511 \
  --revision 6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9 \
  --omni --host 0.0.0.0 --port "$PORT" \
  --served-model-name Qwen/Qwen-Image-Edit-2511 \
  --num-gpus 1 --enforce-eager --trust-remote-code
```

All measurements use 40 steps, `true_cfg_scale=4.0`, `guidance_scale=1.0`,
and no negative prompt.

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

- **Model revision**: the quickstart uses the public model ID. Pin
  `Qwen/Qwen-Image-Edit-2511@6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9`
  for comparable measurements, alongside the image digest.
- **Scope**: only A3 on `quay.io/ascend/vllm-omni:v0.34.0-a3` is in scope;
  other hardware and images are out of scope.

## Benchmarks (measured)

This section reports measured online-serving performance on one A3 node with 16
physical cards; each profile uses 1, 2, or 4 visible dies. It covers
Qwen-Image-Edit-2511 (40 steps) across multi-image edit workloads at 1024x1024
and 2048x2048 with 1, 2, and 3 condition images.

**Purpose**: quantify multi-image edit latency and speedups across TP1, TP2,
SP2, and SP4, and show how resolution and the condition-image count affect
latency.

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
2. Send requests per workload: multi-image edit via `/v1/images/edits` (1–3
   condition images) at 1024x1024 and 2048x2048;
3. After one warmup per workload, measure N requests and write the raw result
   records;
4. Record the latency and memory summaries.

**How values are computed**: latency is the client-side end-to-end median over
the measured requests after one discarded warmup, in seconds (s). Peak HBM/die
is the mean per-die `npu-smi` maximum during the run, in GB (1 GB = 1024 MB).
Only rows with collected `npu-smi` evidence are listed.

The Peak HBM/die table is measured separately from the latency tables. Each row
starts a fresh server for that profile and runs the workload with one warmup
request and two measured requests (same resolution, condition-image count,
steps, and CFG); the value is the mean per-die `npu-smi` maximum during that
run. The latency tables use the same workloads with N measured requests.

### Reproducing a workload

Manifests are JSONL files with one JSON object per line. The fields used here
are `prompt` (required), `seed` (optional), and `image_paths` (a list of
condition-image paths for edit tasks). Only keys outside the reserved set
(`prompt`, `width`, `height`, `num_inference_steps`, `seed`, `image_paths`,
`image_urls`, `video_paths`, `video_urls`) are passed through unchanged via
`extra_body`; reserved keys keep their own roles, so a manifest `width`
overrides the command-line value.

Let the manifest have L rows. Request i (zero-based) uses row i mod L with that
row's `prompt` and `seed`; when N is at most L this is the first N rows, and when
N exceeds L the rows cycle in order. Width, height, and steps are client CLI
flags applied to every request, while CFG is passed through `--extra-body`. The
CLI `--seed 42` in the commands below is used only when the manifest has no
`seed` field.

The command below uses 1024x1024; for 2048x2048, set
`--width 2048 --height 2048`. Whether a manifest row has 1, 2, or 3 condition
images is determined by its `image_paths` list.

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --endpoint /v1/images/edits --dataset custom \
  --dataset-path <edit-manifest.jsonl> --task i2i \
  --model Qwen/Qwen-Image-Edit-2511 --host 127.0.0.1 --port 8091 \
  --num-prompts 10 --max-concurrency 1 --warmup-requests 1 \
  --width 1024 --height 1024 --num-inference-steps 40 --seed 42 \
  --extra-body '{"true_cfg_scale": 4.0, "guidance_scale": 1.0}'
```

The manifests and condition images used for the measured tables are not
distributed with this repository, so the table values are reproducible only
with those same inputs; the command above reproduces the method with any
manifest in this format.

### Measured environment

<!-- fill:begin measured-env -->
<table>
<thead>
<tr>
<th>Hardware</th>
<th>Image</th>
<th>digest</th>
<th>vllm-omni tag</th>
<th>commit</th>
<th>CANN</th>
<th>torch_npu</th>
<th>Measured at</th>
</tr>
</thead>
<tbody>
<tr><td>Atlas 800I A3</td><td>quay.io/ascend/vllm-omni:v0.34.0-a3</td><td>sha256:584e105786b352505427ef81b9080b90267e12114462221f3db41b7988eb044b</td><td>v0.34.0</td><td>06a28821a7f72bdb436c3df656b10f67fded0846</td><td>CANN 9.3.0</td><td>2.10.0.post7</td><td>20261216-152251</td></tr>
</tbody>
</table>
<!-- fill:end measured-env -->

### Multi-image edit latency (s, median)

<!-- fill:begin edit-latency -->
<table>
<thead>
<tr>
<th>Model</th>
<th>Workload</th>
<th>Steps</th>
<th>TP1</th>
<th>TP2</th>
<th>SP2</th>
<th>SP4</th>
</tr>
</thead>
<tbody>
<tr><td>Qwen-Image-Edit-2511</td><td>1024x1024, 1 img</td><td align="right">40</td><td align="right">40.82 s</td><td align="right">26.44 s</td><td align="right">24.54 s</td><td align="right">15.30 s</td></tr>
<tr><td>Qwen-Image-Edit-2511</td><td>1024x1024, 2 img</td><td align="right">40</td><td align="right">71.45 s</td><td align="right">43.08 s</td><td align="right">39.81 s</td><td align="right">23.08 s</td></tr>
<tr><td>Qwen-Image-Edit-2511</td><td>1024x1024, 3 img</td><td align="right">40</td><td align="right">111.65 s</td><td align="right">63.47 s</td><td align="right">59.15 s</td><td align="right">32.69 s</td></tr>
<tr><td>Qwen-Image-Edit-2511</td><td>2048x2048, 1 img</td><td align="right">40</td><td align="right">—</td><td align="right">84.54 s</td><td align="right">—</td><td align="right">—</td></tr>
<tr><td>Qwen-Image-Edit-2511</td><td>2048x2048, 2 img</td><td align="right">40</td><td align="right">—</td><td align="right">110.77 s</td><td align="right">—</td><td align="right">—</td></tr>
<tr><td>Qwen-Image-Edit-2511</td><td>2048x2048, 3 img</td><td align="right">40</td><td align="right">—</td><td align="right">142.98 s</td><td align="right">—</td><td align="right">—</td></tr>
</tbody>
</table>
<p>Missing cells: TP1/SP2/SP4 × 2048x2048 (1-3 img) — OOM (2048x2048 cannot run on a single card; SP does not shard weights).</p>
<!-- fill:end edit-latency -->

### Peak HBM per die (npu-smi)

<!-- fill:begin peak-hbm -->
<table>
<thead>
<tr>
<th>Model</th>
<th>Task</th>
<th>Parallelism</th>
<th>Resolution</th>
<th>NPU dies</th>
<th>Peak HBM/die</th>
</tr>
</thead>
<tbody>
<tr><td>Qwen-Image-Edit-2511</td><td>Multi-image edit</td><td>TP1</td><td>1024x1024, 3 img</td><td align="right">1</td><td align="right">62.3 GB</td></tr>
<tr><td>Qwen-Image-Edit-2511</td><td>Multi-image edit</td><td>TP2</td><td>1024x1024, 3 img</td><td align="right">2</td><td align="right">43.7 GB</td></tr>
<tr><td>Qwen-Image-Edit-2511</td><td>Multi-image edit</td><td>SP2</td><td>1024x1024, 3 img</td><td align="right">2</td><td align="right">63.1 GB</td></tr>
<tr><td>Qwen-Image-Edit-2511</td><td>Multi-image edit</td><td>SP4</td><td>1024x1024, 3 img</td><td align="right">4</td><td align="right">63.1 GB</td></tr>
<tr><td>Qwen-Image-Edit-2511</td><td>Multi-image edit</td><td>TP1</td><td>2048x2048, 3 img</td><td align="right">1</td><td align="right">—</td></tr>
<tr><td>Qwen-Image-Edit-2511</td><td>Multi-image edit</td><td>TP2</td><td>2048x2048, 3 img</td><td align="right">2</td><td align="right">59.4 GB</td></tr>
<tr><td>Qwen-Image-Edit-2511</td><td>Multi-image edit</td><td>SP2</td><td>2048x2048, 3 img</td><td align="right">2</td><td align="right">—</td></tr>
<tr><td>Qwen-Image-Edit-2511</td><td>Multi-image edit</td><td>SP4</td><td>2048x2048, 3 img</td><td align="right">4</td><td align="right">—</td></tr>
</tbody>
</table>
<p>Missing cells: TP1/SP2/SP4 × 2048x2048 (3 img) — OOM (2048x2048 cannot run on a single card; SP does not shard weights).</p>
<!-- fill:end peak-hbm -->

## Notes

- **Memory**: the NPU response does not provide `usage.peak_memory_mb`; memory is
  not taken from the response. Use the per-die `npu-smi` peak described above.
- **Memory table**: `Peak HBM/die` is the mean per-die `npu-smi` maximum across the dies used by one test; `NPU dies` is the die count. On shared cards the peak includes baseline/neighbour memory.
- **Memory vs parallelism**: Ulysses (SP) shards the sequence/tokens, not the weights; every rank still holds the full text encoder/DiT/VAE. At batch 1 the activation share is small, so per-die memory should be read alongside the parallelism mode.
- **2048x2048 extreme tier**: measured in the same test matrix; memory is reported from the per-die `npu-smi` peak.
- **Resolution scope**: 1024x1024 is the native reference-image size; 2048x2048 is the extreme tier.
- **Condition-image counts**: the test covers 1, 2, and 3 condition images
  (`ref1.png`–`ref3.png`); the pipeline accepts up to 4.
- **Quality scope**: this recipe covers latency, speedup, and memory only;
  no PSNR/LPIPS or paired input/output quality check is claimed.
- **Limits**: single machine, single measurement session, shared host;
  run-to-run variation is not isolated.

## Supported features

| Capability | Status | Notes |
| - | - | - |
| Multi-image edit serving | Supported | OpenAI-compatible `/v1/images/edits` via `QwenImageEditPlusPipeline`; up to 4 condition images |
| Condition-image counts | Supported | 1, 2, and 3 condition images (`ref1.png`–`ref3.png`) |
| Resolution ladder | See the latency table above | 1024x1024 (native reference-image size) and 2048x2048 (extreme tier) |
| TP1 / TP2 / SP2 / SP4 serving | See the latency table above | TP2 is tensor-parallel; SP2/SP4 are Ulysses |

See [`diffusion_features.md`](/docs/user_guide/diffusion_features.md) for the shared
feature guide.

## Additional resources

- [Qwen-Image-Edit.md](/recipes/Qwen/Qwen-Image-Edit.md) — GPU guide for the Qwen-Image-Edit family
- [NPU installation](/docs/getting_started/installation/npu.md)
