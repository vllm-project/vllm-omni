# Qwen-Image-2512 on Ascend A3

> Text-to-image serving on one 16-card Atlas 800I A3 node with vLLM-Omni v0.34.0.

## Summary

- Vendor: Qwen
- Model: [`Qwen/Qwen-Image-2512`](https://huggingface.co/Qwen/Qwen-Image-2512)
- Task: text-to-image
- Mode: OpenAI-compatible online serving (`/v1/images/generations`)
- Hardware: Atlas 800I A3, Ascend 910B family, 64 GB HBM per die
- Maintainer: Community
- Measurement scope: A3 only, image `quay.io/ascend/vllm-omni:v0.34.0-a3`. Other hardware and images are out of scope.
- Quick start: [TP1 quick start](#quick-start)

## When to use this recipe

Use it to evaluate Qwen-Image-2512 text-to-image serving latency and scaling on one A3 node across
TP1/TP2/SP2/SP4: the seven official aspect ratios plus the 2048x2048 extreme tier.

**Choosing a profile**: at `1328x1328`, **TP2** uses about **19 GB less HBM per die** than **SP2**
(`37.7 GB` vs `57.1 GB`) while adding only about **1 second** to median latency (`45.90 s` vs
`44.93 s`). For 2-die deployments, prefer **TP2** for generous memory headroom; choose **SP2** only
when per-die memory headroom is sufficient and minimizing latency is the priority. On 4 dies, choose
**SP4** when minimizing latency is the priority (Ulysses SP shards tokens rather than weights, so
per-die HBM stays close to TP1).

## Quick start

### Start the container

If you plan to try **SP4** or evaluate the full scaling matrix (`TP1`/`TP2`/`SP2`/`SP4`) without
recreating the container, mount four NPU dies up front instead of a single die:

```bash
--device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3
```

For the default single-die TP1 quick start, launch the container on the host with one die
(`davinci0`):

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

The HF-cache mount lets `vllm serve` share downloads with the host cache; `/data` is an optional
workspace.

### Start the server (TP1)

Inside the container, start the single-die TP1 server with the public model ID:

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# ASCEND_RT_VISIBLE_DEVICES: comma-separated die ids matching docker --device; TP1=0, TP2/SP2=0,1, SP4=0,1,2,3.
export ASCEND_RT_VISIBLE_DEVICES=0

export PORT=8091

vllm serve Qwen/Qwen-Image-2512 \
  --omni --host 0.0.0.0 --port "$PORT" \
  --served-model-name Qwen/Qwen-Image-2512 \
  --num-gpus 1 --enforce-eager --trust-remote-code --vae-use-tiling
```

`--vae-use-tiling` is set for every profile: it keeps the VAE decode peak within 64 GB per die
across TP1/TP2/SP2/SP4 and the 2048x2048 tier. All measured requests use 50 steps and
`true_cfg_scale=4.0`; the single-space `negative_prompt=" "` enables full two-branch true CFG
(`do_true_cfg=True`) in `QwenImagePipeline`, matching the official recommendation. For pinned
revision downloads or offline serving (`HF_HUB_OFFLINE=1`), see [Reproducibility](#reproducibility).

### Verification

Keep the TP1 server running and open a second terminal on the host. Run the smoke test below to
decode `b64_json` and write `verify.png` into that terminal's current working directory:

```bash
curl -fsS http://127.0.0.1:8091/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen-Image-2512",
    "prompt": "A ceramic teapot on a wooden table",
    "negative_prompt": " ",
    "size": "1328x1328",
    "num_inference_steps": 50,
    "true_cfg_scale": 4.0,
    "seed": 42,
    "response_format": "b64_json"
  }' | python -c 'import base64, json, sys; open("verify.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

### Scale out

| Profile | Example visible dies | `--num-gpus` | Additional flags |
| - | - | -: | - |
| TP1 | `0` | 1 | — |
| TP2 | `0,1` | 2 | `--tensor-parallel-size 2` |
| SP2 | `0,1` | 2 | `--ulysses-degree 2 --ulysses-mode strict` |
| SP4 | `0,1,2,3` | 4 | `--ulysses-degree 4 --ulysses-mode strict` |

All profiles include `--vae-use-tiling`. Use `npu-smi` to pick free dies; set
`ASCEND_RT_VISIBLE_DEVICES` and ensure the container mounts the matching `--device /dev/davinciN`
flags.

Complete SP4 example (4 dies) — start a 4-die container on the host:

```bash
export IMAGE=quay.io/ascend/vllm-omni:v0.34.0-a3

docker run --rm --name vllm-omni-npu-sp4 --shm-size=64g \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v /data:/data -p 8091:8091 -it "$IMAGE" bash
```

Then launch the SP4 server inside the container:

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PORT=8091

vllm serve Qwen/Qwen-Image-2512 \
  --omni --host 0.0.0.0 --port "$PORT" \
  --served-model-name Qwen/Qwen-Image-2512 \
  --num-gpus 4 --ulysses-degree 4 --ulysses-mode strict \
  --enforce-eager --trust-remote-code --vae-use-tiling
```

## Supported model contract

| Item | Contract |
| - | - |
| Tasks | Text-to-image (t2i) |
| Endpoint | `/v1/images/generations` |
| Pipeline | `QwenImagePipeline` |
| Resolutions | 1328x1328 (1:1), 1664x928 (16:9), 928x1664 (9:16), 1472x1104 (4:3), 1104x1472 (3:4), 1584x1056 (3:2), 1056x1584 (2:3), 2048x2048 (extreme) |
| Steps | 50 |
| CFG | `true_cfg_scale=4.0`; `negative_prompt=" "` |
| Deployment profiles | TP1 (1 die), TP2 (2-die TP), SP2/SP4 (Ulysses SP) |
| Server | `vllm serve <model> --omni --enforce-eager --trust-remote-code --vae-use-tiling` |

## Hardware

| Item | A3 |
| - | - |
| Accelerator / physical cards | Ascend A3 / 16; HCCS interconnect |
| Dies per card / HBM per die | 2 / 64 GB |
| Visible dies per profile | 1 (TP1), 2 (TP2/SP2), 4 (SP4) |
| Qualification scope | Single node; exclusive selected dies; align `npu-smi` before/after on shared hosts |

## Software environment

| Item | Value |
| --- | --- |
| Hardware | Atlas 800I A3 |
| Image | `quay.io/ascend/vllm-omni:v0.34.0-a3` (sha256:584e105786b352505427ef81b9080b90267e12114462221f3db41b7988eb044b) |
| OS | Ubuntu 22.04.5 LTS |
| Python | 3.12.13 |
| vLLM / vLLM-Ascend | vLLM 0.34.0; vLLM-Ascend 0.19.1rc2.dev3635+g19c063b54 |
| vLLM-Omni | 0.34.0+npu; tag v0.34.0; commit 06a28821a7f7 |
| Runtime | CANN 9.3.0; torch_npu 2.10.0.post7; PyTorch 2.10.0+cpu; triton_ascend 3.6.0.post2 |
| Driver | Ascend HDK 25.5.0 |
| Environment | PYTORCH_NPU_ALLOC_CONF=expandable_segments:True; VLLM_WORKER_MULTIPROC_METHOD=spawn |

## Benchmarks (measured)

This section reports measured online-serving performance on one A3 node with 16 physical cards;
each profile uses 1, 2, or 4 visible dies. It covers Qwen-Image-2512 (50 steps) across the seven
official aspect ratios and the 2048x2048 (extreme) tier.

**Purpose**: quantify text-to-image latency and SP4-versus-TP1 speedups across TP1/TP2/SP2/SP4, and show how resolution affects latency.

**Method**: prompts are fixed; warmup, N, and concurrency are specified under
[Fixed inputs and sample counts](#fixed-inputs-and-sample-counts). The client records end-to-end
latency and reports the median. A fresh server is started for each profile (TP1, TP2, SP2, SP4).

**Steps**:

1. Start the server per profile with the command in [Quick start](#quick-start), adding the profile
   flags from [Scale out](#scale-out);
2. Send each workload via `/v1/images/generations` at the eight resolutions in
   [Supported model contract](#supported-model-contract);
3. Record the latency and memory summaries.

**How values are computed**: latency is the client-side end-to-end median over the N measured
requests after one discarded warmup, in seconds (s). `SP4 vs TP1` is the TP1 median divided by the
SP4 median. Peak HBM/die is the mean per-die `npu-smi` maximum during a memory run, in GB
(1 GB = 1024 MB).

### Fixed inputs and sample counts

| Workload group | Input file | Seeds | Measured N |
| - | - | - | -: |
| Official aspect ratios (7 resolutions) | `t2i.jsonl` (first 5) | 42–46 | 5 |
| 2048x2048 (extreme) | `t2i.jsonl` (first 5) | 42–46 | 5 |

Concurrency is 1. Each workload runs one discarded warmup request with 2 inference steps
(`--warmup-num-inference-steps 2`), then N measured requests at the full 50 steps. Peak HBM/die is
measured separately: for each memory-table row, a fresh server runs one 2-step warmup request and
one 50-step measured request. With `--vae-use-tiling`, all profiles and the 2048x2048 tier complete
within 64 GB per die.

### Reproducing a workload

Run from the repository root on the host while the server is running. Manifests are JSONL files
with one JSON object per line. For this recipe each row supplies `prompt` (required) and optionally
`seed`:

```bash
cat <<'EOF' > t2i.jsonl
{"prompt": "A ceramic teapot on a wooden table", "seed": 42}
EOF
```

Let the manifest have L rows. Request i (zero-based) uses row i mod L, taking that row's `prompt`
and `seed`; when N is at most L this is the first N rows, and when N exceeds L the rows cycle in
order. Row `width`, `height`, and `num_inference_steps` override CLI values, and row `seed`
overrides `--seed`; the measured manifests contain no width/height/steps, so the CLI controls them.
Other keys are passed through unchanged via `extra_body`; `--seed 42` below is used only when the
manifest has no `seed` field.

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --endpoint /v1/images/generations --dataset custom \
  --dataset-path t2i.jsonl --task t2i \
  --model Qwen/Qwen-Image-2512 --host 127.0.0.1 --port 8091 \
  --num-prompts 1 --max-concurrency 1 --warmup-requests 1 \
  --warmup-num-inference-steps 2 \
  --width 1328 --height 1328 --num-inference-steps 50 --seed 42 \
  --extra-body '{"true_cfg_scale": 4.0, "negative_prompt": " "}'
```

The command above runs `--num-prompts 1` against the sample `t2i.jsonl` at `1328x1328` for a quick
client check. The measured tables below used five prompts with seeds `42–46` (`--num-prompts 5`) as
listed in [Fixed inputs and sample counts](#fixed-inputs-and-sample-counts); substitute the width
and height of another resolution from [Supported model contract](#supported-model-contract) as
needed. The measured manifests are internal test assets and are not distributed with this
repository, so the table values are reproducible only with those same inputs; the command above
reproduces the method with any manifest in this format.

### Text-to-image latency (s, median)

| Model | Workload | Steps | TP1 | TP2 | SP2 | SP4 | SP4 vs TP1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen-Image-2512 | 1328x1328 (1:1) | 50 | 73.41 s | 45.90 s | 44.93 s | 28.62 s | 2.57x |
| Qwen-Image-2512 | 1664x928 (16:9) | 50 | 62.34 s | 39.80 s | 39.19 s | 25.52 s | 2.44x |
| Qwen-Image-2512 | 928x1664 (9:16) | 50 | 62.35 s | 39.78 s | 39.22 s | 26.00 s | 2.40x |
| Qwen-Image-2512 | 1472x1104 (4:3) | 50 | 66.47 s | 42.15 s | 41.94 s | 27.29 s | 2.44x |
| Qwen-Image-2512 | 1104x1472 (3:4) | 50 | 66.47 s | 42.12 s | 42.02 s | 27.45 s | 2.42x |
| Qwen-Image-2512 | 1584x1056 (3:2) | 50 | 68.85 s | 43.19 s | 42.41 s | 27.87 s | 2.47x |
| Qwen-Image-2512 | 1056x1584 (2:3) | 50 | 68.90 s | 43.25 s | 42.52 s | 27.99 s | 2.46x |
| Qwen-Image-2512 | 2048x2048 (extreme) | 50 | 250.26 s | 137.25 s | 132.98 s | 71.93 s | 3.48x |

### Peak HBM per die (npu-smi)

| Model | Task | Parallelism | Workload | NPU dies | Peak HBM/die |
| --- | --- | --- | --- | ---: | ---: |
| Qwen-Image-2512 | Text-to-image | TP1 | 1328x1328 (1:1) | 1 | 56.6 GB |
| Qwen-Image-2512 | Text-to-image | TP2 | 1328x1328 (1:1) | 2 | 37.7 GB |
| Qwen-Image-2512 | Text-to-image | SP2 | 1328x1328 (1:1) | 2 | 57.1 GB |
| Qwen-Image-2512 | Text-to-image | SP4 | 1328x1328 (1:1) | 4 | 57.0 GB |
| Qwen-Image-2512 | Text-to-image | TP1 | 2048x2048 (extreme) | 1 | 57.5 GB |
| Qwen-Image-2512 | Text-to-image | TP2 | 2048x2048 (extreme) | 2 | 38.3 GB |
| Qwen-Image-2512 | Text-to-image | SP2 | 2048x2048 (extreme) | 2 | 57.7 GB |
| Qwen-Image-2512 | Text-to-image | SP4 | 2048x2048 (extreme) | 4 | 57.3 GB |

## Reproducibility

- **Image and versions**: tag `quay.io/ascend/vllm-omni:v0.34.0-a3`, digest in the Software environment
  table; vLLM-Omni is upstream `v0.34.0` tag (`06a28821a`), vLLM 0.34.0. Collect the manifest digest with:

  ```bash
  docker image inspect quay.io/ascend/vllm-omni:v0.34.0-a3 \
    --format '{{index .RepoDigests 0}}'
  ```

  `RepoDigests` is the immutable registry digest; Docker's `.Id` is a local config hash, not comparable across machines.
- **Pinned model revision / offline serving**: for exact reproduction or offline environments
  (`HF_HUB_OFFLINE=1`), pre-cache the pinned revision
  `Qwen/Qwen-Image-2512@25468b98e3276ca6700de15c6628e51b7de54a26` on the host before starting the
  container (the HF-cache mount exposes it to `vllm serve`), then append
  `--revision 25468b98e3276ca6700de15c6628e51b7de54a26` to `vllm serve`:

  ```bash
  pip install -U huggingface_hub

  hf download Qwen/Qwen-Image-2512 \
    --revision 25468b98e3276ca6700de15c6628e51b7de54a26
  ```

- **Scope**: only A3 on `quay.io/ascend/vllm-omni:v0.34.0-a3` is in scope; other hardware and images are out of scope.

## Notes

- **Memory table**: `Peak HBM/die` is the mean per-die `npu-smi` maximum across the dies used by one test; `NPU dies` is the die count. On shared cards the peak includes baseline/neighbour memory.
- **Memory vs parallelism**: Ulysses (SP) shards the sequence/tokens, not the weights; every rank still holds the full text encoder/DiT/VAE. At batch 1 the activation share is small, so read per-die memory alongside the parallelism mode.
- **2048x2048 (extreme)**: measured in the same test matrix.
- **Resolution scope**: the seven aspect ratios are the official model-card recommendations; 2048x2048 is an extreme tier beyond that list.
- **Quality scope**: this recipe covers latency, speedup, and memory only; no PSNR/LPIPS or paired input/output quality check is claimed.
- **Limits**: single machine, single measurement session, shared host; run-to-run variation is not isolated.

## Supported features

| Capability | Status | Notes |
| - | - | - |
| Text-to-image serving | Supported | OpenAI-compatible `/v1/images/generations` via `QwenImagePipeline` |
| Official aspect ratios | See the latency table above | 1328x1328 (1:1), 1664x928 (16:9), 928x1664 (9:16), 1472x1104 (4:3), 1104x1472 (3:4), 1584x1056 (3:2), 1056x1584 (2:3); plus 2048x2048 (extreme) |
| TP1 / TP2 / SP2 / SP4 serving | See the latency table above | TP2 is tensor-parallel; SP2/SP4 are Ulysses |
| FP8 | Not supported | Ascend 910B family has no FP8 datatype |
| Diffusion CUDA / NPU graph | Not supported | Runs eager via `--enforce-eager` |

See [`diffusion_features.md`](../../docs/user_guide/diffusion_features.md) for the shared feature guide.

## References

- GPU recipe: [`Qwen-Image-2512.md`](./Qwen-Image-2512.md)
- Benchmark client: [`diffusion_benchmark_serving.py`](../../benchmarks/diffusion/diffusion_benchmark_serving.py)
- Supported models: [`supported_models.md`](../../docs/models/supported_models.md)
- Diffusion feature matrix: [`diffusion_features.md`](../../docs/user_guide/diffusion_features.md)

## Additional resources

- [Qwen-Image-2512.md](./Qwen-Image-2512.md) — GPU guide
- [NPU installation](../../docs/getting_started/installation/npu.md)
