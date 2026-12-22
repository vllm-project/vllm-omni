# Qwen-Image-Edit-2511 on Ascend A3

> Multi-image edit serving on one 16-card Atlas 800I A3 node with vLLM-Omni v0.34.0.

## Summary

- Vendor: Qwen
- Model: [`Qwen/Qwen-Image-Edit-2511`](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
- Task: multi-image edit
- Mode: OpenAI-compatible online serving (`/v1/images/edits`)
- Hardware: Atlas 800I A3, Ascend 910B family, 64 GB HBM per die
- Maintainer: Community
- Quick start: [TP1 quick start](#quick-start)
- Measurement scope: A3 only, image `quay.io/ascend/vllm-omni:v0.34.0-a3`. Other hardware and images are out of scope.

## When to use this recipe

Use this recipe to evaluate and serve Qwen-Image-Edit-2511 multi-image editing on one A3 node
across TP1, TP2, SP2, and SP4 at 1024x1024 and 2048x2048 with 1, 2, or 3 condition images.

Profile selection and risk notes:

- **Prefer TP2 in production for memory headroom.** On 3-image workloads, TP1, SP2, and SP4 reach
  `58.7–61.2 GB` peak HBM per die out of 64 GB (over 91%–95%, close to the 64 GB ceiling), whereas
  **TP2** stays at `40.3–41.6 GB` per die. Choose **SP4** only when memory headroom is under control
  and lower single-request latency is required.
- **Do not use TP1 2048x2048 as a production profile.** The `TP1 2048x2048 (extreme), 3 img`
  measurement (`515.78 s`, `61.2 GB`) is a single-die stress-boundary data point, not a recommended
  production deployment.

## Quick start

### Start the container

If you plan to test all four profiles (`TP1`, `TP2`, `SP2`, and `SP4`), mount four dies up front so
you do not need to recreate the container when scaling out:

```bash
--device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3
```

For the default single-die TP1 quick start, launch the container with one die (`davinci0`):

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

The HF-cache mount shares host downloads with `vllm serve`; `/data` is an optional workspace.

### Start the server (TP1)

Inside the container, start the TP1 server with the public Hugging Face model ID (downloaded
automatically into the mounted cache if not already present):

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# ASCEND_RT_VISIBLE_DEVICES: comma-separated die ids matching docker --device; TP1=0, TP2/SP2=0,1, SP4=0,1,2,3.
export ASCEND_RT_VISIBLE_DEVICES=0

export PORT=8091

vllm serve Qwen/Qwen-Image-Edit-2511 \
  --omni --host 0.0.0.0 --port "$PORT" \
  --served-model-name Qwen/Qwen-Image-Edit-2511 \
  --num-gpus 1 --enforce-eager --trust-remote-code --vae-use-tiling
```

`--vae-use-tiling` is set for every profile: it keeps the VAE decode peak within 64 GB per die
across TP1/TP2/SP2/SP4 and the 2048x2048 tier. All measured requests use 40 steps, `true_cfg_scale=4.0`,
and `guidance_scale=1.0`; the single-space `negative_prompt=" "` enables full two-branch true CFG
(`do_true_cfg=True`) in `QwenImageEditPlusPipeline`, matching the official model card. For exact
checkpoint revision pinning or offline pre-caching (`HF_HUB_OFFLINE=1`), see
[Reproducibility](#reproducibility).

### Verification

Open a second terminal on the host, in the repo root. The container command above does not mount
the repository directory, while `curl` reads the two bundled test images from
`tests/assets/qwen_image_edit/` on the host. With the TP1 server running, send a two-image edit
request and decode `b64_json` to `verify.png`:

```bash
curl -fsS http://127.0.0.1:8091/v1/images/edits \
  -F 'model=Qwen/Qwen-Image-Edit-2511' \
  -F "prompt=Replace the cat's head in the first image with the dog's head from the second image and remove the green circle" \
  -F 'negative_prompt= ' -F 'size=1024x1024' -F 'num_inference_steps=40' \
  -F 'true_cfg_scale=4.0' -F 'guidance_scale=1.0' -F 'seed=42' \
  -F 'response_format=b64_json' \
  -F 'image=@tests/assets/qwen_image_edit/qwen_image_edit_2511_test1.png' \
  -F 'image=@tests/assets/qwen_image_edit/qwen_image_edit_2511_test2.png' \
  | python -c 'import base64, json, sys; open("verify.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

Repeat `-F 'image=@...'` to pass up to 4 condition images.

### Scale out

| Profile | Example visible dies | `--num-gpus` | Additional flags |
| - | - | -: | - |
| TP1 | `0` | 1 | — |
| TP2 | `0,1` | 2 | `--tensor-parallel-size 2` |
| SP2 | `0,1` | 2 | `--ulysses-degree 2 --ulysses-mode strict` |
| SP4 | `0,1,2,3` | 4 | `--ulysses-degree 4 --ulysses-mode strict` |

All profiles add `--vae-use-tiling`. Use `npu-smi` to pick free dies, set
`ASCEND_RT_VISIBLE_DEVICES`, and ensure the container mounts the matching `--device /dev/davinciN`
flags.

Complete SP4 example (4 dies):

```bash
# On the host (skip if your container already mounts davinci0-davinci3):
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

```bash
# Inside the container:
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PORT=8091

vllm serve Qwen/Qwen-Image-Edit-2511 \
  --omni --host 0.0.0.0 --port "$PORT" \
  --served-model-name Qwen/Qwen-Image-Edit-2511 \
  --num-gpus 4 --ulysses-degree 4 --ulysses-mode strict \
  --enforce-eager --trust-remote-code --vae-use-tiling
```

## Supported model contract

| Item | Contract |
| - | - |
| Tasks | Multi-image edit (i2i) |
| Endpoint | `/v1/images/edits` |
| Pipeline | `QwenImageEditPlusPipeline` (accepts up to 4 condition images) |
| Condition images | 1–3 per request in this test (`ref1.png`, `ref2.png`, `ref3.png`, each 1024x1024) |
| Resolutions | 1024x1024 (native reference-image size), 2048x2048 (extreme) |
| Steps | 40 |
| CFG | `true_cfg_scale=4.0`, `guidance_scale=1.0`; `negative_prompt=" "` |
| Deployment profiles | TP1 (1 die), TP2 (2-die TP), SP2/SP4 (Ulysses SP) |
| Server | `vllm serve <model> --omni --enforce-eager --trust-remote-code --vae-use-tiling` |

## References

- GPU recipe (Qwen-Image-Edit family): [`Qwen-Image-Edit.md`](./Qwen-Image-Edit.md)
- Benchmark client: [`diffusion_benchmark_serving.py`](../../benchmarks/diffusion/diffusion_benchmark_serving.py)
- Supported models: [`supported_models.md`](../../docs/models/supported_models.md)
- Diffusion feature matrix: [`diffusion_features.md`](../../docs/user_guide/diffusion_features.md)

## Hardware

| Item | A3 |
| - | - |
| Accelerator / physical cards | Ascend A3 / 16; HCCS interconnect |
| Dies per card / HBM per die | 2 / 64 GB |
| Visible dies per profile | 1 (TP1), 2 (TP2/SP2), 4 (SP4) |
| Qualification scope | Single node; exclusive selected dies (on shared hosts, `npu-smi` includes card/baseline overhead) |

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
each profile uses 1, 2, or 4 visible dies. It covers Qwen-Image-Edit-2511 (40 steps) at 1024x1024
and 2048x2048 with 1, 2, and 3 condition images.

**Purpose**: quantify multi-image edit latency and SP4-versus-TP1 speedups across TP1/TP2/SP2/SP4, and show how resolution and condition-image count affect latency.

**Method**: prompts and condition images are fixed; warmup, N, and concurrency are specified under
[Fixed inputs and sample counts](#fixed-inputs-and-sample-counts). The client records end-to-end
latency and reports the median. A fresh server is started for each profile (TP1, TP2, SP2, SP4).

**Steps**:

1. Start the server per profile with the commands in [Quick start](#quick-start), adding the profile flags from [Scale out](#scale-out);
2. Send each workload via `/v1/images/edits` (1–3 condition images) at 1024x1024 and 2048x2048;
3. Record the latency and memory summaries.

**How values are computed**: latency is the client-side end-to-end median over the N measured
requests after one discarded warmup, in seconds (s). `SP4 vs TP1` is the TP1 median divided by the
SP4 median. Peak HBM/die is the mean per-die `npu-smi` maximum during a memory run, in GB
(1 GB = 1024 MB).

### Fixed inputs and sample counts

| Workload group | Input file | Seeds | Measured N |
| - | - | - | -: |
| Multi-image edit, 1 image | `edit1.jsonl` (5) | 1234–1238 | 5 |
| Multi-image edit, 2 images | `edit2.jsonl` (3) | 1334–1336 | 5 |
| Multi-image edit, 3 images | `edit3.jsonl` (3) | 2334–2336 | 5 |

Concurrency is 1. Both resolutions (1024x1024 and 2048x2048) run the 1-, 2-, and 3-condition-image workloads.
Each workload runs one discarded 2-step warmup (`--warmup-num-inference-steps 2`), then N measured requests at
the full 40 steps; `N` counts requests, so the client cycles manifest prompts when `N` exceeds the manifest length.
Condition images are `ref1.png`–`ref3.png` (1024x1024). Peak HBM/die is measured separately: for each memory-table
row, a fresh server runs one 2-step warmup request and one 40-step measured request. With `--vae-use-tiling`, all
profiles and the 2048x2048 tier complete within 64 GB per die.

### Reproducing a workload

Run from the repository root on the host so the relative image paths in the manifest resolve
against `tests/assets/qwen_image_edit/`.

Manifests are JSONL files with one JSON object per line. Each row supplies `prompt` (required),
optionally `seed`, and `image_paths` (a list of condition-image paths). Let the manifest have L
rows. Request i (zero-based) uses row i mod L, taking that row's `prompt` and `seed`; when N is at
most L this is the first N rows, and when N exceeds L the rows cycle in order. Row `width`,
`height`, and `num_inference_steps` override CLI values, and row `seed` overrides `--seed`; the
measured manifests contain no width/height/steps, so the CLI controls them. Other keys are passed
through unchanged via `extra_body`; `--seed 42` below is used only when the manifest has no `seed`
field. Whether a manifest row has 1, 2, or 3 condition images is determined by its `image_paths`
list.

Create a **sample manifest** `edit.jsonl` using the two bundled repository test images:

```bash
cat <<'EOF' > edit.jsonl
{"prompt": "Replace the cat's head in the first image with the dog's head from the second image and remove the green circle", "seed": 42, "image_paths": ["tests/assets/qwen_image_edit/qwen_image_edit_2511_test1.png", "tests/assets/qwen_image_edit/qwen_image_edit_2511_test2.png"]}
EOF
```

Note that `qwen_image_edit_2511_test1.png` is `1190x2032` (`qwen_image_edit_2511_test2.png` is
`1024x1024`), which differs from the `1024x1024` internal reference images (`ref1.png`–`ref3.png`)
used for the measured tables. The measured internal manifests and condition images are not
distributed with this repository, so the table numbers are reproducible only with those same
inputs; the command below runs a 1-request sample (`--num-prompts 1`, whereas the measured tables
use `--num-prompts 5`):

```bash
python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --endpoint /v1/images/edits --dataset custom \
  --dataset-path edit.jsonl --task i2i \
  --model Qwen/Qwen-Image-Edit-2511 --host 127.0.0.1 --port 8091 \
  --num-prompts 1 --max-concurrency 1 --warmup-requests 1 \
  --warmup-num-inference-steps 2 \
  --width 1024 --height 1024 --num-inference-steps 40 --seed 42 \
  --extra-body '{"true_cfg_scale": 4.0, "guidance_scale": 1.0, "negative_prompt": " "}'
```

**Client timeout for `2048x2048` on TP1**: stock `benchmarks/diffusion/diffusion_benchmark_serving.py`
creates `aiohttp.ClientSession()` without a `timeout` argument, so `/v1/images/edits` inherits
`aiohttp`'s default **300 s** total timeout (`--video-job-timeout` applies only to `/v1/videos`).
On TP1 at `2048x2048`, the 2-image (`399.49 s`) and 3-image (`515.78 s`) workloads exceed 300 s,
and the 1-image workload (`298.97 s`) sits at the boundary. The A3 measurements in this recipe
used a **900 s** request timeout for `1024x1024` and **1800 s** for `2048x2048`. To run
`--width 2048 --height 2048` without modifying repository code, override the default
`aiohttp.ClientSession` timeout via a temporary `sitecustomize.py` and `PYTHONPATH`:

```bash
mkdir -p /tmp/aiohttp_timeout
cat <<'EOF' > /tmp/aiohttp_timeout/sitecustomize.py
import aiohttp

_orig_init = aiohttp.ClientSession.__init__


def _patched_init(self, *args, **kwargs):
    if kwargs.get("timeout") is None:
        kwargs["timeout"] = aiohttp.ClientTimeout(total=1800)
    return _orig_init(self, *args, **kwargs)


aiohttp.ClientSession.__init__ = _patched_init
EOF

PYTHONPATH=/tmp/aiohttp_timeout python benchmarks/diffusion/diffusion_benchmark_serving.py \
  --endpoint /v1/images/edits --dataset custom \
  --dataset-path edit.jsonl --task i2i \
  --model Qwen/Qwen-Image-Edit-2511 --host 127.0.0.1 --port 8091 \
  --num-prompts 1 --max-concurrency 1 --warmup-requests 1 \
  --warmup-num-inference-steps 2 \
  --width 2048 --height 2048 --num-inference-steps 40 --seed 42 \
  --extra-body '{"true_cfg_scale": 4.0, "guidance_scale": 1.0, "negative_prompt": " "}'
```

### Multi-image edit latency (s, median)

| Model | Workload | Steps | TP1 | TP2 | SP2 | SP4 | SP4 vs TP1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen-Image-Edit-2511 | 1024x1024, 1 img | 40 | 81.80 s | 52.90 s | 49.31 s | 30.53 s | 2.68x |
| Qwen-Image-Edit-2511 | 1024x1024, 2 img | 40 | 143.03 s | 86.07 s | 79.76 s | 46.13 s | 3.10x |
| Qwen-Image-Edit-2511 | 1024x1024, 3 img | 40 | 223.16 s | 128.03 s | 119.10 s | 65.41 s | 3.41x |
| Qwen-Image-Edit-2511 | 2048x2048 (extreme), 1 img | 40 | 298.97 s | 169.39 s | 156.98 s | 82.94 s | 3.60x |
| Qwen-Image-Edit-2511 | 2048x2048 (extreme), 2 img | 40 | 399.49 s | 221.82 s | 207.07 s | 107.93 s | 3.70x |
| Qwen-Image-Edit-2511 | 2048x2048 (extreme), 3 img | 40 | 515.78 s | 285.78 s | 270.26 s | 137.68 s | 3.75x |

### Peak HBM per die (npu-smi)

| Model | Task | Parallelism | Workload | NPU dies | Peak HBM/die |
| --- | --- | --- | --- | ---: | ---: |
| Qwen-Image-Edit-2511 | Multi-image edit | TP1 | 1024x1024, 3 img | 1 | 59.5 GB |
| Qwen-Image-Edit-2511 | Multi-image edit | TP2 | 1024x1024, 3 img | 2 | 40.3 GB |
| Qwen-Image-Edit-2511 | Multi-image edit | SP2 | 1024x1024, 3 img | 2 | 59.3 GB |
| Qwen-Image-Edit-2511 | Multi-image edit | SP4 | 1024x1024, 3 img | 4 | 58.7 GB |
| Qwen-Image-Edit-2511 | Multi-image edit | TP1 | 2048x2048 (extreme), 3 img | 1 | 61.2 GB |
| Qwen-Image-Edit-2511 | Multi-image edit | TP2 | 2048x2048 (extreme), 3 img | 2 | 41.6 GB |
| Qwen-Image-Edit-2511 | Multi-image edit | SP2 | 2048x2048 (extreme), 3 img | 2 | 60.1 GB |
| Qwen-Image-Edit-2511 | Multi-image edit | SP4 | 2048x2048 (extreme), 3 img | 4 | 59.2 GB |

## Reproducibility

- **Image and versions**: tag `quay.io/ascend/vllm-omni:v0.34.0-a3`, digest in the Software environment
  table; vLLM-Omni is upstream `v0.34.0` tag (`06a28821a`), vLLM 0.34.0. Collect the manifest digest with:

  ```bash
  docker image inspect quay.io/ascend/vllm-omni:v0.34.0-a3 \
    --format '{{index .RepoDigests 0}}'
  ```

  `RepoDigests` is the immutable registry digest; Docker's `.Id` is a local config hash, not comparable across machines.
- **Model revision and offline pre-cache**: pin `Qwen/Qwen-Image-Edit-2511@6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9`
  for comparable measurements or when running with `HF_HUB_OFFLINE=1`. Pre-cache the pinned revision
  on the host before starting the container (the `$HOME/.cache/huggingface` mount exposes it to
  `vllm serve`), then append `--revision 6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9` to `vllm serve`:

  ```bash
  pip install -U huggingface_hub

  hf download Qwen/Qwen-Image-Edit-2511 \
    --revision 6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9
  ```

- **Scope**: only A3 on `quay.io/ascend/vllm-omni:v0.34.0-a3` is in scope; other hardware and images are out of scope.

## Notes

- **Memory table**: `Peak HBM/die` is the mean per-die `npu-smi` maximum across the dies used by one test; `NPU dies` is the die count. On shared hosts, `npu-smi` includes card/baseline overhead.
- **Memory vs parallelism**: Ulysses (SP) shards the sequence/tokens, not the weights; every rank still holds the full text encoder/DiT/VAE. At batch 1 the activation share is small, so read per-die memory alongside the parallelism mode.
- **Resolution scope**: 1024x1024 is the native reference-image size; 2048x2048 is the extreme tier.
- **Condition-image counts**: the test covers 1, 2, and 3 condition images (`ref1.png`–`ref3.png`); the pipeline accepts up to 4.
- **Quality scope**: this recipe covers latency, speedup, and memory only; no PSNR/LPIPS or paired input/output quality check is claimed.
- **Limits**: single machine, single measurement session, shared host; run-to-run variation is not isolated.

## Supported features

| Capability | Status | Notes |
| - | - | - |
| Multi-image edit serving | Supported | OpenAI-compatible `/v1/images/edits` via `QwenImageEditPlusPipeline`; up to 4 condition images |
| Condition-image counts | Supported | 1, 2, and 3 condition images (`ref1.png`–`ref3.png`) |
| Resolution ladder | See the latency table above | 1024x1024 (native reference-image size) and 2048x2048 (extreme) |
| TP1 / TP2 / SP2 / SP4 serving | See the latency table above | TP2 is tensor-parallel; SP2/SP4 are Ulysses |
| FP8 | Not supported | Ascend 910B family has no FP8 datatype |
| Diffusion CUDA / NPU graph | Not supported | Runs eager via `--enforce-eager` |

See [`diffusion_features.md`](../../docs/user_guide/diffusion_features.md) for the shared feature guide.

## Additional resources

- [Qwen-Image-Edit.md](./Qwen-Image-Edit.md) — GPU guide for the Qwen-Image-Edit family
- [NPU installation](../../docs/getting_started/installation/npu.md)
