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
- Quick start: [TP1 quick start](#quick-start)

## When to use this recipe

Use it to evaluate Qwen-Image-2.1 serving latency and scaling on one A3 node: base versus Turbo, TP1/TP2/SP2/SP4 (1/2/4-die tensor or sequence parallelism), and the effect of resolution and condition-image count.

For profile selection, start with TP1 on a single 64 GB die for the simplest deployment. On 2 dies, prefer **TP2** over SP2—its latency matches or slightly beats SP2 while saving roughly 10–11 GB of HBM per die on multi-image edit (for example, `37.3 GB` vs `48.9 GB` on 4-image edit) because TP shards weights. On 4 dies, choose **SP4** for lower latency, keeping in mind that Ulysses sequence parallelism does not shard weights, so per-die HBM stays close to TP1. Avoid SP4 for small `512x512` workloads: on `512x512` Turbo, SP4 is slightly slower than TP1 (`0.78 s` vs `0.77 s`, `0.99x`) because of SP communication overhead.

## Quick start

### Start the container

If you plan to try SP4 or benchmark all profiles (TP1/TP2/SP2/SP4), mount all four dies up front—`--device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3`—and check free dies with `npu-smi` so you do not recreate the container later.

The default TP1 command below mounts one die (`/dev/davinci0`):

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

The HF-cache mount exposes host downloads to `vllm serve`; `/data` is an optional workspace.

### Start the server (TP1)

Inside the container:

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# ASCEND_RT_VISIBLE_DEVICES: comma-separated die ids matching docker --device; TP1=0, TP2/SP2=0,1, SP4=0,1,2,3.
export ASCEND_RT_VISIBLE_DEVICES=0

export PORT=8091

vllm serve Qwen/Qwen-Image-2.1 \
  --omni --host 0.0.0.0 --port "$PORT" \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --num-gpus 1 --enforce-eager --trust-remote-code
```

`vllm serve` resolves the public ID from the mounted HF cache or downloads it online; for pinned revisions or offline serving (`HF_HUB_OFFLINE=1`), see [Reproducibility](#reproducibility). This starts the 50-step base model. For the 8-step distilled Turbo variant, replace both `Qwen/Qwen-Image-2.1` arguments with `Qwen/Qwen-Image-2.1-Turbo`, keep `true_cfg_scale=1.0`, and omit `num_inference_steps` in requests so the checkpoint's `sample_sigmas` runs the fixed 8-step schedule.

### Verification

**Run in a second terminal on the host** while the TP1 server stays running. First smoke-test base T2I and decode `b64_json` to `verify.png`:

```bash
curl -fsS http://127.0.0.1:8091/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen-Image-2.1", "prompt": "A ceramic vase on a wooden table", "size": "1024x1024", "num_inference_steps": 50, "true_cfg_scale": 1.0, "seed": 42, "response_format": "b64_json"}' \
  | python3 -c 'import base64, json, sys; open("verify.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

Next, smoke-test multi-image edit with the `verify.png` generated above and decode the result to `verify_edit.png` (repeat `-F 'image=@...'` for multiple condition images):

```bash
curl -fsS http://127.0.0.1:8091/v1/images/edits \
  -F 'model=Qwen/Qwen-Image-2.1' -F 'prompt=Paint the vase blue and keep the table unchanged' \
  -F 'size=1024x1024' -F 'num_inference_steps=50' -F 'true_cfg_scale=1.0' \
  -F 'seed=42' -F 'response_format=b64_json' -F 'image=@verify.png' \
  | python3 -c 'import base64, json, sys; open("verify_edit.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

For Turbo, change `model` to `Qwen/Qwen-Image-2.1-Turbo` and omit `num_inference_steps`; `sample_sigmas` runs the fixed 8-step grid with `true_cfg_scale=1.0`.

### Scale out

| Profile | Example visible dies | `--num-gpus` | Additional flags |
| - | - | -: | - |
| TP1 | `0` | 1 | — |
| TP2 | `0,1` | 2 | `--tensor-parallel-size 2` |
| SP2 | `0,1` | 2 | `--ulysses-degree 2 --ulysses-mode strict` |
| SP4 | `0,1,2,3` | 4 | `--ulysses-degree 4 --ulysses-mode strict` |

Use `npu-smi` to pick free dies, mount the matching `--device /dev/davinciN` flags, and set `ASCEND_RT_VISIBLE_DEVICES` to those visible dies.

Complete SP4 example. On the host, start a container with four dies mounted:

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

vllm serve Qwen/Qwen-Image-2.1 \
  --omni --host 0.0.0.0 --port "$PORT" \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --num-gpus 4 --ulysses-degree 4 --ulysses-mode strict \
  --enforce-eager --trust-remote-code
```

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

## Hardware

| Item | A3 |
| - | - |
| Accelerator / physical cards | Ascend A3 / 16; HCCS interconnect |
| Dies per card / HBM per die | 2 / 64 GB |
| Visible dies per profile | 1 (TP1), 2 (TP2/SP2), 4 (SP4) |
| Qualification scope | Single node; exclusive selected dies (on shared hosts, `npu-smi` includes card/baseline overhead) |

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

## Benchmarks (measured)

Measured on one A3 node with 16 physical cards (1, 2, or 4 visible dies per profile) for Qwen-Image-2.1 (50 steps) and Qwen-Image-2.1-Turbo (fixed 8-step distilled grid). All latency values are client-side end-to-end medians (s) over N measured requests after one discarded warmup, at concurrency 1, with a fresh server per profile; `SP4 vs TP1` is TP1 median divided by SP4 median. Peak HBM/die is the mean per-die `npu-smi` maximum (GB, 1 GB = 1024 MB) from a separate memory run per table row.

### Fixed inputs and sample counts

| Workload group | Input file | Seeds | Measured N |
| - | - | - | -: |
| T2I resolution ladder (512x512, 1024x1024, 1280x704, 1536x1536) | `t2i.jsonl` (20) | 42–61 | 20 |
| 2048x2048 extreme probe | `t2i.jsonl` (first 5) | 42–46 | 5 |
| Multi-image edit, 1 image | `edit1.jsonl` (5) | 1234–1238 | 10 |
| Multi-image edit, 2 images | `edit2.jsonl` (3) | 1334–1336 | 10 |
| Multi-image edit, 3 images | `edit3.jsonl` (3) | 2334–2336 | 10 |
| Multi-image edit, 4 images | `edit4.jsonl` (3) | 2234–2236 | 10 |

Each workload sends one discarded 2-step warmup (`--warmup-num-inference-steps 2`); Peak HBM/die runs on a separate server per memory-table row with one 2-step warmup and one 50-step measured request. For Turbo, `QwenImage21Pipeline` injects the checkpoint's 8-element `sample_sigmas` whenever `sigmas` is absent, so both warmup and measured requests execute the fixed 8-step grid (see [Reproducing a workload](#reproducing-a-workload)).

### Reproducing a workload

Run from the repository root on the host; the client needs only `pip install aiohttp numpy pillow requests tqdm` (no torch/vLLM).

Create minimal manifests for T2I and edit (`edit.jsonl` reuses `verify.png` from [Verification](#verification)):

```bash
cat <<'EOF' > t2i.jsonl
{"prompt": "A ceramic vase on a wooden table", "seed": 42}
EOF

cat <<'EOF' > edit.jsonl
{"prompt": "Paint the vase blue and keep the table unchanged", "seed": 42, "image_paths": ["verify.png"]}
EOF
```

Rows hold `prompt`, optional `seed`, and (for edits) `image_paths`; if `--num-prompts` is larger than the file, requests cycle rows in order, and row fields override CLI values.

Base T2I (50 steps):

```bash
python3 benchmarks/diffusion/diffusion_benchmark_serving.py \
  --endpoint /v1/images/generations --dataset custom --dataset-path t2i.jsonl \
  --task t2i --model Qwen/Qwen-Image-2.1 --host 127.0.0.1 --port 8091 \
  --num-prompts 1 --max-concurrency 1 --warmup-requests 1 --warmup-num-inference-steps 2 \
  --width 1024 --height 1024 --num-inference-steps 50 --seed 42 \
  --extra-body '{"true_cfg_scale": 1.0}'
```

Base multi-image edit (50 steps):

```bash
python3 benchmarks/diffusion/diffusion_benchmark_serving.py \
  --endpoint /v1/images/edits --dataset custom --dataset-path edit.jsonl \
  --task i2i --model Qwen/Qwen-Image-2.1 --host 127.0.0.1 --port 8091 \
  --num-prompts 1 --max-concurrency 1 --warmup-requests 1 --warmup-num-inference-steps 2 \
  --width 1024 --height 1024 --num-inference-steps 50 --seed 42 \
  --extra-body '{"true_cfg_scale": 1.0}'
```

Turbo T2I (omit `--num-inference-steps`; for edit use `--endpoint /v1/images/edits --task i2i --dataset-path edit.jsonl`):

```bash
python3 benchmarks/diffusion/diffusion_benchmark_serving.py \
  --endpoint /v1/images/generations --dataset custom --dataset-path t2i.jsonl \
  --task t2i --model Qwen/Qwen-Image-2.1-Turbo --host 127.0.0.1 --port 8091 \
  --num-prompts 1 --max-concurrency 1 --warmup-requests 1 \
  --width 1024 --height 1024 --seed 42 --extra-body '{"true_cfg_scale": 1.0}'
```

Even when `--num-inference-steps` is omitted, the benchmark client still sends its defaults (`50` for measured requests, `2` for warmup), but `QwenImage21Pipeline` injects the Turbo checkpoint's 8-element `sample_sigmas` whenever a request has no `sigmas`, and `retrieve_timesteps` resolves the step count from `len(sigmas)`, so both warmup and measured requests run the fixed 8-step schedule.

The quick commands use `--num-prompts 1`; the measured tables used N=20 (T2I ladder), N=5 (2048x2048 first 5 seeds), and N=10 (edits cycling 3–5-row manifests), as listed in [Fixed inputs and sample counts](#fixed-inputs-and-sample-counts). Use `--width 2048 --height 2048` for the 2048x2048 probe. The measured prompts and reference images are internal test assets not distributed with this repository, so the table values reproduce only with those same inputs.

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
| Qwen-Image-2.1 | Text-to-image | TP1 | 2048x2048 | 1 | 56.4 GB |
| Qwen-Image-2.1 | Text-to-image | TP2 | 2048x2048 | 2 | 50.2 GB |
| Qwen-Image-2.1 | Text-to-image | SP2 | 2048x2048 | 2 | 57.2 GB |
| Qwen-Image-2.1 | Text-to-image | SP4 | 2048x2048 | 4 | 57.1 GB |
| Qwen-Image-2.1-Turbo | Multi-image edit | TP1 | 1024x1024, 4 img | 1 | 47.4 GB |
| Qwen-Image-2.1-Turbo | Multi-image edit | TP2 | 1024x1024, 4 img | 2 | 37.3 GB |
| Qwen-Image-2.1-Turbo | Multi-image edit | SP2 | 1024x1024, 4 img | 2 | 48.9 GB |
| Qwen-Image-2.1-Turbo | Multi-image edit | SP4 | 1024x1024, 4 img | 4 | 48.2 GB |
| Qwen-Image-2.1-Turbo | Text-to-image | TP1 | 2048x2048 | 1 | 56.5 GB |
| Qwen-Image-2.1-Turbo | Text-to-image | TP2 | 2048x2048 | 2 | 50.3 GB |
| Qwen-Image-2.1-Turbo | Text-to-image | SP2 | 2048x2048 | 2 | 57.2 GB |
| Qwen-Image-2.1-Turbo | Text-to-image | SP4 | 2048x2048 | 4 | 57.2 GB |

## Reproducibility

- **Image**: tag `quay.io/ascend/vllm-omni:v0.34.0-a3`, digest in the Software environment table; vLLM-Omni is upstream `v0.34.0` tag (`06a28821a`), vLLM 0.34.0. For the pullable digest run:

  ```bash
  docker image inspect quay.io/ascend/vllm-omni:v0.34.0-a3 --format '{{index .RepoDigests 0}}'
  ```

  `RepoDigests` is the immutable registry digest, not Docker's local `.Id`.
- **Pinned revisions / offline**: with `HF_HUB_OFFLINE=1` or for exact reproduction, pin `Qwen/Qwen-Image-2.1@b3179ad355be050328e483a9dfdd9e60cd62adfa` and `Qwen/Qwen-Image-2.1-Turbo@fc13ba1986fcb905854dc8de2f52eee395f49b5b`. Pre-cache on the host before starting the container (visible through the HF-cache mount), then add `--revision <sha>` to `vllm serve`:

  ```bash
  pip install -U huggingface_hub
  hf download Qwen/Qwen-Image-2.1 --revision b3179ad355be050328e483a9dfdd9e60cd62adfa
  hf download Qwen/Qwen-Image-2.1-Turbo --revision fc13ba1986fcb905854dc8de2f52eee395f49b5b
  ```

- **Scope**: only A3 on `quay.io/ascend/vllm-omni:v0.34.0-a3` is measured; A2/A5 and the 910B1 / vLLM 0.32.0 numbers in [`Qwen-Image-2.1-NPU.md`](./Qwen-Image-2.1-NPU.md) are historical and out of scope.

## Notes

- **TP2 observation**: on this A3 node TP2 is about 1.5× faster than TP1, whereas the 910B1 historical reference [`Qwen-Image-2.1-NPU.md`](./Qwen-Image-2.1-NPU.md) reports TP2 ≈ TP1; treat this as a hardware/version observation and re-measure on your own node.
- **Memory**: selected dies are exclusive to the test, but on shared hosts `npu-smi` includes card/baseline overhead. Base and Turbo peaks are close (for example, 2048x2048 TP1 56.4 vs 56.5 GB; SP4 57.1 vs 57.2 GB), and the measurement does not isolate the inference schedule as the cause.
- **Limits**: single shared A3 host, two independent measurement sessions (base `2026-12-17`, Turbo `2026-12-07`); latency and memory only; differences below about 5% are noise, especially the 512x512 four-card cell.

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

## References

- [`Qwen-Image-2.1.md`](./Qwen-Image-2.1.md) — GPU recipe
- [`Qwen-Image-2.1-NPU.md`](./Qwen-Image-2.1-NPU.md) — 910B1 historical NPU reference
- [NPU installation](../../docs/getting_started/installation/npu.md)
- [`diffusion_benchmark_serving.py`](../../benchmarks/diffusion/diffusion_benchmark_serving.py) — benchmark client
- [`supported_models.md`](../../docs/models/supported_models.md)
- [`diffusion_features.md`](../../docs/user_guide/diffusion_features.md) — diffusion feature matrix
