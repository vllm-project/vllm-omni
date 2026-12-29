# H3-Image regression coverage

The serving tests use release weights, including at `core_model`: there is no
H3-Image tiny builder. A single GPU uses layerwise offload for both the DiT and
text encoder. Cache the image checkpoint and the matching base H3 text encoder;
plan for about 135 GB of weights and at least 150 GB of free host RAM for offload.

From the repository root in the installed serving/test environment:

```bash
pytest -sv tests/e2e/online_serving/test_minimax_h3_image.py \
  -m 'core_model and diffusion and cuda and H100 and cards_1' \
  --run-level core_model
pytest -sv tests/e2e/online_serving/test_minimax_h3_image.py \
  -m 'advanced_model and diffusion and cuda and H100 and cards_1' \
  --run-level advanced_model
```

CUDA Ready runs generation and single-reference editing on one H100. CUDA
Merge runs two-reference editing on one H100 and generation and single-reference
editing on two H100 GPUs with resident DiT TP2 and text-encoder TP2. Select the
two-GPU cases with
`advanced_model and cuda and H100 and cards_2`.

AMD READY runs the same two generation and editing cases on one MI325. AMD MERGE
runs two-reference editing on one MI325 and generation and single-reference
editing with TP2 on two MI325s. The one-GPU AMD cases serve the whole model
resident (about 116 GiB) instead of offloading it: layerwise offload of both
components exceeds the 150 GiB host memory of the one-GPU CI pod. For a local
run, use `rocm and MI325` in place of `cuda and H100` in the matching selector
and keep the same run level and `cards_1` or `cards_2` mark.

For NPU Ready on Atlas 800T A3, use `npu and A3 and cards_1` in place of
`cuda and H100 and cards_1` in the `core_model` command. The eager DLO server
uses one die of an A3 card for generation and single-reference editing.

Set `VLLM_TEST_MINIMAX_H3_IMAGE_MODEL` to use a local complete checkpoint.
The existing external-server 4K transfer regression remains separately selectable
with `cards_4` and requires `H3_IMAGE_TEST_BASE_URL`.

## Performance

Nightly measures 2048² text-to-image and single-reference editing at six steps,
with two warmups and two measured sweeps per endpoint: ten requests at concurrency
one and 32 at concurrency 16. Buildkite retains the latency and throughput results.
AMD NIGHTLY requires both cases to execute successfully. These measurement jobs
have no device-specific performance thresholds.

| CI device | Deployment | Pytest device count |
| --- | --- | ---: |
| H100, 1 card | DiT and text-encoder layer offload | 1 |
| H100, 4 cards | Resident DiT TP4 and text-encoder TP4, batched VAE decode and refined-text reuse | 4 |
| MI325, 4 cards | Resident DiT TP4 and text-encoder TP4 | 4 |
| Atlas 800T A3, 1 card | Ulysses SP2, text-encoder TP2, DiT layer offload with AllGather | 2 |
| Atlas 800T A3, 4 cards | Resident DiT TP8 and text-encoder TP8 | 8 |

A3 exposes two dies per card. Its pytest selector and `--num-gpus` count dies.
The CUDA performance jobs have a 60-minute timeout. AMD jobs budget 165 minutes
for pytest within a 180-minute job.

```bash
export BENCHMARK_DIR=tests/dfx/perf/results
pytest -sv tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file tests/dfx/perf/tests/test_minimax_h3_image_vllm_omni.json \
  -m 'full_model and diffusion and cuda and H100 and cards_1' --run-level full_model
```

Use the matching device and count for the other rows. Cache the GPT-2 tokenizer
and model weights before running offline. Editing uses a synthetic reference.

## Diffusers accuracy checks

On one H100, the pinned Modular Diffusers pipeline generates reference images in PNG format
with component-level CPU offload. The vLLM-Omni server uses single-GPU
layerwise offload. The test resolves the model's `main` once and passes the
same local snapshot to both implementations. It records the resolved commit in
the accuracy results. CUDA Nightly compares text-to-image and single-reference
editing with the same text encoder in both implementations. Text-to-image uses
seed 42 and sets `min_generation_area` to 1024², so it generates directly on a
1024² canvas. The NPU recipe's 1024² text-to-image benchmark generates on a
2048² canvas and downsamples the result. Editing uses seed 1234 and generates on
a 2048² canvas. Both cases use a CPU generator and the checkpoint's six-step
schedule.

For editing, the reference script draws the target and reference noise in
Omni's order and passes both tensors to Diffusers. Diffusers samples the
reference VAE posterior using the advanced generator. The test retains one
PNG per implementation and case and records SSIM and PSNR.

From the repository root, source
`tests/e2e/accuracy/minimax_h3_image/setup_reference.sh` and run the accuracy
test with `--run-level full_model`. The first run needs access to the pinned
Diffusers source and the model's `main` snapshot. For offline runs, cache both
weight formats. The CUDA edit case also needs `examples/reference1.png` and
`examples/prompt.edit.txt` from that snapshot. The CUDA Nightly job retains
images, metrics, and standard `result_acc_*.json` accuracy summaries. The test allocates
up to 3 minutes for reference preflight, 20 for CUDA reference generation, 10
for server startup, and 3 per image request. These limits leave at
least 10 minutes of the 60-minute job for setup, cleanup, and artifacts.

Every run checks both SSIM and PSNR against the device and task floors in
[`thresholds.json`](../accuracy/minimax_h3_image/thresholds.json).
`resolve_similarity_thresholds()` selects the device row for each task.
Unmatched devices use `default`, the lowest measured floors across devices
for that task. The test saves images, `metrics.json`
and the measured values and baselines in `result_acc_*.json` before assertions.

The December 26–28, 2026 runs used model revision `8ced60068623def5b74b4d10558117cb61d6482d`.
For each device and task, take the minimum of each metric independently across
the three runs and all measured profiles. Round down to 0.01 SSIM and whole dB.
The H100 runs covered `default-dlo` and `cuda-tp1-nightly`. The four-GPU profile
uses the same H100 floors and was not measured in these builds.

| Device | Task | Min SSIM | Min PSNR (dB) | SSIM floor | PSNR floor (dB) |
| --- | --- | ---: | ---: | ---: | ---: |
| H100 | t2i | 0.975755 | 29.221186 | 0.97 | 29 |
| H100 | edit | 0.973567 | 31.934130 | 0.97 | 31 |
| A3 | t2i | 0.988619 | 34.550255 | 0.98 | 34 |
| MI300 | t2i | 0.982421 | 31.107796 | 0.98 | 31 |
| MI300 | edit | 0.978441 | 32.037300 | 0.97 | 32 |

The AMD jobs select the `MI325` pytest marker and ran on MI300X hardware,
recorded as `MI300` in the results. Both device rows use the MI300X floors.
The three builds contain no independent MI325X measurements.

- H100 builds [23761](https://buildkite.com/vllm/vllm-omni/builds/23761#01a2b1ce-21f9-401d-8a6d-7b58ad02cddf),
  [23792](https://buildkite.com/vllm/vllm-omni/builds/23792#01a2b6f5-3bcb-4cc4-a96a-ae658a363117)
  and [23839](https://buildkite.com/vllm/vllm-omni/builds/23839#01a2bc1c-a14f-478e-8634-46e5f5b3d418).
- A3 builds [15410 (successful retry)](https://buildkite.com/vllm/vllm-omni-npu-ci/builds/15410#01a2b6b6-515a-40a2-9d90-bee4e179f3be),
  [15433](https://buildkite.com/vllm/vllm-omni-npu-ci/builds/15433#01a2b8ab-be3c-4c52-8ff6-c7090162f676)
  and [15489](https://buildkite.com/vllm/vllm-omni-npu-ci/builds/15489#01a2bdd2-05c6-42de-9f2d-f31004cc3926).
- MI300X builds [19894](https://buildkite.com/vllm/vllm-omni-amd-ci/builds/19894#01a2b1a4-6d95-42a5-8de3-ed8972e253ca),
  [19919](https://buildkite.com/vllm/vllm-omni-amd-ci/builds/19919#01a2b6ca-ef3b-4239-9778-24b365859006)
  and [19963](https://buildkite.com/vllm/vllm-omni-amd-ci/builds/19963#01a2bbf1-2a26-45fe-97b3-a6600bb18634).

A3 Nightly compares direct 1024² text-to-image on one die per implementation. The
Diffusers reference uses leaf-level offload for the text encoder and one block
per group for the DiT, with a 35-minute generation timeout. Omni has 20 minutes
for engine initialization within a 21-minute server startup budget. The NPU
phase budgets total 62 minutes of the 75-minute job, and the job retains the
text-to-image accuracy artifacts. For a manual run, initialize the CANN
environment, source `setup_reference.sh`, and select
`full_model and npu and A3 and cards_1`.
