# HunyuanImage online comparison preparation

This explicit entry runs only SGLang HunyuanImage. It is not in the weekly
schedule yet. Reuse existing vLLM nightly data; do not start a vLLM or NPU run.
Instruct TP4 is a functional check and optional historical baseline. It does
not cover [#192](https://github.com/JiusiServe/vllm-omni-project-manage/issues/192)'s
H100 Distil online-FP8/SP4 or AR+DiT scenarios, which this SGLang path does not
support. Do not automatically add its results to Comparisons or weekly jobs.

Source audit on 2026-12-02 resolved SGLang-Omni main to
`09e6554806008f8db56f41965ad46b703f442c13`, which declares `sglang==0.5.23`.
Its Dockerfile pins base image
`lmsysorg/sglang@sha256:f7876bef696ccf9cf75a2bf7ccb82970f5fac577f082fb8ca95c9a59d2160eb5`.
The audited native SGLang source is `297e54fd105e974cdf401e5b4d20253a22c16f90`.
Resolve a fresh SGLang-Omni main once per future run, using the existing
`.buildkite/cuda/scripts/build_weekly_comparison.py` source-lock rules; retain
that round's exact source/environment lock. These preparation notes do not
claim an image has been built or a GPU run has passed.

Use an isolated environment, leaving the shared nightly environment intact.
After installing the frozen compatible sources, prepare the model before
booking GPUs:

```sh
SG_PYTHON=/path/to/isolated-sglang/bin/python
SG_BIN=$(dirname "$SG_PYTHON")
SG_LOCAL_CACHE=$(mktemp -d /tmp/pr1994-hunyuan-cache.XXXXXX)
export SGLANG_DIFFUSION_CACHE_ROOT="$SG_LOCAL_CACHE"
export SGLANG_CACHE_DIR="$SG_LOCAL_CACHE/sglang"
export PYTHONPYCACHEPREFIX="$SG_LOCAL_CACHE/pycache"
"$SG_BIN/hf" download tencent/HunyuanImage-3.0-Instruct \
  --revision 2ec2c78bee7d4b94157341fba86c4c2c7b1858b2
```

The 0.5.23 native HTTP API drops Hunyuan's `bot_task` and `system_prompt`
without its model-owned field declaration. Apply the narrow patch in this
isolated environment. CRLF in the audited upstream file requires
`--ignore-space-change`. If upstream already includes the fix, skip applying
the patch and require the same CPU test to pass without skips.

Use local cache storage: the isolated 0.5.23 run hit CPFS stale-handle/EIO
errors while reading a compiled Triton kernel during warmup. SGLang replaces
temporary Triton/Inductor paths using `SGLANG_DIFFUSION_CACHE_ROOT`, so setting
`TRITON_CACHE_DIR` alone does not keep that cache on local disk.

```sh
SG_SOURCE_ROOT=$(
  "$SG_PYTHON" -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("sglang").origin).resolve().parent.parent)'
)
SG_PATCH="$PWD/docker/patches/sglang-hunyuan-image-request-fields.patch"
git -C /tmp apply --check --ignore-space-change --unsafe-paths \
  --directory="$SG_SOURCE_ROOT" "$SG_PATCH"
git -C /tmp apply --ignore-space-change --unsafe-paths \
  --directory="$SG_SOURCE_ROOT" "$SG_PATCH"
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 "$SG_PYTHON" -m pytest \
  --noconftest -o addopts= -q tests/dfx/perf/tests/test_sglang_hunyuan_request.py
```

For the Instruct TP4 quality diagnostic, apply the separate denoising patch
to the same isolated 0.5.23 installation. It uses the checkpoint's shifted
sigma grid and retains FP32 latents between Euler updates. With 8 steps and
shift 3, the last model timestep is 300. CPU comparisons at 1, 2, 8, and 50
steps covered the scheduler. Image quality still requires a checkpoint run.
Set `RUN_DIR` to a parent evidence directory for the fingerprints. Pass a new,
uncreated child such as `$RUN_DIR/smoke` or `$RUN_DIR/measured` as the runner's
`--output-dir`; the runner creates that directory itself.

```bash
mkdir -p "${RUN_DIR:?Set RUN_DIR to the diagnostic output directory}"
SG_DENOISING_PATCH="$PWD/docker/patches/sglang-hunyuan-image-denoising.patch"
SG_RUNTIME="$SG_SOURCE_ROOT/sglang/multimodal_gen/runtime"
SG_DENOISING_FILES=("$SG_RUNTIME/pipelines/hunyuan_image3.py"
  "$SG_RUNTIME/pipelines_core/stages/model_specific_stages/hunyuan_image3/ar_stage.py")
sha256sum "$SG_DENOISING_PATCH" "${SG_DENOISING_FILES[@]}" > "$RUN_DIR/denoising-before.sha256"
git -C /tmp apply --check --ignore-space-change --unsafe-paths \
  --directory="$SG_SOURCE_ROOT" "$SG_DENOISING_PATCH"
git -C /tmp apply --ignore-space-change --unsafe-paths \
  --directory="$SG_SOURCE_ROOT" "$SG_DENOISING_PATCH"
sha256sum "${SG_DENOISING_FILES[@]}" > "$RUN_DIR/denoising-after.sha256"
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 "$SG_PYTHON" -m pytest \
  --noconftest -o addopts= -q tests/dfx/perf/adapters/manual_patches/hunyuan_denoising_check.py
```

Within an approved four-GPU reservation, run from this worktree; use a new
output directory and the exact path printed by `hf download`. First create a
one-request config and run it with the same entry below, using a separate
output directory:

```sh
jq '.[0].benchmark_params[0]["num-prompts"] = 1' \
  tests/dfx/perf/deploy/sgl_hunyuan_image3_online.json > /path/to/smoke-config.json
```

After that smoke result passes request and image validation, the unchanged
ten-request configuration is available for an optional historical measurement:

```sh
"$SG_PYTHON" -m tests.dfx.perf.scripts.run_sglang_diffusion_benchmark \
  --config tests/dfx/perf/deploy/sgl_hunyuan_image3_online.json \
  --model-snapshot /data/models/hub/models--tencent--HunyuanImage-3.0-Instruct/snapshots/2ec2c78bee7d4b94157341fba86c4c2c7b1858b2 \
  --output-dir /path/to/new-run-directory
```

The existing diffusion client sends ten distinct literal `Random prompt
{idx} for benchmarking diffusion models` prompts, concurrency 1, 1024×1024,
eight steps, seed 42. One two-step warmup is outside the measured interval.
`guidance_scale=5`, `bot_task=auto`, `system_prompt=none` reproduce the audited
vLLM request defaults. The SGLang defaults would use guidance 2.5 and a long
system prompt, so relying on those defaults would change the workload.

`diffusion_result_sglang_online.json` records actual GPU names/memory,
SGLang-Omni SHA, native SGLang SHA when available, package versions, runtime
file fingerprints, fixed checkpoint revision,
request parameters, raw metrics, and decoded measured image hashes/sizes.
All ten measured images must decode at 1024×1024. Warmup outputs are not saved.
`client.log`, `metrics.json`, and `media/` remain beside the result. Capture
the runner's stdout/stderr as the server log.
The 0.5.23 response's `peak_memory_mb` is the output rank's peak PyTorch
reserved memory in MiB, not a sum across all GPUs. Decoding an image checks
media integrity; this eight-step historical workload does not establish
image quality (the fixed Instruct checkpoint recommends 50 steps).

Historical vLLM checkpoint revision is unknown; its client seed was omitted
and its deployment supplied seed 42. Its `/v1/chat/completions` transport,
VAE patch parallelism/tiling, and current SGLang deployment differ. Preserve
these caveats. Record L20X as observed, and audit hardware equivalence before
assigning a canonical H200 comparison group. Do not merge four-H100 samples
into this baseline. Keep this functional/historical run outside automatic
comparison ingestion and weekly jobs. New #192 scenarios require separate
implementation and matching evidence; coordinate any environment-lock patch
allowlist changes before changing the shared weekly image.
