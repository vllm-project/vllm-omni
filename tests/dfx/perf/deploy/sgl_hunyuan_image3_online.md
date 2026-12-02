# HunyuanImage online comparison preparation

This explicit entry runs only SGLang HunyuanImage. It is not in the weekly
schedule yet. Reuse existing vLLM nightly data; do not start a vLLM or NPU run.

Source audit on 2026-12-02 resolved SGLang-Omni main to
`91377dd608dac589887a21f0422962ba35d53276`, which declares `sglang==0.5.23`.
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
"$SG_BIN/hf" download tencent/HunyuanImage-3.0-Instruct \
  --revision 2ec2c78bee7d4b94157341fba86c4c2c7b1858b2
```

The 0.5.23 native HTTP API drops Hunyuan's `bot_task` and `system_prompt`
without its model-owned field declaration. Apply the narrow patch in this
isolated environment. CRLF in the audited upstream file requires
`--ignore-space-change`. If upstream already includes the fix, skip applying
the patch and require the same CPU test to pass without skips.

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

Within an approved four-GPU reservation, run from this worktree; use a new
output directory and the exact path printed by `hf download`. First create a
one-request config and run it with the same entry below, using a separate
output directory:

```sh
jq '.[0].benchmark_params[0]["num-prompts"] = 1' \
  tests/dfx/perf/deploy/sgl_hunyuan_image3_online.json > /path/to/smoke-config.json
```

After that smoke result passes request and image validation, use the unchanged
ten-request configuration for the formal measurement:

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

Historical vLLM checkpoint revision is unknown; its client seed was omitted
and its deployment supplied seed 42. Its `/v1/chat/completions` transport,
VAE patch parallelism/tiling, and current SGLang deployment differ. Preserve
these caveats. Record L20X as observed, and audit hardware equivalence before
assigning a canonical H200 comparison group. Do not merge four-H100 samples
into this baseline. Add a consumer profile and weekly job only after a valid
result and matching evidence exist; coordinate any environment-lock patch
allowlist changes before changing the shared weekly image.
