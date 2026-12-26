# Wan TeaCache validation

These scripts remain experimental: no production-qualified default is registered.
Cached runs pass an explicit `cache_config.wan_profile` through the production
backend. That profile binds the pinned model revision, BF16 dtype, PP/CFG topology,
and every stage's polynomial, input-distance bound, threshold and warmup steps.
The production hook clamps negative predictions and computes fully outside the
calibrated range. The observer no longer overrides those cache decisions.

Use `generate.py --trace-detail minimal` for a separate timing run: it suppresses
per-step trace writes and final-latent capture. Detailed runs remain required for
cache-use and latent audits; minimal runs do not supply that evidence. Historical
results below predate this production-path integration and are not reclassified
as passing results.

Generated outputs belong under an external `WAN_VALIDATION_ROOT`, outside the
source checkout. See the [evidence summary](results/README.md) for the archived
runs and remaining production-validation requirements.

The coefficient estimator collects each stamped CFG branch as a separate
trajectory on its local transformer/PP stage. Its CPU regression exercises the
collector and fitter; it does not qualify a production cache profile or provide
distributed orchestration for the standalone estimator.

## Inputs

Use the model and exact revision in `model.json`. Download its Diffusers snapshot
to `$WAN_VALIDATION_ROOT/model`; copy `prompts.json` into that directory. The
calibration split has 24 prompts with seeds 17 and 29. The held-out split has 12
separate prompts with seeds 101, 202 and 303. Do not tune on the held-out split.
Full runs use BF16, 512x512, 17 frames, 50 steps and guidance scale 5.0.

Install the repository's dependencies with the vLLM version the checkout
requires (0.34.0 at the current head), then pytest, numpy, scikit-image, imageio
and imageio-ffmpeg. Preserve an exact `pip freeze`, Python, Torch/CUDA versions,
GPU topology, source SHA and commands for each run. The October campaign used
vLLM 0.31.0 and Torch 2.13.0+cu130; the current evidence used vLLM 0.33.0/0.34.0
and Torch 2.14.0+cu130, all with Python 3.12.

```bash
export WAN_VALIDATION_ROOT=/shared/path/to/validation
export PATH=/shared/path/to/environment/bin:$PATH
export PYTHONPATH="$PWD/tools/wan_teacache_validation:$PWD"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_TARGET_DEVICE=cuda
# Preserve the scheduler's CUDA_VISIBLE_DEVICES.
python tools/wan_teacache_validation/campaign.py --phase calibrate --pp 1 --cfg 1 --root "$WAN_VALIDATION_ROOT/pp1-calibration"
python tools/wan_teacache_validation/campaign.py --phase calibrate --pp 2 --cfg 1 --root "$WAN_VALIDATION_ROOT/pp2-calibration"
```

Each calibration first records full-compute, branch-local input/residual changes,
then fits one quartic per PP stage. Threshold candidates use calibration prompts
only. `selection-ppN.json` records the chosen threshold. Run held-out comparisons
for each combination of PP and CFG in {1, 2} after selecting thresholds:

```bash
python tools/wan_teacache_validation/campaign.py --phase validate --pp 2 --cfg 2 --root "$WAN_VALIDATION_ROOT/pp2-cfg2-validation"
python tools/wan_teacache_validation/audit.py "$WAN_VALIDATION_ROOT/pp2-cfg2-validation/held-out" --pp 2 --cfg 2
```

The generator alternates native and cached requests in a single loaded model,
warms up both paths, and excludes loading, warmup and output serialization from
request timing. It saves float output arrays, MP4, first/middle/last frames, final
latents and real-hook per-rank decisions. `audit.py` checks first-call computation,
CFG rank/branch mapping, finite paired latents and actual skips. Detailed diagnostic timing includes rank-trace I/O and latent capture.
The campaign separately runs qualifying candidates with minimal tracing for
acceptance timing. Inspect videos as well as automated measurements.

`comparison.json` records mean frame SSIM, worst video mean SSIM, mean temporal
change error relative to native temporal change, and cached/native latency ratio.
Acceptance requires respectively >=0.95, >=0.90, <=0.10 and <=0.90.
Calibration evaluates the complete 24-prompt, two-seed split. Independent
validation refuses diagnostic or otherwise unqualified selections. Existing
experiment directories are never overwritten by a campaign retry. A failed gate
must remain visible; unsuccessful measurements must not be described as production
acceptance. The `smoke` split uses 5 frames at 256x256 and is only a startup test.

## Selection and independent evaluation

`refine.py` evaluates additional thresholds and optional early steps of full
computation on calibration prompts. For example:

```bash
python tools/wan_teacache_validation/refine.py --pp 1 --root "$WAN_VALIDATION_ROOT/pp1-refine" --thresholds .07 .075 .08 .085 .09
python tools/wan_teacache_validation/refine.py --pp 2 --root "$WAN_VALIDATION_ROOT/pp2-warmup30" --thresholds .1 --warmup-steps 30
```

After all calibration candidates finish, use `freeze.py` with the calibration
campaign directories to copy the chosen coefficients, input range, threshold,
warmup policy, prompt/model manifests and checksums into a new directory. Pass a
separate, clean checkout through `--source-checkout` and use that checkout for
evaluation. Point `WAN_VALIDATION_ROOT` at the frozen directory for those runs.
Pass the same `--pp` and `--cfg` as the campaign. The selector refuses held-out
inputs and candidates whose audit does not cover every stage, CFG rank, branch,
request and step with real skips. A candidate qualifies only with a receipt: the
complete calibration manifest (24 prompts x 2 seeds) at that topology, plus a
matched minimal-trace timing run of the same source commit and production profile.
Refinement subsets and runs without that timing run stay diagnostic. It selects
the fastest qualified candidate. If none qualifies, it
selects the candidate with the smallest worst normalized gate violation and marks
it `diagnostic_only: true`. Such a run remains a failed production candidate;
independent evaluation must not be used to tune it further.

PP2/CFG2 needs four GPUs on one node; the other topologies need one or two.
Preserve the scheduler's GPU visibility and capture `nvidia-smi topo -m`,
`pip freeze`, the source SHA and the command with each run.

## Metric definitions and limitations

SSIM uses decoded floating-point RGB frames before MP4 compression, Gaussian
weights (sigma 1.5), population covariance and data range 1. The reported video
SSIM is the mean over its 17 frames. Dataset SSIM averages those video means;
the minimum gate uses the lowest video mean.

The temporal metric is deliberately a comparison of motion changes, not just a
ratio of overall motion magnitudes. For each video, with native frames B and
cached frames C, it is:

```text
mean(abs(diff(C, time) - diff(B, time))) / (mean(abs(diff(B, time))) + 1e-8)
```

The dataset metric averages these per-video ratios. A value of 0.10 is the
acceptance limit. This metric can detect differences even when both videos look
smooth. No claim of visible flicker should be inferred solely from it. In BF16
it also responds to any numerical change: shifting half the elements of one
late transformer output by one BF16 ulp already exceeds 0.10 (see
[results](results/README.md)).

`comparison.json` also reports two diagnostics that are not gates: per-video
`motion_ratio`, `mean(abs(diff(C, time))) / mean(abs(diff(B, time)))`, and
`jitter_ratio`, the same ratio for second time differences. A value of 1.0 means
the cached video moves and jitters exactly as much as native; flicker raises
`jitter_ratio` and over-smoothing lowers both.

Latency is the ratio of total cached to total native request time over equal
request sets. Historical and detailed diagnostic measurements include trace
overhead; new campaign acceptance uses the separately recorded minimal-trace run. Loading, warmup, image/video export and
metric computation are excluded. `hits` counts reuse of the entire local block
stack, not individual layers. The audit verifies that each new request starts at
step zero with full computation, validates CFG branch mapping, and reports paired
latent max absolute error, RMSE and relative L2 error.

Use `quality_junit.py comparison.json quality.xml` to export all four measured
gates, including failures. A completed process means artifacts were
produced; production acceptance additionally requires every numerical, quality,
real-cache-use and performance check to pass.
