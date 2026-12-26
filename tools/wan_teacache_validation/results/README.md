# Wan TeaCache evidence summary

**Experimental draft; production acceptance has not passed.** No default Wan
TeaCache profile is enabled. For PP=1, a profile selected on calibration prompts
passes the latency and both SSIM gates on held-out prompts. It fails the
temporal-error gate, as does every other change to the BF16 computation tested
here (section 4). For PP=2, no calibration profile has passed the latency and
SSIM gates together, and the diagnostic B200 runs fail the worst-video SSIM gate.

Generated videos, frames, traces, fitted profiles and machine snapshots are kept
outside the source tree and can be shared on request. See the
[reproduction entry point](../README.md), [pinned model](../model.json) and
[calibration/held-out prompts](../prompts.json).

## Setup

- Sections 2–3: source `c6241144f` (this branch merged with upstream `main`),
  vLLM 0.34.0, Torch 2.14.0+cu130. Sections 1 and 4: source `169ef799d`,
  vLLM 0.33.0. The upstream merge also changed `vllm_omni/diffusion/data.py` and
  the Wan pipeline, so the PP1 choice was re-measured on calibration at `c6241144f`.
- 2x NVIDIA RTX PRO 6000 Blackwell, driver 580.105.08, Python 3.12, cuDNN
  attention (the platform default).
- Wan2.1-T2V-1.3B at the pinned revision, BF16, 512x512, 17 frames, 50 steps,
  guidance 5.0, through the production hook with an explicit `wan_profile`.
- `generate.py --paired`. Latency is total cached / total native request time
  from the `--trace-detail minimal` run. Each reported profile also has a
  `--trace-detail detailed` run with the same profile bytes and source hashes;
  it produces identical videos and is used for `audit.py`.
- PP2/CFG2 needs four GPUs. It was run, together with a PP2/CFG1 comparison, on
  NVIDIA B200 (driver 580.126.20) at source `4e95c1d03`, which differs from
  `c6241144f` only in documentation. The vLLM, Torch and model versions are the
  same, but the default attention backend there is `TRTLLM_ATTN`, not cuDNN.
  PP2/CFG1 was repeated with `DIFFUSION_ATTENTION_BACKEND=CUDNN_ATTN` at source
  `5059bc260`, which also differs only in documentation.

## 1. Trace overhead in earlier latency numbers

In cache mode, detailed tracing appends one JSON row per step and branch, which
native runs do not do. Same source, profile and prompts, held-out split, median
of paired request ratios:

| Topology | detailed trace | minimal trace |
| --- | --- | --- |
| PP1/CFG1 | 0.973 | 0.951 |
| PP1/CFG2 | 0.979 | 0.953 |
| PP2/CFG1 | 0.989 | 0.943 |

A run that never skips (threshold 0.025) measures 1.007 and gives bit-identical
output, so the hook itself costs under 1%. The 1.027–1.10 ratios of the October
campaign included this tracing overhead.

## 2. Calibration (24 prompts x 2 seeds)

Selection rule, fixed before any held-out run: the lowest latency among profiles
with latency <= 0.90 and worst-video SSIM >= 0.94.

PP1/CFG1 sweep (source `169ef799d`):

| warmup / threshold | latency | SSIM mean / min | temporal |
| --- | --- | --- | --- |
| 30 / 0.10 | 0.855 | 0.976 / 0.947 | 0.282 |
| **30 / 0.13** | **0.837** | **0.975 / 0.946** | **0.288** |
| 30 / 0.16 | 0.800 | 0.966 / 0.906 | 0.335 |
| 30 / 0.20 | 0.764 | 0.957 / 0.914 | 0.379 |
| 40 / 0.20 | 0.892 | 0.977 / 0.944 | 0.286 |
| 20 / 0.10, 0.13, 0.16 | 0.71–0.76 | 0.93–0.94 / 0.83 | 0.42–0.45 |

The rule selects warmup 30 / threshold 0.13. Re-measured at `c6241144f`, it gives
latency 0.840, SSIM 0.976 / 0.941 and temporal 0.283.

PP2/CFG1 sweep (source `c6241144f`, PP2 coefficients):

| warmup / threshold | latency | SSIM mean / min | temporal |
| --- | --- | --- | --- |
| 30 / 0.10 | 0.931 | 0.973 / 0.899 | 0.292 |
| 30 / 0.115 | 0.910 | 0.973 / 0.924 | 0.297 |
| 30 / 0.13 | 0.884 | 0.962 / 0.872 | 0.356 |
| 30 / 0.16 | 0.853 | 0.928 / 0.703 | 0.470 |
| 35 / 0.13 | 0.932 | 0.974 / 0.903 | 0.294 |
| 35 / 0.16 | 0.908 | 0.954 / 0.636 | 0.368 |
| 40 / 0.20 | 0.923 | 0.971 / 0.829 | 0.300 |

No PP2 profile reaches latency <= 0.90 together with worst SSIM >= 0.90, so PP2
has no calibration-qualified profile.

## 3. Held-out evaluation of warmup 30 / threshold 0.13 (12 prompts x 3 seeds, `c6241144f`)

| Topology | latency | SSIM mean / min | temporal | motion / jitter ratio per video | skips per branch |
| --- | --- | --- | --- | --- | --- |
| PP1/CFG1 | 0.836 | 0.976 / 0.937 | 0.239 | 0.957–1.011 | 321 / 1800 |
| PP1/CFG2 | 0.848 | 0.976 / 0.937 | 0.239 | 0.957–1.011 | 321 / 1800 |
| PP2/CFG1 * | 0.892 | 0.974 / 0.938 | 0.251 | 0.942–1.009 | 289 (stage 0), 323–324 (stage 1) / 1800 |

\* PP2 did not qualify on calibration. This row uses the PP1 choice and is not a
selected profile.

Gates (>=0.95, >=0.90, <=0.10, <=0.90): PP1/CFG1 and PP1/CFG2 pass latency and both
SSIM gates and fail temporal error. PP1/CFG2 output is bit-identical to PP1/CFG1.

`audit.py` passes for every row. It covers every PP rank, CFG rank and branch in
all 36 requests, with full computation at step zero, real block-stack skips and
finite paired latents. Motion and jitter ratios (see
[metric definitions](../README.md#metric-definitions-and-limitations)) are
diagnostics, not gates. On the calibration prompts the PP1 profile ranges
0.926–1.045.

`campaign.py --phase validate` and `freeze.py` qualification refuse candidates
that fail any calibration gate, by design. These runs therefore used
`generate.py`, `compare.py` and `audit.py` directly. They are diagnostic
evidence, not a frozen acceptance.

### PP2 on B200 (same prompts, seeds and profile)

Diagnostic only, for the same reason as the PP2 row above. Each native/cached
pair ran on the same GPUs, so the ratios are self-consistent, but they are not
directly comparable with the RTX PRO 6000 table.

| Topology | Attention | GPUs | native median | latency | SSIM mean / min | temporal | motion / jitter ratio per video | skips per branch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PP2/CFG1 | `TRTLLM_ATTN` | 2 | 3.18 s | 0.872 | 0.973 / 0.882 | 0.242 | 0.955–1.001 | 288 (stage 0), 325–327 (stage 1) / 1800 |
| PP2/CFG1 | cuDNN | 2 | 2.83 s | 0.881 | 0.973 / 0.884 | 0.243 | 0.951–1.006 | 288 (stage 0), 322–325 (stage 1) / 1800 |
| PP2/CFG2 | `TRTLLM_ATTN` | 4 | 1.77 s | 0.902 | 0.973 / 0.882 | 0.242 | 0.955–1.001 | 288 (stage 0), 325–327 (stage 1) / 1800 |

- All three runs fail the worst-video SSIM gate (the same single video of 36 is below 0.90) and
  temporal error. PP2/CFG1 passes latency with either backend.
- PP2/CFG2 misses the latency gate by 0.002. Resampling its 36 requests gives a
  95% interval of 0.893–0.913, so this run does not settle that gate.
- PP2/CFG2 output is bit-identical to PP2/CFG1 with the same backend, so CFG
  parallelism does not cause the lower SSIM. `TRTLLM_ATTN` is not the cause either:
  cuDNN gives almost the same worst-video SSIM, on the same video. That video
  scores 0.972 on RTX PRO 6000. The remaining known
  differences from the RTX PRO 6000 run are the GPU, including its
  architecture-specific kernels, and the driver patch version.
- `audit.py` passes on the detailed runs, whose videos are identical to those of
  the timing runs. With detailed tracing the latency ratios are 0.980,
  1.038 and 1.031 in table order.

## 4. Sensitivity of the temporal-error metric (source `169ef799d`)

PP1/CFG1, held-out prompts 00–03 x 3 seeds (12 videos), measured against the
bit-identical native output. Rows marked * used a validation-only patch that
alters one step's transformer output while computing every step. The patch is
not part of this PR and can be shared on request.

| change | temporal | SSIM mean / min |
| --- | --- | --- |
| cache path, nothing skipped * | 0.000 (12/12 identical) | 1.000 / 1.000 |
| one skipped step at 20 / 30 / 38 / 45 / 48 * | 0.319 / 0.187 / 0.161 / 0.149 / 0.184 | 0.959–0.993 / >=0.869 |
| step 45 moved 30% / 10% / 3% toward the cached residual * | 0.143 / 0.142 / 0.142 | 0.993 / 0.989 |
| step 45, +1 BF16 ulp on half the elements * | 0.141 | 0.993 / 0.989 |
| step 48 of 50, +1 BF16 ulp on half the elements * | 0.106 | 0.996 / 0.993 |
| no cache, attention cuDNN -> SDPA | 0.519 | 0.895 / 0.766 |
| no cache, 47 instead of 50 steps | 0.751 | 0.847 / 0.669 |

Under BF16, every change to the computation tested here fails the temporal-error
gate, down to a single ulp two steps before the end. A change of attention
kernel fails it, and the SSIM gate, by a wider margin than any cache profile.
Residual extrapolation at the skipped steps improved temporal error by about 2%;
skipping only the negative CFG branch made it worse.

## Historical campaign (October 2026, B200)

All four topologies completed on `ef6379755f1f12a64a41336efa70b62e43b933f6`
(144 native/cache pairs) with the earlier profiles. All passed both SSIM gates
and failed temporal error (0.164 PP1, 0.250 PP2) and latency (1.027–1.102, with
detailed tracing). The post-run audit confirmed real block-stack skips on every
stage, CFG rank and branch, full computation at step zero of every request,
distinct branch states and finite paired latents. Full-compute smoke equivalence
passed for all four topologies at 256x256, 5 frames, 6 steps. The
[evidence archive](https://github.com/fusheng-ji/vllm-omni/tree/cbe2bf638c36619fa54bf7d492223e4252011f80/tools/wan_teacache_validation/results)
and [environment snapshot](https://github.com/fusheng-ji/vllm-omni/blob/cbe2bf638c36619fa54bf7d492223e4252011f80/tools/wan_teacache_validation/requirements.lock.txt)
remain at that immutable commit.

No serving throughput claim is made; that requires a concurrent-arrival run
reporting actual admission and batch behavior.
