# Wan TeaCache evidence summary

**Experimental draft; production acceptance has not passed.** No default Wan
TeaCache profile is enabled. The best profile found so far passes the latency
and both SSIM gates on held-out prompts. It fails the temporal-error gate, and
so does every other change to the BF16 computation tested here (see section 4).

Generated videos, frames, traces, fitted profiles and machine snapshots are kept
outside the source tree and can be shared on request. See the
[reproduction entry point](../README.md), [pinned model](../model.json) and
[calibration/held-out prompts](../prompts.json).

## Setup (2026-11-30 to 2026-12-01)

- Source `169ef799d099f17ae40c3a796e61d3ab7482edf8` (runtime code unchanged since;
  later commits only change documentation and add non-gating diagnostics to `compare.py`).
- 2x NVIDIA RTX PRO 6000 Blackwell, driver 580.105.08, vLLM 0.33.0,
  Torch 2.14.0+cu130, Python 3.12. Default attention backend: cuDNN.
- Wan2.1-T2V-1.3B at the pinned revision, BF16, 512x512, 17 frames, 50 steps,
  guidance 5.0, through the production hook with an explicit `wan_profile`.
- `generate.py --paired --trace-detail minimal`; latency is the median of the
  per-request cached/native ratios.
- PP2/CFG2 needs four GPUs and was not run in this round.

## 1. Trace overhead in earlier latency numbers

In cache mode, detailed tracing appends one JSON row per step and branch, which
native runs do not do. Same source, profile and prompts, held-out split:

| Topology | detailed trace | minimal trace |
|---|---|---|
| PP1/CFG1 | 0.973 | 0.951 |
| PP1/CFG2 | 0.979 | 0.953 |
| PP2/CFG1 | 0.989 | 0.943 |

A run that never skips (threshold 0.025) measures 1.007 and gives bit-identical
output, so the hook itself costs under 1%. The 1.027–1.10 ratios of the October
campaign included this tracing overhead.

## 2. Calibration sweep (PP1/CFG1, 24 prompts x 2 seeds)

| warmup / threshold | latency | SSIM mean / min | temporal |
|---|---|---|---|
| 30 / 0.10 | 0.855 | 0.976 / 0.947 | 0.282 |
| **30 / 0.13** | **0.837** | **0.975 / 0.946** | **0.288** |
| 30 / 0.16 | 0.800 | 0.966 / 0.906 | 0.335 |
| 30 / 0.20 | 0.764 | 0.957 / 0.914 | 0.379 |
| 40 / 0.20 | 0.892 | 0.977 / 0.944 | 0.286 |
| 20 / 0.10, 0.13, 0.16 | 0.71–0.76 | 0.93–0.94 / 0.83 | 0.42–0.45 |

Selection rule, fixed before any held-out run: the lowest latency among profiles
that pass latency and keep the worst video SSIM at or above 0.94. That selects
warmup 30 / threshold 0.13. PP2 uses the same threshold and warmup per stage with
its own fitted coefficients; it had no calibration sweep of its own.

## 3. Held-out evaluation of warmup 30 / threshold 0.13 (12 prompts x 3 seeds)

| Topology | latency | SSIM mean / min | temporal | motion / jitter ratio per video |
|---|---|---|---|---|
| PP1/CFG1 | 0.837 | 0.976 / 0.937 | 0.240 | 0.961–0.999 |
| PP1/CFG2 | 0.848 | 0.976 / 0.937 | 0.240 | 0.961–0.999 |
| PP2/CFG1 | 0.894 | 0.974 / 0.921 | 0.247 | 0.963–1.005 |

Gates (>=0.95, >=0.90, <=0.10, <=0.90): each topology passes latency and both
SSIM gates and fails temporal error. PP1/CFG2 output is bit-identical to PP1/CFG1.
Motion and jitter ratios (see [metric definitions](../README.md#metric-definitions-and-limitations))
are diagnostics, not gates; values within 4% of 1.0 indicate no added flicker.

This profile was not taken through `freeze.py`: no detailed-trace audit run and
no frozen receipt exist for it yet. Treat it as a candidate, not a qualified profile.

## 4. Sensitivity of the temporal-error metric

PP1/CFG1, held-out prompts 00–03 x 3 seeds (12 videos), measured against the
bit-identical native output. Rows marked * used a validation-only patch that
alters one step's transformer output while computing every step; the patch is
not part of this PR and can be shared on request.

| change | temporal | SSIM mean / min |
|---|---|---|
| cache path, nothing skipped * | 0.000 (12/12 identical) | 1.000 / 1.000 |
| one skipped step at 20 / 30 / 38 / 45 / 48 * | 0.319 / 0.187 / 0.161 / 0.149 / 0.184 | 0.959–0.993 / >=0.869 |
| step 45 moved 30% / 10% / 3% toward the cached residual * | 0.143 / 0.142 / 0.142 | 0.993 / 0.989 |
| step 45, +1 BF16 ulp on half the elements * | 0.141 | 0.993 / 0.989 |
| step 48 of 50, +1 BF16 ulp on half the elements * | 0.106 | 0.996 / 0.993 |
| no cache, attention cuDNN -> SDPA | 0.519 | 0.895 / 0.766 |
| no cache, 47 instead of 50 steps | 0.751 | 0.847 / 0.669 |

Under BF16, the temporal-error gate is not met by any change to the computation
tested here, down to a single ulp two steps before the end. A change of attention
kernel fails it, and the SSIM gate, by a wider margin than any cache profile.
Residual extrapolation at the skipped steps improved temporal error by about 2%,
and skipping only the negative CFG branch made it worse.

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
