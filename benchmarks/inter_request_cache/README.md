# Inter-Request DiT Cache Benchmark

Cross-request cache reuse for diffusion models. On a cache hit, generation can
skip the full denoise loop (exact match) or resume from an intermediate step
(semantic match via CLIP similarity).

See `vllm_omni/diffusion/cache/inter_request/` for the implementation.
For current usage of `--enable-inter-request-cache`, see the
[cache guide](../../docs/user_guide/diffusion/cache_acceleration/inter_request.md#quick-start).
The tables below retain the backend names used in each run.

## Exact replay on Ascend, December 14, 2026

The tested runtime is Git tree `19804380e99b2fa38929b7d854c6643a4c64140d`
under `vllm_omni/`. The run used base commit `ee568e71` with a local patch
whose SHA-256 is `c663243481936be48da1ba70cc12e281db7fa39f358b981bb30772f59e701093`.
Compare a checkout with `git rev-parse HEAD:vllm_omni`.

Each phase used the same four requests, sent serially over loopback HTTP.
The table reports total client time from the first POST through the last
complete response, including server encoding and transfer. It excludes
service startup and client-side decoding. The first pass populated the cache.
All four requests hit on replay. The decoded RGB pixels or frames matched
the cache-disabled outputs for each prompt in both phases.

| Model | Cache off | First pass | Exact replay | Cache off / replay |
| --- | ---: | ---: | ---: | ---: |
| Qwen-Image, TP2 | 10.474 s | 11.168 s | 0.255 s | 41.09× |
| Wan2.2-T2V-A14B, TP8 | 608.685 s | 605.110 s | 5.454 s | 111.60× |

- Qwen-Image used 512×512, 12 steps and seed 142 via `vllm serve --omni`.
  Each service first received the untimed prompt “A yellow ceramic vase
  on a windowsill.” Each rank ran 12 DiT forwards per request on the baseline
  and first pass and zero on replay. The first pass took 6.6% longer than the baseline.
- Wan used offsets 0, 50, 100 and 150 from the
  [four-request workload](t2v_wan22_4/summary.json), 832×480, 81 frames,
  24 fps, 40 steps, seed 42, guidance scale 4 and UniPC. The first request
  after startup was included. Each rank ran 34 and 46 forwards through the
  two experts per request on the baseline and first pass, then zero on replay.

The Qwen-Image client sent these prompts in order. Per-request times exclude
the brief intervals between requests included in the phase totals.

| Prompt | Cache off (s) | First pass (s) | Exact replay (s) |
| --- | ---: | ---: | ---: |
| A blue teacup on a wooden table. | 2.557385 | 2.859079 | 0.058539 |
| A red sailboat on a quiet lake. | 2.573435 | 2.802988 | 0.067693 |
| An old bicycle beside a stone wall. | 2.706864 | 2.816622 | 0.065274 |
| A lighthouse on a cliff at sunrise. | 2.635087 | 2.688642 | 0.062551 |

These ratios describe one run per model on a shared host with four exact
hits out of four. Mixed traffic and semantic reuse can behave differently.

## T2I — Qwen-Image historical run

The archive contains 7,975 prompts at 1024×1024, 44 steps and seed 42.
It does not record a code revision or separate exact and semantic timings.
These results cannot establish exact replay performance for the current code.

| stage | wallclock (s) | throughput (req/s) | mean latency (s) | p50 (s) | CLIP score |
| ------- | --------------- | -------------------- | ------------------- | --------- | ------------ |
| baseline (cache_dit) | 69600.24 | 0.1146 | 8.73 | 8.35 | 27.90 |
| warmup (build cache) | 66525.06 | 0.1199 | 8.34 | 8.40 | 26.35 |
| cache hit (reuse) | 26347.26 | 0.3027 | 3.30 | 0.77 | 26.22 |

Overall hit rate was 44.7% across exact and semantic matches. The reuse pass
measured 2.64× end-to-end throughput, 0.77 s median latency, and a mean CLIP
score of 26.22. The baseline mean CLIP score was 27.90.

Raw metrics in `t2i_qwen_image_7975/summary.json`.

## T2V — Wan2.2 historical run

The workload used 200 prompts from a T2V-CompBench similarity cluster,
832×480, 81 frames, 40 steps and seed 42. The archived run script executed the
warmup and replay stages and reused a previously saved baseline.

| Stage | Client elapsed (s) | Requests/s | Sum of reported generation times (s) | Mean generation time (s) | Mean ViCLIP |
| ------- | -------------------: | -----------: | -------------------------------------: | -------------------------: | ------------: |
| Baseline (cache_dit) | unavailable | unavailable | 24946.00 | 124.7300 | 0.2437 |
| Warmup (inter_request+cache_dit) | 24277.27 | 0.0082 | 24141.47 | 120.7074 | 0.2328 |
| Replay (inter_request+cache_dit) | 335.13 | 0.5968 | 197.57 | 0.9878 | 0.2328 |

The client calculated throughput from 200 completed requests divided by the
elapsed time for the stage. The baseline recorded zero for elapsed time, so
its throughput and the end-to-end speedup are unavailable. Each response's
generation timer stopped before MP4 encoding. Client elapsed time also covers
encoding, HTTP transfer and client processing. The archive does not break
down the difference among those costs. The latency sums use the recorded
per-request samples, which were rounded to two decimal places.

These historical stages predate the current cache implementation. The
[summary](t2v_wan22_200/summary.json) includes the original workload and
summary fingerprints so the timings can be traced to the archived run.

## T2V — Earlier four-request Wan2.2 HTTP replay

Revision `37d095d6` was measured on four prompts at zero-based positions 0, 50, 100, and 150 in the
archived 200-prompt workload. It used eight Ascend NPU devices (TP=8),
832×480, 81 frames, 40 denoising steps, 24 fps, seed 42, and guidance scale 4.
Each stage sent the four requests serially.

| Stage | Client elapsed (s) | Requests/s |
| --- | ---: | ---: |
| Baseline (no cache) | 604.130 | 0.006621 |
| First pass (inter_request) | 605.496 | 0.006606 |
| Exact replay (inter_request) | 5.801 | 0.6895 |

Elapsed time starts before the first HTTP request and ends after the client reads
the last response body. Service startup and subsequent frame decoding are
excluded. The [per-request results](t2v_wan22_4/summary.json) record both client
and server times. Other workloads ran on the same host.

For every request, the decoded RGB frames matched across all three stages.
On each rank the two Wan transformers ran 34 and 46 times per request during
the baseline and first pass, then zero times during exact replay. This sample
measures a 100% exact-hit workload. For these four requests, the baseline
client time divided by the exact replay time was 104.14×. Mixed traffic and
semantic hits have different execution paths.

## Semantic search parity on CPU

Run the deterministic boundary cases and the independent per-entry reference
loop from the repository root.

```bash
python -m pytest -q tests/diffusion/cache/test_inter_request_semantic_parity.py
```

For a separate comparison on real CLIP embeddings, provide a local Safetensors
file with floating-point matrices from the same CLIP checkpoint. Use `text`
for 7,000 cached prompts, `queries` for held-out text queries and optionally
`image` for one image per cached prompt in the same order. All matrices
must have the same embedding width. For example, use the first 7,000 rows of
the 7,975-prompt workload for the cache and the next 32 for queries.

```bash
python -m tests.diffusion.cache.test_inter_request_semantic_parity clip.safetensors --entries 7000
```

The check normalizes rows in FP32, uses a zero threshold to compare positive
matches, and fails if the selected row, match type or returned tensor differs,
or if the absolute score error reaches `1e-5`. It prints the maximum error.
Record the checkpoint, prompt selection, file checksum and tested revision
with each result. This checks retrieval correctness only. It does not measure
generation latency or reproduce historical speedups.
