# Inter-Request DiT Cache Benchmark

Cross-request cache reuse for diffusion models. On a cache hit, generation can
skip the full denoise loop (exact match) or resume from an intermediate step
(semantic match via CLIP similarity).

See `vllm_omni/diffusion/cache/inter_request/` for the implementation.

## T2I — Qwen-Image

7975 prompts, 1024x1024, 44 steps, seed=42. GeneVal spatial-relation prompts.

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

## T2V — Four-request Wan2.2 HTTP replay

A fresh run used four prompts at zero-based positions 0, 50, 100, and 150 in the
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
measures a 100% exact-hit workload. Mixed traffic and semantic hits have
different execution paths.
