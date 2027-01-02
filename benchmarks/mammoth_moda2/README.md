# MammothModa2 benchmarks

## AR prefix-cache benchmark

This benchmark compares three cache states for the MammothModa2 AR stage:

- **A**: automatic prefix caching disabled.
- **B1**: caching enabled, but reset after warmup and before every measured
  request. Every sample must be a verified cache miss.
- **B2**: caching enabled and warmed with the target request. Every measured
  sample must be a verified cache hit.

The harness records cache accounting, TTFT, end-to-end AR latency, generated
token throughput, and device-wide peak GPU memory. It uses the AR-only base
profile and enables prefix caching explicitly through a stage override for B1
and B2; it does not measure DiT execution. This benchmark-only override still
includes hidden-state D2H caching and is not a recommended AR-only serving
profile.

### Prerequisites

- One isolated NVIDIA GPU with enough memory for MammothModa2-Preview.
- The model available locally or from Hugging Face.
- `pynvml`, PyTorch, vLLM, and vLLM-Omni installed.
- No other process using the measured GPU because memory is sampled
  device-wide through NVML.

### Reproduce A/B1/B2

Run each scenario in a separate process. The commands below use the 5,627-token
synthetic stress prompt from the reported result:

```bash
python benchmarks/mammoth_moda2/benchmark_prefix_cache.py \
  --scenario a \
  --model /root/models/MammothModa2-Preview \
  --prompt-repeat 800 \
  --iterations 10 \
  --output /tmp/mammoth_prefix_a.json

python benchmarks/mammoth_moda2/benchmark_prefix_cache.py \
  --scenario b1 \
  --model /root/models/MammothModa2-Preview \
  --prompt-repeat 800 \
  --iterations 10 \
  --output /tmp/mammoth_prefix_b1.json

python benchmarks/mammoth_moda2/benchmark_prefix_cache.py \
  --scenario b2 \
  --model /root/models/MammothModa2-Preview \
  --prompt-repeat 800 \
  --iterations 10 \
  --output /tmp/mammoth_prefix_b2.json
```

The harness fails rather than reporting a mislabeled scenario when cache
accounting does not satisfy these contracts:

- A: `cached_tokens == 0` and `cache_creation_tokens == 0`.
- B1: `cached_tokens == 0` and `cache_creation_tokens > 0`.
- B2: cached and newly created tokens match the prompt length and configured
  block size. In particular, an exact block boundary legitimately recomputes
  the final block needed to produce logits (for example, a 32-token prompt with
  block size 16 reports 16 cached and 16 cache-creation tokens).

For B1, the model and kernels are warmed first. The scheduler is then paused,
its prefix cache is cleared, and it is resumed before each timed request. Cache
reset time is excluded from request latency.

### Diagnostic profiler

Profiler traces are diagnostic artifacts and must not be used as authoritative
latency measurements. Collect one request after warmup:

```bash
python benchmarks/mammoth_moda2/benchmark_prefix_cache.py \
  --scenario a \
  --model /root/models/MammothModa2-Preview \
  --prompt-repeat 80 \
  --iterations 1 \
  --profile-dir /tmp/mammoth_profile_a \
  --output /tmp/mammoth_profile_a.json

python benchmarks/mammoth_moda2/benchmark_prefix_cache.py \
  --scenario b2 \
  --model /root/models/MammothModa2-Preview \
  --prompt-repeat 80 \
  --iterations 1 \
  --profile-dir /tmp/mammoth_profile_b2 \
  --output /tmp/mammoth_profile_b2.json
```

Analyze the exported rank-0 traces:

```bash
python .claude/skills/diffusion-perf-opt/scripts/trace_analyzer.py \
  /tmp/mammoth_profile_a/**/trace_rank0.json \
  --min-gap-ms 1 \
  --topn 20

python .claude/skills/diffusion-perf-opt/scripts/trace_analyzer.py \
  /tmp/mammoth_profile_b2/**/trace_rank0.json \
  --min-gap-ms 1 \
  --topn 20
```

### Reported environment

- GPU: NVIDIA A800-SXM4-80GB
- vLLM: 0.28.0
- PyTorch: 2.13.0+cu129
- Precision: BF16
- Execution: eager
- Image grid: 256 x 256
- Prompt tokens: 5,627
- Generated tokens: 273
- Warmup: one request
- Measurements: 10 requests per scenario

### Result summary

For B1, all 10 requests reported zero cached tokens and 5,616 cache-creation
tokens. For B2, all 10 requests reported 5,616 cached tokens and zero
cache-creation tokens.

- A mean TTFT: 383.02 ms; mean AR latency: 5,986.45 ms.
- B1 mean TTFT: 392.92 ms; mean AR latency: 5,997.09 ms.
- B2 mean TTFT: 60.72 ms; mean AR latency: 5,634.94 ms.
- B2 versus B1: TTFT decreased by 84.5%, AR latency decreased by 6.0%,
  and throughput increased by 6.4%.
- Peak device memory was 40,408.8 MiB for A and 40,410.8 MiB for B1/B2.

The shorter 587-token profiler workload reduced scheduled prefill from 587
tokens to 11. Prefill CUDA time decreased from 42.11 ms to 31.09 ms, while
total GEMM and GPU busy time remained nearly unchanged because autoregressive
decode was unaffected. D2H transfer volume increased by about 1.94 MiB and
transfer time increased by about 1.4 ms.

### Historical full-pipeline and memory measurements

The AR-only results above are not image-generation E2E measurements.
See the [original per-request AR records](https://github.com/lsyyysky/vllm-omni/blob/b93836cae9db592cc12d5dc4a85e70e8b1e50baa/benchmarks/mammoth_moda2/prefix_cache_results.ndjson).

A separate historical AR-to-DiT experiment (vLLM 0.28.0, vLLM-Omni
`aacf2761`) used the same 5,627-token stress prompt, 256 x 256 image size,
seed 42, guidance 9.0 and 50 denoising steps. The following are means
over 10 unprofiled requests per scenario:

| Scenario | E2E (ms) | AR (ms) | DiT (ms) |
| --- | ---: | ---: | ---: |
| A, cache disabled | 20,948.66 | 5,965.55 | 14,859.15 |
| B2, warmed cache | 20,804.66 | 5,754.00 | 14,934.20 |

The full-pipeline mean decreased by 0.69% (144 ms) in this experiment.
This does not imply the approximately 6% AR-only reduction carries over
to full image generation. Historical raw results:
[A](https://github.com/lsyyysky/vllm-omni/releases/download/pr-7119-validation-artifacts/mammoth_full_a.json),
[B2](https://github.com/lsyyysky/vllm-omni/releases/download/pr-7119-validation-artifacts/mammoth_full_b2.json).
The separate [CPU memory measurement](https://github.com/lsyyysky/vllm-omni/releases/download/pr-7119-validation-artifacts/mammoth_prefix_memory_b2.json)
recorded 1,062,813,696 bytes (1,013.58 MiB) of pinned hidden-state storage;
the approximately 2 MiB peak-device difference above is not the CPU cache
capacity. See the [original follow-up](https://github.com/vllm-project/vllm-omni/pull/7119#issuecomment-5654775603).
These are historical measurements, not a rerun on the current revision.

### Image-quality comparison

`benchmark_image_quality.py` compares cache-disabled A with warm-hit B2 for
three prompts and three seeds. The benchmark passes a request-local
`OmniDiffusionSamplingParams.seed` to the DiT stage, which uses it to seed
latent generation when no generator is supplied. No external seed branch
is needed to run the current script. The historical figures below were
measured with the independent `fix/mammothmoda2-dit-seed` branch; see the
[original nine-pair metric results](https://github.com/lsyyysky/vllm-omni/releases/download/pr-7119-validation-artifacts/mammoth_quality_recheck.json).
Metric calculation also requires `numpy`, `scikit-image`, and
`transformers`. Use a fresh output directory, run each generation scenario
in a separate process, then compute pixel and CLIP metrics:

```bash
python benchmarks/mammoth_moda2/benchmark_image_quality.py generate \
  --scenario a --model /root/models/MammothModa2-Preview \
  --output-dir /tmp/mammoth_quality

python benchmarks/mammoth_moda2/benchmark_image_quality.py generate \
  --scenario b2 --model /root/models/MammothModa2-Preview \
  --output-dir /tmp/mammoth_quality

python benchmarks/mammoth_moda2/benchmark_image_quality.py compare \
  --output-dir /tmp/mammoth_quality \
  --output /tmp/mammoth_quality_metrics.json
```

Across the nine matched pairs, mean image-image CLIP cosine similarity was
0.9800 ± 0.0152, SSIM was 0.9121 ± 0.0960, and PSNR was
28.28 ± 7.08 dB. Mean text-image CLIP cosine was 0.2214 for A and 0.2242
for B2 (B2 minus A: +0.0028).

## Startup benchmark

Measures `Omni()` initialization and first/subsequent image requests for
MammothModa2-Preview. This is a measurement baseline for
[#7075](https://github.com/vllm-project/vllm-omni/issues/7075); it changes no runtime code.

### Run

From the repository root, with the model downloaded and vLLM-Omni installed:

```bash
set -o pipefail
python benchmarks/mammoth_moda2/bench_startup.py \
    --model /path/MammothModa2-Preview \
    --deploy-config vllm_omni/deploy/mammoth_moda2.yaml \
    --height 512 --width 512 --seed 42 \
    --extra-body '{"text_guidance_scale": 4.0, "cfg_range": [0.0, 1.0], "num_inference_steps": 8}' \
    --repeat 1 --label baseline --output-json baseline.json --save-image baseline.png \
    2>&1 | tee baseline.log
python benchmarks/mammoth_moda2/parse_startup_log.py baseline.log --require-complete --markdown
```

Use `OMP_NUM_THREADS=16` to set CPU threads and `--parallel-stage-init` to
initialize stages concurrently. For first/subsequent requests, use
`--height 1024 --width 1024 --repeat 3` and 50 inference steps. Memory polling
is opt-in (`--sample-memory`); collect it in separate runs to avoid perturbing
the timing comparison. `--save-image` saves only the first request's image.
Compare that image across runs; a fixed seed alone does not guarantee equality
across execution modes or software versions.

### Measurement boundaries

| Metric | Boundary / limitation |
| --- | --- |
| Imports | Before torch import → benchmark imports complete; excludes interpreter startup |
| Time to ready | `Omni()` call → return; excludes client imports and requests |
| Time to first image | Benchmark clock start → first `generate()` return, including request setup |
| First / subsequent request | Each `generate()` call → return; same prompt and settings |
| Stage spawn / device init | Log timestamps: launch → `world_size=` → `Starting to load model`; 1 s resolution |
| Weight load | Engine-reported `Loading weights took`; read/cast/copy are merged |
| Model setup estimate | Reported model-load time minus weight-load time; not independently instrumented |
| Profile + KV + warmup | One merged interval after loading; compilation/capture may be nested within it |
| Compile / graph capture | Explicit engine log durations when present; N/A for eager execution |
| Memory | Optional 1 s samples: sum of process-tree RSS and maximum device memory used across GPUs reported by `nvidia-smi`; includes other GPU users and can miss transient peaks |

Stage timelines overlap with parallel initialization; do not sum them to
calculate time to ready. Missing log fields stay unmeasured. The parser marks
logs without `BENCH_JSON` as incomplete; `--require-complete` makes this an error.

### Reference results

A800-SXM4-80GB; Ubuntu 22.04; 16-CPU cgroup quota on a 128-core host;
vLLM 0.28.0+cu129, torch 2.13.0+cu129, vLLM-Omni `34aa1d2a`.
Checkpoint: 34.5 GiB, 8 shards, mostly fp32, on local NVMe.
Committed eager deploy config, GPU memory fractions 0.5 / 0.3.

The 2026-09-10 rerun used the corrected benchmark: one warm-up process,
then three rounds of four configurations with order rotated between rounds.
The checkpoint page cache was warmed before the matrix; no cache eviction
was requested during it. Each fresh process sent one 512×512, 8-step request
(guidance 4.0, seed 42). Memory polling was disabled. All 12 measured runs
are retained in [the results](reference_results.json).
Values below are `Omni()` seconds, mean ± sample standard deviation, n=3;
client imports took approximately another 10 s.

| CPU threads | Serial init | Parallel init |
| --- | --- | --- |
| Default (64) | 60.1 ± 0.2 | 41.1 ± 1.0 |
| 16 | 56.5 ± 0.9 | 36.7 ± 0.2 |

On this configuration, parallel initialization reduced time to ready by about
32%; combining it with 16 threads reduced it by about 39%. This supports
trying these settings on similar deployments, not changing defaults for all
models or hardware. Fixed 512×512 samples matched across all 12 measured runs;
this is a smoke check, not a broad quality evaluation.

For context, in the earlier serial baseline AR / DiT spent approximately 11 / 11 s in
spawn and imports, 6 / 6 s in device setup, 6 / 4 s loading weights, and
5 / 2 s in profile + KV + warmup. About 6 s followed the last stage becoming
ready. These coarse log intervals locate work; they are not independent
operator timings.

Separate observations from the earlier experiment (not rerun in this matrix):

- Requested page-cache eviction: 80.8 s; FlashInfer JIT cache removed:
  129.1 s (means, n=3 each). These are separate cache conditions, not guaranteed
  cold-machine startup or isolated disk/JIT costs.
- Three 1024×1024, 50-step eager requests in one process took
  95.2 / 94.9 / 94.6 s. No large first-request penalty was observed in that run.
- With AR `enforce_eager: false` and serial init, time to ready was
  62.5 ± 0.1 s (warm caches, n=3); logged graph capture was 4 s / 0.20 GiB.
  The model reported torch.compile unsupported. KV capacity fell from about
  15.7 to 2.0 GiB, and one parallel-init trial failed. The reported non-KV
  profiling difference is not a measurement of graph allocation. Graph-mode
  samples differed from eager. This needs separate memory and quality analysis
  before recommending the configuration.

### Loading diagnostic and storage scenarios

```bash
OMP_NUM_THREADS=16 python benchmarks/mammoth_moda2/raw_load_bench.py \
    --model /path/MammothModa2-Preview --shards 6,7,8 --mode cpu_cast
# Compare --mode gpu_cast in a fresh process with the same cache conditions.

MODEL_LOCAL=/local/MammothModa2-Preview OUT_DIR=./startup-bench \
    bash benchmarks/mammoth_moda2/bench_storage_scenarios.sh
# Optional MODEL_NFS=/nfs/MammothModa2-Preview; SCENARIOS="local-cold local-warm".
```

The diagnostic clones each mmap-backed tensor into owned CPU memory before
casting. `materialize_s` includes page faults, CPU allocation and copying;
`cast_s` measures dtype conversion; `h2d_s` includes GPU allocation and copy.
CUDA context/operation warmup is outside the timer. Total also includes file
opening and bookkeeping. This extra CPU copy differs from the engine loader,
so these numbers do not decompose its loading time or measure disk bandwidth.
The revised diagnostic was run three times each for CPU cast with 64 / 16
threads and GPU cast with 16 threads; per-run values are in the results file.
Both CPU materialization and conversion were faster with 16 threads here; this
does not isolate how much of the engine-level improvement comes from either.

Storage scenarios explicitly read shards before warm runs and request
`posix_fadvise(DONTNEED)` before cold runs. Eviction is not guaranteed, and
server-side NFS caches are uncontrolled. The script stops on failure and
summarizes only logs from the current invocation.
