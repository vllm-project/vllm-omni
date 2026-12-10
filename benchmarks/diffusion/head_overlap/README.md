# Kernel-aware head overlap for dense diffusion attention

This benchmark compares native Ulysses with head partitioning on one connected
GPU node. Enable `ulysses_a2a_backend="copy_engine"` and `VLLM_OMNI_PACKED_QKV=1`
for every arm. Shared transport and staging optimizations must be included in
the unsplit baseline when attributing incremental gains to a partition.

Enable the selector with `--ulysses-overlap-chunks auto`. At model load,
synthetic attention, peer transfers and local staging fit a kernel/transport
cost profile. Held-out complete-plan checks can disable an untrusted profile.
The finalized profile is shared across ranks. Supported calibration currently
requires homogeneous SM90 GPUs, BF16 FA3, head dimension 128 and pure USP2/USP4.

Serving selection is a CPU metadata function over at most eight native,
uniform and uneven candidates. It uses actual query and KV lengths, kernel
waves, transfer costs and per-group overhead. There are no real-layer trials,
timing events, rank-MAX winner decisions or background probes in serving.
Unsupported shapes and untrusted profiles stay unsplit. Model validation
residuals do not constitute confidence intervals on predicted savings.

Each component caches at most 16 exact resource layouts. Preparation happens
before capture; changing prompt geometry can require a new layout. Qwen decode
graphs retain their existing lifecycle. CE does not gain generic denoise-graph
support. Fixed-plan graph tests alone do not establish full-model graph support.

KV-only prefixes use their actual length, up to 8192 rows. Replicated nonempty
query prefixes and piecewise attention stay unsplit. Supported packed layouts
retain their cumulative lengths and one KV reduction per head; unsupported
masks, document layouts and cache dependencies stay on the native path.
Numerical coverage includes `tests/diffusion/distributed/test_ulysses_packed_head_overlap.py`;
full-model output and performance checks are required for each workload.

## Run

From the repository root, use two or four connected GPUs, BF16 FA3 on SM90 and a supplied checkpoint.
The benchmark starts independent native and auto engines through the public configuration. It records the
first full request, repeated warm requests and decoded output hashes for seeds 42, 43 and 44.

```bash
bench=benchmarks/diffusion/head_overlap
export VLLM_OMNI_PACKED_QKV=1
python -m benchmarks.diffusion.head_overlap.benchmark --model "$MODEL" \\
  --config "$bench/qwen_image_21.json" --case qwen21-turbo-1536x1536-steps8-ref2 \\
  --rounds 24 --out "$OUT"
```

Use `wan_t2v.json` for 832×480 at 33 or 65 frames and `wan_i2v.json` for 81-frame image-to-video.
Run the selection and two-GPU transport tests with pytest.

```bash
pytest tests/diffusion/attention/test_ulysses_head_policy.py tests/diffusion/distributed/test_ulysses_ce_overlap.py
```

## Historical measurements

The original four-L20X SP4/VAE4 experiment used FP8 DiTs and BF16 FA3. Relative to packed-QKV native CE,
the measured steady-state latency reductions were 3.01% for Qwen 1536² with two references, 3.84% for
2048² with one, and 3.25% / 2.28% for Wan T2V at 33 / 65 frames. Wan I2V at 81 frames regressed 12.69%
over 18 rounds including a 24 s outlier and improved 2.33% on an independent 36-round repeat.
Qwen 1024² with two references fell back to native and measured 0.43% slower over 24 rounds.
These results predate the current transport and startup-calibrated selector; they are not evidence for this implementation. The original report includes all
shapes, first-request timings, paired intervals and individual observations.
[Historical experiment and request data](https://github.com/Bounty-hunter/vllm-omni/blob/34e7f98434bf70d3f5b12d7ab4579d98fa798fab/benchmarks/diffusion/head_overlap/QUERY-TAIL-RESULTS.md)
