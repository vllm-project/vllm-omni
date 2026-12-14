# Vidu-S3 Pro GEMM sweep

This single NVIDIA GPU benchmark uses synthetic quantized operands. No checkpoint, distributed launch,
or HF access is needed. Use the same Python, CUDA PyTorch and Triton releases on each GPU if possible.
The repository runner also requires the local vLLM-Omni installation. Run from the repository root.

```bash
python -m benchmarks.kernels.benchmark_vidu_s3_gemm --dry-run > shapes.json
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.kernels.benchmark_vidu_s3_gemm --shapes smoke --output smoke.json
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.kernels.benchmark_vidu_s3_gemm --output results/A800.json
python -m benchmarks.kernels.analyze_vidu_s3_gemm --results results/*.json --max-regret 0.03 --output analysis.json
```

Use a new output name for each run. Put only matching full reports in the results directory.
For a first-launch comparison, use a separate empty TRITON_CACHE_DIR per run and record power, clocks,
driver and concurrent workloads. Timing results include first launch overhead separately. A warm compiler
cache changes this value. The script writes the report after every shape and rejects overwriting a run.
Smoke selects one representative case per kernel. Keep smoke reports separate.

## Workload

The defaults use the TP4 per-rank shapes from
[Avatar Pro](https://huggingface.co/GensPI/Vidu-S3/blob/main/avatar-pro/backbone/quantized/config.json),
[Editing Pro](https://modelscope.cn/models/GensPI/Vidu-S3/resolve/master/editing-pro/backbone/quantized/config.json),
[Avatar Refiner](https://modelscope.cn/models/GensPI/Vidu-S3/resolve/master/refiner/avatar/quantized/config.json)
and [Editing Refiner](https://huggingface.co/GensPI/Vidu-S3/blob/main/refiner/editing/quantized/config.json).
Check moe_backbone.py, dense_refiner.py, layers.py and pipeline_vidu_s3.py when updating this matrix.
M is the number of local rows, N the output width and K the physical reduction dimension.
MoE uses total routed rows, 256 experts and top-8 dispatch. Repeated operations share a single case.

- `--grids 768 1024 1032 1152` selects LR tokens per latent frame. For a 768 by 1376 output,
  the LR grid has 24 by 43 tokens. Avatar backbone M is 1032 or 3096. Refiner M is 4128.
- `--task avatar` or `--task editing` narrows the workload. Editing covers local target/source,
  one and two equal-size references and one/two-frame refiner windows.
- `--routes uniform random skew` controls synthetic top-8 expert assignment. Skew boosts 16 experts.
- `--kernel dense|grouped|expert|refiner|projection` selects packed dense W4A8, packed grouped W4A8,
  expanded INT8 experts, groupwise INT8 or cuBLAS INT8 plus scaling. The default includes all five.
- `--tp 1` is an exploratory unsharded microbenchmark. Pro serving requires TP4.
- `--warmup-ms 10 --rep-ms 40 --seed 42` controls Triton's per-candidate timing budgets and synthetic data.

The sweep calls raw kernels with production grid order, pruning and candidate lists. It also times the
fixed INT8 fallback, tests Triton alternatives on Hopper and tries grouped tiles on the normally fixed
resident expert path. Small refiner rows retain their fixed tile. No SM90 extension or FP8 path is measured.
The dense reference uses the original tile dimensions with the new grouped launch order.
Projection has one cuBLAS choice. The benchmark checks BF16 bits against the reference on identical
inputs. This tests tile invariance, including repeatability for cuBLAS. It does not establish model quality.

## Interpretation

- Each candidate records median and P95 microseconds, effective TOPS (2MNK), registers, spills,
  shared bytes and synchronized first launch time, including possible compilation. For cuBLAS the
  resource fields describe only the scaling kernel. Reference launch time is recorded separately.
- Inputs are already quantized and grouped. Dispatch, quantization, communication, checkpoint loading,
  serving warm-up and full-video latency are outside the measurement. The fixed tile reference is a
  kernel control, not an end-to-end main-branch benchmark.
- The analyzer reports each GPU model and a pooled result. It requires matching code hashes, shapes,
  timing windows, seeds and TP. Every case has equal weight. Inspect environment metadata before pooling.
- `oracle_tiles` is an exact minimum-size set given a perfect choice per case. Regret is the fastest
  retained median divided by the fastest valid median minus one. A 0.03 limit means 3% per case.
  `fixed_worst_regret` shows the worst loss for each tile runnable across the whole group.
- `bucket_tiles` additionally requires one common choice per device run, power-of-two M bucket, N, K,
  group size and routing block. This simulates bucketing even for the current exact-M refiner.
  `bucket_conflicts` lists buckets where no single choice meets the threshold. Re-test any reduced
  set with the actual tuner before changing production defaults.
- Resource failures count as unavailable for the affected case. A bit mismatch disqualifies that tile
  across the kernel's analyzed scope. Incomplete files and unexpected failures produce nonzero exits.
