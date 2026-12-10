# Attention and communication benchmark

`scenario_core.py` measures real BF16 FA3 attention, local staging and CE peer
exchange with synthetic tensors. No model weights or HTTP server are required.
It compares the following partitions in the same prepared executor:

- `base_common`: one rank-local head group, with the common optimizations.
- `uniform2` / `uniform4`: equal groups when divisible; otherwise explicitly
  marked near-uniform groups. These controls use explicit width tuples, rather
  than changing the public fixed-chunk serving admission.
- `auto`: the actual serving selector and startup-calibrated cost model.

The baseline includes common flag, staging, output and transport optimizations.
It is not unmodified upstream main. If Auto selects one group, it aliases the
baseline plan and samples, so its reported incremental gain is exactly zero.
Other identical partitions also share one measurement.

## Requirements and commands

Use an installed project environment on one NVLink-connected SM90 node, with
two or four GPUs, BF16, head dimension 128, and the supported FA3 interfaces
(`fa3-fwd` dense interface plus the FA3 varlen dispatcher). All ranks must have
matching GPU and backend geometry. Calibration is performed once per process
group before measuring cases; an untrusted profile remains unsplit.

List the synthetic layouts without importing torch:

```bash
python -m benchmarks.diffusion.head_overlap.scenario_core --list-cases
```

Run each world size with a new output directory, from the repository root:

```bash
torchrun --standalone --nproc-per-node=2 \
  -m benchmarks.diffusion.head_overlap.scenario_core \
  --warmup 5 --samples 10 --rounds 2 --out results/head-overlap-usp2

torchrun --standalone --nproc-per-node=4 \
  -m benchmarks.diffusion.head_overlap.scenario_core \
  --warmup 5 --samples 10 --rounds 2 --out results/head-overlap-usp4
```

The presets cover three attention variants from the earlier experiments:

| Layout label | Global heads | Logical Q | Replicated KV prefix | Physical Q |
| --- | ---: | ---: | ---: | ---: |
| Wan5B 49 frames | 24 | 11440 | 0 | 11440 |
| Wan14B 33 frames | 40 | 14040 | 0 | 14040 |
| Qwen 1536 with reference | 32 | 9216 | 4136 | 9216 |
| H3 image 2048 | 56 | 4108 | 0 | 4128 |
| H3 video 124 frames | 56 | 21737 | 0 | 21760 |

These are explicit synthetic layouts, not a model tokenizer or an E2E request.
Prompt/reference lengths can change the real model's Q/KV geometry. The H3
presets retain a separate padding document; the video preset rounds physical
storage to 32 rows. No image, video or audio decoder is exercised.

Select presets with repeated `--case`, or supply one custom layout as
`--shape HEADS NQ PREFIX PHYSICAL`; use zero for PHYSICAL when no packed layout
is needed. Packed and replicated-prefix layouts cannot be combined.

```bash
torchrun --standalone --nproc-per-node=2 \
  -m benchmarks.diffusion.head_overlap.scenario_core \
  --case qwen1536-ref --case h3image2048 --out results/head-overlap-focus

torchrun --standalone --nproc-per-node=4 \
  -m benchmarks.diffusion.head_overlap.scenario_core \
  --shape 40 26520 0 0 --out results/head-overlap-custom
```

## Measurement and correctness

By default both eager and graph execution are measured. Each unique partition
receives five warmups and ten samples per round. Cases reverse order between
the two rounds; each sample block randomizes partitions identically on all
ranks. CUDA events include the complete attention/staging/exchange core.
Synchronization, CPU barriers, calibration and correctness checks are outside
the measured event interval.

Graph replay batches eight core calls per sample and divides elapsed time by
eight. Eager samples contain one call and can expose CPU launch starvation;
report the modes separately. The compute/capture stream is explicitly selected
after plan preparation and must be disjoint from live CE streams.

For each sample block, aggregation takes the maximum elapsed time across ranks,
then reports the median across blocks. JSON retains the full per-rank samples,
rank-MAX samples, ordering, selected widths/reason, profiles and environment/source
hashes. Percentages in the printed table compare medians with `base_common`.
Rounds remain separate; do not replace them with a mean.

Every partition is compared with all-gather plus direct FA3, before timing and
after changing the input values, in eager and graph mode. The script asserts
`atol=5e-3, rtol=1e-2` and records bit-exact status and maximum absolute error.
Packed calls preserve document boundaries and one KV reduction. These checks
do not establish full-model output equivalence or universal bitwise equality to
dispatchers that choose different split-K reductions.

Numerical/resource regressions remain under pytest; the benchmark itself is an
explicit GPU experiment rather than an HTTP-wrapper unit test:

```bash
pytest -q tests/diffusion/attention/test_head_select.py \
  tests/diffusion/attention/test_fa3_cost.py \
  -m 'core_model and cpu' --run-level core_model

pytest -q -s tests/diffusion/distributed/test_ulysses_ce_overlap.py \
  tests/diffusion/distributed/test_ulysses_packed_head_overlap.py \
  -m 'core_model and cuda and cards_2' --run-level core_model
```

The first command requires the project test environment; the second additionally
requires two scheduler-allocated supported GPUs and FA3. Four-rank packed
coverage uses the same test file with `cards_4` and four allocated GPUs.
Performance and output acceptance for complete models still require separate
full-request measurements; core speedups cannot be reported as E2E gains.
