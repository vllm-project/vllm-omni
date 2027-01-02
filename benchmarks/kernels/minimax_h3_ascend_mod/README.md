# MiniMax-H3-Image Ascend C UB-Resident Modulation Benchmark

Standalone A3 kernel for H=5376, M=3. No model runtime integration or end-to-end speedup is claimed.

## Historical measurements and their scope

The following results are from the author's historical **overlay** implementation, not a pristine upstream vLLM-Omni tree. The pinned source and evidence are archived together at [cf6968a4](https://github.com/cassieliang6709/minimax-h3-ascend-a3/tree/cf6968a4):

- [Raw AB/BA JSON](https://github.com/cassieliang6709/minimax-h3-ascend-a3/blob/cf6968a4/evidence/p0_1_ascend910_9362/h3_mod_abba_results.json)
- [Measurement script](https://github.com/cassieliang6709/minimax-h3-ascend-a3/blob/cf6968a4/benchmarks/collect_evidence/p0_1_h3_mod_abba.py) and [runner](https://github.com/cassieliang6709/minimax-h3-ascend-a3/blob/cf6968a4/benchmarks/collect_evidence/run_p0_1.sh)
- [Overlay baseline code](https://github.com/cassieliang6709/minimax-h3-ascend-a3/blob/cf6968a4/overlay/vllm_omni_overlay/diffusion/layers/indexed_modulation.py)
- [Profiler CSVs](https://github.com/cassieliang6709/minimax-h3-ascend-a3/tree/cf6968a4/evidence/p0_1_ascend910_9362)

Historical device: Ascend910_9362, CANN 9.2.1, PyTorch 2.10.0, torch_npu 2.10.0.post7, 40 vector cores; 2 warmup + 10 alternating rounds × 5 calls, two seeds, 11 shapes. T=16528, seed 8395:

| Measurement | Overlay MODE=0 | Overlay MODE=4 | Ascend C | Speedup vs MODE=0 | vs MODE=4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| NPU event median (ms) | 1.126696 | 0.490618 | 0.474952 | 2.3722× | 1.0330× |
| Host wall median (ms) | 1.671918 | 1.042658 | 0.955097 | 1.7505× | 1.0917× |

NPU event medians are stream elapsed times, not end-to-end serving latency. Ascend C reuses preallocated output; host wall includes synchronization and Python dispatch. The historical overlay MODE switch is not part of the upstream baseline. The installed upstream NPU dispatcher may use MindIE-SD when available.

Historical msprof op CSV records 469.100006 us, block dim 40; msprof app CSV records 7 launches, mean 474.409 us, min 473.1 us, max 479.2 us. These are standalone kernel measurements from the pinned experiment. This revision's launcher has not yet been rebuilt or retested on Ascend hardware.

### Numerical reference contracts

This kernel intentionally rounds the normalized activation to BF16 before applying FP32 affine modulation and rounds the final output to BF16. The upstream fused Triton path preserves the intermediate in FP32: it is a different arithmetic contract. The two FP64 references must not be conflated.

| Reference (T=16528, seed 8395) | Overlay MODE=0 relative RMS | Ascend C relative RMS |
| --- | ---: | ---: |
| FP64 with BF16 norm-intermediate rounding | 0.0021440899 | 0.0016588529 |
| Continuous FP64 (no intermediate rounding) | 0.0016586327 | 0.0021442717 |

No unconditional accuracy improvement or upstream numerical equivalence is claimed. Historical small shapes T=1,41 are launch-bound; the experimental vector mean path has numerical drift and remains disabled. A matching FP32-intermediate kernel would require a separate implementation and new validation.

### Resident memory and launcher contract

The kernel reserves 184384 bytes (192 KiB budget = 196608 bytes), including both double queues, modulation tables, FP32 weights, two FP32 work rows, reduction and index scratch. Remaining headroom before implementation-specific overhead is 12224 bytes. The standalone launcher is limited to H=5376, M=3, 40 or 48 cores, positive rows; caller must supply valid aligned buffers, index values in [0,3), and the actual allocated length of the int64 index tensor padded to a multiple of four. The checked symbol has a new ABI; rebuild the library rather than reusing the old one.

## Current script: installed-dispatcher comparison

```bash
d=benchmarks/kernels/minimax_h3_ascend_mod
bash "$d/build.sh"
for seed in 8395 11391; do
  python3 "$d/bench.py" --lib "$d/libh3mod.so" --cores 40 --seed "$seed" --output "h3_mod_$seed.json"
done
```

The script produces explicitly labeled continuous and BF16-rounded FP64 accuracy results and per-round NPU event and host-wall times. Ascend C output/index buffers are prepared outside the timed loop; the public vLLM-Omni dispatcher may allocate its own output. Consequently this is a prepared custom-launch vs installed-dispatcher comparison, not a strict pure-kernel isolation, and it does not reproduce the historical overlay columns. Use the archived runner above for reproducing the historical experiment.

CPU unit tests:

```bash
pytest -q tests/benchmarks/test_minimax_h3_ascend_mod.py
```

The original CPU checks and historical NPU results predate the checked launcher. Current NPU compile/runtime verification is pending.
