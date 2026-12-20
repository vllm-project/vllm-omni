# MiniMax-H3-Image Ascend C UB-Resident Modulation Kernel Benchmark

Standalone Ascend C benchmark kernel for `rms_norm_indexed_scale_shift` (`H=5376, M=3, bf16`) on Ascend Atlas A3 (`Ascend910_9362`, CANN 9.2.1), leaving default `vllm-omni` runtime paths unchanged.

![Ascend C UB-Resident Modulation Kernel Architecture and Benchmark](./h3_mod_ub_benchmark.svg)

## Motivation

In MiniMax-H3-Image 4096×4096 DiT inference (`T=16528`, `H=5376`, `M=3`), the upstream default Triton `rms_norm_indexed_scale_shift` kernel re-reads `shift[idx[t]]` and `scale[idx[t]]` from global memory on every token row, reaching only `0.313 TB/s` (`1.1368 ms`).

Because the BF16 `shift` and `scale` tables occupy only `3 × 2 × 5376 × 2 = 63 KiB` (plus `21 KiB` for an FP32 copy of `weight`), `h3_mod.cpp` loads them once into the `192 KiB` on-chip UB per vector core, streams `x` and `y` in 512-byte-aligned (`10752 B = 21 × 512 B`) double-buffered whole rows across 40 vector cores, and uses exact `AscendC::Sqrt` + scalar division instead of approximate hardware `Rsqrt` (`~1.9e-3` relative error).

## Measured Results (`Ascend910_9362`, CANN 9.2.1, 40 Vector Cores)

### Controlled AB/BA Sweep (2 seeds × 11 shapes, 2 warmup + 10 alternating rounds × 5 iters, `torch.npu.Event`)

Measured on single-die `Ascend910_9362` (`40` vector cores @ `1650 MHz`, `torch 2.10.0`, `torch_npu 2.10.0.post7`, CANN `9.2.1`, `H=5376, M=3, bf16`, `-DH3_SCALAR_MEAN`). Values show `median [min, max]` across 10 alternating AB/BA rounds for `seed=8395` (`seed=11391` matches within `<0.2%`):

| Rows `T` | Triton MODE=0 (default) | Triton MODE=4 (tiled) | **Ascend C `h3_mod.cpp`** | Speedup vs MODE=0 | Speedup vs MODE=4 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `0.0079 ms` `[0.0077, 0.1897]` | `0.0079 ms` `[0.0079, 0.0080]` | `0.0079 ms` `[0.0077, 0.0082]` | `0.99×` | `1.00×` |
| `41` | `0.0082 ms` `[0.0078, 0.0112]` | `0.0079 ms` `[0.0078, 0.0081]` | `0.0081 ms` `[0.0080, 0.0085]` | `1.00×` | `0.98×` |
| `144` | `0.0153 ms` `[0.0148, 0.0154]` | `0.0100 ms` `[0.0098, 0.0101]` | `0.0114 ms` `[0.0111, 0.0115]` | `1.34×` | `0.88×` |
| `4096` | `0.2671 ms` `[0.2666, 0.2933]` | `0.2456 ms` `[0.1201, 0.2572]` | **`0.1215 ms`** `[0.1212, 0.1217]` | **`2.20×`** | **`2.02×`** |
| `16431` | `1.1203 ms` `[1.1193, 1.1221]` | `0.4877 ms` `[0.4865, 0.4889]` | **`0.4718 ms`** `[0.4716, 0.4722]` | **`2.37×`** | **`1.03×`** |
| `16528` (4K prod) | `1.1267 ms` `[1.1254, 1.1280]` | `0.4906 ms` `[0.4896, 0.4917]` | **`0.4750 ms`** `[0.4747, 0.4755]` | **`2.37×`** | **`1.03×`** |
| `16640` | `1.1340 ms` `[1.1318, 1.1357]` | `0.4926 ms` `[0.4917, 0.4935]` | **`0.4775 ms`** `[0.4772, 0.4779]` | **`2.37×`** | **`1.03×`** |

- All 7 4K production shapes (`T ∈ {16431, 16480, 16512, 16528, 16544, 16576, 16640}`, both seeds `8395` & `11391`) achieve **`2.37×`** vs Triton MODE=0 and **`1.03×`** vs Triton MODE=4 with sub-microsecond jitter (`<0.9 µs` spread).
- At `T=4096`, Triton MODE=4 exhibits bimodal latency (`0.120–0.257 ms`) whereas `h3_mod.cpp` holds steady at `0.1215 ms` (`1.93–2.02×` faster than MODE=4).
- **Small-shape disclosure**: At tiny row counts (`T=1, 41`), all kernels are launch-latency bound (`~8 µs`); at `T=144`, `h3_mod.cpp` (`11.4 µs`) beats MODE=0 (`1.34×`) but trails MODE=4 (`10.0 µs`, `0.88×`, `+1.4 µs`).

### `msprof op` Hardware Counter Proof (`T=16528, H=5376, M=3`, 40 AIV Cores @ `1650 MHz`)

| Metric (`msprof op` / `msprof app`) | Measured Value (Mean [Min, Max] across 40 AIV cores) | Interpretation |
| --- | --- | --- |
| `OpBasicInfo` `Task Duration` | **`469.10 µs`** (`Block Dim = 40`) | Pure on-device kernel time (matches `torch.npu.Event` `475 µs`) |
| `msprof app` `op_statistic` (7 calls) | **`474.41 µs`** (`[473.1, 479.2 µs]`) | Stable across repeated launches |
| `aiv_vec_ratio` (`aiv_vec_time`) | **`92.03%`** `[91.63%, 92.33%]` (`429.4 µs / 466.6 µs`) | Vector pipe saturated — kernel is compute/vector-bound, not HBM-stalled |
| `aiv_mte2_ratio` / `aiv_mte3_ratio` | `35.01%` / `14.86%` | Double-buffered DMA fully overlapped behind vector pipe |
| `aiv_ub_read_bw_vector` / `write_bw` | **`284.05 GB/s`** / **`213.31 GB/s`** per core | UB-resident table & row-streaming bandwidth |
| `aiv_gm_to_ub_bw` / `ub_to_gm_bw` | `9.03 GB/s` / `8.87 GB/s` per core (`~716 GB/s` agg.) | Matches `355 MB / 0.475 ms` theoretical minimum traffic |
| `aiv_icache_miss_rate` | **`0.0000`** across all 40 cores | Zero instruction-cache stalls |

### Dual FP64 Accuracy Reference (`T=16528, seed=8395`)

- **vs PyTorch BF16 spec** (`bf16(rmsnorm_fp64(x, w)) * (1 + scale) + shift`, matching unfused BF16 RMSNorm + modulation): `h3_mod.cpp` `rel_rms = 0.001659` vs Triton `0.002144` (closer on **`16,791,380 / 17,308,639`** differing elements = `97.0%`, vs `348` for Triton).
- **vs continuous FP64** (no intermediate BF16 cast): Triton `rel_rms = 0.001659` vs `h3_mod.cpp` `0.002144` because Triton retains FP32 between norm and affine modulation whereas `h3_mod.cpp` intentionally matches the PyTorch BF16 intermediate rounding spec.
- **Build constraints on CANN 9.2.1**:
  1. Pass `-std=c++17` (required by CANN 9.2.1 kernel headers).
  2. Keep the `__global__` kernel and `<<<>>>` launcher in the same translation unit.
  3. Compile one kernel TU per `.so` to avoid duplicate `g_tilingKey` symbols from `kernel_operator.h`.
  4. Target `--cce-aicore-arch=dav-c220-vec` for pure-vector kernels (`dav-c220` changes `GetBlockIdx` semantics and faults across multi-core launches).
  5. Keep `-DH3_SCALAR_MEAN` enabled; the experimental vector-pipe mean path (`0.4573 ms`) showed numerical drift and is disabled by default.

## Build and Run

```bash
d=benchmarks/kernels/minimax_h3_ascend_mod
bash "$d/build.sh"
python3 "$d/bench.py" --lib "$d/libh3mod.so" --cores 40 --output h3_mod_results.json
```

## CPU Unit Tests

```bash
pytest -q tests/benchmarks/test_minimax_h3_ascend_mod.py
```
