# MiniMax-H3-Image Ascend C UB-Resident Modulation Kernel Benchmark

Standalone Ascend C benchmark kernel for `rms_norm_indexed_scale_shift` (`H=5376, M=3, bf16`) on Ascend Atlas A3 (`Ascend910_9362`, CANN 9.2.1), leaving default `vllm-omni` runtime paths unchanged.

![Ascend C UB-Resident Modulation Kernel Architecture and Benchmark](./h3_mod_ub_benchmark.svg)

## Motivation

In MiniMax-H3-Image 4096×4096 DiT inference (`T=16528`, `H=5376`, `M=3`), the upstream default Triton `rms_norm_indexed_scale_shift` kernel re-reads `shift[idx[t]]` and `scale[idx[t]]` from global memory on every token row, reaching only `0.313 TB/s` (`1.1368 ms`).

Because the BF16 `shift` and `scale` tables occupy only `3 × 2 × 5376 × 2 = 63 KiB` (plus `21 KiB` for an FP32 copy of `weight`), `h3_mod.cpp` loads them once into the `192 KiB` on-chip UB per vector core, streams `x` and `y` in 512-byte-aligned (`10752 B = 21 × 512 B`) double-buffered whole rows across 40 vector cores, and uses exact `AscendC::Sqrt` + scalar division instead of approximate hardware `Rsqrt` (`~1.9e-3` relative error).

## Measured Results (`Ascend910_9362`, CANN 9.2.1, 40 Vector Cores)

| Implementation (`T=16528, H=5376, M=3, bf16`) | Latency | Speedup | Relative RMS vs FP64 |
| --- | ---: | ---: | ---: |
| Upstream Triton default (`VLLM_OMNI_NPU_MODULATION_TILED` unset) | `1.1368 ms` | `1.00×` | `0.00213525` |
| Upstream Triton tiled mode 4 (`VLLM_OMNI_NPU_MODULATION_TILED=4`) | `0.4972 ms` | `2.29×` | `0.00165304` (mode-4 sweep) |
| **Ascend C `h3_mod.cpp` (`-DH3_SCALAR_MEAN`)** | **`0.4774 ms`** | **`2.38×`** | **`0.00165680`** |

- Across `17,191,328` differing BF16 elements vs upstream Triton default at `T=16528`, `h3_mod.cpp` is closer to the exact FP64 reference on **`16,645,632`** elements vs **`366`** for Triton (`545,330` ties).
- Shapes verified on `Ascend910_9362`: `T ∈ {1, 41, 16431 (0.4745 ms vs 1.1280 ms), 16528}`.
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
