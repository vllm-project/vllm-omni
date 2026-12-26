# MiniMax-H3-Image Ascend A3 (`dav-2201`) Pure 16-bit Dense Ascend C / CCE Operators

This package provides four opt-in, pure-source Ascend C / CCE fused operators targeting
**Ascend A3 (`dav-2201` / Ascend 910C, 20-AIC / 40-AIV per die)** for MiniMax-H3-Image:

1. **BF16-QK Wide FlashAttention** (`flash_attn.py`, `csrc/attn/`)
2. **Dual-Bank 224×144 FC1-SwiGLU** (`fc1_swiglu.py`, `csrc/fc1/`)
3. **Cross-Process SIO IPC MC2 (OutProj, FC2, P2P Reduce + Residual/Norm/AdaLN)** (`mc2.py`, `csrc/mc2/`)
4. **20-AIC 24-Layer 4K ViT-VAE Pure `FRACTAL_NZ` Decoder** (`vit_vae.py`, `csrc/vae/`)

## Design Contract

- **Pure 16-bit dense + FP32 accumulation**: zero quantization, zero sparsity, zero Triton dependency.
- **Zero precompiled binaries**: only `.cce` / `.cpp` / `.h` source files and `build.sh` are shipped.
- **Pure C-ABI shared libraries**: compiled libraries link only `-lruntime -lascendcl` (zero `libpython`,
  `libtorch`, `libhccl`, or `RPATH`/`RUNPATH`), making them ABI-independent across Python 3.11–3.14.
- **Conservative hardware gating & explicit fallback contract**: `is_ascend_a3_device()` strictly
  matches Ascend A3 (`910_93` / `910C` / `dav-2201`) and explicitly rejects CPU, CUDA, ROCm, Ascend
  910B (A2), and Ascend 950 (A5). When running on unsupported targets or before building,
  `*_supported()` returns `False`. Fallback behavior is explicit per entry point:
  - `flash_attn_forward`, `flash_attn_bf16_qk_fp16_pv`, and `flash_attn_bf16_all` default to
    `fallback=True` (using `flash_attn_reference`; pass `fallback=False` to raise `RuntimeError`), and
    `pack_weight_fc1_paired` runs its equivalent PyTorch packer on CPU or unbuilt hosts.
  - Direct native entry points (`flash_attn_nz_to_bsnd`, `fc1_swiglu_a3`, `SioIpcContext`, and
    `AscendA3ViTVAEDecoder`) require the compiled Ascend A3 library and raise `RuntimeError` when
    unsupported (or `ValueError` on invalid shapes/dtypes). Callers must check the corresponding
    `*_supported()` predicate or catch `RuntimeError`/`ValueError` to select a fallback (such as
    `fc1_swiglu_reference`, `mc2_epilogue_reference`, or standard PyTorch modules).
- **Stream-scoped scratch ownership**: default cached scratch workspaces in `fc1_swiglu.py` and
  `flash_attn.py` are keyed by `(device_index, stream_ptr)` so concurrent NPU streams on the same
  device do not alias async scratch buffers (`fc1_swiglu_a3` also accepts a caller-owned `workspace`
  tensor). `AscendA3ViTVAEDecoder` owns instance-level static scratch buffers for serialized
  single-stream calls per instance.

## Building from Source

Requires Ascend CANN (`bisheng` with `--npu-arch=dav-2201`) on an aarch64 Ascend host:

```bash
# Build all four libraries into an out-of-tree directory (keeps git tree clean)
bash vllm_omni/diffusion/models/minimax_h3/ops/ascend_a3/build.sh \
    --output-dir /tmp/minimax_h3_a3_libs

export VLLM_OMNI_MINIMAX_H3_A3_LIB_DIR=/tmp/minimax_h3_a3_libs
```

`build.sh` automatically audits every built `.so` for `.aicore_binary` integrity, `ZERO_RPATH`,
absence of `libpython`/`libtorch`/`libhccl`, and zero leaked host filesystem paths.

## Kernel Architecture Highlights

### 1. BF16-QK Wide FlashAttention (`libminimax_h3_a3_attn.so`)
- Supports `FP16`, `BF16_QK + FP16_PV`, and `BF16_ALL` (all with FP32 online softmax & accumulation),
  plus `BNSD`, `BSND`, direct `BNSD -> BSND`, and zero-pack `HND_NZ -> BSND`.
- **Static-88% + Guided Dynamic-Tail 12% Work-Stealing**: eliminates the 25-AIC / Period-5 tail skew
  on 20-AIC Ascend A3 hardware for long 4K diffusion sequences (`S=16512`, `H=28`).
- **Power-wall headroom**: BF16 Q/K Cube MMAD increases sustained dual-die clock headroom under heavy
  attention load while keeping FP16 PV vector softmax overhead minimal and preserving full FP32
  exponent range for extreme late-layer activations (verified at `14194.0` with 0 NaN/Inf).

### 2. Dual-Bank 224×144 FC1-SwiGLU (`libminimax_h3_a3_fc1.so`)
- Transposed `C^T = W * X^T` tiling with `TN_W=224` (`112 gate + 112 up`) and `TM_X=144`, giving zero
  tail waste on MiniMax-H3 TP=2 dimensions (`N_half=7168 = 64 × 112`, `K=5376`).
- **Dual-256 KiB Bank-Clean L1 SRAM Split**: Slot 0 strictly in L1 Bank 0 `[0, 256 KiB)` and Slot 1
  strictly in L1 Bank 1 `[256, 512 KiB)` with 8-event `4 × 32 KiB` Split-W4 prefetch (`EVENT_ID0..7`),
  eliminating MTE2/MTE1 SRAM bank collisions.
- **Hardware L2 Bypass (`rtGetL2CacheOffset`)**: routes write-only streaming SwiGLU outputs (`M >= 2048`)
  through the hardware-coherent non-allocating alias window so weights and the 5 MiB L2 ring stay hot.
- Overflow-safe FP32 SwiGLU clamps `-gate <= 88.0f` before `vexp`, guaranteeing 0 NaN/Inf on extreme
  late-layer activations (`[-180, +180]` gate, `14194.0` up).

### 3. Cross-Process SIO IPC MC2 (`libminimax_h3_a3_mc2.so`)
- Fuses TP=2 `OutProj` (`K=3584 -> N=5376`) and `FC2` (`K=7168 -> N=5376`) BF16 GEMM with zero-HCCL
  same-card dual-die SIO P2P AllReduce and FP32 Residual + RMSNorm/LayerNorm + AdaLN (including
  zero-copy 2-segment `[2, N]` text/image modulation via `n_text`).
- **FC2 Zero-Idle 2-Way (64+64) Band-0 Stagger + Peer-First Dual-Push Fixpipe**: overlaps peer SIO
  transfers ahead of local L2 writes, synchronized via hardware FFTS+ `AIC -> AIV` direct flags
  (`mode=0x2`), producing **bit-identical** (`SHA-256` matched) outputs on Rank 0 and Rank 1.
- Includes a standalone 40-AIV `p2p_reduce_add_rms_tp2` kernel for arbitrary `M`.

### 4. 20-AIC 24-Layer 4K ViT-VAE Decoder (`libminimax_h3_a3_vae.so`)
- Executes the full 24-layer ViT-VAE decoder (`16 heads`, `Dh=64`, 2D partial split-half RoPE, 4 register
  tokens + 1 zero suffix token, LayerScale folded in FP32, `proj_out`, and overlap-64 4K RGB uint8 stitch)
  end-to-end in `FRACTAL_NZ` Dual-Bank `(128 + 128)` panels with zero runtime `nd2nz`.
- Uses static reusable scratch pools to avoid per-request device allocations.

## Hardware Validation & Isolated Microbenchmark Summary

Measured on **Ascend 910_9382** (`dav-2201`, 20-AIC @ 1800 MHz, 294.91 TFLOP/s peak/die, CANN 9.1.0
`bisheng`, PyTorch 2.10.0 + `torch_npu 2.10.0.post4`), compiled fresh from source with 0 warnings.
These figures are isolated operator microbenchmarks (not end-to-end serving speedups); MC2 and ViT-VAE
baseline boundaries exclude AllReduce and RoPE/stitching respectively as noted in the table.

| Operator | Production Shape (TP=2/die) | Eager Baseline | Ascend A3 CCE | Speedup | MFU (@1800 MHz) | Accuracy vs FP32 Ref |
|---|---|---:|---:|---:|---:|---|
| **Wide FlashAttention** (`BF16_QK+FP16_PV`, direct `BNSD->BSND`) | `B=1, H=28, S=16512, used=16487, D=128` | 25.16 ms (`npu_fusion_attention`) | **14.78 ms** | **1.70×** | **89.4%** | `rel_L2=1.81e-3`, `cos=0.999998`, L49 `14194` 0 NaN/Inf |
| **Dual-Bank FC1-SwiGLU** (`224×144`, BF16) | `M=16416, K=5376, N_half=7168` | 10.43 ms (`F.linear` + SwiGLU) | **8.69 ms** | **1.20×** | **98.75%** | `rel_L2=7.31e-5`, `cos=1.000000`, L49 `[-180,+180]` 0 NaN/Inf |
| **SIO IPC OutProj MC2** (GEMM+AR+Res+RMS+AdaLN) | `M=16416, K=3584, N=5376`, dual-die SIO | 6.87 ms *(excl. AllReduce)* | **2.31 ms** *(incl. AR)* | **2.97×** | **92.8%** | `rel_L2=9.48e-6 / 2.59e-5`, Rank0==Rank1 **bit-exact** |
| **SIO IPC FC2 MC2** (GEMM+AR+Res+RMS+AdaLN) | `M=16416, K=7168, N=5376`, dual-die SIO | 8.82 ms *(excl. AllReduce)* | **4.44 ms** *(incl. AR)* | **1.98×** | **96.5%** | `rel_L2=2.26e-5 / 3.22e-5`, Rank0==Rank1 **bit-exact** |
| **24-Layer 4K ViT-VAE** (`FRACTAL_NZ` + 40-AIV stitch) | `4096×4096` (441 tiles, 1-die / 231 tiles DP=2 equiv) | 881.8 ms *(excl. RoPE/stitch)* | **364.0 ms** (1-die) / **195.7 ms** (half-4K) | **2.42×** | — | **PSNR = 57.93 dB**, `max_abs_px = 1.0`, `mean_abs_px = 0.105` |

Under sustained dual-die 20 Hz DCMI power monitoring on the same card:
- Dual-die `FC1-SwiGLU` sustains **707 W** module average (strictly inside the 765 W continuous dual-die
  envelope) with **0 MHz clock throttling** (`1800 MHz` locked).
- Dual-die `BF16_QK+FP16_PV` Wide FlashAttention holds **+50 MHz higher minimum AICore clock**
  (`1600 MHz` vs `1550 MHz` for pure `FP16`) under 120-layer continuous back-to-back load.
