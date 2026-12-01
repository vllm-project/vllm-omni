# MiniMax-H3 SP8 attention on gfx950

This directory contains complete, readable assembly source for the opt-in
BF16 grouped attention specialization. It uses one 512-thread wave64
workgroup per query tile, document and head. The physical input/output is
`[1,37760,7,128]`, with contiguous token/head/lane strides `[896,128,1]`.
The launch grid is `[148,2,7]`: query tiles traverse X, documents Y, heads Z.
The entry prologue maps those hardware IDs to the original arithmetic body.
The two documents retain independent softmax denominators, including the
short padding document. The complete output is retained.

The model-owned `MiniMaxH3SP8FlashAttentionImpl` additionally requires
noncausal self-attention, scale `128**-0.5`, inference BF16 on gfx950, and
producer-validated `PackedPaddingMetadata` with matching full three-element
INT32 GPU cumulative bounds. It checks the shared prefix views and the nine
qualified real lengths (37746, 37747, 37748, 37749, 37750, 37751, 37753,
37755 and 37757) without reading device scalars. Unsupported layouts,
precision, metadata, architecture or compiler execution retain public AITER.
An uncached module cannot be loaded during graph capture. A prepared module
launches on the caller's stream and records every tensor's stream usage.

## Build before worker startup

Use ROCm LLVM with gfx950 assembler support. No GPU, torch import, AITER binary,
external download or repository C++ extension is needed:

```bash
python vllm_omni/diffusion/models/minimax_h3/rocm_kernels/build.py
```

The builder discovers clang through `ROCM_HOME`, `ROCM_PATH`,
`/opt/rocm/llvm/bin`, then `PATH`. Override it with `--clang /path/to/clang`.
It prints the generated code-object path under
`$XDG_CACHE_HOME/vllm-omni/minimax_h3/sp8_attention/<source-sha>/attention.co`,
or `~/.cache` when XDG_CACHE_HOME is unset. Build and workers must share that
cache and the same installed source. `--output /path/to/file.co` supports
standalone inspection; runtime uses the normal source-hash cache.

Set `VLLM_OMNI_H3_SP8_FAST_ATTENTION=1` before worker startup. The packed QKV
exchange is separately enabled with `VLLM_OMNI_PACKED_QKV=1`. The optional
norm/RoPE producer uses `VLLM_OMNI_H3_SP8_QKV_FUSION=1`. Missing or incompatible
runtime cache artifacts
produce one warning and retain public AITER. Runtime never invokes a compiler
or retries a failed launched kernel through another backend. Prepare missing
artifacts before restarting workers; negative module lookups are cached.

The equivalent direct build is:

```bash
/opt/rocm/llvm/bin/clang -target amdgcn-amd-amdhsa -mcpu=gfx950 \
  -x assembler -nostdlib sp8_attention_gfx950.s -o attention.co
```

Both build and load validate the executable instructions, descriptor and AMD
argument metadata. The argument ABI consumes 512 bytes, LDS is 163840 bytes,
and workgroups contain 512 threads. A newer AITER host header contains unused
trailing fields; those are not part of this kernel's consumed ABI.

| ELF section | Bytes | SHA-256 |
| --- | ---: | --- |
| `.text` | 16528 | `c6e41ca079bd86b6af4240de8b7cdd9c71652ade6947187a2cd8ff8def2d8de8` |
| `.rodata` | 64 | `c5f4f01fd9433bab437cffc702257896549e123f71ff9c80f3989cfd9cbb5b78` |
| `.note` | 7964 | `2d9d9fe2eda1ff75112acfa8ea4ecf440156bca0659cb9a993830ae8a237f828` |

## Provenance and evidence scope

The assembly was reconstructed as mnemonics and explicit AMDHSA directives
from AMD/AITER's MIT-licensed `fwd_hd128_bf16_group` kernel in amd-aiter 0.1.26.
The original code-object SHA-256 is
`c64e27c2a14a22eac8d841dc16ea67d29a7bedfd674e4cfc81a67c5c892294c1`.
The query-tile-first schedule changes three scalar register moves and was
previously qualified as code object
`c04afb7b5e38f0933fad59b797df3d3ea6cdbb85663938442e974b390b011880`.
This source rebuild reproduces its instruction, descriptor and argument-note
sections exactly. It does not read, redistribute or rewrite the dependency
binary at build or runtime. [NOTICE](NOTICE) retains AMD's MIT license.

The earlier image experiments are separate evidence from this source integration.
The source-branch operator checks below use the unmodified public AITER reference;
full-model delivery and video-quality checks must be reported separately.

## Source-branch checks

After building the cache, the focused GPU tests compare the full output against
public AITER for all nine lengths and two seeds, then exercise nondefault stream
contexts and graph replay:

```bash
pytest -q tests/diffusion/attention/test_minimax_h3_sp8_rocm.py
```

The eight-rank operator benchmark compares the current producer and stock AITER,
the same producer and this source-built specialization, and the fused wire
producer with the specialization. Both exchanges are ordinary RCCL operations.
Projection GEMMs and model delivery are excluded. The producer mode is explicit;
`compiled` compiles the isolated current helper rather than the full DiT block.
Each requested producer mode must pass its own full-wire BF16 qualification.

```bash
torchrun --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 \
  --master_port=29604 benchmarks/kernels/bench_minimax_h3_sp8_qkv_attention.py \
  --reference-mode compiled --output-json /tmp/h3-sp8-operator.json
```

The report retains per-rank output errors, per-arm allocator peaks, randomized
shared arm orders and maximum-rank latency samples. A wire producer that differs
by any BF16 word is excluded from timing; its rejection is retained while the
independent stock-versus-fast attention pair can still complete. These synthetic
operator results cannot establish end-to-end latency, throughput or video quality.


### Source-branch operator result

On eight MI350X GPUs with torch `2.13.0+rocm10.0.0`, the compiled-producer
benchmark covered all nine cuts and seeds 17/93. Each arm had three warmups,
five randomized trials per case, and three operator repetitions per timing.
The values below summarize 90 maximum-rank timing samples per arm. Attention
and both ordinary RCCL exchanges remain outside the producer's compiled region.

| Producer and attention | Median ms | Standard deviation ms | Range ms | Reduction from stock |
| --- | ---: | ---: | --- | ---: |
| Current compiled helper + public AITER | 7.5358 | 0.0503 | 7.4647–7.9228 | — |
| Current compiled helper + source-built schedule | 6.8894 | 0.0450 | 6.8031–7.0167 | 8.58% |
| Fused wire producer + source-built schedule | 6.7954 | 0.0367 | 6.7439–6.9292 | 9.83% |

The producer adds a 1.36% reduction over the source-built attention arm in this
operator scope. All 144 rank/cut/seed full-wire comparisons and all 288 complete
reverse-exchanged output comparisons were bitwise identical. Peak allocated
PyTorch memory was 905.52 MiB for the first two arms and 776.46 MiB for the fused
wire arm. Reserved memory stayed 1820 MiB in all arms because the allocator cache
was shared. These values exclude projection GEMMs, module preparation, the model
and video delivery; they do not establish an end-to-end speedup or memory saving.
