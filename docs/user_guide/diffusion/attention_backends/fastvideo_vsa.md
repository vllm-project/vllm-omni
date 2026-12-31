# FastVideo VSA

FastVideo Variable Sparse Attention (VSA) partitions the post-patch latent grid into spatiotemporal
blocks. For every query block, VSA scores the key/value blocks and computes
attention only against the selected top-k blocks.

## Supported models

| Model / checkpoint | Required adapter | Tasks | Sequence parallelism |
| --- | --- | --- | --- |
| `FastVideo/FastWan2.2-TI2V-5B-Diffusers` | None | T2V, I2V through `Wan22Pipeline` | Disabled |
| `MiniMaxAI/MiniMax-H3` | [FastH3 VSA (recipe)](https://github.com/vllm-project/vllm-omni/blob/main/recipes/FastVideo/FastH3.md#vsa-adapter-variants) | T2VA | Disabled or pure Ulysses |
| `FastVideo/FastVideo-FastH3-8-Step-V2` | None; full checkpoint with trained tile64 sparsity | T2VA | Disabled or pure Ulysses |
| `FastVideo/FastVideo-FastH3-Omni-8-Step-V1` | None; full checkpoint with trained tile128 regional sparsity | Ref2VA | Disabled or pure Ulysses |
| Wan I2V-14B, S2V, VACE | — | Unsupported | — |

## Installation

Install vLLM-Omni from this checkout with the `vsa` extra:

```bash
uv pip install -e '.[vsa]'
```

The extra installs the tested kernel dependency automatically. Prebuilt kernels require
Linux, Python 3.12, and glibc 2.34 or newer (x86-64 or aarch64). The full
FastVideo framework and provider environment variables are not required.

`FASTVIDEO_VSA` selects the attention algorithm. H3 automatically selects the
tile64 provider using the input device, dtype, and installed kernels. BF16
inputs on SM120/SM121 use FlashInfer when its tile64 API is available,
with a [ClusterVSA fast path](#clustervsa-on-sm120) on SM120.
Otherwise H3 uses FastVideo. The `vsa` extra installs
`fastvideo-kernel==0.3.4` for that path. Wan's tile256 route keeps FastVideo.
The default precision remains BF16; auto selection never enables Sage itself.

For H3 tile64/128 on Ada, select `fastvideo_vsa_provider: triton`.
The portable FastVideo Triton kernel accepts BF16 on SM80 and newer;
tile128 auto selection also chooses this route on SM8x. It computes a
logical tile128 mask using 64-token query/key blocks with one softmax over
all selected keys. Pooling, sparse selection and H3 compression remain at
the checkpoint's logical tile size. It does not require FP4 hardware or a
Blackwell native attention extension. Empty selected rows produce zeros.

The provider is opt-in on other architectures. For device-specific
installation, configuration, and memory settings, see the
[single-card guide](https://github.com/vllm-project/vllm-omni/blob/main/recipes/FastVideo/FastH3%20RefOmni%20Single%20Card.md)
for FastH3 Omni.

## Enable the backend

For online serving, select the backend with the existing attention backend
flag. Use `--fastvideo-vsa-topk` to set the number of key/value blocks retained
for every query block on checkpoints with configurable top-k:

```bash
vllm serve <model> --omni \
  --diffusion-attention-backend FASTVIDEO_VSA \
  --fastvideo-vsa-topk 64
```

FastH3 V2 and Omni supply their default sparsity policy in the checkpoint. For those
releases, omit `--fastvideo-vsa-topk` and follow the
[FastH3 recipes](https://github.com/vllm-project/vllm-omni/blob/main/recipes/FastVideo/README.md).

<details markdown="1">
<summary>Alternative configuration formats</summary>

Equivalent structured configuration:

```bash
vllm serve <model> --omni \
  --diffusion-attention-config \
  '{"default":{"backend":"FASTVIDEO_VSA","fastvideo_vsa_topk":64}}'
```

Do not combine `--diffusion-attention-backend` with an explicit
`diffusion_attention_config.default.backend`. The top-k value must be positive
and is valid only when the default backend is `FASTVIDEO_VSA`.

For a deploy YAML stage, use either the shorthand fields:

```yaml
stages:
  - stage_id: 0
    diffusion_attention_backend: FASTVIDEO_VSA
    fastvideo_vsa_topk: 64
```

or the structured configuration:

```yaml
stages:
  - stage_id: 0
    diffusion_attention_config:
      default:
        backend: FASTVIDEO_VSA
        fastvideo_vsa_topk: 64
```

</details>

### FastH3 on Ascend

FastH3 V2 and Omni require `FASTVIDEO_VSA` for DiT attention. Both checkpoints
reject `RAINFUSION_ATTN`, even when you want to run BSA.

To run MindIE SD VSA with the trained gate, set `block_sparse` as shown below.
For `FASTVIDEO_VSA`, the only supported `block_sparse.sparse_type` is `vsa`.
JSON objects and Python dictionaries default to this value. For a typed Python configuration, use
`AttentionSpec(backend="FASTVIDEO_VSA", block_sparse=BlockSparseSpec(sparse_type="vsa"))`.
Bare `BlockSparseSpec()` defaults to RainFusion's `rf_v2` and is rejected by `FASTVIDEO_VSA`.
Leave `block_sparse.image_sparsity` at zero. Only RainFusion supports nonzero values.

```bash
--diffusion-attention-config '{"default":{"backend":"FASTVIDEO_VSA","block_sparse":{"sparsity":0.8,"precision":"mix","start_step":1,"end_step":2}}}'
```

On an eight-step run, this uses VSA on steps 1–5 (zero-based). The first step,
the last two steps and layers in `skip_layers` use FlashAttention. Omit
`sparsity` to use the checkpoint value. Sparse attention `precision` defaults
to `mix` and also accepts `bf16` or `fp16`.

Video DiTs without a trained compression gate, including native MiniMax-H3
without a VSA adapter, use dense SDPA on steps that would otherwise use VSA.

To run BSA or dense attention, keep `FASTVIDEO_VSA`, omit `block_sparse`, and
use the startup settings below. An explicit `block_sparse` overrides all four
environment variables described here.

| Mode | Startup environment |
| --- | --- |
| Default NPU attention (SDPA) | Leave all four variables unset. |
| MindIE SD dense | `VLLM_OMNI_FASTH3_ASCEND_EXPERIMENT=dense` |
| VSA with trained gate | `VLLM_OMNI_FASTH3_ASCEND_EXPERIMENT=vsa VLLM_OMNI_FASTH3_ASCEND_SPARSITY=0.9` |
| BSA | `VLLM_OMNI_FASTH3_ASCEND_EXPERIMENT=bsa VLLM_OMNI_FASTH3_ASCEND_SPARSITY=0.8` |

Sparsity is in `[0, 1)`. BSA requires an explicit value. VSA uses the
checkpoint's target sparsity if omitted. Dense takes no sparsity value. The
fine attention precision and backend are set with `VLLM_OMNI_FASTH3_ASCEND_PRECISION`
and `VLLM_OMNI_FASTH3_ASCEND_BSA_BACKEND`. Explicit modes use the MindIE SD
`vsa_attention` API from revision `884ea0403ca3ca23d7341f4ec07ac9aa7c67ca69`
([MindIE SD PR #1065](https://gitcode.com/Ascend/MindIE-SD/pull/1065)).
The operator accepts matching BSND Q/K/V and a projected gate in VSA mode,
and returns a BSND tensor matching the unpadded query.

## Choose top-k

The four-step FastH3 adapter uses 64-token video blocks and keeps all prefix
blocks; see the [FastH3 VSA recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/FastVideo/FastH3.md#vsa-adapter-variants).
V2 also uses 64-token blocks, with top-k derived from 80% sparsity.
Omni uses logical 128-token blocks, 90% sparsity, and an independent 10%
budget for each reference-video region. Both full checkpoints reject a fixed
top-k override.

### Wan top-k behavior

At runtime the backend logs the sequence shape and derived block count:

```text
FASTVIDEO_VSA routing: seq_len=27280, dit_seq_shape=(31, 22, 40),
block_size=(4, 8, 8), num_blocks=120, topk=64, keep_ratio=53.3%,
checkpoint_mode=native, route=VSA
```

Use `num_blocks` as the upper bound when tuning top-k. Top-k is the number of
key/value blocks retained for each query block, not the number of tokens or
the total number of blocks processed by the layer.

- A smaller top-k increases sparsity and may reduce attention computation, but
  it can remove relevant blocks and reduce visual quality or temporal
  consistency. Routing and padding overhead can also make a smaller value
  slower for some shapes.
- A larger top-k retains more context and generally approaches dense-attention
  quality, but reduces the potential speedup and increases memory traffic.
- `topk > num_blocks` is invalid for the runtime shape and falls back to SDPA.
- For a native checkpoint, `topk == num_blocks` routes to SDPA because scoring
  every block provides no sparsity benefit.
- For a FastVideo DMD checkpoint, `topk == num_blocks` stays on the VSA
  all-block path so the checkpoint keeps its trained compensation semantics.

There is no universally optimal value. Resolution, frame count, GPU, kernel
version, and checkpoint all affect both quality and latency. Start from the
logged `num_blocks`, test several keep ratios on the target workload, and
compare output quality against the same checkpoint running dense attention.

## Checkpoint behavior

The backend does not expose a user-selectable gate mode. Wan checkpoints that
contain learned `to_gate_compress` weights use that projection automatically.
When those weights are absent, the unused projection is removed and VSA uses
the sparse branch without learned compensation.

FastVideo DMD checkpoints use their fixed distilled timestep schedule. Native
Wan checkpoints keep their normal scheduler and inference-step configuration;
selecting VSA does not turn a native checkpoint into a distilled model.

## Verify routing and fallback

Select `FASTVIDEO_VSA` explicitly. On [Ascend](#fasth3-on-ascend), FastH3 V2
and Omni use MindIE SD for VSA. With `block_sparse`, FlashAttention handles
steps and layers excluded by the schedule.

The FastVideo CUDA kernel requires the `fastvideo-kernel` package and supports
non-causal self-attention with equal query and key/value sequence lengths.
On the Wan route, unsupported shapes, masks, dtypes, active sequence parallelism
or kernel failures trigger a warning and a fallback to `TORCH_SDPA`.

The H3 route supports pure Ulysses and rejects ring or all-gather sequence
parallelism at startup. H3 propagates accelerator faults. FastH3 V2 and Omni
also propagate layout and kernel errors without retrying with dense attention.

On the Wan route, check the startup and first-forward logs:

- `route=VSA` means top-k block selection is active.
- `route=VSA_ALL_BLOCKS` means the FastVideo DMD checkpoint retained all
  blocks through the VSA kernel.
- `route=SDPA` or `FASTVIDEO_VSA falling back to SDPA: ...` means dense SDPA
  executed; the warning includes the reason.

For H3, check `FastH3 adapter active` at startup and
`FASTVIDEO_VSA H3 routing` during DiT execution, as described in the
[model recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/FastVideo/FastH3.md#vsa-adapter-variants).

The Wan route requires CUDA tensors in FP16 or BF16, 256-token blocks,
standard `head_size**-0.5` scaling, equal Q/K/V head counts, no attention mask,
and no active sequence-parallel context. The MiniMax-H3 route uses 64-token
`(4, 4, 4)` blocks and supports pure Ulysses. NPU paths do not execute the
FastVideo VSA CUDA kernel. FastH3 Omni uses `(4, 4, 8)` logical blocks instead;
see its recipe for the separate tile128 provider requirements.

On XPU, FastH3 uses the `xpu` provider automatically (`auto` resolves to it).
The provider executes through ARK's `block_sparse_sdpa` kernel:

```yaml
diffusion-attention-config:
  default:
    backend: FASTVIDEO_VSA
```

The XPU provider requires `auto-round-lib>=0.17.0` with
`auto_round_kernel.sparse_attention.block_sparse_sdpa`, BF16 inputs, and
head dimension 64 or 128. FastH3 (head dimension 128) prefers ARK's Q256
multirow path: each Q256 workgroup consumes four independent 64Q routing rows.
Omni's logical tile128 selection is split into two 64Q query rows and two 64K
key blocks; both query halves inherit the same selected 128-token K tiles. This
preserves FastH3 routing without a Q128 kernel. When the installed ARK build
does not expose Q256 multirow support the provider falls back to the Q64 kernel,
which is correct but slower. FastH3 tiles H3's padded latent grid, so partial
edge blocks are normal; ARK's per-K-block valid lengths
(`block_sparse_sdpa(k_block_valid=...)`) mask the zero-padded tail tokens before
softmax. Startup fails with an actionable error when the installed ARK build
cannot mask those tails, because the padded keys would otherwise change the
attention weights.

## ClusterVSA on SM120

For MiniMax-H3 with BF16 and head dimension 128, `auto` can select
ClusterVSA after resolving FlashInfer. This applies to eager execution on
SM120 with batch size 1, 56 local heads, 256–512 logical tile64 blocks,
1–8 dense prefix blocks and at most 64 video blocks kept per query.
Other shapes, graph capture, compilation with `torch.compile`, and SM121
keep the original automatic selection. To pin FlashInfer, use
`fastvideo_vsa_provider: flashinfer`.

To request ClusterVSA explicitly for tile64 or tile128, use:

```yaml
diffusion-attention-config:
  default:
    backend: FASTVIDEO_VSA
    fastvideo_vsa_provider: clustervsa
```

Keep the usual VSA installation. The first use builds the packaged CUDA
source with PyTorch, Ninja, a C++ compiler and a CUDA toolkit supporting
`sm_120a` (tested with CUDA 13.1). Allow time for the initial compilation.
If the build is unavailable, `auto` keeps FlashInfer. An explicit request
fails instead. ClusterVSA preserves logical selection and learned compression.
Different reduction orders can change BF16 rounding. To compare local
forward latency, peak memory and numerical error without model weights, run
`python -m tests.diffusion.attention.bench_cluster_vsa` from the checkout.

## Automatic provider selection

MiniMax-H3 defaults to `fastvideo_vsa_provider=auto`: supported BF16 inputs
use FlashInfer on SM120/SM121 when its kernels are installed, subject to
the [SM120 fast path](#clustervsa-on-sm120), otherwise FastVideo.
Wan continues to use FastVideo. Existing video API requests do not
need to change.

FastH3 Omni requires BF16 with logical tile128 routing. On SM8x and SM103, automatic
selection uses the portable Triton provider described above. Otherwise it uses
native FastVideo tile128 on SM100 and splits each already-selected block
into two FlashInfer compute blocks on SM120/SM121. Pooling, top-k and region
budgets remain logical tile128. Explicit provider selection is validated before
loading the Omni model; an unavailable provider never falls back to dense attention.

For native tile64 or tile128 through the public cuDNN BSA API, install
`uv pip install -e '.[cudnn-bsa]'` and set:

```yaml
diffusion-attention-config:
  default:
    backend: FASTVIDEO_VSA
    fastvideo_vsa_provider: cudnn
```

This provider accepts BF16 with head dimension 128 and explicit block routing,
as used by MiniMax-H3 and FastH3. It preserves the selected blocks and learned
compression; zero-length KV blocks are omitted from the active sparse indices.
cuDNN owns architecture dispatch, including native tile128 on SM120 and SM90.
The optional extra pins `nvidia-cudnn-frontend==1.31.0`; its
[BSA API](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/fe-oss-apis/bsa.md)
is experimental. The eight-GPU FastH3 profile selects this provider explicitly.
SM120 is tested locally; other cuDNN-supported architectures need full-model
qualification. Wan's implicit routing continues to use FastVideo.

For approximate Sage attention on SM120, select the precision explicitly:

```bash
--diffusion-attention-config '{"default":{"backend":"FASTVIDEO_VSA","fastvideo_vsa_precision":"sage","fastvideo_vsa_topk":64},"per_role":{"minimax_h3.token_refiner":{"backend":"TORCH_SDPA"}}}'
```

Sage uses QK INT8 / PV FP8 arithmetic and requires a FlashInfer build containing
[#5127](https://github.com/flashinfer-ai/flashinfer/pull/5127). The default
precision remains BF16. Unsupported Sage requests fail clearly.

The `vsa` extra supplies FastVideo; it does not install this optional FlashInfer
Sage API. Check the FlashInfer build in the serving environment before choosing
it explicitly:

```bash
python -c 'from flashinfer.cute_dsl.sparse.bsa_attn_sm120 import bsa_attn_sm120_blk64_fwd, bsa_attn_sm120_blk64_sage_fwd'
```

This checks API availability. Execution also requires the compatible GPU and
CUDA build described above. Provider and precision settings can be supplied in
either `diffusion_attention_config.default` or a `per_role` entry alongside
`backend: FASTVIDEO_VSA`. They do not change AdaLN weight placement; see
[H3 AdaLN offload](https://github.com/vllm-project/vllm-omni/blob/main/recipes/MiniMaxAI/MiniMax-H3.md#default-adaln-weight-offload)
for its separate SM120 default and overrides.

Set `fastvideo_vsa_provider` to `fastvideo`, `flashinfer`, `clustervsa`, `cudnn`, `triton`,
or `xpu` to choose a fixed provider. Explicit FlashInfer selection requires
compatible hardware and installed kernels. Logs show the selected provider and
precision. GPU testing covers SM120; the B70 ARK BF16 kernel and synthetic H3
routing are validated, with full-model qualification pending. SM121 BF16
support follows the upstream kernel requirements.
