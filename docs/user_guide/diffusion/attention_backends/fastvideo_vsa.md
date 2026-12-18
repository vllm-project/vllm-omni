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
inputs on SM120/SM121 use FlashInfer when its tile64 API is available;
otherwise H3 uses FastVideo. The `vsa` extra installs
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

FastH3 V2 and Omni pin their sparsity policy in the checkpoint. For those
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

With `FASTVIDEO_VSA` selected, set these environment variables before starting
the server to choose how FastH3 video attention runs.

| Mode | Startup environment |
| --- | --- |
| Default NPU attention (SDPA) | Leave both variables unset. |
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

VSA is an explicitly selected backend. A request may name
`fastvideo_vsa_provider: auto`, `fastvideo`, `flashinfer`, `cudnn`, `triton`,
`xpu` or `npu`; `xpu` runs ARK on Intel GPUs, `npu` runs
`torch_npu.npu_block_sparse_attention` on Ascend, and the rest are CUDA
kernels. On Ascend, name `npu` to reach the 64-token MiniMax-H3 route described
in [Ascend NPU](#ascend-npu); `auto` there leaves routing to the MindIE SD path
or dense SDPA. The FastVideo provider requires the
`fastvideo-kernel` package and currently supports non-causal self-attention with
equal query and key/value sequence lengths. Unsupported shapes, masks,
dtypes, sequence-parallel execution, or kernel failures fall back to
`TORCH_SDPA` and emit a warning with the reason. On the Wan route, an active
sequence-parallel context is one of those fallbacks; the H3 route supports pure
Ulysses and rejects ring or all-gather sequence parallelism at startup.
H3 accelerator faults propagate instead of attempting dense recovery.
FastH3 V2 and Omni also propagate layout and kernel errors: these checkpoints
require their trained sparse policy and do not fall back to dense attention.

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
`(4, 4, 4)` blocks and supports pure Ulysses. Neither the XPU nor the Ascend NPU
route executes the FastVideo VSA CUDA kernel: each runs its own platform
operator, described below and in [Ascend NPU](#ascend-npu). FastH3 Omni uses
`(4, 4, 8)` logical blocks instead; see its recipe for the separate tile128
provider requirements.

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

### Ascend NPU

On Ascend the 64-token MiniMax-H3 route runs on
`torch_npu.npu_block_sparse_attention` with `fastvideo_vsa_provider: npu`.
Naming it is what reaches it, the same way `xpu` reaches the ARK route:
`auto` on an Ascend part resolves as it did before this route existed, so a
deployment that does not ask for this operator keeps the MindIE SD route or
dense SDPA and is never refused for lacking it. A deployment that does name
`npu` has its tile size and dtype resolved while the pipeline is built, so a
tile this operator cannot run is refused before the server accepts a request.
When the experiment is unset, every CUDA provider a request can name is
refused on Ascend. With it set, admission returns before any provider check,
so the MindIE SD route takes the request whatever provider was named. The operator takes query blocks of any size but
key blocks only in multiples of 128, so queries keep their 64-token tiles and
keys are paired: a query tile attends every tile it selected plus the neighbour
each one shares a 128-token key block with. The selection is therefore a
superset of the CUDA route's, never a subset, and the attention budget per
query is up to twice the configured one. Padded key rows are filled with a
valid key from their own 128-token block and padded value rows are zero; the
padded rows' contribution to the softmax denominator is then removed using the
log-sum-exp the operator returns.

**Scope: Atlas A3.** The operator is called with `inner_precise=0`, and which
precision modes a device accepts depends on its SoC version -- the 950 series
documents 4 as its only one -- so the operator being installed does not mean
the call will run. This route is measured on A3 and admits A3: another SoC
version is refused at startup, before any kernel launch, rather than left to
fail inside the operator. A device whose SoC version cannot be read is allowed
through with a warning.

Layers without a VSA gate (the token refiner) keep the dense path on this
platform, as they do on CUDA.

A 128-token layout is the in-tree operator's limit, not the platform's, so
which configurations work depends on what the deployment asks for:

- `fastvideo_vsa_provider: npu` runs the in-tree operator, which takes
  64-token tiles only. FastH3 Omni pins tile128, so naming this provider for
  it is rejected while the pipeline is built, before the server accepts a
  request, rather than served densely. The checkpoint pins `FASTVIDEO_VSA` and
  tile128, and its serving contract resolves the provider on the worker's
  device.
- `fastvideo_vsa_provider: auto` leaves the routing alone. A 128-token layout
  is admitted and runs on dense SDPA.
- With `VLLM_OMNI_FASTH3_ASCEND_EXPERIMENT` set, the MindIE SD route takes the
  request and serves tile128 in the mode that variable selects: `vsa` and
  `bsa` are sparse, while `dense` clears the sparsity and runs it dense. It
  wins over a named `npu` provider, both at startup and on the first forward.

So FastH3 Omni is supported on Ascend through the MindIE SD route; what the
in-tree 64-token operator cannot do is run its tile128 layout.

## Automatic provider selection

MiniMax-H3 defaults to `fastvideo_vsa_provider=auto`: supported BF16 inputs
use FlashInfer on SM120/SM121 when its kernels are installed, otherwise
FastVideo. Wan continues to use FastVideo. Existing video API requests do not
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

Set `fastvideo_vsa_provider` to `fastvideo`, `flashinfer`, `cudnn`, `triton`,
or `xpu` to choose a fixed provider. Explicit FlashInfer selection requires
compatible hardware and installed kernels. Logs show the selected provider and
precision. GPU testing covers SM120; the B70 ARK BF16 kernel and synthetic H3
routing are validated, with full-model qualification pending. SM121 BF16
support follows the upstream kernel requirements.
