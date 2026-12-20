# Dense Attention Backends

Use these backends to run dense attention. Optional quantized or sparse modes
remain inactive unless they are explicitly configured. Start with
`TORCH_SDPA` for correctness comparisons, then benchmark the fastest compatible
kernel for your model, shape, and hardware.

For selection precedence and per-role configuration, see the
[attention backend overview](../attention_backends.md).

## `TORCH_SDPA`

`TORCH_SDPA` calls PyTorch `scaled_dot_product_attention` and lets PyTorch's
dispatcher choose the implementation. It is always available and is the most
conservative reference when validating another backend.

```bash
vllm-omni serve <model> --diffusion-attention-backend TORCH_SDPA
```

For Qwen-Image transformers, CUDA BF16 with `--enforce-eager` and the resolved
`TORCH_SDPA` backend also uses the Diffusers normalization and FP32 complex
rotary rounding order. Its dense text QKV projections use three GEMMs while
retaining packed checkpoint weights, tensor-parallel sharding, and LoRA routing.
Quantized projection methods and an explicitly configured batch-invariant GEMM
policy keep their existing dispatch. This reference path uses more kernel
launches than the fused path; benchmark it separately when choosing a backend.
Compiled execution, other attention backends, CPU, FP16, and ROCm retain the
existing fused or activation-dtype rotary paths.

## `FLASH_ATTN`

`FLASH_ATTN` uses the installed FlashAttention implementation. On Blackwell it
is FA4 only (`flash_attn.cute` / `vllm-omni[fa4]`). If FA4 is unavailable,
explicit `FLASH_ATTN` is rejected and automatic selection continues to another
compatible Blackwell backend. Hopper-only FA2/FA3 wheels are not used, even if
they import. On Hopper, Ada, and Ampere it is the preferred automatic route
when a compatible package is installed.

```bash
vllm-omni serve <model> --diffusion-attention-backend FLASH_ATTN
```

### FlashAttention 4 on Blackwell

Install the optional CUDA 13 extra:

```bash
pip install 'vllm-omni[fa4]'
```

The extra pins `4.0.0b33`. On Blackwell, `FLASH_ATTN` is FA4 only: Hopper-only FA2/FA3
wheels are not used, even if they import. If FA4 is missing, explicit
`FLASH_ATTN` is rejected and automatic selection continues to other
Blackwell backends.

## `TRTLLM_ATTN`

`TRTLLM_ATTN` runs FlashInfer's trtllm-gen FMHA kernels and is the platform
default on datacenter Blackwell for models that declare a compatible attention
path. Selected without a `quant` or `skip_softmax` block, it runs dense BF16
attention at FA4-level performance.

```bash
vllm serve <model> --omni \
  --diffusion-attention-backend TRTLLM_ATTN
```

See [TRTLLM Attention](trtllm.md) for its requirements and for the optional
SAGE quantization and Skip-Softmax modes.

## `CUDNN_ATTN`

`CUDNN_ATTN` pins PyTorch SDPA to `CUDNN_ATTENTION`. It is particularly useful
for mask-heavy DiTs and is automatically preferred on Blackwell when cuDNN
9.5 or newer is available and the higher-priority TRTLLM route is not
compatible.

For this checkout's vLLM 0.34 / Torch 2.14 CUDA environment, use the pinned
cuDNN 9.25.1 runtime in the [CUDA source installation instructions](../../../getting_started/installation/gpu.md).
The CUDA Docker and CI images configure that runtime at process startup.

```bash
vllm-omni serve <model> --diffusion-attention-backend CUDNN_ATTN
```

### Selected-block attention

Install the optional frontend with `uv pip install -e '.[cudnn-bsa]'`.
The cuDNN adapter executes the
[shared block selection](../../../design/feature/fa4_subblock_poc.md)
with equal query and KV block sizes and `implementation: auto`.

- **Hopper (SM90, including H100):** Supports MHA, MQA, and GQA with per-query-head
  selection. With the default 64×64 blocks, the query length must be a multiple
  of 64. For example, 128 query tokens are valid and 129 fail at the first
  forward. The final KV block may be partial.
- **Datacenter Blackwell (SM100/SM103):** With 64×64 blocks, cuDNN requires
  BF16 MHA with Q/K and V head dimensions of 128. This configuration was
  validated on GB300 (SM103) in eager and compiled execution.

See the [cuDNN frontend constraints](https://github.com/NVIDIA/cudnn-frontend/blob/v1.31.0/python/cudnn/block_sparse_attention/api.py#L203-L230)
for other block sizes and GPU architectures. For Cosmos3, check the query token
count for your request geometry before selecting this backend. Pass the
following configuration to `--diffusion-attention-config`:

```json
{
  "default": {"backend": "FLASH_ATTN"},
  "per_role": {
    "cosmos3.gen": {
      "name": "block_sparse",
      "config": {"backend": {"require": "CUDNN_ATTN", "implementation": "auto"}}
    }
  }
}
```

### LTX-2.0 limitation

LTX-2 audio attention has a symbolic head dimension during `torch.compile`
tracing. The cuDNN SDPA selector rejects that symbolic dimension and Dynamo
aborts compilation. This is tracked in
[issue #3121](https://github.com/vllm-project/vllm-omni/issues/3121).

Use `FLASHINFER_ATTN` or `TORCH_SDPA` as a workaround:

```bash
DIFFUSION_ATTENTION_BACKEND=FLASHINFER_ATTN \
  python examples/offline_inference/text_to_video/text_to_video.py \
  --model Lightricks/LTX-2 ...
```

## `FLASHINFER_ATTN`

`FLASHINFER_ATTN` uses FlashInfer's batch-prefill wrapper. It is an explicit
option on CUDA platforms and an automatic Blackwell fallback when FlashInfer
is installed but cuDNN is too old for `CUDNN_ATTN`.

On SM 10.x/11.x Blackwell, `auto` resolves to FlashInfer cute-dsl, which cannot
run a nontrivial custom mask; SM 12.x resolves to `fa2`, Hopper to `fa3`. Automatic selection may fall back to SDPA for those
masks. An explicit `FLASHINFER_ATTN` selection does not: sequence-parallel
auto-padding that would create a padding mask is rejected at capability
preflight. Use `TORCH_SDPA`, pin `quant.flashinfer_backend` to `fa2`/`fa3`
where those kernels exist, or choose a mask-capable backend.

```bash
vllm-omni serve <model> --diffusion-attention-backend FLASHINFER_ATTN
```

### FlashInfer selected-block attention

FlashInfer can execute the [shared block selection](../../../design/feature/fa4_subblock_poc.md)
for MHA with equal Q/K/V head dimensions. GQA and MQA are unsupported.
The sparse adapter passes `implementation` to FlashInfer's
`VariableBlockSparseAttentionWrapper` and allocates a 128 MiB workspace per call.

For MiniMax H3, pass this JSON to `--diffusion-attention-config` to select
FlashInfer for the DiT and keep token refinement dense:

```json
{
  "default": {"backend": "FLASH_ATTN"},
  "per_role": {
    "minimax_h3.dit": {
      "name": "block_sparse",
      "config": {"backend": {"require": "FLASHINFER_ATTN", "implementation": "auto"}}
    }
  }
}
```

### FlashInfer quantized attention

The backend accepts an `AttentionSpec.quant` block. For QK16/V8, keep Q and K
in FP16 or BF16 and use FP8 E4M3 for V:

```python
from vllm_omni.diffusion.data import (
    AttentionConfig,
    AttentionSpec,
    AttnQuantSpec,
    OmniDiffusionConfig,
)

config = OmniDiffusionConfig(
    diffusion_attention_config=AttentionConfig(
        default=AttentionSpec(
            backend="FLASHINFER_ATTN",
            quant=AttnQuantSpec(
                dtype_qk="bfloat16",
                dtype_vo="fp8_e4m3",
            ),
        ),
    ),
    ...,
)
```

`dtype_qk` controls Q and K; `dtype_vo` controls V. Mixed-dtype
configurations require FlashInfer 0.6.16rc1 or newer. The shared quantization
schema is also consumed by TRTLLM, but each backend validates its own allowed
fields and values; see [TRTLLM SAGE quantization](trtllm.md#sage-quantization).


## Opt-in joint Q/K preparation on Ascend

`VLLM_OMNI_NPU_JOINT_QK_ROPE=1` selects an experimental single-launch Q/K
RMSNorm plus half-split RoPE implementation for the packed QKV entry point.
It runs before the optional Eagle provider, so the MiniMax-H3 caller can reach
it even when MindIE-SD is installed. Requests for partitioned Eagle outputs
keep the existing provider so the head-partition layout is preserved. The
default is 0 and preserves the existing Eagle/native route. It changes Q/K preparation only, not attention selection,
masking, V, token counts or dense attention computation.

The contract is BF16 Q/K and weights, 128 head dimensions, 96 rotary dimensions,
and a BF16 packed table. Q and K may have different head counts and noncontiguous
packed row/head strides; inner strides must be 1.
The opt-in workload limit is 128–4096 tokens with at most 1792 programs
(`ceil(tokens / 32) * max(q_heads, k_heads)`). On Ascend A3, this range
preserves the launch-overhead savings across the measured head configurations;
larger workloads continue through the original provider.
Storage spans and rounded tail-tile index arithmetic must fit the supported
integer range. Short sequences, FP32 tables and unsupported layouts decline
before launch and use the original provider. A launch/device error propagates;
it is not retried through a different implementation.

The kernel shares table reads across Q/K within each program. Token count,
head counts, table stride and Q/K strides are runtime arguments marked
`do_not_specialize`; this avoids baking exact token counts into this kernel's
signature. The backend can still compile for other changing properties.
Variance uses all 128 FP32 values, normalized values round to BF16 before
rotation, and the 32 nonrotary dimensions retain those normalized values.
This differs from independent per-tensor Q/K fusion and does not introduce a
new attention-layout or FIAS path.

Hardware validation requires a compatible A2/A3 TorchNPU and Triton-Ascend stack.
From an installed development checkout, run the A3 correctness cases:

```bash
python -m pytest tests/platforms/npu/test_joint_qk_rope.py -q -m npu
```

To compare the actual packed provider with the opt-in path, including Q/K
allocation and preparation, use the balanced original/joint/joint/original
measurement. Both variants are warmed outside the event interval:

```bash
python benchmarks/diffusion/benchmark_npu_joint_qk_rope.py --tokens 4096 16464 16528 --heads 28 --kv-heads 28 --repeats 20
```

The benchmark first compares both outputs with `atol=rtol=1e-2`, then prints
all four event measurements. These are local BF16 diagnostic tolerances, not a
model-quality threshold. No speedup, compiler resource use, exact equality,
A2/A3 device pass or model CLIP/PSNR result is asserted by this change.
