<!-- SPDX-License-Identifier: Apache-2.0 -->

# Notice: vendored DeCo-Attention kernels

This package is vendored third-party code. It is not original vLLM-Omni code.

- Source: NVIDIA/TensorRT-LLM pull request #22614 (DeCo-Attention).
- Upstream path: `tensorrt_llm/_torch/visual_gen/cute_dsl_kernels/blackwell/deco_attention`.
- License: Apache-2.0. Each file keeps its NVIDIA SPDX header and the line
  "Vendored from NVIDIA/TensorRT-LLM PR #22614".
- The upstream pull request is not merged. When it is merged, this package can import from
  TensorRT-LLM or follow the upstream version. The code examples in `README.md` show the
  upstream import path.

## Changes from upstream

1. `runtime.py`: the TensorRT-LLM logger import is replaced by a standard `logging` logger.
   The package then imports nothing from TensorRT-LLM.
   `runtime.py`, `inputs.py`: `torch.cuda.current_device()` is replaced by
   `torch.accelerator.current_device_index()` (vLLM-Omni bans the `torch.cuda` device API).
   The result is the same on CUDA.
2. Native GQA (grouped-query attention) in the `tcgen05` (SM100 family) kernels. The upstream
   kernels accept MHA only (`num_kv_heads == num_heads`). Cosmos3-Nano has 32 Q heads and 8 K/V
   heads. Without native GQA, the caller must expand K and V to 32 heads before each call.
   - `tcgen05/fp8pv/kernel.py`, `launch.py`, `prep.py`, `__init__.py`, `tcgen05/qk.py`: the FP8-PV
     attention reads K', V and the V means through a stride-0 group mode. Q head `h` reads K/V
     head `h // G`, where `G = num_heads // num_kv_heads`.
   - `tcgen05/prep/basis.py`: the preparation computes one basis per K/V group. The eigensolver
     CTA of K/V head `g` adds the Q Grams of the `G` Q heads of the group. Then it normalizes the
     Q Gram and the K Gram by their traces.
   - `tcgen05/prep/qk_pass.py`, `tcgen05/prep/encode.py`: K' and its scales are written over the
     K/V heads only. The encode pass remaps the K scale tiles.
   - `api.py`, `tcgen05/__init__.py`: the host API takes the number of K/V heads.
   - For MHA (`G == 1`), the output is bit-identical to the upstream kernels.
   - GQA calls do not accept `valid_seq_lens` yet.
   - The GQA path is validated on sm_100a (B200) only.
3. The `sm120` kernels are not changed. They accept MHA only.
