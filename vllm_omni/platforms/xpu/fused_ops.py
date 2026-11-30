# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""XPU fused operators for the diffusion ``act_quant`` fusion pass.

vLLM's XPU MXFP4/MXFP8 linear kernels quantize their BF16/FP16 input with
``torch.ops.vllm.xpu_mxfp{4,8}_quantize`` before the GEMM. When that input is
``silu(gate) * up``, vllm-xpu-kernels can quantize straight from the
``[M, 2F]`` gate/up tensor, so the ``[M, F]`` activation is never written and
re-read. The ops below wrap those kernels and return exactly what the
standalone quantizers return.
"""

from __future__ import annotations

import torch
from torch.library import Library
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_omni.diffusion.compilation.fusion_registry import ACT_SILU_AND_MUL, FusedOpSpec, FusionKey

MX_BLOCK_SIZE = 32
_EPS = 1e-10
_MXFP4_KERNEL = "silu_and_mul_per_token_group_quant_mxfp4"
_MXFP8_KERNEL = "silu_and_mul_per_block_quant"


def _has_op(namespace: str, name: str) -> bool:
    try:
        return hasattr(getattr(torch.ops, namespace), name)
    except (AttributeError, RuntimeError):
        return False


def _out_shapes(x: torch.Tensor) -> tuple[int, int]:
    return x.shape[0], x.shape[1] // 2


def _silu_mul_mxfp4_quant_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    m, f = _out_shapes(x)
    x_q = torch.empty((m, f // 2), dtype=torch.uint8, device=x.device)
    x_s = torch.empty((m, f // MX_BLOCK_SIZE), dtype=torch.float32, device=x.device)
    getattr(torch.ops._C, _MXFP4_KERNEL)(x, x_q, x_s, MX_BLOCK_SIZE, _EPS)
    return x_q.view(torch.float4_e2m1fn_x2), x_s.to(torch.float8_e8m0fnu)


def _silu_mul_mxfp4_quant_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, f = _out_shapes(x)
    return (
        x.new_empty((m, f // 2), dtype=torch.float4_e2m1fn_x2),
        x.new_empty((m, f // MX_BLOCK_SIZE), dtype=torch.float8_e8m0fnu),
    )


def _silu_mul_mxfp8_quant_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    m, f = _out_shapes(x)
    x_q = torch.empty((m, f), dtype=torch.float8_e4m3fn, device=x.device)
    x_s = torch.empty((m, f // MX_BLOCK_SIZE), dtype=torch.float32, device=x.device)
    # group_size=32 with scale_ue8m0=True selects the kernel's MX (power-of-two scale) path.
    getattr(torch.ops._C, _MXFP8_KERNEL)(x_q, x, x_s, MX_BLOCK_SIZE, None, False, True)
    return x_q, x_s.to(torch.float8_e8m0fnu)


def _silu_mul_mxfp8_quant_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, f = _out_shapes(x)
    return (
        x.new_empty((m, f), dtype=torch.float8_e4m3fn),
        x.new_empty((m, f // MX_BLOCK_SIZE), dtype=torch.float8_e8m0fnu),
    )


_OP_LIB = Library("vllm_omni", "FRAGMENT")
_FUSED_OPS = {
    "xpu_silu_mul_mxfp4_quant": (_silu_mul_mxfp4_quant_impl, _silu_mul_mxfp4_quant_fake),
    "xpu_silu_mul_mxfp8_quant": (_silu_mul_mxfp8_quant_impl, _silu_mul_mxfp8_quant_fake),
}
for _name, (_impl, _fake) in _FUSED_OPS.items():
    if not _has_op("vllm_omni", _name):
        direct_register_custom_op(
            op_name=_name,
            op_func=_impl,
            fake_impl=_fake,
            mutates_args=[],
            target_lib=_OP_LIB,
        )


def get_xpu_diffusion_fused_ops() -> dict[FusionKey, FusedOpSpec]:
    """Fused ops available with the installed vLLM / vllm-xpu-kernels build."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic, kMxfp8Dynamic

    specs: dict[FusionKey, FusedOpSpec] = {}
    if _has_op("vllm", "xpu_mxfp4_quantize") and _has_op("_C", _MXFP4_KERNEL):
        specs[FusionKey(ACT_SILU_AND_MUL, kMxfp4Dynamic)] = FusedOpSpec(
            quant_op=torch.ops.vllm.xpu_mxfp4_quantize.default,
            fused_op=torch.ops.vllm_omni.xpu_silu_mul_mxfp4_quant.default,
            group_size=MX_BLOCK_SIZE,
        )
    if _has_op("vllm", "xpu_mxfp8_quantize") and _has_op("_C", _MXFP8_KERNEL):
        specs[FusionKey(ACT_SILU_AND_MUL, kMxfp8Dynamic)] = FusedOpSpec(
            quant_op=torch.ops.vllm.xpu_mxfp8_quantize.default,
            fused_op=torch.ops.vllm_omni.xpu_silu_mul_mxfp8_quant.default,
            group_size=MX_BLOCK_SIZE,
            # vLLM calls ``xpu_mxfp8_quantize(x, dtype=None)``; the fused kernel emits e4m3 only.
            quant_extra_args=(None,),
        )
    return specs
