# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2024, Jiarui Fang.
# Adapted from https://github.com/feifeibear/long-context-attention

import inspect
import logging
from collections.abc import Callable

import torch

from vllm_omni.platforms import current_omni_platform

logger = logging.getLogger(__name__)

# test if flash_attn (FA2) is available
try:
    import flash_attn  # noqa: F401
    from flash_attn.flash_attn_interface import _flash_attn_forward  # noqa: F401

    HAS_FLASH_ATTN = True
except (ImportError, ModuleNotFoundError):
    HAS_FLASH_ATTN = False

# vLLM's maintained FA2/FA3/FA4 dispatcher.
try:
    from vllm.vllm_flash_attn import flash_attn_varlen_func as vllm_flash_attn_varlen_func  # noqa: F401

    HAS_VLLM_FLASH_ATTN = True
except (ImportError, ModuleNotFoundError):
    HAS_VLLM_FLASH_ATTN = False


@torch.compiler.assume_constant_result
def bundled_flash_attn_version(device: torch.device) -> int | None:
    """Keep the worker's hardware probe outside the compiled Ring graph."""
    if not HAS_VLLM_FLASH_ATTN or device.type != "cuda":
        return None
    try:
        from vllm_omni.diffusion.attention.backends.utils.fa import resolve_vllm_flash_attn_version

        return resolve_vllm_flash_attn_version()
    except (ImportError, RuntimeError):
        return None


# Optional source-built FA3 fallback (forward only, no backward needed for inference).
# Note: FA3 high-level API may or may not return softmax_lse depending on version.
#       For Ring Attention which requires LSE, we fall back to low-level API if needed.
HAS_FA3 = False
fa3_fwd_func = None  # Low-level forward function (_flash_attn_forward)
fa3_attn_func = None  # High-level attention function (flash_attn_func)
# ``None`` means that the extension does not publish an architecture contract.
FA3_SUPPORTED_CUDA_MAJORS: frozenset[int] | None = None
HAS_PPU_FA3 = False
IS_PPU = current_omni_platform.is_ppu()


def _sail_fa3_forward(forward: Callable) -> Callable:
    """Validate the installed forward call and adapt tuple windows to Ring's split interface."""
    signature = inspect.signature(forward)
    if "window_size" not in signature.parameters:
        signature.bind(
            None, None, None, softmax_scale=None, causal=False, window_size_left=-1, window_size_right=-1, softcap=0.0
        )
        return forward

    # Ring only uses dense non-paged attention. Some SDK wrappers require
    # these unused arguments explicitly, while others omit them altogether.
    optional_names = (
        "k_new",
        "v_new",
        "qv",
        "out_" if "out_" in signature.parameters else "out",
        "cu_seqlens_q",
        "cu_seqlens_k",
        "cu_seqlens_k_new",
        "seqused_q",
        "seqused_k",
        "max_seqlen_q",
        "max_seqlen_k",
        "page_table",
        "kv_batch_idx",
        "leftpad_k",
        "rotary_cos",
        "rotary_sin",
        "seqlens_rotary",
        "q_descale",
        "k_descale",
        "v_descale",
    )
    accepts_kwargs = any(param.kind is inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
    optional_kwargs = dict.fromkeys(name for name in optional_names if accepts_kwargs or name in signature.parameters)
    signature.bind(
        q=None, k=None, v=None, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0, **optional_kwargs
    )

    def tuple_window_forward(q, k, v, *, softmax_scale, causal, window_size_left, window_size_right, softcap):
        return forward(
            q=q,
            k=k,
            v=v,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=(window_size_left, window_size_right),
            softcap=softcap,
            **optional_kwargs,
        )

    return tuple_window_forward


# FA4 detection. The CuTe API returns LSE directly, so it can participate in
# Ring Attention's numerically stable block-wise output accumulation.
HAS_FA4 = False
fa4_attn_func = None
try:
    from flash_attn.cute import flash_attn_func as _fa4_attn_func

    fa4_attn_func = _fa4_attn_func
    HAS_FA4 = True
except Exception:
    # Optional CuTe/CUTLASS/Quack components can be importable but
    # ABI-incompatible. Treat the whole optional backend as unavailable.
    pass

# Try flash_attn_interface first (from flash-attention source build)
try:
    from flash_attn_interface import _flash_attn_forward as _fa3_fwd_func
    from flash_attn_interface import flash_attn_func as _fa3_attn_func
except (ImportError, OSError, RuntimeError) as exc:
    if IS_PPU:
        logger.warning("SAIL Ring FA3 is unavailable. Check the SDK's flash-attn-3 package: %s", exc)
    elif not isinstance(exc, ImportError):
        raise
else:
    if IS_PPU:
        try:
            fa3_fwd_func = _sail_fa3_forward(_fa3_fwd_func)
        except (TypeError, ValueError, RuntimeError) as exc:
            logger.warning("SAIL Ring FA3 has an unsupported forward signature: %s", exc)
        else:
            HAS_PPU_FA3 = True
            logger.info("SAIL Ring FA3 is available")
    else:
        fa3_fwd_func = _fa3_fwd_func
        # The NVIDIA source build is for Hopper, even if it imports on Blackwell.
        FA3_SUPPORTED_CUDA_MAJORS = frozenset({9})
    if fa3_fwd_func is not None:
        fa3_attn_func = _fa3_attn_func
        HAS_FA3 = True

# Legacy aliases for backward compatibility
HAS_FLASH_ATTN_HOPPER = HAS_FA3
flash_attn_forward_hopper = fa3_fwd_func
flash3_attn_func = fa3_attn_func

try:
    from flashinfer.prefill import single_prefill_with_kv_cache  # noqa: F401

    HAS_FLASHINFER = True
except Exception as e:
    # flashinfer may raise RuntimeError at import-time for version/binary mismatches.
    HAS_FLASHINFER = False
    logger.warning("FlashInfer ring kernels are unavailable. Reason: %s", e)

try:
    import aiter  # noqa: F401
    from aiter import flash_attn_func as flash_attn_func_aiter  # noqa: F401

    HAS_AITER = True
except (ImportError, ModuleNotFoundError):
    HAS_AITER = False

try:
    import sageattention  # noqa: F401

    HAS_SAGE_ATTENTION = True
except (ImportError, ModuleNotFoundError):
    HAS_SAGE_ATTENTION = False

try:
    import spas_sage_attn  # noqa: F401

    HAS_SPARSE_SAGE_ATTENTION = True
except (ImportError, ModuleNotFoundError):
    HAS_SPARSE_SAGE_ATTENTION = False

try:
    import torch_npu  # noqa: F401

    HAS_NPU = True
except (ImportError, ModuleNotFoundError):
    HAS_NPU = False

# DeepSymm XE3 IPC ring attention. Probed on the `_C` symbol, not the module:
# a deep_symm built without DEEPSYMM_ENABLE_RING_ATTN=1 still imports
# deep_symm.ring_attn and only fails at the first call.
try:
    from deep_symm import _C as _deep_symm_C  # noqa: N811
    from deep_symm.ring_attn import ring_attn_ipc_forward  # noqa: F401

    HAS_DEEPSYMM_RING_ATTN = hasattr(_deep_symm_C, "ring_attn_ipc_get_handle")
    # precision="mxfp8" (SageAttention V2 MXFP8 ring): the kernel plus the ring
    # entry point that carries its fifth (V-mean) payload.
    import inspect as _inspect

    DEEPSYMM_RING_HAS_MXFP8 = (
        HAS_DEEPSYMM_RING_ATTN
        and any(hasattr(_deep_symm_C, name) for name in ("sage_v2_from_prepared", "attn_mxfp8_from_prepared"))
        and "value_mean" in _inspect.signature(ring_attn_ipc_forward).parameters
    )
except (ImportError, ModuleNotFoundError):
    HAS_DEEPSYMM_RING_ATTN = False
    DEEPSYMM_RING_HAS_MXFP8 = False

# deepklox SageAttention V3 Hybrid (Intel XPU / Xe3P). Probed on the `_C` symbol,
# not the module: the wheel gates each kernel individually, so a build without
# DEEPKLOX_SAGEATTN_V3_HYBRID=1 still imports and only fails at the first call.
HAS_KLOX_SAGE_V3 = False
HAS_KLOX_SAGE_V3_PREQUANT = False
# deepklox SageAttention V3 pure-MXFP4 (E2M1 QK^T + E2M1 PV), same split API.
HAS_KLOX_SAGE_V3_PURE = False
HAS_KLOX_SAGE_V3_PURE_PREQUANT = False
try:
    from deepklox import _C as _deepklox_C  # noqa: N811

    HAS_KLOX_SAGE_V3 = hasattr(_deepklox_C, "sageattn_v3_hybrid")
    # Split quantize/attend entry points: the ring quantizes Q/K/V once per
    # layer and rotates the packed MX bytes instead of re-quantizing per hop;
    # each block is merged into a running FP32 output inside the kernel
    # epilogue, which replaces update_out_and_lse on the ring.
    HAS_KLOX_SAGE_V3_PREQUANT = (
        HAS_KLOX_SAGE_V3
        and hasattr(_deepklox_C, "sageattn_v3_hybrid_quantize")
        and hasattr(_deepklox_C, "sageattn_v3_hybrid_prequant_accumulate")
    )
    HAS_KLOX_SAGE_V3_PURE = hasattr(_deepklox_C, "sageattn_v3")
    HAS_KLOX_SAGE_V3_PURE_PREQUANT = (
        HAS_KLOX_SAGE_V3_PURE
        and hasattr(_deepklox_C, "sageattn_v3_quantize")
        and hasattr(_deepklox_C, "sageattn_v3_prequant_accumulate")
    )
except (ImportError, ModuleNotFoundError):
    pass
