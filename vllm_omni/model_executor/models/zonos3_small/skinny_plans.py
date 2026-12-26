# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hopper SM90 CuTe-DSL skinny-GEMM plans for Zonos3-Small BF16 linear shapes.

Registers Zonos3-Small's `(N, K)` shapes into vLLM's built-in
``SKINNY_GEMM_PLANS_BY_CAPABILITY[(9, 0)]`` so ``UnquantizedLinearMethod``
automatically dispatches small-M decode projections (``M <= 16``) through
``vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm``.
"""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)

_ZONOS3_SM90_RAW_PLANS: dict[tuple[int, int], dict[int, tuple[int, int, int, int]]] = {
    (9216, 2560): {
        1: (64, 4, 2, 8),
        2: (64, 2, 2, 8),
        3: (32, 2, 2, 8),
        4: (32, 4, 1, 8),
        5: (64, 2, 1, 8),
        6: (64, 4, 2, 8),
        7: (32, 2, 1, 8),
        8: (64, 4, 1, 8),
    },
    (2560, 3072): {
        1: (128, 4, 2, 8),
        2: (128, 4, 1, 8),
        3: (128, 4, 1, 8),
        4: (128, 4, 1, 8),
        5: (64, 2, 1, 8),
        6: (64, 2, 1, 8),
        7: (64, 2, 1, 8),
        8: (64, 4, 1, 8),
    },
    (2560, 4096): {
        1: (128, 4, 2, 8),
        2: (128, 4, 1, 8),
        3: (128, 4, 1, 8),
        4: (128, 4, 1, 8),
    },
    (10240, 2560): {
        1: (64, 4, 2, 8),
        2: (32, 2, 2, 8),
        3: (32, 4, 1, 8),
        4: (32, 4, 1, 8),
    },
    (2560, 5120): {
        1: (128, 4, 1, 8),
        2: (128, 4, 1, 8),
        3: (128, 4, 1, 8),
        4: (128, 4, 1, 8),
    },
    (40980, 2560): {
        1: (64, 2, 4, 8),
        2: (64, 2, 2, 8),
        3: (32, 4, 2, 8),
        4: (32, 2, 2, 8),
        **{m: (32, 4, 1, 8) for m in range(5, 9)},
    },
    (41088, 2560): {
        1: (64, 2, 4, 8),
        2: (64, 2, 2, 8),
        3: (32, 2, 2, 8),
        4: (32, 2, 2, 8),
        **{m: (32, 4, 1, 8) for m in range(5, 9)},
    },
}


def register_zonos3_sm90_skinny_gemm_plans() -> bool:
    """Register Zonos3-Small SM90 plans in vLLM's CuTe-DSL skinny-GEMM table if available."""
    try:
        from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
            SkinnyGemmConfig,
            shape_dynamic_skinny_gemm,
        )
        from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (
            SKINNY_GEMM_PLANS_BY_CAPABILITY,
        )
    except Exception:
        return False

    if not shape_dynamic_skinny_gemm.is_available():
        return False

    sm90_plans = SKINNY_GEMM_PLANS_BY_CAPABILITY.setdefault((9, 0), {})
    added = 0
    for (n, k), m_map in _ZONOS3_SM90_RAW_PLANS.items():
        if (n, k) in sm90_plans:
            continue
        sm90_plans[(n, k)] = {
            m: SkinnyGemmConfig(m, blk, out_per_blk, k_unroll=ku, vector_width=vw, static_k=k)
            for m, (blk, out_per_blk, ku, vw) in m_map.items()
        }
        added += 1
    if added:
        logger.info("Registered %d Zonos3-Small SM90 CuTe-DSL skinny-GEMM plans.", added)
    return True
