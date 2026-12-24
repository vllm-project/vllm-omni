# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Which Intel XPU ring-attention kernel libraries this process has (deep_symm, deepklox)."""

# DeepSymm IPC ring attention (Intel XPU). Probed on the `_C` symbol, not the module:
# a deep_symm built without DEEPSYMM_ENABLE_RING_ATTN=1 still imports
# deep_symm.ring_attn and only fails at the first call.
# HAS_DEEP_SYMM: deep_symm is installed at all. Without it (and only then) the ring falls back to the deepklox
# Sage V3 ring: both libraries carry the pure-MXFP4 kernel names, so they never run in one process.
HAS_DEEP_SYMM = False
HAS_DEEPSYMM_RING_ATTN = False
DEEPSYMM_RING_HAS_MXFP8 = False
try:
    from deep_symm import _C as _deep_symm_C  # noqa: N811

    HAS_DEEP_SYMM = True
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
    pass

# deepklox SageAttention V3 Hybrid (Intel XPU). Probed on the `_C` symbol,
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
