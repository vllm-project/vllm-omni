# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""XPU ring attention: which kernel, and the arguments only it takes.

``RingParallelAttention.run_attention`` asks ``current_omni_platform.get_ring_attention_impl``
once per call; on XPU that is ``get_xpu_ring_attention_impl`` below. None keeps the generic
selection (FA4/FA3/AITER on CUDA/ROCm, the SDPA ring on XPU) unchanged.

Only on Xe3P. Other XPU devices keep the generic ring and reject the types below.

Selectable with ``VLLM_OMNI_RING_ATTN_TYPE``:

* ``sycl_tla`` -- DeepSymm IPC ring attention (``deep_symm.ring_attn``).
  Also the default when deep_symm is built with ring attention.
  ``VLLM_OMNI_DEEPSYMM_RING_PRECISION`` picks its precision.
* ``klox_sage_v3_hybrid`` -- deepklox SageAttention V3 Hybrid on Intel XPU
  (MXFP4 E2M1 QK^T + MXFP8 E4M3 P/V).
* ``klox_sage_v3_pure`` -- deepklox SageAttention V3 pure-MXFP4 on Intel XPU
  (MXFP4 E2M1 QK^T + MXFP4 E2M1 P/V, D=128).

A generic ring type (``fa``, ``torch``, ...) returns None, i.e. "not an XPU kernel, use the
generic selection". On XPU that lands on the SDPA ring: a ring block kernel has to
return an LSE to merge partial outputs, and the XPU flash-attn op that
``utils/fa.py`` binds (``xpu_ops.flash_attn_varlen_func``) returns none, so
``flash_attn`` cannot be a ring kernel here however it is requested.

Without the DeepSymm ring kernel (a deep_symm built without
``DEEPSYMM_ENABLE_RING_ATTN=1``, or no deep_symm at all) ``sycl_tla`` -- requested
or defaulted -- also returns None instead of raising, and the generic ring's K/V
transport defaults to ``auto`` (``VLLM_OMNI_RING_COMM_TRANSPORT``, honoured if
already set): DeepSymm's copy-engine relay (``ipc_ce``) when available, else
``xccl`` ``batch_isend_irecv``. The relay is built into the same deep_symm wheels
as the ring kernel, so a build without the kernel uses ``xccl``; build deep_symm
with ring attention instead.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.ring.ring_selector import AttnType
from vllm_omni.platforms.xpu import utils as xpu_utils
from vllm_omni.platforms.xpu.attention.ring.probes import DEEPSYMM_RING_HAS_MXFP8, HAS_DEEPSYMM_RING_ATTN
from vllm_omni.platforms.xpu.attention.ring.ring_attn import (
    _RING_ATTN_TYPE_ENV,
    _SAGE_V3_RING_PREQUANT_ENV,
    XPURingAttnType,
    _sage_v3_ring_prequant_enabled,
    xpu_ring_attn_func,
)
from vllm_omni.platforms.xpu.distributed.ring_pull_comm import RING_COMM_TRANSPORT_ENV, TRANSPORT_AUTO

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.distributed.group_coordinator import SequenceParallelGroupCoordinator

logger = init_logger(__name__)

# DeepSymm ring precision for the sycl_tla kernel: bf16, fp8 (per-tensor E4M3),
# fp8_mixed (MXFP4 Q/K + MXFP8 P/V), mxfp4 or mxfp8 (SageAttention V2 MXFP8).
# Unset: derived from kv_cache_dtype.
_DEEPSYMM_RING_PRECISION_ENV = "VLLM_OMNI_DEEPSYMM_RING_PRECISION"

# The block kernels this module dispatches. Everything else falls through.
_XPU_RING_ATTN_TYPES = (
    XPURingAttnType.SYCL_TLA,
    XPURingAttnType.KLOX_SAGE_V3_HYBRID,
    XPURingAttnType.KLOX_SAGE_V3_PURE,
)
_KLOX_SAGE_V3_TYPES = (XPURingAttnType.KLOX_SAGE_V3_HYBRID, XPURingAttnType.KLOX_SAGE_V3_PURE)

# The single-card SAGE_ATTN_3 backend's quality exception, honoured under ring
# too: these transformer blocks leave the sage v3 ring for the BF16 SYCL/TLA
# ring, the ring counterpart of the flash fallback those blocks get on one card.
# Same variable name so a sage v3 recipe means the same thing with and without SP.
_SAGE_FORCE_FLASH_BLOCKS = frozenset(
    int(block) for block in os.environ.get("SAGE_ATTN_FORCE_SDPA_BLOCKS", "").split(",") if block.strip()
)
# SAGE_ATTN_FALLBACK=mxfp8 is the single-card backend's SageAttention V2 MXFP8 choice for
# those blocks (sage_attn3.py). Under ring the DeepSymm ring runs them at precision
# "mxfp8" (SageAttention V2 MXFP8) instead of BF16. Any other value
# (flash / sdpa / unset) keeps the BF16 ring, which is what flash or SDPA compute.
_SAGE_FORCE_BLOCK_PRECISION = "mxfp8" if os.environ.get("SAGE_ATTN_FALLBACK", "").strip().lower() == "mxfp8" else None


def resolve_ring_attn_type() -> XPURingAttnType | AttnType | None:
    """``VLLM_OMNI_RING_ATTN_TYPE`` as an XPU or generic ring type, or None if it is unset.

    Read here rather than in ``ring_flash_attn_func`` because the ring strategy
    always passes an explicit ``attn_type``, so the env var that function
    consults never applies on the serve path. An env var also needs no plumbing
    through the config chain and reaches the *spawned* diffusion workers, which
    inherit os.environ.

    An unknown name raises (``AttnType.from_string``) instead of silently
    autoselecting a different kernel. This runs per attention call, not in
    ``Attention.__init__``, where a ``try/except Exception`` would turn a typo
    into a silent fallback to non-ring attention.
    """
    requested = os.environ.get(_RING_ATTN_TYPE_ENV)
    if requested is None or not requested.strip():
        return None
    requested = requested.strip().lower()
    return XPURingAttnType.from_string(requested) or AttnType.from_string(requested)


def _fall_back_without_deepsymm_ring(requested: bool) -> None:
    """The DeepSymm ring kernel is not built: keep the ring usable without it.

    Returning None from the selector sends the call down the generic ring loop
    (SDPA block kernel on XPU), whose K/V hops go through ``RingComm``. That loop
    is only fast with an IPC transport, so ``auto`` (``ipc_ce``, else ``xccl``)
    becomes the default here; an explicit ``VLLM_OMNI_RING_COMM_TRANSPORT`` is left
    alone. Said once
    per process, as a warning when ``sycl_tla`` was asked for by name, because
    that run will not have the kernel (nor the MX precision) its recipe names.
    """
    transport = os.environ.get(RING_COMM_TRANSPORT_ENV, "").strip()
    if not transport:
        os.environ[RING_COMM_TRANSPORT_ENV] = TRANSPORT_AUTO
        transport = TRANSPORT_AUTO
    message = (
        "DeepSymm ring attention is not available (deep_symm._C has no ring_attn_ipc_get_handle: "
        "deep_symm missing or built without DEEPSYMM_ENABLE_RING_ATTN=1); ring attention falls back "
        "to the generic ring with %s=%s."
    )
    if requested:
        logger.warning_once(
            f"{_RING_ATTN_TYPE_ENV}=sycl_tla was requested, but " + message, RING_COMM_TRANSPORT_ENV, transport
        )
    else:
        logger.info_once(message, RING_COMM_TRANSPORT_ENV, transport)


def _valid_kv_lens_from_padding(orig_seq_len: int, block_len: int, ring_world_size: int) -> list[int]:
    valid_kv_lens = [
        max(0, min(orig_seq_len - ring_rank * block_len, block_len)) for ring_rank in range(ring_world_size)
    ]
    if any(valid_kv_len == 0 for valid_kv_len in valid_kv_lens):
        raise ValueError(
            "DeepSymm ring attention does not support an empty local K/V shard; "
            "sequence length must provide at least one token per ring rank."
        )
    return valid_kv_lens


def select_xpu_ring_attn_kwargs(
    key: torch.Tensor,
    attn_metadata: AttentionMetadata | None,
    sp_group: SequenceParallelGroupCoordinator,
    layer_idx: int | None = None,
) -> dict[str, Any] | None:
    """``ring_flash_attn_func`` kwargs for an XPU block kernel, else None.

    None means "no XPU kernel applies", so the caller keeps its generic
    selection. The returned dict always carries ``attn_type`` and the joint
    tensors, plus the arguments only the chosen kernel accepts.
    """
    attn_type = resolve_ring_attn_type()
    if not xpu_utils.is_xe3p():
        # Without the DeepSymm / deepklox ring kernels (Xe2 and older) the existing generic ring
        # (SDPA block kernel, RingComm) stays untouched: no DeepSymm default, no transport probe.
        # Naming one of those kernels here is a configuration error, not a silent fallback.
        if attn_type in _XPU_RING_ATTN_TYPES:
            raise ValueError(
                f"{_RING_ATTN_TYPE_ENV}={attn_type.value} needs an Intel Xe3P GPU (DeepSymm / deepklox "
                "ring kernels); this device is not Xe3P. Unset it to use the default ring attention."
            )
        return None
    if attn_type is None:
        # Same default as before: the DeepSymm ring whenever deep_symm is built with it.
        attn_type = XPURingAttnType.SYCL_TLA if HAS_DEEPSYMM_RING_ATTN else None
        if attn_type is None:
            _fall_back_without_deepsymm_ring(requested=False)
    elif attn_type == XPURingAttnType.SYCL_TLA and not HAS_DEEPSYMM_RING_ATTN:
        _fall_back_without_deepsymm_ring(requested=True)
        return None
    if attn_type not in _XPU_RING_ATTN_TYPES:
        return None
    forced = layer_idx in _SAGE_FORCE_FLASH_BLOCKS and attn_type in _XPU_RING_ATTN_TYPES
    forced_label = _SAGE_FORCE_BLOCK_PRECISION or "BF16"
    if forced and _SAGE_FORCE_BLOCK_PRECISION == "mxfp8" and not DEEPSYMM_RING_HAS_MXFP8:
        # Same contract as the single-card SAGE_ATTN_FALLBACK=mxfp8: a missing kernel is
        # fatal, never a silent downgrade to BF16.
        raise RuntimeError(
            "SAGE_ATTN_FALLBACK=mxfp8 under ring needs the DeepSymm ring with precision='mxfp8' "
            "(SageAttention V2 MXFP8); the installed deep_symm "
            + ("has no ring attention." if not HAS_DEEPSYMM_RING_ATTN else "predates it.")
        )
    if forced and attn_type in _KLOX_SAGE_V3_TYPES:
        if not HAS_DEEPSYMM_RING_ATTN:
            raise RuntimeError(
                f"SAGE_ATTN_FORCE_SDPA_BLOCKS names block {layer_idx}, but its ring fallback, the "
                "DeepSymm ring kernel, is not built."
            )
        logger.info_once(
            "Sage v3 ring: blocks %s use the %s DeepSymm ring (SAGE_ATTN_FORCE_SDPA_BLOCKS).",
            ",".join(map(str, sorted(_SAGE_FORCE_FLASH_BLOCKS))),
            forced_label,
        )
        attn_type = XPURingAttnType.SYCL_TLA
    elif forced:
        # The DeepSymm ring itself is the block kernel: a forced block keeps it but runs
        # at BF16 (or SAGE_ATTN_FALLBACK=mxfp8) instead of the ring's MX / FP8 precision.
        logger.info_once(
            "DeepSymm ring: blocks %s run at %s (SAGE_ATTN_FORCE_SDPA_BLOCKS).",
            ",".join(map(str, sorted(_SAGE_FORCE_FLASH_BLOCKS))),
            forced_label,
        )

    joint_key, joint_value = None, None
    joint_strategy = "front"
    precision = None
    valid_kv_length = None
    if attn_metadata is not None:
        joint_key = attn_metadata.joint_key
        joint_value = attn_metadata.joint_value
        if attn_metadata.joint_strategy is not None:
            joint_strategy = attn_metadata.joint_strategy
        valid_kv_length = attn_metadata.extra.get("valid_kv_length")

    kwargs: dict[str, Any] = {
        "attn_type": attn_type,
        "joint_tensor_key": joint_key,
        "joint_tensor_value": joint_value,
        "joint_strategy": joint_strategy,
    }

    from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available

    padding_size = 0
    orig_seq_len = None
    if is_forward_context_available():
        forward_ctx = get_forward_context()
        orig_seq_len = forward_ctx.sp_original_seq_len
        padding_size = forward_ctx.sp_padding_size or 0

    if attn_type == XPURingAttnType.SYCL_TLA:
        valid_kv_lens = None
        if valid_kv_length is not None:
            # Same source as the FA/SDPA ring paths in RingParallelAttention: the
            # model's packed-sequence valid prefix published in attn_metadata takes
            # precedence, so both ring implementations trim the circulated K/V
            # blocks from one and the same global valid length.
            valid_kv_lens = _valid_kv_lens_from_padding(valid_kv_length, key.shape[1], sp_group.ring_world_size)
        elif orig_seq_len is not None and padding_size > 0:
            valid_kv_lens = _valid_kv_lens_from_padding(orig_seq_len, key.shape[1], sp_group.ring_world_size)
        # The env override reaches the MX precisions, which no kv_cache_dtype maps to.
        # It applies to every block and step, so the kv-cache skip layers/steps do
        # not apply under it; only a SAGE_ATTN_FORCE_SDPA_BLOCKS block stays BF16.
        precision = os.environ.get(_DEEPSYMM_RING_PRECISION_ENV, "").strip().lower() or precision
        # A forced block is a precision exception, so it never takes the FP8 K/V:
        # BF16 (None), or SageAttention V2 MXFP8 under SAGE_ATTN_FALLBACK=mxfp8.
        kwargs["sycl_tla_precision"] = _SAGE_FORCE_BLOCK_PRECISION if forced else precision
        kwargs["valid_kv_lens"] = valid_kv_lens
        return kwargs

    # KLOX_SAGE_V3_HYBRID / KLOX_SAGE_V3_PURE. The tail of a padded sequence (sequence-parallel
    # padding or the model's packed valid prefix) must not be attended to as content. The
    # prequantized ring masks it per block (kv_seq_len of the accumulate kernel); the
    # generic loop's block kernel cannot, so without prequant this fails instead of
    # returning wrong pixels.
    total_kv_len = key.shape[1] * sp_group.ring_world_size
    global_valid = valid_kv_length
    if global_valid is None and padding_size and orig_seq_len is not None:
        global_valid = orig_seq_len
    if global_valid is not None and global_valid < total_kv_len:
        pure = attn_type == XPURingAttnType.KLOX_SAGE_V3_PURE
        if joint_key is not None or not _sage_v3_ring_prequant_enabled(pure=pure):
            raise ValueError(
                f"{_RING_ATTN_TYPE_ENV}={attn_type.value} cannot mask the padded K/V tail "
                f"(valid_kv_length={global_valid} < global K/V length {total_kv_len}) without the prequantized ring "
                f"({_SAGE_V3_RING_PREQUANT_ENV}=1 and a deepklox with the split V3 entry points, no joint "
                "tensors). Use sycl_tla, or a sequence length divisible by the ring degree."
            )
        _valid_kv_lens_from_padding(global_valid, key.shape[1], sp_group.ring_world_size)  # every rank needs a token
        kwargs["valid_kv_length"] = global_valid
    if attn_type == XPURingAttnType.KLOX_SAGE_V3_PURE:
        logger.info_once("Ring attention block kernel: deepklox SageAttention V3 pure-MXFP4 (MXFP4 QK^T + MXFP4 PV)")
    else:
        logger.info_once("Ring attention block kernel: deepklox SageAttention V3 Hybrid (MXFP4 QK^T + MXFP8 E4M3 PV)")
    return kwargs


def get_xpu_ring_attention_impl(
    key: torch.Tensor,
    attn_metadata: AttentionMetadata | None,
    sp_group: SequenceParallelGroupCoordinator,
    layer_idx: int | None = None,
) -> Callable[..., torch.Tensor] | None:
    """``xpu_ring_attn_func`` bound to this call's kernel arguments, or None for the generic ring."""
    if key.device.type != "xpu":
        return None
    kwargs = select_xpu_ring_attn_kwargs(key, attn_metadata, sp_group, layer_idx)
    if kwargs is None:
        return None
    return functools.partial(xpu_ring_attn_func, **kwargs)
