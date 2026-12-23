# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""XPU ring attention: which kernel, and the arguments only it takes.

``RingParallelAttention.run_attention`` asks ``current_omni_platform.get_ring_attention_impl``
once per call; on XPU that is ``get_xpu_ring_attention_impl`` below. None keeps the generic
selection (FA4/FA3/AITER on CUDA/ROCm, the SDPA ring on XPU) unchanged.

Only on Xe3P. Other XPU devices keep the generic ring.

``SAGE_ATTN_PRECISION`` (``attention/precision.py``) picks the precision; the kernel follows from what is
installed:

* ``sycl_tla`` -- DeepSymm IPC ring attention (``deep_symm.ring_attn``) whenever deep_symm is built with
  ring attention: at ``fp8_mixed`` (``mxfp_hybrid``), ``mxfp4`` or ``mxfp8``, or BF16 when
  ``SAGE_ATTN_PRECISION`` is unset.
* ``klox_sage_v3_hybrid`` / ``klox_sage_v3_pure`` -- the deepklox SageAttention V3 ring
  (``mxfp_hybrid`` / ``mxfp4``), only when deep_symm is not installed at all: deepklox and
  deep_symm both carry the pure-MXFP4 kernel names, so the two never run in one process.
* None otherwise: the generic selection, on XPU the SDPA ring. A ring block kernel has to
  return an LSE to merge partial outputs, and the XPU flash-attn op that
  ``utils/fa.py`` binds (``xpu_ops.flash_attn_varlen_func``) returns none, so
  ``flash_attn`` cannot be a ring kernel here.

Without the DeepSymm ring kernel the generic ring's K/V transport defaults to ``auto``
(``VLLM_OMNI_RING_COMM_TRANSPORT``, honoured if already set): DeepSymm's copy-engine relay
(``ipc_ce``) when available, else ``xccl`` ``batch_isend_irecv``. The relay is built into the
same deep_symm wheels as the ring kernel, so a build without the kernel uses ``xccl``; build
deep_symm with ring attention instead.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger

from vllm_omni.platforms.xpu import utils as xpu_utils
from vllm_omni.platforms.xpu.attention.precision import (
    SAGE_ATTN_PRECISION_ENV,
    XPUSagePrecision,
    forced_blocks,
    sage_attn_precision,
)
from vllm_omni.platforms.xpu.attention.ring.probes import (
    DEEPSYMM_RING_HAS_MXFP8,
    HAS_DEEP_SYMM,
    HAS_DEEPSYMM_RING_ATTN,
    HAS_KLOX_SAGE_V3,
    HAS_KLOX_SAGE_V3_PURE,
)
from vllm_omni.platforms.xpu.attention.ring.ring_attn import (
    XPURingAttnType,
    _sage_v3_ring_prequant_enabled,
    xpu_ring_attn_func,
)
from vllm_omni.platforms.xpu.distributed.ring_pull_comm import RING_COMM_TRANSPORT_ENV, TRANSPORT_AUTO

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.distributed.group_coordinator import SequenceParallelGroupCoordinator

logger = init_logger(__name__)

# The single-card SAGE_ATTN_3 backend's quality exception, honoured under ring
# too: these transformer blocks run on the DeepSymm ring at the forced-block precision
# of SAGE_ATTN_PRECISION (BF16, the ring counterpart of the flash fallback those blocks
# get on one card, or SageAttention V2 MXFP8), or on the generic BF16 SDPA ring without it.
# Same variable so a sage v3 recipe means the same thing with and without SP.
_SAGE_FORCE_FLASH_BLOCKS = forced_blocks()


def resolve_ring_attn_type(precision: XPUSagePrecision | None = None) -> XPURingAttnType | None:
    """The XPU ring kernel for ``SAGE_ATTN_PRECISION`` and the installed libraries, or None for the generic ring.

    Read per call rather than in ``Attention.__init__``, from the environment the *spawned*
    diffusion workers inherit; an unknown value raises (``parse_sage_attn_precision``)
    instead of silently autoselecting a different kernel.
    """
    precision = precision or sage_attn_precision()
    if HAS_DEEPSYMM_RING_ATTN:
        return XPURingAttnType.SYCL_TLA
    if HAS_DEEP_SYMM:
        return None
    if precision.klox_ring == "pure" and HAS_KLOX_SAGE_V3_PURE:
        return XPURingAttnType.KLOX_SAGE_V3_PURE
    if precision.klox_ring == "hybrid" and HAS_KLOX_SAGE_V3:
        return XPURingAttnType.KLOX_SAGE_V3_HYBRID
    return None


def _fall_back_without_deepsymm_ring(requested: bool) -> None:
    """The DeepSymm ring kernel is not built: keep the ring usable without it.

    Returning None from the selector sends the call down the generic ring loop
    (SDPA block kernel on XPU), whose K/V hops go through ``RingComm``. That loop
    is only fast with an IPC transport, so ``auto`` (``ipc_ce``, else ``xccl``)
    becomes the default here; an explicit ``VLLM_OMNI_RING_COMM_TRANSPORT`` is left
    alone. Said once
    per process, as a warning when ``SAGE_ATTN_PRECISION`` is set, because that run will
    not have the kernel (nor the MX precision) its recipe names.
    """
    transport = os.environ.get(RING_COMM_TRANSPORT_ENV, "").strip()
    if not transport:
        os.environ[RING_COMM_TRANSPORT_ENV] = TRANSPORT_AUTO
        transport = TRANSPORT_AUTO
    message = (
        "DeepSymm ring attention is not available (deep_symm._C has no ring_attn_ipc_get_handle: "
        "deep_symm missing or built without DEEPSYMM_ENABLE_RING_ATTN=1) and no matching deepklox Sage V3 "
        "ring applies; ring attention falls back to the generic BF16 SDPA ring with %s=%s."
    )
    if requested:
        logger.warning_once(
            f"{SAGE_ATTN_PRECISION_ENV} is set, but " + message,
            RING_COMM_TRANSPORT_ENV,
            transport,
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
    if not xpu_utils.is_xe3p():
        # Without the DeepSymm / deepklox ring kernels (Xe2 and older) the existing generic ring
        # (SDPA block kernel, RingComm) stays untouched: no DeepSymm default, no transport probe.
        precision = sage_attn_precision()
        if precision.explicit:
            logger.warning_once(
                "%s=%s: the Intel XPU ring kernels (DeepSymm / deepklox) need Xe3P; this device is not Xe3P, "
                "so ring attention uses the generic SDPA ring.",
                SAGE_ATTN_PRECISION_ENV,
                precision.value,
            )
        return None
    precision = sage_attn_precision()
    forced = layer_idx in _SAGE_FORCE_FLASH_BLOCKS
    forced_precision = "mxfp8" if precision.forced_blocks == "mxfp8" else None
    attn_type = resolve_ring_attn_type(precision)
    if forced and forced_precision == "mxfp8" and not DEEPSYMM_RING_HAS_MXFP8:
        # Same contract as the single-card forced-block MXFP8: a missing kernel is
        # fatal, never a silent downgrade to BF16.
        raise RuntimeError(
            f"{SAGE_ATTN_PRECISION_ENV}={precision.value} runs the SAGE_ATTN_FORCE_SDPA_BLOCKS blocks at mxfp8; "
            "under ring that needs the DeepSymm ring with precision='mxfp8' (SageAttention V2 MXFP8); the "
            "installed deep_symm " + ("has no ring attention." if not HAS_DEEPSYMM_RING_ATTN else "predates it.")
        )
    if attn_type is None:
        _fall_back_without_deepsymm_ring(requested=precision.explicit)
        return None
    # A forced block never reaches the deepklox ring: that ring runs only for mxfp4 / mxfp_hybrid without
    # deep_symm, whose forced blocks (mxfp8) need the DeepSymm ring and raised above.
    if forced and not torch.compiler.is_compiling():
        # The DeepSymm ring itself is the block kernel: a forced block keeps it but runs
        # at the forced-block precision instead of the ring's MX / FP8 precision. Not logged
        # while tracing (a log call graph-breaks); XPUOmniPlatform.ring_attention_layer_idx logs it.
        logger.info_once(
            "DeepSymm ring: blocks %s run at %s (SAGE_ATTN_FORCE_SDPA_BLOCKS).",
            ",".join(map(str, sorted(_SAGE_FORCE_FLASH_BLOCKS))),
            precision.forced_blocks,
        )

    joint_key, joint_value = None, None
    joint_strategy = "front"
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
        # An explicit SAGE_ATTN_PRECISION reaches the MX precisions, which no kv_cache_dtype
        # maps to. It applies to every block and step, so the kv-cache skip layers/steps do
        # not apply under it; only a SAGE_ATTN_FORCE_SDPA_BLOCKS block is an exception.
        # A forced block is a precision exception, so it never takes the FP8 K/V:
        # BF16 (None), or SageAttention V2 MXFP8.
        kwargs["sycl_tla_precision"] = forced_precision if forced else precision.deepsymm_ring_precision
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
                f"The deepklox {attn_type.value} ring ({SAGE_ATTN_PRECISION_ENV}={precision.value} without "
                f"deep_symm) cannot mask the padded K/V tail (valid_kv_length={global_valid} < global K/V length "
                f"{total_kv_len}) without the prequantized ring (a deepklox with the split V3 entry points, no "
                "joint tensors). Install deep_symm with ring attention, or use a sequence length divisible by "
                "the ring degree."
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
    # Not an XPU tensor (another device, or a stand-in in device-independent tests): the generic ring.
    if not isinstance(key, torch.Tensor) or key.device.type != "xpu":
        return None
    kwargs = select_xpu_ring_attn_kwargs(key, attn_metadata, sp_group, layer_idx)
    if kwargs is None:
        return None
    return functools.partial(xpu_ring_attn_func, **kwargs)
