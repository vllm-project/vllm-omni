# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Intel XPU ring attention: the DeepSymm IPC ring and the deepklox Sage V3 rings.

``XPUOmniPlatform.get_ring_attention_impl`` hands ``xpu_ring_attn_func`` to the generic ring
strategy. The DeepSymm ring (``sycl_tla``) and the prequantized Sage V3 ring run their own
loop here; every other case calls the generic ``ring_flash_attn_func`` with the XPU block
kernel as a callable ``attn_type``.
"""

import os
from enum import Enum

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.ring.ring_utils import ring_kv_block_valid_length
from vllm_omni.diffusion.attention.backends.ring_flash_attn import ring_flash_attn_func
from vllm_omni.diffusion.distributed.comm import RingComm
from vllm_omni.platforms.xpu.attention.ring.kernels import (
    KloxSageV3RingAccumulator,
    deepsymm_ring_attn_forward,
    klox_sage_v3_hybrid_forward,
    klox_sage_v3_hybrid_quantize,
    klox_sage_v3_pure_forward,
)
from vllm_omni.platforms.xpu.attention.ring.probes import (
    HAS_DEEPSYMM_RING_ATTN,
    HAS_KLOX_SAGE_V3,
    HAS_KLOX_SAGE_V3_PREQUANT,
    HAS_KLOX_SAGE_V3_PURE,
    HAS_KLOX_SAGE_V3_PURE_PREQUANT,
)
from vllm_omni.platforms.xpu.distributed.ring_pull_comm import get_ring_pull_comm

logger = init_logger(__name__)


class XPURingAttnType(Enum):
    """``VLLM_OMNI_RING_ATTN_TYPE`` values served by the Intel XPU ring kernels."""

    # DeepSymm IPC ring attention: the whole ring in one kernel, any VLLM_OMNI_DEEPSYMM_RING_PRECISION.
    SYCL_TLA = "sycl_tla"
    # deepklox SageAttention V3 Hybrid: MXFP4 QK^T + MXFP8 P/V.
    KLOX_SAGE_V3_HYBRID = "klox_sage_v3_hybrid"
    # deepklox SageAttention V3 pure-MXFP4: MXFP4 QK^T + MXFP4 P/V.
    KLOX_SAGE_V3_PURE = "klox_sage_v3_pure"

    @classmethod
    def from_string(cls, s: str) -> "XPURingAttnType | None":
        for member in cls:
            if member.value == s:
                return member
        return None


def xpu_ring_block_kernel(attn_type: XPURingAttnType):
    """The per-block kernel the generic ring loop calls for a deepklox Sage V3 ring."""
    if attn_type == XPURingAttnType.KLOX_SAGE_V3_HYBRID:
        if not HAS_KLOX_SAGE_V3:
            from vllm_omni.platforms.xpu.utils import DEEPKLOX_SAGE_V3_HYBRID_BUILD_HINT

            raise ImportError(
                f"deepklox SageAttention V3 Hybrid is not available! {DEEPKLOX_SAGE_V3_HYBRID_BUILD_HINT}"
            )
        return klox_sage_v3_hybrid_forward
    if attn_type == XPURingAttnType.KLOX_SAGE_V3_PURE:
        if not HAS_KLOX_SAGE_V3_PURE:
            from vllm_omni.platforms.xpu.utils import DEEPKLOX_SAGE_V3_PURE_BUILD_HINT

            raise ImportError(
                f"deepklox SageAttention V3 (pure MXFP4) is not available! {DEEPKLOX_SAGE_V3_PURE_BUILD_HINT}"
            )
        return klox_sage_v3_pure_forward
    raise ValueError(f"{attn_type} has no per-block kernel")


_RING_ATTN_TYPE_ENV = "VLLM_OMNI_RING_ATTN_TYPE"
# 0 restores the per-hop BF16 K/V + requantize path of the sage v3 ring, for A/B.
_SAGE_V3_RING_PREQUANT_ENV = "VLLM_OMNI_SAGE_V3_RING_PREQUANT"


def _sage_v3_ring_prequant_enabled(pure: bool = False) -> bool:
    available = HAS_KLOX_SAGE_V3_PURE_PREQUANT if pure else HAS_KLOX_SAGE_V3_PREQUANT
    return available and os.environ.get(_SAGE_V3_RING_PREQUANT_ENV, "1") != "0"


def _ring_sage_v3_prequant(
    comm,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pure: bool = False,
    valid_kv_length: int | None = None,
    **attn_kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sage v3 ring that quantizes once and rotates the packed MX bytes.

    Each rank MX-quantizes its local Q/K/V a single time (Q/K to MXFP4, V to
    MXFP8, with UE8M0 scales); the four K/V byte tensors are what travel the
    ring, and every hop attends the local Q against the received bytes as-is.
    Comm and attention stay decoupled: the comm only ever sees opaque uint8
    tensors, and the kernel only ever sees one block.

    ``valid_kv_length`` is the global valid K/V prefix of a padded sequence (the padding
    is the tail, so only the last ranks' blocks are short). Every rank derives each block's
    valid length from it locally, so nothing extra travels the ring.
    """
    world, block_len = comm.world_size, k.shape[1]
    block_valid = [ring_kv_block_valid_length(valid_kv_length, block_len, r, world) for r in range(world)]
    if not all(block_valid):
        raise ValueError(
            f"Sage v3 ring: a ring rank holds no valid K/V (valid_kv_length={valid_kv_length}, block "
            f"{block_len} x {world}); the sequence must provide at least one token per ring rank."
        )
    q_packs, kv = klox_sage_v3_hybrid_quantize(q, k, v, pure=pure, kv_valid_len=block_valid[comm.rank], **attn_kwargs)
    # Each block is merged into the running FP32 result by the kernel
    # epilogue, so there is no BF16 block output and no update_out_and_lse.
    accum = KloxSageV3RingAccumulator(q, pure=pure)
    for step in range(comm.world_size):
        last = step + 1 == comm.world_size
        if not last:
            next_kv = [comm.send_recv(t) for t in kv]
            comm.commit()
        accum.add(q_packs, kv, last, kv_len=block_valid[(comm.rank - step) % world], block_len=block_len)
        if not last:
            comm.wait()
            kv = next_kv
    return accum.result()


def _fold_joint_prefix_into_rank0_block(
    process_group, q, k, v, joint_key, joint_value, valid_kv_lens, causal, joint_strategy
):
    """Carry a joint K/V prefix in ring rank 0's K/V block, for the DeepSymm ring that takes no joint tensors.

    Every rank's block grows by the prefix length P: rank 0 holds ``[prefix, its shard]`` and the other ranks
    ``[their shard, P zero rows]``, marked invalid through ``valid_kv_lens`` (per-rank valid prefix lengths).
    The ring hands every rank's block to every query once, so each query attends to the prefix exactly once and
    the kernel merges it like any other block, at any precision. Q gets P zero rows as well, so Q, K and V keep
    one length; the caller drops those output rows. A non-causal, front prefix only.
    """
    if causal or joint_strategy != "front":
        raise ValueError(
            "The DeepSymm ring carries a joint K/V prefix only for non-causal attention with joint_strategy='front'"
        )
    rank = torch.distributed.get_rank(process_group)
    world = torch.distributed.get_world_size(process_group)
    prefix_len = joint_key.shape[1]
    lens = list(valid_kv_lens) if valid_kv_lens is not None else [k.shape[1]] * world
    if rank == 0:
        k = torch.cat([joint_key, k], dim=1)
        v = torch.cat([joint_value, v], dim=1)
    else:
        k = torch.cat([k, k.new_zeros(k.shape[0], prefix_len, *k.shape[2:])], dim=1)
        v = torch.cat([v, v.new_zeros(v.shape[0], prefix_len, *v.shape[2:])], dim=1)
    q = torch.cat([q, q.new_zeros(q.shape[0], prefix_len, *q.shape[2:])], dim=1)
    return q, k, v, [lens[0] + prefix_len, *lens[1:]]


def xpu_ring_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    group=None,
    attn_type: XPURingAttnType = XPURingAttnType.SYCL_TLA,
    joint_tensor_key=None,
    joint_tensor_value=None,
    joint_strategy="front",
    valid_kv_length: int | None = None,
    sycl_tla_precision=None,
    sycl_tla_scale_q=None,
    sycl_tla_scale_k=None,
    sycl_tla_scale_v=None,
    valid_kv_lens=None,
) -> torch.Tensor:
    """Ring attention on an Intel XPU kernel; returns the output only, like ``ring_flash_attn_func``.

    ``sycl_tla_precision`` (DeepSymm ring only): "bf16" (default), "fp8_pertensor" (DeepSymm "fp8",
    per-tensor E4M3), "fp8_mixed" (MXFP4 Q/K + MXFP8 P/V), "mxfp4" or "mxfp8" (SageAttention V2
    MXFP8, B=1 MHA head_dim 128). DeepSymm quantizes BF16 inputs itself before IPC staging, so the
    ``sycl_tla_scale_*`` arguments must be None. ``valid_kv_lens`` are the valid K/V tokens in each
    ring rank's right-padded block.
    """
    process_group = group
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    sycl_tla_precision = (sycl_tla_precision or "bf16").lower()
    if causal and joint_tensor_key is not None and joint_strategy == "rear":
        raise ValueError("joint_strategy='rear' is not compatible with causal=True in Ring Attention.")
    if causal and valid_kv_length is not None:
        raise ValueError("valid_kv_length is not supported with causal=True in Ring Attention.")

    if attn_type == XPURingAttnType.SYCL_TLA:
        if not HAS_DEEPSYMM_RING_ATTN or q.device.type != "xpu":
            raise RuntimeError(
                "DeepSymm IPC ring attention requires deep_symm built with DEEPSYMM_ENABLE_RING_ATTN=1 and an XPU input"
            )
        logger.info_once("DeepSymm IPC ring attention is enabled with precision=%s.", sycl_tla_precision)
        if valid_kv_length is not None:
            # This entry point documents the model-facing global valid_kv_length,
            # so it must honor it with the same math as the selector path
            # (select_xpu_ring_attn_kwargs) instead of silently dropping it and
            # letting the kernel attend to the packed suffix padding.
            from vllm_omni.platforms.xpu.attention.ring.select import (
                _valid_kv_lens_from_padding,
            )

            derived_kv_lens = _valid_kv_lens_from_padding(
                valid_kv_length, k.shape[1], torch.distributed.get_world_size(process_group)
            )
            if valid_kv_lens is None:
                valid_kv_lens = derived_kv_lens
            elif list(valid_kv_lens) != derived_kv_lens:
                raise ValueError(
                    "valid_kv_lens and valid_kv_length disagree: "
                    f"valid_kv_lens={list(valid_kv_lens)} but valid_kv_length={valid_kv_length} "
                    f"derives {derived_kv_lens} for K/V block length {k.shape[1]}. "
                    "Pass only one of them, or make them consistent."
                )
        seq_q = q.shape[1]
        folded = joint_tensor_key is not None
        if folded:
            q, k, v, valid_kv_lens = _fold_joint_prefix_into_rank0_block(
                process_group, q, k, v, joint_tensor_key, joint_tensor_value, valid_kv_lens, causal, joint_strategy
            )
            joint_tensor_key = joint_tensor_value = None
        result = deepsymm_ring_attn_forward(
            process_group=process_group,
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            softmax_scale=softmax_scale,
            dropout_p=dropout_p,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            joint_tensor_key=joint_tensor_key,
            joint_tensor_value=joint_tensor_value,
            joint_strategy=joint_strategy,
            precision=sycl_tla_precision,
            scale_q=sycl_tla_scale_q,
            scale_k=sycl_tla_scale_k,
            scale_v=sycl_tla_scale_v,
            valid_kv_lens=valid_kv_lens,
        )
        if not folded:
            return result[0]
        return result[0][:, :seq_q]

    if (
        attn_type in (XPURingAttnType.KLOX_SAGE_V3_HYBRID, XPURingAttnType.KLOX_SAGE_V3_PURE)
        and joint_tensor_key is None
        and _sage_v3_ring_prequant_enabled(pure=attn_type == XPURingAttnType.KLOX_SAGE_V3_PURE)
    ):
        pure = attn_type == XPURingAttnType.KLOX_SAGE_V3_PURE
        logger.info_once(
            "Sage v3 ring (%s): K/V are quantized once and rotated as packed %s bytes; "
            "blocks merged in the kernel epilogue.",
            attn_type.value,
            "MXFP4" if pure else "MXFP4/MXFP8",
        )
        prequant_comm = get_ring_pull_comm(process_group) or RingComm(process_group)
        return _ring_sage_v3_prequant(
            prequant_comm,
            q,
            k,
            v,
            pure=pure,
            valid_kv_length=valid_kv_length,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
        )[0]

    return ring_flash_attn_func(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        group=process_group,
        attn_type=xpu_ring_block_kernel(attn_type),
        joint_tensor_key=joint_tensor_key,
        joint_tensor_value=joint_tensor_value,
        joint_strategy=joint_strategy,
        valid_kv_length=valid_kv_length,
    )
