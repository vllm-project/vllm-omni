# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2024, Jiarui Fang.
# Adapted from https://github.com/feifeibear/long-context-attention


import os

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.ring.ring_globals import (
    HAS_DEEPSYMM_RING_ATTN,
    HAS_KLOX_SAGE_V3_PREQUANT,
    HAS_KLOX_SAGE_V3_PURE_PREQUANT,
)
from vllm_omni.diffusion.attention.backends.ring.ring_kernels import (
    KloxSageV3RingAccumulator,
    deepsymm_ring_attn_forward,
    klox_sage_v3_hybrid_quantize,
)
from vllm_omni.diffusion.attention.backends.ring.ring_selector import AttnType, select_flash_attn_impl
from vllm_omni.diffusion.attention.backends.ring.ring_utils import (
    ring_kv_block_valid_length,
    update_out_and_lse,
)
from vllm_omni.diffusion.distributed.comm import RingComm
from vllm_omni.diffusion.distributed.ring_pull_comm import get_ring_pull_comm

logger = init_logger(__name__)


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


def _resolve_ring_options(
    attn_type: AttnType | None,
    sycl_tla_precision: str | None,
) -> tuple[AttnType, str]:
    if attn_type is None:
        attn_type = AttnType.from_string(os.environ.get(_RING_ATTN_TYPE_ENV, AttnType.FA.value))
    if sycl_tla_precision is None:
        sycl_tla_precision = "bf16"
    return attn_type, sycl_tla_precision.lower()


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


def _slice_lse_queries(lse, padded_len: int, seq_q: int):
    """Drop the LSE of the zero query rows _fold_joint_prefix_into_rank0_block appended ([B, S, H] or [B, H, S])."""
    if lse is None:
        return None
    if lse.shape[1] == padded_len:
        return lse[:, :seq_q]
    return lse[:, :, :seq_q]


def ring_flash_attn_forward(
    process_group,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale,
    dropout_p=0,
    causal=True,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    attn_type: AttnType | None = None,
    attn_processor=None,
    joint_tensor_key=None,
    joint_tensor_value=None,
    joint_strategy="front",
    valid_kv_length: int | None = None,
    sycl_tla_precision=None,
    sycl_tla_scale_q=None,
    sycl_tla_scale_k=None,
    sycl_tla_scale_v=None,
    valid_kv_lens=None,
):
    attn_type, sycl_tla_precision = _resolve_ring_options(attn_type, sycl_tla_precision)
    # Validate causal + joint_strategy combination
    # When causal=True and joint_strategy="rear", the causal mask would incorrectly
    # prevent local query tokens from attending to joint key tokens (which are
    # concatenated at the end). This breaks the semantics where joint tokens
    # (e.g., text conditioning) should be visible to all local tokens.
    if causal and joint_tensor_key is not None and joint_strategy == "rear":
        raise ValueError(
            "joint_strategy='rear' is not compatible with causal=True in Ring Attention. "
            "When using causal attention with joint tokens, use joint_strategy='front' "
            "to ensure joint tokens act as a visible prefix for all local tokens. "
            "With 'rear' strategy, the causal mask would incorrectly block local tokens "
            "from seeing the joint tokens."
        )

    # Trimming the circulated K/V blocks changes their length while the query
    # block keeps the full padded length. Flash-Attention aligns a causal mask
    # to the bottom-right of a rectangular (seqlen_q, seqlen_k) tile, so a
    # trimmed block would shift the diagonal and let queries attend to the
    # wrong key positions -- silently, with no shape error. The two are
    # therefore an unsupported combination rather than a slow path: the caller
    # must either drop the padding before the ring or run non-causal.
    if causal and valid_kv_length is not None:
        raise ValueError(
            "valid_kv_length is not supported with causal=True in Ring Attention. "
            "Trimming a circulated K/V block shortens seqlen_k while seqlen_q keeps "
            "the padded length, and the causal diagonal is bottom-right aligned, so "
            "the mask would silently shift. Unpad before the ring, or use causal=False."
        )

    if attn_type == AttnType.SYCL_TLA:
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
            from vllm_omni.diffusion.attention.backends.ring.ring_attn_utils import (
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
            return result
        out, lse = result
        return out[:, :seq_q], _slice_lse_queries(lse, q.shape[1], seq_q)

    if (
        attn_type in (AttnType.KLOX_SAGE_V3_HYBRID, AttnType.KLOX_SAGE_V3_PURE)
        and joint_tensor_key is None
        and _sage_v3_ring_prequant_enabled(pure=attn_type == AttnType.KLOX_SAGE_V3_PURE)
    ):
        pure = attn_type == AttnType.KLOX_SAGE_V3_PURE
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
        )

    out = None
    lse = None

    next_k, next_v = None, None
    # The merge helper handles platform, device, autograd and tracing fallbacks.
    use_fused_merge = attn_type in (AttnType.FA, AttnType.FA3)

    # Check and adjust q, k, v to be contiguous
    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    if os.environ.get("VLLM_OMNI_RING_CE_TRANSPORT") == "1":
        from vllm_omni.diffusion.attention.backends.ring.ce_transport import maybe_ce_ring_comm

        # Opt-in copy-engine K/V transport; it returns None where it cannot run. It relies on the
        # loop below calling send_recv(k), send_recv(v), commit(), attention, wait() each step.
        comm = maybe_ce_ring_comm(process_group, k, v) or get_ring_pull_comm(process_group) or RingComm(process_group)
    else:
        comm = get_ring_pull_comm(process_group) or RingComm(process_group)

    try:
        for step in range(comm.world_size):
            if step + 1 != comm.world_size:
                next_k = comm.send_recv(k)
                next_v = comm.send_recv(v)
                comm.commit()

            if not causal or step <= comm.rank:
                block_rank = (comm.rank - step) % comm.world_size
                block_valid_length = ring_kv_block_valid_length(
                    valid_kv_length,
                    k.shape[1],
                    block_rank,
                    comm.world_size,
                )
                # Avoid alias-only views of inference tensors used by native P2P.
                # Keep actual padding trims; full blocks need no slice.
                step_k = k if block_valid_length == k.shape[1] else k[:, :block_valid_length]
                step_v = v if block_valid_length == v.shape[1] else v[:, :block_valid_length]
                if step == 0 and joint_tensor_key is not None:
                    if joint_strategy == "front":
                        step_k = torch.cat([joint_tensor_key, step_k], dim=1)
                        step_v = torch.cat([joint_tensor_value, step_v], dim=1)
                    else:
                        step_k = torch.cat([step_k, joint_tensor_key], dim=1)
                        step_v = torch.cat([step_v, joint_tensor_value], dim=1)

                if step_k.shape[1] > 0:
                    fn = select_flash_attn_impl(attn_type, stage="fwd-only", attn_processor=attn_processor)
                    block_out, block_lse = fn(
                        q,
                        step_k,
                        step_v,
                        dropout_p=dropout_p,
                        softmax_scale=softmax_scale,
                        causal=causal and step == 0,
                        window_size=window_size,
                        softcap=softcap,
                        alibi_slopes=alibi_slopes,
                        return_softmax=True and dropout_p > 0,
                    )

                    # Ensure block_out is contiguous if needed, though usually it is from FA

                    if attn_type == AttnType.SPARSE_SAGE:
                        out, lse = block_out, block_lse
                    else:
                        # Ring kernel wrappers canonicalize LSE to (B, H, S).
                        out, lse = update_out_and_lse(
                            out, lse, block_out, block_lse, lse_layout="bhs", use_fused_merge=use_fused_merge
                        )

            if step + 1 != comm.world_size:
                comm.wait()
                k = next_k
                v = next_v

        # CeRingComm hands back its last two FREE credits so the next call starts clean.
        if hasattr(comm, "finish"):
            comm.finish()

        assert out is not None
        out = out.to(q.dtype)
        if attn_type != AttnType.SPARSE_SAGE:
            assert lse is not None
            lse = lse.squeeze(dim=-1).transpose(1, 2)
        return out, lse
    except BaseException:
        # A rank-local failure can leave peers at different ring steps. Returning
        # this worker to the request loop would reuse an inconsistent signal pad.
        # CE aborts the process; the executor monitor tears down the worker group.
        if hasattr(comm, "abort"):
            comm.abort()
        raise


class RingFlashAttnFunc(torch.autograd.Function):
    """Ring Flash Attention autograd function (inference only, no backward)."""

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        group,
        attn_type,
        attn_processor,
        joint_tensor_key=None,
        joint_tensor_value=None,
        joint_strategy="front",
        valid_kv_length: int | None = None,
        sycl_tla_precision="bf16",
        sycl_tla_scale_q=None,
        sycl_tla_scale_k=None,
        sycl_tla_scale_v=None,
        valid_kv_lens=None,
    ):
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)

        assert alibi_slopes is None
        # No blanket .contiguous() here: each path in ring_flash_attn_forward
        # makes its own operands contiguous if it needs to, and the sage v3
        # quantizer reads the strided V slice of the fused QKV projection
        # directly, so copying it would be a full-activation clone per layer.

        out, softmax_lse = ring_flash_attn_forward(
            group,
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            dropout_p=dropout_p,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            deterministic=False,
            attn_type=attn_type,
            attn_processor=attn_processor,
            joint_tensor_key=joint_tensor_key,
            joint_tensor_value=joint_tensor_value,
            joint_strategy=joint_strategy,
            valid_kv_length=valid_kv_length,
            sycl_tla_precision=sycl_tla_precision,
            sycl_tla_scale_q=sycl_tla_scale_q,
            sycl_tla_scale_k=sycl_tla_scale_k,
            sycl_tla_scale_v=sycl_tla_scale_v,
            valid_kv_lens=valid_kv_lens,
        )
        return out if not return_softmax else (out, softmax_lse, None)


def ring_flash_attn_qkvpacked_func(
    qkv,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    group=None,
    attn_type: AttnType | None = None,
    sycl_tla_precision=None,
    sycl_tla_scale_q=None,
    sycl_tla_scale_k=None,
    sycl_tla_scale_v=None,
):
    return RingFlashAttnFunc.apply(
        qkv[:, :, 0],
        qkv[:, :, 1],
        qkv[:, :, 2],
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        group,
        attn_type,
        None,  # attn_processor
        None,  # joint_tensor_key
        None,  # joint_tensor_value
        "front",  # joint_strategy
        None,  # valid_kv_length
        sycl_tla_precision,
        sycl_tla_scale_q,
        sycl_tla_scale_k,
        sycl_tla_scale_v,
        None,  # valid_kv_lens
    )


def ring_flash_attn_kvpacked_func(
    q,
    kv,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    group=None,
    attn_type: AttnType | None = None,
    sycl_tla_precision=None,
    sycl_tla_scale_q=None,
    sycl_tla_scale_k=None,
    sycl_tla_scale_v=None,
):
    return RingFlashAttnFunc.apply(
        q,
        kv[:, :, 0],
        kv[:, :, 1],
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        group,
        attn_type,
        None,  # attn_processor
        None,  # joint_tensor_key
        None,  # joint_tensor_value
        "front",  # joint_strategy
        None,  # valid_kv_length
        sycl_tla_precision,
        sycl_tla_scale_q,
        sycl_tla_scale_k,
        sycl_tla_scale_v,
        None,  # valid_kv_lens
    )


def ring_flash_attn_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    group=None,
    attn_type: AttnType | None = None,
    attn_processor=None,
    joint_tensor_key=None,
    joint_tensor_value=None,
    joint_strategy="front",
    valid_kv_length: int | None = None,
    sycl_tla_precision=None,
    sycl_tla_scale_q=None,
    sycl_tla_scale_k=None,
    sycl_tla_scale_v=None,
    valid_kv_lens=None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, None]:
    """Ring Attention forward pass using Flash Attention backend.

    Implements Ring Attention with sequence parallelism using a ring-based P2P
    communication pattern. The sequence dimension is sharded across devices, and
    Key/Value blocks are circulated through the ring to accumulate attention results.

    Args:
        q (torch.Tensor): Query tensor of shape (batch, seq_len, num_heads, head_dim).
            Sequence dimension is sharded across the ring group.
        k (torch.Tensor): Key tensor of shape (batch, seq_len, num_heads, head_dim).
            Sequence dimension is sharded across the ring group.
        v (torch.Tensor): Value tensor of shape (batch, seq_len, num_heads, head_dim).
            Sequence dimension is sharded across the ring group.
        dropout_p (float): Dropout probability. Defaults to 0.0.
        softmax_scale (float | None): Scaling factor for softmax.
            If None, computed as head_dim^(-0.5).
        causal (bool): Whether to apply causal masking. Defaults to False.
        window_size (tuple[int, int]): Sliding window size for attention.
            (-1, -1) means no windowing.
        softcap (float): Soft capping value for attention logits. Defaults to 0.0.
        alibi_slopes (torch.Tensor | None): ALiBi slopes for positional bias.
            Not supported.
        deterministic (bool): Whether to use deterministic algorithms.
            Defaults to False.
        return_attn_probs (bool): If True, returns (out, softmax_lse, None).
            Defaults to False.
        group (ProcessGroup | None): Process group for ring communication.
            Defaults to None.
        attn_type (AttnType): Flash Attention implementation type
            (AttnType.FA, AttnType.FA3, etc.).
        attn_processor (Callable | None): Custom attention processor for sparse
            attention. Defaults to None.
        joint_tensor_key (torch.Tensor | None): Additional key tensor for joint
            attention (e.g., text + image). Concatenated only at step=0.
            Defaults to None.
        joint_tensor_value (torch.Tensor | None): Additional value tensor for
            joint attention (e.g., text + image). Concatenated only at step=0.
            Defaults to None.
        joint_strategy (str): Concatenation strategy ("front" or "back").
            Defaults to "front".
        valid_kv_length (int | None): Length of the contiguous valid prefix in
            the global ring K/V sequence. Defaults to the full sequence.
        sycl_tla_precision (str): DeepSymm ring transport and compute precision.
            Use "bf16", "fp8_pertensor" (DeepSymm "fp8", per-tensor E4M3),
            "fp8_mixed" (MXFP4 Q/K + MXFP8 P/V), "mxfp4" or "mxfp8"
            (SageAttention V2 MXFP8, B=1 MHA head_dim 128). DeepSymm quantizes
            BF16 inputs itself before IPC staging.
        sycl_tla_scale_q (float | None): Kept for API compatibility; DeepSymm
            takes no prequantized inputs, so it must be None.
        sycl_tla_scale_k (float | None): As sycl_tla_scale_q.
        sycl_tla_scale_v (float | None): As sycl_tla_scale_q.
        valid_kv_lens (Sequence[int] | None): Valid K/V tokens in each ring
            rank's right-padded block.

    Returns:
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, None]]:
            - If return_attn_probs is False: Output tensor (batch, seq_len, num_heads, head_dim).
            - If return_attn_probs is True: A tuple (out, softmax_lse, None).
    """
    return RingFlashAttnFunc.apply(
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        group,
        attn_type,
        attn_processor,
        joint_tensor_key,
        joint_tensor_value,
        joint_strategy,
        valid_kv_length,
        sycl_tla_precision,
        sycl_tla_scale_q,
        sycl_tla_scale_k,
        sycl_tla_scale_v,
        valid_kv_lens,
    )
