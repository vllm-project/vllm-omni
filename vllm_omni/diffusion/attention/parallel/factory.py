# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Build attention parallelism strategies from the diffusion config and active process groups."""

from __future__ import annotations

from vllm.logger import init_logger

from vllm_omni.diffusion.attention.capabilities import CrossAttentionParallelLayout
from vllm_omni.diffusion.attention.parallel.allgather_kv import (
    AllGatherKVParallelAttention,
)
from vllm_omni.diffusion.attention.parallel.base import (
    NoParallelAttention,
    ParallelAttentionStrategy,
)
from vllm_omni.diffusion.attention.parallel.cross import ReplicatedQShardedKVParallelAttention
from vllm_omni.diffusion.attention.parallel.ring import RingParallelAttention
from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention
from vllm_omni.diffusion.attention.parallel.ulysses_allgather import (
    UlyssesAllGatherKVParallelAttention,
)
from vllm_omni.diffusion.distributed.parallel_state import (
    get_sequence_parallel_world_size,
    get_sp_group,
)
from vllm_omni.diffusion.distributed.ulysses_transport import AUTO, COPY_ENGINE, select_transport
from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)


def _npu_chunk_sizes(chunk_sizes: object, chunks: int, degree: int) -> tuple[int, ...] | None:
    """Freeze the configured NPU chunk sizes in order, or return None for equal chunks.

    Explicit chunk sizes raise ValueError unless NPU overlap is enabled and each
    chunk has a positive integer head count. Each layer checks its own head count.
    """
    if chunk_sizes is None:
        return None
    if not current_omni_platform.is_npu():
        raise ValueError("Explicit Ulysses chunk sizes require NPU")
    if degree <= 1 or chunks <= 0:
        raise ValueError("Set ulysses_overlap_chunks and a Ulysses degree greater than one")
    if (
        not isinstance(chunk_sizes, list)
        or len(chunk_sizes) != chunks
        or any(type(w) is not int or w <= 0 for w in chunk_sizes)
    ):
        raise ValueError("ulysses_overlap_chunk_sizes must have one positive integer per chunk")
    return tuple(chunk_sizes)


def build_parallel_attention_strategy(
    *,
    scatter_idx: int,
    gather_idx: int,
    use_sync: bool,
    causal: bool = False,
    cross_parallel_layout: CrossAttentionParallelLayout | None = None,
) -> ParallelAttentionStrategy:
    """Select a parallel attention strategy based on current diffusion config.

    Design principle:
    - Attention kernel backend selection remains in `attention/selector.py`.
    - Parallel attention selection is handled here, based on distributed config
      and initialized process groups.
    """
    if cross_parallel_layout is CrossAttentionParallelLayout.LOCAL_Q_REPLICATED_KV:
        return NoParallelAttention()
    if not is_forward_context_available():
        return NoParallelAttention()
    cfg = get_forward_context().omni_diffusion_config
    if cfg is None:
        return NoParallelAttention()
    p = cfg.parallel_config

    ulysses_degree = getattr(p, "ulysses_degree", 1)
    ring_degree = getattr(p, "ring_degree", 1)
    allgather_degree = getattr(p, "allgather_degree", 1)
    ulysses_mode = getattr(p, "ulysses_mode", "strict")
    ulysses_overlap_chunks = int(getattr(p, "ulysses_overlap_chunks", 0) or 0)
    options = getattr(cfg, "additional_config", None) or {}
    chunk_sizes = _npu_chunk_sizes(options.get("ulysses_overlap_chunk_sizes"), ulysses_overlap_chunks, ulysses_degree)
    strict_pure_ulysses = ulysses_mode == "strict" and ring_degree == 1 and allgather_degree == 1
    if chunk_sizes is not None and not strict_pure_ulysses:
        raise ValueError(
            "ulysses_overlap_chunk_sizes requires strict pure Ulysses "
            "(ulysses_mode='strict', ring_degree=1, allgather_degree=1)"
        )

    ulysses_a2a_backend = getattr(p, "ulysses_a2a_backend", AUTO)
    ulysses_a2a_permute = ulysses_a2a_backend == COPY_ENGINE
    if ulysses_a2a_permute:
        from vllm_omni.diffusion.distributed import parallel_state
        from vllm_omni.diffusion.distributed.a2a_permute import validate_a2a_permute_config

        pp_size = getattr(p, "pipeline_parallel_size", 1)
        if parallel_state._PP is not None and parallel_state._PP.world_size != 1:
            pp_size = parallel_state._PP.world_size
        dp_size = getattr(p, "data_parallel_size", None) or 1
        if parallel_state._DP is not None and parallel_state._DP.world_size != 1:
            dp_size = parallel_state._DP.world_size
        validate_a2a_permute_config(
            enforce_eager=getattr(cfg, "enforce_eager", False),
            ulysses_mode=ulysses_mode,
            ulysses_degree=ulysses_degree,
            ring_degree=ring_degree,
            allgather_degree=allgather_degree,
            pipeline_parallel_size=pp_size,
            data_parallel_size=dp_size,
            scatter_idx=scatter_idx,
            gather_idx=gather_idx,
        )

    sp_configured = ulysses_degree > 1 or ring_degree > 1 or allgather_degree > 1
    if not sp_configured:
        return NoParallelAttention()

    try:
        sp_group = get_sp_group()
    except Exception as e:
        raise RuntimeError(
            f"SP is configured (ulysses={ulysses_degree}, ring={ring_degree}, "
            f"allgather={allgather_degree}), but the SP group is unavailable."
        ) from e
    if get_sequence_parallel_world_size() <= 1:
        raise RuntimeError(
            f"SP is configured (ulysses={ulysses_degree}, ring={ring_degree}, "
            f"allgather={allgather_degree}), but the initialized SP world size is not greater than one."
        )

    if cross_parallel_layout is not None:
        return ReplicatedQShardedKVParallelAttention(sp_group)

    # AllGather-KV, optionally composed with Ulysses as an orthogonal 2D
    # sequence-parallel topology. K/V are gathered over the AllGather group
    # *after* any Ulysses reshard, so the attention backend always runs a
    # local-Q/global-KV problem.
    if allgather_degree > 1:
        if causal:
            raise ValueError("AllGather-KV SP only supports non-causal attention.")
        if ring_degree > 1:
            raise ValueError(
                "AllGather-KV SP cannot be composed with Ring "
                f"(got ulysses_degree={ulysses_degree}, ring_degree={ring_degree}, "
                f"allgather_degree={allgather_degree})."
            )
        if ulysses_degree > 1:
            logger.debug(
                f"Using UlyssesAllGatherKVParallelAttention "
                f"(ulysses_degree={ulysses_degree}, allgather_degree={allgather_degree})"
            )
            return UlyssesAllGatherKVParallelAttention(
                sp_group=sp_group,
                scatter_idx=scatter_idx,
                gather_idx=gather_idx,
                use_sync=use_sync,
                ulysses_a2a_permute=ulysses_a2a_permute,
            )
        logger.debug(f"Using AllGatherKVParallelAttention (allgather_degree={allgather_degree})")
        return AllGatherKVParallelAttention(sp_group=sp_group)

    # Ulysses (or Hybrid Ulysses+Ring)
    if ulysses_degree > 1:
        logger.debug(f"Using UlyssesParallelAttention (ulysses_degree={ulysses_degree})")
        strict_pure = strict_pure_ulysses and (scatter_idx, gather_idx) == (2, 1) and not causal
        transport = select_transport(
            ulysses_a2a_backend,
            sp_group.ulysses_group,
            sp_group.ulysses_world_size,
            cuda_graphs=getattr(cfg, "diffusion_use_graph", False),
            strict_pure=strict_pure,
            overlap_chunks=ulysses_overlap_chunks,
        )
        ulysses_a2a_permute = transport == COPY_ENGINE
        # On NPU the overlap is a chunked HCCL pipeline that does its own permute, so it does not
        # depend on the copy-engine (symmetric-memory) transport being selected.
        npu_overlap = ulysses_overlap_chunks > 0 and current_omni_platform.is_npu()
        return UlyssesParallelAttention(
            sp_group=sp_group,
            scatter_idx=scatter_idx,
            gather_idx=gather_idx,
            use_sync=use_sync,
            ulysses_a2a_permute=ulysses_a2a_permute,
            strict_pure=strict_pure,
            # On CUDA the overlap runs on the copy-engine exchange only.
            ce_overlap_chunks=ulysses_overlap_chunks if (ulysses_a2a_permute or npu_overlap) else 0,
            ce_overlap_chunk_sizes=chunk_sizes,
        )

    # Pure Ring Attention
    if ring_degree > 1:
        logger.debug(f"Using RingParallelAttention (ring_degree={ring_degree})")
        return RingParallelAttention(
            sp_group=sp_group,
        )

    return NoParallelAttention()
