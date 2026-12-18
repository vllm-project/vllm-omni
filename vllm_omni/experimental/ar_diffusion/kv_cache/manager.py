# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Engine-level KV cache orchestration for AR-Diffusion models.

This is the *body* of AR-Diffusion's KV management: it owns a vLLM ``KVCacheManager`` (a
single chunk-window group) and the per-request adapter lifecycle, and exposes the
per-chunk operations a rollout needs — allocate, slot mapping, commit, window
lookup, free. It lives in the model runner (worker / GPU side), co-located with
the model and the KV tensors. The main-process ``ARDiffusionEngine`` only
selects the engine and is otherwise thin.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import torch
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.request import RequestStatus

from vllm_omni.diffusion.diffusion_kv.layout import build_kv_cache_tensor
from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVBranchSpec, ARDiffusionSegmentedKVSpec
from vllm_omni.experimental.ar_diffusion.kv_cache.config import (
    KV_GATHER_ENV,
    ARDiffusionKVConfig,
    contiguous_kv_gather_enabled,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.lifecycle import KVCacheLifecycle
from vllm_omni.experimental.ar_diffusion.kv_cache.paged import (
    ChunkWindowManager,
    ChunkWindowSpec,
    allocate_kv_pool_with_views,
    chunk_slot_mapping,
    pool_write_chunk,
    resident_block_ids,
    visible_window_blocks,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import SegmentedStaging

_log = init_logger(__name__)


def _cross_pool_bytes(
    length: int,
    heads: int,
    *,
    num_branches: int,
    head_size: int,
    dtype: torch.dtype,
    num_layers: int,
) -> int:
    """Bytes one linear-attention session needs for its cross-attention K/V."""
    return int(2 * num_branches * length * heads * head_size * dtype.itemsize * num_layers)


def _required_managed_blocks(
    capacity: int,
    *,
    num_local_kv_branches: int,
    segmented: ARDiffusionSegmentedKVSpec | None,
    block_size: int,
    resident_frames: int,
    blocks_per_frame: int,
    frames_per_block: int,
) -> int:
    """Managed blocks needed to hold ``capacity`` resident sessions.

    Every term here counts *frames*, so each is converted to blocks. Before
    block size and frame size were allowed to differ this conversion was the
    identity and the frame counts could be used directly; they cannot once a
    frame spans several blocks.

    Converting rather than rewriting keeps the budget the same number of
    *tokens* it always was, so a finer block size does not inflate the
    requirement -- it only stops the final block of each term from rounding up
    a whole frame's worth of memory.
    """
    if segmented is not None:
        return (
            num_local_kv_branches
            * (capacity * segmented.retained_blocks(block_size) + segmented.pending_blocks(block_size))
            + 2
        )
    per_session_blocks = resident_frames * blocks_per_frame
    in_flight_blocks = frames_per_block * blocks_per_frame
    headroom_blocks = 2 * blocks_per_frame
    return num_local_kv_branches * (capacity * per_session_blocks + in_flight_blocks) + headroom_blocks


def _session_required_bytes(
    capacity: int,
    *,
    scratch_reserved_bytes: int,
    superpage_reserved_bytes: int,
    history_staging_reserved_bytes: int,
    cross_attention_bytes_per_session: int,
    model_owned_state_bytes_per_session: int,
    managed_blocks_for: Callable[[int], int],
    page_size_bytes: int,
) -> int:
    """Total device bytes needed to hold ``capacity`` resident sessions."""
    return (
        scratch_reserved_bytes
        + superpage_reserved_bytes
        + history_staging_reserved_bytes
        + capacity * cross_attention_bytes_per_session
        + capacity * model_owned_state_bytes_per_session
        + managed_blocks_for(capacity) * page_size_bytes
    )


class ARDiffusionRequestAdapter:
    """Duck-types the subset of ``vllm.v1.request.Request`` that the
    ``KVCacheManager`` reads (``allocate_slots`` / ``get_computed_blocks`` /
    ``free`` and the coordinator they call into).

    It is intentionally NOT a full ``Request``. The conformance test exercises a
    real ``KVCacheManager`` against this adapter so the surface cannot silently
    drift across vLLM versions.

    ``completed_chunks`` and ``absolute_num_computed_tokens`` track the model
    timeline. vLLM sees compacted storage positions through ``num_computed_tokens``
    and ``num_tokens``. A chunk's denoise steps reuse the same slots; only a
    successful commit advances the timeline and compacts evicted metadata.
    """

    def __init__(
        self,
        request_id: str,
        *,
        chunk_size: int,
        prefill_prefix_tokens: int = 0,
    ) -> None:
        self.request_id = request_id
        self._chunk_size = chunk_size
        self._prefill = prefill_prefix_tokens
        self._completed_chunks = 0
        self.compacted_tokens = 0
        # Tokens allocated via allocate_token_slots() that have not yet been
        # committed via commit_chunk(). Tracked so fork_at_last_commit() catches
        # in-flight writes even when a chunk fits inside a partial tail block.
        # Distinct from num_in_flight_tokens below (which vLLM reads and stays 0).
        self._uncommitted_chunk_tokens = 0
        # Filled only when cross-request prefix reuse is enabled (Phase 3).
        self.block_hashes: list = []
        self.skip_reading_prefix_cache = True
        self.num_preemptions = 0
        # vLLM watermark gate reads this; map the request lifecycle onto it.
        self.status = RequestStatus.WAITING
        # vLLM 0.26 KVCacheManager.allocate_slots reads this when computing
        # remove_skipped_blocks. Always 0 here: an AR-Diffusion request only
        # advances num_computed_tokens on on_chunk_committed(), so there are
        # never optimistically-counted in-flight tokens to subtract.
        self.num_in_flight_tokens = 0

    @property
    def absolute_num_computed_tokens(self) -> int:
        """Cumulative model position, unaffected by storage compaction."""
        return self._prefill + self._completed_chunks * self._chunk_size

    @property
    def num_computed_tokens(self) -> int:
        """Committed position in the compact vLLM block table."""
        return self.absolute_num_computed_tokens - self.compacted_tokens

    @property
    def num_tokens(self) -> int:
        """Storage position once the in-flight chunk is committed."""
        return self.num_computed_tokens + self._chunk_size

    @property
    def num_prompt_tokens(self) -> int:
        """The prefill prefix length (read by ``cache_blocks`` when caching)."""
        return self._prefill

    @property
    def completed_chunks(self) -> int:
        return self._completed_chunks

    def on_chunk_committed(self) -> None:
        """Advance by one chunk. Call once per chunk, not per denoise step."""
        self._completed_chunks += 1


def compute_num_blocks(
    available_bytes: int,
    gpu_memory_fraction: float,
    page_size_bytes: int,
) -> int:
    """Number of KV blocks that fit in ``fraction`` of the memory budget."""
    if page_size_bytes <= 0:
        raise ValueError(f"page_size_bytes must be positive, got {page_size_bytes}")
    if not 0.0 < gpu_memory_fraction <= 1.0:
        raise ValueError(f"gpu_memory_fraction must be in (0, 1], got {gpu_memory_fraction}")
    budget = int(available_bytes * gpu_memory_fraction)
    return max(0, budget // page_size_bytes)


def build_kv_manager(
    spec: ChunkWindowSpec,
    layer_names: Sequence[str],
    num_blocks: int,
    max_model_len: int,
    *,
    enable_caching: bool = False,
) -> KVCacheManager:
    """Build a ``KVCacheManager`` with a single KV cache group for ``spec``.

    Args:
        spec: The chunk-window KV cache spec for the group.
        layer_names: Attention layers sharing this group's block table.
        num_blocks: Total physical blocks in the pool.
        max_model_len: Upper bound on a request's sequence length.
        enable_caching: Cross-request prefix caching (Phase 3); off in Phase 1.
    """
    layer_names = list(layer_names)
    layer_config = ChunkWindowManager.layer_config(spec, sliding_window=spec.sliding_window)
    group = KVCacheGroup.from_layers(dict.fromkeys(layer_names, layer_config))
    tensors = [build_kv_cache_tensor(spec, num_blocks, layer_names)]
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=[group],
    )
    kwargs = dict(max_model_len=max_model_len, hash_block_size=spec.block_size, enable_caching=enable_caching)
    params = inspect.signature(KVCacheManager).parameters
    if "scheduler_block_size" in params:
        kwargs["scheduler_block_size"] = spec.block_size
    if "max_num_batched_tokens" in params:
        kwargs["max_num_batched_tokens"] = max_model_len
    return KVCacheManager(config, **kwargs)


@dataclass
class HistoryStagingState:
    """What the staged history window currently holds: whose session and which visible blocks.

    Owned by the cache next to the buffers themselves; ``ARDiffusionPagedForwardContext`` reads it to decide
    whether a forward may keep the staged history and writes back what it staged.
    """

    adapter: Any | None = None  # weakref to the session adapter the window was staged for
    signature: tuple[Any, ...] | None = None


class ARDiffusionKVCache(KVCacheLifecycle[ARDiffusionRequestAdapter]):
    """Own the paged KV pool and KV-branch-local storage for one model.

    Build once per loaded model (dimensions known); then per request:
    ``begin_request`` → per chunk (``allocate_chunk`` → ``chunk_write_slots`` →
    [model writes K/V] → ``commit_chunk``) → ``end_request``.
    """

    def __init__(
        self,
        config: ARDiffusionKVConfig,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_size: int,
        dtype: torch.dtype,
        block_size: int,
        max_model_len: int,
        available_bytes: int,
        kv_branches: tuple[ARDiffusionKVBranchSpec, ...],
        session_capacity: int,
        cross_attention_lengths: dict[str, int] | None = None,
        cross_attention_kv_heads: dict[str, int] | None = None,
        device: torch.device | None = None,
        frames_per_block: int = 1,
        max_scratch_frames_per_branch: int | None = None,
        max_scratch_tokens_per_branch: int = 0,
        model_owned_state_bytes_per_session: int = 0,
        segmented: ARDiffusionSegmentedKVSpec | None = None,
        agree_staging_allocation: Callable[[bool], bool] | None = None,
        visibility_block_size: int | None = None,
    ) -> None:
        if not config.enable:
            raise ValueError("ARDiffusionKVCache built with a disabled ARDiffusionKVConfig")
        if config.window_chunks is None:
            raise ValueError("Phase 1 requires a bounded window (window_chunks)")
        if config.chunk_size <= 0:
            raise ValueError("ARDiffusionKVConfig.chunk_size must be set (> 0)")
        if not kv_branches:
            raise ValueError("ARDiffusionKVCache requires at least one KV branch")
        if session_capacity <= 0:
            raise ValueError(f"session_capacity must be positive, got {session_capacity}")
        kv_branch_names = [kv_branch.name for kv_branch in kv_branches]
        if len(kv_branch_names) != len(set(kv_branch_names)):
            raise ValueError(f"ARDiffusionKVCache KV branch names must be unique, got {kv_branch_names}")
        local_indices = {kv_branch.local_index for kv_branch in kv_branches}
        if local_indices != set(range(max(local_indices) + 1)):
            raise ValueError(
                "ARDiffusionKVCache KV branch local_index values must be contiguous from zero, "
                f"got {sorted(local_indices)}"
            )

        self.config = config
        self.segmented_spec = segmented
        self._agree_staging_allocation = agree_staging_allocation or bool
        self.kv_branches = kv_branches
        self.requested_session_capacity = session_capacity
        self._kv_branch_local_indices = {kv_branch.name: kv_branch.local_index for kv_branch in kv_branches}
        self.num_local_kv_branches = max(local_indices) + 1
        if frames_per_block <= 0:
            raise ValueError(f"frames_per_block must be positive, got {frames_per_block}")
        if max_scratch_frames_per_branch is not None and max_scratch_frames_per_branch < 0:
            raise ValueError(f"max_scratch_frames_per_branch must be non-negative, got {max_scratch_frames_per_branch}")
        if max_scratch_tokens_per_branch < 0:
            raise ValueError(f"max_scratch_tokens_per_branch must be non-negative, got {max_scratch_tokens_per_branch}")
        if model_owned_state_bytes_per_session < 0:
            raise ValueError(
                f"model_owned_state_bytes_per_session must be non-negative, got {model_owned_state_bytes_per_session}"
            )
        self.frames_per_block = int(frames_per_block)
        self.max_scratch_frames_per_branch = int(
            frames_per_block if max_scratch_frames_per_branch is None else max_scratch_frames_per_branch
        )
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.dtype = dtype
        self.cross_attention_lengths = dict(cross_attention_lengths or {})
        # A cross-attention cache may hold more heads than the self-attention share: a model that keeps every
        # local head on every rank, rather than sharding heads across the sequence-parallel group, stores the
        # full local set here. Absent means the self-attention head count, which is what every caller did before.
        self.cross_attention_kv_heads = {
            name: int((cross_attention_kv_heads or {}).get(name, num_kv_heads)) for name in self.cross_attention_lengths
        }
        invalid_heads = {n: h for n, h in self.cross_attention_kv_heads.items() if h <= 0}
        if invalid_heads:
            raise ValueError(f"cross_attention_kv_heads must be positive, got {invalid_heads}")
        unknown_heads = set(cross_attention_kv_heads or {}) - set(self.cross_attention_lengths)
        if unknown_heads:
            raise ValueError(f"cross_attention_kv_heads names unknown caches: {sorted(unknown_heads)}")
        invalid_cross = {name: length for name, length in self.cross_attention_lengths.items() if length <= 0}
        if invalid_cross:
            raise ValueError(f"cross_attention_lengths must be positive, got {invalid_cross}")
        self.device = device or torch.device("cpu")
        self._allocate_tensors = device is not None
        self._adapters: dict[str, ARDiffusionRequestAdapter] = {}
        self._cross_sessions: dict[
            str,
            dict[str, dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]]],
        ] = {}

        self.superpage_size = config.superpage_tokens
        self.visibility_block_size = visibility_block_size or block_size
        self.superpage_private_pages = 0
        # Last page plan and block-table metadata, reused while the window is unchanged.
        self.superpage_plan: tuple | None = None
        self.superpage_metadata: tuple | None = None
        if self.superpage_size:
            if segmented is not None or config.reuse_history_staging or contiguous_kv_gather_enabled():
                raise ValueError(
                    "superpage_tokens is incompatible with segmented KV, reuse_history_staging or contiguous gather"
                )
            if max_scratch_tokens_per_branch:
                raise ValueError("superpage_tokens does not support action/state KV tokens")
            if block_size != self.superpage_size or block_size % self.visibility_block_size:
                raise ValueError("superpage manager pages must be a multiple of the baseline visibility unit")
            # Sink starts at zero: one boundary. Recent has two boundaries.
            boundaries = int(config.sink_chunks > 0) + 2
            self.superpage_private_pages = -(-(boundaries * (block_size - 1)) // block_size)
        self.superpage_reserved_bytes = (
            2 * num_layers * self.superpage_private_pages * block_size * num_kv_heads * head_size * dtype.itemsize
        )

        self.spec = ChunkWindowSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
            sliding_window=config.window_chunks * config.chunk_size,
            chunk_size=config.chunk_size,
            window_chunks=config.window_chunks,
            sink_chunks=config.sink_chunks,
            reset_at_boundary=config.reset_at_boundary,
        )

        # Scratch blocks are outside KVCacheManager ownership. A non-committing
        # forward needs one block per current frame plus space for any
        # model-declared action/state tokens that coexist with video KV.
        declared_scratch_blocks = (max_scratch_tokens_per_branch + block_size - 1) // block_size
        # frames_per_block counts *frames*; convert to blocks rather than
        # assuming one block per frame. A frame spans ceil(chunk_size /
        # block_size) blocks once the two sizes are allowed to differ.
        blocks_per_frame = -(-config.chunk_size // block_size)
        self.blocks_per_frame = blocks_per_frame
        minimum_scratch_blocks = self.max_scratch_frames_per_branch * blocks_per_frame + declared_scratch_blocks
        override = os.environ.get("AR_DIFFUSION_KV_SCRATCH_BLOCKS_PER_BRANCH")
        override_blocks = int(override) if override is not None else 0
        if override_blocks < 0:
            raise ValueError("AR_DIFFUSION_KV_SCRATCH_BLOCKS_PER_BRANCH must be non-negative")
        scratch_per_kv_branch = max(minimum_scratch_blocks, override_blocks)
        if segmented is not None:
            # Segmented attention writes live rows into contiguous staging;
            # only clean, immutable segments need physical KV pages.
            scratch_per_kv_branch = 0
        self.scratch_blocks_per_kv_branch = scratch_per_kv_branch
        self.scratch_num_blocks = self.num_local_kv_branches * scratch_per_kv_branch

        # The self-attention pool, scratch pool, and lazily materialized
        # cross-attention caches share one hard memory budget. Select the largest
        # feasible resident-session count rather than raising a block-count floor
        # past that budget. All resident sessions need a complete sink + window;
        # only one request can be in flight, so frames_per_block is counted once.
        page_size_bytes = self.spec.page_size_bytes * num_layers
        self.available_memory_bytes = available_bytes
        self.configured_memory_budget_bytes = int(available_bytes * config.gpu_memory_fraction)
        # Reuse the public helper's validation for the memory fraction/page size.
        compute_num_blocks(available_bytes, config.gpu_memory_fraction, page_size_bytes)
        self.scratch_reserved_bytes = self.scratch_num_blocks * page_size_bytes
        self.model_owned_state_bytes_per_session = model_owned_state_bytes_per_session
        self.cross_attention_bytes_per_session = sum(
            _cross_pool_bytes(
                length,
                self.cross_attention_kv_heads[name],
                num_branches=len(self.kv_branches),
                head_size=head_size,
                dtype=dtype,
                num_layers=num_layers,
            )
            for name, length in self.cross_attention_lengths.items()
        )

        resident_frames = config.sink_chunks + config.window_chunks
        required_managed_blocks = partial(
            _required_managed_blocks,
            num_local_kv_branches=self.num_local_kv_branches,
            segmented=segmented,
            block_size=block_size,
            resident_frames=resident_frames,
            blocks_per_frame=self.blocks_per_frame,
            frames_per_block=self.frames_per_block,
        )

        # reuse_history_staging keeps one contiguous K and V buffer per layer,
        # sized to the padded visible window (sink + window plus the
        # action-capacity block build_block_table always reserves), for the
        # whole worker. It is allocated lazily on the first prepared forward,
        # which is after admission, so it has to be reserved here or admission
        # can succeed and that first forward run out of memory. Only the
        # contiguous-gather attention path consumes it.
        self.history_staging_reserved_bytes = 0
        self.history_staging_tokens = 0
        if segmented is not None:
            self.history_staging_tokens = segmented.initial_staging_tokens
            self.history_staging_reserved_bytes = int(
                2
                * num_layers
                * self.num_local_kv_branches
                * self.history_staging_tokens
                * num_kv_heads
                * head_size
                * dtype.itemsize
            )
        elif config.reuse_history_staging:
            if contiguous_kv_gather_enabled():
                # The same width build_block_table pads to: a sink or window
                # that is not a whole number of blocks spans one more block.
                window_blocks = visible_window_blocks(
                    chunk_size=config.chunk_size,
                    block_size=block_size,
                    sink_tokens=config.sink_chunks * config.chunk_size,
                    window_tokens=self.spec.sliding_window,
                )
                self.history_staging_tokens = (window_blocks + 1) * block_size
                self.history_staging_reserved_bytes = int(
                    2 * num_layers * self.history_staging_tokens * num_kv_heads * head_size * dtype.itemsize
                )
            else:
                _log.warning(
                    "reuse_history_staging is set but the contiguous K/V gather path (%s=1) is off: "
                    "staging has no consumer and is neither budgeted nor allocated.",
                    KV_GATHER_ENV,
                )
        required_bytes = partial(
            _session_required_bytes,
            scratch_reserved_bytes=self.scratch_reserved_bytes,
            superpage_reserved_bytes=self.superpage_reserved_bytes,
            history_staging_reserved_bytes=self.history_staging_reserved_bytes,
            cross_attention_bytes_per_session=self.cross_attention_bytes_per_session,
            model_owned_state_bytes_per_session=self.model_owned_state_bytes_per_session,
            managed_blocks_for=required_managed_blocks,
            page_size_bytes=page_size_bytes,
        )

        one_session_bytes = required_bytes(1)
        if one_session_bytes > available_bytes:
            raise ValueError(
                "AR-Diffusion available device memory cannot fit one session: "
                f"available={available_bytes} bytes, required={one_session_bytes} bytes "
                "(managed self-attention + cross-attention + scratch + model-owned state + K/V staging)."
            )
        self.memory_budget_bytes = max(self.configured_memory_budget_bytes, one_session_bytes)
        if self.memory_budget_bytes > self.configured_memory_budget_bytes:
            _log.warning(
                "AR-Diffusion raised the configured memory budget from %d to %d bytes "
                "to admit one session that fits actual free device memory",
                self.configured_memory_budget_bytes,
                self.memory_budget_bytes,
            )

        effective_capacity = 0
        effective_managed_blocks = 0
        for candidate in range(session_capacity, 0, -1):
            candidate_managed_blocks = required_managed_blocks(candidate)
            if required_bytes(candidate) <= self.memory_budget_bytes:
                effective_capacity = candidate
                effective_managed_blocks = candidate_managed_blocks
                break
        assert effective_capacity > 0

        self.session_capacity = effective_capacity
        self.cross_attention_reserved_bytes = self.cross_attention_bytes_per_session * effective_capacity
        self.model_owned_state_reserved_bytes = self.model_owned_state_bytes_per_session * effective_capacity
        self_attn_budget_bytes = (
            self.memory_budget_bytes
            - self.scratch_reserved_bytes
            - self.superpage_reserved_bytes
            - self.history_staging_reserved_bytes
            - self.cross_attention_reserved_bytes
            - self.model_owned_state_reserved_bytes
        )
        num_blocks = self_attn_budget_bytes // page_size_bytes
        assert num_blocks >= effective_managed_blocks
        if effective_capacity < session_capacity:
            _log.warning(
                "AR-Diffusion resident session capacity reduced from %d to %d by the KV memory budget",
                session_capacity,
                effective_capacity,
            )
        if self.cross_attention_reserved_bytes:
            _log.info(
                "AR-Diffusion cross-attn reservation: %.1f MiB/session × %d sessions = %.1f MiB",
                self.cross_attention_bytes_per_session / (1024 * 1024),
                effective_capacity,
                self.cross_attention_reserved_bytes / (1024 * 1024),
            )
        if self.model_owned_state_reserved_bytes:
            _log.info(
                "AR-Diffusion model-owned state reservation: %.1f MiB/session × %d sessions = %.1f MiB",
                self.model_owned_state_bytes_per_session / (1024 * 1024),
                effective_capacity,
                self.model_owned_state_reserved_bytes / (1024 * 1024),
            )

        layer_names = [f"ar_diffusion.layer.{i}" for i in range(num_layers)]
        self.manager = build_kv_manager(self.spec, layer_names, num_blocks, max_model_len)
        self.managed_num_blocks = num_blocks
        self.num_blocks = num_blocks
        self.num_blocks_total = self.managed_num_blocks + self.scratch_num_blocks + self.superpage_private_pages
        _log.info(
            "AR-Diffusion KV capacity: manager_tokens=%d allocatable_tokens=%d page_tokens=%d "
            "private_bytes=%d scratch_bytes=%d session_capacity=%d",
            num_blocks * block_size,
            (num_blocks - 1) * block_size,
            block_size,
            self.superpage_reserved_bytes,
            self.scratch_reserved_bytes,
            effective_capacity,
        )
        self.null_block_id = self.manager.block_pool.null_block.block_id

        # Allocate the per-layer paged K/V pools on the given device.
        # Per layer, ``[k_cache, v_cache]`` -- separate allocations; see
        # allocate_kv_pool_with_views for why they are not one tensor.
        self._kv_pools: list[list[torch.Tensor]] = []
        self._k_pools: list[torch.Tensor] = []
        self._v_pools: list[torch.Tensor] = []
        # reuse_history_staging: one contiguous (K, V) pair per layer, sized to the padded visible window this
        # cache admits and budgeted above, owned here next to the pools it stages from. Allocated outside any
        # capture and marked static, so compiled regions treat it as a stable input rather than a new tensor.
        self.history_staging: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.history_staging_state = HistoryStagingState()
        self.segmented_staging: list[SegmentedStaging] = []
        error: Exception | None = None
        try:
            self._allocate_storage()
        except Exception as exc:
            if segmented is None:
                raise
            error = exc
        if segmented is not None and not self.agree_segmented_allocation(error is None):
            self._kv_pools.clear()
            self._k_pools.clear()
            self._v_pools.clear()
            self.segmented_staging.clear()
            raise RuntimeError("AR-Diffusion segmented KV pool allocation failed on a worker") from error

    def _allocate_storage(self) -> None:
        if not self._allocate_tensors:
            return
        self._kv_pools, self._k_pools, self._v_pools = allocate_kv_pool_with_views(
            self.num_blocks_total,
            self.block_size,
            self.num_layers,
            self.num_kv_heads,
            self.head_size,
            self.dtype,
            self.device,
        )
        if self.history_staging_tokens and self.segmented_spec is None:
            self.history_staging = self._allocate_staging_layers(self.history_staging_tokens)
        if self.segmented_spec is not None:
            self.segmented_staging = [
                self._allocate_segmented_staging(self.segmented_spec.initial_staging_tokens)
                for _ in range(self.num_local_kv_branches)
            ]

    def _allocate_segmented_staging(self, tokens: int) -> SegmentedStaging:
        return SegmentedStaging(self._allocate_staging_layers(tokens), tokens)

    def _allocate_staging_layers(self, tokens: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        layers = []
        for _ in range(self.num_layers):
            shape = (tokens, self.num_kv_heads, self.head_size)
            pair = (
                torch.empty(shape, dtype=self.dtype, device=self.device),
                torch.empty(shape, dtype=self.dtype, device=self.device),
            )
            for buffer in pair:
                torch._dynamo.mark_static_address(buffer)
            layers.append(pair)
        return layers

    def agree_segmented_allocation(self, successful: bool) -> bool:
        """Return whether every sequence-parallel rank admitted the allocation."""
        return self._agree_staging_allocation(successful)

    def ensure_segmented_staging(self, kv_branch: str, tokens: int) -> None:
        """Grow unpinned conditioning storage outside capture after admission.

        Normal shapes never replace buffers. Growth keeps both old and new
        allocations alive until every sequence-parallel rank succeeds, so a
        rejected shape cannot invalidate another rank's committed history.
        """
        if not self.segmented_staging:
            raise RuntimeError("Segmented staging requires a configured pool device")
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare segmented KV staging outside CUDA graph capture")
        index = self._kv_branch_index(kv_branch)
        current = self.segmented_staging[index]
        if tokens <= current.capacity:
            return
        from vllm_omni.platforms import current_omni_platform

        per_token = 2 * self.num_layers * self.num_kv_heads * self.head_size * self.dtype.itemsize
        new_capacity = (tokens + 255) // 256 * 256
        new_bytes = new_capacity * per_token
        delta_bytes = (new_capacity - current.capacity) * per_token
        # The initial available-memory envelope reserves non-KV model state;
        # the live free-memory check also covers concurrent device allocations.
        fits = self.memory_budget_bytes + delta_bytes <= self.available_memory_bytes
        if self.device.type != "cpu":
            fits = fits and new_bytes <= current_omni_platform.get_free_memory(self.device)
        if not self.agree_segmented_allocation(fits):
            raise RuntimeError("AR-Diffusion memory budget cannot fit expanded segmented KV staging")
        replacement = None
        error: Exception | None = None
        try:
            replacement = self._allocate_segmented_staging(new_capacity)
        except Exception as exc:
            error = exc
        if not self.agree_segmented_allocation(error is None):
            del replacement
            raise RuntimeError("AR-Diffusion segmented KV staging allocation failed on a worker") from error
        assert replacement is not None
        self.segmented_staging[index] = replacement
        self.history_staging_reserved_bytes += delta_bytes
        self.memory_budget_bytes += delta_bytes

    def begin_segment(self, request_id: str, num_tokens: int) -> ARDiffusionRequestAdapter:
        """Allocate one immutable segment using the existing vLLM manager.

        Its adapter's whole sequence is the segment. It never advances a frame
        window: publication and retention are handled by segmented session
        state, and releasing the segment uses the normal manager free path.
        """
        if self.segmented_spec is None:
            raise RuntimeError("Segment allocations require a segmented KV capability")
        if num_tokens <= 0 or num_tokens > self.segmented_spec.max_pending_tokens:
            raise ValueError("Invalid segmented KV token count")
        if request_id in self._adapters:
            raise RuntimeError(f"Duplicate segmented KV allocation {request_id!r}")
        adapter = ARDiffusionRequestAdapter(request_id, chunk_size=num_tokens)
        self._adapters[request_id] = adapter
        try:
            self.allocate_token_slots(adapter, num_tokens)
        except BaseException:
            self.end_request(adapter)
            raise
        return adapter

    # -- cross-attention pool access -------------------------------------------
    # Cross-attn KV is static once populated — write once (from text encoder),
    # read many (every denoising step). Not managed through the paged block pool.

    def _kv_branch_index(self, kv_branch: str) -> int:
        try:
            return self._kv_branch_local_indices[kv_branch]
        except KeyError as exc:
            expected = tuple(self._kv_branch_local_indices)
            raise KeyError(f"Unknown AR-Diffusion KV branch {kv_branch!r}; expected {expected}") from exc

    def _cross_attention_pool(
        self,
        session_id: str,
        cache_name: str,
        kv_branch: str,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if cache_name not in self.cross_attention_lengths:
            raise KeyError(
                f"Unknown AR-Diffusion cross-attention cache {cache_name!r}; "
                f"expected {tuple(self.cross_attention_lengths)}"
            )
        self._kv_branch_index(kv_branch)
        session = self._cross_sessions.get(session_id)
        if session is None:
            raise RuntimeError(
                f"AR-Diffusion cross-attention cache {cache_name!r} for session {session_id!r} "
                "was read before it was populated"
            )
        pool = session.get(cache_name, {}).get(kv_branch)
        if pool is None:
            raise RuntimeError(
                f"AR-Diffusion cross-attention cache {cache_name!r} for session {session_id!r} "
                f"and KV branch {kv_branch!r} was read before it was populated"
            )
        return pool

    def is_cross_attention_populated(self, session_id: str, cache_name: str, kv_branch: str) -> bool:
        """Whether a complete logical-branch cache has been published."""
        if cache_name not in self.cross_attention_lengths:
            raise KeyError(
                f"Unknown AR-Diffusion cross-attention cache {cache_name!r}; "
                f"expected {tuple(self.cross_attention_lengths)}"
            )
        self._kv_branch_index(kv_branch)
        session = self._cross_sessions.get(session_id)
        return session is not None and kv_branch in session.get(cache_name, {})

    def populate_cross_attention(
        self,
        session_id: str,
        cache_name: str,
        kv_branch: str,
        layer_kv: Iterable[tuple[torch.Tensor, torch.Tensor]],
        *,
        publish_guard: Callable[[], AbstractContextManager[None]] | None = None,
    ) -> None:
        """Atomically populate one logical branch of a named cross-attention cache.

        ``layer_kv`` must yield exactly one ``(k, v)`` pair per model layer.
        Inputs have shape ``(B, length, local_kv_heads, head_size)``; batch zero
        is copied because AR-Diffusion currently supports one sequence per
        forward. The new cache is published only after every layer is copied,
        so failed projection/copy work cannot expose partially initialized KV.
        """
        try:
            length = self.cross_attention_lengths[cache_name]
        except KeyError as exc:
            raise KeyError(
                f"Unknown AR-Diffusion cross-attention cache {cache_name!r}; "
                f"expected {tuple(self.cross_attention_lengths)}"
            ) from exc
        self._kv_branch_index(kv_branch)
        session = self._cross_sessions.get(session_id)
        if session is None and len(self._cross_sessions) >= self.session_capacity:
            raise RuntimeError(
                "AR-Diffusion cross-attention session capacity exhausted; "
                "the runner must evict a session before allocating another"
            )
        if not self._allocate_tensors:
            raise RuntimeError("AR-Diffusion cross-attention tensors require a configured pool device")

        shape = (length, self.cross_attention_kv_heads[cache_name], self.head_size)
        expected_input_shape = (1, *shape)
        k_pool = [torch.empty(shape, dtype=self.dtype, device=self.device) for _ in range(self.num_layers)]
        v_pool = [torch.empty(shape, dtype=self.dtype, device=self.device) for _ in range(self.num_layers)]
        populated_layers = 0
        for layer_idx, (k, v) in enumerate(layer_kv):
            if layer_idx >= self.num_layers:
                raise ValueError(
                    f"AR-Diffusion cross-attention cache {cache_name!r} expected {self.num_layers} layers, "
                    f"got more than {self.num_layers}"
                )
            if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
                raise ValueError(
                    f"AR-Diffusion cross-attention cache {cache_name!r} layer {layer_idx} "
                    f"must yield torch.Tensor k/v, got {type(k).__name__} and {type(v).__name__}"
                )
            if tuple(k.shape) != expected_input_shape or tuple(v.shape) != expected_input_shape:
                raise ValueError(
                    f"AR-Diffusion cross-attention cache {cache_name!r} layer {layer_idx} expected "
                    f"k/v shape {expected_input_shape}, got {tuple(k.shape)} and {tuple(v.shape)}"
                )
            k_pool[layer_idx].copy_(k[0])
            v_pool[layer_idx].copy_(v[0])
            populated_layers += 1
        if populated_layers != self.num_layers:
            raise ValueError(
                f"AR-Diffusion cross-attention cache {cache_name!r} expected {self.num_layers} layers, "
                f"got {populated_layers}"
            )

        with publish_guard() if publish_guard is not None else nullcontext():
            if session is None:
                session = {}
                self._cross_sessions[session_id] = session
            session.setdefault(cache_name, {})[kv_branch] = (k_pool, v_pool)

    def read_cross_attention_kv(
        self,
        session_id: str,
        cache_name: str,
        layer_idx: int,
        kv_branch: str,
    ) -> dict[str, torch.Tensor | bool]:
        """Return a model-facing K/V dict for one named cross-attention pool."""
        k_pool, v_pool = self._cross_attention_pool(session_id, cache_name, kv_branch)
        return {
            "is_init": True,
            "k": k_pool[layer_idx].unsqueeze(0),
            "v": v_pool[layer_idx].unsqueeze(0),
        }

    def retain_cross_attention(self, session_id: str, cache_names: Collection[str]) -> None:
        """Release named cross-attention caches not retained by an internal reset."""
        session = self._cross_sessions.get(session_id)
        if session is None:
            return
        keep = set(cache_names)
        for cache_name in tuple(session):
            if cache_name not in keep:
                del session[cache_name]
        if not session:
            self._cross_sessions.pop(session_id, None)

    def release_cross_attention(self, session_id: str) -> None:
        """Release every named cross-attention allocation for one session."""
        self._cross_sessions.pop(session_id, None)

    def release_cross_attention_branch(self, session_id: str, cache_name: str, kv_branch: str) -> None:
        """Release one conditioning branch without touching the other branches."""
        session = self._cross_sessions.get(session_id)
        if session is None:
            return
        branches = session.get(cache_name)
        if branches is None:
            return
        branches.pop(kv_branch, None)
        if not branches:
            session.pop(cache_name, None)
        if not session:
            self._cross_sessions.pop(session_id, None)

    # -- request lifecycle ---------------------------------------------------

    def _require_current_adapter(self, adapter: ARDiffusionRequestAdapter) -> None:
        if self._adapters.get(adapter.request_id) is not adapter:
            raise RuntimeError(f"AR-Diffusion request {adapter.request_id!r} has no matching active adapter")

    def begin_request(self, request_id: str, *, prefill_prefix_tokens: int = 0) -> ARDiffusionRequestAdapter:
        if request_id in self._adapters:
            raise ValueError(f"AR-Diffusion request ID {request_id!r} is already active")
        adapter = ARDiffusionRequestAdapter(
            request_id,
            chunk_size=self.spec.chunk_size,
            prefill_prefix_tokens=prefill_prefix_tokens,
        )
        self._adapters[request_id] = adapter
        _log.debug("AR-Diffusion begin_request: req=%s prefill=%d", request_id, prefill_prefix_tokens)
        return adapter

    def finish_request(self, owner: ARDiffusionRequestAdapter) -> None:
        """Finish a call without releasing the session branch's history.

        Window/segment commit already applies the history policy. This backend
        has no additional per-call allocation to retire; the adapter remains
        installed until explicit history release, reset or close.
        """
        self._require_current_adapter(owner)

    def release_history(self, owner: ARDiffusionRequestAdapter) -> None:
        """Release one branch/segment allocation after computation stops."""
        adapter = owner
        self._require_current_adapter(adapter)
        _log.debug(
            "AR-Diffusion end_request: req=%s chunks=%d free=%d",
            adapter.request_id,
            adapter.completed_chunks,
            self.manager.block_pool.get_num_free_blocks(),
        )
        self.manager.free(adapter)
        self._adapters.pop(adapter.request_id, None)

    def end_request(self, adapter: ARDiffusionRequestAdapter) -> None:
        """Compatibility entry point for releasing an owner's entire history."""
        self.release_history(adapter)

    # -- per-chunk operations ------------------------------------------------

    def allocate_chunk(self, adapter: ARDiffusionRequestAdapter) -> list[int]:
        """Allocate a chunk's blocks (evicting out-of-window blocks first).

        Returns the request's compact storage block table.
        """
        table = self.allocate_token_slots(adapter, self.spec.chunk_size)
        resident = resident_block_ids(table, self.null_block_id)
        _log.debug(
            "AR-Diffusion allocate_chunk: req=%s chunk=%d table_len=%d resident=%d free=%d",
            adapter.request_id,
            adapter.completed_chunks,
            len(table),
            len(resident),
            self.manager.block_pool.get_num_free_blocks(),
        )
        return table

    def allocate_token_slots(self, adapter: ARDiffusionRequestAdapter, num_tokens: int) -> list[int]:
        """Allocate managed blocks for an in-flight video span without committing it."""
        self._require_current_adapter(adapter)
        if num_tokens <= 0:
            raise ValueError(f"num_tokens must be positive, got {num_tokens}")
        # vLLM clips slot allocation at max_model_len. Admit the entire
        # in-flight span in compact storage coordinates, independent of the
        # model's absolute frame positions.
        self.manager.max_model_len = max(self.manager.max_model_len, adapter.num_computed_tokens + num_tokens)
        blocks = self.manager.allocate_slots(adapter, num_new_tokens=num_tokens)
        if blocks is None:
            raise RuntimeError("AR-Diffusion KV pool exhausted while allocating paged attention slots")
        adapter._uncommitted_chunk_tokens += num_tokens
        return self.block_table(adapter)

    def block_table(self, adapter: ARDiffusionRequestAdapter) -> list[int]:
        self._require_current_adapter(adapter)
        return list(self.manager.get_block_ids(adapter.request_id)[0])

    def block_ids_at(self, adapter: ARDiffusionRequestAdapter, indices: Sequence[int]) -> list[int]:
        """Block ids at ``indices`` of the request's block table, without copying it.

        The table keeps a null entry for every evicted position, so it grows with
        the session. :meth:`block_table` reads every entry; this reads only the
        ones asked for, straight from the manager's own block list.
        """
        self._require_current_adapter(adapter)
        blocks = self.manager.get_blocks(adapter.request_id).blocks[0]
        return [blocks[index].block_id for index in indices]

    def chunk_write_slots(self, adapter: ARDiffusionRequestAdapter) -> torch.Tensor:
        """Slot mapping for the in-flight chunk — the K/V write target."""
        return chunk_slot_mapping(
            self.block_table(adapter),
            adapter.num_computed_tokens,
            self.spec.chunk_size,
            self.block_size,
        )

    def scratch_block_ids(self, kv_branch: str, start: int, count: int) -> list[int]:
        """Return KV-branch-local scratch block ids outside manager ownership."""
        if count < 0 or start < 0:
            raise ValueError(f"scratch start/count must be non-negative, got start={start}, count={count}")
        if start + count > self.scratch_blocks_per_kv_branch:
            raise RuntimeError(
                "AR-Diffusion paged attention scratch blocks exhausted: "
                f"need [{start}, {start + count}) of {self.scratch_blocks_per_kv_branch}. "
                "Declare max_scratch_tokens_per_branch in the pipeline capability "
                "or increase AR_DIFFUSION_KV_SCRATCH_BLOCKS_PER_BRANCH."
            )
        kv_branch_offset = self.scratch_blocks_per_kv_branch * self._kv_branch_index(kv_branch)
        base = self.managed_num_blocks + kv_branch_offset + start
        return list(range(base, base + count))

    def key_cache(self, layer_idx: int) -> torch.Tensor:
        return self._kv_pools[layer_idx][0]

    def value_cache(self, layer_idx: int) -> torch.Tensor:
        return self._kv_pools[layer_idx][1]

    def window_block_ids(self, adapter: ARDiffusionRequestAdapter) -> list[int]:
        """Resident (non-null) managed blocks visible to paged attention."""
        return [int(block_id) for block_id in resident_block_ids(self.block_table(adapter), self.null_block_id)]

    def commit_chunk(self, adapter: ARDiffusionRequestAdapter) -> None:
        """Advance the adapter by one chunk after its K/V is written.

        This standalone primitive is used by low-level manager tests. The
        paged-attention path uses :meth:`ARDiffusionKVState.commit_paged_context`,
        advances the adapter only after the forward succeeds. Call once per
        committed chunk, not per denoise step.
        """
        self._require_current_adapter(adapter)
        _log.debug("AR-Diffusion commit: req=%s before=%d", adapter.request_id, adapter.completed_chunks)
        adapter.on_chunk_committed()
        adapter._uncommitted_chunk_tokens = max(0, adapter._uncommitted_chunk_tokens - self.spec.chunk_size)
        self.manager.remove_skipped_blocks(
            adapter.request_id,
            adapter.num_computed_tokens,
            num_prompt_tokens=adapter.num_prompt_tokens,
        )
        window_manager = cast(ChunkWindowManager, self.manager.coordinator.single_type_managers[0])
        adapter.compacted_tokens += window_manager.compact_block_table(adapter.request_id)
        _log.debug("AR-Diffusion commit: req=%s after=%d", adapter.request_id, adapter.completed_chunks)

    # -- session fork (copy-on-write) ----------------------------------------

    def fork_at_last_commit(
        self,
        parent: ARDiffusionRequestAdapter,
        child_request_id: str,
    ) -> ARDiffusionRequestAdapter:
        """Fork a session branch's paged KV state at its last committed chunk.

        Copy-on-write over the paged pool: the child gets a copy of the
        parent's committed block table with reference counts incremented
        (``BlockPool.touch``), so both sessions read the same physical blocks.
        When the committed history ends on a block boundary, zero blocks are
        allocated and zero KV bytes move. When the history ends mid-block
        (chunk size not divisible by block size), the single partially-written
        tail block is copied into a private block for the child so neither
        branch can overwrite the other's continuation slots in place, while all
        full prefix blocks remain zero-copy shared.

        Divergence is automatic under the commit-once discipline: committed
        full blocks are never rewritten, and each session's next
        ``allocate_chunk`` appends fresh blocks visible only to that session.
        Window eviction and block-table compaction stay per-request; a physical
        block returns to the free queue only when its last holder releases it.

        Fork is only legal at a chunk-commit boundary: raises if the parent has
        allocated-but-uncommitted tokens or blocks, or if the cache uses
        segmented KV.
        """
        if self.segmented_spec is not None:
            raise RuntimeError("fork_at_last_commit is not supported for segmented KV caches")
        self._require_current_adapter(parent)
        if child_request_id in self._adapters:
            raise ValueError(f"fork target request_id already exists: {child_request_id}")

        st_manager = self.manager.coordinator.single_type_managers[0]
        parent_blocks = st_manager.req_to_blocks.get(parent.request_id)
        committed_logical_blocks = (parent.num_computed_tokens + self.block_size - 1) // self.block_size
        if parent_blocks is None:
            if committed_logical_blocks > 0:
                raise RuntimeError(f"unknown parent request in KV manager: {parent.request_id}")
            parent_blocks_list = []
        else:
            parent_blocks_list = list(parent_blocks)

        if parent._uncommitted_chunk_tokens != 0 or len(parent_blocks_list) != committed_logical_blocks:
            raise RuntimeError(
                "fork_at_last_commit requires a chunk-commit boundary: "
                f"parent has {len(parent_blocks_list)} allocated logical blocks and "
                f"{parent._uncommitted_chunk_tokens} uncommitted tokens for "
                f"{committed_logical_blocks} committed blocks"
            )

        child = ARDiffusionRequestAdapter(
            child_request_id,
            chunk_size=self.spec.chunk_size,
            prefill_prefix_tokens=parent._prefill,
        )
        child._completed_chunks = parent.completed_chunks
        child.compacted_tokens = parent.compacted_tokens

        tail_offset = parent.num_computed_tokens % self.block_size
        needs_private_tail = bool(parent_blocks_list) and tail_offset > 0 and not parent_blocks_list[-1].is_null
        if needs_private_tail:
            if self.manager.block_pool.get_num_free_blocks() < 1:
                raise RuntimeError("AR-Diffusion KV pool exhausted while copying partial tail block for fork")
            parent_tail = parent_blocks_list[-1]
            tail_copy = self.manager.block_pool.get_new_blocks(1)[0]
            try:
                for k_cache, v_cache in self._kv_pools:
                    k_cache[tail_copy.block_id, :tail_offset].copy_(k_cache[parent_tail.block_id, :tail_offset])
                    v_cache[tail_copy.block_id, :tail_offset].copy_(v_cache[parent_tail.block_id, :tail_offset])
            except BaseException:
                self.manager.block_pool.free_blocks([tail_copy])
                raise
            shared_prefix = parent_blocks_list[:-1]
            if shared_prefix:
                self.manager.block_pool.touch(shared_prefix)
            child_blocks = shared_prefix + [tail_copy]
        else:
            child_blocks = list(parent_blocks_list)
            if child_blocks:
                self.manager.block_pool.touch(child_blocks)

        if child_blocks or parent.request_id in st_manager.req_to_blocks:
            st_manager.req_to_blocks[child_request_id] = child_blocks
        if parent.request_id in st_manager.num_cached_block:
            st_manager.num_cached_block[child_request_id] = st_manager.num_cached_block[parent.request_id]
        self._adapters[child_request_id] = child

        _log.debug(
            "AR-Diffusion fork: parent=%s child=%s shared_blocks=%d private_tail=%s free=%d",
            parent.request_id,
            child_request_id,
            len(child_blocks) - int(needs_private_tail),
            needs_private_tail,
            self.manager.block_pool.get_num_free_blocks(),
        )
        return child

    # -- pool-backed K/V access --------------------------------------------

    def write_chunk_kv(
        self,
        layer_index: int,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        adapter: ARDiffusionRequestAdapter,
    ) -> None:
        """Write one layer's committed-chunk K/V into the pool."""
        slots = self.chunk_write_slots(adapter)
        _log.debug(
            "AR-Diffusion write: req=%s layer=%d chunk=%d shapes=%s dev=%s",
            adapter.request_id,
            layer_index,
            adapter.completed_chunks,
            (tuple(new_k.shape), tuple(new_v.shape)),
            slots.device,
        )
        pool_write_chunk(
            self._k_pools[layer_index],
            self._v_pools[layer_index],
            new_k,
            new_v,
            slots,
        )
