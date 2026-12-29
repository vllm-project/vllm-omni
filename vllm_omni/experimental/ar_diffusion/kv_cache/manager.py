# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Worker-local AR geometry and views over backend-owned KV pages."""

from __future__ import annotations

import os
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import KW_ONLY, dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.request import RequestStatus

from vllm_omni.diffusion.diffusion_kv.block_cache import DiffusionKVBlockBackend, DiffusionKVBlockCache
from vllm_omni.diffusion.diffusion_kv.layout import DiffusionKVBlockLayout, build_kv_cache_tensor
from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVWorkerState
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
    chunk_eviction_range,
    chunk_slot_mapping,
    compact_block_table,
    pool_write_chunk,
    resident_block_ids,
    window_write_blocks,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import SegmentedStaging

if TYPE_CHECKING:
    from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import ARDiffusionNoisyKVSpec, NoisyKVAdapter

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


@dataclass(eq=False)
class ARDiffusionRequestAdapter:
    """One branch's compact attention table and its absolute model position.

    The request fields also allow native KVCacheManager conformance checks.
    Only a successful chunk commit advances the model position.
    """

    request_id: str
    _: KW_ONLY
    chunk_size: int
    prefill_prefix_tokens: int = 0
    completed_chunks: int = field(default=0, init=False)
    compacted_tokens: int = field(default=0, init=False)
    block_ids: list[int] = field(default_factory=list, init=False)
    local_index: int = field(default=0, init=False)
    first_granted_block: int = field(default=0, init=False)
    block_hashes: list = field(default_factory=list, init=False)
    skip_reading_prefix_cache = True
    num_preemptions = 0
    status = RequestStatus.WAITING
    num_in_flight_tokens = 0

    @property
    def absolute_num_computed_tokens(self) -> int:
        """Cumulative model position, unaffected by storage compaction."""
        return self.prefill_prefix_tokens + self.completed_chunks * self.chunk_size

    @property
    def num_computed_tokens(self) -> int:
        """Committed position in the compact Worker block table."""
        return self.absolute_num_computed_tokens - self.compacted_tokens

    @property
    def num_tokens(self) -> int:
        """Storage position once the in-flight chunk is committed."""
        return self.num_computed_tokens + self.chunk_size

    @property
    def num_prompt_tokens(self) -> int:
        """The prefill prefix length (read by ``cache_blocks`` when caching)."""
        return self.prefill_prefix_tokens

    def on_chunk_committed(self) -> None:
        """Advance by one chunk. Call once per chunk, not per denoise step."""
        self.completed_chunks += 1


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


def build_kv_config(
    spec: ChunkWindowSpec,
    layer_names: Sequence[str],
    num_blocks: int,
    *,
    physical_num_blocks: int | None = None,
) -> KVCacheConfig:
    """Describe Scheduler capacity and Worker tensor placement in one config."""
    layer_names = list(layer_names)
    physical_num_blocks = num_blocks if physical_num_blocks is None else physical_num_blocks
    if num_blocks <= 0 or physical_num_blocks < num_blocks:
        raise ValueError(f"Invalid KV block capacities: managed={num_blocks}, physical={physical_num_blocks}")
    layer_config = ChunkWindowManager.layer_config(spec, sliding_window=spec.sliding_window)
    group = KVCacheGroup.from_layers(dict.fromkeys(layer_names, layer_config))
    tensors = [build_kv_cache_tensor(spec, physical_num_blocks, layer_names)]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=[group],
    )


def _plane_layer_names(prefix: str, num_planes: int, num_layers: int) -> list[str]:
    """Return the stable plane-major layer order used by Worker tensor views."""
    return [f"{prefix}.plane.{plane}.layer.{layer}" for plane in range(num_planes) for layer in range(num_layers)]


@dataclass
class HistoryStagingState:
    """What the staged history window currently holds: whose session and which visible blocks.

    Owned by the cache next to the buffers themselves; ``ARDiffusionPagedForwardContext`` reads it to decide
    whether a forward may keep the staged history and writes back what it staged.
    """

    adapter: Any | None = None  # weakref to the session adapter the window was staged for
    signature: tuple[Any, ...] | None = None


class ARDiffusionKVCache(KVCacheLifecycle[ARDiffusionRequestAdapter]):
    """Manage session views over backend-owned layer storage for one model.

    Build once per loaded model (dimensions known); then per request:
    ``begin_request`` → per chunk (``allocate_chunk`` → ``chunk_write_slots`` →
    [model writes K/V] → ``commit_chunk``) → ``end_request``.
    """

    def __init__(
        self,
        config: ARDiffusionKVConfig | None = None,
        *,
        num_layers: int | None = None,
        num_kv_heads: int | None = None,
        head_size: int | None = None,
        dtype: torch.dtype | None = None,
        block_size: int | None = None,
        max_model_len: int | None = None,
        available_bytes: int | None = None,
        kv_branches: tuple[ARDiffusionKVBranchSpec, ...] | None = None,
        session_capacity: int | None = None,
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
        noisy_spec: ARDiffusionNoisyKVSpec | None = None,
        max_batch_size: int = 1,
        gpu_memory_fraction: float = 1.0,
        layer_offset: int = 0,
        kv_backend: DiffusionKVBlockBackend | None = None,
    ) -> None:
        self.diffusion_kv_backend = kv_backend if kv_backend is not None else DiffusionKVBlockBackend()
        self._closed = False
        self.noisy: NoisyKVAdapter | None = None
        if noisy_spec is not None:
            if any(
                value is not None
                for value in (config, num_layers, num_kv_heads, head_size, block_size, max_model_len, kv_branches)
            ):
                raise ValueError("NoisyKV construction cannot include AR-Diffusion paged-cache arguments")
            if dtype is None or device is None:
                raise ValueError("NoisyKV construction requires dtype and device")
            self._init_noisy(
                noisy_spec, dtype, device, max_batch_size, gpu_memory_fraction, available_bytes, layer_offset
            )
            return

        if any(
            value is None
            for value in (
                config,
                num_layers,
                num_kv_heads,
                head_size,
                dtype,
                block_size,
                max_model_len,
                available_bytes,
                kv_branches,
                session_capacity,
            )
        ):
            raise ValueError("AR-Diffusion paged-cache construction is missing required geometry")
        assert config is not None
        assert num_layers is not None and num_kv_heads is not None and head_size is not None
        assert dtype is not None and block_size is not None and max_model_len is not None
        assert available_bytes is not None and kv_branches is not None and session_capacity is not None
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
                self.history_staging_tokens = (self.spec.visible_blocks + 1) * block_size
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

        layer_names = _plane_layer_names("ar_diffusion", 1, num_layers)
        num_blocks_total = num_blocks + self.scratch_num_blocks + self.superpage_private_pages
        self.kv_cache_config = build_kv_config(
            self.spec,
            layer_names,
            num_blocks,
            physical_num_blocks=num_blocks_total,
        )
        self.cache_manager = DiffusionKVWorkerState(self.kv_cache_config)
        self.num_blocks_total = num_blocks_total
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
        self.null_block_id = 0

        layout = DiffusionKVBlockLayout(
            num_layers=self.num_layers,
            num_blocks=self.num_blocks_total,
            tokens_per_block=self.block_size,
            num_heads=self.num_kv_heads,
            head_dim=self.head_size,
        )
        # reuse_history_staging: one contiguous (K, V) pair per layer, sized to the padded visible window this
        # cache admits and budgeted above, owned here next to the pools it stages from. Allocated outside any
        # capture and marked static, so compiled regions treat it as a stable input rather than a new tensor.
        self.history_staging: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.history_staging_state = HistoryStagingState()
        self.segmented_staging: list[SegmentedStaging] = []
        error: Exception | None = None
        if self.diffusion_kv_backend.block_cache is not None:
            raise RuntimeError("Diffusion KV block cache is already initialized")
        try:
            self.diffusion_kv_backend.initialize_block_cache(
                layout,
                kv_cache_config=self.kv_cache_config,
                dtype=dtype,
                device=device,
            )
            self._allocate_storage()
        except Exception as exc:
            if segmented is None:
                self.diffusion_kv_backend.release_block_cache()
                raise
            error = exc
        if segmented is not None and not self.agree_segmented_allocation(error is None):
            self.diffusion_kv_backend.release_block_cache()
            self.segmented_staging.clear()
            raise RuntimeError("AR-Diffusion segmented KV pool allocation failed on a worker") from error

    @classmethod
    def for_noisy(
        cls,
        spec: ARDiffusionNoisyKVSpec,
        *,
        dtype: torch.dtype,
        device: torch.device,
        max_batch_size: int,
        gpu_memory_fraction: float = 1.0,
        available_bytes: int | None = None,
        layer_offset: int = 0,
        kv_backend: DiffusionKVBlockBackend | None = None,
    ) -> ARDiffusionKVCache:
        """Build the same cache owner with NoisyKV layout and lifecycle policy."""
        return cls(
            dtype=dtype,
            device=device,
            noisy_spec=spec,
            max_batch_size=max_batch_size,
            gpu_memory_fraction=gpu_memory_fraction,
            available_bytes=available_bytes,
            layer_offset=layer_offset,
            kv_backend=kv_backend,
        )

    def _init_noisy(
        self,
        spec: ARDiffusionNoisyKVSpec,
        dtype: torch.dtype,
        device: torch.device,
        max_batch_size: int,
        gpu_memory_fraction: float,
        available_bytes: int | None,
        layer_offset: int,
    ) -> None:
        """Initialize NoisyKV storage under the common AR cache owner."""
        from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import NoisyKVAdapter

        if not 0.0 < gpu_memory_fraction <= 1.0:
            raise ValueError(f"gpu_memory_fraction must be in (0, 1], got {gpu_memory_fraction}")
        self.max_batch_size = max(1, max_batch_size)
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_layers = spec.num_layers
        self.num_kv_heads = spec.num_kv_heads
        self.head_size = spec.head_size
        self.block_size = spec.block_size
        self.capacity = self.max_batch_size * (spec.max_history_chunks + 2)
        layout = DiffusionKVBlockLayout(
            num_planes=spec.num_planes,
            num_layers=spec.num_layers,
            num_blocks=self.capacity + 1,
            tokens_per_block=spec.max_chunk_tokens,
            num_heads=spec.num_kv_heads,
            head_dim=spec.head_size,
        )
        self.reserved_bytes = layout.nbytes(dtype.itemsize)
        if available_bytes is not None and self.reserved_bytes > (budget := int(available_bytes * gpu_memory_fraction)):
            raise RuntimeError(f"NoisyKV budget too small: budget={budget} required_bytes={self.reserved_bytes}")

        window = spec.max_history_chunks + 2
        self.spec = ChunkWindowSpec(
            block_size=spec.max_chunk_tokens,
            chunk_size=spec.max_chunk_tokens,
            window_chunks=window,
            sliding_window=window * spec.max_chunk_tokens,
            num_kv_heads=spec.num_kv_heads,
            head_size=spec.head_size,
            dtype=dtype,
        )
        layer_names = _plane_layer_names("noisy", layout.num_planes, layout.num_layers)
        self.kv_cache_config = build_kv_config(self.spec, layer_names, layout.num_blocks)
        self.cache_manager = DiffusionKVWorkerState(self.kv_cache_config)
        self.noisy = NoisyKVAdapter(self, spec, layer_offset)
        self.diffusion_kv_backend.initialize_block_cache(
            layout,
            kv_cache_config=self.kv_cache_config,
            dtype=dtype,
            device=self.device,
        )

    @property
    def num_blocks(self) -> int:
        """Scheduler capacity, excluding Worker-private scratch and superpages."""
        return self.kv_cache_config.num_blocks

    @property
    def blocks(self) -> DiffusionKVBlockCache:
        """Borrow the backend's views while this model is loaded."""
        blocks = self.diffusion_kv_backend.block_cache
        if self._closed or blocks is None:
            raise RuntimeError("Diffusion KV storage is not initialized")
        return blocks

    def close(self) -> None:
        if self._closed:
            return
        self.cache_manager.close()
        self.diffusion_kv_backend.release_block_cache()
        self._closed = True

    def _allocate_storage(self) -> None:
        if not self._allocate_tensors:
            return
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
        self.cache_manager.require_current_sequence(adapter)

    def begin_request(self, request_id: str, *, prefill_prefix_tokens: int = 0) -> ARDiffusionRequestAdapter:
        adapter = ARDiffusionRequestAdapter(
            request_id,
            chunk_size=self.spec.chunk_size,
            prefill_prefix_tokens=prefill_prefix_tokens,
        )
        self.cache_manager.register_sequence(adapter)
        _log.debug("AR-Diffusion begin_request: req=%s prefill=%d", request_id, prefill_prefix_tokens)
        return adapter

    def finish_request(self, owner: ARDiffusionRequestAdapter) -> None:
        """Finish a call without releasing the session branch's history.

        Window/segment commit already applies the history policy. This backend
        has no additional per-call allocation to retire; the adapter remains
        installed until explicit history release, reset or close.
        """
        self.cache_manager.require_current_sequence(owner)

    def release_history(self, owner: ARDiffusionRequestAdapter) -> None:
        """Release one branch/segment allocation after computation stops."""
        self.cache_manager.release(owner)

    end_request = release_history

    def allocate_chunk(self, adapter: ARDiffusionRequestAdapter) -> list[int]:
        return self.allocate_token_slots(adapter, self.spec.chunk_size)

    def allocate_token_slots(self, adapter: ARDiffusionRequestAdapter, num_tokens: int) -> list[int]:
        """Extend the logical attention view at the current committed position."""
        if num_tokens <= 0:
            raise ValueError(f"num_tokens must be positive, got {num_tokens}")
        table = self.block_table(adapter)
        count = -(-(adapter.num_computed_tokens + num_tokens) // self.block_size) - len(table)
        if count <= 0:
            return table
        if self.cache_manager.pages is None:
            table.extend(self.cache_manager.available_pages(count))
        else:
            (pages,) = self.cache_manager.pages.values()
            start = adapter.compacted_tokens // self.block_size + len(table) - adapter.first_granted_block
            table.extend(
                window_write_blocks(self.spec, pages, self.num_local_kv_branches, adapter.local_index, start, count)
            )
        return table

    def block_table(self, adapter: ARDiffusionRequestAdapter) -> list[int]:
        self._require_current_adapter(adapter)
        return adapter.block_ids

    def block_ids_at(self, adapter: ARDiffusionRequestAdapter, indices: Sequence[int]) -> list[int]:
        """Gather only the visible positions without copying the full table."""
        table = self.block_table(adapter)
        return [table[index] for index in indices]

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
        base = self.num_blocks + kv_branch_offset + start
        return list(range(base, base + count))

    def key_cache(self, layer_idx: int) -> torch.Tensor:
        return self.diffusion_kv_backend.layer_storage(layer_idx).keys

    def value_cache(self, layer_idx: int) -> torch.Tensor:
        return self.diffusion_kv_backend.layer_storage(layer_idx).values

    def window_block_ids(self, adapter: ARDiffusionRequestAdapter) -> list[int]:
        """Resident (non-null) managed blocks visible to paged attention."""
        return resident_block_ids(self.block_table(adapter), self.null_block_id)

    def commit_chunk(self, adapter: ARDiffusionRequestAdapter) -> None:
        """Advance the compact attention table after a successful chunk write."""
        table = self.block_table(adapter)
        adapter.on_chunk_committed()
        start, end = chunk_eviction_range(self.spec, adapter.num_computed_tokens)
        if end > start:
            table[start:end] = [0] * (min(end, len(table)) - start)
        adapter.compacted_tokens += compact_block_table(self.spec, table)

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
        pool_write_chunk(
            self.blocks.key_pools[layer_index],
            self.blocks.value_pools[layer_index],
            new_k,
            new_v,
            slots,
        )
