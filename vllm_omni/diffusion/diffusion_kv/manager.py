# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from itertools import count, islice
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar, cast

from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request

from vllm_omni.diffusion.diffusion_kv.metadata import (
    DiffusionKVCommit,
    DiffusionKVMetadata,
    DiffusionKVSequenceMetadata,
)
from vllm_omni.diffusion.diffusion_kv.policy import (
    DiffusionKVAdmissionError,
    DiffusionKVHistory,
    DiffusionKVPolicy,
    MoTKVPolicy,
)
from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest
from vllm_omni.diffusion.diffusion_kv.streaming import DiffusionKVRequirement, StreamingKVConfig, StreamingKVGrant

if TYPE_CHECKING:
    from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput
    from vllm_omni.diffusion.worker.utils import BaseRunnerOutput

HistoryT = TypeVar("HistoryT", bound=DiffusionKVHistory)


class _WorkerSequence(Protocol):
    @property
    def request_id(self) -> str: ...

    @property
    def block_ids(self) -> Sequence[int]: ...


SequenceT = TypeVar("SequenceT", bound=DiffusionKVRequest | _WorkerSequence)


class _SequenceRegistry(Generic[SequenceT]):
    """Reject duplicate activation and stale handles on either side of a dispatch."""

    def __init__(self) -> None:
        self.sequences: dict[str, SequenceT] = {}

    def register_sequence(self, sequence: SequenceT) -> None:
        if sequence.request_id in self.sequences:
            raise ValueError(f"Diffusion KV request ID {sequence.request_id!r} is already active")
        self.sequences[sequence.request_id] = sequence

    def require_current_sequence(self, sequence: SequenceT) -> None:
        """Validate an adapter against the manager's active sequence registry."""
        if self.sequences.get(sequence.request_id) is not sequence:
            raise RuntimeError(f"Diffusion KV request {sequence.request_id!r} has no matching active adapter")


class DiffusionKVWorkerState(_SequenceRegistry[_WorkerSequence]):
    """Execution bindings and session lifetimes over Scheduler-owned pages."""

    def __init__(self, config: KVCacheConfig) -> None:
        super().__init__()
        self.num_blocks = config.num_blocks
        self.histories: OrderedDict[str, DiffusionKVHistory] = OrderedDict()
        self.active_histories: dict[str, DiffusionKVHistory] = {}
        self.pages: dict[str, tuple[int, ...]] | None = None
        self.retiring_owner: str | None = None

    @contextmanager
    def bind_pages(self, pages: dict[str, tuple[int, ...]], retiring_owner: str | None = None) -> Iterator[None]:
        if self.pages is not None:
            raise RuntimeError("Overlapping Scheduler KV dispatches")
        self.pages = pages
        self.retiring_owner = retiring_owner
        try:
            yield
        finally:
            self.pages = None
            self.retiring_owner = None

    def get_num_free_blocks(self) -> int:
        return self.num_blocks - 1 - sum(bool(page) for seq in self.sequences.values() for page in seq.block_ids)

    def available_pages(self, count: int) -> tuple[int, ...]:
        """Pack variable-length segments or serve standalone warmup without a dispatch."""
        pages: Sequence[int]
        if self.pages is None:
            pages = range(1, self.num_blocks)
        else:
            (pages,) = self.pages.values()
        occupied = {page for seq in self.sequences.values() for page in seq.block_ids}
        selected = tuple(islice((page for page in pages if page not in occupied), count))
        if len(selected) != count:
            raise RuntimeError(f"KV pool exhausted, need {count} pages")
        return selected

    def release(self, owner: _WorkerSequence) -> None:
        self.require_current_sequence(owner)
        del self.sequences[owner.request_id]

    def get_or_create_history(
        self,
        owner: str,
        create: Callable[[], HistoryT],
        *,
        capacity: int | None = None,
        evict: Callable[[str], None] | None = None,
    ) -> HistoryT:
        if not owner:
            raise ValueError(f"Invalid diffusion KV history owner {owner!r}")
        if capacity is not None and capacity <= 0:
            raise ValueError("Diffusion KV history capacity must be positive")
        history = self.histories.get(owner)
        if history is None:
            if self.retiring_owner is not None or (capacity is not None and len(self.histories) >= capacity):
                oldest = self.retiring_owner if self.pages is not None else next(iter(self.histories))
                if oldest is None or oldest not in self.histories:
                    raise RuntimeError("Missing Scheduler KV eviction target")
                if oldest in self.active_histories:
                    raise RuntimeError("Cannot evict an active diffusion KV history")
                (evict or self.release_history)(oldest)
                if oldest in self.histories:
                    raise RuntimeError("Diffusion KV eviction did not release its history")
            history = create()
            self.histories[owner] = history
        self.histories.move_to_end(owner)
        return cast(HistoryT, history)

    def activate_history(self, owner: str, history: DiffusionKVHistory) -> None:
        if not owner:
            raise ValueError(f"Invalid diffusion KV history owner {owner!r}")
        if owner in self.active_histories:
            raise RuntimeError(f"Noisy KV owner {owner!r} already has an active request")
        self.histories[owner] = history
        self.active_histories[owner] = history

    def deactivate_history(self, owner: str, history: DiffusionKVHistory) -> None:
        active = self.active_histories.get(owner)
        if active is not None and active is not history:
            raise RuntimeError(f"Noisy KV owner {owner!r} is active in another state")
        self.active_histories.pop(owner, None)

    def forget_history(self, owner: str, history: DiffusionKVHistory) -> None:
        self.deactivate_history(owner, history)
        self.histories.pop(owner, None)

    def finish_request(self, owner: str) -> None:
        history = self.histories.get(owner)
        if history is not None:
            history.finish_request(owner)

    def release_history(self, owner: str) -> None:
        history = self.histories.get(owner)
        if history is None:
            return
        if owner in self.active_histories:
            history.finish_request(owner)
        history.release_history(owner)
        self.forget_history(owner, history)

    def close(self) -> None:
        for owner in tuple(self.histories):
            self.release_history(owner)
        for sequence in tuple(self.sequences.values()):
            self.release(sequence)


class DiffusionKVCacheManager(_SequenceRegistry[DiffusionKVRequest]):
    """Scheduler-owned reservations for complete requests and streaming executions."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        *,
        policy: DiffusionKVPolicy | None = None,
        max_model_len: int | None = None,
        scheduler_block_size: int | None = None,
        hash_block_size: int | None = None,
        max_in_flight_tokens: int | None = None,
        enable_prefix_caching: bool = False,
        prefix_caching_hash_algo: str = "sha256",
    ) -> None:
        self._requests: dict[str, tuple[tuple[DiffusionKVRequest, ...], DiffusionKVMetadata]] = {}
        self._generations = count(1)
        self._streaming_specs: tuple[StreamingKVConfig, ...] = ()
        self._histories: list[OrderedDict[str, tuple[int, ...]]] = []
        self._pending: list[dict[str, StreamingKVGrant]] = []
        self._held: dict[int, KVCacheBlock] = {}
        self._cancelled: set[str] = set()
        self.enable_prefix_caching = enable_prefix_caching
        if max_model_len is None or scheduler_block_size is None or hash_block_size is None:
            raise ValueError("Diffusion KV requires max_model_len, scheduler_block_size and hash_block_size")
        if max_model_len <= 0:
            raise ValueError(f"max_model_len must be positive, got {max_model_len}")
        if kv_cache_config.num_blocks <= 0 or not kv_cache_config.kv_cache_groups:
            raise ValueError("Diffusion KVCacheConfig must contain a positive block pool and at least one group")
        if scheduler_block_size <= 0 or hash_block_size <= 0:
            raise ValueError("scheduler_block_size and hash_block_size must be positive")
        if max_in_flight_tokens is not None and max_in_flight_tokens <= 0:
            raise ValueError(f"max_in_flight_tokens must be positive when provided, got {max_in_flight_tokens}")
        self._hash_function = get_hash_fn_by_name(prefix_caching_hash_algo)
        super().__init__()
        self.policy = policy or MoTKVPolicy()
        self.native_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=max_model_len,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            max_in_flight_tokens=max_in_flight_tokens,
            enable_caching=enable_prefix_caching,
        )
        self.max_model_len = max_model_len
        self.hash_block_size = hash_block_size
        self._empty_pool_num_free_blocks = self.native_manager.block_pool.get_num_free_blocks()

    def finish_request(self, owner: str) -> None:
        if self.has_request(owner):
            self.publish_request(owner)

    @classmethod
    def for_streaming(cls, specs: Sequence[StreamingKVConfig]) -> DiffusionKVCacheManager:
        config = min((spec.config for spec in specs), key=lambda config: config.num_blocks)
        size = specs[0].block_size
        if any(spec.block_size != size or spec.max_batch_size <= 0 for spec in specs):
            raise ValueError("Streaming KV requires a common block size and positive batch sizes")
        capacities = [s.policy.session_capacity for s in specs if s.policy.session_capacity is not None]
        if capacities:
            capacity = min(capacities)
            if len(capacities) != len(specs) or capacity <= 0:
                raise ValueError("Inconsistent streaming KV session limits")
            specs = [replace(s, policy=replace(s.policy, session_capacity=capacity)) for s in specs]
        manager = cls(
            config,
            policy=specs[0].policy,
            max_model_len=config.num_blocks * size,
            scheduler_block_size=size,
            hash_block_size=size,
        )
        manager._streaming_specs = tuple(specs)
        manager._histories = [OrderedDict()] * len(specs)
        return manager

    @property
    def is_streaming(self) -> bool:
        return self.policy.is_streaming

    def schedule(self, output: DiffusionSchedulerOutput) -> None:
        if output.scheduled_request_ids:
            self.policy.schedule(self, output)

    def reserve_undo(self, owner: str) -> tuple[dict[str, DiffusionKVMetadata], ...]:
        return self._reserve(
            [
                [DiffusionKVRequirement(owner, owner, spec.undo_blocks if owner in history else 0, undo=True)]
                for spec, history in zip(self._streaming_specs, self._histories, strict=True)
            ]
        )

    def _reserve(self, targets: list[list[DiffusionKVRequirement]]) -> tuple[dict[str, DiffusionKVMetadata], ...]:
        if self._pending:
            raise RuntimeError("Previous streaming KV execution has not retired")
        generation = next(self._generations)
        try:
            tables: list[dict[str, DiffusionKVMetadata]] = []
            for rank, requests in enumerate(targets):
                history = self._histories[rank]
                spec = self._streaming_specs[rank]
                if (
                    rank
                    and requests == targets[0]
                    and history == self._histories[0]
                    and spec.max_batch_size == self._streaming_specs[0].max_batch_size
                ):
                    self._pending.append(self._pending[0])
                    tables.append(tables[0])
                    continue
                grants = self._grant(requests, history, generation, spec.max_batch_size)
                self._pending.append(grants)
                tables.append({rid: grant.metadata(spec.block_size) for rid, grant in grants.items()})
            return tuple(tables)
        except Exception:
            self._retire()
            raise

    def _grant(
        self,
        targets: list[DiffusionKVRequirement],
        history: OrderedDict[str, tuple[int, ...]],
        generation: int,
        max_batch_size: int,
    ) -> dict[str, StreamingKVGrant]:
        available: Iterator[int] = iter(())
        if self._pending or any(other is not history for other in self._histories):
            resident = {page for pages in history.values() for page in pages}
            available = (page for page in tuple(self._held) if page not in resident)
        grants = {}
        lanes: list[tuple[int, ...]] = []
        for target in sorted(targets, key=lambda t: (t.temporary, -t.num_blocks)):
            retained = history.get(target.victim or target.owner_id, ())
            if target.temporary and len(lanes) >= max_batch_size:
                pages = lanes[len(lanes) % max_batch_size][: target.num_blocks]
            else:
                reuse = retained[: target.num_blocks] if target.reuse else ()
                count = target.num_blocks - len(reuse)
                fresh = tuple(islice(available, count))
                if len(fresh) < count:
                    blocks = self.policy.reserve_blocks(self.native_manager, count - len(fresh))
                    self._held.update((block.block_id, block) for block in blocks)
                    fresh += tuple(block.block_id for block in blocks)
                pages = fresh + reuse
            if target.temporary:
                lanes.append(pages)
            grants[target.request_id] = StreamingKVGrant(target, generation, pages, retained)
        return grants

    def _retire(self) -> None:
        """Keep one reference per ID until the last Worker drops it."""
        if self._held:
            histories = {id(history): history for history in self._histories}
            live = {page for history in histories.values() for pages in history.values() for page in pages}
            released = [self._held.pop(page) for page in self._held.keys() - live]
            self.policy.release_blocks(self.native_manager, released)
        self._pending.clear()
        self._cancelled.clear()

    def _commit(self, updates: list[list[DiffusionKVCommit]]) -> None:
        histories: list[OrderedDict[str, tuple[int, ...]]] = []
        for previous, grants, commits in zip(self._histories, self._pending, updates, strict=True):
            if histories and grants is self._pending[0] and commits == updates[0]:
                histories.append(histories[0])
                continue
            history = previous.copy()
            histories.append(history)
            for commit in commits:
                if not commit.admitted:
                    continue
                target = grants[commit.request_id].target
                owner = target.owner_id
                if target.victim is not None:
                    history.pop(target.victim, None)
                cancelled = owner == commit.request_id and owner in self._cancelled
                if cancelled or not (commit.block_ids or commit.keep_owner or target.undo):
                    history.pop(owner, None)
                else:
                    history[owner] = commit.block_ids
                    if not target.undo:
                        history.move_to_end(owner)
        self._histories = histories
        self._retire()

    def update(
        self, output: DiffusionSchedulerOutput, results: BaseRunnerOutput, completed: Iterable[str] = ()
    ) -> None:
        self.policy.update(self, output, results, completed)

    def cancel(self, rid: str) -> None:
        if not self.is_streaming:
            return
        if any(rid in grants for grants in self._pending):
            self._cancelled.add(rid)
        else:
            self.release_history(rid)

    def undo(self, owner: str, replies: Sequence[object]) -> None:
        if not self._pending or len(replies) != len(self._pending):
            raise RuntimeError("Missing rank-local KV undo confirmation")
        updates: list[list[DiffusionKVCommit]] = []
        frames = set()
        for grants, reply in zip(self._pending, replies, strict=True):
            grant = grants.get(owner)
            if grant is None or not grant.target.undo:
                raise RuntimeError("Missing streaming KV undo reservation")
            if not isinstance(reply, dict) or "frame_start" not in reply:
                raise RuntimeError("Missing rank-local KV undo confirmation")
            frame = reply["frame_start"]
            if frame is not None and (type(frame) is not int or frame < 0):
                raise RuntimeError("Invalid streaming KV undo frame boundary")
            frames.add(frame)
            updates.append([])
            if frame is not None:
                commit = reply.get("kv_commit")
                if not isinstance(commit, DiffusionKVCommit) or not commit.admitted:
                    raise RuntimeError("Missing rank-local KV undo commit")
                grant.validate(commit)
                updates[-1].append(commit)
        if len(frames) != 1:
            raise RuntimeError("Streaming KV ranks disagree on the undo frame boundary")
        self._commit(updates)
        for reply in replies:
            if isinstance(reply, dict):
                reply.pop("kv_commit", None)

    def release_history(self, owner: str) -> None:
        self.policy.release_history(self, owner)

    def _prepare_block_hashes(self, requests: Sequence[DiffusionKVRequest]) -> None:
        if not self.enable_prefix_caching:
            return
        for request in requests:
            request.build_block_hashes(self.hash_block_size, self._hash_function)

    def _clip_computed_blocks(
        self,
        blocks: KVCacheBlocks,
        *,
        hit_len: int,
        cached_prefix_len: int,
    ) -> KVCacheBlocks:
        if cached_prefix_len == hit_len:
            return blocks
        clipped_groups: list[list[KVCacheBlock]] = []
        for group_blocks, cache_group in zip(
            blocks.blocks,
            self.native_manager.kv_cache_config.kv_cache_groups,
            strict=True,
        ):
            block_size = int(cache_group.block_size)
            if cached_prefix_len % block_size:
                raise RuntimeError(
                    "Diffusion prefix hit is not aligned to a native cache group: "
                    f"cached_prefix_len={cached_prefix_len}, block_size={block_size}"
                )
            keep_blocks = cached_prefix_len // block_size
            if keep_blocks > len(group_blocks):
                raise RuntimeError(
                    "Native prefix lookup returned too few blocks for the common CFG boundary: "
                    f"required={keep_blocks}, returned={len(group_blocks)}"
                )
            clipped_groups.append(list(group_blocks[:keep_blocks]))
        return self.native_manager.create_kv_cache_blocks(tuple(clipped_groups))

    @staticmethod
    def _unique_blocks(block_sets: Sequence[KVCacheBlocks]) -> list[KVCacheBlock]:
        unique: dict[int, KVCacheBlock] = {}
        for blocks in block_sets:
            for group in blocks.blocks:
                for block in group:
                    if not block.is_null:
                        unique[id(block)] = block
        return list(unique.values())

    def _required_suffix_blocks(
        self,
        requests: Sequence[DiffusionKVRequest],
        computed_blocks: Sequence[KVCacheBlocks],
        cached_prefix_len: int,
    ) -> int:
        """Count new pages across CFG rows, excluding already counted prefix hits."""
        coordinator = self.native_manager.coordinator
        suffix_blocks = 0
        for request, hit in zip(requests, computed_blocks, strict=True):
            native_required = coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=request.num_tokens,
                new_computed_blocks=hit.blocks,
                num_encoder_tokens=0,
                total_computed_tokens=cached_prefix_len,
                num_local_computed_tokens=cached_prefix_len,
                num_tokens_main_model=request.num_tokens,
                apply_admission_cap=True,
            )
            evictable_hits = sum(block.ref_cnt == 0 and not block.is_null for group in hit.blocks for block in group)
            suffix_blocks += max(native_required - evictable_hits, 0)
        return suffix_blocks

    def has_request(self, public_request_id: str) -> bool:
        return public_request_id in self._requests

    def reserve_request(
        self,
        public_request_id: str,
        kv_requests: Sequence[DiffusionKVRequest],
    ) -> DiffusionKVMetadata | None:
        """Reserve all CFG sequences or roll back the complete public request."""

        native = self.native_manager
        if not public_request_id:
            raise ValueError("public_request_id must be non-empty")
        if public_request_id in self._requests:
            raise ValueError(f"Diffusion KV request {public_request_id!r} is already allocated")
        requests = tuple(kv_requests)
        if not requests:
            raise ValueError("Diffusion KV allocation requires at least one sequence")

        sequence_ids = [request.sequence_id for request in requests]
        internal_ids = [request.request_id for request in requests]
        expected_sequence_ids = list(range(len(requests)))
        if sequence_ids != expected_sequence_ids:
            raise ValueError(
                "Diffusion KV requests must be ordered by contiguous sequence_id values: "
                f"expected={expected_sequence_ids}, got={sequence_ids}"
            )
        if len(internal_ids) != len(set(internal_ids)):
            raise ValueError(f"Diffusion KV internal request IDs must be unique, got {internal_ids}")
        conflicts = self.sequences.keys() & internal_ids
        if conflicts:
            raise ValueError(f"Diffusion KV internal request IDs are already allocated: {sorted(conflicts)}")
        for request in requests:
            if request.kv_contexts:
                raise DiffusionKVAdmissionError("independent DiffusionKVContext allocation is not implemented yet")
            if request.seq_len > self.max_model_len:
                raise DiffusionKVAdmissionError(
                    f"Diffusion KV sequence {request.request_id!r} exceeds max_model_len: "
                    f"seq_len={request.seq_len}, max_model_len={self.max_model_len}"
                )

        self._prepare_block_hashes(requests)
        hit_results = [native.get_computed_blocks(cast(Request, request)) for request in requests]
        cached_prefix_len = min(result[1] for result in hit_results)
        computed_blocks = [
            self._clip_computed_blocks(
                result[0],
                hit_len=result[1],
                cached_prefix_len=cached_prefix_len,
            )
            for result in hit_results
        ]
        pinned_blocks = self._unique_blocks(computed_blocks)
        required_blocks = len(pinned_blocks) + self._required_suffix_blocks(
            requests, computed_blocks, cached_prefix_len
        )
        if required_blocks > self._empty_pool_num_free_blocks:
            raise DiffusionKVAdmissionError(
                f"Diffusion KV request {public_request_id!r} cannot fit even when the block pool is empty: "
                f"required_blocks={required_blocks}, available_blocks={self._empty_pool_num_free_blocks}; "
                "increase KV cache capacity or reduce the request sequence count/length"
            )

        sequence_metadata: list[DiffusionKVSequenceMetadata] = []
        if pinned_blocks:
            # All CFG lookups happen before allocation so they can share one
            # execution boundary. Pin every distinct hit until each native
            # allocation has taken its own reference; otherwise an earlier
            # branch's miss allocation could evict a later branch's hit.
            self.policy.retain_blocks(native, pinned_blocks)
        try:
            for request, hit, blocks in zip(requests, hit_results, computed_blocks, strict=True):
                self.register_sequence(request)
                request.shared_prefix_boundary = hit[2]
                if not self.policy.allocate(native, request, blocks, cached_prefix_len):
                    return None
                request.num_computed_tokens = cached_prefix_len
                sequence_metadata.append(
                    DiffusionKVSequenceMetadata(
                        sequence_id=request.sequence_id,
                        prefix_len=request.prefix_len,
                        target_len=request.target_len,
                        seq_len=request.seq_len,
                        block_ids=self.policy.block_ids(native, request),
                        cached_prefix_len=cached_prefix_len,
                    )
                )
            metadata = DiffusionKVMetadata(
                request_id=public_request_id,
                allocation_generation=next(self._generations),
                sequences=tuple(sequence_metadata),
            )
            self._requests[public_request_id] = (requests, metadata)
            return metadata
        finally:
            if public_request_id not in self._requests:
                for request in reversed(requests):
                    if self.sequences.get(request.request_id) is request:
                        self.release(request)
            if pinned_blocks:
                self.policy.release_blocks(native, reversed(pinned_blocks))

    def publish_request(self, public_request_id: str) -> None:
        """Publish successfully materialized, block-aligned stable prefixes."""

        if not self.enable_prefix_caching:
            return
        try:
            requests, _ = self._requests[public_request_id]
        except KeyError as exc:
            raise KeyError(f"Diffusion KV request {public_request_id!r} is not allocated") from exc
        for request in requests:
            publishable_prefix_len = min(
                request.prefix_len // self.hash_block_size * self.hash_block_size,
                len(request.block_hashes) * self.hash_block_size,
            )
            if publishable_prefix_len > 0:
                self.native_manager.cache_blocks(cast(Request, request), publishable_prefix_len)

    def get_metadata(self, public_request_id: str) -> DiffusionKVMetadata:
        try:
            return self._requests[public_request_id][1]
        except KeyError as exc:
            raise KeyError(f"Diffusion KV request {public_request_id!r} is not allocated") from exc

    def release(self, owner: DiffusionKVRequest) -> None:
        self.require_current_sequence(owner)
        self.policy.release(self.native_manager, owner)
        del self.sequences[owner.request_id]

    def free_request(self, public_request_id: str) -> None:
        allocation = self._requests.pop(public_request_id, None)
        if allocation is not None:
            for request in reversed(allocation[0]):
                self.release(request)

    def close(self) -> None:
        for history in self._histories:
            history.clear()
        self._retire()
        for public_request_id in tuple(self._requests):
            self.free_request(public_request_id)
        for sequence in tuple(self.sequences.values()):
            self.release(sequence)
