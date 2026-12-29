# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-facing session state backed by paged AR-Diffusion KV storage."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

from vllm_omni.experimental.ar_diffusion.kv_cache.conditioning import ConditioningKVScope
from vllm_omni.experimental.ar_diffusion.kv_cache.first_block import FirstBlockKVSnapshot
from vllm_omni.experimental.ar_diffusion.kv_cache.lifecycle import KVBackend, KVCacheLifecycle
from vllm_omni.experimental.ar_diffusion.kv_cache.paged import compute_slot_mapping
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import (
    ARDiffusionPagedForwardContext,
    ARDiffusionPagedLayerContext,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ARDiffusionSegmentedKVState


@dataclass(frozen=True)
class PagedKVTask:
    """One legacy paged-attention request to prepare and optionally commit."""

    kv_branch: str
    seq_len: int
    commit_current: bool
    defer_allocation: bool = False


if TYPE_CHECKING:
    from vllm_omni.experimental.ar_diffusion.kv_cache.manager import (
        ARDiffusionKVCache,
        ARDiffusionRequestAdapter,
    )
    from vllm_omni.experimental.ar_diffusion.worldkv import WorldKV, WorldKVConfig

_log = init_logger(__name__)


class ARDiffusionKVState(KVBackend[PagedKVTask, list[ARDiffusionPagedLayerContext]], KVCacheLifecycle[str]):
    """Runner-owned KV state for one session and any number of KV branches.

    KV branches are addressed by the names in ``ARDiffusionKVCacheSpec``. Each
    branch owns an independent request adapter and therefore independent
    resident self-attention blocks. Named cross-attention allocations are also
    session-scoped and are released by :meth:`close`.
    """

    def __init__(
        self,
        kv_cache: ARDiffusionKVCache,
        session_id: str,
        adapters: Mapping[str, ARDiffusionRequestAdapter],
        *,
        num_layers: int,
    ) -> None:
        expected = tuple(kv_branch.name for kv_branch in kv_cache.kv_branches)
        if set(adapters) != set(expected):
            raise ValueError(
                "AR-Diffusion session adapters must match the configured KV branches; "
                f"expected {expected}, got {tuple(adapters)}"
            )
        self.kv_cache = kv_cache
        self.session_id = session_id
        self.adapters = dict(adapters)
        for branch in kv_cache.kv_branches:
            self.adapters[branch.name].local_index = branch.local_index
        self.num_layers = num_layers
        self._paged_pending: dict[str, ARDiffusionPagedForwardContext | None] = dict.fromkeys(expected)
        self._paged_tasks: dict[str, PagedKVTask] = {}
        self._closed = False
        self._segments: dict[str, ARDiffusionSegmentedKVState] = {}
        self._worldkv_memories: dict[str, WorldKV] = {}
        self.conditioning_kv = ConditioningKVScope(kv_cache, session_id, num_layers)

    def worldkv(self, kv_branch: str, config: WorldKVConfig, *, tokens_per_frame: int) -> WorldKV:
        """Return runner-owned policy memory; its capacity is reserved by the model spec."""
        from vllm_omni.experimental.ar_diffusion.worldkv import WorldKV

        self.adapter(kv_branch)
        if kv_branch not in self._worldkv_memories:
            self._worldkv_memories[kv_branch] = WorldKV(
                config,
                num_layers=self.num_layers,
                tokens_per_frame=tokens_per_frame,
            )
        memory = self._worldkv_memories[kv_branch]
        if (memory.config, memory.tokens_per_frame) != (config, tokens_per_frame):
            raise ValueError("WorldKV configuration cannot change within a session")
        return memory

    def segmented(self, kv_branch: str) -> ARDiffusionSegmentedKVState:
        """Return this branch's runner-owned exact-token segment state."""
        adapter = self.adapter(kv_branch)
        if kv_branch not in self._segments:
            self._segments[kv_branch] = ARDiffusionSegmentedKVState(self.kv_cache, adapter, kv_branch)
        return self._segments[kv_branch]

    def window_grant(self, pages: tuple[int, ...], retained: tuple[int, ...]) -> tuple[int, ...]:
        """Align the grant with each branch's position once per dispatch."""
        branches = self.kv_cache.num_local_kv_branches
        width, remainder = divmod(len(pages), branches)
        if remainder:
            raise ValueError("Scheduler KV table does not cover whole branches")
        if retained and pages[-len(retained) :] != retained:
            raise ValueError("Scheduler KV rollout must include the ordered retained table")
        rows: list[list[int]] = [[] for _ in range(branches)]
        for adapter in self.adapters.values():
            history = self.kv_cache.window_block_ids(adapter) if retained else ()
            rows[adapter.local_index].extend(history)
            adapter.first_granted_block = (
                adapter.compacted_tokens // self.kv_cache.block_size + len(adapter.block_ids) - len(history)
            )
        if not retained:
            return pages
        fresh = iter(pages)
        for row in rows:
            if len(row) > width:
                raise ValueError("Scheduler KV branch exceeds the granted width")
            row.extend(islice(fresh, width - len(row)))
        return tuple(page for row in rows for page in row)

    def resident_block_ids(self) -> list[int]:
        return [page for adapter in self.adapters.values() for page in self.kv_cache.window_block_ids(adapter)]

    @property
    def kv_branch_names(self) -> tuple[str, ...]:
        return tuple(self.adapters)

    def adapter(self, kv_branch: str) -> ARDiffusionRequestAdapter:
        """Return the request adapter for one logical KV branch."""
        if self._closed:
            raise RuntimeError(f"AR-Diffusion session {self.session_id!r} is closed")
        try:
            adapter = self.adapters[kv_branch]
            self.kv_cache._require_current_adapter(adapter)
            return adapter
        except KeyError as exc:
            raise KeyError(f"Unknown AR-Diffusion KV branch {kv_branch!r}; expected {self.kv_branch_names}") from exc

    def get_kv_caches(
        self,
        kv_branch: str,
        seq_len: int | None = None,
        commit_current: bool = False,
    ) -> list[ARDiffusionPagedLayerContext]:
        if seq_len is None:
            raise ValueError("AR-Diffusion paged self-attention requires seq_len in get_kv_caches()")
        return self.prepare_paged_context(kv_branch, seq_len, commit_current)

    def prepare(self, tasks: Sequence[PagedKVTask]) -> list[list[ARDiffusionPagedLayerContext]]:
        """Prepare branch-local paged views, without converting segmented KV."""
        if len({task.kv_branch for task in tasks}) != len(tasks):
            raise ValueError("A paged KV batch cannot write the same branch twice")
        for task in tasks:
            self.adapter(task.kv_branch)
            if task.seq_len <= 0:
                raise ValueError("seq_len must be positive")
            if task.seq_len % self.kv_cache.spec.chunk_size:
                raise AssertionError("AR-Diffusion expects frame-aligned seq_len")
            pending = self._paged_pending.get(task.kv_branch)
            if pending is not None and pending.commit_current and pending._allocated_video and not pending._committed:
                raise RuntimeError("AR-Diffusion paged context replaced before its managed current chunk was committed")
        views = [self._prepare_paged_context(task.kv_branch, task.seq_len, task.commit_current) for task in tasks]
        for task, layers in zip(tasks, views, strict=True):
            if not task.commit_current or task.defer_allocation:
                continue
            layers[0].forward_ctx.reserved_block_ids = self.kv_cache.allocate_token_slots(
                self.adapter(task.kv_branch), task.seq_len
            )
        self._paged_tasks.update((task.kv_branch, task) for task in tasks)
        return views

    def publish(self, tasks: Sequence[PagedKVTask]) -> None:
        """Advance only the prepared branches after their successful forward."""
        if len({task.kv_branch for task in tasks}) != len(tasks):
            raise ValueError("A paged KV batch cannot publish the same branch twice")
        for task in tasks:
            self.adapter(task.kv_branch)
            ctx = self._paged_pending.get(task.kv_branch)
            if ctx is None or self._paged_tasks.get(task.kv_branch) is not task:
                raise RuntimeError("Paged KV publication does not match a prepared task")
        for task in tasks:
            self._commit_paged_context(task.kv_branch)

    def prepare_paged_context(
        self,
        kv_branch: str,
        seq_len: int,
        commit_current: bool,
    ) -> list[ARDiffusionPagedLayerContext]:
        return self.prepare((PagedKVTask(kv_branch, seq_len, commit_current, defer_allocation=True),))[0]

    def _prepare_paged_context(
        self,
        kv_branch: str,
        seq_len: int,
        commit_current: bool,
    ) -> list[ARDiffusionPagedLayerContext]:
        """Return per-layer paged attention contexts for one KV branch forward.

        Allocation is lazy so distributed workers allocate only for KV branches
        they actually execute.
        """
        if self.kv_cache.segmented_spec is not None:
            raise RuntimeError("Segmented KV capabilities must use segmented() instead of frame-window contexts")
        cs = self.kv_cache.spec.chunk_size
        if int(seq_len) % cs != 0:
            raise AssertionError(
                f"AR-Diffusion expects frame-aligned seq_len (multiple of chunk_size={cs}), got {seq_len}"
            )

        pending = self._paged_pending.get(kv_branch)
        if pending is not None and pending.commit_current and pending._allocated_video and not pending._committed:
            raise RuntimeError("AR-Diffusion paged context replaced before its managed current chunk was committed")

        adapter = self.adapter(kv_branch)
        forward_ctx = ARDiffusionPagedForwardContext(
            kv_cache=self.kv_cache,
            adapter=adapter,
            kv_branch=kv_branch,
            history_block_ids=self.kv_cache.window_block_ids(adapter),
            seq_len=int(seq_len),
            commit_current=bool(commit_current),
            max_video_tokens=int(
                self.kv_cache.spec.sliding_window + self.kv_cache.spec.sink_chunks * self.kv_cache.spec.chunk_size
            ),
        )
        self._paged_pending[kv_branch] = forward_ctx
        _log.debug(
            "AR-Diffusion GET [%s] source=paged-attn layers=%d history_blocks=%d seq_len=%d commit_current=%s",
            kv_branch,
            self.num_layers,
            len(forward_ctx.history_block_ids),
            int(seq_len),
            bool(commit_current),
        )
        return [ARDiffusionPagedLayerContext(layer_idx=i, forward_ctx=forward_ctx) for i in range(self.num_layers)]

    def commit_paged_context(self, kv_branch: str) -> None:
        """Commit managed current blocks after one successful KV branch forward."""
        self.adapter(kv_branch)
        ctx = self._paged_pending.get(kv_branch)
        if ctx is not None:
            self.publish((self._paged_tasks[kv_branch],))

    def _commit_paged_context(self, kv_branch: str) -> None:
        self.adapter(kv_branch)
        ctx = self._paged_pending.get(kv_branch)
        if ctx is None:
            return
        if ctx.commit_current and ctx._allocated_video:
            n_chunks = ctx.seq_len // self.kv_cache.spec.chunk_size
            for _ in range(n_chunks):
                self.kv_cache.commit_chunk(ctx.adapter)
        ctx.mark_committed()
        self._paged_pending[kv_branch] = None
        self._paged_tasks.pop(kv_branch, None)

    def snapshot_first_block(self, kv_branch: str, token_count: int) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Copy a successfully committed opening block into immutable CPU storage."""
        adapter = self.adapter(kv_branch)
        if token_count <= 0 or token_count % self.kv_cache.spec.chunk_size:
            raise ValueError("first-block snapshot length must be a positive whole number of frames")
        if adapter.num_computed_tokens != token_count or self._paged_pending[kv_branch] is not None:
            raise RuntimeError("first-block K/V can be published only after its complete commit")
        slots = compute_slot_mapping(
            self.kv_cache.block_table(adapter), torch.arange(token_count), self.kv_cache.block_size
        )
        if any(int(block) == self.kv_cache.null_block_id for block in self.kv_cache.block_table(adapter)):
            raise RuntimeError("first-block K/V was evicted before snapshot publication")
        slots = slots.to(self.kv_cache.device)
        layers = []
        for layer in range(self.num_layers):
            key = self.kv_cache.blocks.key_pools[layer].index_select(0, slots).cpu().contiguous()
            value = self.kv_cache.blocks.value_pools[layer].index_select(0, slots).cpu().contiguous()
            layers.append((key, value))
        return tuple(layers)

    def restore_first_block(self, kv_branch: str, snapshot: FirstBlockKVSnapshot) -> None:
        """Copy a read-only snapshot into this request's newly owned video pages."""
        adapter = self.adapter(kv_branch)
        kv_cache = self.kv_cache
        key = snapshot.key
        if adapter.completed_chunks:
            raise RuntimeError("first-block K/V can only be restored into an empty request")
        if key.branch != kv_branch or key.num_layers != self.num_layers:
            raise ValueError("first-block snapshot has an incompatible branch or layer count")
        if (key.local_heads, key.head_size, key.dtype, key.device) != (
            kv_cache.num_kv_heads,
            kv_cache.head_size,
            kv_cache.dtype,
            kv_cache.device,
        ):
            raise ValueError("first-block snapshot has an incompatible storage representation")
        chunk_size = kv_cache.spec.chunk_size
        if key.token_count <= 0 or key.token_count % chunk_size:
            raise ValueError("first-block snapshot has an invalid token count")
        for start in range(0, key.token_count, chunk_size):
            kv_cache.allocate_token_slots(adapter, chunk_size)
            for layer, (k, v) in enumerate(snapshot.layers):
                kv_cache.write_chunk_kv(
                    layer,
                    k[start : start + chunk_size].to(kv_cache.device).unsqueeze(0),
                    v[start : start + chunk_size].to(kv_cache.device).unsqueeze(0),
                    adapter,
                )
            kv_cache.commit_chunk(adapter)
        self._paged_pending[kv_branch] = None

    def is_cross_attention_populated(self, kv_branch: str, cache_name: str) -> bool:
        self.adapter(kv_branch)
        return self.kv_cache.is_cross_attention_populated(self.session_id, cache_name, kv_branch)

    def populate_cross_attention(
        self,
        kv_branch: str,
        cache_name: str,
        layer_kv: Iterable[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Publish one named logical-branch cache after all layers are written.

        The iterable is consumed once in layer order. If projection, validation,
        or copying fails, the previous complete cache (if any) remains visible.
        """
        self.adapter(kv_branch)
        self.kv_cache.populate_cross_attention(self.session_id, cache_name, kv_branch, layer_kv)

    def get_cross_attention_kv(self, kv_branch: str, cache_name: str) -> list[dict[str, torch.Tensor | bool]]:
        """Return all layers for one populated named cross-attention cache."""
        if not self.is_cross_attention_populated(kv_branch, cache_name):
            raise RuntimeError(
                f"AR-Diffusion cross-attention cache {cache_name!r} for KV branch {kv_branch!r} "
                "was read before it was populated"
            )
        return [
            self.kv_cache.read_cross_attention_kv(self.session_id, cache_name, i, kv_branch)
            for i in range(self.num_layers)
        ]

    def clear_cross_attention(self) -> None:
        """Invalidate all named cross-attention caches without dropping self-KV.

        Prompt changes may preserve the autoregressive world history while
        requiring fresh text projections. This operation deliberately leaves
        branch adapters and their resident self-attention blocks untouched.
        """
        if self._closed:
            raise RuntimeError(f"AR-Diffusion session {self.session_id!r} is closed")
        self.conditioning_kv.invalidate()
        self.kv_cache.release_cross_attention(self.session_id)

    def finish_request(self, owner: str | None = None) -> None:
        """Finish a compute call while keeping all branches' session history."""
        if owner is not None and owner != self.session_id:
            raise ValueError("KV lifecycle owner does not match the bound session")
        for kv_branch in self.adapters:
            self.kv_cache.finish_request(self.adapter(kv_branch))

    def release_history(self, owner: str) -> None:
        """Release this session's backend state after its compute has retired."""
        if owner != self.session_id:
            raise ValueError("KV lifecycle owner does not match the bound session")
        self.close()

    def close(self) -> None:
        """Release all self- and cross-attention storage owned by this session."""
        if self._closed:
            return
        for memory in self._worldkv_memories.values():
            memory.close()
        self._worldkv_memories.clear()
        for segments in self._segments.values():
            segments.close()
        self._segments.clear()
        errors: list[Exception] = []
        for adapter in self.adapters.values():
            try:
                self.kv_cache.release_history(adapter)
            except Exception as exc:  # noqa: BLE001 - release all owned storage even on failure
                errors.append(exc)
        self.kv_cache.release_cross_attention(self.session_id)
        self.conditioning_kv.close()
        self._paged_pending = dict.fromkeys(self.adapters)
        self._paged_tasks.clear()
        self._closed = True
        if errors:
            raise errors[0]

    def reset(self, *, keep_cross_attention: Collection[str] = ()) -> None:
        """Release resident blocks and reopen this session with fresh adapters.

        ``keep_cross_attention`` names allocations whose conditioning remains
        valid across a model-internal window reset. Ordinary session reset
        should leave it empty.
        """
        unknown = set(keep_cross_attention) - set(self.kv_cache.cross_attention_lengths)
        if unknown:
            raise KeyError(f"Unknown AR-Diffusion cross-attention caches to keep: {sorted(unknown)}")
        request_ids = {kv_branch: adapter.request_id for kv_branch, adapter in self.adapters.items()}
        for memory in self._worldkv_memories.values():
            memory.close()
        self._worldkv_memories.clear()
        if keep_cross_attention:
            for segments in self._segments.values():
                segments.close()
            self._segments.clear()
            for adapter in self.adapters.values():
                self.kv_cache.release_history(adapter)
            self.kv_cache.retain_cross_attention(self.session_id, keep_cross_attention)
            self.conditioning_kv.retain(keep_cross_attention)
        else:
            self.close()
        self.adapters = {
            kv_branch: self.kv_cache.begin_request(request_id) for kv_branch, request_id in request_ids.items()
        }
        for branch in self.kv_cache.kv_branches:
            self.adapters[branch.name].local_index = branch.local_index
        self._paged_pending = dict.fromkeys(self.adapters)
        self._paged_tasks.clear()
        self._closed = False
        if not keep_cross_attention:
            self.conditioning_kv = ConditioningKVScope(self.kv_cache, self.session_id, self.num_layers)
        _log.info(
            "AR-Diffusion RESET session=%s KV branches=%s kept_cross=%s",
            self.session_id,
            self.kv_branch_names,
            sorted(keep_cross_attention),
        )
