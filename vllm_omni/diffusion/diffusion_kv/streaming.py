# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming demand and immutable grants over Scheduler-owned block IDs."""

from __future__ import annotations

from abc import abstractmethod
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from vllm_omni.diffusion.diffusion_kv.metadata import (
    DiffusionKVCommit,
    DiffusionKVMetadata,
    DiffusionKVSequenceMetadata,
)
from vllm_omni.diffusion.diffusion_kv.policy import DiffusionKVAdmissionError, DiffusionKVPolicy

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVCacheManager
    from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput
    from vllm_omni.diffusion.worker.utils import BaseRunnerOutput


@dataclass(frozen=True)
class DiffusionKVRequirement:
    request_id: str
    owner_id: str
    num_blocks: int
    reuse: bool = False
    temporary: bool = False
    victim: str | None = None
    undo: bool = False


@dataclass(frozen=True, kw_only=True)
class StreamingKVPolicy(DiffusionKVPolicy):
    is_streaming = True
    session_capacity: int | None = None

    @abstractmethod
    def requirements(
        self, output: DiffusionSchedulerOutput, history: OrderedDict[str, tuple[int, ...]]
    ) -> list[DiffusionKVRequirement]: ...

    def schedule(self, manager: DiffusionKVCacheManager, output: DiffusionSchedulerOutput) -> None:
        targets = [
            spec.requirements(output, history)
            for spec, history in zip(manager._streaming_specs, manager._histories, strict=True)
        ]
        output.kv_metadata_by_rank = manager._reserve(targets)

    def update(
        self,
        manager: DiffusionKVCacheManager,
        output: DiffusionSchedulerOutput,
        results: BaseRunnerOutput,
        completed: Iterable[str],
    ) -> None:
        if not output.kv_metadata_by_rank:
            return
        if len(manager._pending) != len(output.kv_metadata_by_rank):
            raise RuntimeError("Mismatched streaming KV dispatch")
        updates: list[list[DiffusionKVCommit]] = []
        for rank, (grants, tables) in enumerate(zip(manager._pending, output.kv_metadata_by_rank, strict=True)):
            if tables.keys() != grants.keys():
                raise RuntimeError("Mismatched streaming KV dispatch")
            updates.append([])
            for rid, metadata in tables.items():
                entry = results.get_request_output(rid)
                commits = getattr(results, "kv_commits", ()) or (entry.kv_commits if entry is not None else ())
                if not commits and entry is not None and entry.result is not None:
                    commits = entry.result.kv_commits
                if len(commits) != len(manager._pending) or rid not in commits[rank]:
                    raise RuntimeError(f"Missing streaming KV commit for {rid!r}")
                commit = commits[rank][rid]
                if metadata.request_id != rid or metadata.allocation_generation != commit.allocation_generation:
                    raise RuntimeError("Invalid streaming KV commit")
                grants[rid].validate(commit)
                updates[rank].append(commit)
        manager._commit(updates)

    def release_history(self, manager: DiffusionKVCacheManager, owner: str) -> None:
        for history in manager._histories:
            history.pop(owner, None)
        if not manager._pending or any(owner in grants and grants[owner].target.undo for grants in manager._pending):
            manager._retire()


@dataclass(frozen=True)
class StreamingKVConfig:
    config: KVCacheConfig
    policy: StreamingKVPolicy
    max_batch_size: int = 1
    dp_rank: int | None = None
    undo_blocks: int = 0

    @property
    def block_size(self) -> int:
        if len(self.config.kv_cache_groups) != 1:
            raise ValueError("Streaming diffusion KV requires one block group per Worker")
        return self.config.kv_cache_groups[0].block_size

    def requirements(
        self, output: DiffusionSchedulerOutput, history: OrderedDict[str, tuple[int, ...]]
    ) -> list[DiffusionKVRequirement]:
        if self.dp_rank is not None and len(output.scheduled_new_reqs) > 1:
            items = output.scheduled_new_reqs
            output = replace(output, scheduled_new_reqs=[items[self.dp_rank % len(items)]])
        targets = self.policy.requirements(output, history)
        if [t.request_id for t in targets] != output.scheduled_request_ids:
            raise DiffusionKVAdmissionError("Missing streaming KV requirements for scheduled requests")
        if any(t.num_blocks < 0 for t in targets):
            raise DiffusionKVAdmissionError("Invalid streaming KV block count")
        if len({t.owner_id for t in targets}) != len(targets):
            raise DiffusionKVAdmissionError("Duplicate KV owner in streaming diffusion batch")
        return targets


@dataclass(frozen=True)
class StreamingKVGrant:
    """Keep the reservation independent of the mutable Worker block table."""

    target: DiffusionKVRequirement
    generation: int
    pages: tuple[int, ...]
    retained: tuple[int, ...]

    def metadata(self, block_size: int) -> DiffusionKVMetadata:
        length = len(self.pages) * block_size
        return DiffusionKVMetadata(
            self.target.request_id,
            self.generation,
            (DiffusionKVSequenceMetadata(0, 0, length, length, (list(self.pages),)),),
            owner_id=self.target.owner_id,
            retained_block_ids=self.retained,
            retiring_owner=self.target.victim,
        )

    def validate(self, commit: DiffusionKVCommit) -> None:
        pages = commit.block_ids
        if not isinstance(pages, tuple) or any(type(page) is not int for page in pages):
            raise RuntimeError("Invalid streaming KV commit")
        unique_pages = set(pages)
        if (
            commit.request_id != self.target.request_id
            or commit.owner_id != self.target.owner_id
            or commit.allocation_generation != self.generation
            or len(unique_pages) != len(pages)
            or not unique_pages.issubset(self.pages + self.retained)
            or (self.target.temporary and (pages or commit.keep_owner))
        ):
            raise RuntimeError("Invalid streaming KV commit")
