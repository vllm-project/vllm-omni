# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Read-only snapshots of duplex request tables on the scheduler thread."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from vllm_omni.engine.duplex.contracts import duplex_resource_request_belongs_to_session

if TYPE_CHECKING:
    from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager


def _physical_counts(refs: dict[int, int]) -> dict[str, int]:
    return {
        "physical_blocks": len(refs),
        "shared_blocks": sum(count > 1 for count in refs.values()),
        "pool_references": sum(refs.values()),
    }


def duplex_kv_snapshot(managers: Iterable[SingleTypeKVCacheManager], session_id: str) -> dict[str, object]:
    """Count all epochs. Each pool owns one canonical KVCacheBlock per physical slot."""
    groups = []
    all_refs: dict[int, int] = {}
    for index, manager in enumerate(managers):
        refs: dict[int, int] = {}
        slots = references = 0
        for request_id, blocks in manager.req_to_blocks.items():
            if not duplex_resource_request_belongs_to_session(request_id, session_id):
                continue
            slots += len(blocks)
            for block in blocks:
                if not block.is_null:
                    references += 1
                    refs[id(block)] = block.ref_cnt
        all_refs.update(refs)
        groups.append(
            {
                "group_id": index,
                "manager": type(manager).__name__,
                "logical_slots": slots,
                "session_references": references,
                **_physical_counts(refs),
            }
        )
    return {"groups": groups, **_physical_counts(all_refs)}
