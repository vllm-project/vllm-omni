# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections import defaultdict

import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager

from vllm_omni.core.sched.duplex_kv import duplex_kv_snapshot
from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_duplex_kv_counts_live_hybrid_tables_across_epochs_and_release():
    old, current, other = [
        duplex_resource_request_id(DuplexFence(sid, epoch), "stage0") for sid, epoch in [("s", 0), ("s", 1), ("ss", 0)]
    ]
    pool = BlockPool(num_gpu_blocks=12, enable_caching=False, hash_block_size=16)
    initial_free = pool.get_num_free_blocks()
    shared, private, recurrent = pool.get_new_blocks(3)
    pool.touch([shared])
    pool.touch([shared])
    full = object.__new__(FullAttentionManager)
    full.req_to_blocks = defaultdict(list, {old: [shared], current: [shared, private], other: [shared]})
    linear = object.__new__(MambaManager)
    linear.req_to_blocks = defaultdict(list, {current: [pool.null_block, recurrent]})

    snapshot = duplex_kv_snapshot([full, linear], "s")
    assert snapshot["physical_blocks"] == 3
    assert snapshot["pool_references"] == 5
    assert snapshot["shared_blocks"] == 1
    assert snapshot["groups"] == [
        {
            "group_id": 0,
            "manager": "FullAttentionManager",
            "logical_slots": 3,
            "session_references": 3,
            "physical_blocks": 2,
            "shared_blocks": 1,
            "pool_references": 4,
        },
        {
            "group_id": 1,
            "manager": "MambaManager",
            "logical_slots": 2,
            "session_references": 1,
            "physical_blocks": 1,
            "shared_blocks": 0,
            "pool_references": 1,
        },
    ]
    assert (shared.ref_cnt, private.ref_cnt) == (3, 1)
    assert pool.get_num_free_blocks() == initial_free - 3
    pool.free_blocks(full.req_to_blocks.pop(old))
    pool.free_blocks(full.req_to_blocks.pop(current))
    pool.free_blocks(linear.req_to_blocks.pop(current)[1:])
    assert pool.get_num_free_blocks() == initial_free - 1
    assert shared.ref_cnt == 1
    assert duplex_kv_snapshot([full, linear], "s")["physical_blocks"] == 0
    assert duplex_kv_snapshot([full, linear], "ss")["physical_blocks"] == 1
    assert list(full.req_to_blocks) == [other]
    assert not linear.req_to_blocks
