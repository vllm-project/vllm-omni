# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Duplex's allocation window must not mask its dense attention history."""

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.worker.gpu.block_table import BlockTables

from tests.helpers.device import DEVICE_TYPE
from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import (
    duplex_window_geometry,
    duplex_window_layer_config,
    duplex_window_spec,
)
from vllm_omni.v1_compat.kv_specs import SlidingWindowSpec

pytestmark = pytest.mark.core_model


@hardware_test(res={"cuda": "L4", "xpu": "B60"}, num_cards=1)
@pytest.mark.parametrize("computed", [8121, 8200, 16384])
def test_duplex_keeps_history_beyond_allocation_window(computed: int) -> None:
    geometry = duplex_window_geometry(
        prefix_tokens=96,
        window_tokens=6000,
        block_size=16,
        max_model_len=40960,
        high_watermark_tokens=8000,
    )
    ordinary = SlidingWindowSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=8112,
    )
    duplex = duplex_window_spec(geometry, ordinary)
    # The override changes attention visibility, not the admission budget.
    assert duplex.max_admission_blocks_per_request(128, 40960) == ordinary.max_admission_blocks_per_request(128, 40960)
    # The runner sizes BlockTables from each group's manager config, so take
    # the reach from the configs the layer hook would hand it.
    ordinary_config = SlidingWindowManager.layer_config(ordinary, sliding_window=ordinary.sliding_window)
    duplex_config = duplex_window_layer_config(geometry, ordinary_config)
    assert duplex_config.spec == duplex
    duplex_reach, ordinary_reach = (
        KVCacheGroup.from_layers({"layer": config}).sliding_window_reach for config in (duplex_config, ordinary_config)
    )
    assert (duplex_reach, ordinary_reach) == (0, ordinary.num_retained_tokens)
    tables = BlockTables(
        block_sizes=[16, 16],
        max_num_reqs=2,
        max_num_batched_tokens=128,
        max_num_blocks_per_group=[2560, 2560],
        device=torch.device(DEVICE_TYPE),
        sliding_window_reach=[duplex_reach, ordinary_reach],
    )
    count = (computed + 1 + 15) // 16
    blocks = list(range(1, count + 1))
    tables.append_block_ids(1, (blocks, blocks), overwrite=True)
    tables.apply_staged_writes()
    slots = torch.tensor([1], device=DEVICE_TYPE, dtype=torch.int32)
    positions = torch.tensor([0, computed], device=DEVICE_TYPE, dtype=torch.int32)
    gathered = tables.gather_block_tables(slots, 1, num_computed_tokens=positions)
    assert gathered[0][0, :count].tolist() == blocks
    null_count = max(0, computed - ordinary_reach) // 16
    assert gathered[1][0, :count].tolist() == [0] * null_count + blocks[null_count:]

    # After the manager compacts/reanchors a session, the worker must read
    # exactly the replacement table, including its retained sink pages.
    compacted = blocks[:6] + blocks[-4:]
    tables.append_block_ids(1, (compacted, compacted), overwrite=True)
    tables.apply_staged_writes()
    positions.fill_(len(compacted) * 16 - 1)
    gathered = tables.gather_block_tables(slots, 1, num_computed_tokens=positions)
    assert gathered[0][0, : len(compacted)].tolist() == compacted
