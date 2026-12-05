# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from itertools import permutations
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.npu.row_parallel import (
    _ORDER_WITNESSES,
    RowParallelResidual,
    _peer_order,
    _sum_order,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_witnesses_distinguish_all_four_rank_trees():
    values = torch.tensor(_ORDER_WITNESSES, dtype=torch.bfloat16).T
    signatures = [_sum_order(values, order).tolist() for order in permutations(range(4)) if order[0] < order[1]]
    for second in (1, 2, 3):
        third, fourth = [i for i in (1, 2, 3) if i != second]
        signatures.append(((values[0] + values[second]) + (values[third] + values[fourth])).tolist())
    signatures.append(values.float().sum(0).bfloat16().tolist())
    assert len(set(map(tuple, signatures))) == 16


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("flip_one_element", [False, True])
def test_mesh_layout_checks_every_address(rank, flip_one_element, mocker):
    group = SimpleNamespace(rank_in_group=rank, cpu_group=None)
    sample = torch.empty(4, 512, dtype=torch.bfloat16)
    layout = RowParallelResidual(group, rows=4, width=512)
    assert layout.bands == (192, 192, 128)
    calls = iter(_ORDER_WITNESSES)

    def collective(full):
        values = torch.tensor(next(calls), dtype=full.dtype)
        assert torch.all(full == values[rank])
        output = torch.empty_like(full)
        for group_rank, row in enumerate(output):
            for index, band in enumerate(row.split(layout.bands)):
                band.fill_(_sum_order(values, _peer_order(group_rank, index)))
        if flip_one_element:
            output[rank, 192] = 33
        return output

    group.all_reduce = collective
    agreement = mocker.patch("torch.distributed.all_reduce")
    assert layout.verify(sample) == (not flip_one_element)
    agreement.assert_called_once()
