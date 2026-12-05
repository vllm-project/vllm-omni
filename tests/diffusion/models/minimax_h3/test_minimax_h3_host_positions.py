# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3.encoder import _get_rope_index
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize("modalities", [[], [1], [2], [1, 2, 1]])
def test_host_position_table_matches_the_native_masked_table(modalities):
    if not current_omni_platform.is_npu():
        pytest.skip("Requires Ascend")
    token_types = [0, 0]
    for mode in modalities:
        token_types.extend([mode] * 6 + [0])
    ids = torch.arange(len(token_types)).unsqueeze(0)
    types = torch.tensor([token_types], dtype=torch.int32)
    grids = {
        mode: torch.tensor([[1, 4, 6]] * modalities.count(mode)) if mode in modalities else None for mode in (1, 2)
    }

    def positions(device, masked):
        return _get_rope_index(
            ids.to(device),
            types.to(device),
            grids[1].to(device) if grids[1] is not None else None,
            grids[2].to(device) if grids[2] is not None else None,
            torch.ones_like(ids, device=device) if masked else None,
            2,
        )

    baseline = positions("npu", True)
    actual = positions("cpu", False)
    for left, right in zip(baseline, actual, strict=True):
        assert torch.equal(left.cpu(), right)
