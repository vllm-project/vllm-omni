# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.diffusion.ar_diffusion.test_segmented_kv import append, make_cache, make_state, rows
from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A5"}, num_cards=1)]


def test_stage_after_retained_history():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    owner = make_state(make_cache(device=torch.device("npu", 0), dtype=torch.bfloat16))
    try:
        state = owner.segmented("main")
        first = append(state, (17,), offset=1)
        append(state, (5,), offset=10, retain=lambda new: (*first, *new))
        state.prepare_layer_views(1, 0)
        for layer, (key, value) in enumerate(state.retained_layer_views()):
            expected = torch.cat((rows(17, 1 + 100 * layer), rows(5, 10 + 100 * layer))).bfloat16()
            torch.testing.assert_close(key.cpu(), expected, atol=0, rtol=0)
            torch.testing.assert_close(value.cpu(), -expected, atol=0, rtol=0)
    finally:
        owner.close()
