# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare fused stop logits with the eager implementation."""

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.minicpmo_4_5.ops import talker_frame_state

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.skipif(not HAS_TRITON, reason="Triton is unavailable"),
    *hardware_marks(res={"cuda": "L4"}, num_cards=1),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is not None, reason="fused stop rows need CUDA"
    ),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stop_rows_match_the_eager_fill_and_scatter(dtype):
    hidden = torch.zeros((13, 8), dtype=dtype, device="cuda")
    assert talker_frame_state.warmup_stop_rows(hidden)
    stops = torch.zeros((3, 13), dtype=torch.bool, device="cuda")
    stops[1, ::2] = True
    assert talker_frame_state.stop_rows_supported(hidden, stops, 1)
    expected = hidden.new_full((13, 2), float("-inf"))
    expected.scatter_(1, stops[1, :, None].long(), 0.0)
    actual = talker_frame_state.build_stop_rows(hidden, stops, 1)
    assert torch.equal(actual, expected) and actual.dtype is hidden.dtype
