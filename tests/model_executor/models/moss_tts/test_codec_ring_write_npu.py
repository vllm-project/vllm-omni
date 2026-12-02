# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.moss_tts.audio_tokenizer_v2 import _npu_ring_write


@pytest.mark.core_model
@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_graph", [False, True])
@torch.no_grad()
def test_ring_write_preserves_history(dtype, use_graph):
    pytest.importorskip("torch_npu")
    assert torch.npu.is_available()
    cache = torch.randn(4, 2, 17, 8, device="npu", dtype=dtype)
    source = torch.randn(4, 2, 23, 8, device="npu", dtype=dtype)
    positions = torch.arange(11, device="npu").expand(4, -1).clone()
    values = source[:, :, -11:]
    _npu_ring_write(cache, positions, values)
    if use_graph:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            _npu_ring_write(cache, positions, values)
    for step in range(5):
        source.uniform_(-1, 1)
        positions.copy_((torch.arange(4, device="npu")[:, None] * 5 + torch.arange(11, device="npu") + 7 * step) % 17)
        expected = cache.cpu()
        host_pos = positions.cpu()
        host_values = values.cpu()
        for row in range(4):
            expected[row, :, host_pos[row], :] = host_values[row]
        if use_graph:
            graph.replay()
        else:
            _npu_ring_write(cache, positions, values)
        torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)
