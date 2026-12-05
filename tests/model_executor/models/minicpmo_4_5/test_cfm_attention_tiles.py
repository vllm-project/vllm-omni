# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture

from tests.helpers.mark import hardware_test

pytestmark = pytest.mark.core_model


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize(
    "batch,query,pooled,geometry,tile",
    [
        (2, 50, False, (9, 0, 132), 16),
        (8, 250, True, (9, 0, 132), 32),
        (2, 50, False, (8, 9, 58), 32),
        (2, 300, True, (9, 0, 132), 16),
    ],
)
def test_attention_tiles_match_original_with_strided_cache_and_replay(
    monkeypatch, batch, query, pooled, geometry, tile
):
    import vllm_omni.model_executor.models.minicpmo_4_5.code2wav.cfm_attention as module

    monkeypatch.setattr(module, "_cuda_device_geometry", lambda device: geometry)
    keys = query + 400
    pool_rows = 2 * batch if pooled else batch
    q = torch.randn(batch, 8, query, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(pool_rows, 8, 2000, 64, device="cuda", dtype=torch.float16)[:, :, :keys]
    v = torch.randn_like(k, memory_format=torch.preserve_format)
    row_ids = torch.arange(batch, device="cuda") * 2 if pooled else None
    mask = torch.ones(batch, query, keys, device="cuda", dtype=torch.bool)
    mask[:, 0].zero_()
    mask[:, :, -17:].zero_()
    original = module._attention
    seen = []

    class ObservedKernel:
        def __getitem__(self, grid):
            launch = original[grid]

            def invoke(*args, **kwargs):
                seen.append(args[-3])
                return launch(*args, **kwargs)

            return invoke

    monkeypatch.setattr(module, "_attention", ObservedKernel())

    module.cfm_attention(q, k, v, mask, row_ids)
    with freeze_gc_for_cudagraph_capture():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = module.cfm_attention(q, k, v, mask, row_ids)
    assert set(seen) == {tile}
    monkeypatch.setattr(module, "_query_tile_size", lambda q: 32)
    seen.clear()
    before_k, before_v = k.clone(), v.clone()
    for iteration in range(4):
        q.add_(0.03125)
        mask[:, iteration + 1].zero_()
        if row_ids is not None:
            row_ids.copy_((torch.arange(batch, device="cuda") * 2 + iteration) % pool_rows)
        expected = module.cfm_attention(q, k, v, mask, row_ids)
        graph.replay()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not actual[:, :, : iteration + 2].any()
        torch.testing.assert_close(k, before_k, rtol=0, atol=0)
        torch.testing.assert_close(v, before_v, rtol=0, atol=0)
    assert set(seen) == {32}
