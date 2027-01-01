# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_4_5.ops.fused_cnn_cache import update_cnn_cache

pytestmark = pytest.mark.core_model


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 3, 5, 7, 5), (8, 50, 512, 512, 2), (3, 200, 256, 512, 3)])
def test_cnn_cache_graph_replay_matches_gather_and_preserves_inputs(dtype, shape):
    rows, frames, c1, c2, width = shape
    first = torch.randn(rows, frames + width, c1 * 2, device="cuda", dtype=dtype)[..., ::2]
    second = torch.randn(rows, frames + width, c2 * 2, device="cuda", dtype=dtype)[..., ::2]
    backing = torch.full((rows, c1 + c2 + 2, width + 2), 777, device="cuda", dtype=dtype)
    out = backing[:, 1:-1, 1:-1]
    lengths = torch.zeros(rows * 2, device="cuda", dtype=torch.long)[::2]
    update_cnn_cache(first, second, lengths, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update_cnn_cache(first, second, lengths, out)
    for iteration in range(6):
        lengths.copy_((torch.arange(rows, device="cuda") + iteration * 7) % (frames + 1))
        first.add_(0.125)
        second.sub_(0.125)
        old_first, old_second = first.clone(), second.clone()
        indices = lengths[:, None] + torch.arange(width, device="cuda")[None]
        expected = torch.cat(
            [
                first.gather(1, indices[:, :, None].expand(-1, -1, c1)).transpose(1, 2),
                second.gather(1, indices[:, :, None].expand(-1, -1, c2)).transpose(1, 2),
            ],
            dim=1,
        )
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(first, old_first, rtol=0, atol=0)
        torch.testing.assert_close(second, old_second, rtol=0, atol=0)
        assert torch.all(backing[:, (0, -1), :] == 777)
        assert torch.all(backing[:, :, (0, -1)] == 777)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_all_layer_cnn_caches_obey_strides_lengths_and_replay(dtype):
    from vllm_omni.model_executor.models.minicpmo_4_5.ops.fused_cnn_cache import update_layer_cnn_caches

    depth, rows, width, frames = 3, 4, 2, 16
    first = torch.randn(depth, rows, frames + width, 29, device="cuda", dtype=dtype)
    second = torch.randn(depth, rows, frames + width, 37, device="cuda", dtype=dtype)
    lengths = torch.tensor([1, 4, 12, 16], device="cuda")
    out = first.new_empty((depth, rows, 66, 2 * width))[..., ::2]
    # The fused Triton store would otherwise silently cast to the output dtype.
    other_dtype = torch.float16 if dtype == torch.float32 else torch.float32
    with pytest.raises(ValueError, match="share a dtype"):
        update_layer_cnn_caches(first, second, lengths, torch.empty_like(out, dtype=other_dtype))
    with pytest.raises(ValueError, match="shapes"):
        update_layer_cnn_caches(first, second, lengths, out[:, :, :-1])
    with pytest.raises(ValueError, match="one integer per row"):
        update_layer_cnn_caches(first, second, lengths[:-1], out)
    update_layer_cnn_caches(first, second, lengths, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update_layer_cnn_caches(first, second, lengths, out)
    for offsets in ([1, 4, 12, 16], [16, 5, 2, 0]):
        lengths.copy_(torch.tensor(offsets, device="cuda"))
        first.add_(0.25)
        graph.replay()
        reference = torch.empty_like(out)
        for layer in range(depth):
            update_cnn_cache(first[layer], second[layer], lengths, reference[layer])
        torch.testing.assert_close(out, reference, rtol=0, atol=0)
        for layer in range(depth):
            for row, n in enumerate(offsets):
                expected = torch.cat((first[layer, row, n : n + width], second[layer, row, n : n + width]), dim=-1).T
                torch.testing.assert_close(out[layer, row], expected, rtol=0, atol=0)
