# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""H3 encoder and refiner numerics with real CUDA Graph replay."""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import _norm, _refiner_norm
from vllm_omni.diffusion.models.minimax_h3.ops.encoder_sdpa import _plan, encoder_sdpa

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "H200"}, num_cards=1)]


@pytest.mark.parametrize("heads,length,dim,causal", [(64, 10, 128, True), (16, 448, 72, False)])
@torch.inference_mode()
def test_cudnn_encoder_rebind_and_graph_replay(heads, length, dim, causal):
    if torch.cuda.get_device_capability() != (9, 0) or torch.backends.cudnn.version() != 92400:
        pytest.skip("requires the affected SM90 cuDNN version")
    pytest.importorskip("cudnn")
    torch.manual_seed(42)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q, k, v = torch.randn(3, 1, length, heads, dim, device="cuda", dtype=torch.bfloat16).transpose(2, 3)
        expected = encoder_sdpa(q, k, v, is_causal=causal)
        key = tuple((t.shape, t.stride()) for t in (q, k, v))
        assert _plan(q.device, stream.cuda_stream, key, causal) is not None
        reference = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal)
        torch.testing.assert_close(expected.float(), reference, atol=0.01, rtol=0.01)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = encoder_sdpa(q, k, v, is_causal=causal)
        graph.replay()
        assert torch.equal(actual, expected)
        value = torch.zeros_like(v)
        assert encoder_sdpa(q, k, value, is_causal=causal).count_nonzero() == 0
        v.zero_()
        graph.replay()
        assert actual.count_nonzero() == 0
    stream.synchronize()


@pytest.mark.parametrize("width", [128, 5376])
@torch.inference_mode()
def test_compiled_refiner_norm_matches_cuda(width):
    norm = _norm(width, eps=1e-5).cuda()
    compiled = torch.compile(_refiner_norm, fullgraph=True, dynamic=True)
    for length in (10, 130):
        x = torch.randn(length, 3, 4, width, device="cuda", dtype=torch.bfloat16)[:, 0]
        assert torch.equal(compiled(norm, x), norm._forward_fused(x))


@torch.inference_mode()
def test_audio_projection_matches_sharded_rows():
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3FinalLayer

    torch.manual_seed(42)
    x = torch.randn(4224, 5376, device="cuda", dtype=torch.bfloat16)
    head = torch.nn.Linear(5376, 32, device="cuda", dtype=torch.float32)
    zeros = x.new_zeros((1, x.size(1)))
    layer = SimpleNamespace(
        pdd_steps=None,
        fused_pdd_heads=None,
        norm=torch.clone,
        adaln_proj=lambda t: (zeros, zeros),
        video_out=lambda h: (h[:, :96], None),
        audio_out=lambda h: (head(h), None),
    )

    def project(rows):
        indices = torch.zeros(len(rows), device=rows.device, dtype=torch.long)
        return MiniMaxH3FinalLayer.forward(layer, rows, t_emb=zeros, inverse_indices=indices)[1]

    expected = project(x)
    for shards in (2, 4, 8):
        assert torch.equal(expected, torch.cat([project(rows) for rows in x.chunk(shards)]))
    torch.testing.assert_close(expected, head(x.float()), atol=1e-5, rtol=1e-5)
