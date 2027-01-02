# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.llada3_live import kda_graph as kda

pytestmark = [pytest.mark.core_model]


def _meta(offsets):
    return SimpleNamespace(
        num_prefills=1,
        spec_sequence_masks=None,
        checkpoint=None,
        num_actual_tokens=offsets[-1],
        non_spec_query_start_loc=torch.tensor(offsets, dtype=torch.int32),
    )


@pytest.mark.cpu
def test_layout_is_exact_and_scoped_to_one_step():
    keys = set(kda._layouts(4))
    assert len(keys) == 20
    extended = set(kda._layouts(8))
    assert len(extended) == 72 and set(kda._layouts(9)) == extended
    assert (0, 1, 2, 3, 21, 39, 57, 75, 93) in extended
    assert kda._layout(SimpleNamespace(additional_kwargs={}), _meta(list(range(0, 145, 18)))) in extended
    assert kda._layout(SimpleNamespace(additional_kwargs={}), _meta(list(range(10)))) is None
    assert set(kda._layouts(1)) == {(0, 17), (0, 18)}
    ctx = SimpleNamespace(additional_kwargs={})
    meta = _meta([0, 1, 19])
    assert kda._layout(ctx, meta) in keys
    meta.non_spec_query_start_loc[1] = 2
    ctx = SimpleNamespace(additional_kwargs={})
    assert kda._layout(ctx, meta) not in keys
    assert kda._layout(ctx, _meta([0, 18, 36])) in keys
    assert kda._layout(ctx, _meta([0, 17, 36])) not in keys
    assert kda._layout(ctx, _meta([0, 180])) is None


@pytest.mark.cpu
@pytest.mark.parametrize("override", [dict(num_prefills=0), dict(checkpoint=object()), dict(spec_sequence_masks=True)])
def test_native_fallback(monkeypatch, override):
    meta = _meta([0, 18])
    vars(meta).update(override)
    ctx = SimpleNamespace(attn_metadata={"a": meta})
    monkeypatch.setattr(kda.bailing, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(kda.bailing.BailingMoeV3KimiDeltaAttention, "_forward", lambda *args: args)
    graphs = SimpleNamespace(graphs={(0, 18): object()})
    args = (SimpleNamespace(prefix="a"), 1, 2, 3, 4, 5, 6)
    assert kda.KDAGraphs._forward(graphs, *args) == args


@pytest.mark.cpu
def test_graph_binding_and_release_are_model_local(monkeypatch):
    class Attention(torch.nn.Module):
        def _forward(self):
            return "native"

    backbone = torch.nn.ModuleList([Attention(), Attention()])
    other = Attention()
    capture = Mock()
    monkeypatch.setattr(kda.bailing, "BailingMoeV3KimiDeltaAttention", Attention)
    monkeypatch.setattr(kda, "_ChunkGraph", capture)
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    original = kda.bailing.chunk_kda
    graphs = kda.KDAGraphs(backbone, 2, "cuda")
    assert capture.call_count == len(set(kda._layouts(2)))
    assert all("_forward" in vars(layer) for layer in backbone)
    assert other._forward() == "native" and kda.bailing.chunk_kda is original
    graphs.release()
    assert not graphs.graphs and all(layer._forward() == "native" for layer in backbone)


@pytest.mark.cpu
def test_replay_updates_only_selected_slots(monkeypatch):
    meta = _meta([0, 1, 19])
    meta.non_spec_state_indices_tensor = torch.tensor([2, 0])
    meta.has_initial_state = torch.tensor([True, False])
    ctx = SimpleNamespace(attn_metadata={"a": meta}, additional_kwargs={})
    monkeypatch.setattr(kda.bailing, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(kda.bailing, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(kda.bailing, "causal_conv1d_fn", lambda x, *args, **kw: x)
    conv = torch.nn.Conv1d(2, 2, 1, groups=2)
    state = torch.full((3, 1, 2, 3), float("nan"))
    state[2, :, :, :2] = 2
    layer = SimpleNamespace(
        prefix="a",
        kv_cache=(torch.zeros(3, 6, 2), state),
        q_conv1d=conv,
        k_conv1d=conv,
        v_conv1d=conv,
        head_dim=2,
        local_num_heads=1,
    )

    def replay(qkv, g, beta, initial):
        assert g.size(1) == beta.size(1) == 19
        assert initial[0].eq(2).all() and initial[1].eq(0).all()
        return sum(qkv), initial + 1

    graphs = SimpleNamespace(graphs={(0, 1, 19): SimpleNamespace(replay=replay)})
    x = torch.ones(34, 2)
    out = torch.zeros(1, 34, 1, 2)
    kda.KDAGraphs._forward(graphs, layer, x, 2 * x, 3 * x, out, out[..., 0], out)
    assert out[:, :19].eq(6).all() and out[:, 19:].eq(0).all()
    assert state[2, :, :, :2].eq(3).all() and state[0, :, :, :2].eq(1).all()
    assert state[1].isnan().all() and state[..., 2].isnan().all()


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="Requires CUDA")
@torch.inference_mode()
def test_chunk_graph_reuse_after_index_cache_eviction():
    device = torch.device("cuda")
    layer = SimpleNamespace(
        head_dim=128,
        local_num_heads=2,
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        get_state_shape=lambda: (None, (2, 128, 128)),
        get_state_dtype=lambda: (None, torch.float32),
        safe_gate=True,
        lower_bound=-5.0,
    )
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        graphs = {loc: kda._ChunkGraph(layer, loc, stream) for loc in kda._layouts(8)}
        for loc in [*graphs, (0, 17), (0, 1, 19), (0, 18)]:
            graph = graphs[loc]
            q, k, v = (torch.randn_like(x) for x in graph.qkv)
            g = -torch.rand_like(graph.g)
            beta = torch.rand_like(graph.beta)
            state = torch.randn_like(graph.state)
            expected = kda.bailing.chunk_kda(
                q=q,
                k=k,
                v=v.clone(),  # FLA writes its output into contiguous V.
                g=g,
                beta=beta,
                initial_state=state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=graph.layout[0],
                safe_gate=True,
                lower_bound=-5.0,
            )
            actual = graph.replay([q, k, v], g, beta, state)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
