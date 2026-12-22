# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression tests for CosyVoice3 packed Flow ownership and Euler solves."""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _compiled_estimator(monkeypatch, flow_graph):
    from vllm_omni.model_executor.models.cosyvoice3.code2wav_core import packed_dit

    monkeypatch.setattr(packed_dit, "cosyvoice3_packed_attention_backend", lambda: "fa2")
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: None)
    monkeypatch.setenv("COSYVOICE3_FLOW_GRAPH", "1" if flow_graph else "0")
    monkeypatch.delenv("COSYVOICE3_FLOW_CUDAGRAPH", raising=False)
    # Sixteen channels per group enable the packed convolution and Flow graph path.
    conv = torch.nn.Conv1d(16, 16, 3, dtype=torch.bfloat16)
    dit = SimpleNamespace(
        transformer_blocks=[SimpleNamespace(attn=SimpleNamespace(heads=2, inner_dim=128))],
        static_chunk_size=50,
        input_embed=SimpleNamespace(conv_pos_embed=SimpleNamespace(conv1=[conv], conv2=[conv])),
    )
    estimator = packed_dit.PackedDiT(dit)
    estimator.compile(torch.bfloat16)
    return estimator


@pytest.mark.parametrize("flow_graph", [False, True])
def test_packed_flow_releases_without_cyclic_gc(monkeypatch, flow_graph):
    """Dropping the estimator must release its graph cache before the next capture."""
    estimator = _compiled_estimator(monkeypatch, flow_graph)
    owner = weakref.ref(estimator)
    if flow_graph:
        runner = estimator.graph_runner
        assert runner is not None
        runner_ref = weakref.ref(runner)
        key, *_ = runner._layout((4,), streaming=False)
        runner.graphs[key] = runner._allocate(key, torch.zeros(1, 4, 80), torch.zeros(1, 80), torch.zeros(2))
        cached = weakref.ref(runner.graphs[key])
        del runner
        assert cached() is not None
    else:
        assert estimator.graph_runner is None

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del estimator
        assert owner() is None
        if flow_graph:
            assert runner_ref() is None
            assert cached() is None
    finally:
        if was_enabled:
            gc.enable()


def test_packed_flow_passes_estimator_to_both_solves(monkeypatch):
    """Exercise the compiled call convention with a CPU vector field and real Euler steps."""
    from vllm_omni.model_executor.models.cosyvoice3.code2wav_core import packed_dit

    def vector_field(self, x, mu, *args):
        assert self is estimator
        return mu

    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    monkeypatch.setattr(packed_dit.PackedDiT, "forward_full", vector_field)
    monkeypatch.setattr(packed_dit.PackedDiT, "step_modulations", lambda *args: None)
    estimator = _compiled_estimator(monkeypatch, flow_graph=True)
    noise = torch.zeros(1, 4, 80)
    spks = torch.zeros(1, 80)
    times = torch.tensor([0.0, 0.5, 1.0])
    rows = packed_dit.pack_rows((4,), noise.device)
    result = packed_dit.solve_flow_euler_packed(
        estimator, noise, times, torch.ones_like(noise), spks, noise, rows, cfg_rate=0.5, streaming=False
    )
    torch.testing.assert_close(result, torch.full_like(noise, 1.5))

    runner = estimator.graph_runner
    key, *_ = runner._layout(rows.lengths, streaming=False)
    state = runner._allocate(key, noise, spks, times)
    state.mu.fill_(1)
    state.time_span.copy_(times)
    padded = runner._solve(estimator, state, 0.5, key + ((),))
    torch.testing.assert_close(padded[:, : rows.total], result)
