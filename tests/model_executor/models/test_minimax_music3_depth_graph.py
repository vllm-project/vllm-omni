# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lifecycle and call-time dispatch tests for MiniMax Music 3 DepthGraphCache."""

from __future__ import annotations

import contextlib
import gc
import weakref

import pytest
import torch

from vllm_omni.model_executor.models.minimax_music3 import depth_graph
from vllm_omni.model_executor.models.minimax_music3.depth_graph import DepthGraphCache
from vllm_omni.model_executor.models.minimax_music3.talker import (
    MiniMaxMusic3TalkerForConditionalGeneration,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _dummy_inputs(pairs: int = 2) -> tuple[torch.Tensor, ...]:
    return (
        torch.ones(pairs, 4),
        torch.zeros(pairs, 4),
        torch.arange(pairs, dtype=torch.long),
        torch.zeros(pairs, dtype=torch.long),
        torch.zeros(pairs, dtype=torch.long),
    )


def test_dropped_talker_frees_depth_graphs_without_gc(monkeypatch):
    """Dropping the talker releases captured depth graphs without cyclic GC."""

    class FakeGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1

    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda *_, **__: contextlib.nullcontext())
    monkeypatch.setattr(depth_graph.current_platform, "get_global_graph_pool", lambda: None, raising=False)
    monkeypatch.setattr(DepthGraphCache, "_should_capture", lambda self, pairs, sample: True)

    class _StubTalker(MiniMaxMusic3TalkerForConditionalGeneration):
        def _depth_decode_eager(self, cond, uncond, c0, seeds, positions):
            return c0.clone(), cond + uncond

    talker = _StubTalker.__new__(_StubTalker)
    torch.nn.Module.__init__(talker)
    talker._depth_graphs = DepthGraphCache()

    codes, hidden = talker._depth_decode(*_dummy_inputs(pairs=2))
    assert codes.shape == (2,)
    assert hidden.shape == (2, 4)

    dropped = weakref.ref(talker)
    graph = weakref.ref(talker._depth_graphs._captured[2].graph)
    assert graph() is not None
    assert graph().replays == 1

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del talker
        assert dropped() is None
        assert graph() is None
    finally:
        if was_enabled:
            gc.enable()


def test_depth_graph_cache_replays_and_falls_back_with_call_time_eager(monkeypatch):
    """Call-time ``run_eager`` supports warmup, capture, replay, and fallback."""

    class FakeGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1

    calls: list[int] = []

    def eager_fn(cond, uncond, c0, seeds, positions):
        calls.append(int(c0.shape[0]))
        return c0 + 1, cond + uncond

    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda *_, **__: contextlib.nullcontext())
    monkeypatch.setattr(depth_graph.current_platform, "get_global_graph_pool", lambda: None, raising=False)

    cache = DepthGraphCache(warmup_steps=1)
    inputs = _dummy_inputs(pairs=2)

    # Without CUDA tensors, runs eagerly and never captures.
    codes, _ = cache.run(*inputs, run_eager=eager_fn)
    torch.testing.assert_close(codes, inputs[2] + 1)
    assert calls == [2]
    assert 2 not in cache._captured

    # Force capture path on CPU to verify capture + replay without calling eager again.
    monkeypatch.setattr(DepthGraphCache, "_should_capture", lambda self, pairs, sample: True)
    codes, _ = cache.run(*inputs, run_eager=eager_fn)
    torch.testing.assert_close(codes, inputs[2] + 1)
    assert calls == [2, 2]
    assert cache._captured[2].graph.replays == 1

    # Second call hits the captured graph and does not invoke eager_fn.
    codes2, _ = cache.run(*inputs, run_eager=eager_fn)
    torch.testing.assert_close(codes2, inputs[2] + 1)
    assert calls == [2, 2]
    assert cache._captured[2].graph.replays == 2


def test_depth_graph_cache_requires_eager_when_unbound():
    cache = DepthGraphCache()
    with pytest.raises(ValueError, match="run_eager"):
        cache.run(*_dummy_inputs(pairs=1))
