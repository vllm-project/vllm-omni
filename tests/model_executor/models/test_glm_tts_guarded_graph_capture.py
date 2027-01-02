# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests verifying GLM-TTS DiT CUDA graph capture pauses automatic GC."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.model_executor.models.glm_tts import glm_tts_dit_wrapper as dit_wrapper_mod
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _DummyGraph:
    pass


class _DummyDiT(nn.Module):
    def __init__(self, mel_dim: int, on_forward: Callable[[], None]) -> None:
        super().__init__()
        self.proj = nn.Linear(mel_dim, mel_dim, bias=False)
        self.on_forward = on_forward

    def forward(self, *, middle_point: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        self.on_forward()
        return self.proj(middle_point)


@pytest.fixture
def restore_gc():
    was_enabled = gc.isenabled()
    gc.enable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


@pytest.mark.parametrize("failure", [None, "entry", "body"])
def test_glm_tts_dit_capture_pauses_gc_and_preserves_pool(monkeypatch, restore_gc, failure: str | None) -> None:
    captures: list[tuple[object, dict[str, object], bool, bool]] = []
    body_gc: list[bool] = []
    capturing = False
    shared_pool = object()

    @contextmanager
    def record_capture(graph, **kwargs):
        nonlocal capturing
        captures.append((graph, dict(kwargs), gc.isenabled(), torch.is_grad_enabled()))
        if failure == "entry":
            raise RuntimeError("capture entry failed")
        capturing = True
        try:
            yield
        finally:
            capturing = False

    def on_forward() -> None:
        if capturing:
            body_gc.append(gc.isenabled())
            if failure == "body":
                raise RuntimeError("capture body failed")

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _DummyGraph)
    monkeypatch.setattr(torch.cuda, "graph", record_capture)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(dit_wrapper_mod, "CUDAGraph", _DummyGraph)
    monkeypatch.setattr(
        dit_wrapper_mod.current_platform,
        "get_global_graph_pool",
        lambda: shared_pool,
        raising=False,
    )
    monkeypatch.setattr(
        current_omni_platform,
        "guarded_graph_capture",
        OmniPlatform.guarded_graph_capture,
    )

    dit = _DummyDiT(mel_dim=4, on_forward=on_forward)
    wrapper = dit_wrapper_mod.CUDAGraphGLMTTSDiTWrapper(
        dit,
        mel_dim=4,
        condition_dim=4,
        input_frame_rate=25.0,
        mel_framerate=50.0,
        inference_cfg_rate=0.0,
        speech_token_cfg=False,
        spkr_emb_adaln=True,
        t_scheduler="linear",
        enabled=True,
        capture_sizes=[4],
    )
    owner = SimpleNamespace(dit=dit, _dit_cudagraph=wrapper)
    wrapper._n_timesteps = 1
    wrapper._allocate_static_buffers(4, torch.device("cpu"), torch.float32)

    if failure:
        with pytest.raises(RuntimeError, match=f"capture {failure} failed"):
            wrapper._capture(4, torch.device("cpu"))
        assert wrapper.graphs == {}
    else:
        wrapper._capture(4, torch.device("cpu"))
        assert 4 in wrapper.graphs

    assert gc.isenabled()
    assert len(captures) == 1
    graph, kwargs, gc_enabled, grad_enabled = captures[0]
    assert isinstance(graph, _DummyGraph)
    assert gc_enabled is False
    assert body_gc == ([] if failure == "entry" else [False])
    assert grad_enabled is False
    assert kwargs == {"pool": shared_pool, "stream": None, "capture_error_mode": "global"}

    if not failure:
        assert wrapper.graphs[4] is graph
        graph_ref = weakref.ref(wrapper.graphs[4])
        del graph, captures, wrapper, dit
        gc.disable()
        del owner
        assert graph_ref() is None
