# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keep automatic garbage collection out of device-graph capture.

A dead reference cycle that owns a captured graph must not be collected while
another graph is capturing: destroying a graph then invalidates the capture.
"""

import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.platforms.interface import OmniPlatform, pause_gc_during_capture

pytestmark = [pytest.mark.core_model]


@pytest.fixture
def restore_gc():
    was_enabled = gc.isenabled()
    try:
        yield
    finally:
        (gc.enable if was_enabled else gc.disable)()


@pytest.mark.cpu
@pytest.mark.parametrize("enabled", [True, False])
def test_pause_restores_previous_gc_state(restore_gc, enabled: bool) -> None:
    (gc.enable if enabled else gc.disable)()
    with pause_gc_during_capture():
        assert not gc.isenabled()
    assert gc.isenabled() == enabled

    with pytest.raises(RuntimeError), pause_gc_during_capture():
        raise RuntimeError("capture failed")
    assert gc.isenabled() == enabled


@pytest.mark.cpu
@pytest.mark.parametrize("enabled", [True, False])
def test_pause_nested_and_concurrent_captures_keep_gc_disabled(restore_gc, enabled: bool) -> None:
    (gc.enable if enabled else gc.disable)()
    with pause_gc_during_capture():
        assert not gc.isenabled()
        with pause_gc_during_capture():
            assert not gc.isenabled()
        assert not gc.isenabled()
    assert gc.isenabled() == enabled

    first_entered = threading.Event()
    second_entered = threading.Event()
    first_exited = threading.Event()

    def first_worker() -> None:
        try:
            with pause_gc_during_capture():
                assert not gc.isenabled()
                first_entered.set()
                assert second_entered.wait(timeout=5.0)
        finally:
            first_entered.set()
            first_exited.set()

    def second_worker() -> None:
        try:
            assert first_entered.wait(timeout=5.0)
            with pause_gc_during_capture():
                assert not gc.isenabled()
                second_entered.set()
                assert first_exited.wait(timeout=5.0)
                assert not gc.isenabled()
        finally:
            second_entered.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(first_worker)
        f2 = pool.submit(second_worker)
        f1.result(timeout=10.0)
        f2.result(timeout=10.0)
    assert gc.isenabled() == enabled


class _RecordingCapture:
    """Stand-in for ``torch.cuda.graph`` / ``torch.xpu.graph`` that records how it was entered."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple, dict]] = []
        self.gc_enabled: list[bool] = []

    def __call__(self, *args, **kwargs) -> "_RecordingCapture":
        self.calls.append((args, kwargs))
        return self

    def __enter__(self) -> None:
        self.gc_enabled.append(gc.isenabled())

    def __exit__(self, *exc_info) -> None:
        self.gc_enabled.append(gc.isenabled())


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("options", "forwarded"),
    [
        ({}, {"pool": None, "stream": None, "capture_error_mode": "global"}),
        (
            {"pool": "pool", "stream": "stream", "capture_error_mode": "thread_local"},
            {"pool": "pool", "stream": "stream", "capture_error_mode": "thread_local"},
        ),
    ],
    ids=["torch-defaults", "explicit"],
)
def test_guarded_graph_capture_forwards_options_and_pauses_gc(restore_gc, monkeypatch, options, forwarded) -> None:
    capture = _RecordingCapture()
    monkeypatch.setattr(torch.cuda, "graph", capture)
    gc.enable()

    with OmniPlatform.guarded_graph_capture("graph", **options):
        assert not gc.isenabled()

    assert capture.calls == [(("graph",), forwarded)]
    assert capture.gc_enabled == [False, False]
    assert gc.isenabled()

    with pytest.raises(RuntimeError, match="capture failed"), OmniPlatform.guarded_graph_capture("graph", **options):
        raise RuntimeError("capture failed")
    assert capture.gc_enabled == [False] * 4
    assert gc.isenabled()


@pytest.mark.cpu
def test_capture_graph_shares_the_global_pool_thread_locally(restore_gc, monkeypatch) -> None:
    from vllm.platforms import current_platform

    capture, ran = _RecordingCapture(), []
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(torch.cuda, "graph", capture)
    monkeypatch.setattr(current_platform, "get_global_graph_pool", lambda: "shared pool")
    monkeypatch.setattr(OmniPlatform, "is_cuda_alike", lambda self: True)
    gc.enable()

    assert OmniPlatform().capture_graph(lambda: ran.append(True)) == "graph"

    ((args, options),) = capture.calls
    assert args == ("graph",)
    assert options["pool"] == "shared pool"
    assert options["capture_error_mode"] == "thread_local"
    assert capture.gc_enabled == [False, False]
    assert ran == [True]


@pytest.mark.cpu
def test_xpu_guarded_graph_capture_keeps_private_pool(restore_gc, monkeypatch) -> None:
    pytest.importorskip("vllm_xpu_kernels", reason="vLLM's XPUPlatform needs vllm_xpu_kernels")
    from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

    capture = _RecordingCapture()
    monkeypatch.setattr(torch.xpu, "graph", capture)
    gc.enable()

    with XPUOmniPlatform.guarded_graph_capture(
        "graph", pool="pool", stream="stream", capture_error_mode="thread_local"
    ):
        assert not gc.isenabled()

    assert capture.calls == [(("graph",), {"stream": "stream"})]
    assert capture.gc_enabled == [False, False]
    assert gc.isenabled()


class _GraphOwner:
    """A reference cycle that owns a captured graph, like a model's graph cache."""

    def __init__(self, graph) -> None:
        self.graph = graph
        self.cycle = self


@hardware_test(res={"cuda": "L4", "rocm": "MI325", "xpu": "B60"}, num_cards=1)
def test_capture_defers_collection_of_dead_graph_owners(restore_gc) -> None:
    from vllm_omni.platforms import current_omni_platform

    gc.enable()
    static = torch.zeros(4, device=current_omni_platform.device_type)
    owner = _GraphOwner(current_omni_platform.capture_graph(lambda: static.add_(1)))
    dead = weakref.ref(owner)
    del owner
    collections_during_capture = []

    def record_collection(phase: str, info: dict) -> None:
        if phase == "start" and current_omni_platform.is_graph_capturing():
            collections_during_capture.append(info["generation"])

    def capture() -> None:
        assert not gc.isenabled()
        static.mul_(2)

    gc.callbacks.append(record_collection)
    try:
        graph = current_omni_platform.capture_graph(capture)
    finally:
        gc.callbacks.remove(record_collection)
    assert gc.isenabled()
    assert collections_during_capture == []

    static.fill_(3)
    graph.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(static, torch.full_like(static, 6))
    # The dead owner and its graph are still collected, after capture.
    gc.collect()
    assert dead() is None


@hardware_test(res={"cuda": "L4", "rocm": "MI325", "xpu": "B60"}, num_cards=1)
def test_guarded_graph_capture_replays_on_a_caller_owned_stream(restore_gc) -> None:
    from vllm_omni.platforms import current_omni_platform

    accelerator = torch.xpu if current_omni_platform.is_xpu() else torch.cuda
    graph = torch.xpu.XPUGraph() if current_omni_platform.is_xpu() else torch.cuda.CUDAGraph()
    stream = accelerator.Stream()
    static = torch.zeros(4, device=current_omni_platform.device_type)
    gc.enable()

    with current_omni_platform.guarded_graph_capture(
        graph, pool=accelerator.graph_pool_handle(), stream=stream, capture_error_mode="thread_local"
    ):
        assert accelerator.current_stream() == stream
        assert not gc.isenabled()
        static.add_(1)
    assert gc.isenabled()

    static.fill_(3)
    graph.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(static, torch.full_like(static, 4))
