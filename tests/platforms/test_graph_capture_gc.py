# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keep automatic garbage collection out of device-graph capture.

A dead reference cycle that owns a captured graph must not be collected while
another graph is capturing: destroying a graph then invalidates the capture.
"""

import gc
import weakref

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.platforms.interface import pause_gc_during_capture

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
