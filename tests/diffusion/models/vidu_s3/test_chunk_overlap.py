# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 as vidu
from vllm_omni.diffusion.forward_context import (
    get_forward_context,
    is_forward_context_available,
    set_forward_context,
)
from vllm_omni.diffusion.models.vidu_s3.overlap import (
    REFINER_SIDE,
    BackboneLane,
    LaunchTurns,
    yield_launch_turn,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _launch(order, name, blocks, delay):
    for block in range(blocks):
        time.sleep(delay)
        order.append(f"{name}{block}")
        yield_launch_turn()
    order.append(f"{name}-end")
    return torch.zeros(1)


@pytest.mark.parametrize("slow", ["backbone", "refiner"])
@pytest.mark.parametrize(("backbone_blocks", "refiner_blocks"), [(4, 2), (2, 4)])
def test_launch_order_does_not_depend_on_timing(slow, backbone_blocks, refiner_blocks):
    lane = BackboneLane(torch.device("cpu"))
    order: list[str] = []
    turns = LaunchTurns()
    delays = {"backbone": 0.0, "refiner": 0.0, slow: 0.002}
    window = lane.submit(lambda: _launch(order, "b", backbone_blocks, delays["backbone"]), turns=turns)
    with turns.hold(REFINER_SIDE):
        _launch(order, "r", refiner_blocks, delays["refiner"])
    lane.take(window)
    if backbone_blocks > refiner_blocks:
        assert order == ["r0", "b0", "r1", "b1", "r-end", "b2", "b3", "b-end"]
    else:
        assert order == ["r0", "b0", "r1", "b1", "r2", "b-end", "r3", "r-end"]


@pytest.mark.parametrize("failing", ["backbone", "refiner"])
def test_a_failing_side_releases_the_other(failing):
    lane = BackboneLane(torch.device("cpu"))
    turns = LaunchTurns()

    def work(name):
        yield_launch_turn()
        if name == failing:
            raise RuntimeError(name)
        yield_launch_turn()
        return torch.ones(1)

    window = lane.submit(lambda: work("backbone"), turns=turns)
    if failing == "refiner":
        with pytest.raises(RuntimeError, match="refiner"), turns.hold(REFINER_SIDE):
            work("refiner")
        assert lane.take(window) == 1
    else:
        with turns.hold(REFINER_SIDE):
            work("refiner")
        lane.drain(window)
        with pytest.raises(RuntimeError, match="backbone"):
            lane.take(window)


@pytest.mark.parametrize("launched", [False, True])
def test_chunk_barrier_does_not_wait_for_prefetch(monkeypatch, launched):
    window = Mock()
    window.done.return_value = launched
    event = Mock()
    window.result.return_value = (Mock(), event)
    pipe = SimpleNamespace(device=torch.device("cuda"), _next_window=window)
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    device_sync = Mock()
    monkeypatch.setattr(vidu.current_omni_platform, "synchronize", device_sync)

    vidu.ViduS3Pipeline.synchronize_ar_diffusion_chunk(pipe)

    stream.synchronize.assert_called_once_with()
    device_sync.assert_not_called()
    event.synchronize.assert_not_called()
    if not launched:
        window.result.assert_not_called()
    assert pipe._next_window is window


def test_chunk_barrier_surfaces_completed_launch_failure(monkeypatch):
    window = Mock()
    window.done.return_value = True
    window.result.side_effect = RuntimeError("backbone launch failed")
    pipe = SimpleNamespace(device=torch.device("cuda"), _next_window=window)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    with pytest.raises(RuntimeError, match="backbone launch failed"):
        vidu.ViduS3Pipeline.synchronize_ar_diffusion_chunk(pipe)
    assert pipe._next_window is window


def test_take_waits_for_only_the_consumed_event(monkeypatch):
    lane = BackboneLane(torch.device("cpu"))
    lane.stream = Mock()
    window, done, stream = Mock(), Mock(), Mock()
    future = Mock()
    future.result.return_value = (window, done)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    assert lane.take(future) is window
    done.synchronize.assert_called_once_with()
    window.record_stream.assert_called_once_with(stream)
    lane.stream.synchronize.assert_not_called()
    stream.synchronize.assert_not_called()


def test_lane_records_only_cuda_inputs_for_live_prompt(monkeypatch):
    lane = BackboneLane(torch.device("cpu"))
    lane.stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(lane._executor, "submit", Mock())
    host_prompt = torch.zeros(1, 2, 4)
    device_input = Mock(is_cuda=True)

    lane.submit(lambda: host_prompt, inputs=(host_prompt, device_input))

    device_input.record_stream.assert_called_once_with(lane.stream)


def test_lane_keeps_the_forward_context_of_the_step_that_started_it():
    lane = BackboneLane(torch.device("cpu"))
    step_returned = threading.Event()
    seen = []

    def produce():
        assert step_returned.wait(5)
        seen.append(get_forward_context().denoise_step_idx)
        assert torch.is_inference_mode_enabled()
        return torch.zeros(1)

    with set_forward_context(denoise_step_idx=7):
        window = lane.submit(produce)
    assert not is_forward_context_available()
    step_returned.set()
    lane.take(window)
    assert seen == [7]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"variant": "mini"}, "Pro realtime"),
        ({"device": torch.device("cpu")}, "Pro realtime"),
        ({"stage_residency": "cpu_offload"}, "cpu_offload"),
        ({"refiner_cuda_graph": True}, "CUDA graph"),
    ],
)
def test_overlap_rejects_unsupported_configurations(overrides, message):
    pipe = {
        "variant": "pro",
        "device": torch.device("cuda"),
        "stage_residency": "resident",
        "refiner_cuda_graph": False,
    }
    config = SimpleNamespace(step_execution=True)
    vidu.ViduS3Pipeline._validate_overlap_chunks(SimpleNamespace(**pipe), config)
    with pytest.raises(ValueError, match=message):
        vidu.ViduS3Pipeline._validate_overlap_chunks(SimpleNamespace(**{**pipe, **overrides}), config)
