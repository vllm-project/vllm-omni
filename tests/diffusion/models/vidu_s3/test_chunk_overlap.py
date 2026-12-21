# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 as vidu
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.forward_context import (
    get_forward_context,
    is_forward_context_available,
    set_forward_context,
)
from vllm_omni.diffusion.models.vidu_s3 import dense_backbone
from vllm_omni.diffusion.models.vidu_s3.dense_backbone import ViduS3DenseBackbone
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


class _Block:
    forward_avatar = forward_editing = None

    def __init__(self, order):
        self.order = order

    def __call__(self, forward, video, *args, **kwargs):
        self.order.append("backbone")
        if "source_kv" in kwargs:
            return video, args[0], None, None
        return video, None


@pytest.mark.parametrize("step", ["avatar", "avatar_static_kv", "editing"])
def test_mini_backbone_hands_over_after_every_block(step):
    order: list[str] = []
    backbone = SimpleNamespace(
        cp_group=None,
        patch_embed=lambda video: video,
        final_layer=lambda video, step: video,
        vidu_blocks=[_Block(order), _Block(order)],
        static_conditions=[None, None],
    )
    video = torch.zeros(1, 4)

    def denoise():
        if step == "avatar":
            return ViduS3DenseBackbone.forward(backbone, video, 1, [None, None], (), None, None, write=False)[0]
        if step == "avatar_static_kv":
            return ViduS3DenseBackbone._avatar_step(backbone, video, 1, (None, None), None, write=False)[0]
        pos = SimpleNamespace(video=SimpleNamespace(cos=video))
        return ViduS3DenseBackbone.editing_step(backbone, video, video, 1, pos, (), cache_sink=False, write=False)[0]

    lane = BackboneLane(torch.device("cpu"))
    turns = LaunchTurns()
    window = lane.submit(denoise, turns=turns)
    with turns.hold(REFINER_SIDE):
        for _ in range(3):
            order.append("refiner")
            yield_launch_turn()
    lane.take(window)
    assert order == ["refiner", "backbone", "refiner", "backbone", "refiner"]


@pytest.mark.parametrize("overlap", [False, True])
def test_mini_backbone_gets_its_own_communicator_only_for_overlap(tmp_path, monkeypatch, overlap):
    world = SimpleNamespace(world_size=4, ranks=[0, 1, 2, 3], device_group="world")
    monkeypatch.setattr(vidu, "get_world_group", lambda: world)
    monkeypatch.setattr(vidu, "get_sp_group", lambda: SimpleNamespace(world_size=4, device_group="ulysses"))
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "nccl")
    new_group = Mock(return_value="backbone")
    monkeypatch.setattr(torch.distributed, "new_group", new_group)
    build = Mock()
    monkeypatch.setattr(dense_backbone, "ViduS3DenseBackbone", build)
    pipe = object.__new__(vidu.ViduS3Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe.od_config = OmniDiffusionConfig(model=str(tmp_path))
    pipe.variant, pipe.task = "mini", "avatar"
    pipe.device = torch.device("cpu")
    pipe.checkpoint = SimpleNamespace(backbone=tmp_path, backbone_precision="int8")
    pipe.overlap_chunks = overlap
    pipe._backbone_lane = None

    pipe.load_backbone()

    if overlap:
        new_group.assert_called_once_with([0, 1, 2, 3], backend="nccl")
        assert build.call_args.kwargs["cp_group"] == "backbone"
        assert isinstance(pipe._backbone_lane, BackboneLane)
    else:
        new_group.assert_not_called()
        assert build.call_args.kwargs["cp_group"] == "ulysses"
        assert pipe._backbone_lane is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"device": torch.device("cpu")}, "realtime serving on CUDA"),
        ({"stage_residency": "cpu_offload"}, "cpu_offload"),
    ],
)
def test_overlap_rejects_unsupported_configurations(overrides, message):
    pipe = {
        "device": torch.device("cuda"),
        "stage_residency": "resident",
        "avatar_cuda_graph": False,
        "refiner_cuda_graph": False,
    }
    config = SimpleNamespace(step_execution=True, parallel_config=SimpleNamespace(world_size=4))
    vidu.ViduS3Pipeline._validate_overlap_chunks(SimpleNamespace(**pipe), config)
    with pytest.raises(ValueError, match=message):
        vidu.ViduS3Pipeline._validate_overlap_chunks(SimpleNamespace(**{**pipe, **overrides}), config)


@pytest.mark.parametrize(
    ("avatar_cuda_graph", "refiner_cuda_graph"),
    [(True, False), (False, True), (True, True)],
)
def test_overlap_accepts_cuda_graph_configurations(avatar_cuda_graph, refiner_cuda_graph):
    pipe = SimpleNamespace(
        device=torch.device("cuda"),
        stage_residency="resident",
        avatar_cuda_graph=avatar_cuda_graph,
        refiner_cuda_graph=refiner_cuda_graph,
    )
    config = SimpleNamespace(step_execution=True, parallel_config=SimpleNamespace(world_size=4))
    vidu.ViduS3Pipeline._validate_overlap_chunks(pipe, config)


def test_yield_launch_turn_is_noop_during_graph_capture(monkeypatch):
    monkeypatch.setattr(vidu.current_omni_platform, "is_graph_capturing", lambda: True)
    turns = Mock()
    from vllm_omni.diffusion.models.vidu_s3 import overlap as overlap_mod

    overlap_mod._CURRENT.turns = (turns, REFINER_SIDE)
    try:
        yield_launch_turn()
    finally:
        overlap_mod._CURRENT.turns = None
    turns.switch.assert_not_called()


class _FakeSegmentGraph:
    def __init__(self, fn):
        self._fn = fn
        self.replays = 0

    def replay(self):
        self.replays += 1
        self._fn()


class _FakePiecewiseGraphedForward:
    """CPU test subclass of GraphedForward exercising piecewise capture/replay."""

    def __new__(cls, *args, **kwargs):
        from vllm_omni.diffusion.cuda_graph import GraphedForward

        class _Impl(GraphedForward):
            _sync_probe = False

            def _graphs_supported(self) -> bool:
                return True

            def _warmup_stream(self):
                from contextlib import nullcontext

                return nullcontext()

            def _capture_graph(self, body):
                out = body()

                def _replay():
                    nonlocal out
                    new_out = body()
                    if isinstance(out, torch.Tensor):
                        out.copy_(new_out)
                    elif isinstance(out, tuple):
                        for dst, src in zip(out, new_out, strict=True):
                            if isinstance(dst, torch.Tensor):
                                dst.copy_(src)

                return _FakeSegmentGraph(_replay), out

        return _Impl(*args, **kwargs)


def test_piecewise_graphed_forward_interleaves_between_segments():
    events: list[str] = []

    def seg0(*, x):
        return x + 1

    def seg1(state, *, x):
        del x
        return state * 2

    def seg2(state, *, x):
        del x
        return state + 3

    graph = _FakePiecewiseGraphedForward(
        lambda *, x: (x + 1) * 2 + 3,
        device=torch.device("cpu"),
        max_entries=2,
        warmup_iters=1,
        segments=(seg0, seg1, seg2),
        between_segments=lambda: events.append("yield"),
    )
    assert not graph.has_variant("v1")
    assert graph.count_variant("v1") == 0

    out1 = graph(x=torch.tensor([2.0]), variant="v1")
    assert torch.equal(out1, torch.tensor([9.0]))
    assert graph.captures == 1
    assert graph.replays == 1
    assert graph.has_variant("v1")
    assert graph.count_variant("v1") == 1
    assert events == ["yield", "yield", "yield"]

    events.clear()
    out2 = graph(x=torch.tensor([5.0]), variant="v1")
    assert torch.equal(out2, torch.tensor([15.0]))
    assert graph.captures == 1
    assert graph.replays == 2
    assert events == ["yield", "yield", "yield"]


@pytest.mark.parametrize(
    ("refiner_ready", "backbone_ready", "expect_overlap", "expect_prefetch"),
    [
        (True, True, True, True),
        (False, True, False, True),
        (True, False, False, False),
        (False, False, False, False),
    ],
)
def test_post_decode_serializes_graph_capture_chunks(
    monkeypatch, refiner_ready, backbone_ready, expect_overlap, expect_prefetch
):
    launched: list[tuple[int, bool]] = []
    pipe = object.__new__(vidu.ViduS3Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe.stage_residency = "resident"
    pipe.task = "avatar"
    pipe.variant = "mini"
    pipe._backbone_lane = object()
    pipe._next_window = None
    pipe._graphs_ready_for_overlap = lambda state, rollout, lr, index: (refiner_ready, backbone_ready)

    def fake_launch(state, index, *, turns=None):
        launched.append((index, turns is not None))
        return f"future-{index}"

    pipe._launch_window = fake_launch
    pipe._refine_window = lambda rollout, lr, index, *, last: torch.zeros(1, 3, 2, 4, 4)
    pipe.peek_chunk_media = lambda state: SimpleNamespace(num_media_frames=2)
    monkeypatch.setattr(vidu, "frames_to_host_rgb", lambda frames: frames)

    rollout = SimpleNamespace(
        pending_window=torch.zeros(1, 16, 3, 2, 2),
        emitted_frames=4,
        output_rank=True,
        soundtrack=None,
    )
    state = SimpleNamespace(chunk_index=1, total_chunks=4, extra={"vidu_s3": rollout})

    vidu.ViduS3Pipeline.post_decode(pipe, state)

    if expect_prefetch:
        assert launched == [(2, expect_overlap)]
        assert pipe._next_window == "future-2"
    else:
        assert launched == []
        assert pipe._next_window is None


@pytest.mark.parametrize(
    ("step_execution", "world_size", "message"), [(False, 4, "realtime serving"), (True, 1, "more than one GPU")]
)
def test_overlap_needs_realtime_serving_on_several_gpus(step_execution, world_size, message):
    pipe = SimpleNamespace(device=torch.device("cuda"))
    config = SimpleNamespace(step_execution=step_execution, parallel_config=SimpleNamespace(world_size=world_size))
    with pytest.raises(ValueError, match=message):
        vidu.ViduS3Pipeline._validate_overlap_chunks(pipe, config)
