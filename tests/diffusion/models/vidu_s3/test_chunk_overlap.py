# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import threading
import time
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 as vidu
from vllm_omni.diffusion.data import FatalDiffusionWorkerError, OmniDiffusionConfig
from vllm_omni.diffusion.forward_context import (
    get_forward_context,
    is_forward_context_available,
    set_forward_context,
)
from vllm_omni.diffusion.models.vidu_s3 import dense_backbone, overlap, segment_graph
from vllm_omni.diffusion.models.vidu_s3.dense_backbone import ViduS3DenseBackbone
from vllm_omni.diffusion.models.vidu_s3.dense_refiner import ViduS3DenseRefiner
from vllm_omni.diffusion.models.vidu_s3.overlap import (
    REFINER_SIDE,
    VOTE_TIMEOUT,
    BackboneLane,
    LaunchTurns,
    VotePhase,
    captures_allowed,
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


def _launch_segments(order, name, blocks, per_segment):
    for start in range(0, blocks, per_segment):
        end = min(start + per_segment, blocks)
        order.append(f"{name}{start}-{end}")
        yield_launch_turn(end - start)
    order.append(f"{name}-end")
    return torch.zeros(1)


def test_turn_moves_after_the_same_number_of_blocks_on_both_sides():
    # Segmented refiner graph (yields every 4 blocks) beside an eager backbone
    # (yields every block): the backbone launches 4 blocks per turn as well.
    lane = BackboneLane(torch.device("cpu"))
    order: list[str] = []
    turns = LaunchTurns(blocks_per_turn=4)
    window = lane.submit(lambda: _launch(order, "b", 10, 0.0), turns=turns)
    with turns.hold(REFINER_SIDE):
        _launch_segments(order, "r", 10, 4)
    lane.take(window)
    assert order == [
        "r0-4",
        "b0", "b1", "b2", "b3",
        "r4-8",
        "b4", "b5", "b6", "b7",
        "r8-10",
        "r-end",
        "b8", "b9", "b-end",
    ]  # fmt: skip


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

    def refine():
        with turns.hold(REFINER_SIDE):
            return work("refiner")

    window = lane.submit(lambda: work("backbone"), turns=turns)
    if failing == "refiner":
        with pytest.raises(FatalDiffusionWorkerError) as aborted:
            lane.settle(refine, VotePhase.REFINE)
        assert window.result(timeout=5)[0] == 1
    else:
        assert lane.settle(refine, VotePhase.REFINE) == 1
        with pytest.raises(FatalDiffusionWorkerError) as aborted:
            lane.take(window)
    assert str(aborted.value.__cause__) == failing
    assert lane.aborted
    with pytest.raises(FatalDiffusionWorkerError):
        lane.submit(lambda: torch.ones(1))


def test_abort_never_waits_for_device_or_reenters_vote(monkeypatch):
    lane = BackboneLane(torch.device("cpu"), vote_group=Mock())
    lane.stream = Mock()
    vote = Mock()
    monkeypatch.setattr(dist, "all_reduce", vote)
    with pytest.raises(FatalDiffusionWorkerError, match="REFINE"):
        lane.settle(Mock(side_effect=RuntimeError("refiner")), VotePhase.REFINE)
    with pytest.raises(FatalDiffusionWorkerError, match="already failed"):
        lane.drain(Future())
    vote.assert_called_once()
    lane.stream.synchronize.assert_not_called()


@pytest.mark.parametrize("action", ["take", "drain"])
def test_stalled_launch_retires_worker(monkeypatch, action):
    lane = BackboneLane(torch.device("cpu"))
    monkeypatch.setattr(overlap, "VOTE_TIMEOUT", VOTE_TIMEOUT * 0)
    with pytest.raises(FatalDiffusionWorkerError) as aborted:
        getattr(lane, action)(Future())
    assert isinstance(aborted.value.__cause__, TimeoutError)


def test_missing_peer_is_fatal(monkeypatch):
    lane = BackboneLane(torch.device("cpu"), vote_group=Mock())
    monkeypatch.setattr(dist, "all_reduce", Mock(side_effect=TimeoutError("missing peer")))
    with pytest.raises(FatalDiffusionWorkerError) as aborted:
        lane.settle(lambda: None, VotePhase.OUTPUT)
    assert isinstance(aborted.value.__cause__, TimeoutError)


def _rank_local_failure(rank, world_size, init_file, failing, results):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    lane = BackboneLane(torch.device("cpu"), vote_group=dist.new_group(backend="gloo"))
    healthy_group = dist.new_group(backend="gloo")
    turns = LaunchTurns()

    def work(name, blocks):
        for block in range(blocks):
            if name == failing and rank == 1 and block == 1:
                raise RuntimeError(f"{name} failed on rank {rank}")
            if name != failing:
                dist.all_reduce(torch.ones(1), group=healthy_group)
            yield_launch_turn()
        return torch.ones(1)

    def refine():
        with turns.hold(REFINER_SIDE):
            return work("refiner", 3)

    outcome = []
    try:
        window = lane.submit(lambda: work("backbone", 4), turns=turns)
        lane.settle(refine, VotePhase.REFINE)
        outcome.append("refined")
        if failing == "output":
            pipe = SimpleNamespace(
                device=torch.device("cpu"), _next_window=window, _backbone_lane=lane, _chunk_in_flight=True
            )
            with patch.object(vidu.current_omni_platform, "synchronize"):
                vidu.ViduS3Pipeline.synchronize_ar_diffusion_chunk(pipe, error="D2H failed" if rank == 0 else None)
        if failing == "phase" and rank == 1:
            lane.drain(window)
        else:
            lane.take(window)
        outcome.append("took")
    except FatalDiffusionWorkerError:
        outcome.append("aborted")
    # Test processes survive the fatal exception to report the outcome.
    # Let any healthy launches finish before destroying their test group.
    if failing != "backbone":
        window.result(timeout=10)
    results[rank] = (outcome, lane.aborted)
    dist.destroy_process_group()


@pytest.mark.parametrize("failing", ["backbone", "refiner", "phase", "output"])
def test_a_rank_local_failure_aborts_every_rank(tmp_path, failing):
    world_size = 2
    results = mp.Manager().dict()
    mp.start_processes(
        _rank_local_failure,
        args=(world_size, tmp_path / "init", failing, results),
        nprocs=world_size,
        start_method="spawn",
    )
    if failing != "refiner":
        expected = (["refined", "aborted"], True)
    else:
        expected = (["aborted"], True)
    assert dict(results) == {0: expected, 1: expected}


@pytest.mark.parametrize("launched", [False, True])
def test_chunk_barrier_does_not_wait_for_prefetch(monkeypatch, launched):
    window = Mock()
    window.done.return_value = launched
    event = Mock()
    window.result.return_value = (Mock(), event)
    pipe = SimpleNamespace(
        device=torch.device("cuda"),
        _next_window=window,
        _backbone_lane=BackboneLane(torch.device("cpu")),
        _chunk_in_flight=True,
    )
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    device_sync = Mock()
    monkeypatch.setattr(vidu.current_omni_platform, "synchronize", device_sync)

    vidu.ViduS3Pipeline.synchronize_ar_diffusion_chunk(pipe, error=None)

    stream.synchronize.assert_called_once_with()
    device_sync.assert_not_called()
    event.synchronize.assert_not_called()
    window.result.assert_not_called()
    assert pipe._next_window is window


def test_output_sync_failure_retires_worker(monkeypatch):
    lane = BackboneLane(torch.device("cpu"))
    pipe = SimpleNamespace(
        device=torch.device("cuda"), _next_window=Future(), _backbone_lane=lane, _chunk_in_flight=True
    )
    stream = Mock()
    stream.synchronize.side_effect = RuntimeError("D2H failed")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    with pytest.raises(FatalDiffusionWorkerError, match="OUTPUT") as aborted:
        vidu.ViduS3Pipeline.synchronize_ar_diffusion_chunk(pipe, error=None)
    assert str(aborted.value.__cause__) == "D2H failed"
    assert lane.aborted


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
    new_group = Mock(side_effect=["backbone", "vote"])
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
        assert new_group.call_args_list == [
            call([0, 1, 2, 3], backend="nccl"),
            call([0, 1, 2, 3], backend="gloo", timeout=VOTE_TIMEOUT),
        ]
        assert build.call_args.kwargs["cp_group"] == "backbone"
        lane = pipe._backbone_lane
        assert isinstance(lane, BackboneLane)
        assert lane.vote_group == "vote"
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
    overlap._CURRENT.turns = (turns, REFINER_SIDE)
    try:
        yield_launch_turn()
    finally:
        overlap._CURRENT.turns = None
    turns.switch.assert_not_called()


class _FakeGraph:
    def __init__(self, body, outputs):
        self.body = body
        self.outputs = outputs

    def replay(self):
        fresh = self.body()
        if isinstance(self.outputs, torch.Tensor):
            self.outputs.copy_(fresh)
            return
        for target, value in zip(self.outputs, fresh, strict=True):
            if isinstance(target, torch.Tensor):
                target.copy_(value)


@pytest.fixture
def cpu_segment_graphs(monkeypatch):
    """Make segment graphs capture on the CPU: a capture runs the body once, a replay reruns it in place."""
    captures = []

    def capture(self, body):
        captures.append(self.name)
        outputs = body()
        return _FakeGraph(body, outputs), outputs

    monkeypatch.setattr(segment_graph._SegmentGraphedForward, "_sync_probe", False)
    monkeypatch.setattr(segment_graph._SegmentGraphedForward, "_graphs_supported", lambda self: True)
    monkeypatch.setattr(segment_graph._SegmentGraphedForward, "_warmup_stream", lambda self: nullcontext())
    monkeypatch.setattr(segment_graph._SegmentGraphedForward, "_capture_graph", capture)
    return captures


def _three_segment_graph(events):
    def first(*, x, scale):
        events.append("first")
        return x + 1, "a"

    def middle(*, state, scale):
        events.append("middle")
        return state * scale, "b"

    def last(*, state, scale):
        events.append("last")
        return state + 3, "c"

    return segment_graph.SegmentedGraph(
        (first, middle, last),
        blocks=(4, 4, 2),
        carried=("scale",),
        combine=lambda carry, extras: (carry, extras),
        device=torch.device("cpu"),
        max_entries=4,
        group=None,
        name="test",
    )


def test_segmented_graph_yields_after_every_segment_and_replays(monkeypatch, cpu_segment_graphs):
    events = []
    monkeypatch.setattr(segment_graph, "yield_launch_turn", lambda blocks: events.append(f"yield{blocks}"))
    graph = _three_segment_graph(events)
    assert not graph.has_variant("v")

    out, extras = graph(x=torch.tensor([2.0]), scale=torch.tensor([2.0]), variant="v")

    assert torch.equal(out, torch.tensor([9.0]))
    assert extras == ["a", "b", "c"]
    assert cpu_segment_graphs == ["test[0]", "test[1]", "test[2]"]
    assert graph.has_variant("v")
    assert graph.count_variant("v") == 1

    events.clear()
    out, _ = graph(x=torch.tensor([5.0]), scale=torch.tensor([3.0]), variant="v")

    assert torch.equal(out, torch.tensor([21.0]))
    assert len(cpu_segment_graphs) == 3
    # A replay reruns the bodies here; the turn still moves after each segment.
    assert events == ["first", "yield4", "middle", "yield4", "last", "yield2"]


def test_segmented_graph_never_captures_while_another_thread_launches(cpu_segment_graphs):
    events: list[str] = []
    graph = _three_segment_graph(events)
    overlap._CURRENT.concurrent = True
    try:
        out, _ = graph(x=torch.tensor([2.0]), scale=torch.tensor([2.0]), variant="v")
    finally:
        overlap._CURRENT.concurrent = False

    assert torch.equal(out, torch.tensor([9.0]))
    assert cpu_segment_graphs == []
    assert graph.eager_fallbacks == 1
    assert not graph.has_variant("v")

    graph(x=torch.tensor([2.0]), scale=torch.tensor([2.0]), variant="v")
    assert len(cpu_segment_graphs) == 3
    overlap._CURRENT.concurrent = True
    try:
        out, _ = graph(x=torch.tensor([5.0]), scale=torch.tensor([3.0]), variant="v")
    finally:
        overlap._CURRENT.concurrent = False

    # A resident key replays even while the other thread launches.
    assert torch.equal(out, torch.tensor([21.0]))
    assert len(cpu_segment_graphs) == 3
    assert graph.eager_fallbacks == 1


def test_segmented_graph_forgets_keys_after_an_eviction(cpu_segment_graphs):
    graph = _three_segment_graph([])
    for value in range(5):
        graph(x=torch.ones(value + 1), scale=torch.ones(1), variant=value)

    # max_entries=4: the fifth shape evicted the first, so no key is trusted until it runs again.
    assert graph.count_variant(4) == 1
    assert not graph.has_variant(0)
    assert not graph.has_variant(3)


class _ArithmeticBlock:
    """Stand-in block whose outputs depend on its position, so a misplaced segment boundary changes them."""

    prepare_audio_conditions = forward_avatar = None

    def __init__(self, index):
        self.index = index

    def __call__(self, first, *args, **kwargs):
        if isinstance(first, torch.Tensor):
            # Refiner block: (video, audio, selector, video_rope, audio_rope).
            audio, selector = args[:2]
            return first * selector + self.index, audio
        if "prepared_kv" in kwargs:
            video = args[0] * 2 + kwargs["prepared_kv"]
            return video, dense_backbone.KV(video, video + self.index)
        audio, cap_k, _, hist_k = args[:4]
        audio = audio + self.index + cap_k.sum() + hist_k.sum()
        return audio, audio * 2, audio * 3, audio * 4


def _arithmetic_backbone(depth):
    backbone = object.__new__(ViduS3DenseBackbone)
    torch.nn.Module.__init__(backbone)
    backbone.device = torch.device("cpu")
    backbone.cp_group = None
    backbone.vidu_blocks = [_ArithmeticBlock(index) for index in range(depth)]
    backbone.patch_embed = lambda video: video + 0.5
    backbone.a_embed = lambda audio: audio - 0.5
    backbone.final_layer = lambda video, step: video * step
    backbone.timesteps = (0.0, 0.5, 1.0)
    backbone.window_chunks = 2
    return backbone


@pytest.mark.parametrize("write", [False, True])
def test_segmented_avatar_step_matches_the_whole_step(write):
    backbone = _arithmetic_backbone(depth=5)
    prepared_kv = tuple(torch.full((3,), float(index)) for index in range(5))
    video = torch.arange(3.0)
    expected = ViduS3DenseBackbone._avatar_step(backbone, video, 2, prepared_kv, None, write=write)

    ViduS3DenseBackbone.enable_avatar_graph(backbone, segment_blocks=2)
    backbone._active_prepared_kv = prepared_kv
    actual = backbone.avatar_graph(video=video, step=2, video_rope=None, write=write, variant="sig")

    assert len(backbone.avatar_graph.graphs) == 3
    assert torch.equal(actual[0], expected[0])
    assert len(actual[1]) == len(expected[1])
    for got, want in zip(actual[1], expected[1], strict=True):
        assert torch.equal(got.key, want.key)
        assert torch.equal(got.value, want.value)


def test_segmented_audio_conditions_match_the_whole_pass():
    backbone = _arithmetic_backbone(depth=5)
    buffers = tuple(tuple(torch.full((4, 2), float(index + kind)) for index in range(5)) for kind in range(4))
    backbone._avatar_cond_static_bufs = buffers
    kwargs = {"audio": torch.ones(3, 2), "audio_rope": None, "audio_history_rope": None, "hist_len": 3, "cap_len": 2}
    expected = ViduS3DenseBackbone._prepare_audio_conditions_graphed(backbone, **kwargs)

    ViduS3DenseBackbone.enable_avatar_graph(backbone, segment_blocks=2)
    actual = backbone.avatar_cond_graph(variant="sig", **kwargs)

    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)


def test_segmented_refiner_matches_the_whole_pass():
    refiner = object.__new__(ViduS3DenseRefiner)
    torch.nn.Module.__init__(refiner)
    refiner.device = torch.device("cpu")
    refiner.cp_group = None
    refiner.vidu_blocks = [_ArithmeticBlock(index) for index in range(5)]
    refiner.final_layer = lambda video, selector: video - selector
    video = torch.arange(3.0)
    expected = ViduS3DenseRefiner._forward_blocks(refiner, video, None, 2, None, None)

    ViduS3DenseRefiner.enable_refiner_graph(refiner, segment_blocks=2)
    actual = refiner.refiner_graph(video=video, audio=None, selector=2, video_rope=None, audio_rope=None, variant="v")

    assert torch.equal(actual, expected)


def test_captures_are_refused_on_both_sides_of_an_overlapped_chunk():
    seen = {}
    turns = LaunchTurns()

    def backbone():
        seen["backbone"] = captures_allowed()
        return torch.zeros(1)

    lane = BackboneLane(torch.device("cpu"))
    future = lane.submit(backbone, turns=turns)
    with turns.hold(REFINER_SIDE):
        seen["refiner"] = captures_allowed()
    lane.take(future)
    seen["after"] = captures_allowed()

    def record(name):
        seen[name] = captures_allowed()
        return torch.zeros(1)

    lane.take(lane.submit(lambda: record("prefetch"), concurrent=True))
    lane.take(lane.submit(lambda: record("serial")))

    assert seen == {"backbone": False, "refiner": False, "after": True, "prefetch": False, "serial": True}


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
    pipe._backbone_lane = BackboneLane(torch.device("cpu"))
    pipe._next_window = None
    pipe._graphs_ready_for_overlap = lambda state, rollout, lr, index: (refiner_ready, backbone_ready)

    def fake_launch(state, index, *, turns=None, concurrent=False):
        # Every window launched from post_decode runs beside this thread.
        assert turns is not None or concurrent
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
    ("refiner_cuda_graph", "avatar_cuda_graph", "blocks"),
    [
        (False, False, 1),
        (True, False, vidu.OVERLAP_GRAPH_SEGMENT_BLOCKS),
        (False, True, vidu.OVERLAP_GRAPH_SEGMENT_BLOCKS),
    ],
)
def test_launch_turn_spans_one_graph_segment_when_any_model_replays_segments(
    refiner_cuda_graph, avatar_cuda_graph, blocks
):
    pipe = SimpleNamespace(refiner_cuda_graph=refiner_cuda_graph, avatar_cuda_graph=avatar_cuda_graph)
    assert vidu.ViduS3Pipeline._launch_turn_blocks(pipe) == blocks


@pytest.mark.parametrize(
    ("step_execution", "world_size", "message"), [(False, 4, "realtime serving"), (True, 1, "more than one GPU")]
)
def test_overlap_needs_realtime_serving_on_several_gpus(step_execution, world_size, message):
    pipe = SimpleNamespace(device=torch.device("cuda"))
    config = SimpleNamespace(step_execution=step_execution, parallel_config=SimpleNamespace(world_size=world_size))
    with pytest.raises(ValueError, match=message):
        vidu.ViduS3Pipeline._validate_overlap_chunks(pipe, config)
