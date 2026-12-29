# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 reference ownership and variable-size tensor exchange."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.reference_parallel import (
    ReferenceTask,
    exchange_conditions,
    plan_references,
)
from vllm_omni.diffusion.models.magi2.references import split_groups

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def test_placement_prioritizes_long_clips_and_preserves_indices():
    tasks = plan_references(degree=4, images=2, videos=3, audios=2, first_frame=True, video_seconds=[3.0, 30.0, 7.0])
    clips = [task for task in tasks if task.kind == "video"]
    assert [task.index for task in clips] == [0, 1, 2]
    assert [task.owner for task in clips] == [3, 1, 2]
    assert sum(task.owner == 1 for task in tasks) == 1
    assert tasks[0].kind == "first_frame"
    assert len(set(tasks)) == len(tasks) == 8


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
def test_each_modality_uses_all_available_groups(kind):
    counts = dict(images=0, videos=0, audios=0)
    counts[kind + "s"] = 7
    tasks = plan_references(degree=3, first_frame=False, **counts)
    assert [t.index for t in tasks] == list(range(7))
    assert [t.owner for t in tasks] == [1, 2, 0, 1, 2, 0, 1]


def test_bad_plan_rejected():
    with pytest.raises(ValueError, match="degree"):
        plan_references(degree=0, images=0, videos=2, audios=0, first_frame=False)
    with pytest.raises(ValueError, match="duration"):
        plan_references(degree=2, images=0, videos=2, audios=0, first_frame=False, video_seconds=[5.0])


def _payload(task: ReferenceTask):
    if task.kind == "audio":
        return torch.full((64, 4 + task.index), float(30 + task.index)).T
    length = 3 + task.index if task.kind == "video" else 1
    value = {"first_frame": 1, "image": 10, "video": 20}[task.kind] + task.index
    return torch.full((48, length, 4, 3 + task.index), float(value)).transpose(-2, -1)


def _exchange_mixed(group, group_size):
    groups = [
        {"audio": "room.wav"},
        {"image": "sun.png"},
        {"video": "water.mp4", "audio": "water.mp4", "own_track": True},
        {"video": "trees.mp4"},
        {"image": "moon.png"},
        {"video": "rain.mp4", "audio": "storm.wav"},
        {"audio": "music.wav"},
    ]
    images, videos, audios, parents, own_track = split_groups(groups)
    assert own_track == [False, True, False, False]
    tasks = plan_references(
        degree=group.world_size // group_size,
        images=len(images),
        videos=len(videos),
        audios=len(audios),
        first_frame=True,
        video_seconds=[3.0, None, 30.0],
    )
    local = {task: _payload(task) for task in reversed(tasks) if task.owner * group_size == group.rank}
    text = torch.arange(3 * 5120).reshape(5120, 3).bfloat16().T
    result = exchange_conditions(
        tasks,
        local,
        text=text if group.rank == 0 else None,
        audio_parents=parents,
        group=group,
        cpu_group=group.group,
        group_size=group_size,
        device="cpu",
    )
    assert result["audio_parents"] == [-1, 0, 2, -1]
    assert torch.equal(result["text"], text)
    assert result["text"].dtype == torch.bfloat16
    for task in tasks:
        actual = result["first_frame"] if task.kind == "first_frame" else result[f"ref_{task.kind}s"][task.index]
        assert actual.is_contiguous()
        assert torch.equal(actual, _payload(task))


def test_single_rank_without_distributed_initialization():
    _exchange_mixed(Magi2ParallelGroup(None, 1, 0), 1)


def _exercise_failures(group):
    tasks = plan_references(degree=2, images=1, videos=1, audios=1, first_frame=True, video_seconds=[10.0])
    local = {task: _payload(task) for task in tasks if task.owner * 2 == group.rank}
    text = torch.zeros(3, 5120, dtype=torch.bfloat16) if group.rank == 0 else None

    def run(payload, parents):
        return exchange_conditions(
            tasks,
            payload,
            text=text,
            audio_parents=parents,
            group=group,
            cpu_group=group.group,
            group_size=2,
            device="cpu",
        )

    with pytest.raises(RuntimeError, match="reference staging"):
        run({} if group.rank == 2 else local, [0])
    with pytest.raises(RuntimeError, match="reference allocation"):
        run(local, [-1] if group.rank == 3 else [0])
    original = torch.empty

    def allocate(size, *args, **kwargs):
        if group.rank == 3 and size == (3, 5120):
            raise torch.OutOfMemoryError("simulated failure receiving text")
        return original(size, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patcher, pytest.raises(torch.OutOfMemoryError, match="reference allocation"):
        patcher.setattr(torch, "empty", allocate)
        run(local, [0])
    assert run(local, [0])["audio_parents"] == [0]


def _check_rank_ownership(group):
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.models.magi2 import pipeline
    from vllm_omni.errors import OmniClientError

    def broadcast(value):
        items = [value]
        dist.broadcast_object_list(items, src=0, group=group.group)
        return items[0]

    world = SimpleNamespace(
        world_size=group.world_size, rank_in_group=group.rank, cpu_group=group.group, broadcast_object=broadcast
    )
    pipe = pipeline.Magi2VideoPipeline.__new__(pipeline.Magi2VideoPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device_str = "cpu"
    pipe._is_output_rank = group.rank == 0
    pipe._parallel_group = group
    pipe._reference_degree = group.world_size
    pipe._encoder_degree = 1
    pipe._encoder_group = None
    pipe._component_on_device = nullcontext
    pipe.text_encoder = SimpleNamespace(
        encode=lambda prompt, groups: torch.tensor([entry["image"] for entry in groups])
    )
    pipe._first_frame_pixels = lambda image, w, h: torch.tensor([[image]])
    pipe._reference_pixels = lambda image: torch.tensor([[image]])
    pipe.image_vae = SimpleNamespace(encode_video=lambda pixels, use_sample: pixels)
    refs = pipeline._RequestMedia(images=[10, 20, 30], spec=[{"image": 2}, {"image": 0}], first_frame=1)

    def prepare(image):
        if image == 30:
            raise OmniClientError("Unreadable image")
        return image

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(parallel_state, "get_world_group", lambda: world)
        patcher.setattr(pipeline, "prepare_reference_image", prepare)
        with pytest.raises(OmniClientError, match="Unreadable image"):
            pipe._shared_conditions("", refs, 32, 32)
        patcher.setattr(pipeline, "prepare_reference_image", lambda image: image)
        output = pipe._shared_conditions("", refs, 32, 32)
        assert output["first_frame"].item() == 20
        assert output["text"].tolist() == [30, 10]
        assert [x.item() for x in output["ref_images"]] == [30, 10]


def _worker(rank: int, uri: str):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=4, timeout=timedelta(seconds=45))
    try:
        group = Magi2ParallelGroup(dist.group.WORLD, 4, rank)
        with torch.inference_mode():
            _exchange_mixed(group, 1)
            _exchange_mixed(group, 2)
            _exercise_failures(group)
            _check_rank_ownership(group)
            result = exchange_conditions(
                [],
                {},
                text=torch.ones(1, 5120) if rank == 0 else None,
                audio_parents=[],
                group=group,
                cpu_group=group.group,
                group_size=1,
                device="cpu",
            )
            assert result["first_frame"] is None
            assert result["ref_images"] == result["ref_videos"] == result["ref_audios"] == []
        subgroup = dist.new_group([1, 3], backend="gloo")
        if rank in (1, 3):
            _exchange_mixed(Magi2ParallelGroup(subgroup, 2, rank // 2), 1)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_reference_exchange_on_four_gloo_ranks(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "reference").as_uri(),), nprocs=4, join=True)
