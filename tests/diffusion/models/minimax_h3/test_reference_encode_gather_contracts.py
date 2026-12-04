# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared layout rejection and scope-local reuse of validated encoder groups."""

from datetime import timedelta
from functools import partial

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_omni.diffusion.models.minimax_h3.vae_encode_tiling import (
    _gather_clip_results,
    _matching_host_group,
    reference_video_tile_batching,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _check_each_result_layout(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        for case in ("valid", "moment_dtype", "moment_shape", "cls_dtype", "cls_shape"):
            moments = [torch.tensor([float(task)]) for task in range(rank, 4, 2)]
            cls = [value + 10 for value in moments]
            if rank == 1:
                if case == "moment_dtype":
                    moments[1] = moments[1].double()
                elif case == "moment_shape":
                    moments[1] = moments[1].repeat(2)
                elif case == "cls_dtype":
                    cls[1] = cls[1].double()
                elif case == "cls_shape":
                    cls[1] = cls[1].repeat(2)
            if case == "valid":
                values, tokens = _gather_clip_results(moments, cls, 2, 2, dist.group.WORLD, torch.device("cpu"))
                expected = torch.tensor([[0.0, 2.0], [1.0, 3.0]])
                assert torch.equal(torch.stack(values), expected)
                assert torch.equal(torch.stack(tokens), expected + 10)
            else:
                with pytest.raises(ValueError, match="different per-task tensor layouts"):
                    _gather_clip_results(moments, cls, 2, 2, dist.group.WORLD, torch.device("cpu"))
    finally:
        dist.destroy_process_group()


def test_reference_encode_checks_nonfirst_moment_and_cls_layouts(tmp_path):
    mp.spawn(_check_each_result_layout, args=((tmp_path / "layout-group").as_uri(),), nprocs=2)


def _record_group_query(calls, key, original, group=None):
    calls[key] += 1
    return original(group)


def _check_scoped_group_reuse(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=1, timeout=timedelta(seconds=20))
    try:
        group = dist.group.WORLD
        cpu_group = dist.new_group([0], backend="gloo")
        override_group = dist.new_group([0], backend="gloo")
        calls = {"backend": 0, "ranks": 0}
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(dist, "get_backend", partial(_record_group_query, calls, "backend", dist.get_backend))
            patch.setattr(
                dist,
                "get_process_group_ranks",
                partial(_record_group_query, calls, "ranks", dist.get_process_group_ranks),
            )
            with reference_video_tile_batching(4, group, cpu_group=cpu_group):
                assert calls == {"backend": 1, "ranks": 2}
                for _ in range(3):
                    assert _matching_host_group(group, cpu_group) is cpu_group
                assert calls == {"backend": 1, "ranks": 2}
                assert _matching_host_group(group, override_group) is override_group
                assert calls == {"backend": 2, "ranks": 4}
                assert _matching_host_group(override_group, cpu_group) is cpu_group
                assert calls == {"backend": 3, "ranks": 6}
                with reference_video_tile_batching(2, group, cpu_group=cpu_group):
                    assert _matching_host_group(group, cpu_group) is cpu_group
                assert calls == {"backend": 3, "ranks": 6}
                with reference_video_tile_batching(1):
                    assert _matching_host_group(group, cpu_group) is cpu_group
                assert calls == {"backend": 4, "ranks": 8}
                assert _matching_host_group(group, cpu_group) is cpu_group
                assert calls == {"backend": 4, "ranks": 8}
            assert _matching_host_group(group, cpu_group) is cpu_group
            assert calls == {"backend": 5, "ranks": 10}
    finally:
        dist.destroy_process_group()


def test_reference_encode_reuses_only_its_validated_group_pair(tmp_path):
    mp.spawn(_check_scoped_group_reuse, args=((tmp_path / "scoped-group").as_uri(),), nprocs=1)
