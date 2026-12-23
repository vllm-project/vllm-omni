# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Isolate unmatched Vidu collectives in disposable worker processes."""

import time
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import FatalDiffusionWorkerError
from vllm_omni.diffusion.models.vidu_s3.overlap import BackboneLane, VotePhase
from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import ViduS3Pipeline
from vllm_omni.diffusion.worker import diffusion_worker
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel]


def _inject_failure(rank, size, path, backend, stage):
    device = torch.device("cpu")
    if backend == "nccl":
        device = torch.device("cuda", rank)
        current_omni_platform.set_device(device)
    dist.init_process_group(backend, init_method=(path / "init").as_uri(), rank=rank, world_size=size)
    backbone = dist.new_group(backend=backend)
    votes = dist.new_group(backend="gloo", timeout=timedelta(seconds=15))
    lane = BackboneLane(device, vote_group=votes)
    value = torch.ones(size, device=device)
    # Initialize both communicators before skipping an operation on rank 1.
    for group in (dist.group.WORLD, backbone):
        dist.all_reduce(value, group=group)
    if backend == "nccl":
        current_omni_platform.synchronize()
    pending = []

    def launch():
        if rank == 1:
            raise RuntimeError("injected before collective")
        if stage == "backbone":
            work = dist.all_reduce(value, group=backbone, async_op=True)
        elif stage == "refiner":
            work = dist.all_to_all_single(torch.empty_like(value), value, async_op=True)
        else:
            work = dist.all_gather([torch.empty_like(value) for _ in range(size)], value, async_op=True)
        pending.append(work)
        return value

    def run():
        try:
            if stage == "output":
                pipe = SimpleNamespace(
                    device=device, _backbone_lane=lane, _next_window=lane.submit(lambda: value), _chunk_in_flight=True
                )
                ViduS3Pipeline.synchronize_ar_diffusion_chunk(pipe, error="output failed" if rank == 0 else None)
            elif stage == "backbone":
                lane.take(lane.submit(launch))
            else:
                lane.settle(launch, VotePhase.REFINE)
        except FatalDiffusionWorkerError as exc:
            assert lane.aborted
            assert len(pending) == int(stage != "output" and rank != 1)
            (path / f"failure-{rank}").write_text(str(exc.__cause__))
            raise

    # Exercise the real worker exit boundary without loading model weights.
    worker_main = diffusion_worker.WorkerProc.worker_main
    worker = Mock()
    worker._worker_busy_loop.side_effect = run
    worker.shutdown.side_effect = lambda: (path / f"unsafe-cleanup-{rank}").touch()
    config = SimpleNamespace(
        log_level="ERROR",
        parallel_config=SimpleNamespace(enable_expert_parallel=False, use_hsdp=False, hsdp_replicate_size=1),
    )
    with patch.object(diffusion_worker, "WorkerProc", return_value=worker):
        worker_main(rank, config, Mock(), None, Mock())


def _check_failure(tmp_path, backend, size, stage):
    ctx = torch.multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=_inject_failure, args=(rank, size, tmp_path, backend, stage)) for rank in range(size)]
    deadline = time.monotonic() + 120
    try:
        for worker in workers:
            worker.start()
        for rank, worker in enumerate(workers):
            worker.join(max(0, deadline - time.monotonic()))
            assert worker.exitcode == 1, f"rank {rank} hung or returned successfully"
            cause = (tmp_path / f"failure-{rank}").read_text()
            if stage == "output":
                assert ("output failed" if rank == 0 else "A peer failed") in cause
            else:
                assert ("injected before collective" if rank == 1 else "A peer failed") in cause
            assert not (tmp_path / f"unsafe-cleanup-{rank}").exists()
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join(5)


@pytest.mark.cpu
@pytest.mark.parametrize("stage", ["backbone", "refiner", "vae"])
def test_unmatched_gloo_collective_retires_workers(tmp_path, stage):
    _check_failure(tmp_path, "gloo", 2, stage)


@hardware_test(res={"cuda": "L4"}, num_cards=4)
@pytest.mark.skipif(not current_omni_platform.is_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("stage", ["backbone", "refiner", "vae", "output"])
def test_tp4_overlap_failure_retires_workers(tmp_path, stage):
    _check_failure(tmp_path, "nccl", 4, stage)
