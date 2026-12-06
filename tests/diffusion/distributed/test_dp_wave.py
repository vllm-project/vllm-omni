# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from datetime import timedelta
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from vllm.distributed.utils import init_gloo_process_group

from vllm_omni.diffusion.distributed.dp_wave import DiffusionDPWave

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion, pytest.mark.parallel]


class FakeWorker:
    def __init__(self, group: dist.ProcessGroup, rank: int) -> None:
        self.group = group
        self.rank = rank
        self.remaining = 0
        self.cancel_pending = False
        self.cancel_during_step = False
        self.real_steps = 0
        self.local_work: list[int] = []
        self.group_work: list[int] = []

    def run_step(self) -> bool:
        if self.cancel_pending:
            self.remaining = 0
            self.cancel_pending = False

        local = self.rank + 1 if self.remaining else 0
        self.local_work.append(local)
        work = torch.tensor([local])
        self.group.allreduce([work]).wait()
        self.group_work.append(work.item())
        if self.remaining:
            self.real_steps += 1
            self.remaining -= 1
        if self.cancel_during_step:
            self.cancel_pending = True
            self.cancel_during_step = False
        return self.remaining > 0


def _run_waves(rank: int, rendezvous: str, sync_interval: int) -> None:
    store = dist.FileStore(rendezvous, 2)
    group = init_gloo_process_group(store, rank, 2, timedelta(seconds=15))
    assert not dist.is_initialized()
    wave = DiffusionDPWave(group, sync_interval=sync_interval)
    worker = FakeWorker(group, rank)

    # An idle engine does no work until it receives a coordinator wakeup.
    assert wave.step(worker.run_step) is None
    assert worker.local_work == []
    worker.remaining = 3
    worker.cancel_during_step = rank == 0
    assert wave.start(0)
    assert not wave.start(0)

    # Both workers run the first step. Rank 0 receives a cancellation during
    # that step and switches to dummy work while rank 1 finishes independently.
    drained_at = 3 if sync_interval == 1 else 4
    for step in range(1, drained_at + 1):
        completed = wave.step(worker.run_step)
        assert completed == (0 if step == drained_at else None)
        assert wave.running == (step < drained_at)
        assert not wave.start(0)

    assert worker.real_steps == (1 if rank == 0 else 3)
    expected_local = [1, 0, 0] if rank == 0 else [2, 2, 2]
    assert worker.local_work == expected_local + [0] * (drained_at - 3)
    assert worker.group_work == [3, 2, 2] + [0] * (drained_at - 3)

    # A follow-up wave wakes a rank with no local requests. A late wakeup
    # from wave 0 cannot restart it or reset its sync cadence.
    assert wave.current_wave == 1
    assert wave.step(worker.run_step) is None
    worker.remaining = int(rank == 0)
    assert wave.start(1)
    assert not wave.start(0)
    for step in range(1, sync_interval + 1):
        assert wave.step(worker.run_step) == (1 if step == sync_interval else None)
    assert worker.local_work[drained_at:] == [int(rank == 0)] + [0] * (sync_interval - 1)
    assert worker.group_work[drained_at:] == [1] + [0] * (sync_interval - 1)
    assert not wave.running
    assert wave.current_wave == 2


@pytest.mark.parametrize("sync_interval", [1, 2])
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_dp_wave_lifecycle_gloo(tmp_path, sync_interval):
    torch.multiprocessing.spawn(
        _run_waves, args=(str(tmp_path / "wave-rendezvous"), sync_interval), nprocs=2, join=True
    )


@pytest.mark.parametrize("sync_interval", [0, -1])
def test_dp_wave_requires_positive_sync_interval(sync_interval):
    with pytest.raises(ValueError, match="sync interval must be positive"):
        DiffusionDPWave(Mock(), sync_interval=sync_interval)


def test_dp_wave_rejects_future_wakeup():
    wave = DiffusionDPWave(Mock(), sync_interval=1)
    with pytest.raises(ValueError, match="Expected DP wave 0, got 1"):
        wave.start(1)
    assert not wave.running
