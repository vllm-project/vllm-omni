# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from tests.diffusion.weight_management.offload.test_ring_allgather_multiproc import make_case
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.weight_management.offload.plan import Transport
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    pytest.mark.parallel,
    *hardware_marks(res={"cuda": "L4"}, num_cards=2),
]


def nccl_worker(rank, rendezvous, pin, world_size=2):
    """Exercise real shard reconstruction with queued compute on every rank."""
    torch.set_num_threads(1)
    torch.accelerator.set_device_index(rank)
    device = current_omni_platform.get_torch_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
        device_id=device,
    )
    case = None
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            case = make_case(
                monkeypatch, rank, world_size, dist.group.WORLD, device=device, platform=current_omni_platform, pin=pin
            )
            resources = case.transfer
            ring = resources.ring(Transport.ALLGATHER)
            addresses = (
                ring.buffer.data_ptr(),
                *(slot.buffer.data_ptr() for slot in resources.shard_slots),
                resources.order_receives["dit"].data_ptr(),
            )
            assert len(set(addresses)) == 4
            assert all(stage.buffer.is_pinned() == pin for stage in resources._staging)
            inputs = tuple(torch.arange(1, size + 1, dtype=torch.float32, device=device) for size in (3, 67, 129))
            keys = tuple(case.plan.units)
            pending = []
            orders = ((0, 2, 1, 1, 0, 2), (1, 0, 2, 1), (0, 1, 2, 0), (2, 0, 1, 2), (1, 2, 2))
            for wave, order in enumerate(orders):
                with case.runtime.execution(), case.runtime.grad_mode():
                    gate = current_omni_platform.Event()
                    if wave:
                        torch.cuda._sleep(1_000_000_000)
                        gate.record(current_omni_platform.current_stream())
                    for step, index in enumerate(order):
                        key = keys[index]
                        case.runtime.enter_unit(key, case.plan.units[key].roots[0])
                        try:
                            if wave and step == 0:
                                assert not gate.query(), "queued compute delay was not exercised"
                            if step == len(order) - 1 or order[step:] == (2, 2):
                                torch.cuda._sleep(1_000_000_000)
                            block = case.model.dit.blocks[index]
                            pending.append(
                                (
                                    index,
                                    block(inputs[index]),
                                    block.weight.detach().clone(),
                                    block.extra.detach().clone(),
                                )
                            )
                        finally:
                            case.runtime.exit_unit(key)
                assert all(parameter.numel() == 0 for parameter in case.model.parameters())
            for index, output, weight, extra in pending:
                expected_weight = case.values[f"dit.blocks.{index}.weight"]
                assert torch.equal(weight.cpu().view(torch.uint8), expected_weight.view(torch.uint8))
                assert torch.equal(
                    extra.cpu().view(torch.uint8), case.values[f"dit.blocks.{index}.extra"].view(torch.uint8)
                )
                expected_output = torch.nn.functional.linear(inputs[index].cpu(), expected_weight)
                assert torch.equal(output.cpu(), expected_output)
            assert addresses == (
                ring.buffer.data_ptr(),
                *(slot.buffer.data_ptr() for slot in resources.shard_slots),
                resources.order_receives["dit"].data_ptr(),
            )
            assert all(resources.record(key).buffer is None for key in keys)
            case.runtime.before_sleep()
            case.runtime.after_wake()
            with case.runtime.execution(), case.runtime.grad_mode():
                output = case.model.dit.blocks[0](inputs[0])
            assert torch.equal(
                output.cpu(), torch.nn.functional.linear(inputs[0].cpu(), case.values["dit.blocks.0.weight"])
            )
            case.runtime.close()
            case.runtime.close()
            assert case.storage._phase == "closed"
    finally:
        if case is not None:
            case.runtime.close()
        dist.destroy_process_group()


def spawn_nccl(worker, rendezvous, pin, world_size):
    """Bound every NCCL child and reap it even if a peer fails."""
    context = torch.multiprocessing.spawn(worker, args=(rendezvous, pin, world_size), nprocs=world_size, join=False)
    deadline = time.monotonic() + 180
    try:
        while not context.join(timeout=5):
            assert time.monotonic() < deadline, "bounded NCCL runtime test timed out"
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)


@pytest.mark.parametrize("pin", [False, True], ids=["pageable", "pinned"])
def test_real_nccl_shards_keep_queued_compute_bytes_and_fixed_addresses(tmp_path, pin):
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < 2:
        pytest.skip("requires two allocated CUDA devices")
    spawn_nccl(nccl_worker, f"file://{tmp_path / 'nccl'}", pin, 2)
