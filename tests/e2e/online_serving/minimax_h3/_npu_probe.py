# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Single-node torchrun probes, separate from the H3 server."""

import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import psutil
import torch
import torch.distributed as dist
import torch_npu

from ._npu_observe import _iter_memory_cgroup_paths, _read, observe

GIB = 1 << 30
TIMEOUT = timedelta(seconds=120)


def headroom():
    available = psutil.virtual_memory().available
    for group in _iter_memory_cgroup_paths():
        for cap, usage in (("memory.max", "memory.current"), ("memory.limit_in_bytes", "memory.usage_in_bytes")):
            limit, used = _read(group / cap), _read(group / usage)
            if limit.isdigit() and used.isdigit():
                available = min(available, int(limit) - int(used))
    return available


def pin(world, report):
    blocks = []
    step = GIB // 4
    for i in range(192 * GIB // (world * step)):
        if i % 4 == 0:
            room = torch.tensor(headroom(), dtype=torch.long)
            dist.all_reduce(room, op=dist.ReduceOp.MIN)
            report(stage="headroom", available_bytes=room.item(), held_per_rank=i * step)
            if room.item() < 32 * GIB + world * GIB:
                raise RuntimeError("Stopped at host memory reserve")
        report(stage="pin", held_per_rank=i * step, next_bytes=step)
        block = torch.empty(step, dtype=torch.uint8, device="cpu", pin_memory=True)
        assert block.is_pinned()
        block.fill_(1)
        blocks.append(block)
    dist.barrier()
    report(stage="cap_reached", held_per_rank=len(blocks) * step)
    time.sleep(2)


def collective(kind, rank, world, report):
    for name in ("world", "encoder"):
        report(stage="group", group=name)
        group = (
            dist.group.WORLD if name == "world" else dist.new_group(list(range(world)), backend="hccl", timeout=TIMEOUT)
        )
        report(stage=kind, group=name)
        if kind == "broadcast":
            tensor = torch.full((4,), 42 if rank == 0 else 0, dtype=torch.long, device=f"npu:{rank}")
            dist.broadcast(tensor, src=0, group=group)
            assert tensor.tolist() == [42] * 4
        else:
            tensor = torch.tensor([rank + 1], dtype=torch.float32, device=f"npu:{rank}")
            dist.all_reduce(tensor, group=group)
            assert tensor.item() == world * (world + 1) // 2
        report(stage="verified", group=name)


def main(kind):
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    assert (kind == "pin" and world in (1, 4)) or (kind in ("broadcast", "all_reduce") and world in (2, 4, 8))
    root = Path("h3-npu-perf")
    root.mkdir(exist_ok=True)
    prefix = f"{kind}-{world}-rank{rank}"
    with (root / f"{prefix}.jsonl").open("w") as stream:

        def report(**values):
            row = dict(time=time.time(), rank=rank, world=world, kind=kind, **values)
            print(json.dumps(row), file=stream, flush=True)
            if rank == 0 and values["stage"] != "pin":
                print("H3_PROBE", row, flush=True)

        try:
            report(stage="init")
            torch.set_num_threads(1)
            torch_npu.npu.set_device(rank)
            dist.init_process_group("gloo" if kind == "pin" else "hccl", timeout=TIMEOUT)
            if kind == "pin":
                pin(world, report)
            else:
                collective(kind, rank, world, report)
            report(stage="passed")
        except Exception as exc:
            report(stage="failed", error=repr(exc))
            raise
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "watch":
        import subprocess

        operation, count = sys.argv[2:]
        directory = Path("h3-npu-perf")
        directory.mkdir(exist_ok=True)
        with observe(directory / f"{operation}-{count}-host.jsonl", probe=operation, cards=int(count)):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node",
                    count,
                    "--module",
                    "tests.e2e.online_serving.minimax_h3._npu_probe",
                    operation,
                ],
                check=True,
            )
    else:
        main(mode)
