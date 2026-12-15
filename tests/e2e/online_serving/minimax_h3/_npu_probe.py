# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Single-node torchrun probes, separate from the H3 server."""

import json
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from ._npu_observe import observe

TIMEOUT = timedelta(seconds=120)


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
    assert world == 8 and kind in ("broadcast", "all_reduce")
    root = Path("h3-npu-perf")
    root.mkdir(exist_ok=True)
    prefix = f"{os.environ['H3_CASE']}-{kind}-{world}-rank{rank}"
    monitor = observe(root / f"{prefix}-host.jsonl", probe=kind, cards=world) if rank == 0 else nullcontext()
    with monitor, (root / f"{prefix}.jsonl").open("w") as stream:

        def report(**values):
            row = dict(time=time.time(), rank=rank, world=world, kind=kind, **values)
            print(json.dumps(row), file=stream, flush=True)
            if rank == 0:
                print("H3_PROBE", row, flush=True)

        try:
            report(stage="init")
            torch.set_num_threads(1)
            torch_npu.npu.set_device(rank)
            dist.init_process_group("hccl", timeout=TIMEOUT)
            collective(kind, rank, world, report)
            report(stage="passed")
        except Exception as exc:
            report(stage="failed", error=repr(exc))
            raise
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def run_matrix():
    cases = {
        "D": ("CCU_MS", "1024"),
        "A": (None, None),
        "B": ("CCU_MS", None),
        "C": (None, "1024"),
        "E": (None, "800"),
    }
    root = Path("h3-npu-perf")
    root.mkdir(exist_ok=True)
    selected = None
    with (root / "matrix.jsonl").open("w") as results:
        for case, (mode, size) in cases.items():
            env = dict(os.environ, H3_CASE=case)
            for key, value in (("HCCL_OP_EXPANSION_MODE", mode), ("HCCL_BUFFSIZE", size)):
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
            codes = {}
            for op in ("broadcast", "all_reduce"):
                print("H3_START", case, mode, size, op, flush=True)
                cmd = [
                    "timeout",
                    "-k",
                    "30s",
                    "6m",
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=8",
                    "--module",
                    "tests.e2e.online_serving.minimax_h3._npu_probe",
                    op,
                ]
                codes[op] = subprocess.run(cmd, env=env).returncode
            row = dict(case=case, mode=mode, buffer=size, codes=codes)
            print(json.dumps(row), file=results, flush=True)
            print("H3_RESULT", row, flush=True)
            if selected is None and not any(codes.values()):
                selected = env
    if selected is None:
        raise SystemExit("No HCCL case passed both collectives. Skipping video.")
    print("H3_VIDEO", selected["H3_CASE"], flush=True)
    subprocess.run(
        [
            "pytest",
            "-s",
            "-v",
            "tests/e2e/online_serving/minimax_h3/test_minimax_h3_npu_recipe_perf.py",
            "-m",
            "core_model and npu and A5 and cards_8",
            "--run-level",
            "core_model",
        ],
        env=selected,
        check=True,
    )
    result = json.loads((root / "h3-8-tp1.json").read_text())
    assert result["status"] == "passed"


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run_matrix()
    else:
        main(sys.argv[1])
