# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scope TP4 steady video communication with synthetic inputs and real NPU kernels."""

import argparse
import json
import os
from statistics import median

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from vllm_omni.platforms.npu.models.vidu_s3_w4a8 import pack_rows


@torch.inference_mode()
def main(samples: int, repeat: int) -> None:
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", rank)
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Probe requires four NPU ranks")
        torch.manual_seed(2754 + rank)
        local = torch.randn((774, 4096), dtype=torch.bfloat16, device=device)
        input_logits = torch.randn((3096, 256), dtype=torch.float32, device=device)
        smooth = torch.rand((1, 4096), dtype=torch.float32, device=device).add_(0.5)
        # Same scale across ranks models the shared-FC1 quantization contract.
        dist.broadcast(smooth, src=0)
        gathered = local.new_empty((3096, 4096))
        partial = torch.randn_like(gathered)
        scattered = torch.empty_like(local)
        logits = torch.empty_like(input_logits)

        def gather():
            dist.all_gather_into_tensor(gathered, local)

        def scatter():
            dist.reduce_scatter_tensor(scattered, partial)

        def serial():
            logits.copy_(input_logits)
            dist.all_reduce(logits)
            return pack_rows(gathered, smooth)

        def overlap():
            logits.copy_(input_logits)
            work = dist.all_reduce(logits, async_op=True)
            packed = pack_rows(gathered, smooth)
            work.wait()
            return packed

        def measure(fn):
            torch.npu.synchronize()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(repeat):
                fn()
            end.record()
            torch.npu.synchronize()
            return start.elapsed_time(end) / repeat

        gather()
        scatter()
        reference = (*serial(), logits.clone())
        candidate = (*overlap(), logits.clone())
        if not all(torch.equal(first.view(torch.uint8), second.view(torch.uint8))
                   for first, second in zip(reference, candidate, strict=True)):
            raise RuntimeError("Packed rows, scales or logits changed")
        methods = {"gather": gather, "reduce_scatter": scatter, "serial": serial, "overlap": overlap}
        numbers = {name: [] for name in methods}
        for i in range(samples):
            for name in (methods if i % 2 == 0 else reversed(methods)):
                dist.barrier()
                numbers[name].append(measure(methods[name]))
        print(json.dumps({
            "rank": rank, "input": "synthetic, steady video shapes", "precision": "byte identical",
            "samples": numbers, "median_ms": {k: median(v) for k, v in numbers.items()},
        }), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=60)
    args = parser.parse_args()
    main(args.samples, args.repeat)
