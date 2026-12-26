# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check BF16 parity and time attention through local reverse-exchange packing on one Ascend 950.

Run with one idle device visible and MINDIE_SD_FA_TYPE=ascend_laser_attention.
The degree determines local head count and packing. No collective is launched.
"""

import argparse
import json
import os
import time
from statistics import mean, median

import torch
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON

from vllm_omni.platforms.npu import is_a5
from vllm_omni.platforms.npu.attention.scaled_layout import _scale_transpose, try_scaled_attention


def check_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    if actual.shape != expected.shape or actual.dtype != torch.bfloat16 or expected.dtype != actual.dtype:
        raise ValueError("Expected two BF16 tensors of the same shape")
    for x, y in zip(
        actual.contiguous().view(-1).split(8 << 20), expected.contiguous().view(-1).split(8 << 20), strict=True
    ):
        if not torch.isfinite(x).all().item() or not torch.equal(x.view(torch.int16), y.view(torch.int16)):
            raise ValueError("Non-finite or unequal BF16 values")


@torch.inference_mode()
def benchmark(args: argparse.Namespace) -> dict:
    from mindiesd import attention_forward

    device = torch.device("npu:0")
    backend = torch.get_device_module(device)
    heads = args.heads // args.degree
    shape = (1, args.length, heads, 128)
    rng = torch.Generator().manual_seed(args.seed)
    q, k, v = [torch.randn(shape, dtype=torch.bfloat16, generator=rng).to(device) for _ in range(3)]
    k, v = k[:, : args.valid], v[:, : args.valid]
    scale = shape[-1] ** -0.5

    def original():
        return (
            attention_forward(
                q / 256.0,
                k / 256.0,
                v / 256.0,
                attn_mask=None,
                opt_mode="manual",
                op_type="fused_attn_score",
                layout="BNSD",
                scale=scale * 256.0**2,
            )
            * 256.0
        )

    def candidate():
        result = try_scaled_attention(attention_forward, q, k, v, scale)
        if result is None:
            raise RuntimeError("Fused layout declined the inputs. Check A5 detection, Triton and input strides.")
        return result

    def pack(x):
        return (
            x.reshape(1, args.degree, args.length // args.degree, heads, 128)
            .transpose(0, 3)
            .transpose(0, 1)
            .contiguous()
        )

    for tensor in (q, k, v):
        check_bits(_scale_transpose(tensor, to_bnsd=True), (tensor / 256.0).transpose(1, 2))
    a, b = original(), candidate()
    check_bits(b, a)
    check_bits(pack(b), pack(a))
    del a, b
    print("BF16 checks passed for Q, K, V, output and local send buffer.", flush=True)
    rows = []
    peaks = {"original": 0, "layout": 0}
    calls = (("original", original), ("layout", candidate))
    for i in range(-args.warmup, args.pairs):
        times = {}
        for name, run in calls if i % 2 == 0 else reversed(calls):
            backend.synchronize()
            backend.reset_peak_memory_stats()
            start = time.perf_counter_ns()
            output = pack(run())
            backend.synchronize()
            times[name] = (time.perf_counter_ns() - start) / 1e6
            if i >= 0:
                peaks[name] = max(peaks[name], backend.max_memory_allocated())
            del output
        if i >= 0:
            rows.append(times)
            if (i + 1) % 6 == 0:
                print(f"Completed {i + 1}/{args.pairs} pairs", flush=True)
    saved = [s["original"] - s["layout"] for s in rows]
    return dict(
        settings=vars(args),
        shape=shape,
        exact=True,
        samples_ms=rows,
        medians_ms={name: median(row[name] for row in rows) for name in peaks},
        mean_saved_ms=mean(saved),
        median_saved_ms=median(saved),
        wins=sum(x > 0 for x in saved),
        peak_allocated_bytes=peaks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--heads", type=int, default=56)
    parser.add_argument("--length", type=int, default=104064)
    parser.add_argument("--valid", type=int, default=104018)
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=24)
    args = parser.parse_args()
    if min(args.degree, args.heads, args.valid, args.pairs) <= 0 or args.valid > args.length or args.warmup < 0:
        parser.error("Check input sizes and timing counts")
    if args.heads % args.degree or args.length % args.degree:
        parser.error("Heads and padded sequence length must divide evenly across ranks")
    if current_platform.device_type != "npu" or os.getenv("MINDIE_SD_FA_TYPE") != "ascend_laser_attention":
        parser.error("Select the NPU platform and the prefix attention path")
    if not HAS_TRITON or not is_a5():
        parser.error("This benchmark requires Triton on an Ascend 950 device")
    if args.length * (args.heads // args.degree) * 128 > 2**31 - 1:
        parser.error("Local input exceeds the kernel index range")
    print(json.dumps(benchmark(args)), flush=True)


if __name__ == "__main__":
    main()
