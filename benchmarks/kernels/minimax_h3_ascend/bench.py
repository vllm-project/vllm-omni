# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare two BF16 token-sharded FC1 + SwiGLU schedules on a dual-die Ascend 910C."""

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

K, WIDTH, CUT = 5376, 7168, 2048
TILE, CORES, SLOTS = 128, 20, 3
GUARD = 4096


def validate_rows(rows: int) -> int:
    if not (0 < rows < 65536 and rows % 16 == 0):
        raise ValueError("Total gathered rows must be a multiple of 16 in [16, 65520]")
    return rows


def pack_weights(weight: torch.Tensor, cut: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [gate head, up head] and nZ tiles pairing each gate with its up tile."""
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError("Expected a contiguous BF16 matrix")
    rows, k = weight.shape
    if rows % (2 * TILE) or k == 0 or k % 16 or cut % TILE or not 0 < cut < rows // 2:
        raise ValueError("Invalid projection dimensions or prefix width")
    pair = weight.view(2, rows // 2, k)
    head = pair[:, :cut].contiguous().view(2 * cut, k)
    tail = pair[:, cut:].reshape(2, -1, TILE, k // 16, 16)
    packed = tail.permute(3, 1, 0, 2, 4).contiguous().view(k // 16, rows - 2 * cut, 16)
    return head, packed


def slow_rank_median(rank_times: list[list[float]]) -> float:
    if len(rank_times) != 2 or not rank_times[0] or len(rank_times[0]) != len(rank_times[1]):
        raise ValueError("Expected two equally sized non-empty rank traces")
    if any(not math.isfinite(ms) or ms <= 0 for rank in rank_times for ms in rank):
        raise ValueError("Invalid timing")
    return statistics.median(max(pair) for pair in zip(*rank_times, strict=True))


class Pipeline:
    def __init__(self, device: torch.device, tail: torch.Tensor):
        import torch_npu

        self.tail = tail.to(device)
        if self.tail.shape != (K // 16, 2 * (WIDTH - CUT), 16) or torch_npu.get_npu_format(self.tail) != 2:
            raise ValueError("Expected dense storage for packed tail")
        self.ring = torch.full(
            (CORES * SLOTS * TILE * 2 * TILE + 2 * GUARD,), -233, dtype=torch.bfloat16, device=device
        )
        self.stream = torch.npu.current_stream(device).npu_stream
        get_ctrl = ct.CDLL("libruntime.so").rtGetC2cCtrlAddr
        get_ctrl.argtypes = [ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint32)]
        get_ctrl.restype = ct.c_int
        self.ctrl = ct.c_uint64()
        if get_ctrl(ct.byref(self.ctrl), ct.byref(ct.c_uint32())) != 0 or not self.ctrl.value:
            raise RuntimeError("CANN did not provide a cross-core control address")
        self.launch = ct.CDLL(str(Path(__file__).resolve().with_name("fc1_swiglu.so"))).h3_fc1_swiglu
        self.launch.argtypes = [ct.c_uint64] + [ct.c_void_p] * 6 + [ct.c_uint32] * 2
        self.launch.restype = None

    def __call__(self, prefix: torch.Tensor, gathered: torch.Tensor, rows: int) -> torch.Tensor:
        import torch_npu

        if prefix.shape != (rows, 2 * CUT) or gathered.shape != (rows, K):
            raise ValueError("Unexpected AGMM outputs")
        for tensor in (prefix, gathered):
            if (
                tensor.dtype != torch.bfloat16
                or not tensor.is_contiguous()
                or tensor.device != self.tail.device
                or torch_npu.get_npu_format(tensor) != 2
            ):
                raise ValueError("AGMM output must be contiguous ND BF16 on the local NPU")
        out = gathered.new_empty((rows, WIDTH))
        stream = torch.npu.current_stream(gathered.device).npu_stream
        if stream != self.stream:
            raise RuntimeError("AGMM and the epilogue must run on one stream")
        self.launch(
            self.ctrl,
            stream,
            gathered.data_ptr(),
            self.tail.data_ptr(),
            prefix.data_ptr(),
            self.ring[GUARD:].data_ptr(),
            out.data_ptr(),
            rows,
            CUT,
        )
        return out

    def check_guards(self) -> None:
        for guard in (self.ring[:GUARD], self.ring[-GUARD:]):
            if not (guard.cpu() == -233).all():
                raise RuntimeError("Workspace guard was overwritten")


def errors(reference: torch.Tensor, actual: torch.Tensor) -> list[float]:
    values = []
    for part in (slice(0, CUT), slice(CUT, None)):
        expected = reference[:, part].float()
        values.append(float((actual[:, part].float() - expected).norm() / expected.norm()))
    return values


def measure(run, rounds: int, repeats: int) -> list[list[float]]:
    times = [[], []]
    for i in range(rounds):
        for variant in (i % 2, 1 - i % 2):
            torch.npu.synchronize()
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(repeats):
                run(variant)
            torch.npu.synchronize()
            times[variant].append(1000 * (time.perf_counter() - start) / repeats)
    return times


def benchmark(args: argparse.Namespace, rank: int, device: torch.device) -> None:
    import torch_npu

    comm = dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
    generator = torch.Generator().manual_seed(args.seed + rank)
    weight = torch.randn((2 * WIDTH, K), dtype=torch.bfloat16, generator=generator)
    head, tail = pack_weights(weight, CUT)
    torch.npu.config.allow_internal_format = True
    projections = [torch_npu.npu_format_cast(w.to(device), 29).t() for w in (weight, head)]
    pipeline = Pipeline(device, tail)
    if any(torch_npu.get_npu_format(w) != 29 for w in projections):
        raise RuntimeError("Both AGMM weights must use NZ storage")

    record = {
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "chip": torch.npu.get_device_name(rank),
        "seed": args.seed,
        "rounds": args.rounds,
        "repeats": args.repeats,
        "sources": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("bench.py", "fc1_swiglu.cpp", "build.sh")
        },
        "cases": [],
    }
    for rows in args.rows:
        x = torch.randn((rows // 2, K), generator=generator, dtype=torch.bfloat16).to(device)

        def run(variant: int, local=x, count=rows):
            raw, full = torch_npu.npu_all_gather_base_mm(
                local, projections[variant], comm, 2, gather_index=0, gather_output=True, comm_mode="aiv"
            )
            if variant:
                return pipeline(raw, full, count)
            return torch_npu.npu_swiglu(raw, dim=-1)

        local_error = errors(run(0), run(1))
        run(1)
        run(0)
        torch.npu.synchronize()
        pipeline.check_guards()
        diff = torch.tensor(local_error, dtype=torch.float32, device=device)
        dist.all_reduce(diff, op=dist.ReduceOp.MAX)
        max_error = diff.cpu().tolist()
        if any(not math.isfinite(e) or e >= 0.001 for e in max_error):
            raise RuntimeError(f"FC1 + SwiGLU mismatch at {rows} rows: {max_error}")

        times = measure(run, args.rounds, args.repeats)
        pipeline.check_guards()
        local = torch.tensor(times, dtype=torch.float32, device=device)
        both = [torch.empty_like(local) for _ in range(2)]
        dist.all_gather(both, local)
        ref, opt = [[t[i].cpu().tolist() for t in both] for i in (0, 1)]
        case = {
            "rows": rows,
            "max_relative_l2_prefix_tail": max_error,
            "ref_rank_ms": ref,
            "opt_rank_ms": opt,
            "ref_ms": slow_rank_median(ref),
            "opt_ms": slow_rank_median(opt),
        }
        record["cases"].append(case)
        if rank == 0:
            print(f"rows={rows} reference={case['ref_ms']:.4f} ms pipeline={case['opt_ms']:.4f} ms rel_l2={max_error}")
    if rank == 0:
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(record, out, indent=2, allow_nan=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[16528, 16512, 16480, 16544, 16576, 16640])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=8395)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for rows in args.rows:
        validate_rows(rows)
    if args.rounds < 2 or args.rounds % 2 or args.repeats < 1:
        parser.error("Use an even positive number of rounds and positive repeats")
    if args.output.exists():
        parser.error("Choose a new output path")
    if os.environ.get("WORLD_SIZE") != "2" or os.environ.get("LOCAL_WORLD_SIZE") != "2":
        parser.error("Use torchrun on one node with two ranks")

    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    if torch.npu.get_device_name(rank) != "Ascend910_9362":
        raise RuntimeError("The kernel targets Ascend910_9362 only")
    dist.init_process_group("hccl")
    try:
        with torch.inference_mode():
            benchmark(args, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
