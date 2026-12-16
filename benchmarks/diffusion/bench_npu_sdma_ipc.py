# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Benchmark lock-free cross-die SDMA IPC vs ``all_to_all_single`` on 2-die Ascend NPU.

Compares unidirectional peer-weight transfer latency, effective bandwidth
(``GB/s/dir``), ``NPUGraph`` capture latency, and bit-exactness across a
multi-layer double-buffered weight ring.

Usage (2-die Atlas A3 / Ascend 910B):

    torchrun --nproc_per_node=2 benchmarks/diffusion/bench_npu_sdma_ipc.py \\
        --bytes-mb 367.5 --num-layers 8 --warmup 3 --iters 15
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist

from vllm_omni.platforms.npu.sdma_ipc import (
    DoubleBufferedSdmaWeightRing,
    allocate_2m_aligned_tensor,
)


def _run_ring_pass(
    ring: DoubleBufferedSdmaWeightRing,
    *,
    stream: torch.npu.Stream,
    capturing: bool,
    checksum_out: list[torch.Tensor] | None = None,
) -> None:
    ring.prefetch(0, compute_stream=stream, capturing=capturing)
    for li in range(ring.num_layers):
        if li + 1 < ring.num_layers:
            ring.prefetch(li + 1, compute_stream=stream, capturing=capturing)
        peer_w = ring.wait_ready(li, compute_stream=stream)
        if checksum_out is not None:
            checksum_out[li].copy_(peer_w[:64])
        ring.mark_slot_free(li, compute_stream=stream)


def _benchmark_mode(
    local_packs: list[torch.Tensor],
    peer_refs: list[torch.Tensor],
    *,
    enable_sdma: bool,
    rank: int,
    device: torch.device,
    warmup: int,
    iters: int,
) -> dict[str, float | str]:
    nbytes_per_layer = local_packs[0].numel() * local_packs[0].element_size()
    num_layers = len(local_packs)
    cap_stream = torch.npu.Stream(device=device)
    checksums = [torch.zeros((64,), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]

    with DoubleBufferedSdmaWeightRing(local_packs, enable_sdma=enable_sdma) as ring:
        # Eager warmup + correctness check
        with torch.npu.stream(cap_stream):
            for _ in range(warmup):
                _run_ring_pass(ring, stream=cap_stream, capturing=False, checksum_out=checksums)
        cap_stream.synchronize()
        eager_max_abs = max((c - ref).abs().max().item() for c, ref in zip(checksums, peer_refs, strict=True))

        # Timed eager iterations
        dist.barrier()
        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        with torch.npu.stream(cap_stream):
            for _ in range(iters):
                _run_ring_pass(ring, stream=cap_stream, capturing=False)
        cap_stream.synchronize()
        eager_ms_per_layer = (time.perf_counter() - t0) * 1000.0 / (iters * num_layers)

        # NPUGraph capture + zero-before-replay bit-exact verification
        dist.barrier()
        torch.npu.synchronize(device)
        t_cap = time.perf_counter()
        pool = torch.npu.MemPool()
        graph = torch.npu.NPUGraph()
        with torch.npu.stream(cap_stream):
            graph.capture_begin(pool=pool.id)
            _run_ring_pass(ring, stream=cap_stream, capturing=True, checksum_out=checksums)
            graph.capture_end()
        cap_stream.synchronize()
        capture_ms = (time.perf_counter() - t_cap) * 1000.0

        # Zero peer slots and checksums before replay so dropped transfers cannot pass.
        ring.peer_slot(0).zero_()
        ring.peer_slot(1).zero_()
        for c in checksums:
            c.zero_()
        with torch.npu.stream(cap_stream):
            graph.replay()
        cap_stream.synchronize()
        graph_max_abs = max((c - ref).abs().max().item() for c, ref in zip(checksums, peer_refs, strict=True))

        # Timed NPUGraph replay iterations
        dist.barrier()
        torch.npu.synchronize(device)
        t1 = time.perf_counter()
        with torch.npu.stream(cap_stream):
            for _ in range(iters):
                graph.replay()
        cap_stream.synchronize()
        graph_ms_per_layer = (time.perf_counter() - t1) * 1000.0 / (iters * num_layers)

        graph.reset()
        gb_per_layer = nbytes_per_layer / 1e9
        return {
            "backend": ring.backend,
            "rank": float(rank),
            "eager_ms": eager_ms_per_layer,
            "eager_gbps": gb_per_layer / (eager_ms_per_layer / 1000.0),
            "graph_ms": graph_ms_per_layer,
            "graph_gbps": gb_per_layer / (graph_ms_per_layer / 1000.0),
            "capture_ms": capture_ms,
            "eager_max_abs": float(eager_max_abs),
            "graph_max_abs": float(graph_max_abs),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Ascend cross-die SDMA IPC vs all_to_all_single.")
    parser.add_argument("--bytes-mb", type=float, default=367.5, help="Per-layer packed weight size in MiB.")
    parser.add_argument("--num-layers", type=int, default=8, help="Number of layers in the double-buffered ring.")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup passes before timing.")
    parser.add_argument("--iters", type=int, default=15, help="Timed passes.")
    args = parser.parse_args()

    import torch_npu  # noqa: F401

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size != 2:
        raise RuntimeError(f"bench_npu_sdma_ipc.py requires world_size=2, got {world_size}")

    num_elems = int(round(args.bytes_mb * 1024 * 1024 / 2))
    backing_refs: list[torch.Tensor] = []
    local_packs: list[torch.Tensor] = []
    for li in range(args.num_layers):
        view, backing, _ = allocate_2m_aligned_tensor(num_elems, dtype=torch.bfloat16, device=device)
        view.fill_(float(rank * 100 + li + 1))
        local_packs.append(view)
        backing_refs.append(backing)
    torch.npu.synchronize(device)

    # Gather tiny 64-elem reference slices for bit-exact verification.
    peer_refs: list[torch.Tensor] = []
    for li in range(args.num_layers):
        gathered = [torch.empty((64,), dtype=torch.bfloat16, device=device) for _ in range(2)]
        dist.all_gather(gathered, local_packs[li][:64].contiguous())
        peer_refs.append(gathered[1 - rank])

    res_a2a = _benchmark_mode(
        local_packs, peer_refs, enable_sdma=False, rank=rank, device=device, warmup=args.warmup, iters=args.iters
    )
    res_sdma = _benchmark_mode(
        local_packs, peer_refs, enable_sdma=True, rank=rank, device=device, warmup=args.warmup, iters=args.iters
    )

    if rank == 0:
        print(
            f"[NPU SDMA IPC Bench] payload={args.bytes_mb:.2f} MiB x {args.num_layers} layers "
            f"(warmup={args.warmup}, iters={args.iters})"
        )
        for r in (res_a2a, res_sdma):
            print(
                f"  backend={r['backend']:<18s} "
                f"eager={r['eager_ms']:.3f} ms ({r['eager_gbps']:.1f} GB/s/dir, max_abs={r['eager_max_abs']:.6f}) | "
                f"graph={r['graph_ms']:.3f} ms ({r['graph_gbps']:.1f} GB/s/dir, cap={r['capture_ms']:.1f} ms, "
                f"max_abs={r['graph_max_abs']:.6f})"
            )
    del backing_refs
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
