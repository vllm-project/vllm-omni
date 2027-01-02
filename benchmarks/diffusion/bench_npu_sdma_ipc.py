# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Benchmark lock-free cross-die SDMA IPC vs ``all_to_all_single`` on 2-die Ascend NPU.

Usage (2-die Atlas A3 / Ascend 910B):

    torchrun --nproc_per_node=2 benchmarks/diffusion/bench_npu_sdma_ipc.py \\
        --bytes-mb 367.5 --num-layers 8 --warmup 3 --iters 15
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist

from vllm_omni.platforms.npu.sdma_ipc import (
    DoubleBufferedSdmaWeightRing,
    allocate_2m_aligned_tensor,
)


def _make_pack_pattern(base_mod: torch.Tensor, *, layer_idx: int, rank: int) -> torch.Tensor:
    offset = (layer_idx * 131 + (rank + 1) * 997) % 251
    return ((base_mod.to(torch.int32) + offset) % 251).to(torch.bfloat16) * 0.01


def _run_ring_pass(
    ring: DoubleBufferedSdmaWeightRing,
    *,
    stream: torch.npu.Stream,
    capturing: bool,
    on_layer_ready: Callable[[int, torch.Tensor], None] | None = None,
) -> None:
    ring.prefetch(0, compute_stream=stream, capturing=capturing)
    for li in range(ring.num_layers):
        if li + 1 < ring.num_layers:
            ring.prefetch(li + 1, compute_stream=stream, capturing=capturing)
        peer_w = ring.wait_ready(li, compute_stream=stream)
        if on_layer_ready is not None:
            on_layer_ready(li, peer_w)
        ring.mark_slot_free(li, compute_stream=stream)


def _verify_eager_full_payload(
    ring: DoubleBufferedSdmaWeightRing,
    base_mod: torch.Tensor,
    *,
    peer_rank: int,
    stream: torch.npu.Stream,
) -> float:
    ring.peer_slot(0).zero_()
    ring.peer_slot(1).zero_()
    max_abs = 0.0

    def _check_layer(li: int, peer_w: torch.Tensor) -> None:
        nonlocal max_abs
        expected = _make_pack_pattern(base_mod, layer_idx=li, rank=peer_rank)
        max_abs = max(max_abs, float((peer_w - expected).abs().max().item()))

    with torch.npu.stream(stream):
        _run_ring_pass(ring, stream=stream, capturing=False, on_layer_ready=_check_layer)
    stream.synchronize()
    return max_abs


def _verify_graph_full_payload_replays(
    ring: DoubleBufferedSdmaWeightRing,
    base_mod: torch.Tensor,
    *,
    peer_rank: int,
    device: torch.device,
    stream: torch.npu.Stream,
    num_replays: int = 2,
) -> float:
    layer_errs = [torch.full((), -1.0, dtype=torch.float32, device=device) for _ in range(ring.num_layers)]

    def _record_err(li: int, peer_w: torch.Tensor) -> None:
        expected = _make_pack_pattern(base_mod, layer_idx=li, rank=peer_rank)
        layer_errs[li].copy_((peer_w - expected).abs().max().float())

    dist.barrier()
    torch.npu.synchronize(device)
    pool = torch.npu.MemPool()
    verify_graph = torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        verify_graph.capture_begin(pool=pool.id)
        _run_ring_pass(ring, stream=stream, capturing=True, on_layer_ready=_record_err)
        verify_graph.capture_end()
    stream.synchronize()

    max_abs = 0.0
    for replay_idx in range(num_replays):
        ring.peer_slot(0).zero_()
        ring.peer_slot(1).zero_()
        for err in layer_errs:
            err.fill_(-1.0)
        with torch.npu.stream(stream):
            verify_graph.replay()
        stream.synchronize()
        vals = [float(err.item()) for err in layer_errs]
        if any(v < 0.0 for v in vals):
            raise RuntimeError(f"Graph verification skipped layer check on replay {replay_idx}: {vals}")
        max_abs = max(max_abs, max(vals))

    verify_graph.reset()
    return max_abs


def _summarize_ms(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    return {
        "mean": statistics.fmean(ordered),
        "min": ordered[0],
        "p50": statistics.median(ordered),
        "max": ordered[-1],
    }


def _benchmark_mode(
    local_packs: list[torch.Tensor],
    base_mod: torch.Tensor,
    *,
    enable_sdma: bool,
    rank: int,
    device: torch.device,
    warmup: int,
    iters: int,
    verify_replays: int,
) -> dict[str, Any]:
    elems_per_layer = int(local_packs[0].numel())
    nbytes_per_layer = elems_per_layer * local_packs[0].element_size()
    num_layers = len(local_packs)
    peer_rank = 1 - rank
    cap_stream = torch.npu.Stream(device=device)

    with DoubleBufferedSdmaWeightRing(local_packs, enable_sdma=enable_sdma) as ring:
        with torch.npu.stream(cap_stream):
            for _ in range(warmup):
                _run_ring_pass(ring, stream=cap_stream, capturing=False)
        cap_stream.synchronize()
        eager_max_abs = _verify_eager_full_payload(ring, base_mod, peer_rank=peer_rank, stream=cap_stream)
        if eager_max_abs != 0.0:
            raise RuntimeError(f"Eager verification failed for {ring.backend}: max_abs={eager_max_abs}")

        eager_samples_ms: list[float] = []
        for _ in range(iters):
            dist.barrier()
            torch.npu.synchronize(device)
            t0 = time.perf_counter()
            with torch.npu.stream(cap_stream):
                _run_ring_pass(ring, stream=cap_stream, capturing=False)
            cap_stream.synchronize()
            eager_samples_ms.append((time.perf_counter() - t0) * 1000.0 / num_layers)
        eager_stats = _summarize_ms(eager_samples_ms)

        graph_max_abs = _verify_graph_full_payload_replays(
            ring,
            base_mod,
            peer_rank=peer_rank,
            device=device,
            stream=cap_stream,
            num_replays=verify_replays,
        )
        if graph_max_abs != 0.0:
            raise RuntimeError(f"Graph verification failed for {ring.backend}: max_abs={graph_max_abs}")

        dist.barrier()
        torch.npu.synchronize(device)
        t_cap = time.perf_counter()
        pool = torch.npu.MemPool()
        graph = torch.npu.NPUGraph()
        with torch.npu.stream(cap_stream):
            graph.capture_begin(pool=pool.id)
            _run_ring_pass(ring, stream=cap_stream, capturing=True)
            graph.capture_end()
        cap_stream.synchronize()
        capture_ms = (time.perf_counter() - t_cap) * 1000.0

        tail_layers = [num_layers - 1] if num_layers == 1 else [num_layers - 2, num_layers - 1]
        for _ in range(verify_replays):
            ring.peer_slot(0).zero_()
            ring.peer_slot(1).zero_()
            with torch.npu.stream(cap_stream):
                graph.replay()
            cap_stream.synchronize()
            for li in tail_layers:
                expected = _make_pack_pattern(base_mod, layer_idx=li, rank=peer_rank)
                graph_max_abs = max(graph_max_abs, float((ring.peer_slot(li) - expected).abs().max().item()))
        if graph_max_abs != 0.0:
            raise RuntimeError(f"Timed graph tail verification failed for {ring.backend}: max_abs={graph_max_abs}")

        graph_samples_ms: list[float] = []
        for _ in range(iters):
            dist.barrier()
            torch.npu.synchronize(device)
            t1 = time.perf_counter()
            with torch.npu.stream(cap_stream):
                graph.replay()
            cap_stream.synchronize()
            graph_samples_ms.append((time.perf_counter() - t1) * 1000.0 / num_layers)
        graph_stats = _summarize_ms(graph_samples_ms)

        graph.reset()
        gb_per_layer = nbytes_per_layer / 1e9
        return {
            "backend": ring.backend,
            "rank": rank,
            "eager_stats": eager_stats,
            "eager_gbps": gb_per_layer / (eager_stats["mean"] / 1000.0),
            "graph_stats": graph_stats,
            "graph_gbps": gb_per_layer / (graph_stats["mean"] / 1000.0),
            "capture_ms": capture_ms,
            "verify_replays": verify_replays,
            "layers_checked": num_layers,
            "elems_per_layer": elems_per_layer,
            "eager_max_abs": float(eager_max_abs),
            "graph_max_abs": float(graph_max_abs),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Ascend cross-die SDMA IPC vs all_to_all_single.")
    parser.add_argument("--bytes-mb", type=float, default=367.5, help="Per-layer packed weight size in MiB.")
    parser.add_argument("--num-layers", type=int, default=8, help="Number of layers in the double-buffered ring.")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup passes before timing.")
    parser.add_argument("--iters", type=int, default=15, help="Timed passes.")
    parser.add_argument("--verify-replays", type=int, default=2, help="Consecutive zeroed replays for verification.")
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
    base_mod = (torch.arange(num_elems, device=device, dtype=torch.int32) % 251).to(torch.int16)
    backing_refs: list[torch.Tensor] = []
    local_packs: list[torch.Tensor] = []
    for li in range(args.num_layers):
        view, backing, _ = allocate_2m_aligned_tensor(num_elems, dtype=torch.bfloat16, device=device)
        view.copy_(_make_pack_pattern(base_mod, layer_idx=li, rank=rank))
        local_packs.append(view)
        backing_refs.append(backing)
    torch.npu.synchronize(device)

    res_a2a = _benchmark_mode(
        local_packs,
        base_mod,
        enable_sdma=False,
        rank=rank,
        device=device,
        warmup=args.warmup,
        iters=args.iters,
        verify_replays=max(2, args.verify_replays),
    )
    res_sdma = _benchmark_mode(
        local_packs,
        base_mod,
        enable_sdma=True,
        rank=rank,
        device=device,
        warmup=args.warmup,
        iters=args.iters,
        verify_replays=max(2, args.verify_replays),
    )

    if rank == 0:
        effective_replays = max(2, args.verify_replays)
        print(
            f"[NPU SDMA IPC Bench] payload={args.bytes_mb:.2f} MiB x {args.num_layers} layers "
            f"(elems_per_layer={num_elems}, warmup={args.warmup}, iters={args.iters}, "
            f"verify_replays={effective_replays})"
        )
        for r in (res_a2a, res_sdma):
            es = r["eager_stats"]
            gs = r["graph_stats"]
            print(
                f"  backend={r['backend']:<18s} "
                f"eager_ms(mean/min/p50/max)={es['mean']:.3f}/{es['min']:.3f}/{es['p50']:.3f}/{es['max']:.3f} "
                f"({r['eager_gbps']:.1f} GB/s/dir) | "
                f"graph_ms(mean/min/p50/max)={gs['mean']:.3f}/{gs['min']:.3f}/{gs['p50']:.3f}/{gs['max']:.3f} "
                f"({r['graph_gbps']:.1f} GB/s/dir, cap={r['capture_ms']:.1f} ms) | "
                f"verify(replays={r['verify_replays']}, layers_checked={r['layers_checked']}, "
                f"elems_per_layer={r['elems_per_layer']}, "
                f"eager_max_abs={r['eager_max_abs']:.6f}, graph_max_abs={r['graph_max_abs']:.6f})"
            )
    del backing_refs
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
