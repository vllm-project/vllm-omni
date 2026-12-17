# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Eight-rank MiniMax-H3 norm/RoPE, transport and attention operator benchmark.

Build the optional assembly cache before starting this script, then run e.g.::

    torchrun --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 \
      --master_port=29604 benchmarks/kernels/bench_minimax_h3_sp8_qkv_attention.py \
      --output-json /tmp/h3-sp8-operator.json

This is a synthetic operator measurement, not a model delivery benchmark. QKV
projection, output projection, the MLP and the rest of the model are excluded.
Every arm includes producer work, ordinary RCCL forward exchange, full two-doc
attention and reverse exchange. The reference producer is the current ROCm helper in the explicitly selected
compiled or eager mode. The fused wire arm requires compiled mode and eps1e-5. Inputs are fixed per
sample/cut. No checkpoint, runtime binary rewriting or external download is used.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict
from unittest.mock import patch

import torch
import torch.distributed as dist

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.distributed.packed_qkv import (
    packed_output_all_to_all,
    packed_qkv_all_to_all,
    prepared_qkv_all_to_all,
)
from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qkv_split_norm_rope
from vllm_omni.diffusion.layers.fused_qkv_norm_rope_wire import fused_qkv_norm_rope_wire
from vllm_omni.diffusion.models.minimax_h3.attention import rocm_sp8
from vllm_omni.diffusion.models.minimax_h3.rocm_kernels.build import default_output, validate_code_object

_CUTS = (37746, 37747, 37748, 37749, 37750, 37751, 37753, 37755, 37757)
_ARMS = ("eager_stock", "eager_fast", "wire_fast")
_ReferenceProducer = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
]
_WireProducer = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class _Timing(TypedDict):
    seed: int
    cut: int
    trial: int
    arm: str
    order: list[str]
    milliseconds: float


class _MaxRankTiming(_Timing):
    rank_milliseconds: list[float]


class _RankRecord(TypedDict):
    rank: int
    device_name: str
    pci_bus_id: str | None
    numerical: list[dict[str, object]]
    producer_qualification: list[dict[str, int]]
    timings: list[_Timing]
    peak_pytorch_allocated_bytes_by_arm: dict[str, int]
    peak_pytorch_reserved_bytes_by_arm: dict[str, int]


def _metadata(cut: int, device: torch.device) -> AttentionMetadata:
    bounds = torch.tensor((0, cut, 37760), dtype=torch.int32, device=device)
    return AttentionMetadata(
        extra={
            "cu_seqlens_q": bounds,
            "cu_seqlens_k": bounds,
            "max_seqlen_q": cut,
            "max_seqlen_k": cut,
            "attention_mask_mode": "none",
        },
        packed_padding=PackedPaddingMetadata(cut, cut, bounds[:2], bounds[:2]),
    )


def _inputs(rank: int, seed: int, cut: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device).manual_seed(seed + 104729 * rank)
    raw = torch.randn((4720, 21504), device=device, dtype=torch.bfloat16, generator=generator)
    weights = torch.Generator(device=device).manual_seed(seed)
    qw = (1 + 0.1 * torch.randn(128, device=device, generator=weights)).to(torch.bfloat16)
    kw = (1 + 0.1 * torch.randn(128, device=device, generator=weights)).to(torch.bfloat16)
    angles = torch.randn((4720, 48), device=device, generator=generator)
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).to(torch.bfloat16)
    used = max(0, min(4720, cut - rank * 4720))
    table[used:, :48] = 1
    table[used:, 48:] = 0
    return raw, qw, kw, table


def _reference_producer(
    raw: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, table: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    return fused_qkv_split_norm_rope(raw, qw, kw, table, 1e-5, num_heads=56, num_kv_heads=56, head_dim=128)


def _wire_producer(raw: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    return fused_qkv_norm_rope_wire(raw, qw, kw, table, 1e-5, 8)


def _producer_qualification(
    inputs: tuple[torch.Tensor, ...],
    reference_producer: _ReferenceProducer,
    wire_producer: _WireProducer,
) -> int:
    """Require the complete wire's BF16 words, rather than an attention tolerance."""
    raw, qw, kw, table = inputs
    query, key, value, _, _ = reference_producer(raw, qw, kw, table)
    expected = torch.stack(
        [
            torch.stack((q, k, v), dim=-2)
            for q, k, v in zip(query.chunk(8, 1), key.chunk(8, 1), value.chunk(8, 1), strict=True)
        ],
        dim=0,
    ).unsqueeze(1)
    actual = wire_producer(raw, qw, kw, table)
    return int((actual.view(torch.int16) != expected.view(torch.int16)).sum().item())


def _operator(
    arm: str,
    inputs: tuple[torch.Tensor, ...],
    metadata: AttentionMetadata,
    stock: FlashAttentionImpl,
    fast: rocm_sp8.MiniMaxH3SP8FlashAttentionImpl,
    reference_producer: _ReferenceProducer,
    wire_producer: _WireProducer,
) -> torch.Tensor:
    raw, qw, kw, table = inputs
    group = dist.group.WORLD
    assert group is not None
    if arm == "wire_fast":
        send = wire_producer(raw, qw, kw, table)
        query, key, value = prepared_qkv_all_to_all(group, send)
    else:
        query, key, value, _, _ = reference_producer(raw, qw, kw, table)
        query, key, value = packed_qkv_all_to_all(group, query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0))
    backend = stock if arm == "eager_stock" else fast
    output = backend.forward_hip(query, key, value, metadata)
    return packed_output_all_to_all(group, output)


def _difference(actual: torch.Tensor, expected: torch.Tensor, atol: float, rtol: float) -> dict[str, object]:
    absolute = (actual.float() - expected.float()).abs()
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    violations = int((absolute > atol + rtol * expected.float().abs()).sum().item())
    result = {
        "shape": list(actual.shape),
        "finite": finite,
        "unequal_bf16_words": int((actual.view(torch.int16) != expected.view(torch.int16)).sum().item()),
        "maximum_absolute_error": float(absolute.max().item()),
        "tolerance_violations": violations,
        "atol": atol,
        "rtol": rtol,
        "passed": finite and violations == 0,
    }
    if not result["passed"]:
        raise AssertionError(f"Full output numerical qualification failed: {result}")
    return result


def _statistics(values: list[float]) -> dict[str, float]:
    return {
        "median_ms": statistics.median(values),
        "mean_ms": statistics.mean(values),
        "std_ms": statistics.pstdev(values),
        "minimum_ms": min(values),
        "maximum_ms": max(values),
    }


@torch.inference_mode()
def run(arguments: argparse.Namespace) -> None:
    os.environ["VLLM_OMNI_H3_SP8_FAST_ATTENTION"] = "1"
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device_index(local_rank)
    device = torch.device("cuda", local_rank)
    backend = torch.get_device_module(device)
    if not torch.version.hip or backend.get_device_properties(device).gcnArchName.split(":")[0] != "gfx950":
        raise RuntimeError("This benchmark requires eight gfx950 ROCm devices")
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 8:
        raise ValueError("Run exactly eight ranks: SP8/Ring1")
    sections = validate_code_object(default_output())
    stock = FlashAttentionImpl(num_heads=7, head_size=128, softmax_scale=128**-0.5)
    fast = rocm_sp8.MiniMaxH3SP8FlashAttentionImpl(num_heads=7, head_size=128, softmax_scale=128**-0.5)
    if stock._kernel_variant != "aiter":
        raise RuntimeError("The comparison requires the unmodified public AITER reference")
    module = rocm_sp8._module(device, backend)
    if module is None:
        raise RuntimeError("Source-built specialization was not prepared; refusing to time a fallback")

    reference_producer: _ReferenceProducer = _reference_producer
    wire_producer: _WireProducer = _wire_producer
    if arguments.reference_mode == "compiled":
        reference_producer = torch.compile(reference_producer, fullgraph=True)
        wire_producer = torch.compile(wire_producer, fullgraph=True)
    qualified_arms: list[str] = list(arguments.arms)
    producer_proofs: list[dict[str, int]] = []
    rejected_arms: dict[str, str] = {}
    if "wire_fast" in qualified_arms:
        for seed in arguments.seeds:
            for cut in arguments.cuts:
                inputs = _inputs(rank, seed, cut, device)
                unequal = _producer_qualification(inputs, reference_producer, wire_producer)
                producer_proofs.append({"seed": seed, "cut": cut, "unequal_bf16_words": unequal})
                del inputs
        total = torch.tensor(
            sum(row["unequal_bf16_words"] for row in producer_proofs), device=device, dtype=torch.int64
        )
        dist.all_reduce(total)
        if total.item():
            qualified_arms.remove("wire_fast")
            rejected_arms["wire_fast"] = (
                f"Producer full-wire BF16 words differ from the current {arguments.reference_mode} reference"
            )
    numerical: list[dict[str, object]] = []
    timings: list[_Timing] = []
    peak_allocated = dict.fromkeys(qualified_arms, 0)
    peak_reserved = dict.fromkeys(qualified_arms, 0)
    try:
        for seed in arguments.seeds:
            for cut in arguments.cuts:
                inputs = _inputs(rank, seed, cut, device)
                metadata = _metadata(cut, device)
                expected = _operator("eager_stock", inputs, metadata, stock, fast, reference_producer, wire_producer)
                actual_forward = module.forward
                calls = 0

                def witness(
                    query: torch.Tensor,
                    key: torch.Tensor,
                    value: torch.Tensor,
                    bounds: torch.Tensor,
                ) -> torch.Tensor:
                    nonlocal calls
                    calls += 1
                    return actual_forward(query, key, value, bounds)

                with patch.object(module, "forward", witness):
                    for arm in qualified_arms[1:]:
                        actual = _operator(arm, inputs, metadata, stock, fast, reference_producer, wire_producer)
                        numerical.append(
                            {
                                "seed": seed,
                                "cut": cut,
                                "arm": arm,
                                **_difference(actual, expected, arguments.atol, arguments.rtol),
                            }
                        )
                        del actual
                if calls != len(qualified_arms) - 1:
                    raise AssertionError(f"Fast dispatch witness expected {len(qualified_arms) - 1} calls, got {calls}")
                del expected
                for arm in qualified_arms:
                    for _ in range(arguments.warmup):
                        _operator(arm, inputs, metadata, stock, fast, reference_producer, wire_producer)
                backend.synchronize(device)
                for trial in range(arguments.trials):
                    order = list(qualified_arms)
                    random.Random(arguments.order_seed + 1009 * seed + 101 * cut + trial).shuffle(order)
                    for arm in order:
                        dist.barrier()
                        backend.synchronize(device)
                        backend.reset_peak_memory_stats(device)
                        start, end = backend.Event(enable_timing=True), backend.Event(enable_timing=True)
                        start.record()
                        for _ in range(arguments.repeat):
                            _operator(arm, inputs, metadata, stock, fast, reference_producer, wire_producer)
                        end.record()
                        end.synchronize()
                        peak_allocated[arm] = max(peak_allocated[arm], backend.max_memory_allocated(device))
                        peak_reserved[arm] = max(peak_reserved[arm], backend.max_memory_reserved(device))
                        timings.append(
                            {
                                "seed": seed,
                                "cut": cut,
                                "trial": trial,
                                "arm": arm,
                                "order": order,
                                "milliseconds": start.elapsed_time(end) / arguments.repeat,
                            }
                        )
                del inputs, metadata
        local: _RankRecord = {
            "rank": rank,
            "device_name": backend.get_device_name(device),
            "pci_bus_id": getattr(backend.get_device_properties(device), "pci_bus_id", None),
            "numerical": numerical,
            "producer_qualification": producer_proofs,
            "timings": timings,
            "peak_pytorch_allocated_bytes_by_arm": peak_allocated,
            "peak_pytorch_reserved_bytes_by_arm": peak_reserved,
        }
        gathered: list[_RankRecord | None] = [None] * world
        dist.all_gather_object(gathered, local)
        if rank == 0:
            ranks = [entry for entry in gathered if entry is not None]
            assert len(ranks) == world
            combined: list[_MaxRankTiming] = []
            for index, row in enumerate(timings):
                matches = [entry["timings"][index] for entry in ranks]
                if any(
                    {k: v for k, v in match.items() if k != "milliseconds"}
                    != {k: v for k, v in row.items() if k != "milliseconds"}
                    for match in matches
                ):
                    raise AssertionError("Rank timing/case order differs")
                combined.append(
                    {
                        **row,
                        "milliseconds": max(match["milliseconds"] for match in matches),
                        "rank_milliseconds": [match["milliseconds"] for match in matches],
                    }
                )
            summary = {
                arm: _statistics([row["milliseconds"] for row in combined if row["arm"] == arm])
                for arm in qualified_arms
            }
            stock_median = summary["eager_stock"]["median_ms"]
            for arm in qualified_arms:
                summary[arm]["median_latency_reduction_percent"] = 100 * (1 - summary[arm]["median_ms"] / stock_median)
            result = {
                "passed": True,
                "world_size": world,
                "shape": [4720, 21504],
                "attention_shape": [1, 37760, 7, 128],
                "arguments": vars(arguments),
                "qualified_arms": qualified_arms,
                "rejected_arms": rejected_arms,
                "scope": (
                    f"{arguments.reference_mode} producer + forward RCCL + eager full two-doc attention + reverse RCCL"
                ),
                "excluded": ["QKV projection", "output projection", "MLP", "model delivery", "module load/JIT/warmup"],
                "memory_scope": (
                    "PyTorch allocator only, common inputs included; HIP module and full model excluded; "
                    "reserved bytes include the common allocator cache retained between arms"
                ),
                "reference": (
                    f"current-main {arguments.reference_mode} fused_qkv_split_norm_rope + public AITER packed varlen"
                ),
                "section_hashes": sections,
                "summary_max_rank": summary,
                "max_rank_timings": combined,
                "per_rank": ranks,
            }
            output = Path(arguments.output_json)
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(output.suffix + ".tmp")
            temporary.write_text(json.dumps(result, indent=2) + "\n")
            temporary.replace(output)
            print(json.dumps({"summary": summary, "rejected_arms": rejected_arms}, indent=2), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--cuts", type=int, nargs="+", choices=_CUTS, default=list(_CUTS))
    parser.add_argument("--reference-mode", choices=("eager", "compiled"), default="compiled")
    parser.add_argument("--arms", nargs="+", choices=_ARMS, default=list(_ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 93])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--order-seed", type=int, default=123)
    parser.add_argument("--atol", type=float, default=0.001)
    parser.add_argument("--rtol", type=float, default=0.02)
    args = parser.parse_args()
    if args.arms[0] != "eager_stock" or len(set(args.arms)) != len(args.arms) or len(args.arms) < 2:
        parser.error("arms must start with eager_stock followed by distinct candidate arms")
    if args.reference_mode == "eager" and "wire_fast" in args.arms:
        parser.error("wire_fast requires the qualified compiled producer; eager mode supports the attention pair only")
    if min(args.warmup, args.trials, args.repeat) < 1:
        parser.error("warmup, trials and repeat must be positive")
    run(args)
