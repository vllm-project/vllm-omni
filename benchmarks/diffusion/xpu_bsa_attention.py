# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Op-level latency for dense XPU FlashAttention vs DeepKLOX BSA."""

import argparse
import time

import torch


def bench(fn, iterations, warmup):
    for _ in range(warmup):
        output = fn()
        torch.xpu.synchronize()
        del output
    samples = []
    for _ in range(iterations):
        torch.xpu.synchronize()
        start = time.perf_counter()
        output = fn()
        torch.xpu.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
        del output
    return samples


def stats(samples):
    ordered = sorted(samples)
    return sum(samples) / len(samples), ordered[len(ordered) // 2], ordered[0], ordered[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-length", type=int, default=110452)
    parser.add_argument("--heads", type=int, default=56)
    parser.add_argument("--kv-heads", type=int, default=56)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--block-size", type=int, choices=(64, 128), default=64)
    parser.add_argument("--sparsity", type=float, default=0.9)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if args.kv_heads != args.heads:
        parser.error("DeepKLOX BSA supports MHA only; pass --kv-heads equal to --heads")

    from vllm._xpu_ops import xpu_ops

    from vllm_omni.diffusion.attention.backends.bsa_attn import DeepKLOXBSAAdapter
    from vllm_omni.diffusion.attention.block_selection.subblock_topk import SubBlockTopK

    device = torch.device("xpu:0")
    with torch.inference_mode():
        torch.manual_seed(0)
        torch.xpu.manual_seed(0)
        query = torch.randn(1, args.sequence_length, args.heads, args.head_dim, device=device, dtype=torch.bfloat16)
        key = torch.randn(1, args.sequence_length, args.kv_heads, args.head_dim, device=device, dtype=torch.bfloat16)
        value = torch.randn_like(key)
        scale = args.head_dim**-0.5
        block = (args.block_size, args.block_size)

        dense = bench(
            lambda: xpu_ops.flash_attn_varlen_func(
                q=query.flatten(0, 1),
                k=key.flatten(0, 1),
                v=value.flatten(0, 1),
                cu_seqlens_q=torch.tensor([0, args.sequence_length], dtype=torch.int32, device=device),
                cu_seqlens_k=torch.tensor([0, args.sequence_length], dtype=torch.int32, device=device),
                max_seqlen_q=args.sequence_length,
                max_seqlen_k=args.sequence_length,
                causal=False,
                softmax_scale=scale,
            ),
            args.iterations,
            args.warmup,
        )

        selector = SubBlockTopK({"target_sparsity": args.sparsity})
        selector.prepare(block, args.head_dim, device)
        selection = selector.select(query, key, scale, 0)

        adapter = DeepKLOXBSAAdapter()
        adapter.prepare("auto", args.head_dim, args.heads, args.kv_heads, device, block)
        sparse = bench(
            lambda: adapter.execute(query, key, value, selection, scale, block),
            args.iterations,
            args.warmup,
        )
        selector_ms = bench(lambda: selector.select(query, key, scale, 0), args.iterations, args.warmup)

    dense_mean, dense_p50, dense_min, dense_max = stats(dense)
    sparse_mean, sparse_p50, sparse_min, sparse_max = stats(sparse)
    selector_mean, selector_p50, selector_min, selector_max = stats(selector_ms)
    total = sparse_mean + selector_mean
    print(
        f"sequence_length={args.sequence_length} heads={args.heads} kv_heads={args.kv_heads} "
        f"block={args.block_size}x{args.block_size} sparsity={args.sparsity}"
    )
    print(f"dense_flash_ms={dense_mean:.3f} p50={dense_p50:.3f} min={dense_min:.3f} max={dense_max:.3f}")
    print(f"adapter_ms={sparse_mean:.3f} p50={sparse_p50:.3f} min={sparse_min:.3f} max={sparse_max:.3f}")
    print(f"selector_ms={selector_mean:.3f} p50={selector_p50:.3f} min={selector_min:.3f} max={selector_max:.3f}")
    print(f"sparse_total_ms={total:.3f}")
    print(f"speedup={dense_mean / total:.3f}")


if __name__ == "__main__":
    main()
