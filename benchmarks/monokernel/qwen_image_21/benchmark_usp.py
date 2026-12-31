# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run with torchrun. Report synchronized slowest-rank wall time for a block stack."""

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
import torch.distributed as dist

from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.catlass.weights import BlockWeights

from .benchmark import measure
from .check import load_weights, reference, target_rope


def worst(value):
    result = torch.tensor([value], device="npu", dtype=torch.float32)
    dist.all_reduce(result, op=dist.ReduceOp.MAX)
    return result.item()


def compare(functions, x, args, label):
    samples = {mode: [] for mode in functions}
    errors = {}
    replay = {}
    for trial, value in enumerate((x, -x, x)):
        expected = functions["omni"](value)
        for name, fn in functions.items():
            if name == "omni":
                continue
            actual = fn(value)
            if trial == 0:
                replay[name] = actual.clone()
            elif trial == 2:
                torch.testing.assert_close(actual, replay.pop(name), atol=0, rtol=0)
            error = worst(((actual.float() - expected.float()).norm() / expected.float().norm()).item())
            if dist.get_rank() == 0:
                print("USP_CHECK", label, name, error, flush=True)
            if not error < 0.05:
                raise AssertionError(f"relative error {error}")
            errors[name] = max(errors.get(name, 0), error)
            if name == "split":
                ref = actual
            elif name == "bridge" and "split" in functions:
                torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    for fn in functions.values():
        measure(lambda: fn(x), 3)
    order = list(functions)
    for i in range(args.rounds):
        for mode in order if i % 2 == 0 else order[::-1]:
            dist.barrier()
            elapsed = measure(lambda: functions[mode](x), args.iterations)
            samples[mode].append(worst(elapsed))
    if dist.get_rank() == 0:
        print(
            "Q21_USP",
            json.dumps(
                dict(
                    label=label,
                    world=dist.get_world_size(),
                    ring=args.ring,
                    layers=args.layers,
                    prefix=args.prefix,
                    iterations=args.iterations,
                    median_ms={k: statistics.median(v) for k, v in samples.items()},
                    relative_l2=errors,
                    samples=samples,
                )
            ),
            flush=True,
        )


@torch.inference_mode()
def sweep(args, u):
    import torch_npu

    from vllm_omni.diffusion.models.qwen_image_21 import qwen_image_21_transformer as q
    from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.catlass.usp import SequencePlan

    torch.manual_seed(42)
    rank, size = dist.get_rank(), dist.get_world_size()
    blocks, weights = [], []
    for i in range(args.layers):
        block = q.QwenImage21TransformerBlock(4096, 32, 128, prefix=f"transformer_blocks.{i}")
        block.to(device="npu", dtype=torch.bfloat16).eval()
        for dst, src in zip(BlockWeights.from_block(block), load_weights(args.model / "transformer", i), strict=True):
            dst.copy_(src)
        for module in block.modules():
            if getattr(module, "quant_method", None) is not None:
                module.quant_method.process_weights_after_loading(module)
        blocks.append(block)
        weights.append(BlockWeights.from_block(block).pack())

    def rand(*shape):
        value = torch.randn(shape, device="npu", dtype=torch.bfloat16)
        dist.broadcast(value, src=0)
        return value

    if rank == 0:
        print(
            "USP_READY",
            q.__file__,
            torch.__version__,
            torch_npu.__version__,
            type(block.attn.attn.attention).__name__,
            flush=True,
        )
    p = args.prefix
    for side in args.sides:
        freq = target_rope(side, side, p)
        m = (freq.shape[0] + size - 1) // size
        pad = size * m - freq.shape[0]
        metadata = None
        if pad:
            freq = torch.cat((freq, freq.new_zeros(pad, 64)))
            valid = torch.arange(p + m * size, device="npu") < p + m * size - pad
            metadata = q.AttentionMetadata(attn_mask=valid[None])
            if args.ring > 1:
                raise ValueError("Ring requires a resolution with no padding")
        full_freq = freq[: m * size - pad]
        freq = freq[rank * m : (rank + 1) * m]
        full_x = rand(1, m * size, 4096)
        x = full_x[:, rank * m : (rank + 1) * m].clone()
        raw = rand(2, 4 * 4096) * 0.1
        s1, g1, s2, g2 = (z[:-1].unsqueeze(1) for z in raw.chunk(4, dim=-1))
        mod = (1 + s1, g1.tanh(), 1 + s2, g2.tanh())
        expanded = tuple(t.expand(1, m, 4096).contiguous() for t in mod)
        prefixes = [(rand(1, p, 32, 128), rand(1, p, 32, 128)) for _ in blocks]
        caches = [{"cond": {"key": k, "value": v}} for k, v in prefixes]
        validated = q.pointwise_eligible(x, expanded[1], expanded[3])

        def native(z):
            for layer, kv in zip(blocks, caches, strict=True):
                z = layer(
                    hidden_states=z,
                    modulation=raw,
                    prepared_modulation=expanded,
                    freqs=freq,
                    kv_cache=kv,
                    sp_decode=True,
                    attn_metadata=metadata,
                    _pointwise_validated=validated,
                )
            return z

        fns = {"omni": native}
        modes = ["split", "bridge"]
        if not pad and args.ring == 1 and 32 % u == 0:
            modes.append("packed")
            if 32 % (2 * u) == 0:
                modes.append("overlap")
        for mode in modes:
            plan = SequencePlan(args.library, freq, p, mode=mode, peers=u)
            fns[mode] = lambda z, plan=plan: plan(z, blocks, weights, mod, prefixes, metadata)
        expected = full_x[:, : m * size - pad]
        for layer, (key, value) in zip(blocks, prefixes, strict=True):
            expected = reference(expected, BlockWeights.from_block(layer), mod, full_freq, key, value)
        local = expected[:, rank * m : (rank + 1) * m].float()
        actual = fns["bridge"](x)[:, : local.shape[1]].float()
        error = worst(((actual - local).norm() / local.norm()).item())
        if rank == 0:
            print("USP_FULL_REFERENCE", side, error, flush=True)
        if not error < 0.05:
            raise AssertionError(f"unsharded relative error {error}")
        compare(fns, x, args, f"{side}x{side}")


def main():
    from vllm.config import set_current_vllm_config

    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--prefix", type=int, default=41)
    parser.add_argument("--sides", type=int, nargs="+", default=[1024, 528])
    parser.add_argument("--ring", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    local = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    size = int(os.environ["WORLD_SIZE"])
    if size < 2 or args.ring <= 0 or size % args.ring:
        parser.error("use at least two ranks and a ring degree dividing the world size")
    if not 1 <= args.layers <= 32 or min(args.rounds, args.iterations) < 1:
        parser.error("expected 1 to 32 layers and positive rounds and iterations")
    torch.npu.set_device(local)
    u = size // args.ring
    if u > 1 and args.ring > 1:
        parser.error("Qwen-Image-2.1 requires either Ulysses or Ring")
    parallel = dict(sequence_parallel_size=size, ulysses_degree=u, ring_degree=args.ring)
    od = OmniDiffusionConfig.from_kwargs(
        model=str(args.model),
        enforce_eager=True,
        dtype=torch.bfloat16,
        parallel_config=DiffusionParallelConfig(**parallel),
    )
    cfg = create_diffusion_vllm_config(torch.device("npu", local), od)
    init_distributed_environment(
        world_size=size, rank=rank, local_rank=local, distributed_init_method="env://", backend="hccl"
    )
    try:
        initialize_model_parallel(**parallel, backend="hccl")
        with (
            set_current_vllm_config(cfg),
            set_current_diffusion_config(od),
            set_forward_context(vllm_config=cfg, omni_diffusion_config=od),
        ):
            sweep(args, u)
    finally:
        destroy_distributed_env()


if __name__ == "__main__":
    main()
