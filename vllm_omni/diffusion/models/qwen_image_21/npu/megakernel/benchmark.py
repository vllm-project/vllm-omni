# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Paired eager A/B benchmark for a Qwen-Image-2.1 target-only decode block."""

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch

from . import BlockWeights, DecodePlan
from .check import load_weights, target_rope


def measure(fn, iterations):
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1000 / iterations


def compare(library, block, inputs, *, label, warmup=5, rounds=8, iterations=10):
    """Measure the existing Omni block and the public DecodePlan call on the same input."""
    import torch_npu

    x = inputs["hidden_states"]
    cache = inputs["kv_cache"][inputs.get("cache_branch", "cond")]
    k, v = cache["key"], cache["value"]
    mod = inputs["prepared_modulation"]
    if inputs.get("attn_metadata") is not None or inputs.get("cache_write_len") is not None or mod is None:
        raise ValueError("expected unmasked decode with prepared modulation")

    native = BlockWeights.from_block(block)
    formats = [int(torch_npu.get_npu_format(t)) for t in native]
    torch.npu.synchronize()
    start = time.perf_counter()
    weights = native.pack()
    torch.npu.synchronize()
    pack_ms = (time.perf_counter() - start) * 1000
    attention = block.attn.attn.attention
    print(
        "backend",
        type(attention).__name__,
        "auto_npu_fusion",
        getattr(attention, "auto_npu_fusion", None),
        "weight formats",
        formats,
        flush=True,
    )

    def omni():
        return block(**inputs)

    # Use the model's own tables for both paths. Construct plans outside all timed regions.
    expected = omni()
    plan = DecodePlan(library, inputs["freqs"], k.shape[1])

    def mega():
        return plan(x, weights, mod, k, v)

    torch.npu.synchronize()
    start = time.perf_counter()
    actual = mega()
    torch.npu.synchronize()
    first_ms = (time.perf_counter() - start) * 1000
    a, b = actual.cpu().double().flatten(), expected.cpu().double().flatten()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise FloatingPointError("non-finite output")
    rel = ((a - b).norm() / b.norm()).item()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    del actual, expected, a, b

    fns = [omni, mega]
    samples = [[], []]
    for fn in fns:
        measure(fn, warmup)
    for i in range(rounds):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            samples[j].append(measure(fns[j], iterations))
    baseline, candidate = map(statistics.median, samples)
    result = dict(
        label=label,
        implementation="catlass",
        first_call_ms=first_ms,
        pack_ms=pack_ms,
        packed_mib=sum(t.nbytes for t, w in zip(weights[:5], native[:5], strict=True) if t.data_ptr() != w.data_ptr())
        / (1 << 20),
        omni_formats=formats,
        mega_formats=[int(torch_npu.get_npu_format(t)) for t in weights],
        M=x.shape[1],
        P=k.shape[1],
        warmup=warmup,
        iterations=iterations,
        omni_ms=baseline,
        mega_ms=candidate,
        speedup=baseline / candidate,
        latency_change_pct=100 * (candidate / baseline - 1),
        relative_l2=rel,
        cosine=cos,
        workspace_mib=plan.workspace.nbytes / (1 << 20),
        omni_samples_ms=samples[0],
        mega_samples_ms=samples[1],
    )
    print("Q21_BENCH", json.dumps(result), flush=True)
    return result


@torch.inference_mode()
def sweep(args):
    import torch_npu

    from vllm_omni.diffusion.models.qwen_image_21 import qwen_image_21_transformer as q

    print(
        "model",
        q.__file__,
        "benchmark",
        __file__,
        "library",
        args.library.resolve(),
        flush=True,
    )
    print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(0))
    torch.manual_seed(42)
    block = q.QwenImage21TransformerBlock(4096, 32, 128, prefix=f"transformer_blocks.{args.layer}")
    block.to(device="npu", dtype=torch.bfloat16).eval()
    for dst, src in zip(
        BlockWeights.from_block(block), load_weights(args.model / "transformer", args.layer), strict=True
    ):
        dst.copy_(src)
        if args.omni_layout == "nz" and dst.ndim == 2:
            # Match the eligible QwenImage21Transformer2DModel.load_weights path.
            dst.data = torch_npu.npu_format_cast(dst.data, 29)
            if int(torch_npu.get_npu_format(dst)) != 29:
                raise RuntimeError("NZ unavailable on this runtime")
            torch.testing.assert_close(torch_npu.npu_format_cast(dst, 2), src, atol=0, rtol=0)
    for layer in block.modules():
        if getattr(layer, "quant_method", None) is not None:
            layer.quant_method.process_weights_after_loading(layer)

    def rand(*shape):
        return torch.randn(shape, device="npu", dtype=torch.bfloat16)

    for h, w in ((256, 256), (512, 512), (544, 544), (768, 1024), (1024, 1024), (1024, 1536)):
        p = args.prefix
        freqs = target_rope(h, w, p)
        raw = rand(2, 4 * 4096)
        s1, g1, s2, g2 = (z[:-1].unsqueeze(1) for z in raw.chunk(4, dim=-1))
        inputs = dict(
            hidden_states=rand(1, freqs.shape[0], 4096),
            modulation=raw,
            freqs=freqs,
            kv_cache={"cond": {"key": rand(1, p, 32, 128), "value": rand(1, p, 32, 128)}},
            prepared_modulation=(1 + s1, g1.tanh(), 1 + s2, g2.tanh()),
        )
        compare(args.library, block, inputs, label=f"{h}x{w}")


def main():
    from vllm.config import set_current_vllm_config

    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import OmniDiffusionConfig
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
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--prefix", type=int, default=128)
    parser.add_argument("--omni-layout", choices=("nd", "nz"), default="nz")
    args = parser.parse_args()
    od = OmniDiffusionConfig.from_kwargs(model=str(args.model), enforce_eager=True, dtype=torch.bfloat16)
    cfg = create_diffusion_vllm_config(torch.device("npu", 0), od)
    with tempfile.TemporaryDirectory() as tmp:
        init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method=f"file://{tmp}/dist")
        try:
            initialize_model_parallel(sequence_parallel_size=1)
            with (
                set_current_vllm_config(cfg),
                set_current_diffusion_config(od),
                set_forward_context(vllm_config=cfg, omni_diffusion_config=od),
            ):
                sweep(args)
        finally:
            destroy_distributed_env()


if __name__ == "__main__":
    main()
