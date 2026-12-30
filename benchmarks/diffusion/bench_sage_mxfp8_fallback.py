# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Time real forced-block forwards and raw V2 on paired, packed NHD BF16 QKV.

Run inside the GPU container after installing DeepKLOX:
    SAGE_ATTN_PRECISION=mxfp_hybrid SAGE_ATTN_FORCE_SDPA_BLOCKS=33,34,38,39 VLLM_LOGGING_LEVEL=DEBUG \
      python benchmarks/diffusion/bench_sage_mxfp8_fallback.py --output bench_sage_mxfp8_fallback/result

No model weights or import stubs are used. Each backend gets an independent
module instance of the production wrapper so its import-time environment and
dispatch counters remain intact. Timings include forward dispatch, allocation,
quantization, V smoothing, HMT, and output layout conversion where applicable.
The FP32 reference streams all K/V for evenly spaced sampled query positions;
it never invokes SDPA or a DeepKLOX attention kernel.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch

BLOCKS = (33, 34, 38, 39)
BACKENDS = ("mxfp8", "flash", "raw_v2")
# SAGE_ATTN_PRECISION per wrapper: the forced blocks at SageAttention V2 MXFP8, or at BF16 on flash.
_PRECISION = {"mxfp8": "mxfp_hybrid", "flash": "auto"}
RAW_KWARGS = {
    "tensor_layout": "NHD",
    "precision": "mxfp8",
    "is_causal": False,
    "sm_scale": 128**-0.5,
    "smooth_k": False,
    "smooth_v": True,
    "qk_rotation": "rh128",
    "rotation_seed": 42,
    "return_lse": False,
}


def load_wrapper(backend: str):
    module_name = "vllm_omni.platforms.xpu.attention.sage_attn3"
    os.environ["SAGE_ATTN_PRECISION"] = _PRECISION[backend]
    os.environ["SAGE_ATTN_FORCE_SDPA_BLOCKS"] = ",".join(map(str, BLOCKS))
    source = importlib.util.find_spec(module_name).origin
    name = f"vllm_omni.platforms.xpu.attention._bench_sage_attn3_{backend}"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    # Dispatch counters, without the per-call non-finite check.
    module._SAGE_ATTN3_DEBUG = True
    module._SAGE_ATTN3_CHECK_FINITE = False
    implementations = [
        module.XPUSageAttention3Impl(
            num_heads=40,
            head_size=128,
            softmax_scale=128**-0.5,
            prefix=f"blocks.{block}.attn",
            role="self",
        )
        for block in BLOCKS
    ]
    assert [impl.layer_idx for impl in implementations] == list(BLOCKS)
    if backend == "flash" and any(impl._flash_fallback is None for impl in implementations):
        raise RuntimeError("Actual FlashAttentionImpl is unavailable; refusing an SDPA-labelled flash result")
    return module, implementations


def check_guards(module, impl) -> list[dict]:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata

    q = torch.empty((1, 64, 40, 128), device="xpu", dtype=torch.bfloat16)
    cases = [
        ("empty_sequence", q[:, :0], None, "positive sequence"),
        ("fp32", q.float(), None, "BF16"),
        ("mask", q, AttentionMetadata(attn_mask=torch.ones(64, 64, device="xpu")), "masks"),
        ("valid_kv_prefix", q, AttentionMetadata(extra={"valid_kv_length": 32}), "prefixes"),
    ]
    results = []
    for label, tensor, metadata, expected in cases:
        before = module.get_sage_attn3_call_counts()
        with patch("deepklox.sageattn", side_effect=AssertionError("guard launched raw V2")) as raw:
            try:
                impl.forward(tensor, tensor, tensor, metadata)
            except ValueError as error:
                assert expected in str(error), str(error)
                results.append({"case": label, "error": str(error), "raw_v2_calls": raw.call_count})
            else:
                raise AssertionError(f"{label} was not rejected")
            raw.assert_not_called()
        assert module.get_sage_attn3_call_counts() == before
    return results


def fp32_reference(q, k, v, indices, chunk_size: int):
    sampled = q[:, indices].transpose(1, 2).float()
    shape = sampled.shape[:-1] + (1,)
    maximum = torch.full(shape, -torch.inf, device=q.device, dtype=torch.float32)
    denominator = torch.zeros_like(maximum)
    numerator = torch.zeros_like(sampled)
    for start in range(0, k.shape[1], chunk_size):
        key = k[:, start : start + chunk_size].transpose(1, 2).float()
        value = v[:, start : start + chunk_size].transpose(1, 2).float()
        logits = torch.matmul(sampled, key.transpose(-2, -1)) * 128**-0.5
        updated = torch.maximum(maximum, logits.amax(dim=-1, keepdim=True))
        correction = torch.exp(maximum - updated)
        probabilities = torch.exp(logits - updated)
        numerator = numerator * correction + torch.matmul(probabilities, value)
        denominator = denominator * correction + probabilities.sum(dim=-1, keepdim=True)
        maximum = updated
    return (numerator / denominator).transpose(1, 2).contiguous()


def accuracy(output, reference, indices) -> dict:
    observed = output[:, indices].float()
    delta = observed - reference
    flat = observed.flatten()
    expected = reference.flatten()
    return {
        "finite": bool(torch.isfinite(output).all().item()),
        "relative_l2": float((delta.norm() / expected.norm()).item()),
        "cosine": float(torch.nn.functional.cosine_similarity(flat, expected, dim=0).item()),
        "max_abs": float(delta.abs().max().item()),
    }


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gpu_stats(path: Path, device: int) -> None:
    utility = shutil.which("xpu-smi")
    if utility is None:
        raise RuntimeError("xpu-smi not found on PATH; install it before benchmarking")
    result = subprocess.run([utility, "stats", "-d", str(device)], capture_output=True, text=True, check=True)
    path.write_text(result.stdout + result.stderr)


def save_results(base: Path, report: dict) -> None:
    base.with_suffix(".json").write_text(json.dumps(report, indent=2))
    rows = report["results"]
    if rows:
        with base.with_suffix(".csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", type=int, nargs="+", default=[2048, 8192, 76800])
    parser.add_argument("--distributions", nargs="+", choices=("x1", "x2"), default=["x1", "x2"])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--query-samples", type=int, default=16)
    parser.add_argument("--reference-chunk", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--smi-device", type=int, default=0, help="xpu-smi ID verified against the affinity mask")
    parser.add_argument("--output", type=Path, default=Path("bench_sage_mxfp8_fallback/result"))
    args = parser.parse_args()
    if any(seq <= 0 or seq * 40 * 128 > 2**31 - 1 for seq in args.sequences):
        parser.error("benchmark sequences must satisfy the production MXFP8 guard (positive, int32 pitch)")
    if min(args.iterations, args.repeats, args.query_samples, args.reference_chunk) <= 0 or args.warmup < 0:
        parser.error("iterations, repeats, query samples and reference chunk must be positive; warmup nonnegative")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gpu_stats(args.output.parent / "stats-before.log", args.smi_device)
    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU is unavailable")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    torch.xpu.manual_seed_all(args.seed)
    import deepklox
    import vllm
    from deepklox import sageattn

    wrappers = {name: load_wrapper(name) for name in BACKENDS if name != "raw_v2"}
    os.environ["SAGE_ATTN_PRECISION"] = _PRECISION["mxfp8"]
    guards = check_guards(wrappers["mxfp8"][0], wrappers["mxfp8"][1][0])
    root = Path(__file__).resolve().parents[2]
    source = root / "vllm_omni/platforms/xpu/attention/sage_attn3.py"
    extension = next(Path(deepklox.__file__).parent.glob("_C*.so"))
    report = {
        "provenance": {
            "command": sys.argv,
            "torch": torch.__version__,
            "vllm": vllm.__version__,
            "device": str(torch.xpu.get_device_properties(0)),
            "affinity": os.environ.get("ZE_AFFINITY_MASK"),
            "pci_device_order": os.environ.get("ZE_ENABLE_PCI_ID_DEVICE_ORDER"),
            "smi_device": args.smi_device,
            "wrapper_sha256": file_hash(source),
            "benchmark_sha256": file_hash(Path(__file__)),
            "extension_sha256": file_hash(extension),
            "extension_path": str(extension),
            "runtime_scope": "actual installed vLLM and Omni attention classes; no stubs; no full model/weights",
            "shape": "B1 H40 D128, canonical packed NHD BF16, noncausal",
            "x1": "BF16 torch.randn Q/K/V",
            "x2": "same Q/K multiplied by 2, then channels [0,17,63,95] multiplied by 4 (net 8); V unchanged",
            "seed": args.seed,
            "raw_v2_kwargs": RAW_KWARGS,
            "reference": "independent streaming FP32 softmax; all K/V, all 40 heads, evenly spaced sampled queries",
            "reference_chunk": args.reference_chunk,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "timing": "synchronized perf_counter per whole forward, no head gather; warmup repeated each round",
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
        },
        "guard_checks": guards,
        "route_probes": [],
        "orders": [],
        "samples": [],
        "results": [],
    }
    # Prove every selected block reaches real V2 before the measured sweep.
    probe = torch.randn((1, 64, 40, 128), device="xpu", dtype=torch.bfloat16)
    module, implementations = wrappers["mxfp8"]
    for block, impl in zip(BLOCKS, implementations):
        before = module.get_sage_attn3_call_counts()
        output = impl.forward(probe, probe, probe)
        torch.xpu.synchronize()
        after = module.get_sage_attn3_call_counts()
        assert after["fallback_mxfp8"] - before["fallback_mxfp8"] == 1
        assert bool(torch.isfinite(output).all().item())
        report["route_probes"].append({"block": block, "before": before, "after": after, "finite": True})
    del probe, output
    order_rng = random.Random(args.seed)
    with torch.inference_mode():
        for seq in args.sequences:
            torch.manual_seed(args.seed + seq)
            q_base, k_base, v = [torch.randn((1, seq, 40, 128), device="xpu", dtype=torch.bfloat16) for _ in range(3)]
            for distribution in args.distributions:
                if distribution == "x1":
                    q, k = q_base, k_base
                else:
                    q, k = q_base * 2, k_base * 2
                    for channel in (0, 17, 63, 95):
                        q[..., channel] *= 4
                        k[..., channel] *= 4
                indices = torch.linspace(0, seq - 1, min(args.query_samples, seq)).round().long().to("xpu")
                reference = fp32_reference(q, k, v, indices, args.reference_chunk)
                torch.xpu.synchronize()
                metrics, counts, timings, repeated = {}, {}, {name: [] for name in BACKENDS}, {}
                outputs = {}
                for name in BACKENDS:
                    if name == "raw_v2":
                        output = sageattn(q, k, v, **RAW_KWARGS)
                    else:
                        module, implementations = wrappers[name]
                        module.reset_sage_attn3_call_counts()
                        output = implementations[0].forward(q, k, v)
                    torch.xpu.synchronize()
                    assert output.shape == q.shape and output.dtype == torch.bfloat16
                    metrics[name] = accuracy(output, reference, indices)
                    assert metrics[name]["finite"], (seq, distribution, name)
                    outputs[name] = output
                assert torch.equal(outputs["mxfp8"], outputs["raw_v2"]), "Wrapper changed the raw V2 output"
                del outputs, output
                for repeat in range(args.repeats):
                    order = list(BACKENDS)
                    order_rng.shuffle(order)
                    report["orders"].append(
                        {"sequence": seq, "distribution": distribution, "repeat": repeat, "order": order}
                    )
                    for name in order:

                        def call(index, query=q, key=k, value=v):
                            if name == "raw_v2":
                                return sageattn(query, key, value, **RAW_KWARGS)
                            return wrappers[name][1][index % len(BLOCKS)].forward(query, key, value)

                        for iteration in range(args.warmup):
                            output = call(iteration)
                            torch.xpu.synchronize()
                            del output
                        samples = []
                        for iteration in range(args.iterations):
                            torch.xpu.synchronize()
                            start = time.perf_counter()
                            output = call(iteration)
                            torch.xpu.synchronize()
                            elapsed = (time.perf_counter() - start) * 1000
                            del output
                            samples.append(elapsed)
                            report["samples"].append(
                                {
                                    "sequence": seq,
                                    "distribution": distribution,
                                    "backend": name,
                                    "repeat": repeat,
                                    "iteration": iteration,
                                    "ms": elapsed,
                                }
                            )
                        timings[name].extend(samples)
                        repeated.setdefault(name, []).append(statistics.median(samples))
                        print(
                            f"S={seq} {distribution} repeat={repeat} {name} median={statistics.median(samples):.4f}ms",
                            flush=True,
                        )
                expected_calls = 1 + args.repeats * (args.warmup + args.iterations)
                for name in BACKENDS:
                    if name != "raw_v2":
                        counts = wrappers[name][0].get_sage_attn3_call_counts()
                        key = f"fallback_{name}"
                        assert counts[key] == expected_calls, (name, counts, expected_calls)
                        assert counts["forced_sdpa"] == expected_calls and counts["sage"] == 0
                        actual_calls = sum(counts[f"fallback_{other}"] for other in ("mxfp8", "flash", "sdpa"))
                        assert actual_calls == expected_calls
                    else:
                        counts = {}
                    row = {
                        "sequence": seq,
                        "distribution": distribution,
                        "backend": name,
                        "median_ms": statistics.median(timings[name]),
                        "min_ms": min(timings[name]),
                        "max_ms": max(timings[name]),
                        "repeat_medians_ms": json.dumps(repeated[name]),
                        "query_samples": len(indices),
                        "query_indices": json.dumps(indices.cpu().tolist()),
                        **metrics[name],
                        "route_counts": json.dumps(counts),
                    }
                    report["results"].append(row)
                    print(json.dumps(row), flush=True)
                save_results(args.output, report)
                del q, k, reference
            del q_base, k_base, v
            torch.xpu.empty_cache()
    gpu_stats(args.output.parent / "stats-after.log", args.smi_device)
    report["complete"] = True
    save_results(args.output, report)
    print(f"Saved {args.output.with_suffix('.json')} and {args.output.with_suffix('.csv')}", flush=True)


if __name__ == "__main__":
    main()
