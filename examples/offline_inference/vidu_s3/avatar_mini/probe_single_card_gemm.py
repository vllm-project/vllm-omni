# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Screen Ascend GEMM layouts using Vidu's real checkpoint weights."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu
from safetensors import safe_open


def read_weight(directory, projection):
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"vidu_blocks.0.{projection}."
    values = []
    for field in ("weight", "weight_scale"):
        key = prefix + field
        with safe_open(directory / index[key], framework="pt") as tensors:
            values.append(tensors.get_tensor(key))
    return values


def time_kernel(run, warmup=3, count=12, repeat=3):
    for _ in range(warmup):
        run()
    values = []
    for _ in range(repeat):
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(count):
            run()
        torch.npu.synchronize()
        values.append(1e3 * (time.perf_counter() - start) / count)
    return round(statistics.median(values), 4)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("component", choices=("backbone", "refiner"))
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    args = parser.parse_args()
    part = {"backbone": "avatar-mini/backbone", "refiner": "refiner/avatar"}[args.component]
    directory = args.root / part / "quantized"
    torch.set_num_threads(8)
    torch.manual_seed(37)
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = False
    for projection in ("self_attention.x_proj", "self_attention.x_qkv", "x_mlp.linear_fc1", "x_mlp.linear_fc2"):
        weight, scale = read_weight(directory, projection)
        n, k = weight.shape
        group = k // scale.shape[1]
        assert weight.dtype == torch.int8 and scale.dtype == torch.float32
        scale = scale.bfloat16()
        weight = weight.npu()
        scale = scale.npu()
        w_kn, s_gn = weight.T.contiguous(), scale.T.contiguous()
        dense = (weight.unflatten(-1, (-1, group)).bfloat16() * scale.unsqueeze(-1)).flatten(-2)
        torch.npu.config.allow_internal_format = True
        variants = {}
        for name, tensor in (("w8_nz_kn", w_kn), ("bf16_nz_kn", dense.T.contiguous())):
            try:
                packed = torch_npu.npu_format_cast(tensor, 29)
                torch.npu.synchronize()
                variants[name] = packed
            except RuntimeError as exc:
                print(json.dumps({"variant": name, "cast_error": str(exc)[:1000]}), flush=True)
        torch.npu.config.allow_internal_format = False

        def native(x, w, s):
            return torch_npu.npu_weight_quant_batchmatmul(x, w, s, antiquant_group_size=group)

        for m in args.rows:
            x = torch.randn((m, k), dtype=torch.bfloat16).npu()
            ref = native(x, weight.T, scale.T)
            base_ms = time_kernel(lambda: native(x, weight.T, scale.T))
            result = {"component": args.component, "projection": projection, "m": m, "k": k, "n": n,
                      "group": group, "w8_nd_nk_ms": base_ms}
            candidates = {"w8_nd_kn": lambda: native(x, w_kn, s_gn),
                          "bf16_nd": lambda: torch.nn.functional.linear(x, dense)}
            if "w8_nz_kn" in variants:
                candidates["w8_nz_kn"] = lambda: native(x, variants["w8_nz_kn"], s_gn)
            if "bf16_nz_kn" in variants:
                candidates["bf16_nz_kn"] = lambda: x @ variants["bf16_nz_kn"]
            for name, run in candidates.items():
                try:
                    out = run()
                    different = (ref != out).sum().item()
                    result[name] = {"ms": time_kernel(run), "different": different, "numel": ref.numel()}
                except RuntimeError as exc:
                    result[name] = {"error": str(exc)[:900]}
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
