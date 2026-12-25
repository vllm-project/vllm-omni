# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare BF16 and symmetric W8A8 projections against independent references."""

import argparse
from pathlib import Path

import torch
import torch_npu

from .linear import LinearPlan
from .weight import pack_zn


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device("npu", torch.npu.current_device())
    bf = LinearPlan(args.library, device)
    quant = LinearPlan(args.library, device, precision="w8a8")
    print(torch.npu.get_device_name(device.index), bf.cores, args.library.resolve(), flush=True)
    # Cover a partial M tile, several N panels and more than 12 row groups.
    for m, k, n in [(5, 256, 256), (131, 512, 768), (395, 768, 2304), (5101, 256, 512), (513, 4096, 4096)]:
        x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
        w = torch.randn(n, k, dtype=torch.bfloat16, device=device)
        expected = torch.nn.functional.linear(x, w).float()
        actual = bf(x, pack_zn(w)).float()
        relative_l2 = ((actual - expected).norm() / expected.norm()).item()
        if not relative_l2 < 0.01:
            raise AssertionError(f"BF16 projection failed for {m=}, {k=}, {n=}, {relative_l2=}")

        x8, xs = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
        w8, ws = torch_npu.npu_dynamic_quant(w, dst_type=torch.int8)
        packed = pack_zn(w8)
        fixed = quant(x8, packed, input_scale=xs, weight_scale=ws)
        dynamic = quant(x, packed, weight_scale=ws)
        # FP64 represents the integer dot products exactly for these lengths.
        dot = x8.cpu().double() @ w8.cpu().double().T
        reference = (dot.float() * xs.cpu()[:, None] * ws.cpu()[None, :]).bfloat16()
        torch.testing.assert_close(fixed.cpu(), reference, rtol=0, atol=0)
        torch.testing.assert_close(dynamic, fixed, rtol=0, atol=0)
        print(f"{m=} {k=} {n=} BF16 relative_l2={relative_l2:.6g} W8A8 exact", flush=True)


if __name__ == "__main__":
    main()
