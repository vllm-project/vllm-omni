# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare the current packed NPU provider with the opt-in joint Q/K kernel."""

import argparse
import json
import os

import torch
import torch_npu

from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qkv_split_norm_rope
from vllm_omni.platforms.npu.layers.qk_norm_rope import try_joint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 16464, 16528])
    parser.add_argument("--heads", type=int, default=28)
    parser.add_argument("--kv-heads", type=int, default=28)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    assert args.repeats > 0
    torch_npu.npu.set_device(0)
    for tokens in args.tokens:
        generator = torch.Generator().manual_seed(tokens)
        heads = [args.heads, args.kv_heads, args.kv_heads]
        packed = torch.randn(tokens, sum(heads) * 128, generator=generator).to("npu", dtype=torch.bfloat16)
        qw, kw = [torch.randn(128, generator=generator).to("npu", dtype=torch.bfloat16) for _ in range(2)]
        angles = torch.randn(tokens, 48, generator=generator)
        table = torch.cat((angles.cos(), angles.sin()), -1).to("npu", dtype=torch.bfloat16)
        q, k, _ = packed.unflatten(-1, (-1, 128)).split(heads, 1)
        assert try_joint(q, k, qw, kw, table, 1e-5) is not None

        def forward():
            return fused_qkv_split_norm_rope(
                packed, qw, kw, table, 1e-5, num_heads=args.heads, num_kv_heads=args.kv_heads, head_dim=128
            )

        outputs = []
        for enabled in (False, True):
            os.environ["VLLM_OMNI_NPU_JOINT_QK_ROPE"] = str(int(enabled))
            outputs.append(forward())
        for actual, expected in zip(outputs[1][:2], outputs[0][:2]):
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
        del outputs
        records = []
        for enabled in (False, True, True, False):
            os.environ["VLLM_OMNI_NPU_JOINT_QK_ROPE"] = str(int(enabled))
            for _ in range(3):
                output = forward()
            torch_npu.npu.synchronize()
            start, end = [torch_npu.npu.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(args.repeats):
                output = forward()
            end.record()
            end.synchronize()
            records.append(dict(joint=enabled, event_ms_per_call=start.elapsed_time(end) / args.repeats))
            del output
        print(json.dumps(dict(tokens=tokens, heads=heads, repeats=args.repeats, records=records)), flush=True)


if __name__ == "__main__":
    main()
