# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare the current packed NPU provider with the opt-in joint Q/K kernel."""

import argparse
import json
import os
from unittest.mock import patch

import torch
import torch_npu

from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qkv_split_norm_rope
from vllm_omni.platforms.npu.layers import qk_norm_rope


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[128, 512, 1024, 2048, 4096, 16464, 16528])
    parser.add_argument("--heads", type=int, default=28)
    parser.add_argument("--kv-heads", type=int, default=28)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--order", choices=["ABBA", "BAAB"], default="ABBA")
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
        _, _, v = packed.unflatten(-1, (-1, 128)).split(heads, 1)
        observed: list[bool] = []
        original_try_joint = qk_norm_rope.try_joint

        def observe_joint(*args, **kwargs):
            result = original_try_joint(*args, **kwargs)
            observed.append(result is not None)
            return result

        def forward():
            return fused_qkv_split_norm_rope(
                packed, qw, kw, table, 1e-5, num_heads=args.heads, num_kv_heads=args.kv_heads, head_dim=128
            )

        outputs = []
        with patch.object(qk_norm_rope, "try_joint", side_effect=observe_joint):
            os.environ["VLLM_OMNI_NPU_JOINT_QK_ROPE"] = "0"
            outputs.append(forward())
            assert not observed
            os.environ["VLLM_OMNI_NPU_JOINT_QK_ROPE"] = "1"
            outputs.append(forward())
        within_limit = qk_norm_rope._within_workload_limit(tokens, max(args.heads, args.kv_heads))
        assert len(observed) == int(within_limit)
        joint_selected = bool(observed and observed[0])
        max_abs = []
        for actual, expected in zip(outputs[1][:2], outputs[0][:2]):
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
            max_abs.append((actual.float() - expected.float()).abs().max().item())
        if joint_selected:
            assert outputs[1][2].data_ptr() == v.data_ptr()
        del outputs
        records = []
        order = (False, True, True, False) if args.order == "ABBA" else (True, False, False, True)
        for enabled in order:
            os.environ["VLLM_OMNI_NPU_JOINT_QK_ROPE"] = str(int(enabled))
            for _ in range(3):
                output = forward()
            torch_npu.npu.synchronize()
            del output
            torch_npu.npu.reset_peak_memory_stats()
            start_memory = torch_npu.npu.memory_allocated()
            start, end = [torch_npu.npu.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(args.repeats):
                output = forward()
            end.record()
            end.synchronize()
            records.append(
                dict(
                    joint=enabled,
                    provider="joint" if enabled and joint_selected else "default",
                    event_ms_per_call=start.elapsed_time(end) / args.repeats,
                    peak_additional_allocated_bytes=torch_npu.npu.max_memory_allocated() - start_memory,
                )
            )
            del output
        print(
            json.dumps(
                dict(
                    tokens=tokens,
                    heads=heads,
                    joint_selected=joint_selected,
                    max_abs=max_abs,
                    order=args.order,
                    repeats=args.repeats,
                    records=records,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
