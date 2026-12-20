# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare the available Ascend attention kernels at steady Avatar token counts."""

import json

import torch
import torch_npu

from probe_single_card_gemm import time_kernel


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    torch.manual_seed(37)
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = False
    heads, dim = 32, 128
    for size, lr in (("576x1024", 18 * 32), ("768x1376", 24 * 43)):
        for stage, q_tokens, kv_tokens in (
            # Backbone uses 19 retained and 3 current LR planes; omit extra
            # reference/audio/caption keys for this conservative work estimate.
            ("backbone_video_only", 3 * lr, 22 * lr),
            ("refiner_video_audio", 16 * lr + 27, 16 * lr + 27),
        ):
            tensors = tuple(torch.randn((1, heads, n, dim), dtype=torch.bfloat16).npu()
                            for n in (q_tokens, kv_tokens, kv_tokens))
            bsnd = tuple(x.transpose(1, 2).contiguous() for x in tensors)

            def infer(inputs, layout, num_heads=heads):
                return torch_npu.npu_fused_infer_attention_score(
                    *inputs, num_heads=num_heads, num_key_value_heads=num_heads, input_layout=layout,
                    scale=dim ** -0.5, pre_tokens=65535, next_tokens=65535,
                )[0]

            def fusion():
                return torch_npu.npu_fusion_attention(
                    *tensors, heads, "BNSD", scale=dim ** -0.5,
                    pre_tockens=2147483647, next_tockens=2147483647,
                )[0]

            control = lambda: infer(tensors, "BNSD")
            base = control()
            result = {"size": size, "stage": stage, "q": q_tokens, "kv": kv_tokens,
                      "bnsd_ms": time_kernel(control, count=6)}
            candidates = {"bsnd": lambda: infer(bsnd, "BSND").transpose(1, 2), "fusion": fusion}
            for batch in (2, 4, 8, 16, 32):
                folded = tuple(x.reshape(batch, heads // batch, x.size(2), dim) for x in tensors)
                candidates[f"bnsd_batch{batch}"] = (
                    lambda folded=folded, batch=batch: infer(folded, "BNSD", heads // batch).view_as(base)
                )
            for name, run in candidates.items():
                try:
                    out = run()
                    result[name] = {"different": (base != out).sum().item(), "elements": base.numel(),
                                    "ms": time_kernel(run, count=6)}
                except RuntimeError as exc:
                    result[name] = {"error": str(exc)[:900]}
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
