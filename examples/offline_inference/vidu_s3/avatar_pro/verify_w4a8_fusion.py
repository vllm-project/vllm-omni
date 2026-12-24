#!/usr/bin/env python3
"""Compare Ascend Pro activation packing and scaling with their Torch references."""

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from vllm_omni.platforms.npu.models.vidu_s3 import (
    _quantize_int8,
    dispatch_topk_routes,
    fast_runtime_settings,
    shuffle_weighted_sum,
)
from vllm_omni.platforms.npu.models.vidu_s3_w4a8 import pack_rows, scale_combine, scale_rows


@torch.inference_mode()
def main() -> None:
    torch.manual_seed(42)
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    for width, rows, experts, gather, outputs in (
        (4096, 24768, 256, True, 512),
        (512, 24768, 256, False, 4096),
        (4096, 3096, None, False, 3072),
        (1536, 1032, None, False, 4096),
        (257, 47, None, False, 128),
    ):
        padded = ((width + 127) // 128) * 128
        x = torch.randn(rows // 8 if gather else rows, width, dtype=torch.bfloat16, device=device)
        x[0].zero_()
        if x.shape[0] > 2:
            x[1, :3] = torch.tensor([127, 0.5, -1.5], dtype=x.dtype, device=device)
        smooth = torch.rand((experts or 1, padded), dtype=torch.float32, device=device) + 0.1
        if experts is None:
            smooth[0, :3] = 1
        ids = torch.randint(experts, (rows,), device=device, dtype=torch.int32).sort().values if experts else None
        tokens = torch.randint(x.shape[0], (rows,), device=device, dtype=torch.int32) if gather else None
        with fast_runtime_settings():
            selected = x if tokens is None else x.index_select(0, tokens.long())
            applied_smooth = smooth if ids is None else smooth.index_select(0, ids.long())
            values = selected.float() * applied_smooth[..., :width]
            s0 = values.abs().amax(dim=-1, keepdim=True).clamp_min_(1.0e-8) * (1.0 / 127.0)
            q0 = F.pad(_quantize_int8(values, s0), (0, padded - width))
            q1, s1 = pack_rows(x, smooth, expert=ids, token=tokens)
            print(f"{width=} {rows=} {gather=} scale equal={torch.equal(s0, s1)} "
                  f"int8 unequal={q0.ne(q1).sum().item()}", flush=True)
            assert torch.equal(s0, s1)
            if not torch.equal(q0, q1):
                for row, col in q0.ne(q1).nonzero()[:8].tolist():
                    print(row, col, values[row, col].item(), s0[row].item(), q0[row, col].item(), q1[row, col].item())
                raise AssertionError("quantized activation differs")
            channels = torch.rand((experts or 1, outputs), dtype=torch.float32, device=device)
            dots = torch.randint(-2**23, 2**23, (rows, outputs), dtype=torch.int32, device=device)
            reference = (dots.float() * s0 * (channels if ids is None else channels.index_select(0, ids.long())))
            actual = scale_rows(dots, s1, channels, x.dtype, expert=ids)
            assert torch.equal(reference.to(x.dtype), actual)
            print("output scaling equal", flush=True)
            if experts is not None:
                tokens, topk = rows // 8, 8
                if gather:
                    routes = torch.rand(tokens, experts, device=device).topk(topk).indices
                    layout = dispatch_topk_routes(routes, experts)
                    reverse = layout.reverse_indices
                    assert torch.equal(layout.expert_indices[reverse.long()], routes.int())
                    assert torch.equal(layout.token_indices[reverse.long()][:, 0], torch.arange(tokens, device=device))
                else:
                    reverse = torch.randperm(rows, device=device, dtype=torch.int32).view(tokens, topk)
                    reverse[0, 0] = -1
                weights = torch.rand((tokens, topk), device=device, dtype=torch.float32)
                expected = torch.empty((tokens, outputs), dtype=x.dtype, device=device)
                shuffle_weighted_sum(actual, expected, reverse, weights)
                combined = scale_combine(dots, s1, channels, ids, reverse, weights)
                assert torch.equal(combined, expected)
                print("native routing / fused output combine exact", flush=True)


if __name__ == "__main__":
    main()
