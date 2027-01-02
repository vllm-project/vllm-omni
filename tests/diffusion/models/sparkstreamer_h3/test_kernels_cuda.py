# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA kernel parity tests for SparkStreamer-H3 RoLA block-sparse attention and packed QAT projections.

Kept in its own module without ``pytest.mark.cpu`` so CPU-only CI jobs do not collect it.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.sparkstreamer_h3 import quantization, rola
from vllm_omni.diffusion.models.sparkstreamer_h3.ops import block_sparse

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _reference_compact_lut(block_map: torch.Tensor, *, maxk: int) -> torch.Tensor:
    b, h, nq, nk = block_map.shape
    out = torch.full((b, h, nq, maxk), -1, dtype=torch.int32)
    cpu_map = block_map.cpu()
    for bi in range(b):
        for hi in range(h):
            for qi in range(nq):
                selected = torch.nonzero(cpu_map[bi, hi, qi], as_tuple=False).flatten().to(torch.int32)
                take = min(int(selected.numel()), maxk)
                if take:
                    out[bi, hi, qi, :take] = selected[:take]
    return out


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.no_grad()
def test_rola_triton_lut_and_sparse_attention_parity_partial_and_empty_blocks():
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(42)
    batch, heads, sq, sk, head_dim = 1, 2, 100, 150, 128
    block_size = 64
    # ceil(100/64)=2 (partial tail query block), ceil(150/64)=3 (partial tail key block)

    q = torch.randn((batch, heads, sq, head_dim), device=device, dtype=torch.bfloat16, generator=gen) * 0.5
    k = torch.randn((batch, heads, sk, head_dim), device=device, dtype=torch.bfloat16, generator=gen) * 0.5
    v = torch.randn((batch, heads, sk, head_dim), device=device, dtype=torch.bfloat16, generator=gen) * 0.5

    # Head 0: row 0 attends to [0, 2] (includes partial key block 2); row 1 is completely empty.
    # Head 1: row 0 is completely empty; row 1 (partial query block) attends to [1, 2].
    block_map = torch.tensor(
        [
            [
                [[True, False, True], [False, False, False]],
                [[False, False, False], [False, True, True]],
            ]
        ],
        device=device,
        dtype=torch.bool,
    )

    lut = block_sparse.block_map_to_compact_lut(block_map, maxk=2)
    torch.testing.assert_close(lut.cpu(), _reference_compact_lut(block_map, maxk=2))

    cfg = rola.SparkARServingRoLaConfig(
        enabled=True,
        topk_ratio=2 / 3,
        block_size=block_size,
        provider="triton",
        force_current_block=False,
        fallback="error",
    )
    out_triton = rola.dispatch_sparse_attention(
        q,
        k,
        v,
        block_map,
        config=cfg,
        prefix_rows=0,
        current_key_start=0,
    )
    out_ref = rola._torch_block_sparse(q, k, v, block_map, block_size=block_size)

    assert torch.isfinite(out_triton).all()
    torch.testing.assert_close(out_triton[:, 0, 64:], torch.zeros_like(out_triton[:, 0, 64:]))
    torch.testing.assert_close(out_triton[:, 1, :64], torch.zeros_like(out_triton[:, 1, :64]))
    torch.testing.assert_close(out_triton.float(), out_ref.float(), atol=2e-2, rtol=2e-2)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.no_grad()
@pytest.mark.parametrize("fmt", ["mxfp8", "nvfp4"])
def test_qat_packed_projection_cuda_parity(fmt: str):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(7 if fmt == "mxfp8" else 11)
    m, k, n = 32, 128, 64
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16, generator=gen) * 0.5
    w = torch.randn((n, k), device=device, dtype=torch.bfloat16, generator=gen) * 0.5

    layer = nn.Module()
    if fmt == "mxfp8":
        w_codes, w_scales = quantization.quantize_mxfp8(w)
        layer.register_parameter("weight_codes", nn.Parameter(w_codes, requires_grad=False))
        layer.register_parameter("weight_scales", nn.Parameter(w_scales, requires_grad=False))
        a_codes, a_scales = quantization.quantize_mxfp8(x)
        x_ref = quantization.decode_mxfp8(a_codes, a_scales)
        w_ref = quantization.decode_mxfp8(w_codes, w_scales)
        method_cls = quantization.QATMXFP8LinearMethod
    else:
        w_codes, w_scales, w_gs = quantization.quantize_nvfp4(w, torch.full((n,), float(w.abs().amax()), device=device))
        w_global = w_gs[:1].contiguous()
        layer.register_parameter("weight_codes", nn.Parameter(w_codes, requires_grad=False))
        layer.register_parameter("weight_scales", nn.Parameter(w_scales, requires_grad=False))
        layer.register_parameter("weight_global_scale", nn.Parameter(w_global, requires_grad=False))
        # Reference dequantization of NVFP4 weight & activation for exact packed-GEMM parity.
        grid = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), device=device, dtype=torch.float32)

        def _dequant_nvfp4(codes: torch.Tensor, scales: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
            lo = (codes & 0xF).long()
            hi = ((codes >> 4) & 0xF).long()
            nib = torch.empty((codes.shape[0], codes.shape[1] * 2), dtype=torch.long, device=device)
            nib[:, 0::2] = lo
            nib[:, 1::2] = hi
            val = torch.where((nib & 0x8) != 0, -grid[nib & 0x7], grid[nib & 0x7])
            rel = scales.view(torch.float8_e4m3fn).float()
            return (val.reshape(codes.shape[0], -1, 16) * (rel * gs.reshape(-1, 1)).unsqueeze(-1)).reshape(
                codes.shape[0], -1
            )

        a_codes, a_scales, a_gs = quantization.quantize_nvfp4(x)
        x_ref = _dequant_nvfp4(a_codes, a_scales, a_gs)
        w_ref = _dequant_nvfp4(w_codes, w_scales, w_global.expand(n))
        method_cls = quantization.QATNVFP4LinearMethod

    expected = F.linear(x_ref, w_ref).to(torch.bfloat16)

    backends = ["emulate"]
    if quantization.native_supported(device):
        backends.append("native")
    for backend in backends:
        method = method_cls(gemm_backend=backend)
        method.process_weights_after_loading(layer)
        out = method.apply(layer, x)
        assert out.shape == (m, n) and out.dtype == torch.bfloat16
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out.float(), expected.float(), atol=5e-2, rtol=5e-2)
