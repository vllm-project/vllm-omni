# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MUSA S5000 hardware tests for Vidu S3 device helpers and Triton kernels."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear, w4a8_linear
from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import dispatch, grouped_w4a8_linear
from vllm_omni.diffusion.models.vidu_s3.kernels.rope import apply_rotary, temporal_rotary, video_rotary
from vllm_omni.diffusion.models.vidu_s3.utils import is_gpu_device, is_gpu_tensor, resolve_gpu_device

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _require_musa() -> torch.device:
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("requires a MUSA device")
    return torch.device("musa", 0)


@hardware_test(res={"musa": "S5000"}, num_cards=1)
def test_musa_device_construction_and_helpers() -> None:
    dev = _require_musa()
    bare = torch.device("musa")
    assert is_gpu_device(bare)
    assert is_gpu_device(dev)
    assert resolve_gpu_device(dev) == dev
    assert resolve_gpu_device("musa:0") == dev
    assert resolve_gpu_device(0) == dev
    tensor = torch.zeros((2, 2), device=dev)
    assert is_gpu_tensor(tensor)


@hardware_test(res={"musa": "S5000"}, num_cards=1)
@pytest.mark.parametrize("mode", ["exp2", "pow", "exp"])
def test_musa_rope_kernels(mode: str) -> None:
    dev = _require_musa()
    v_rope = video_rotary([(2, 4, 4)], 0, 64, dev, mode=mode)
    assert v_rope.cos.device == dev and v_rope.cos.shape == (32, 32)
    assert torch.isfinite(v_rope.cos).all() and torch.isfinite(v_rope.sin).all()

    x = torch.randn((32, 8, 64), device=dev, dtype=torch.bfloat16)
    rotated = apply_rotary(x, v_rope, fused=True)
    assert rotated.device == dev and rotated.shape == x.shape and torch.isfinite(rotated).all()

    t_rope = temporal_rotary(0, 32, 16, dev, mode=mode, interpolation=1.5)
    rotated_lp = apply_rotary(x[:, :, :16], t_rope, low_precision=True)
    assert rotated_lp.device == dev and rotated_lp.shape == (32, 8, 16) and torch.isfinite(rotated_lp).all()


@hardware_test(res={"musa": "S5000"}, num_cards=1)
def test_musa_quantized_linear_and_moe_kernels() -> None:
    dev = _require_musa()
    torch.manual_seed(0)

    m, k, n, g = 37, 256, 128, 64
    x = torch.randn((2, m, k), device=dev, dtype=torch.bfloat16)
    w = torch.randint(-64, 64, (n, k), device=dev, dtype=torch.int8)
    s = torch.rand((n, k // g), device=dev, dtype=torch.float32) * 0.02 + 1e-4
    out = int8_linear(x, w, s)
    ref = (x.float() @ (w.float() * s.repeat_interleave(g, dim=1)).T).to(torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert out.device == dev and out.shape == (2, m, n) and cos > 0.995

    flat_x = x[0]
    weight = torch.randint(0, 256, (n, k // 2), device=dev, dtype=torch.uint8)
    group_scale = torch.randint(1, 8, (n, k // 16), device=dev, dtype=torch.uint8)
    channel_scale = torch.rand((n,), device=dev, dtype=torch.float32) * 0.01 + 1e-4
    inv_smooth = torch.ones((k,), device=dev, dtype=torch.float32)
    w4_out = w4a8_linear(flat_x, weight, group_scale, channel_scale, inv_smooth)
    assert w4_out.device == dev and w4_out.shape == (m, n) and torch.isfinite(w4_out).all()

    experts, top_k = 4, 2
    indices = torch.randint(0, experts, (m, top_k), device=dev, dtype=torch.int32)
    routing = dispatch(indices, experts)
    g_weight = torch.randint(0, 256, (experts, n, k // 2), device=dev, dtype=torch.uint8)
    g_gscale = torch.randint(1, 8, (experts, n, k // 16), device=dev, dtype=torch.uint8)
    g_cscale = torch.rand((experts, n), device=dev, dtype=torch.float32) * 0.01 + 1e-4
    g_smooth = torch.ones((experts, k), device=dev, dtype=torch.float32)
    moe_out = grouped_w4a8_linear(flat_x, g_weight, g_gscale, g_cscale, g_smooth, routing, gather=True)
    assert moe_out.device == dev and moe_out.shape == (m * top_k, n) and torch.isfinite(moe_out).all()
