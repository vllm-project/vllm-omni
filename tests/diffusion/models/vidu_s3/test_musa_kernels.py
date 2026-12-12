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
from vllm_omni.diffusion.models.vidu_s3.kernels.shuffle_weighted_sum import shuffle_weighted_sum
from vllm_omni.diffusion.models.vidu_s3.utils import is_gpu_device, is_gpu_tensor, resolve_gpu_device

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _require_musa() -> torch.device:
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("requires a MUSA device")
    return torch.device("musa", 0)


def _ref_int8_linear(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    k = x.shape[-1]
    n, groups = weight_scale.shape
    group_size = k // groups
    flat = x.reshape(-1, groups, group_size).float()
    act_scale = flat.abs().amax(dim=-1).clamp_min(1.0e-6) / 127.0
    q_x = torch.round(flat / act_scale.unsqueeze(-1)).clamp(-127.0, 127.0)
    w_groups = weight.float().reshape(n, groups, group_size)
    dots = torch.einsum("mgd,ngd->mng", q_x, w_groups)
    out = (dots * (act_scale[:, None, :] * weight_scale[None, :, :])).sum(dim=-1)
    return out.to(x.dtype).reshape(*x.shape[:-1], n)


def _ref_w4a8_unpack(weight: torch.Tensor, group_scale: torch.Tensor) -> torch.Tensor:
    padded_k = weight.shape[1] * 2
    cols = torch.arange(padded_k, device=weight.device)
    byte_offset = (cols // 128) * 64 + (cols % 64)
    shift = ((cols % 128) // 64) * 4
    packed = weight[:, byte_offset].to(torch.int32)
    nibble = (packed >> shift[None, :]) & 15
    gscale = group_scale[:, cols // 16].to(torch.int32)
    magnitude = (nibble & 7) * gscale
    return torch.where((nibble & 8) != 0, -magnitude, magnitude).to(torch.int8)


def _ref_w4a8_quantize(x_2d: torch.Tensor, inv_smooth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x_2d.shape
    padded_k = inv_smooth.shape[0]
    padded = torch.zeros((m, padded_k), device=x_2d.device, dtype=torch.float32)
    padded[:, :k] = x_2d.float() * inv_smooth[:k]
    row_scale = padded.abs().amax(dim=1).clamp_min(1.0e-8) / 127.0
    q_x = torch.round(padded / row_scale[:, None]).clamp(-127.0, 127.0)
    return q_x, row_scale


def _ref_w4a8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_scale: torch.Tensor,
    channel_scale: torch.Tensor,
    inv_smooth: torch.Tensor,
) -> torch.Tensor:
    flat = x.reshape(-1, x.shape[-1])
    q_x, row_scale = _ref_w4a8_quantize(flat, inv_smooth)
    w_int = _ref_w4a8_unpack(weight, group_scale).float()
    out = (q_x @ w_int.T) * row_scale[:, None] * channel_scale[None, :]
    return out.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])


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
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_musa_int8_linear_reference_parity(dtype: torch.dtype, group_size: int) -> None:
    dev = _require_musa()
    torch.manual_seed(0)

    m, k, n = 37, 256, 128
    x = torch.randn((2, m, k), device=dev, dtype=dtype)
    w = torch.randint(-64, 64, (n, k), device=dev, dtype=torch.int8)
    s = torch.rand((n, k // group_size), device=dev, dtype=torch.float32) * 0.02 + 1e-3
    out = int8_linear(x, w, s)
    ref = _ref_int8_linear(x, w, s)

    assert out.device == dev and out.shape == (2, m, n)
    assert ref.float().abs().mean().item() > 0.05
    tol = (1e-4, 1e-4) if dtype == torch.float32 else (1.6e-2, 1e-2)
    torch.testing.assert_close(out, ref, rtol=tol[0], atol=tol[1])


@hardware_test(res={"musa": "S5000"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_musa_dense_w4a8_linear_reference_parity(dtype: torch.dtype) -> None:
    dev = _require_musa()
    torch.manual_seed(1)

    m, k, padded_k, n = 37, 192, 256, 128
    x = torch.randn((2, m, k), device=dev, dtype=dtype)
    weight = torch.randint(0, 256, (n, padded_k // 2), device=dev, dtype=torch.uint8)
    group_scale = torch.randint(1, 16, (n, padded_k // 16), device=dev, dtype=torch.uint8)
    channel_scale = torch.rand((n,), device=dev, dtype=torch.float32) * 0.02 + 1e-3
    inv_smooth = torch.rand((padded_k,), device=dev, dtype=torch.float32) * 1.5 + 0.5

    out = w4a8_linear(x, weight, group_scale, channel_scale, inv_smooth)
    ref = _ref_w4a8_linear(x, weight, group_scale, channel_scale, inv_smooth)

    assert out.device == dev and out.shape == (2, m, n)
    assert ref.float().abs().mean().item() > 0.05
    tol = (1e-4, 1e-4) if dtype == torch.float32 else (1.6e-2, 1e-2)
    torch.testing.assert_close(out, ref, rtol=tol[0], atol=tol[1])


@hardware_test(res={"musa": "S5000"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("gather", [True, False])
def test_musa_grouped_w4a8_linear_reference_parity(dtype: torch.dtype, gather: bool) -> None:
    dev = _require_musa()
    torch.manual_seed(2)

    tokens, top_k, experts = 35, 2, 4
    k, padded_k, n = 192, 256, 128
    indices = torch.randint(0, experts, (tokens, top_k), device=dev, dtype=torch.int32)
    indices[0, 1] = -1
    indices[5, 0] = experts
    routing = dispatch(indices, experts)

    rows = tokens * top_k
    x = torch.randn((tokens if gather else rows, k), device=dev, dtype=dtype)
    g_weight = torch.randint(0, 256, (experts, n, padded_k // 2), device=dev, dtype=torch.uint8)
    g_gscale = torch.randint(1, 16, (experts, n, padded_k // 16), device=dev, dtype=torch.uint8)
    g_cscale = torch.rand((experts, n), device=dev, dtype=torch.float32) * 0.02 + 1e-3
    g_smooth = torch.rand((experts, padded_k), device=dev, dtype=torch.float32) * 1.5 + 0.5

    moe_out = grouped_w4a8_linear(x, g_weight, g_gscale, g_cscale, g_smooth, routing, gather=gather)

    expected_rows = []
    for row in range(rows):
        src = int(routing.token_indices[row].item()) if gather else row
        exp = int(routing.expert_indices[row].item())
        expected_rows.append(
            _ref_w4a8_linear(x[src : src + 1], g_weight[exp], g_gscale[exp], g_cscale[exp], g_smooth[exp])[0]
        )
    ref_rows = torch.stack(expected_rows, dim=0)

    assert moe_out.device == dev and moe_out.shape == (rows, n)
    assert ref_rows.float().abs().mean().item() > 0.05
    tol = (1e-4, 1e-4) if dtype == torch.float32 else (1.6e-2, 1e-2)
    torch.testing.assert_close(moe_out, ref_rows, rtol=tol[0], atol=tol[1])

    if gather:
        gate_weights = torch.rand((tokens, top_k), device=dev, dtype=torch.float32) + 0.1
        reduced = torch.empty((tokens, n), device=dev, dtype=dtype)
        shuffle_weighted_sum(moe_out, reduced, routing.reverse_indices, gate_weights)

        token_ref = torch.zeros((tokens, n), device=dev, dtype=torch.float32)
        for tok in range(tokens):
            for slot in range(top_k):
                raw_exp = int(indices[tok, slot].item())
                if 0 <= raw_exp < experts:
                    expert_out = _ref_w4a8_linear(
                        x[tok : tok + 1], g_weight[raw_exp], g_gscale[raw_exp], g_cscale[raw_exp], g_smooth[raw_exp]
                    )[0].float()
                    token_ref[tok] += gate_weights[tok, slot] * expert_out
        assert token_ref.abs().mean().item() > 0.05
        torch.testing.assert_close(reduced, token_ref.to(dtype), rtol=tol[0], atol=tol[1])


@hardware_test(res={"musa": "S5000"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_musa_pro_projection_shapes_reference_parity(dtype: torch.dtype) -> None:
    dev = _require_musa()
    torch.manual_seed(3)
    tol = (1e-4, 1e-4) if dtype == torch.float32 else (1.6e-2, 1e-2)

    m, k_dense, padded_k_dense, n_dense = 19, 16320, 16384, 4096
    x_dense = torch.randn((m, k_dense), device=dev, dtype=dtype)
    w_dense = torch.randint(0, 256, (n_dense, padded_k_dense // 2), device=dev, dtype=torch.uint8)
    gs_dense = torch.randint(1, 16, (n_dense, padded_k_dense // 16), device=dev, dtype=torch.uint8)
    cs_dense = torch.rand((n_dense,), device=dev, dtype=torch.float32) * 0.02 + 1e-3
    inv_dense = torch.rand((padded_k_dense,), device=dev, dtype=torch.float32) * 1.5 + 0.5
    out_dense = w4a8_linear(x_dense, w_dense, gs_dense, cs_dense, inv_dense)
    ref_dense = _ref_w4a8_linear(x_dense, w_dense, gs_dense, cs_dense, inv_dense)
    assert ref_dense.float().abs().mean().item() > 1.0
    torch.testing.assert_close(out_dense, ref_dense, rtol=tol[0], atol=tol[1])

    tokens, top_k, experts = 19, 8, 256
    k_moe, n_moe = 4096, 512
    indices = torch.randint(0, experts, (tokens, top_k), device=dev, dtype=torch.int32)
    routing = dispatch(indices, experts)
    x_moe = torch.randn((tokens, k_moe), device=dev, dtype=dtype)
    gw = torch.randint(0, 256, (experts, n_moe, k_moe // 2), device=dev, dtype=torch.uint8)
    ggs = torch.randint(1, 16, (experts, n_moe, k_moe // 16), device=dev, dtype=torch.uint8)
    gcs = torch.rand((experts, n_moe), device=dev, dtype=torch.float32) * 0.02 + 1e-3
    ginv = torch.rand((experts, k_moe), device=dev, dtype=torch.float32) * 1.5 + 0.5
    out_moe = grouped_w4a8_linear(x_moe, gw, ggs, gcs, ginv, routing, gather=True)
    ref_moe = torch.empty_like(out_moe)
    for exp in range(experts):
        lo = int(routing.row_offsets[exp].item())
        hi = int(routing.row_offsets[exp + 1].item())
        if hi > lo:
            src = routing.token_indices[lo:hi].long()
            ref_moe[lo:hi] = _ref_w4a8_linear(x_moe[src], gw[exp], ggs[exp], gcs[exp], ginv[exp])
    assert ref_moe.float().abs().mean().item() > 1.0
    torch.testing.assert_close(out_moe, ref_moe, rtol=tol[0], atol=tol[1])

    k_fc2, n_fc2, experts_fc2 = 1920, 4096, 8
    indices_fc2 = torch.randint(0, experts_fc2, (tokens, top_k), device=dev, dtype=torch.int32)
    routing_fc2 = dispatch(indices_fc2, experts_fc2)
    x_fc2 = torch.randn((tokens * top_k, k_fc2), device=dev, dtype=dtype)
    gw2 = torch.randint(0, 256, (experts_fc2, n_fc2, k_fc2 // 2), device=dev, dtype=torch.uint8)
    ggs2 = torch.randint(1, 16, (experts_fc2, n_fc2, k_fc2 // 16), device=dev, dtype=torch.uint8)
    gcs2 = torch.rand((experts_fc2, n_fc2), device=dev, dtype=torch.float32) * 0.02 + 1e-3
    ginv2 = torch.rand((experts_fc2, k_fc2), device=dev, dtype=torch.float32) * 1.5 + 0.5
    out_fc2 = grouped_w4a8_linear(x_fc2, gw2, ggs2, gcs2, ginv2, routing_fc2, gather=False)
    ref_fc2 = torch.empty_like(out_fc2)
    for exp in range(experts_fc2):
        lo = int(routing_fc2.row_offsets[exp].item())
        hi = int(routing_fc2.row_offsets[exp + 1].item())
        if hi > lo:
            ref_fc2[lo:hi] = _ref_w4a8_linear(x_fc2[lo:hi], gw2[exp], ggs2[exp], gcs2[exp], ginv2[exp])
    assert ref_fc2.float().abs().mean().item() > 1.0
    torch.testing.assert_close(out_fc2, ref_fc2, rtol=tol[0], atol=tol[1])
