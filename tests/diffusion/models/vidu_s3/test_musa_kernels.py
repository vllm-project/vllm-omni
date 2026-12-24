# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MUSA S5000 hardware tests for Vidu S3 device helpers and Triton kernels."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.vidu_s3.dense_refiner import refiner_affine
from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear, swiglu_int8_linear, w4a8_linear
from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import dispatch, grouped_w4a8_linear
from vllm_omni.diffusion.models.vidu_s3.kernels.rope import apply_rotary, temporal_rotary, video_rotary
from vllm_omni.diffusion.models.vidu_s3.kernels.shuffle_weighted_sum import shuffle_weighted_sum
from vllm_omni.diffusion.models.vidu_s3.layers import RMSNorm
from vllm_omni.diffusion.models.vidu_s3.moe_backbone import RMSNorm as MoERMSNorm
from vllm_omni.diffusion.models.vidu_s3.utils import (
    is_gpu_device,
    is_gpu_tensor,
    resolve_gpu_device,
    watermark_frames,
)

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


@hardware_test(res={"musa": "S5000"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("m", "n", "group_size"), [(512, 512, 64), (1728, 4096, 64), (4096, 512, 64), (512, 4096, 128), (512, 4097, 64)]
)
def test_musa_large_tile_int8_and_swiglu_linear_parity(dtype: torch.dtype, m: int, n: int, group_size: int) -> None:
    dev = _require_musa()
    torch.manual_seed(4)
    tol = (1e-4, 1e-4) if dtype == torch.float32 else (1.6e-2, 1e-2)

    k = 512
    x = torch.randn((m, k), device=dev, dtype=dtype)
    w = torch.randint(-64, 64, (n, k), device=dev, dtype=torch.int8)
    s = torch.rand((n, k // group_size), device=dev, dtype=torch.float32) * 0.02 + 1e-3
    out = int8_linear(x, w, s)
    ref = _ref_int8_linear(x, w, s)
    torch.testing.assert_close(out, ref, rtol=tol[0], atol=tol[1])

    gate_up = torch.randn((m, 2 * k), device=dev, dtype=dtype)
    gate, up = gate_up.chunk(2, dim=-1)
    hidden = (torch.nn.functional.silu(gate.float()) * up.float()).to(dtype)
    out_sw = swiglu_int8_linear(gate_up, w, s)
    ref_sw = _ref_int8_linear(hidden, w, s)
    torch.testing.assert_close(out_sw, ref_sw, rtol=tol[0], atol=tol[1])


@hardware_test(res={"musa": "S5000"}, num_cards=1)
@pytest.mark.parametrize(("m", "n", "group_size"), [(16, 128, 64), (512, 512, 64), (512, 4096, 128)])
def test_musa_int8_full_tiles_match_masked_loads(m: int, n: int, group_size: int) -> None:
    dev = _require_musa()
    torch.manual_seed(42)
    k = 512
    x = torch.randn((m + 1, k), device=dev, dtype=torch.bfloat16)
    weight = torch.randint(-127, 128, (n, k), device=dev, dtype=torch.int8)
    scales = torch.rand((n, k // group_size), device=dev, dtype=torch.float32) * 0.02 + 1e-3

    # One extra row forces masked loads with the same tile and the same first m inputs.
    full = int8_linear(x[:m], weight, scales)
    masked = int8_linear(x, weight, scales)
    torch.testing.assert_close(full, masked[:m], rtol=0, atol=0)


@hardware_test(res={"musa": "S5000"}, num_cards=1)
def test_musa_fused_norm_rotary_and_refiner_affine_parity() -> None:
    dev = _require_musa()
    torch.manual_seed(5)

    q_raw = torch.randn((256, 1, 8 * 3 * 128), device=dev, dtype=torch.bfloat16)
    q = q_raw.unflatten(-1, (8, 3, 128)).permute(1, 2, 0, 3, 4).unbind(-2)[0]
    norm = RMSNorm(128, dtype=torch.bfloat16).to(dev)
    rope = video_rotary(((4, 8, 8),), 0, 128, dev, mode="exp")

    out_refiner = apply_rotary(
        q,
        rope,
        norm_weight=norm.weight,
        apply_norm=True,
        intermediate_cast=False,
        output_dtype=q.dtype,
    )
    ref_refiner = apply_rotary(norm(q.float()), rope, output_dtype=q.dtype)
    torch.testing.assert_close(out_refiner, ref_refiner, rtol=1.6e-2, atol=1.6e-2)

    qb = torch.randn((256, 8, 3, 128), device=dev, dtype=torch.bfloat16).unbind(-2)[0]
    out_backbone = apply_rotary(qb, rope, norm_weight=norm.weight, apply_norm=True)
    ref_backbone = apply_rotary(norm(qb), rope)
    torch.testing.assert_close(out_backbone, ref_backbone, rtol=1.6e-2, atol=1.6e-2)

    bias = torch.randn(128, device=dev, dtype=torch.bfloat16)
    out_buf = torch.empty_like(qb)
    written_buf = apply_rotary(qb, rope, norm_weight=norm.weight, apply_norm=True, add_bias=bias, out=out_buf)
    assert written_buf is out_buf
    torch.testing.assert_close(out_buf, out_backbone + bias, rtol=0.0, atol=0.0)
    qb_inplace = qb.contiguous()
    written_inplace = apply_rotary(
        qb_inplace, rope, norm_weight=norm.weight, apply_norm=True, add_bias=bias, out=qb_inplace
    )
    assert written_inplace is qb_inplace
    torch.testing.assert_close(qb_inplace, out_buf, rtol=0.0, atol=0.0)

    moe_norm = MoERMSNorm(128).to(dev)
    moe_norm.weight.data.copy_(torch.randn(128, device=dev, dtype=torch.bfloat16))
    out_moe = apply_rotary(qb, rope, norm_weight=moe_norm.weight, apply_norm=True, norm_bf16_gain=True, fused=True)
    ref_moe = apply_rotary(moe_norm(qb), rope, fused=True)
    torch.testing.assert_close(out_moe, ref_moe, rtol=0.0, atol=0.0)

    x = torch.randn((256, 1, 512), device=dev, dtype=torch.bfloat16)
    res = torch.randn_like(x)
    scale = torch.randn((2, 1, 512), device=dev, dtype=torch.float32)
    selector = (torch.arange(256, device=dev) >= 64).long()
    out_aff = refiner_affine(x, scale, res, selector=selector)
    vals = x.float()
    ref_aff = res + (vals * torch.rsqrt(vals.square().mean(-1, keepdim=True) + 1e-6) * scale[selector]).to(x.dtype)
    torch.testing.assert_close(out_aff, ref_aff, rtol=1.6e-2, atol=1.6e-2)

    res_fp32 = res.float()
    out_promoted = refiner_affine(x, scale, res_fp32, selector=selector)
    ref_promoted = res_fp32 + (vals * torch.rsqrt(vals.square().mean(-1, keepdim=True) + 1e-6) * scale[selector]).to(
        x.dtype
    )
    assert out_promoted.dtype == torch.float32
    torch.testing.assert_close(out_promoted, ref_promoted, rtol=0.0, atol=0.0)

    out_noselector = refiner_affine(x, scale[1], None)
    ref_noselector = (vals * torch.rsqrt(vals.square().mean(-1, keepdim=True) + 1e-6) * scale[1]).to(x.dtype)
    torch.testing.assert_close(out_noselector, ref_noselector, rtol=1.6e-2, atol=1.6e-2)

    with torch.inference_mode():
        frames = torch.randn((1, 3, 4, 128, 128), device=dev, dtype=torch.float32)
    stamped = watermark_frames(frames)
    assert stamped.device == dev and stamped.shape == frames.shape and torch.isfinite(stamped).all()


@hardware_test(res={"musa": "S5000"}, num_cards=1)
def test_musa_fused_swiglu_and_gated_mlp_parity() -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.fused import swiglu
    from vllm_omni.diffusion.models.vidu_s3.layers import GatedMLP

    dev = _require_musa()
    gen = torch.Generator().manual_seed(37)
    x = (torch.randn((3, 129, 2 * 96), generator=gen) * 6).to(dev, torch.bfloat16)
    gate, up = x.chunk(2, dim=-1)
    expected = (torch.nn.functional.silu(gate.float()) * up.float()).to(x.dtype)
    assert torch.equal(swiglu(x), expected)

    mlp = GatedMLP(64, 128, quantized=False, dtype=torch.bfloat16).to(dev).eval()
    inp = torch.randn((11, 64), generator=gen).to(dev, torch.bfloat16)
    projected = mlp.linear_fc1(inp)
    g, u = projected.chunk(2, dim=-1)
    ref = mlp.linear_fc2((torch.nn.functional.silu(g.float()) * u.float()).to(inp.dtype))
    assert torch.equal(mlp(inp), ref)


@hardware_test(res={"musa": "S5000"}, num_cards=1)
def test_musa_dac_audio_vae_staging_roundtrip(tmp_path) -> None:
    import gc
    import json

    from safetensors.torch import save_file

    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.vidu_s3.conditioning import DacAudioVAE, DACEncoderWrapper
    from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import ViduS3Pipeline

    dev = _require_musa()
    model_root = tmp_path / "vidu"
    audio_dir = model_root / "audio_vae"
    audio_dir.mkdir(parents=True)
    (model_root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "ViduS3Pipeline",
                "models": {"avatar-mini": {"task": "avatar", "variant": "mini", "subfolder": "avatar-mini"}},
            }
        )
    )
    enc_cfg = {"in_channels": 2, "latent_dim": 128, "d_model": 16, "strides": [4, 5, 6, 8]}
    (audio_dir / "config.json").write_text(
        json.dumps(
            {
                "sample_rate": 48000,
                "downsampling_ratio": 960,
                "io_channels": 2,
                "latent_dim": 64,
                "norm_latents": False,
                "encoder": enc_cfg,
            }
        )
    )
    wrapper = DACEncoderWrapper(**enc_cfg)
    save_file(
        {f"encoder.{k}": v.contiguous() for k, v in wrapper.state_dict().items()},
        str(audio_dir / "model.safetensors"),
    )

    od_config = OmniDiffusionConfig(
        model=str(model_root),
        model_class_name="ViduS3Pipeline",
        task_type="avatar",
        dtype=torch.bfloat16,
        enforce_eager=True,
        parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
        model_config={"model_variant": "avatar-mini", "text_encoder_device": "cpu"},
    )
    pipeline = ViduS3Pipeline(od_config=od_config)
    pipeline.device = dev
    pipeline.audio_vae = DacAudioVAE(str(audio_dir), device="cpu")
    pipeline.speech_encoder = lambda wave: torch.zeros((1, 33, 768), device=dev, dtype=torch.float32)

    resident_vae = DacAudioVAE(str(audio_dir), device=dev)
    resident_pipeline = ViduS3Pipeline(od_config=od_config)
    resident_pipeline.device = dev
    resident_pipeline.audio_vae = resident_vae
    resident_pipeline.speech_encoder = pipeline.speech_encoder

    waveform = torch.randn((1, 2, 24_000), generator=torch.Generator().manual_seed(7), dtype=torch.float32)
    resident_first = resident_pipeline._encode_avatar_audio(waveform, 0.5)
    resident_second = resident_pipeline._encode_avatar_audio(waveform, 0.5)
    del resident_pipeline, resident_vae

    gc.collect()
    torch.musa.empty_cache()
    torch.musa.synchronize()
    baseline_bytes = torch.musa.memory_allocated(dev)

    weights_before = {k: v.clone() for k, v in pipeline.audio_vae.state_dict().items()}
    first = pipeline._encode_avatar_audio(waveform, 0.5)
    gc.collect()
    torch.musa.synchronize()
    after_first = torch.musa.memory_allocated(dev)

    second = pipeline._encode_avatar_audio(waveform, 0.5)
    gc.collect()
    torch.musa.synchronize()
    after_second = torch.musa.memory_allocated(dev)
    weights_after = pipeline.audio_vae.state_dict()

    assert after_first == baseline_bytes
    assert after_second == baseline_bytes
    for key, before_tensor in weights_before.items():
        torch.testing.assert_close(weights_after[key], before_tensor, rtol=0.0, atol=0.0)
    torch.testing.assert_close(resident_first, resident_second, rtol=0.0, atol=0.0)
    torch.testing.assert_close(first, resident_first, rtol=0.0, atol=0.0)
    torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)
