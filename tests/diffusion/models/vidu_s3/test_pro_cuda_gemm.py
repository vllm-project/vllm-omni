# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NVIDIA-only GEMM tuning and expanded weights for Vidu S3 Pro."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": ["L4", "B200"]}, num_cards=1),
    pytest.mark.skipif(not current_omni_platform.is_cuda(), reason="requires NVIDIA CUDA"),
]


def test_pro_int8_autotune_matches_fixed(monkeypatch):
    """Use the full candidate list and check that a repeated shape reuses its selection."""
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    if gemm._is_hopper(torch.device("cuda")):
        pytest.skip("Hopper uses fixed INT8 tiles")
    cache: dict[object, object] = {}
    monkeypatch.setattr(gemm._grouped_matmul_tuned, "cache", cache)
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    weight = torch.randint(-64, 64, (384, 512), device="cuda", dtype=torch.int8)
    scale = torch.rand(384, 8, device="cuda")
    fixed = gemm.int8_linear(x, weight, scale)
    assert not cache
    assert torch.equal(gemm.int8_linear(x, weight, scale, autotune=True), fixed)
    assert len(cache) == 1
    assert torch.equal(gemm.int8_linear(x, weight, scale, autotune=True), fixed)
    assert len(cache) == 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_pro_int8_tiles_match(monkeypatch, dtype, group_size):
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    generator = torch.Generator().manual_seed(0)
    m, k, n = 300, 512, 384
    x = torch.randn((m, k), generator=generator).to("cuda", dtype)
    weight = torch.randint(-64, 64, (n, k), generator=generator, dtype=torch.int8).to("cuda")
    scale = (torch.rand((n, k // group_size), generator=generator) * 0.02 + 1e-3).to("cuda")
    tiles = [
        gemm.triton.Config({"BLOCK_M": 16, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        *gemm.INT8_TILES,
        gemm._SM120_INT8_BASELINE,
    ]
    outputs = []
    for tile in tiles:
        # Hopper runs the tile ``_int8_tile`` returns; other GPUs run the only tuning candidate.
        fixed = (tile.kwargs["BLOCK_M"], tile.kwargs["BLOCK_N"], max(32, group_size), tile.num_warps, tile.num_stages)
        monkeypatch.setattr(gemm, "_int8_tile", lambda *args, fixed=fixed: fixed)
        monkeypatch.setattr(gemm._grouped_matmul_tuned, "configs", [tile])
        try:
            outputs.append(gemm.int8_linear(x, weight, scale, autotune=True))
        except gemm.triton.runtime.errors.OutOfResources:
            continue
    assert len(outputs) > 1
    assert all(torch.equal(outputs[0], other) for other in outputs[1:])
    assert outputs[0].float().abs().mean().item() > 0.05


def _random_w4a8(generator: torch.Generator, *leading: int, k: int) -> tuple[torch.Tensor, ...]:
    """Packed K128/G16 weights whose dequantized INT8 values stay within range."""
    weight = torch.randint(0, 256, (*leading, k // 2), generator=generator, dtype=torch.uint8)
    group_scale = torch.randint(1, 16, (*leading, k // 16), generator=generator, dtype=torch.uint8)
    channel_scale = torch.rand(leading, generator=generator) * 1e-3 + 1e-5
    return weight.to("cuda"), group_scale.to("cuda"), channel_scale.to("cuda")


@pytest.mark.parametrize(("m", "k", "n"), [(774, 4096, 3072), (25, 4096, 1024), (300, 128, 256)])
def test_w4a8_linear_does_not_depend_on_the_tile(monkeypatch, m, k, n):
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    generator = torch.Generator().manual_seed(0)
    weight, group_scale, channel_scale = _random_w4a8(generator, n, k=k)
    inv_smooth = (torch.rand(k, generator=generator) + 0.5).to("cuda")
    x = torch.randn((m, k), generator=generator).to("cuda", torch.bfloat16)
    named = {"ROW_BUCKET": gemm.triton.next_power_of_2(m), "PADDED_K": k}
    tiles = gemm._prune_w4a8_tiles(gemm.W4A8_TILES, named)
    assert len(tiles) > 1
    outputs = []
    for tile in tiles:
        # A single candidate bypasses benchmarking and runs that tile. Autotuning
        # skips a tile that does not fit this GPU's shared memory; so does the test.
        monkeypatch.setattr(gemm._packed_matmul_tuned, "configs", [tile])
        try:
            outputs.append(gemm.w4a8_linear(x, weight, group_scale, channel_scale, inv_smooth))
        except gemm.triton.runtime.errors.OutOfResources:
            continue
    assert len(outputs) > 1
    assert all(torch.equal(outputs[0], other) for other in outputs[1:])
    assert outputs[0].float().abs().mean().item() > 0


@pytest.mark.parametrize(("m", "k", "n"), [(3096, 4096, 3072), (774, 4096, 4096), (25, 4096, 1024), (7, 128, 256)])
def test_int8_weight_linear_matches_the_packed_kernel_bit_for_bit(m, k, n):
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    generator = torch.Generator().manual_seed(0)
    weight, group_scale, channel_scale = _random_w4a8(generator, n, k=k)
    inv_smooth = (torch.rand(k, generator=generator) + 0.5).to("cuda")
    x = torch.randn((m, k), generator=generator).to("cuda", torch.bfloat16)
    packed = gemm.w4a8_linear(x, weight, group_scale, channel_scale, inv_smooth)
    expanded = gemm.expand_w4a8_weight(weight, group_scale)
    assert torch.equal(gemm.int8_weight_linear(x, expanded, channel_scale, inv_smooth), packed)


@pytest.mark.parametrize("tokens", [1024, 3096])
@pytest.mark.parametrize(("k", "n"), [(4096, 512), (512, 4096)])
def test_grouped_w4a8_does_not_depend_on_the_tile(monkeypatch, tokens, k, n):
    from vllm_omni.diffusion.models.vidu_s3.kernels import moe_gemm

    experts, top_k = 256, 8
    generator = torch.Generator().manual_seed(0)
    weight, group_scale, channel_scale = _random_w4a8(generator, experts, n, k=k)
    inv_smooth = (torch.rand((experts, k), generator=generator) + 0.5).to("cuda")
    x = torch.randn((tokens, k), generator=generator).to("cuda", torch.bfloat16)
    indices = torch.rand((tokens, experts), generator=generator).topk(top_k, dim=-1).indices
    routing = moe_gemm.dispatch(indices.to("cuda", torch.int32), experts)
    tiles = moe_gemm._prune_grouped_tiles(moe_gemm.GROUPED_TILES, {"PADDED_K": k})
    assert len(tiles) > 1
    # The largest output is 194 MiB per tile. Keep only the reference between
    # launches so the final FP32 check fits on L4 in the full model shard.
    reference = None
    tested_tiles = 0
    for tile in tiles:
        monkeypatch.setattr(moe_gemm._grouped_matmul_tuned, "configs", [tile])
        try:
            output = moe_gemm.grouped_w4a8_linear(
                x, weight, group_scale, channel_scale, inv_smooth, routing, gather=True
            )
        except moe_gemm.triton.runtime.errors.OutOfResources:
            continue
        if reference is None:
            reference = output
        else:
            assert torch.equal(reference, output), tile
        tested_tiles += 1
        del output
    assert tested_tiles > 1 and reference is not None
    assert reference.float().abs().mean().item() > 0


@torch.inference_mode()
@pytest.mark.parametrize("tokens", [1024, 3096])
@pytest.mark.parametrize(("k", "n"), [(4096, 512), (512, 4096)])
def test_grouped_int8_weight_matches_the_packed_kernel(tokens, k, n):
    from vllm_omni.diffusion.models.vidu_s3.kernels import moe_gemm
    from vllm_omni.diffusion.models.vidu_s3.layers import GroupedW4A8Linear

    experts, top_k = 256, 8
    generator = torch.Generator().manual_seed(0)
    linear = GroupedW4A8Linear(experts, k, n)
    linear.weight, linear.group_scale, linear.channel_scale = _random_w4a8(generator, experts, n, k=k)
    linear.inv_smooth = (torch.rand((experts, k), generator=generator) + 0.5).to("cuda")
    gather = k == 4096  # FC1 gathers routed rows. FC2 receives them in expert order.
    rows = tokens if gather else tokens * top_k
    x = torch.randn((rows, k), generator=generator).to("cuda", torch.bfloat16)
    indices = torch.rand((tokens, experts), generator=generator).topk(top_k, dim=-1).indices
    routing = moe_gemm.dispatch(indices.to("cuda", torch.int32), experts)
    packed = linear(x, routing, gather=gather)
    assert packed.float().abs().mean().item() > 0

    linear.use_int8_weight()
    assert linear.weight.dtype == torch.int8
    assert torch.equal(linear(x, routing, gather=gather), packed)


def test_tp4_quantize_before_exchange_preserves_products():
    """Do the rank-local quantizations on one GPU, then emulate the wire permutations."""
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    generator = torch.Generator().manual_seed(7)
    rows, width, out = 512, 512, 256
    x = torch.randn((rows, width), generator=generator).to("cuda", torch.bfloat16)
    weight = torch.randint(-64, 64, (out, width), generator=generator, dtype=torch.int8).to("cuda")
    smooth = (torch.rand(width, generator=generator) + 0.5).to("cuda")
    channel = (torch.rand(out, generator=generator) * 0.01).to("cuda")
    parts = [gemm._w4a8_quantize_rows(piece, smooth) for piece in x.split((129, 129, 127, 127))]
    codes = torch.cat([q for q, _ in parts])
    scales = torch.cat([s for _, s in parts])
    actual = x.new_empty((rows, out))
    gemm.int8_weight_product(codes, scales, weight, channel, actual)
    assert torch.equal(actual, gemm.int8_weight_linear(x, weight, channel, smooth))

    group_scale = (torch.rand(out, width // 64, generator=generator) * 0.01).to("cuda")
    reference = gemm.int8_linear(x, weight, group_scale, autotune=True)
    for axis in (0, 1):
        parts = [gemm._quantize_rows(piece.contiguous(), 64) for piece in x.chunk(4, dim=axis)]
        codes = torch.cat([q for q, _ in parts], dim=axis)
        scales = torch.cat([s for _, s in parts], dim=axis).t().contiguous()
        gemm._int8_matmul(codes, scales, weight, group_scale, actual, autotune=True)
        assert torch.equal(actual, reference)
