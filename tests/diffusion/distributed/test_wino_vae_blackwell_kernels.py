# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""WinoVae's Blackwell (sm100) kernels against their references: the F(4x4, 3x3) spatial Winograd pipeline
(transforms + tcgen05 GEMM) and the fused 256-channel conv. The portable kernels are in test_wino_vae_kernels.py."""

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    pytest.mark.nvidia_only,
    *hardware_marks(res={"cuda": "B200"}, num_cards=1),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability()[0] != 10,
        reason="Blackwell (sm100) kernels",
    ),
]


@pytest.fixture(autouse=True)
def blackwell_kernels() -> None:
    """On Blackwell the CuTe DSL kernels are a declared dependency: fail, not skip, when they do not import."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.kernels.blackwell.spatial import (
        sm100_wino_available,
    )

    if not sm100_wino_available():
        pytest.fail("nvidia-cutlass-dsl (a declared requirement) does not import", pytrace=False)


def _einsum_fp32(equation: str, *operands: torch.Tensor) -> torch.Tensor:
    """torch.einsum in IEEE fp32 (NGC images may run fp32 GEMMs as TF32)."""
    saved = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return torch.einsum(equation, *operands)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved


@pytest.mark.parametrize("cin_cout_hw_pairs", [(64, 256, 6, 12, 4), (128, 256, 9, 16, 2), (512, 512, 24, 40, 2)])
def test_spatial_winograd_sm100_matches_reference(
    cin_cout_hw_pairs: tuple[int, int, int, int, int],
) -> None:
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.kernels.blackwell.spatial import (
        spatial_filters,
        wino_spatial_conv,
    )
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.wino_vae_kernels import winograd_weights

    torch.manual_seed(3)
    cin, cout, h, w, pairs = cin_cout_hw_pairs
    weight = (0.1 * torch.randn(cout, cin, 3, 3, 3, device="cuda")).to(torch.bfloat16)
    d = torch.randn(4, pairs, h * w, cin, device="cuda").to(torch.bfloat16)
    g = winograd_weights(weight)
    ref = torch.stack(
        [
            F.conv2d(d[k].view(pairs, h, w, cin).permute(0, 3, 1, 2).float(), g[k].float(), None, 1, 1)
            .permute(0, 2, 3, 1)
            .reshape(pairs, h * w, cout)
            for k in range(4)
        ]
    )
    got = wino_spatial_conv(d, spatial_filters(g), h, w).float()
    rel = ((got - ref).norm() / ref.norm()).item()
    assert rel < 1e-2, f"rel_l2={rel:.2e}"


def test_spatial_winograd_sm100_fp16_six_components() -> None:
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.kernels.blackwell.spatial import (
        spatial_filters,
        wino_spatial_conv,
    )
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.wino_vae_kernels import winograd_weights

    torch.manual_seed(6)
    cin, cout, h, w, pairs = 128, 256, 12, 16, 1
    weight = (0.1 * torch.randn(cout, cin, 3, 3, 3, device="cuda")).to(torch.bfloat16)
    d = torch.randn(6, pairs, h * w, cin, device="cuda").to(torch.float16)
    g = winograd_weights(weight, 4, torch.float16)
    ref = torch.stack(
        [
            F.conv2d(d[k].view(pairs, h, w, cin).permute(0, 3, 1, 2).float(), g[k].float(), None, 1, 1)
            .permute(0, 2, 3, 1)
            .reshape(pairs, h * w, cout)
            for k in range(6)
        ]
    )
    got = wino_spatial_conv(d, spatial_filters(g), h, w)
    assert got.dtype == torch.float16
    rel = ((got.float() - ref).norm() / ref.norm()).item()
    assert rel < 1e-2, f"rel_l2={rel:.2e}"


def _sm100_tile_v(x: torch.Tensor, n: int, th: int, tw: int, c0: int, c1: int) -> torch.Tensor:
    """V[:, tile (n, th, tw), c0:c1] of the F(4x4, 3x3) input transform in fp32."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.wino_tables import SPATIAL_WINO

    _, h, w, _ = x.shape
    d = torch.zeros(6, 6, c1 - c0, dtype=torch.float32, device=x.device)
    for a in range(6):
        for b in range(6):
            hh, ww = 4 * th - 1 + a, 4 * tw - 1 + b
            if 0 <= hh < h and 0 <= ww < w:
                d[a, b] = x[n, hh, ww, c0:c1].float()
    bt = torch.tensor(SPATIAL_WINO[4]["BT"], dtype=torch.float32, device=x.device)
    return _einsum_fp32("ia,abc,jb->ijc", bt, d, bt).reshape(36, c1 - c0)


def test_spatial_winograd_sm100_in_xform_above_2_31_elements() -> None:
    """Frames whose stride (H*W*C = 1.06e9) puts the third frame past 2^31 elements and a V of
    7.2e9 elements: the transform's frame and tile coordinates must be 64-bit.  Checks the far
    corners of V against the definition.  Needs ~21 GiB of device memory."""

    if torch.cuda.get_device_properties(0).total_memory < 40 * 2**30:
        pytest.skip("needs a 40 GiB GPU")
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.kernels.blackwell import transforms as wino

    n, h, w, c = 3, 1080, 1920, 512
    th, tw = -(-h // 4), w // 4
    tiles = n * th * tw
    g = torch.Generator(device="cuda").manual_seed(2)
    x = torch.randn(n, h, w, c, device="cuda", generator=g).to(torch.float16)
    v = torch.empty(36, tiles, c, dtype=torch.float16, device="cuda")
    assert x.numel() > 2**31 and v.numel() > 2**31
    args = (from_dlpack(x, assumed_align=16), from_dlpack(v, assumed_align=16))
    fn = cute.compile(wino.in_xform, *args, n, h, w, c, make_fake_stream())
    fn(*args, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    torch.accelerator.synchronize()
    for fn_, th_, tw_ in (
        (0, 0, 0),
        (2, th - 1, tw - 1),
        (2, 0, 0),
        (1, th // 2, tw // 2),
        (0, th - 1, tw - 1),
    ):
        t = (fn_ * th + th_) * tw + tw_
        for c0 in (0, c - 64):
            got = v[:, t, c0 : c0 + 64].float()
            ref = _sm100_tile_v(x, fn_, th_, tw_, c0, c0 + 64)
            torch.testing.assert_close(got, ref, rtol=2e-3, atol=2e-2)
    del x, v
    torch.accelerator.empty_cache()


def test_spatial_winograd_sm100_out_xform_above_2_31_elements() -> None:
    """The output transform at the same frame geometry: y's third frame lies past 2^31
    elements; checks pixels of every frame against the definition.  Needs ~21 GiB."""

    if torch.cuda.get_device_properties(0).total_memory < 40 * 2**30:
        pytest.skip("needs a 40 GiB GPU")
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.kernels.blackwell import transforms as wino
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.wino_tables import SPATIAL_WINO

    n, h, w, c = 3, 1080, 1920, 512
    th, tw = -(-h // 4), w // 4
    tiles = n * th * tw
    g = torch.Generator(device="cuda").manual_seed(3)
    m = torch.randn(36, tiles, c, device="cuda", generator=g).to(torch.float16)
    y = torch.full((n, h, w, c), float("nan"), dtype=torch.float16, device="cuda")
    args = (from_dlpack(m, assumed_align=16), from_dlpack(y, assumed_align=16))
    fn = cute.compile(wino.out_xform, *args, n, h, w, c, make_fake_stream())
    fn(*args, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    torch.accelerator.synchronize()
    at = torch.tensor(SPATIAL_WINO[4]["AT"], dtype=torch.float32, device="cuda")
    for fn_, th_, tw_ in ((0, 0, 0), (2, th - 1, tw - 1), (2, 0, 0), (1, th // 2, tw // 2)):
        t = (fn_ * th + th_) * tw + tw_
        mt = m[:, t, :].float().view(6, 6, c)
        ref = _einsum_fp32("ri,ijc,sj->rsc", at, mt, at)  # [4, 4, c]
        for r in range(4):
            if 4 * th_ + r < h:
                got = y[fn_, 4 * th_ + r, 4 * tw_ : 4 * tw_ + 4, :].float()
                torch.testing.assert_close(got, ref[r], rtol=2e-2, atol=1e-2)
    assert not torch.isnan(y).any()
    del m, y
    torch.accelerator.empty_cache()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cin_comps", [(256, 4), (512, 6), (64, 4)])
def test_spatial_winograd_fused_matches_reference(dtype: torch.dtype, cin_comps: tuple[int, int]) -> None:
    """The fused F(2,3)-horizontal / direct-vertical 256-channel conv against fp32 conv2d."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.kernels.blackwell.spatial import (
        fused_eligible,
        fused_filters,
        wino_spatial_conv_fused,
    )
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.wino_vae_kernels import winograd_weights

    torch.manual_seed(5)
    cin, comps = cin_comps
    cout, h, w, pairs = 256, 16, 64, 2
    assert fused_eligible(cin, cout, h, w)
    order = comps - 2
    weight = (0.1 * torch.randn(cout, cin, 3, 3, 3, device="cuda")).to(torch.bfloat16)
    d = torch.randn(comps, pairs, h * w, cin, device="cuda").to(dtype)
    g = winograd_weights(weight, order, torch.float32)
    ref = torch.stack(
        [
            F.conv2d(d[k].float().view(pairs, h, w, cin).permute(0, 3, 1, 2), g[k], None, 1, 1)
            .permute(0, 2, 3, 1)
            .reshape(pairs, h * w, cout)
            for k in range(comps)
        ]
    )
    filters = fused_filters(winograd_weights(weight, order))
    got = wino_spatial_conv_fused(d, filters, h, w)
    assert got.dtype == dtype and got.shape == (comps, pairs, h * w, cout)
    rel = ((got.float() - ref).norm() / ref.norm()).item()
    assert rel < 1e-2, f"rel_l2={rel:.2e}"


def test_fused_conv_refuses_bad_operands_before_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fused conv is compiled for shapes and dtypes only: a strided output, one overlapping the input, or a
    filter that is not prepare()'s layout is refused before anything compiles or launches."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.kernels.blackwell import fused_conv

    def never(*args, **kwargs):
        raise AssertionError("the fused conv was compiled or launched with refused operands")

    weight = (0.1 * torch.randn(256, 64, 3, 3, device="cuda")).to(torch.bfloat16)
    ut = fused_conv.prepare(weight)
    monkeypatch.setattr(fused_conv, "_compiled", never)
    x = torch.randn(1, 8, 32, 64, device="cuda").to(torch.bfloat16)
    with pytest.raises(ValueError, match="y must be a contiguous"):
        fused_conv.run_prepared(x, ut, torch.empty(1, 8, 64, 256, device="cuda", dtype=torch.bfloat16).transpose(1, 2))
    buf = torch.empty(8 * 32 * 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="y overlaps the input x"):
        fused_conv.run_prepared(buf[: 8 * 32 * 64].view(1, 8, 32, 64), ut, buf.view(1, 8, 32, 256))
    with pytest.raises(ValueError, match="ut must be the fp16"):
        fused_conv.run_prepared(x, ut.contiguous(), torch.empty(1, 8, 32, 256, device="cuda", dtype=torch.bfloat16))
