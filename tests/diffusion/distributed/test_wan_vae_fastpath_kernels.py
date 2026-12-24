# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GPU bit-exactness tests for the Wan VAE decoder fast path kernels and forwards."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from diffusers.models.autoencoders import AutoencoderKLWan
from diffusers.models.autoencoders.autoencoder_kl_wan import (
    CACHE_T,
    WanCausalConv3d,
    WanResample,
    WanResidualBlock,
    WanRMS_norm,
    WanUpsample,
)
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from vllm.triton_utils import tl, triton

from tests.diffusion.distributed.wan_vae_fastpath_helpers import (  # noqa: F401
    original_wan_rms_norm,
    unpatched_wan_rms_norm,
)
from tests.helpers.mark import hardware_marks, hardware_test
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import forwards as fp
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
    install_wan_vae_fastpath,
)
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import triton_data_movement as dm
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import triton_rms_norm_cl as cl
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import triton_upsample as up
from vllm_omni.diffusion.layers import vae_norm_epilogue as rn

# The kernels run on CUDA and XPU (wan_vae_fastpath._utils.KERNEL_DEVICE_TYPES).
DEVICE = (
    "xpu"
    if hasattr(torch, "xpu") and torch.xpu.is_available()
    else "musa"
    if hasattr(torch, "musa") and torch.musa.is_available()
    else "cuda"
)

pytestmark = [
    pytest.mark.usefixtures("unpatched_wan_rms_norm"),
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": "L4"}, num_cards=1),
    pytest.mark.diffusion,
    pytest.mark.skipif(DEVICE == "cuda" and not torch.cuda.is_available(), reason="CUDA, XPU, or MUSA required"),
    pytest.mark.nvidia_only,
]

LOW_PRECISION = [torch.bfloat16, torch.float16]
# oneDNN adds a convolution's bias inside its accumulator, so the lossless level never
# defers it on XPU (forwards._may_defer_conv_bias); test_xpu_lossless_keeps_conv_bias_in_the_conv
# covers that side.
_LOSSLESS_DEFERS_CONV_BIAS = pytest.mark.skipif(
    DEVICE in ("xpu", "musa"), reason="lossless keeps the conv bias inside the convolution on XPU and MUSA"
)
ALL_DTYPES = [torch.bfloat16, torch.float16, torch.float32]
# Intel CI runs only the tests marked _XPU_CI (under a minute on one B60): enough to show
# that the fast path is bit-exact on XPU, including the XPU-specific divide and conv-bias
# rules. Every test still runs on XPU when invoked directly.
_XPU_CI = hardware_test(res={"xpu": "B60", "musa": "S5000"}, num_cards=1)


@pytest.mark.skipif(DEVICE != "cuda", reason="Spatial assembly fusion requires CUDA")
@torch.no_grad()
@pytest.mark.parametrize("axis", ["height", "width"])
def test_spatial_cat_pad_requires_installed_fastpath(monkeypatch, axis):
    from vllm_omni.diffusion.distributed.autoencoders import wan_spatial_shard as spatial

    monkeypatch.setattr(spatial, "_rank_world", lambda group: (0, 1))
    conv = spatial.WanDistCausalConv3d(
        WanCausalConv3d(2, 2, 3, padding=1).to(device=DEVICE), group=None, split_dim=axis
    )
    x = torch.randn(1, 2, 2, 4, 5, device="cuda")
    history = torch.randn_like(x)
    calls = []
    cat_pad = dm.cat_pad_5d

    def tracked(*args, **kwargs):
        result = cat_pad(*args, **kwargs)
        assert result is not None
        calls.append(True)
        return result

    monkeypatch.setattr(dm, "cat_pad_5d", tracked)
    expected, extent = conv._assemble_input(x, history)
    assert not calls
    setattr(conv, fp.CFG_ATTR, fp.FastPathConfig())
    actual, actual_extent = conv._assemble_input(x, history)
    assert calls == [True]
    assert actual_extent == extent
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    delattr(conv, fp.CFG_ATTR)
    actual, _ = conv._assemble_input(x, history)
    assert calls == [True]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# Cosmos3 720p decoder stages, spatially scaled down so the suite stays fast.
NORM_SHAPES = [
    (1, 1024, 1, 45, 80),
    (1, 1024, 2, 45, 80),
    (1, 512, 4, 45, 80),
    (1, 256, 4, 90, 160),
]


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    int_dtype = torch.int16 if a.element_size() == 2 else torch.int32
    return a.shape == b.shape and bool((a.view(int_dtype) == b.view(int_dtype)).all())


def _same_dense_strides(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Stride equality ignoring size-1 dims, whose stride carries no information."""
    return a.shape == b.shape and all(
        sa == sb for sa, sb, n in zip(a.stride(), b.stride(), a.shape, strict=True) if n > 1
    )


def _with_negative_zeros(x: torch.Tensor) -> torch.Tensor:
    flat = x.view(-1)
    flat[:: max(1, flat.numel() // 97)] = -0.0
    return x


def _reference_rms_norm(norm: WanRMS_norm, x: torch.Tensor) -> torch.Tensor:
    return WanRMS_norm.forward(norm, x)


def _make_norm(channels: int, dtype: torch.dtype, images: bool = False) -> WanRMS_norm:
    norm = WanRMS_norm(channels, images=images).to(device=DEVICE, dtype=dtype)
    with torch.no_grad():
        norm.gamma.copy_(torch.randn_like(norm.gamma) * 0.5 + 1.0)
    return norm


@triton.jit
def _div_rn_kernel(X, Y, OUT, n, BLOCK: tl.constexpr):  # noqa: N803
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=1.0)
    tl.store(OUT + offs, rn.div_rn(x, y), mask=mask)


@_XPU_CI
@torch.no_grad()
def test_div_rn_matches_aten_fp32_division() -> None:
    """Every bit-exact epilogue relies on ``rn.div_rn`` being IEEE round-to-nearest.

    triton-xpu 3.8 lowers ``tl.math.div_rn`` to an approximate divide on XPU, so this
    pins the helper itself rather than leaving it to the downstream norm tests.
    """
    torch.manual_seed(0)
    n = 1 << 20
    x = torch.randn(n, device=DEVICE)
    y = torch.rand(n, device=DEVICE) * 30 + 0.5
    special = torch.tensor(
        [0.0, -0.0, 1e-45, -1e-45, 1e-38, 3e38, float("inf"), -float("inf"), 1.0, 7.0, 1e-30], device=DEVICE
    )
    x[: special.numel() ** 2] = special.repeat_interleave(special.numel())
    y[: special.numel() ** 2] = special.repeat(special.numel())
    out = torch.empty_like(x)
    _div_rn_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
    expected = x / y
    nan = torch.isnan(expected)
    assert torch.equal(torch.isnan(out), nan)
    assert _bits_equal(out[~nan], expected[~nan])


# --------------------------------------------------------------------------- #
# RMSNorm
# --------------------------------------------------------------------------- #


@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("shape", NORM_SHAPES)
def test_vector_norm_from_low_precision_matches_fp32_normalize_denominator(dtype: torch.dtype, shape) -> None:
    """The fast path relies on ATen running the same reduction for both inputs."""
    torch.manual_seed(0)
    x = torch.randn(shape, device=DEVICE).to(dtype)
    expected = x.float().norm(2, dim=1, keepdim=True)
    actual = torch.linalg.vector_norm(x, dim=1, keepdim=True, dtype=torch.float32)
    assert torch.equal(actual, expected)
    frame_major = x.permute(0, 2, 1, 3, 4).contiguous().permute(0, 2, 1, 3, 4)
    expected = frame_major.float().norm(2, dim=1, keepdim=True)
    actual = torch.linalg.vector_norm(frame_major, dim=1, keepdim=True, dtype=torch.float32)
    assert torch.equal(actual, expected)


@_XPU_CI
@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("shape", NORM_SHAPES)
@pytest.mark.parametrize("layout", ["contiguous", "frame_major"])
@pytest.mark.parametrize("autocast", [False, True])
def test_rms_norm_fastpath_is_bitwise_exact(dtype: torch.dtype, shape, layout: str, autocast: bool) -> None:
    torch.manual_seed(0)
    norm = _make_norm(shape[1], dtype)
    x = _with_negative_zeros(torch.randn(shape, device=DEVICE).to(dtype))
    if layout == "frame_major":
        x = x.permute(0, 2, 1, 3, 4).contiguous().permute(0, 2, 1, 3, 4)
    with torch.autocast(DEVICE, dtype=dtype if dtype is not torch.float32 else torch.bfloat16, enabled=autocast):
        expected = _reference_rms_norm(norm, x)
        actual = fp.rms_norm_fastpath(norm, x)
    assert actual is not None
    assert actual.dtype == expected.dtype
    assert actual.stride() == expected.stride()
    assert _bits_equal(actual, expected), "RMSNorm fast path is not bit-exact (signed zeros included)"


@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_rms_norm_fastpath_handles_attention_block_4d_input(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    norm = _make_norm(1024, dtype, images=True)
    x = torch.randn(2, 1024, 45, 80, device=DEVICE).to(dtype)
    expected = _reference_rms_norm(norm, x)
    actual = fp.rms_norm_fastpath(norm, x)
    assert actual is not None and _bits_equal(actual, expected)


@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("layout", ["contiguous", "frame_major", "attention_4d"])
@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("decline_kernel", [False, True])
def test_shared_norm_preserves_pending_bias_and_fallback(monkeypatch, dtype, layout, silu, decline_kernel):
    """Wan's deferred conv bias must be added exactly once through the shared helper."""
    torch.manual_seed(7)
    images = layout == "attention_4d"
    shape = (2, 32, 7, 9) if images else (1, 32, 3, 7, 9)
    norm = _make_norm(32, dtype, images=images)
    x = torch.randn(shape, device=DEVICE, dtype=dtype)
    if layout == "frame_major":
        x = x.permute(0, 2, 1, 3, 4).contiguous().permute(0, 2, 1, 3, 4)
    bias = torch.randn(32, device=DEVICE, dtype=dtype) * 0.1
    expected = _reference_rms_norm(norm, x + bias.view(1, -1, *([1] * (x.dim() - 2))))
    if silu:
        expected = F.silu(expected)

    if decline_kernel:
        monkeypatch.setattr(rn, "rms_norm_scale", lambda *args, **kwargs: None)
    elif DEVICE == "xpu" and silu and dtype is torch.float32:
        # Lossless never fuses an fp32 SiLU: fused_silu_dtypes only holds the bf16/fp16 that pass
        # the exhaustive silu_epilogue_is_exact check, and Triton-XPU's fp32 SiLU differs from ATen's.
        pytest.skip("Triton-XPU's fp32 SiLU is not bitwise ATen's; never fused at the lossless level")
    actual = fp.rms_norm_fastpath(norm, x, silu=silu, bias=bias)

    assert actual is not None
    assert actual.dtype == expected.dtype
    assert actual.stride() == expected.stride()
    assert _bits_equal(actual, expected)


@_XPU_CI
@torch.no_grad()
@pytest.mark.parametrize("dtype", LOW_PRECISION)
def test_fused_silu_epilogue_matches_silu_of_reference(dtype: torch.dtype) -> None:
    device = torch.device(DEVICE)
    if not rn.silu_epilogue_is_exact(device, dtype):
        pytest.skip(f"fused SiLU epilogue is not bit-exact for {dtype} on this toolkit; fusion stays disabled")
    torch.manual_seed(0)
    norm = _make_norm(256, dtype)
    x = _with_negative_zeros(torch.randn(1, 256, 4, 90, 160, device=DEVICE).to(dtype))
    expected = F.silu(_reference_rms_norm(norm, x))
    actual = fp.rms_norm_fastpath(norm, x, silu=True)
    assert actual is not None and _bits_equal(actual, expected)


def _every_value(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """All 65,536 bit patterns of a 16-bit dtype as a ``(1, 1, 65536)`` tensor."""
    return torch.arange(0, 65536, dtype=torch.int32, device=device).to(torch.int16).view(dtype).reshape(1, 1, -1)


@_XPU_CI
@torch.no_grad()
@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("spatial_shard", [False, True])
def test_silu_epilogue_is_exact_for_every_input_value(dtype: torch.dtype, spatial_shard: bool) -> None:
    """Exhaustive: once the verdict holds, the epilogue ``rms_norm_scale`` runs (IEEE divide, or the fast divide
    with its patched inputs) equals ``F.silu`` bit for bit on every bf16 / fp16 value, NaNs included."""
    device = torch.device(DEVICE)
    if not rn.silu_epilogue_is_exact(device, dtype, spatial_shard=spatial_shard):
        pytest.skip(f"fused SiLU epilogue is not bit-exact for {dtype} on this toolkit; fusion stays disabled")
    key = (rn._device_key(device), dtype, spatial_shard)
    mode, fixes = rn._SILU_MODE.get(key, 1), rn._SILU_FIX.get(key, ())
    assert mode in (1, 2) and len(fixes) <= rn._MAX_SILU_FIX
    x = _every_value(dtype, device)
    denom = torch.ones((1, 1, x.shape[-1]), dtype=torch.float32, device=device)
    gamma = torch.ones((1,), dtype=dtype, device=device)
    reference = F.silu(x + 0.0)
    for forced in (None, 1):  # the selected mode, and the IEEE divide the verdict itself is based on
        actual = rn.rms_norm_scale(x, denom, gamma, 1.0, silu=True, spatial_shard=spatial_shard, _silu_mode=forced)
        assert actual is not None
        assert rn._bitwise_equal_allow_nan(actual, reference), f"mode={forced or mode} fixes={fixes}"


@torch.no_grad()
def test_silu_epilogue_fast_divide_patches_only_the_inputs_it_rounds_differently() -> None:
    """Mode 2 with a patch list changes exactly the patched inputs and nothing else."""
    device = torch.device(DEVICE)
    dtype = torch.bfloat16
    x = _every_value(dtype, device)
    denom = torch.ones((1, 1, x.shape[-1]), dtype=torch.float32, device=device)
    gamma = torch.ones((1,), dtype=dtype, device=device)
    fast = rn.rms_norm_scale(x, denom, gamma, 1.0, silu=True, spatial_shard=False, _silu_mode=2, _silu_fix=())
    if fast is None:
        pytest.skip("rms_norm_scale declined on this device")
    # Patch two arbitrary finite inputs (1.0 and -2.0) to recognisable outputs.
    one, minus_two = (int(torch.tensor(v, dtype=dtype).view(torch.int16)) for v in (1.0, -2.0))
    patches = ((one, 0x1234), (minus_two, -0x1234))
    patched = rn.rms_norm_scale(x, denom, gamma, 1.0, silu=True, spatial_shard=False, _silu_mode=2, _silu_fix=patches)
    assert patched is not None
    in_bits = x.view(torch.int16).flatten()
    changed = (patched.view(torch.int16).flatten() != fast.view(torch.int16).flatten()) & ~(
        torch.isnan(patched) & torch.isnan(fast)
    ).flatten()
    assert set(in_bits[changed].tolist()) <= {one, minus_two}
    for bits_in, bits_out in patches:
        assert int(patched.view(torch.int16).flatten()[in_bits == bits_in]) == bits_out


def test_silu_verdict_key_names_the_indexed_device() -> None:
    """``xpu`` and ``xpu:0`` (or ``cuda`` and ``cuda:0``) share one SiLU verdict entry."""
    device = torch.device(DEVICE)
    index = torch.get_device_module(device.type).current_device()
    assert rn._device_key(device) == rn._device_key(torch.device(device.type, index)) == f"{device.type}:{index}"
    assert rn._device_key(torch.device("cpu")) == "cpu"


@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("shape", [(1, 1024, 2, 45, 80), (1, 256, 4, 90, 160), (2, 512, 45, 80), (1, 1152, 1, 16, 16)])
@pytest.mark.parametrize("silu", [False, True])
def test_channels_last_rms_norm_is_close_and_keeps_layout(dtype: torch.dtype, shape, silu: bool) -> None:
    torch.manual_seed(0)
    norm = _make_norm(shape[1], dtype, images=len(shape) == 4)
    memory_format = torch.channels_last_3d if len(shape) == 5 else torch.channels_last
    x = torch.randn(shape, device=DEVICE).to(dtype).contiguous(memory_format=memory_format)
    expected = _reference_rms_norm(norm, x)
    if silu:
        expected = F.silu(expected)
    actual = cl.rms_norm_channels_last(x, norm.gamma, norm.scale, silu=silu)
    assert actual is not None
    assert actual.is_contiguous(memory_format=memory_format)
    assert actual.dtype == expected.dtype
    # Fast-math kernel: approximate divide/exp and a single final rounding.
    if dtype is torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    else:
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    # Declines channels-first input and too many channels.
    assert cl.rms_norm_channels_last(x.contiguous(), norm.gamma, norm.scale) is None
    wide = torch.randn(1, 4096, 1, 4, 4, device=DEVICE, dtype=dtype).contiguous(memory_format=torch.channels_last_3d)
    assert cl.rms_norm_channels_last(wide, torch.ones(4096, device=DEVICE, dtype=dtype), 1.0) is None


@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("silu", [False, True])
def test_channels_last_rms_norm_absorbs_conv_bias(dtype: torch.dtype, silu: bool) -> None:
    torch.manual_seed(0)
    shape = (1, 256, 4, 90, 160)
    norm = _make_norm(shape[1], dtype)
    x = torch.randn(shape, device=DEVICE).to(dtype).contiguous(memory_format=torch.channels_last_3d)
    bias = (torch.randn(shape[1], device=DEVICE) * 0.1).to(dtype)
    # Reference: ATen adds the conv bias in place (one rounding) before the norm.
    expected = _reference_rms_norm(norm, x + bias.view(1, -1, 1, 1, 1))
    if silu:
        expected = F.silu(expected)
    actual = cl.rms_norm_channels_last(x, norm.gamma, norm.scale, silu=silu, bias=bias)
    assert actual is not None
    assert actual.is_contiguous(memory_format=torch.channels_last_3d)
    if dtype is torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    else:
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    assert cl.rms_norm_channels_last(x, norm.gamma, norm.scale, bias=bias[:-1]) is None
    assert cl.rms_norm_channels_last(x, norm.gamma, norm.scale, bias=bias.view(1, -1)) is None
    assert cl.rms_norm_channels_last(x, norm.gamma, norm.scale, bias=bias.cpu()) is None


@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_channels_last_residual_block_folds_conv1_bias(dtype: torch.dtype, monkeypatch) -> None:
    """The conv1 bias is left un-added and consumed by norm2's kernel (rounded like ATen); output stays close."""
    torch.manual_seed(0)
    block = WanResidualBlock(64, 64, dropout=0.0).eval().to(device=DEVICE, dtype=dtype)
    with torch.no_grad():
        for conv in (block.conv1, block.conv2):
            conv.bias.copy_(torch.randn_like(conv.bias) * 0.1)
    x = torch.randn(1, 64, 4, 24, 40, device=DEVICE, dtype=dtype)
    expected = WanResidualBlock.forward(block, x, feat_cache=[None, None], feat_idx=[0])

    for conv in (block.conv1, block.conv2):  # as the installer does: conv weights only
        conv.to(memory_format=torch.channels_last_3d)
    cfg = fp.FastPathConfig(channels_last=True)
    for module in (block, block.norm1, block.norm2, block.conv1, block.conv2):  # the installer binds all five
        setattr(module, fp.CFG_ATTR, cfg)
    seen: list[torch.Tensor | None] = []
    original = fp.rms_norm_fastpath

    def spy(norm, x, *, silu=False, bias=None):
        seen.append(bias)
        return original(norm, x, silu=silu, bias=bias)

    monkeypatch.setattr(fp, "rms_norm_fastpath", spy)
    x_cl = x.contiguous(memory_format=torch.channels_last_3d)
    actual = fp.residual_block_forward(block, x_cl, feat_cache=[None, None], feat_idx=[0])
    assert seen[0] is None and seen[1] is block.conv1.bias, "norm2 should receive conv1's un-added bias"
    assert actual.is_contiguous(memory_format=torch.channels_last_3d)
    if dtype is torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)  # channels-last convs may run TF32
    else:
        # Fast-math norm plus channels-last cuDNN accumulation order: a few outputs differ by one bf16 ulp.
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def test_rms_norm_scale_declines_bad_operands() -> None:
    x = torch.randn(1, 8, 16, device=DEVICE, dtype=torch.bfloat16)
    denom = torch.ones(1, 1, 16, device=DEVICE)
    gamma = torch.ones(8, device=DEVICE, dtype=torch.bfloat16)
    assert rn.rms_norm_scale(x, denom, gamma, 1.0) is not None
    assert rn.rms_norm_scale(x.cpu(), denom.cpu(), gamma.cpu(), 1.0) is None
    assert rn.rms_norm_scale(x, denom.to(torch.bfloat16), gamma, 1.0) is None
    assert rn.rms_norm_scale(x, denom, gamma.float(), 1.0) is None
    assert rn.rms_norm_scale(x.transpose(1, 2), denom, gamma, 1.0) is None
    assert rn.rms_norm_scale(x, torch.ones(1, 1, 8, device=DEVICE), gamma, 1.0) is None


# --------------------------------------------------------------------------- #
# Data movement
# --------------------------------------------------------------------------- #


def _dense_5d(shape, dtype: torch.dtype, channels_last: bool) -> torch.Tensor:
    tensor = torch.randn(shape, device=DEVICE, dtype=dtype)
    if channels_last:
        return tensor.contiguous(memory_format=torch.channels_last_3d)
    return tensor.contiguous()


def _reference_cat_pad(x: torch.Tensor, cache: torch.Tensor | None, padding) -> torch.Tensor:
    reference_padding = list(padding)
    if cache is not None:
        x = torch.cat([cache, x], dim=2)
        reference_padding[4] -= cache.shape[2]
    return F.pad(x, reference_padding)


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["contiguous", "channels_last", "frame_major"])
@pytest.mark.parametrize(
    "channels,frames,height,width,cache_frames,padding",
    [
        (96, 1, 10, 14, 0, (1, 1, 1, 1, 2, 0)),
        (96, 1, 10, 14, 1, (1, 1, 1, 1, 2, 0)),
        (96, 1, 10, 14, 2, (1, 1, 1, 1, 2, 0)),
        (64, 1, 10, 14, 2, (0, 0, 0, 0, 2, 0)),
        (48, 4, 10, 14, 2, (1, 1, 1, 1, 2, 0)),
        # Non-power-of-two channels and a ragged number of rows per program.
        (12, 3, 7, 9, 1, (1, 1, 1, 1, 2, 0)),
        # Width wider than one block so the in-kernel width loop runs.
        (8, 2, 3, 1300, 2, (1, 1, 1, 1, 2, 0)),
        # Cosmos3 stage-3 shape, scaled down in height.
        (256, 4, 8, 640, 2, (1, 1, 1, 1, 2, 0)),
    ],
)
def test_cat_pad_5d_is_bitwise_and_layout_exact(
    dtype, layout, channels, frames, height, width, cache_frames, padding
) -> None:
    torch.manual_seed(0)
    channels_last = layout == "channels_last"
    if layout == "frame_major":
        x = torch.randn((1, frames, channels, height, width), device=DEVICE, dtype=dtype).permute(0, 2, 1, 3, 4)
    else:
        x = _dense_5d((1, channels, frames, height, width), dtype, channels_last)
    cache = None
    if cache_frames:
        pad_height, pad_width = padding[2], padding[0]
        buffer = _dense_5d(
            (1, channels, cache_frames, height + 2 * pad_height, width + 2 * pad_width), dtype, channels_last
        )
        cache = buffer[:, :, :, pad_height : pad_height + height, pad_width : pad_width + width]

    reference = _reference_cat_pad(x, cache, padding)
    output = dm.cat_pad_5d(x, cache, padding)
    assert output is not None
    assert output.stride() == reference.stride()
    assert torch.equal(output, reference)

    pair = dm.cat_pad_5d(x, cache, padding, keep_cache_frames=CACHE_T)
    assert pair is not None
    output_with_cache, next_cache = pair
    assert torch.equal(output_with_cache, reference)
    pad_height, pad_width = padding[2], padding[0]
    keep_frames = min(CACHE_T, cache_frames + frames)  # like upstream, never the zero front padding
    expected_cache = reference[:, :, -keep_frames:, pad_height : pad_height + height, pad_width : pad_width + width]
    assert torch.equal(next_cache, expected_cache)
    assert next_cache.is_contiguous(memory_format=torch.channels_last_3d) is channels_last


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["contiguous", "frame_major"])
@pytest.mark.parametrize("cache_layout", ["contiguous", "channels_last"])
@pytest.mark.parametrize(
    "channels,frames,height,width,cache_frames",
    [
        (96, 1, 10, 14, 0),
        (96, 1, 10, 14, 2),
        (12, 3, 7, 9, 1),
        (8, 2, 3, 1300, 2),
        (256, 4, 8, 640, 2),
        (64, 4, 70, 70, 2),
    ],
)
def test_cat_pad_5d_assembles_channels_last_output_from_channels_first_input(
    dtype, layout, cache_layout, channels, frames, height, width, cache_frames
) -> None:
    """The conv_out path: channels-first activations, channels-last padded input, cache in the input layout."""
    torch.manual_seed(0)
    padding = (1, 1, 1, 1, 2, 0)
    if layout == "frame_major":
        x = torch.randn((1, frames, channels, height, width), device=DEVICE, dtype=dtype).permute(0, 2, 1, 3, 4)
    else:
        x = torch.randn((1, channels, frames, height, width), device=DEVICE, dtype=dtype)
    cache = None
    if cache_frames:
        cache = _dense_5d((1, channels, cache_frames, height, width), dtype, cache_layout == "channels_last")
    reference = _reference_cat_pad(x, cache, padding)

    output = dm.cat_pad_5d(x, cache, padding, channels_last_output=True)
    assert output is not None
    assert output.is_contiguous(memory_format=torch.channels_last_3d)
    assert torch.equal(output, reference)

    pair = dm.cat_pad_5d(x, cache, padding, keep_cache_frames=CACHE_T, channels_last_output=True)
    assert pair is not None
    output_with_cache, next_cache = pair
    assert output_with_cache.is_contiguous(memory_format=torch.channels_last_3d)
    assert torch.equal(output_with_cache, reference)
    keep_frames = min(CACHE_T, cache_frames + frames)
    assert next_cache.is_contiguous()  # follows x's layout, not the output's
    assert torch.equal(next_cache, reference[:, :, -keep_frames:, 1 : 1 + height, 1 : 1 + width])


@torch.no_grad()
@pytest.mark.parametrize("layout", ["contiguous", "frame_major"])
def test_conv_out_channels_last_verdict_is_recorded_and_exact(layout: str) -> None:
    torch.manual_seed(0)
    conv = WanCausalConv3d(64, 12, 3, padding=1).to(device=DEVICE, dtype=torch.bfloat16)
    if layout == "frame_major":
        chunk = torch.randn(1, 4, 64, 24, 40, device=DEVICE, dtype=torch.bfloat16).permute(0, 2, 1, 3, 4)
    else:
        chunk = torch.randn(1, 64, 4, 24, 40, device=DEVICE, dtype=torch.bfloat16)
    cache = torch.randn(1, 64, 2, 24, 40, device=DEVICE, dtype=torch.bfloat16)
    reference = WanCausalConv3d.forward(conv, chunk, cache)
    fast_cache = [cache.clone()]
    out = fp._run_conv_out_channels_last(conv, chunk, fast_cache, 0)
    verdicts = fp._CONV_OUT_LAYOUT_VERDICTS[conv]
    assert len(verdicts) == 1  # probed on a template before assembling
    if next(iter(verdicts.values())):
        assert out is not None and out.is_contiguous()
        assert _bits_equal(out, reference)
        assert torch.equal(fast_cache[0], torch.cat([cache, chunk], dim=2)[:, :, -CACHE_T:])
        assert fast_cache[0].is_contiguous()
    else:
        assert out is None  # declined before assembling: the standard path gets the untouched cache
        assert torch.equal(fast_cache[0], cache)
    again = fp._run_conv_out_channels_last(conv, chunk, [cache.clone()], 0)
    if next(iter(verdicts.values())):
        assert again is not None and _bits_equal(again, reference)
    else:
        assert again is None  # routed back to the standard path
    # Channels-last activations are not this path's business.
    assert (
        fp._run_conv_out_channels_last(conv, chunk.contiguous(memory_format=torch.channels_last_3d), [None], 0) is None
    )


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["contiguous", "channels_last", "frame_major"])
@pytest.mark.parametrize(
    "channels,frames,height,width,cache_frames,pad_front",
    [(96, 1, 10, 14, 0, 2), (96, 1, 10, 14, 1, 2), (96, 4, 10, 14, 2, 2), (12, 3, 7, 9, 2, 2), (256, 4, 8, 640, 2, 2)],
)
def test_cat_time_5d_is_bitwise_and_layout_exact(
    dtype, layout, channels, frames, height, width, cache_frames, pad_front
):
    torch.manual_seed(0)
    channels_last = layout == "channels_last"
    if layout == "frame_major":
        x = torch.randn((1, frames, channels, height, width), device=DEVICE, dtype=dtype).permute(0, 2, 1, 3, 4)
    else:
        x = _dense_5d((1, channels, frames, height, width), dtype, channels_last)
    cache = _dense_5d((1, channels, cache_frames, height, width), dtype, channels_last) if cache_frames else None

    parts = [torch.zeros_like(x[:, :, :1]).expand(-1, -1, pad_front - cache_frames, -1, -1)]
    if cache is not None:
        parts.append(cache)
    parts.append(x)
    reference = torch.cat(parts, dim=2)
    if channels_last:
        reference = reference.contiguous(memory_format=torch.channels_last_3d)
    else:
        reference = reference.contiguous()

    pair = dm.cat_time_5d(x, cache, pad_front, keep_cache_frames=CACHE_T)
    assert pair is not None
    assembled, next_cache = pair
    assert assembled.stride() == reference.stride()
    assert torch.equal(assembled, reference)
    assert torch.equal(next_cache, reference[:, :, -min(CACHE_T, cache_frames + frames) :])
    assert next_cache.is_contiguous(memory_format=torch.channels_last_3d) is channels_last
    assert torch.equal(dm.cat_time_5d(x, cache, pad_front), reference)


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("cache_frames", [0, 1, 2])
def test_input_assembly_keeps_aten_layout_for_1x1_activations(dtype: torch.dtype, cache_frames: int) -> None:
    """A contiguous ``(b, c, 1, 1, 1)`` tensor has ``stride(1) == 1`` but ATen lays it out channels-first."""
    torch.manual_seed(0)
    x = torch.randn(1, 16, 1, 1, 1, device=DEVICE, dtype=dtype)
    cache = torch.randn(1, 16, cache_frames, 1, 1, device=DEVICE, dtype=dtype) if cache_frames else None
    padding = (1, 1, 1, 1, 2, 0)
    reference = _reference_cat_pad(x, cache, padding)
    pair = dm.cat_pad_5d(x, cache, padding, keep_cache_frames=CACHE_T)
    assert pair is not None
    output, next_cache = pair
    assert output.stride() == reference.stride()
    assert torch.equal(output, reference)
    assert next_cache.is_contiguous()
    assert torch.equal(next_cache, reference[:, :, -min(CACHE_T, cache_frames + 1) :, 1:2, 1:2])

    temporal = _reference_cat_pad(x, cache, (0, 0, 0, 0, 2, 0))
    assembled = dm.cat_time_5d(x, cache, pad_front=2)
    assert assembled is not None
    assert assembled.stride() == temporal.stride()
    assert torch.equal(assembled, temporal)


@torch.no_grad()
@pytest.mark.parametrize("cache_frames", [0, 1, 2])
def test_cat_time_5d_exceeds_grid_y_limit(monkeypatch: pytest.MonkeyPatch, cache_frames: int) -> None:
    # Smaller blocks reproduce the large-plane launch failure without allocating
    # 4K feature maps. The final block is partial, exercising the plane boundary.
    monkeypatch.setattr(dm, "_PLANE_BLOCK", 32)
    batch, channels, frames, height, width = 2, 8, 1, 257, 1021
    plane_size = channels * height * width
    assert dm.triton.cdiv(plane_size, dm._PLANE_BLOCK) > 65_535
    assert plane_size % dm._PLANE_BLOCK != 0

    x = _dense_5d((batch, channels, frames, height, width), torch.bfloat16, True)
    cache = _dense_5d((batch, channels, cache_frames, height, width), x.dtype, True) if cache_frames else None
    parts = [torch.zeros_like(x).expand(-1, -1, 2 - cache_frames, -1, -1)]
    if cache is not None:
        parts.append(cache)
    parts.append(x)
    reference = torch.cat(parts, dim=2).contiguous(memory_format=torch.channels_last_3d)

    pair = dm.cat_time_5d(x, cache, pad_front=2, keep_cache_frames=CACHE_T)
    assert pair is not None
    assembled, next_cache = pair
    assert _bits_equal(assembled, reference)
    assert assembled.stride() == reference.stride()
    assert _bits_equal(next_cache, reference[:, :, -min(CACHE_T, cache_frames + frames) :])
    assert next_cache.is_contiguous(memory_format=torch.channels_last_3d)
    assert _bits_equal(dm.cat_time_5d(x, cache, pad_front=2), reference)


@torch.no_grad()
def test_cached_conv_spatial_padding_verdict_is_recorded_and_exact() -> None:
    torch.manual_seed(0)
    conv = WanCausalConv3d(64, 64, 3, padding=1).to(device=DEVICE, dtype=torch.bfloat16)
    for layout in (torch.contiguous_format, torch.channels_last_3d):
        if layout is torch.channels_last_3d:
            conv.to(memory_format=torch.channels_last_3d)
        chunk = torch.randn(1, 64, 4, 24, 40, device=DEVICE, dtype=torch.bfloat16).contiguous(memory_format=layout)
        cache = torch.randn(1, 64, 2, 24, 40, device=DEVICE, dtype=torch.bfloat16).contiguous(memory_format=layout)
        reference_cache = [cache.clone()]
        reference = WanCausalConv3d.forward(conv, chunk, cache)  # upstream pre-padded path
        fast_cache = [cache.clone()]
        out = fp._run_cached_causal_conv(conv, chunk, fast_cache, 0)
        verdicts = fp._SPATIAL_PAD_VERDICTS[conv]
        assert len(verdicts) >= 1
        assert _bits_equal(out, reference)  # exact whichever path the verdict selected
        again = fp._run_cached_causal_conv(conv, chunk, [cache.clone()], 0)
        assert _bits_equal(again, reference)
        assert torch.equal(fast_cache[0], torch.cat([cache, chunk], dim=2)[:, :, -CACHE_T:])
        del reference_cache


@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last_3d])
@pytest.mark.parametrize("history", [0, 1, 2])
def test_causal_conv_forward_spatial_padding_is_exact(dtype: torch.dtype, layout, history: int) -> None:
    """Normally called (e.g. hooked) convolutions use the verified cuDNN padding path too."""
    torch.manual_seed(0)
    conv = WanCausalConv3d(64, 64, 3, padding=1).to(device=DEVICE, dtype=dtype)
    conv.to(memory_format=layout)
    x = torch.randn(1, 64, 4, 24, 40, device=DEVICE, dtype=dtype).contiguous(memory_format=layout)
    cache = (
        torch.randn(1, 64, history, 24, 40, device=DEVICE, dtype=dtype).contiguous(memory_format=layout)
        if history
        else None
    )
    expected = WanCausalConv3d.forward(conv, x, cache)
    for _ in range(2):  # The verifying call, then the cached verdict.
        actual = fp.causal_conv_forward(conv, x, cache)
        assert _same_dense_strides(actual, expected)
        assert _bits_equal(actual, expected)
    assert len(fp._SPATIAL_PAD_VERDICTS[conv]) == 1


@torch.no_grad()
@pytest.mark.parametrize(("dtype", "size"), [(torch.bfloat16, 4), (torch.float16, 2)])
def test_cached_conv_padding_is_exact_after_warmup(dtype: torch.dtype, size: int) -> None:
    """On SM90, cuDNN 9.24 can agree on all eight Gaussian probes but differ on a later window."""
    conv = WanCausalConv3d(32, 32, 3, padding=1).to(device=DEVICE, dtype=dtype)
    generator = torch.Generator(device=DEVICE).manual_seed(9)
    conv.weight.normal_(0, conv.weight[0].numel() ** -0.5, generator=generator)
    conv.bias.zero_()
    frames = torch.empty(1, 32, 3, size, size, device=DEVICE, dtype=dtype).normal_(generator=generator)
    history, current = frames[:, :, :2].contiguous(), frames[:, :, 2:].contiguous()
    fp._run_cached_causal_conv(conv, torch.zeros_like(current), [torch.zeros_like(history)], 0)

    expected = WanCausalConv3d.forward(conv, current, history)
    cache = [history.clone()]
    actual = fp._run_cached_causal_conv(conv, current, cache, 0)
    assert _bits_equal(actual, expected)
    assert _bits_equal(cache[0], frames[:, :, -CACHE_T:])


@torch.no_grad()
@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("path", ["spatial_padding", "conv_out_layout"])
@pytest.mark.parametrize("degenerate", ["input", "weight"])
def test_conv_verdicts_hold_after_degenerate_first_call(dtype: torch.dtype, path: str, degenerate: str) -> None:
    """Zero activations or weights on the first call must not validate a kernel for later data.

    Any two kernels agree on them; on GPUs where cuDNN picks a different
    kernel for the fast formulation (e.g. the RTX 5090), a verdict taken from
    the first call alone returned different bytes for the second one.
    """
    torch.manual_seed(0)
    conv = WanCausalConv3d(160, 160, 3, padding=1).to(device=DEVICE, dtype=dtype)
    x = torch.randn(1, 160, 4, 8, 8, device=DEVICE, dtype=dtype)
    trained = conv.weight.clone()
    if degenerate == "weight":
        conv.weight.zero_()
    first = torch.zeros_like(x) if degenerate == "input" else x

    def run(chunk: torch.Tensor) -> torch.Tensor:
        if path == "conv_out_layout":
            out = fp._run_conv_out_channels_last(conv, chunk, [None], 0)
            if out is not None:
                return out
        return fp._run_cached_causal_conv(conv, chunk, [None], 0)

    run(first)
    conv.weight.copy_(trained)  # An in-place update keeps the verdict key.
    assert _bits_equal(run(x), WanCausalConv3d.forward(conv, x))


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("main_layout", ["contiguous", "channels_last", "frame_major"])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize(
    "in_channels,out_channels,frames,height,width,factor_temporal,factor_spatial,drop_first",
    [
        # Cosmos3 / Wan2.2 block shapes: repeats 8 (same channels), 4 (halved), 2 (spatial only, halved).
        (128, 64, 1, 10, 14, 2, 2, False),
        (128, 64, 1, 10, 14, 2, 2, True),
        (64, 32, 2, 10, 14, 1, 2, False),
        (64, 64, 4, 10, 14, 1, 2, False),
        # More output than input channels (repeats 8 with a 2x channel increase) and a 4x spatial factor.
        (32, 64, 2, 10, 14, 1, 2, False),
        (16, 16, 1, 5, 6, 1, 4, False),
        # Odd sizes and a row wider than one column block.
        (12, 12, 3, 7, 9, 2, 2, True),
        (8, 8, 1, 3, 700, 1, 2, False),
    ],
)
def test_dup_up3d_add_is_bitwise_and_layout_exact(
    dtype,
    main_layout,
    with_bias,
    in_channels,
    out_channels,
    frames,
    height,
    width,
    factor_temporal,
    factor_spatial,
    drop_first,
) -> None:
    torch.manual_seed(0)
    repeats = out_channels * factor_temporal * factor_spatial * factor_spatial // in_channels
    source = _dense_5d((1, in_channels, frames, height, width), dtype, main_layout == "channels_last")
    if main_layout == "frame_major":
        # The previous block's output is frame-major too in the lossless level.
        source = torch.randn((1, frames, in_channels, height, width), device=DEVICE, dtype=dtype)
        source = source.permute(0, 2, 1, 3, 4)
    out_frames = frames * factor_temporal - (factor_temporal - 1 if drop_first else 0)
    shape = (1, out_channels, out_frames, height * factor_spatial, width * factor_spatial)
    if main_layout == "channels_last":
        main = _dense_5d(shape, dtype, True)
    elif main_layout == "frame_major":
        main = torch.randn((shape[0], shape[2], shape[1], shape[3], shape[4]), device=DEVICE, dtype=dtype)
        main = main.permute(0, 2, 1, 3, 4)
    else:
        main = _dense_5d(shape, dtype, False)

    shortcut = source.repeat_interleave(repeats, dim=1)
    shortcut = shortcut.view(1, out_channels, factor_temporal, factor_spatial, factor_spatial, frames, height, width)
    shortcut = shortcut.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
    shortcut = shortcut.view(shape[0], shape[1], frames * factor_temporal, shape[3], shape[4])
    if drop_first:
        shortcut = shortcut[:, :, factor_temporal - 1 :]
    bias = None
    biased_main = main
    if with_bias:
        bias = (torch.randn(out_channels, device=DEVICE) * 0.1).to(dtype)
        biased_main = main.clone()
        biased_main.add_(bias.view(1, -1, 1, 1, 1))  # ATen's conv bias add
    reference = biased_main + shortcut

    output = dm.dup_up3d_add(main, source, factor_temporal, factor_spatial, repeats, drop_first, main_bias=bias)
    assert output is not None
    assert _same_dense_strides(output, reference)
    assert torch.equal(output, reference)


def test_dup_up3d_add_declines_unsupported_cases() -> None:
    main = torch.randn(1, 8, 2, 10, 14, device=DEVICE, dtype=torch.bfloat16)
    source = torch.randn(1, 32, 2, 5, 7, device=DEVICE, dtype=torch.bfloat16)
    # repeats (1) below the spatial factor: the source channel would change along a row.
    assert dm.dup_up3d_add(main, source, 1, 2, 1, False) is None
    source = torch.randn(1, 8, 2, 5, 7, device=DEVICE, dtype=torch.bfloat16)
    assert dm.dup_up3d_add(main, source, 1, 2, 4, False) is not None
    # Mixed layouts, wrong bias shape, wrong main shape.
    assert dm.dup_up3d_add(main.contiguous(memory_format=torch.channels_last_3d), source, 1, 2, 4, False) is None
    assert dm.dup_up3d_add(main, source, 1, 2, 4, False, main_bias=torch.ones(7, device=DEVICE)) is None
    assert dm.dup_up3d_add(main[:, :, :1], source, 1, 2, 4, False) is None


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["contiguous", "channels_last", "frame_major"])
@pytest.mark.parametrize(
    "frames,channels,height,width",
    [
        (1, 96, 10, 14),
        (4, 64, 10, 14),
        # Non-power-of-two channels and ragged rows/columns for every block size.
        (3, 12, 7, 9),
        # Width wider than one column block so the in-kernel loop runs.
        (2, 8, 3, 1300),
        # Cosmos3 720p stage-3 input, scaled down in height.
        (4, 256, 8, 640),
        # Channels equal to and above the channels-last block: in-kernel channel loop.
        (2, 1024, 5, 160),
        (1, 1100, 3, 20),
    ],
)
def test_upsample_nearest_2x_is_bitwise_and_layout_exact(dtype, layout, frames, channels, height, width) -> None:
    torch.manual_seed(0)
    if layout == "frame_major":
        # The strided ``(t, c, h, w)`` view ``WanResample`` hands the upsampler in the lossless level.
        x = fp._merge_batch_and_frames(torch.randn((1, channels, frames, height, width), device=DEVICE, dtype=dtype))
        assert frames == 1 or not x.is_contiguous()
    elif layout == "channels_last":
        x = torch.randn((frames, channels, height, width), device=DEVICE, dtype=dtype)
        x = x.contiguous(memory_format=torch.channels_last)
    else:
        x = torch.randn((frames, channels, height, width), device=DEVICE, dtype=dtype)
    for mode in ("nearest-exact", "nearest"):
        reference = F.interpolate(x, scale_factor=(2.0, 2.0), mode=mode)
        output = up.upsample_nearest_2x(x)
        assert output is not None
        assert output.stride() == reference.stride()
        assert torch.equal(output, reference)


def test_upsample_nearest_2x_declines_unsupported_inputs() -> None:
    x = torch.randn(2, 8, 6, 10, device=DEVICE, dtype=torch.bfloat16)
    assert up.upsample_nearest_2x(x) is not None
    assert up.upsample_nearest_2x(x.cpu()) is None
    assert up.upsample_nearest_2x(x.unsqueeze(2)) is None
    assert up.upsample_nearest_2x(x.transpose(2, 3)) is None
    assert up.upsample_nearest_2x(x[..., ::2]) is None
    assert up.upsample_nearest_2x(x.double()) is None


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_upsample_nearest_2x_follows_aten_layout_for_ambiguous_strides(dtype: torch.dtype) -> None:
    """Channels-last contiguous strides that ATen treats as channels-first must not produce NHWC output."""
    torch.manual_seed(0)
    frame = torch.randn(1, 16, 1, 6, 10, device=DEVICE, dtype=dtype).contiguous(memory_format=torch.channels_last_3d)
    # Upstream's merge of one channels-last frame: the size-1 batch keeps a
    # non-canonical stride, and ``F.interpolate`` writes NCHW for it.
    merged = frame.permute(0, 2, 1, 3, 4).reshape(1, 16, 6, 10)
    assert merged.is_contiguous(memory_format=torch.channels_last)
    assert F.interpolate(merged, scale_factor=(2.0, 2.0), mode="nearest-exact").is_contiguous()
    assert up.upsample_nearest_2x(merged) is None

    single_pixels = torch.randn(3, 16, 1, 1, device=DEVICE, dtype=dtype)
    for x in (single_pixels, single_pixels.contiguous(memory_format=torch.channels_last)):
        reference = F.interpolate(x, scale_factor=(2.0, 2.0), mode="nearest-exact")
        output = up.upsample_nearest_2x(x)
        assert output is not None
        assert output.stride() == reference.stride()
        assert torch.equal(output, reference)


@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_upsample_forward_matches_wan_upsample(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 64, 10, 14, device=DEVICE, dtype=dtype)
    for layout in (torch.contiguous_format, torch.channels_last):
        x = x.contiguous(memory_format=layout)
        module = WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact")
        expected = WanUpsample.forward(module, x)
        actual = fp.upsample_forward(module, x)
        assert actual.stride() == expected.stride()
        assert torch.equal(actual, expected)
        # Anything but a nearest 2x upsample takes the reference path.
        other = WanUpsample(scale_factor=(3.0, 3.0), mode="nearest-exact")
        assert torch.equal(fp.upsample_forward(other, x), WanUpsample.forward(other, x))


@_LOSSLESS_DEFERS_CONV_BIAS
@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("mode", ["upsample2d", "upsample3d"])
def test_resample_forward_can_leave_conv_bias_pending(dtype: torch.dtype, mode: str) -> None:
    torch.manual_seed(0)
    resample = WanResample(32, mode=mode).eval().to(device=DEVICE, dtype=dtype)
    setattr(resample, fp.CFG_ATTR, fp.FastPathConfig())
    x = torch.randn(1, 32, 2, 10, 14, device=DEVICE, dtype=dtype)
    cache = [torch.randn(1, 32, 2, 10, 14, device=DEVICE, dtype=dtype)] if mode == "upsample3d" else [None]
    expected = WanResample.forward(
        resample, x, feat_cache=[c.clone() if c is not None else None for c in cache], feat_idx=[0]
    )
    out, bias = fp.resample_forward(
        resample, x, [c.clone() if c is not None else None for c in cache], [0], return_bias=True
    )
    assert bias is resample.resample[1].bias
    assert out.stride() == expected.stride()
    assert _bits_equal(out + bias.view(1, -1, 1, 1, 1), expected)
    plain = fp.resample_forward(resample, x, [c.clone() if c is not None else None for c in cache], [0])
    assert _bits_equal(plain, expected)


@_LOSSLESS_DEFERS_CONV_BIAS
@torch.no_grad()
@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("force_prepad", [False, True])
def test_cached_conv_deferred_bias_matches_autocast(dtype: torch.dtype, force_prepad: bool, monkeypatch) -> None:
    """FP32 parameters and inputs must defer the bias in the convolution's output dtype."""
    torch.manual_seed(8)
    conv = WanCausalConv3d(32, 32, 3, padding=1).to(DEVICE).eval()
    conv.bias.copy_(torch.randn_like(conv.bias))
    if force_prepad:
        monkeypatch.setattr(dm, "cat_time_5d", lambda *args, **kwargs: None)
    cache = [None]
    with torch.autocast(DEVICE, dtype=dtype):
        for _ in range(2):
            x = torch.randn(1, 32, 2, 6, 10, device=DEVICE)
            expected = conv(x, cache[0])
            out, bias = fp._run_cached_causal_conv(conv, x, cache, 0, return_bias=True)
            assert out.dtype == dtype and bias is not None and bias.dtype == dtype
            actual = dm.add_bias_residual(out, bias, torch.zeros_like(out), None)
            assert actual is not None
            assert _bits_equal(actual.contiguous(), expected.contiguous())


@_XPU_CI
@torch.no_grad()
@pytest.mark.skipif(DEVICE not in ("xpu", "musa"), reason="XPU and MUSA add the conv bias inside the fp32 accumulator")
@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("force_prepad", [False, True])
def test_xpu_lossless_keeps_conv_bias_in_the_conv(dtype: torch.dtype, force_prepad: bool, monkeypatch) -> None:
    """A lossless cached conv asked for its bias keeps it in the convolution and returns ``None``."""
    torch.manual_seed(8)
    conv = WanCausalConv3d(32, 32, 3, padding=1).to(DEVICE).eval()
    conv.bias.copy_(torch.randn_like(conv.bias))
    setattr(conv, fp.CFG_ATTR, fp.FastPathConfig())
    if force_prepad:
        monkeypatch.setattr(dm, "cat_time_5d", lambda *args, **kwargs: None)
    cache = [None]
    with torch.autocast(DEVICE, dtype=dtype):
        for _ in range(2):
            x = torch.randn(1, 32, 2, 6, 10, device=DEVICE)
            expected = conv(x, cache[0])
            out, bias = fp._run_cached_causal_conv(conv, x, cache, 0, return_bias=True)
            assert bias is None
            assert _bits_equal(out.contiguous(), expected.contiguous())


@torch.no_grad()
@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("channels_last", [False, True])
def test_residual_block_deferred_bias_matches_autocast(dtype: torch.dtype, channels_last: bool) -> None:
    """Exercise conv1/conv2 and a non-identity shortcut with FP32 weights under autocast."""
    torch.manual_seed(8)
    block = WanResidualBlock(32, 64, dropout=0.0).to(DEVICE).eval()
    for conv in (block.conv1, block.conv2, block.conv_shortcut):
        conv.bias.copy_(torch.randn_like(conv.bias))
        if channels_last:
            conv.to(memory_format=torch.channels_last_3d)
    x = torch.randn(1, 32, 2, 6, 10, device=DEVICE)
    with torch.autocast(DEVICE, dtype=dtype):
        expected = block(x, feat_cache=[None, None], feat_idx=[0])
        setattr(block, fp.CFG_ATTR, fp.FastPathConfig(channels_last=channels_last))
        actual = fp.residual_block_forward(block, x, feat_cache=[None, None], feat_idx=[0])
    assert actual.dtype == expected.dtype == dtype
    assert _bits_equal(actual.contiguous(), expected.contiguous())


@_LOSSLESS_DEFERS_CONV_BIAS
@torch.no_grad()
@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("mode", ["upsample2d", "upsample3d"])
def test_resample_deferred_bias_matches_autocast(dtype: torch.dtype, mode: str) -> None:
    """The upsampler's FP32 bias must be rounded before its deferred addition."""
    torch.manual_seed(8)
    resample = WanResample(32, mode=mode).to(DEVICE).eval()
    resample.resample[1].bias.copy_(torch.randn_like(resample.resample[1].bias))
    reference_cache = [None]
    candidate_cache = [None]
    with torch.autocast(DEVICE, dtype=dtype):
        for _ in range(2):
            x = torch.randn(1, 32, 1, 6, 10, device=DEVICE)
            expected = resample(x, feat_cache=reference_cache, feat_idx=[0])
            out, bias = fp.resample_forward(resample, x, candidate_cache, [0], return_bias=True)
            assert out.dtype == dtype and bias is not None and bias.dtype == dtype
            actual = out + bias.view(1, -1, 1, 1, 1)
            assert _bits_equal(actual.contiguous(), expected.contiguous())


@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("with_bias_x", [True, False])
@pytest.mark.parametrize("with_bias_h", [True, False])
def test_add_bias_residual_matches_aten_rounding(dtype: torch.dtype, with_bias_x: bool, with_bias_h: bool) -> None:
    torch.manual_seed(0)
    shape = (1, 256, 4, 45, 80)
    x = torch.randn(shape, device=DEVICE).to(dtype)
    h = torch.randn(shape, device=DEVICE).to(dtype)
    bias_x = torch.randn(256, device=DEVICE).to(dtype) if with_bias_x else None
    bias_h = torch.randn(256, device=DEVICE).to(dtype) if with_bias_h else None
    expected_x = x.clone()
    expected_h = h.clone()
    if bias_x is not None:
        expected_x.add_(bias_x.view(1, -1, 1, 1, 1))
    if bias_h is not None:
        expected_h.add_(bias_h.view(1, -1, 1, 1, 1))
    expected = expected_x + expected_h
    actual = dm.add_bias_residual(x, bias_x, h, bias_h)
    assert actual is not None
    assert actual.stride() == expected.stride()
    assert _bits_equal(actual, expected)
    x_cl = x.contiguous(memory_format=torch.channels_last_3d)
    h_cl = h.contiguous(memory_format=torch.channels_last_3d)
    actual_cl = dm.add_bias_residual(x_cl, bias_x, h_cl, bias_h)
    assert actual_cl is not None and actual_cl.is_contiguous(memory_format=torch.channels_last_3d)
    assert _bits_equal(actual_cl.contiguous(), expected)
    assert dm.add_bias_residual(x_cl, bias_x, h, bias_h) is None
    assert dm.add_bias_residual(x.permute(0, 2, 1, 3, 4).contiguous().permute(0, 2, 1, 3, 4), bias_x, h, bias_h) is None


@torch.no_grad()
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("temporal_only", [False, True])
@pytest.mark.parametrize("start", [None, "Rep"])
def test_cached_conv_chunk_loop_matches_reference_including_mixed_paths(
    monkeypatch, channels_last: bool, temporal_only: bool, start
) -> None:
    torch.manual_seed(0)
    channels = 64
    if temporal_only:
        conv = WanCausalConv3d(channels, 2 * channels, (3, 1, 1), padding=(1, 0, 0))
    else:
        conv = WanCausalConv3d(channels, channels, 3, padding=1)
    conv = conv.to(device=DEVICE, dtype=torch.float32)
    chunks = [_dense_5d((1, channels, 1, 10, 14), torch.float32, channels_last) for _ in range(4)]

    decline = lambda *a, **k: None  # noqa: E731
    original_time, original_pad = fp.dm.cat_time_5d, fp.dm.cat_pad_5d

    def run(mode: list[str]):
        cache = [start]
        outputs = []
        for chunk, m in zip(chunks, mode, strict=True):
            monkeypatch.setattr(fp.dm, "cat_time_5d", decline if m in ("reference", "padded") else original_time)
            monkeypatch.setattr(fp.dm, "cat_pad_5d", decline if m == "reference" else original_pad)
            outputs.append(fp._run_cached_causal_conv(conv, chunk, cache, 0))
        monkeypatch.setattr(fp.dm, "cat_time_5d", original_time)
        monkeypatch.setattr(fp.dm, "cat_pad_5d", original_pad)
        return outputs

    reference = run(["reference"] * 4)
    for pattern in (
        ["time"] * 4,
        ["padded"] * 4,
        ["time", "reference", "padded", "time"],
        ["reference", "padded", "time", "reference"],
    ):
        fused = run(pattern)
        for out, ref in zip(fused, reference, strict=True):
            assert torch.equal(out, ref), pattern


def _first_frame_test_conv(dtype: torch.dtype, **kwargs) -> WanCausalConv3d:
    options = dict(kernel_size=3, padding=1)
    options.update(kwargs)
    conv = WanCausalConv3d(16, 32, **options).eval().to(device=DEVICE, dtype=dtype)
    conv.to(memory_format=torch.channels_last_3d)
    setattr(conv, fp.CFG_ATTR, fp.FastPathConfig(channels_last=True))
    return conv


@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("temporal_only", [False, True])
@pytest.mark.parametrize("start", [None, "Rep"])
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_first_frame_conv2d_preserves_following_cached_frame(dtype, temporal_only, start, monkeypatch) -> None:
    torch.manual_seed(19)
    kwargs = dict(kernel_size=(3, 1, 1), padding=(1, 0, 0)) if temporal_only else {}
    conv = _first_frame_test_conv(dtype, **kwargs)
    chunks = [_dense_5d((2, 16, 1, 7, 11), dtype, True) for _ in range(2)]
    calls = []
    original = fp._first_frame_conv2d

    def spy(*args):
        pair = original(*args)
        calls.append(pair is not None)
        return pair

    monkeypatch.setattr(fp, "_first_frame_conv2d", spy)
    cache = [start]
    reference_cache = None
    # Disable TF32 so the FP32 comparison isolates Conv2d/Conv3d accumulation.
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        for index, chunk in enumerate(chunks):
            expected = WanCausalConv3d.forward(conv, chunk, reference_cache)
            actual = fp._run_cached_causal_conv(conv, chunk, cache, 0)
            assert actual.is_contiguous(memory_format=torch.channels_last_3d)
            tol = dict(rtol=1e-4, atol=1e-5) if dtype is torch.float32 else dict(rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(actual, expected, **tol)
            previous = torch.zeros_like(chunk) if index == 0 else chunks[index - 1]
            # Like upstream, the cache never holds the zero front padding; the next call pads it again.
            assert _bits_equal(cache[0], chunk if index == 0 else torch.cat([previous, chunk], dim=2))
            assert cache[0].is_contiguous(memory_format=torch.channels_last_3d)
            reference_cache = chunk.clone() if index == 0 and start is None else torch.cat([previous, chunk], dim=2)
    assert calls == [True], "A later T=1 chunk with history must retain the temporal convolution"


@torch.no_grad()
@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("with_bias", [False, True])
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_first_frame_conv2d_deferred_bias_matches_autocast(dtype, with_bias) -> None:
    torch.manual_seed(20)
    conv = _first_frame_test_conv(torch.float32)
    if with_bias:
        conv.bias.copy_(torch.randn_like(conv.bias))
    else:
        conv.register_parameter("bias", None)
    x = _dense_5d((1, 16, 1, 7, 11), torch.float32, True)
    cache = [None]
    with torch.autocast(DEVICE, dtype=dtype):
        expected = WanCausalConv3d.forward(conv, x)
        out, bias = fp._run_cached_causal_conv(conv, x, cache, 0, return_bias=True)
        assert out.dtype == expected.dtype == dtype
        if with_bias:
            assert bias is not None and bias.dtype == dtype
            assert _bits_equal(bias, conv.bias.to(dtype))
            out = out + bias.view(1, -1, 1, 1, 1)
        else:
            assert bias is None
    assert isinstance(cache[0], torch.Tensor)
    assert cache[0].dtype == x.dtype, "Autocast must not round the temporal cache"
    assert _bits_equal(cache[0], x)
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)


@torch.no_grad()
@pytest.mark.parametrize(
    "case,kwargs",
    [
        ("lossless", {}),
        ("multiframe", {}),
        ("kernel", dict(kernel_size=(3, 5, 5), padding=(1, 2, 2))),
        ("stride", dict(stride=(1, 2, 2))),
        ("dilation", dict(padding=(1, 2, 2))),
        ("groups", {}),
        ("temporal_padding", dict(padding=(2, 1, 1))),
    ],
)
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_first_frame_conv2d_declines_unsupported_calls(case, kwargs) -> None:
    conv = _first_frame_test_conv(torch.float32, **kwargs)
    if case == "lossless":
        setattr(conv, fp.CFG_ATTR, fp.FastPathConfig())
    elif case == "dilation":
        conv.dilation = (1, 2, 2)
    elif case == "groups":
        conv.groups = 2
        conv.weight = nn.Parameter(conv.weight[:, :8].contiguous(memory_format=torch.channels_last_3d))
    x = _dense_5d((1, 16, 2 if case == "multiframe" else 1, 7, 11), torch.float32, True)
    assert fp._first_frame_conv2d(conv, x, conv.bias) is None
    expected = WanCausalConv3d.forward(conv, x)
    actual = fp._run_cached_causal_conv(conv, x, [None], 0)
    assert _bits_equal(actual, expected), "Declined inputs must keep the existing exact fallback"


@torch.no_grad()
@pytest.mark.parametrize("attribute,value", [("padding_mode", "reflect"), ("padding", (0, 1, 1))])
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_first_frame_conv2d_declines_nonzero_native_padding(attribute, value) -> None:
    conv = _first_frame_test_conv(torch.float32)
    setattr(conv, attribute, value)
    x = _dense_5d((1, 16, 1, 7, 11), torch.float32, True)
    assert fp._first_frame_conv2d(conv, x, conv.bias) is None


@torch.no_grad()
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_first_frame_conv2d_uses_reloaded_weights() -> None:
    torch.manual_seed(21)
    conv = _first_frame_test_conv(torch.bfloat16)
    x = _dense_5d((1, 16, 1, 7, 11), torch.bfloat16, True)
    before = fp._run_cached_causal_conv(conv, x, [None], 0)
    replacement = {name: -value.clone() for name, value in conv.state_dict().items()}
    conv.load_state_dict(replacement)
    after = fp._run_cached_causal_conv(conv, x, [None], 0)
    expected = WanCausalConv3d.forward(conv, x)
    assert not torch.equal(before, after)
    torch.testing.assert_close(after, expected, rtol=2e-2, atol=2e-2)


# --------------------------------------------------------------------------- #
# Whole decoder
# --------------------------------------------------------------------------- #

TINY_RESIDUAL = dict(
    base_dim=8,
    decoder_base_dim=16,
    z_dim=8,
    dim_mult=[1, 2, 4, 4],
    num_res_blocks=2,
    temperal_downsample=[False, True, True],
    is_residual=True,
    patch_size=2,
    in_channels=12,
    out_channels=12,
)
TINY_WAN21 = dict(base_dim=8, z_dim=4, dim_mult=[1, 2], num_res_blocks=1, temperal_downsample=[False, True])


def _build_pair(config: dict, dtype: torch.dtype):
    torch.manual_seed(0)
    reference = AutoencoderKLWan(**config).eval().to(device=DEVICE, dtype=dtype)
    candidate = AutoencoderKLWan(**config).eval().to(device=DEVICE, dtype=dtype)
    candidate.load_state_dict(reference.state_dict())
    return reference, candidate


@_XPU_CI
@torch.no_grad()
@pytest.mark.parametrize("config", [TINY_RESIDUAL, TINY_WAN21], ids=["residual_patch2", "wan21"])
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("frames", [1, 2, 5])
def test_lossless_decoder_is_bitwise_exact_on_cuda(config: dict, dtype: torch.dtype, frames: int) -> None:
    reference, candidate = _build_pair(config, dtype)
    report = install_wan_vae_fastpath(candidate, level="lossless")
    assert report.installed, report
    torch.manual_seed(1)
    latents = torch.randn(1, config["z_dim"], frames, 6, 10, device=DEVICE).to(dtype)
    autocast = dtype is not torch.float32
    with torch.autocast(DEVICE, dtype=dtype, enabled=autocast):
        expected = reference.decode(latents, return_dict=False)[0]
        actual = candidate.decode(latents, return_dict=False)[0]
    assert actual.stride() == expected.stride()
    assert _bits_equal(actual, expected)


@torch.no_grad()
@pytest.mark.parametrize("config", [TINY_RESIDUAL, TINY_WAN21], ids=["residual_patch2", "wan21"])
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("frames", [1, 3])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("latents_kind", ["channels_last_3d", "1x1"])
def test_lossless_decoder_is_bitwise_exact_for_channels_last_and_1x1_latents(
    config: dict, dtype: torch.dtype, frames: int, batch: int, latents_kind: str
) -> None:
    """Both make activations pass channels-last stride checks where upstream may be channels-first.

    Channels-last latents come e.g. from a channels_last encoder; for a single
    batch element upstream's upsampler reshapes return to channels-first, for
    larger batches they stay channels-last. With 1x1 latents every contiguous
    activation also passes ``is_contiguous(channels_last_3d)``.
    """
    reference, candidate = _build_pair(config, dtype)
    report = install_wan_vae_fastpath(candidate, level="lossless")
    assert report.installed, report
    torch.manual_seed(1)
    height, width = (1, 1) if latents_kind == "1x1" else (6, 10)
    latents = torch.randn(batch, config["z_dim"], frames, height, width, device=DEVICE).to(dtype)
    if latents_kind == "channels_last_3d":
        latents = latents.contiguous(memory_format=torch.channels_last_3d)
    autocast = dtype is not torch.float32
    # For a single spatial position the (unpatched) attention block hands SDPA a
    # query with sequence stride 1, which the fp32 memory-efficient kernel rejects
    # for the reference too ("query is not correctly aligned (strideM)").
    with torch.autocast(DEVICE, dtype=dtype, enabled=autocast), sdpa_kernel(SDPBackend.MATH):
        expected = reference.decode(latents, return_dict=False)[0]
        actual = candidate.decode(latents, return_dict=False)[0]
    assert actual.stride() == expected.stride()
    assert _bits_equal(actual, expected)


@torch.no_grad()
@pytest.mark.parametrize("scope", ["global", "module"])
def test_forward_hooks_registered_after_install_see_every_decoder_module_call(
    monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    assembled: list[bool] = []
    for name in ("cat_time_5d", "cat_pad_5d"):

        def counted(*args, _original=getattr(dm, name), **kwargs):
            result = _original(*args, **kwargs)
            assembled.append(result is not None)
            return result

        monkeypatch.setattr(dm, name, counted)
    reference, candidate = _build_pair(TINY_RESIDUAL, torch.bfloat16)
    assert install_wan_vae_fastpath(candidate, level="lossless").installed
    torch.manual_seed(1)
    latents = torch.randn(1, TINY_RESIDUAL["z_dim"], 3, 6, 10, device=DEVICE, dtype=torch.bfloat16)
    calls: list[str] = []

    def run(vae: AutoencoderKLWan) -> tuple[torch.Tensor, list[str]]:
        names = {module: name for name, module in vae.named_modules()}

        def record(module: nn.Module, _args, output):
            calls.append(names[module])
            # Changing outputs also makes a skipped dispatch visible in the result.
            return output + 1 if type(module) is WanCausalConv3d else output

        def mutate(_module: nn.Module, args) -> None:
            args[0].add_(0.125)

        calls.clear()
        if scope == "global":
            handles = [nn.modules.module.register_module_forward_hook(record)]
        else:
            handles = [module.register_forward_hook(record) for module in vae.modules()]
            # Upstream's shortcut clone must survive an in-place input mutation.
            handles.append(vae.decoder.up_blocks[0].resnets[0].register_forward_pre_hook(mutate))
        try:
            output = vae.decode(latents, return_dict=False)[0]
        finally:
            for handle in handles:
                handle.remove()
        return output, list(calls)

    expected, expected_calls = run(reference)
    actual, actual_calls = run(candidate)
    assert actual_calls == expected_calls
    assert _bits_equal(actual, expected)
    # Hooked convolutions still assemble their inputs in their own optimized forward.
    assert any(assembled)


@_XPU_CI
@torch.no_grad()
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_omni_wan_vae_decode_is_bitwise_exact_on_cuda(dtype: torch.dtype) -> None:
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import OmniAutoencoderKLWan

    torch.manual_seed(0)
    reference = AutoencoderKLWan(**TINY_RESIDUAL).eval().to(device=DEVICE, dtype=dtype)
    candidate = OmniAutoencoderKLWan(**TINY_RESIDUAL).eval().to(device=DEVICE, dtype=dtype)
    candidate.load_state_dict(reference.state_dict())
    install_wan_vae_fastpath(candidate)
    latents = torch.randn(1, TINY_RESIDUAL["z_dim"], 5, 6, 10, device=DEVICE).to(dtype)
    with torch.autocast(DEVICE, dtype=dtype, enabled=dtype is not torch.float32):
        expected = reference.decode(latents, return_dict=False)[0]
    actual = candidate.decode(latents, return_dict=False)[0]  # applies its own autocast context
    assert actual.stride() == expected.stride()
    assert _bits_equal(actual, expected)


@_XPU_CI
@torch.no_grad()
@pytest.mark.parametrize(
    ("dtype", "allow_tf32", "tolerance"),
    [
        # bf16: channels-last conv algorithms round differently than the
        # NCDHW reference, and the gap is bounded by the bf16 grid rather
        # than by the fastpath. One representable step at magnitude [4, 8)
        # is already 3.125e-2, which is what the old 3e-2 threshold tripped
        # on (issue #8841). Measured max_abs_diff: 0.0196 / PSNR 56.8 dB on
        # L20X (Ada, 5 seeds), 0.03125 / PSNR 52.3 dB (one step at [4, 8))
        # on the L4 CI, passing on GB200. 4e-2 covers one bf16 step at
        # [4, 8) with headroom; the PSNR floor catches drift beyond
        # isolated rounding steps.
        pytest.param(torch.bfloat16, True, 4e-2, id="bf16"),
        # With TF32 disabled the only difference is cuDNN's channels-last algorithm
        # choice and the norm kernel's reduction order.
        pytest.param(torch.float32, False, 2e-4, id="fp32"),
        # PyTorch's default allows cuDNN to run fp32 convolutions in TF32; the
        # channels-last algorithms use it while the NCDHW reference may not, so
        # the deviation is dominated by TF32's 10-bit mantissa.
        pytest.param(torch.float32, True, 1e-2, id="fp32-tf32"),
    ],
)
def test_channels_last_decoder_keeps_layout_and_stays_close(
    dtype: torch.dtype, allow_tf32: bool, tolerance: float
) -> None:
    reference, candidate = _build_pair(TINY_RESIDUAL, dtype)
    report = install_wan_vae_fastpath(candidate, level="channels_last")
    assert report.installed and report.channels_last

    violations: list[str] = []

    def audit(name: str):
        def hook(module: nn.Module, inputs) -> None:
            x = inputs[0]
            if x.dim() == 5 and x.shape[1] > 1 and not x.is_contiguous(memory_format=torch.channels_last_3d):
                violations.append(f"{name}: {tuple(x.shape)} strides={x.stride()}")
            if x.dim() == 4 and x.shape[1] > 1 and not x.is_contiguous(memory_format=torch.channels_last):
                violations.append(f"{name}: {tuple(x.shape)} strides={x.stride()}")

        return hook

    handles = [
        module.register_forward_pre_hook(audit(name))
        for name, module in candidate.decoder.named_modules()
        if isinstance(module, (nn.Conv2d, nn.Conv3d))
    ]
    torch.manual_seed(1)
    latents = torch.randn(1, TINY_RESIDUAL["z_dim"], 3, 6, 10, device=DEVICE).to(dtype)
    from contextlib import nullcontext

    mudnn_flags = (
        torch.backends.mudnn.flags(allow_tf32=allow_tf32)
        if DEVICE == "musa" and hasattr(torch.backends, "mudnn")
        else nullcontext()
    )
    with (
        torch.backends.cudnn.flags(enabled=True, allow_tf32=allow_tf32),
        mudnn_flags,
        torch.autocast(DEVICE, dtype=dtype, enabled=dtype is not torch.float32),
    ):
        expected = reference.decode(latents, return_dict=False)[0]
        actual = candidate.decode(latents, return_dict=False)[0]
    for handle in handles:
        handle.remove()
    assert not violations, "\n".join(violations)
    assert actual.shape == expected.shape
    difference = (actual.float() - expected.float()).abs()
    error = difference.max().item()
    mse = (difference**2).mean().item()
    psnr = float("inf") if mse == 0 else 10 * torch.log10(torch.tensor(4.0 / mse)).item()
    assert error <= tolerance and psnr >= 45.0, f"max_abs_diff={error:.3e} psnr={psnr:.2f} dB tolerance={tolerance}"


@torch.no_grad()
@pytest.mark.parametrize("input_channels_last,output_channels_last", [(False, True), (True, False)])
def test_cat_pad_reuses_spatial_input_buffer(input_channels_last, output_channels_last):
    """A halo buffer chooses its layout independently of the local activation."""
    dtype = torch.bfloat16
    x = torch.randn(2, 8, 1, 7, 9, device=DEVICE, dtype=dtype)
    if input_channels_last:
        x = x.contiguous(memory_format=torch.channels_last_3d)
    # Exercise narrowed views as emitted by shard boundary trimming.
    x = x[:, :, :, 1:-1, 1:-1]
    out = torch.empty(
        (2, 8, 3, 7, 9),
        device=DEVICE,
        dtype=dtype,
        memory_format=torch.channels_last_3d if output_channels_last else torch.contiguous_format,
    )
    pointer = out.data_ptr()
    for cache_frames in (0, 2, 1, 0):
        cache = torch.randn(2, 8, cache_frames, 5, 7, device=DEVICE, dtype=dtype) if cache_frames else None
        source = torch.cat([cache, x], dim=2) if cache is not None else x
        expected = F.pad(source, (1, 1, 1, 1, 2 - cache_frames, 0))
        out.fill_(float("nan"))
        actual = dm.cat_pad_5d(x, cache, (1, 1, 1, 1, 2, 0), out=out)
        assert actual is out and actual.data_ptr() == pointer
        assert _bits_equal(actual, expected)


@torch.no_grad()
@pytest.mark.parametrize("warm_allocator", [False, True])
def test_qwen_image_cold_first_lossless_decode_fits_where_reference_fits(warm_allocator: bool) -> None:
    """The default ``lossless`` level must not OOM on a cold first decode that ``off`` fits (PR #9553).

    Both cost the reference extra memory on that call: the feature cache used to keep the zero front padding
    frames, and the first-use probes allocate full-size scratch tensors. The process is capped a little above
    ``off``'s cold-decode memory, so the probes must decline (memory check or OutOfMemoryError) instead of failing.
    """
    from diffusers.models.autoencoders import AutoencoderKLQwenImage

    device_module = torch.get_device_module(DEVICE)
    if not hasattr(device_module, "set_per_process_memory_fraction"):
        pytest.skip(f"{DEVICE} has no per-process memory limit")
    torch.manual_seed(0)
    reference = AutoencoderKLQwenImage().to(DEVICE, torch.bfloat16).eval()  # real channel widths, random weights
    candidate = AutoencoderKLQwenImage().to(DEVICE, torch.bfloat16).eval()
    candidate.load_state_dict(reference.state_dict())
    latents = torch.randn(1, reference.config.z_dim, 1, 64, 64, device=DEVICE, dtype=torch.bfloat16)

    device_module.synchronize()
    device_module.empty_cache()
    device_module.reset_peak_memory_stats()
    expected = reference.decode(latents, return_dict=False)[0]
    device_module.synchronize()
    reference_peak = device_module.max_memory_reserved()
    del reference
    assert install_wan_vae_fastpath(candidate, level="lossless").installed

    total = device_module.get_device_properties(DEVICE).total_memory
    if not warm_allocator:  # warm: keep the reference decode's cached blocks, as a serving process would
        device_module.empty_cache()
    device_module.set_per_process_memory_fraction(min(1.0, 1.15 * reference_peak / total))
    try:
        actual = candidate.decode(latents, return_dict=False)[0]
    finally:
        device_module.set_per_process_memory_fraction(1.0)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def _tiny_qwen_image_21_vae(dtype: torch.dtype) -> nn.Module:
    from vllm_omni.diffusion.models.qwen_image_21.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21

    torch.manual_seed(0)
    vae = AutoencoderKLQwenImage21(
        base_dim=16,
        decoder_base_dim=16,
        z_dim=4,
        dim_mult=[1, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[False, False],
        is_residual=True,
        in_channels=4,
        out_channels=4,
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
        scale_factor_spatial=None,
        scale_factor_temporal=None,
    )
    return vae.to(device=DEVICE, dtype=dtype).eval()


@_XPU_CI
@torch.no_grad()
@pytest.mark.skipif(DEVICE != "xpu", reason="The conv + residual oneDNN fusion is XPU-only")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("channels_last", [False, True], ids=["tail", "channels_last"])
@pytest.mark.parametrize("odd_batch_stride", [False, True])
def test_xpu_conv_add_residual_matches_conv_plus_residual(dtype, channels_last, odd_batch_stride) -> None:
    vae = _tiny_qwen_image_21_vae(dtype)
    install_wan_vae_fastpath(vae, level="channels_last")
    assert fp._onednn_conv_add_available(torch.device(DEVICE), dtype)
    conv = next(
        module.conv2
        for module in vae.decoder.modules()
        if type(module).__name__ == "QwenImage21ResidualBlock"
        and getattr(module.conv2, fp.CFG_ATTR).channels_last_activations == channels_last
    )
    memory_format = torch.channels_last_3d if channels_last else torch.contiguous_format
    x = torch.randn(1, conv.in_channels, 1, 24, 40, device=DEVICE, dtype=dtype).contiguous(memory_format=memory_format)
    residual = torch.randn(1, conv.out_channels, 1, 24, 40, device=DEVICE, dtype=dtype)
    residual = residual.contiguous(memory_format=memory_format)
    if odd_batch_stride:
        residual = residual.as_strided(residual.shape, (conv.out_channels, *residual.stride()[1:]))
    fused = fp._conv_add_residual(conv, x, residual, None)
    assert fused is not None
    expected = conv(x).float() + residual.float()
    torch.testing.assert_close(fused.float(), expected, atol=6e-2, rtol=2e-2)


@_XPU_CI
@torch.no_grad()
@pytest.mark.skipif(DEVICE != "xpu", reason="The channels-first tail is XPU-only")
def test_xpu_channels_last_decode_is_close_to_lossless(monkeypatch) -> None:
    lossless = _tiny_qwen_image_21_vae(torch.bfloat16)
    channels_last = _tiny_qwen_image_21_vae(torch.bfloat16)
    install_wan_vae_fastpath(lossless, level="lossless")
    install_wan_vae_fastpath(channels_last, level="channels_last")
    assert getattr(channels_last.decoder, fp.CFG_ATTR).channels_first_tail
    latents = torch.randn(1, 4, 1, 24, 40, device=DEVICE, dtype=torch.bfloat16)
    expected = lossless.decode(latents, return_dict=False)[0].float()
    fused = []
    conv_add_residual = fp._conv_add_residual

    def spy(*args):
        out = conv_add_residual(*args)
        fused.append(out is not None)
        return out

    monkeypatch.setattr(fp, "_conv_add_residual", spy)
    actual = channels_last.decode(latents, return_dict=False)[0].float()
    assert fused and all(fused), fused
    psnr = 10 * torch.log10(expected.abs().max() ** 2 / (actual - expected).pow(2).mean())
    assert psnr > 40, f"PSNR {psnr.item():.1f} dB"


@pytest.mark.skipif(DEVICE != "cuda" or not torch.backends.cudnn.is_available(), reason="CUDA cuDNN probe cache")
@torch.no_grad()
@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("deferred", [False, True])
def test_spatial_probe_reuse_preserves_layer_outputs(monkeypatch, dtype: torch.dtype, deferred: bool) -> None:
    """Sharing a comparison cannot share actual weights, bias, history or output."""
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    torch.manual_seed(17)
    cfg = fp.FastPathConfig()
    chunk = torch.randn(1, 32, 2, 8, 12, device=DEVICE, dtype=dtype)
    probe = fp._equal_on_random_operands
    calls = []

    def counted(*args):
        calls.append(1)
        return probe(*args)

    monkeypatch.setattr(fp, "_equal_on_random_operands", counted)
    for _ in range(3):
        conv = WanCausalConv3d(32, 32, 3, padding=1).to(device=DEVICE, dtype=dtype)
        setattr(conv, fp.CFG_ATTR, cfg)
        history = torch.randn_like(chunk)
        expected = WanCausalConv3d.forward(conv, chunk, history)
        cache = [history]
        actual = fp._run_cached_causal_conv(conv, chunk, cache, 0, return_bias=deferred)
        if deferred:
            actual, bias = actual
            assert bias is not None
            actual = actual + bias.view(1, -1, 1, 1, 1)
        assert _bits_equal(actual, expected)
        assert _bits_equal(cache[0], chunk)
    assert len(calls) == (1 if deferred else 3)


@pytest.mark.skipif(DEVICE != "cuda" or not torch.backends.cudnn.is_available(), reason="CUDA cuDNN probe cache")
@torch.no_grad()
def test_spatial_probe_cache_scope_and_fallback(monkeypatch) -> None:
    """A decline is retried, a mismatch is reusable and a changed backend is rechecked."""
    import copy
    import gc
    import weakref

    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    cfg = fp.FastPathConfig()
    conv = WanCausalConv3d(32, 32, 3, padding=1).to(device=DEVICE, dtype=torch.float16)
    setattr(conv, fp.CFG_ATTR, cfg)
    x = torch.randn(1, 32, 2, 8, 12, device=DEVICE, dtype=torch.float16)
    seen = []

    def reject(*args):
        seen.append(1)
        return None if len(seen) == 1 else False

    monkeypatch.setattr(fp, "_equal_on_random_operands", reject)

    def check(tensor):
        key = fp._conv_verdict_key(conv, tensor, 0)
        return fp._probe_spatial_padding(conv, tensor, None, key)

    assert check(x) is None
    assert check(x) is False
    assert check(x) is False
    assert len(seen) == 2
    with monkeypatch.context() as m:
        m.setattr(fp, "_probe_fits", lambda *args: False)
        assert check(x) is None
    assert check(x.contiguous(memory_format=torch.channels_last_3d)) is False
    assert len(seen) == 3
    with monkeypatch.context() as m:
        m.setattr(torch.backends.cudnn, "benchmark", True)
        assert check(x) is False
        assert check(x) is False
    assert len(seen) == 5
    with torch.autocast("cuda", dtype=torch.float16):
        assert check(x) is False
    assert len(seen) == 6
    token = weakref.ref(cfg.probe_scope)
    setattr(conv, fp.CFG_ATTR, copy.deepcopy(cfg))
    del cfg
    gc.collect()
    assert token() is None
    assert check(x) is False
    assert len(seen) == 7


@pytest.mark.skipif(DEVICE != "cuda" or not torch.backends.cudnn.is_available(), reason="CUDA cuDNN probe cache")
@torch.no_grad()
def test_spatial_probe_shared_accept_rechecks_memory(monkeypatch) -> None:
    """A shared positive verdict must not bypass a fresh layer's memory guard."""
    from unittest.mock import Mock

    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    compare = Mock(return_value=True)
    monkeypatch.setattr(fp, "_equal_on_random_operands", compare)
    cfg = fp.FastPathConfig()
    x = torch.randn(1, 32, 2, 8, 12, device=DEVICE, dtype=torch.float16)
    first, second = (WanCausalConv3d(32, 32, 3, padding=1).to(x) for _ in range(2))
    for conv in (first, second):
        setattr(conv, fp.CFG_ATTR, cfg)

    key = fp._conv_verdict_key(first, x, 0)
    assert fp._time_assembly_allowed(first, x, None, None, {}, key)
    verdicts: dict[tuple, bool] = {}
    key = fp._conv_verdict_key(second, x, 0)
    monkeypatch.setattr(fp, "_probe_fits", lambda *args: False)
    assert not fp._time_assembly_allowed(second, x, None, None, verdicts, key)
    assert not verdicts

    monkeypatch.setattr(fp, "_probe_fits", lambda *args: True)
    assert fp._time_assembly_allowed(second, x, None, None, verdicts, key)
    assert verdicts[key] is True
    compare.assert_called_once()


@pytest.mark.skipif(DEVICE != "cuda" or not torch.backends.cudnn.is_available(), reason="CUDA cuDNN probe cache")
@torch.no_grad()
def test_spatial_probe_shared_key_includes_assembled_stride(monkeypatch) -> None:
    """The same input can produce two assembly layouts depending on the history."""
    from unittest.mock import Mock

    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    compare = Mock(return_value=True)
    monkeypatch.setattr(fp, "_equal_on_random_operands", compare)
    monkeypatch.setattr(fp, "_probe_fits", lambda *args: True)
    cfg = fp.FastPathConfig()
    x = torch.randn(1, 32, 2, 8, 12, device=DEVICE, dtype=torch.float16)
    x = x.contiguous(memory_format=torch.channels_last_3d)
    history = torch.randn_like(x, memory_format=torch.contiguous_format)
    channels_last = history.contiguous(memory_format=torch.channels_last_3d)

    def check(previous):
        conv = WanCausalConv3d(32, 32, 3, padding=1).to(x)
        setattr(conv, fp.CFG_ATTR, cfg)
        key = fp._conv_verdict_key(conv, x, previous.shape[2])
        assert fp._time_assembly_allowed(conv, x, previous, None, {}, key)
        return key

    assert check(history) == check(channels_last)
    assert compare.call_count == 2
    first, second = (call.args[0] for call in compare.call_args_list)
    assert first.shape == second.shape
    assert first.stride() != second.stride()
    check(history)
    check(channels_last)
    assert compare.call_count == 2
