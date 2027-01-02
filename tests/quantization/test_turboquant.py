# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Representation, estimator and pre-dequantization checks for RFC #2215."""

from math import sqrt

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.quantization.turboquant import QuantizedTensor, TurboQuantConfig, quantize, quantize_kv
from vllm_omni.quantization.turboquant.core import _hadamard, _levels, _pack, _rotation_signs, _unpack

pytestmark = pytest.mark.core_model
WIDTHS = (2, 2.5, 3, 3.5, 4)


@pytest.mark.cpu
@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_bit_planes(bits):
    codes = torch.arange(3 * 37).reshape(3, 37) % (1 << bits)
    packed = _pack(codes, bits)
    assert packed.shape == (3, (37 * bits + 7) // 8)
    assert packed.dtype == torch.uint8
    torch.testing.assert_close(_unpack(packed, bits, 37), codes)


@pytest.mark.cpu
@pytest.mark.parametrize("bits", WIDTHS)
@pytest.mark.parametrize("use_qjl", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_layout_and_resident_bytes(bits, use_qjl, dtype):
    x = torch.randn(1024, 128, dtype=dtype, generator=torch.Generator().manual_seed(42))
    config = TurboQuantConfig(bits, use_qjl=use_qjl)
    packed = quantize(x, config)
    groups = packed.groups
    assert sum(g.channels * g.bits for g in groups) / x.size(-1) == bits
    if bits % 1:
        assert config.outlier_fraction == 0.5
        assert [(g.channels, g.bits) for g in groups] == [(64, int(bits) + 1), (64, int(bits))]
    else:
        assert len(groups) == 1
    for g in groups:
        assert g.codes.nbytes == x.size(0) * g.channels * (g.bits - int(use_qjl)) // 8
        if use_qjl:
            assert g.signs.nbytes == x.size(0) * g.channels // 8
            assert g.residual_rms.shape == (x.size(0), 1)
        else:
            assert g.signs is None and g.residual_rms is None
    metadata = x.size(0) * len(groups) * (1 + int(use_qjl)) * x.element_size()
    indices = 128 * 8 if bits % 1 else 0
    assert packed.nbytes == x.numel() * bits / 8 + metadata + indices
    # At d=128 a second fp16 scale costs 2 bytes per group with QJL.
    ratio = x.nbytes / packed.nbytes
    if use_qjl and bits == 4:
        assert ratio == 256 / 68
    else:
        assert 3.9 <= round(ratio, 1) <= 7.5


@pytest.mark.cpu
@pytest.mark.parametrize("bits", WIDTHS)
def test_qjl_storage_at_256_channels(bits):
    # With twice the channels, even QJL amortizes both scales to the
    # one-decimal compression range quoted in the RFC.
    x = torch.zeros(1024, 256, dtype=torch.float16)
    packed = quantize(x, TurboQuantConfig(bits))
    assert 3.9 <= round(x.nbytes / packed.nbytes, 1) <= 7.5


@pytest.mark.cpu
def test_large_fp16_residual_and_single_token_ranking():
    x = torch.zeros(1, 128, dtype=torch.float16)
    x[:, 1::2] = 20000
    packed = quantize(x, TurboQuantConfig(2.5))
    assert packed.permutation is not None
    assert (packed.permutation[0, :64] % 2 == 1).all()
    assert torch.isfinite(packed.dequantize()).all()
    # 1-bit MSE on a large vector can leave ||r|| > FP16_MAX.
    large = quantize(x, TurboQuantConfig(2))
    assert large.groups[0].residual_rms.float().item() * sqrt(128) > torch.finfo(x.dtype).max
    assert torch.isfinite(large.inner_product(x)).all()


@pytest.mark.cpu
@pytest.mark.parametrize("bits", [2.5, 3.5])
def test_variance_split_beats_post_rotation_slicing(bits):
    rng = torch.Generator().manual_seed(61)
    x = torch.randn(2, 512, 128, generator=rng)
    # Different interleaved high-variance channels in each head.
    x[0, :, ::2] *= 12
    x[1, :, 1::2] *= 12
    packed = quantize(x, TurboQuantConfig(bits, use_qjl=False))
    assert packed.permutation is not None
    assert (packed.permutation[0, 0, :64] % 2 == 0).all()
    assert (packed.permutation[1, 0, :64] % 2 == 1).all()
    # Same bit budget and one RMS per half. Mixing first destroys the ranking.
    rotated = _hadamard(x * _rotation_signs(128, 0, x.device))
    halves = []
    for chunk, width in zip(rotated.chunk(2, dim=-1), (int(bits) + 1, int(bits))):
        scale = chunk.square().mean(-1, keepdim=True).sqrt()
        levels = _levels(width, x.device)
        nearest = ((chunk / scale).unsqueeze(-1) - levels).abs().argmin(-1)
        halves.append(levels[nearest] * scale)
    # Orthogonality lets us measure the positional baseline in rotated space.
    positional = F.mse_loss(torch.cat(halves, dim=-1), rotated)
    ranked = F.mse_loss(packed.dequantize(), x)
    print(f"variance {bits=} {ranked.item()=} {positional.item()=}")
    assert ranked < positional


@pytest.mark.cpu
def test_inner_product_preserves_fp32_under_autocast():
    rng = torch.Generator().manual_seed(42)
    keys = torch.randn(8, 64, generator=rng)
    query = torch.randn(2, 64, generator=rng)
    packed = quantize(keys, TurboQuantConfig())

    expected = packed.inner_product(query)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = packed.inner_product(query)

    assert actual.dtype == expected.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.cpu
@pytest.mark.parametrize("bits", WIDTHS)
def test_qjl_inner_product_bias(bits):
    # Nonzero aligned component exposes the shrinkage of MSE-only estimates.
    # Keep Q and K fixed and treat a whole sketch as one independent sample.
    rng = torch.Generator().manual_seed(781)
    keys = torch.randn(64, 64, generator=rng)
    queries = keys + 0.35 * torch.randn(64, 64, generator=rng)
    target = (queries * keys).sum(-1).mean()

    def errors(qjl):
        samples = []
        for seed in range(96):
            packed = quantize(keys, TurboQuantConfig(bits, use_qjl=qjl, seed=seed))
            estimate = packed.inner_product(queries).diag().mean()
            samples.append((estimate - target) / target)
        return torch.stack(samples)

    corrected = errors(True)
    bias = corrected.mean().abs()
    stderr = corrected.std() / sqrt(corrected.numel())
    mse_bias = errors(False).mean().abs()
    print(f"relative bias {bits=} {bias.item()=} {stderr.item()=} {mse_bias.item()=}")
    assert bias < 4 * stderr
    assert bias < 0.01
    assert bias < mse_bias


@pytest.mark.cpu
@pytest.mark.parametrize("dim", [80, 96])
@pytest.mark.parametrize("bits", WIDTHS)
def test_padded_qjl_and_repeatability(dim, bits):
    x = torch.randn(2, dim, 17, generator=torch.Generator().manual_seed(11)).transpose(-1, -2)
    x[:, 0] = 0
    config = TurboQuantConfig(bits, seed=73)
    state = torch.random.get_rng_state()
    packed = quantize(x, config)
    actual = packed.dequantize()
    assert actual.shape == x.shape and actual.dtype == x.dtype
    assert torch.count_nonzero(actual[:, 0]) == 0
    assert (actual - x).norm() / x.norm() < 0.85
    assert torch.equal(actual, quantize(x, config).dequantize())
    assert torch.equal(torch.random.get_rng_state(), state)
    torch.testing.assert_close(packed.inner_product(x), x @ actual.transpose(-1, -2))


@pytest.mark.cpu
@pytest.mark.parametrize("width", [-1, 0, 1, 1.5, 2.25, 5, float("nan")])
def test_invalid_width(width):
    with pytest.raises(ValueError, match="bit_width"):
        TurboQuantConfig(width, use_qjl=True)


@pytest.mark.cpu
def test_invalid_config_and_shapes():
    for bits in (2.5, 3, 3.5):
        with pytest.raises(ValueError, match="outlier_fraction"):
            TurboQuantConfig(bits, outlier_fraction=0.25)
    with pytest.raises(ValueError, match="threshold"):
        TurboQuantConfig(key_kurtosis_threshold=float("nan"))
    with pytest.raises(TypeError, match="booleans"):
        TurboQuantConfig(use_qjl=1)
    config = TurboQuantConfig(3.5)
    for dim in (0, 79):
        with pytest.raises(ValueError, match="head_dim"):
            config.resolve_groups(dim)
    with pytest.raises(TypeError, match="float"):
        quantize(torch.ones(2, 4, dtype=torch.long), config)
    with pytest.raises(ValueError, match="matching"):
        quantize_kv(torch.ones(2, 4), torch.ones(3, 4), config)


@pytest.mark.cpu
@pytest.mark.parametrize("bits", [2, 3])
def test_sparse_key_guard(bits):
    rng = torch.Generator().manual_seed(781)
    q = torch.randn(1, 2, 128, 128, generator=rng)
    k = torch.zeros(1, 2, 512, 128)
    # Two spikes per token with unit RMS, as after a sparse key normalization.
    k.scatter_(-1, torch.rand(k.shape, generator=rng).topk(2, dim=-1).indices, 8.0)
    v = torch.randn(k.shape, generator=rng)
    naive, values = quantize_kv(k, v, TurboQuantConfig(bits, qk_norm_v_only=False), qk_norm_detected=True)
    guarded, guarded_v = quantize_kv(k, v, TurboQuantConfig(bits), qk_norm_detected=True)
    auto = TurboQuantConfig(bits, key_kurtosis_threshold=10)
    assert quantize_kv(k, v, auto)[0] is k
    assert isinstance(quantize_kv(v, v, auto)[0], QuantizedTensor)
    assert guarded is k and isinstance(naive, QuantizedTensor)
    assert torch.equal(values.dequantize(), guarded_v.dequantize())
    naive_k = naive.dequantize()
    naive_cos = F.cosine_similarity(naive_k, k, dim=-1).mean()
    assert naive_cos < (0.8 if bits == 2 else 0.95)
    torch.testing.assert_close(F.cosine_similarity(guarded, k, dim=-1).mean(), torch.tensor(1.0))
    reference = F.scaled_dot_product_attention(q, k, v)
    unguarded = F.scaled_dot_product_attention(q, naive_k, values.dequantize())
    protected = F.scaled_dot_product_attention(q, guarded, guarded_v.dequantize())
    naive_error = (unguarded - reference).norm() / reference.norm()
    guarded_error = (protected - reference).norm() / reference.norm()
    print(f"sparse {bits=} {naive_cos.item()=} {naive_error.item()=} {guarded_error.item()=}")
    assert guarded_error < naive_error


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA SDPA")
@hardware_test(res={"cuda": "L4"})
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("length", [4096, 8192])
def test_pre_dequant_sdpa(length, dtype):
    """Paired synthetic full-sequence attention. Run with -s to report metrics."""
    rng = torch.Generator(device="cuda").manual_seed(2215)
    q, k, v = torch.randn(3, 1, 1, length, 128, device="cuda", dtype=dtype, generator=rng)
    reference = F.scaled_dot_product_attention(q, k, v).float()
    # QJL targets inner-product bias and pays higher per-sketch variance.
    # Use separate accuracy floors so a high-bit regression cannot hide
    # behind the tolerances needed by the coarsest sketch.
    for bits, mse_floor, qjl_floor in ((2.5, 0.90, 0.65), (3, 0.94, 0.80), (3.5, 0.96, 0.86), (4, 0.98, 0.92)):
        for qjl in (False, True):
            keys, values = quantize_kv(k, v, TurboQuantConfig(bits, use_qjl=qjl))
            assert isinstance(keys, QuantizedTensor)
            restored_k, restored_v = keys.dequantize(), values.dequantize()
            assert restored_k.dtype == restored_v.dtype == dtype
            actual = F.scaled_dot_product_attention(q, restored_k, restored_v).float()
            error = actual - reference
            ratio = (k.nbytes + v.nbytes) / (keys.nbytes + values.nbytes)
            cosine = F.cosine_similarity(actual.flatten(), reference.flatten(), dim=0).item()
            max_abs = error.abs().max().item()
            rel_l2 = (error.norm() / reference.norm()).item()
            print(f"SDPA {length} {dtype} {bits} {qjl} {ratio:.5f} {cosine:.6f} {max_abs:.6f} {rel_l2:.6f}")
            assert ratio > 3.75
            assert cosine > (qjl_floor if qjl else mse_floor)
            assert rel_l2 < (1.15 if qjl else 0.45) and max_abs < 1.0
