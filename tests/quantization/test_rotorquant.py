# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Paired numerical tests for the standalone RotorQuant KV codec."""

import math
from dataclasses import replace
from statistics import NormalDist

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_marks
from vllm_omni.quantization.rotorquant import CliffordRotation, RotorQuantConfig, RotorQuantKVCodec
from vllm_omni.quantization.rotorquant.codec import _codebook, _pack_codes, _unpack_codes
from vllm_omni.quantization.rotorquant.rotor import _sandwich

pytestmark = pytest.mark.core_model
_CUDA = [
    *hardware_marks(res={"cuda": "L4"}),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA"),
]
_DEVICES = [pytest.param("cpu", marks=pytest.mark.cpu), pytest.param("cuda", marks=_CUDA)]
_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
_BITS = [2, 2.5, 3, 3.5, 4]


@pytest.mark.cpu
def test_positive_e12_maps_e1_to_negative_e2() -> None:
    rotor = torch.tensor([1.0, 0.0, 0.0, -1.0]) / math.sqrt(2)
    expected = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    torch.testing.assert_close(_sandwich(torch.eye(3), rotor, inverse=False), expected)
    torch.testing.assert_close(_sandwich(expected, rotor, inverse=True), torch.eye(3))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dim", [64, 96, 128, 192])
def test_rotation_invariants(device: str, dim: int) -> None:
    config = RotorQuantConfig(dim, seed=2215)
    rotation = CliffordRotation(config, device)
    assert rotation.rotors.numel() == 4 * (dim // 3) * config.num_stages < dim**2
    torch.testing.assert_close(rotation.rotors.norm(dim=-1), torch.ones_like(rotation.rotors[..., 0]))
    q, k = torch.randn(2, 4, 32, dim, generator=torch.Generator().manual_seed(13)).to(device)
    rq, rk = rotation.rotate(q), rotation.rotate(k)
    assert (rotation.inverse(rq) - q).norm(dim=-1).max() < 1e-5
    torch.testing.assert_close(rq.norm(dim=-1), q.norm(dim=-1), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close((rq * rk).sum(-1), (q * k).sum(-1), rtol=2e-6, atol=2e-5)
    assert torch.all(rotation.rotate(torch.eye(dim, device=device)) != 0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("bits", _BITS)
@pytest.mark.parametrize("dim", [10, 64, 96, 128, 192])
def test_little_endian_bit_stream(device: str, bits: float, dim: int) -> None:
    config = RotorQuantConfig(dim, bits)
    widths = [math.floor(bits)] * (dim // 2) + [math.ceil(bits)] * (dim // 2)
    codes = torch.arange(16, device=device)[:, None] + torch.arange(dim, device=device)
    codes = (codes % (1 << torch.tensor(widths, device=device))).to(torch.uint8)
    data = _pack_codes(codes, config)
    assert data.dtype == torch.uint8
    assert data.shape == (16, math.ceil(dim * bits / 8))
    assert torch.equal(_unpack_codes(data, config), codes)
    for row, packed in zip(codes.tolist(), data.tolist()):
        value = 0
        for code, width in reversed(list(zip(row, widths))):
            value = (value << width) | code
        assert bytes(packed) == value.to_bytes(config.packed_bytes, "little")


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("bits", _BITS)
def test_round_trip(device: str, dtype: torch.dtype, bits: float) -> None:
    config = RotorQuantConfig(64, bits, seed=99)
    codec = RotorQuantKVCodec(config)
    x = torch.randn(2, 64, 13, generator=torch.Generator().manual_seed(42)).transpose(1, 2).to(device, dtype)
    x[:, 0] = 0
    packed = codec.quantize(x)
    y = codec.dequantize(packed)
    assert (y.shape, y.device, y.dtype) == (x.shape, x.device, x.dtype)
    assert packed.nbytes == 2 * 13 * (math.ceil(64 * bits / 8) + 4)
    assert torch.isfinite(y).all() and torch.count_nonzero(y[:, 0]) == 0
    assert torch.equal(packed.data, RotorQuantKVCodec(config).quantize(x).data)
    assert not torch.equal(packed.data, RotorQuantKVCodec(replace(config, seed=100)).quantize(x).data)
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        scores = codec.attention_score_proxy(x, packed)
    assert scores.dtype == torch.float32
    torch.testing.assert_close(scores, x.float() @ y.float().mT / 8, atol=3 * torch.finfo(dtype).eps + 1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("bits", _BITS)
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=_CUDA)])
def test_cpu_cuda_parity(device: str, dtype: torch.dtype, bits: float) -> None:
    codec = RotorQuantKVCodec(RotorQuantConfig(128, bits, seed=123))
    x = torch.randn(2, 16, 128, generator=torch.Generator().manual_seed(17)).to(dtype)
    cpu, gpu = codec.quantize(x), codec.quantize(x.to(device))
    assert torch.equal(cpu.data, gpu.data.cpu())
    torch.testing.assert_close(cpu.scale, gpu.scale.cpu())
    torch.testing.assert_close(codec.dequantize(cpu), codec.dequantize(gpu).cpu())
    torch.testing.assert_close(
        codec.attention_score_proxy(x, cpu), codec.attention_score_proxy(x.to(device), gpu).cpu()
    )


def _dense_reference(x: torch.Tensor, config: RotorQuantConfig) -> torch.Tensor:
    """Dense QR rotation and exhaustive nearest-centroid lookup, with no packing."""
    gen = torch.Generator().manual_seed(config.seed)
    matrix = torch.randn(config.head_dim, config.head_dim, generator=gen, dtype=torch.float64)
    basis = torch.linalg.qr(matrix).Q.to(x.device, torch.float32)
    rotated = x.float() @ basis
    scale = rotated.square().mean(dim=-1, keepdim=True).sqrt()
    decoded = []
    start = 0
    for size, width in config.groups:
        centers, _ = _codebook(width, x.device)
        group = rotated[..., start : start + size] / scale
        nearest = (group.unsqueeze(-1) - centers).abs().argmin(dim=-1)
        decoded.append(centers[nearest])
        start += size
    return ((torch.cat(decoded, dim=-1) * scale) @ basis.mT).to(x.dtype)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("bits", _BITS)
def test_paired_fidelity(device: str, dtype: torch.dtype, bits: float) -> None:
    gen = torch.Generator().manual_seed(2215)
    q = torch.randn(2, 32, 128, generator=gen).to(device, dtype)
    kv = torch.randn(2, 2, 512, 128, generator=gen).to(device, dtype)
    config = RotorQuantConfig(128, bits, seed=2215)
    codec = RotorQuantKVCodec(config)
    packed_k, packed_v = map(codec.quantize, kv)
    restored = torch.stack([codec.dequantize(packed_k), codec.dequantize(packed_v)])
    dense = _dense_reference(kv, config)
    reference = q.float() @ kv[0].float().mT / math.sqrt(128)

    def metrics(reconstructed: torch.Tensor) -> tuple[float, float, float]:
        scores = q.float() @ reconstructed[0].float().mT / math.sqrt(128)
        kv_cos = F.cosine_similarity(kv.float(), reconstructed.float(), dim=-1).mean()
        logit_cos = F.cosine_similarity(reference, scores, dim=-1).mean()
        return kv_cos.item(), logit_cos.item(), F.mse_loss(reference, scores).item()

    rotor_cos, rotor_logit_cos, rotor_mse = metrics(restored)
    dense_cos, dense_logit_cos, dense_mse = metrics(dense)
    ratio = kv.nbytes / (packed_k.nbytes + packed_v.nbytes)
    print(
        f"paired {device} {dtype} {bits} {ratio:.6f} {rotor_cos:.6f} {dense_cos:.6f} "
        f"{rotor_logit_cos:.6f} {dense_logit_cos:.6f} {rotor_mse:.6f} {dense_mse:.6f}"
    )
    assert rotor_cos >= dense_cos - 0.005
    assert rotor_logit_cos >= dense_logit_cos - 0.005
    assert rotor_mse <= 1.08 * dense_mse
    assert rotor_mse < {2: 0.14, 2.5: 0.095, 3: 0.045, 3.5: 0.03, 4: 0.013}[bits]


@pytest.mark.cpu
@pytest.mark.parametrize("dim,bits", [(1, 2), (2, 2.5), (3, 4), (5, 3), (65, 3)])
def test_remainders_and_empty_blocks(dim: int, bits: float) -> None:
    config = RotorQuantConfig(dim, bits, num_stages=1)
    codec = RotorQuantKVCodec(config)
    x = torch.arange(dim, dtype=torch.float32)
    rotation = CliffordRotation(config)
    y = rotation.rotate(x)
    torch.testing.assert_close(y[dim // 3 * 3 :], x[dim // 3 * 3 :])
    torch.testing.assert_close(rotation.inverse(y), x, atol=1e-5, rtol=1e-6)
    assert codec.dequantize(codec.quantize(x)).shape == (dim,)
    assert codec.dequantize(codec.quantize(x.new_empty(0, dim))).shape == (0, dim)


@pytest.mark.cpu
@pytest.mark.parametrize("width", [2, 3, 4])
def test_lloyd_max_fixed_point(width: int) -> None:
    normal = NormalDist()
    centers, thresholds = _codebook(width, torch.device("cpu"))
    torch.testing.assert_close(thresholds, (centers[1:] + centers[:-1]) / 2)
    edges = [-math.inf, *thresholds.tolist(), math.inf]
    conditional_means = [
        (normal.pdf(a) - normal.pdf(b)) / (normal.cdf(b) - normal.cdf(a)) for a, b in zip(edges, edges[1:])
    ]
    assert len(conditional_means) == 2**width
    torch.testing.assert_close(centers, torch.tensor(conditional_means), rtol=1e-6, atol=1e-7)


@pytest.mark.cpu
def test_encoding_is_independent_of_global_rng_and_autograd() -> None:
    x = torch.ones(4, 64, requires_grad=True)
    state = torch.get_rng_state()
    codec = RotorQuantKVCodec(RotorQuantConfig(64))
    packed = codec.quantize(x)
    assert torch.equal(state, torch.get_rng_state())
    assert not packed.scale.requires_grad
    assert not packed.data.requires_grad


@pytest.mark.cpu
def test_invalid_inputs_and_mismatched_format() -> None:
    for changes in (
        {"bits": 1},
        {"bits": 3.25},
        {"bits": 3.5, "head_dim": 63},
        {"head_dim": 0},
        {"num_stages": 0},
        {"num_stages": 1.5},
        {"seed": 1.5},
    ):
        with pytest.raises(ValueError):
            replace(RotorQuantConfig(64), **changes)
    codec = RotorQuantKVCodec(RotorQuantConfig(64))
    with pytest.raises(ValueError, match="last dimension"):
        codec.quantize(torch.zeros(8, 65))
    with pytest.raises(TypeError, match="FP32"):
        codec.quantize(torch.zeros(8, 64, dtype=torch.int32))
    packed = codec.quantize(torch.ones(8, 64))
    with pytest.raises(ValueError, match="RotorQuantConfig"):
        RotorQuantKVCodec(RotorQuantConfig(64, seed=1)).dequantize(packed)
    with pytest.raises(ValueError, match="dtype"):
        codec.dequantize(replace(packed, dtype=torch.int8))
    with pytest.raises(ValueError, match="layout"):
        codec.dequantize(replace(packed, data=packed.data[..., :-1]))
    with pytest.raises(ValueError, match="scale"):
        codec.dequantize(replace(packed, scale=packed.scale.squeeze(-1)))
