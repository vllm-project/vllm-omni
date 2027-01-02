# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Triton paths of the released MAGI-2 transformer, shared by CUDA and ROCm."""

from __future__ import annotations

import pytest
import torch

import vllm_omni.diffusion.models.magi2.modeling as modeling_module
from tests.diffusion.models.magi2.test_magi2_model import _initialize, _inputs, _tiny_config
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.configuration import Magi2MoEConfig
from vllm_omni.diffusion.models.magi2.layers.cuda import mhc_kernels, row_kernels
from vllm_omni.diffusion.models.magi2.layers.cuda import moe_kernels as kernels
from vllm_omni.diffusion.models.magi2.modeling import (
    Magi2MultiHeadMoE,
    Magi2Transformer,
    _freq_bands,
    apply_rope,
    rms_norm,
    swiglu7,
)
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.weight_loading import load_fp8_bank

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]

_CUDA = {"cuda": ["B200", "H100", "H200", "L4"], "rocm": "MI300"}
_D_HEAD, _D_EXPERT, _HEADS, _EXPERTS, _TOP_K = 128, 256, 2, 8, 3


def _moe(seed: int = 0) -> Magi2MultiHeadMoE:
    config = Magi2MoEConfig(num_heads=_HEADS, num_experts=_EXPERTS, top_k=_TOP_K, expert_intermediate_size=_D_EXPERT)
    moe = Magi2MultiHeadMoE(_HEADS * _D_HEAD, config, ep_group=Magi2ParallelGroup(None, 1, 0))
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        moe.router.weight.copy_(torch.randn(moe.router.weight.shape, generator=generator) / _D_HEAD**0.5)
        moe.router.expert_bias.copy_(torch.randn(moe.router.expert_bias.shape, generator=generator) * 0.1)
        moe.W_gate_up.copy_(torch.randn(moe.W_gate_up.shape, generator=generator) / _D_HEAD**0.5)
        moe.W_down.copy_(torch.randn(moe.W_down.shape, generator=generator) / _D_EXPERT**0.5)
    return moe.cuda().eval()


def _heads(tokens: int, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, _HEADS, _D_HEAD, generator=generator).to(torch.bfloat16).cuda()


def _exact(moe: Magi2MultiHeadMoE, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The routed experts of the BF16 or FP8 weights and inputs, in FP64."""

    f = moe.d_expert
    out = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    has_fp8_scales = moe.W_gate_up.dtype == torch.float8_e4m3fn and hasattr(moe, "W_gate_up_scale")
    for head in range(moe.local_heads):
        bank = slice(head * moe.num_experts, (head + 1) * moe.num_experts)
        gate_up, down = moe.W_gate_up[bank].double(), moe.W_down[bank].double()
        if has_fp8_scales:
            gate_up = gate_up * moe.W_gate_up_scale[bank].double()[..., None]
            down = down * moe.W_down_scale[bank].double()[..., None]
        inputs = x[:, head].double()
        for route in range(moe.top_k):
            expert = ids[head, :, route]
            hidden = torch.einsum("sd,sfd->sf", inputs, gate_up[expert])
            gate, linear = hidden[:, :f].clamp(max=7.0), hidden[:, f:].clamp(-7.0, 7.0)
            hidden = gate * torch.sigmoid(1.702 * gate) * (linear + 1)
            out[:, head] += torch.einsum("sf,sdf->sd", hidden, down[expert]) * probs[head, :, route, None].double()
    return out


def _relative_error(actual: torch.Tensor, exact: torch.Tensor) -> float:
    return ((actual.double() - exact).norm() / exact.norm()).item()


@hardware_test(res=_CUDA, num_cards=1)
def test_rope_bands_do_not_depend_on_the_default_device():
    # The pipeline is built under a CUDA default device, where ``pow`` rounds
    # some bands one ULP away from the host values the model was trained with.
    host = _freq_bands(12)
    with torch.device("cuda"):
        device = _freq_bands(12)
    assert device.is_cuda and host.device.type == "cpu"
    assert torch.equal(device.cpu(), host)
    exponent = torch.arange(12, dtype=torch.float32) / 12
    assert torch.equal(host, 1.0 / (10000.0**exponent))


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("tokens", [1, 129, 4500])
def test_routed_kernels_are_at_least_as_accurate_as_the_expert_loop(tokens):
    moe, x = _moe(), _heads(tokens)
    with torch.inference_mode():
        probs, ids = moe._route(x)
        exact = _exact(moe, x, probs, ids)
        loop = moe._experts_reference(x, probs, ids)
        fused = kernels.routed_experts_bf16(x, probs, ids, moe.W_gate_up, moe.W_down)

    assert fused.dtype == x.dtype and fused.shape == x.shape
    loop_error, fused_error = _relative_error(loop, exact), _relative_error(fused, exact)
    # One BF16 rounding of the output is about 1.7e-3 relative.
    assert fused_error < 3e-3
    assert fused_error <= loop_error * 1.02


@hardware_test(res=_CUDA, num_cards=1)
def test_native_fp8_experts_use_dequantized_weights(monkeypatch):
    moe, x = _moe(), _heads(137)
    config = Magi2MoEConfig(
        num_heads=_HEADS, num_experts=_EXPERTS, top_k=_TOP_K, expert_intermediate_size=_D_EXPERT, online_fp8=True
    )
    quantized = Magi2MultiHeadMoE(_HEADS * _D_HEAD, config, ep_group=moe.ep_group).cuda().eval()
    with torch.inference_mode():
        probs, ids = moe._route(x)
        for name in ("W_gate_up", "W_down"):
            weight = getattr(moe, name)
            packed = getattr(quantized, name)
            scale = getattr(quantized, f"{name}_scale")
            load_fp8_bank(packed, scale, weight)
            weight.copy_(packed.float() * scale[..., None])
        monkeypatch.setattr(modeling_module.execution_policy, "deterministic", lambda: False)
        has_fp8 = kernels._device_supports_fp8_e4m3(x.device)
        default_min_tokens = modeling_module._ROUTED_KERNEL_MIN_TOKENS
        expected_fp8_min = max(1, default_min_tokens // (8 * _HEADS))
        if has_fp8:
            assert not quantized._use_routed_kernels(_heads(expected_fp8_min - 1))
            assert quantized._use_routed_kernels(_heads(expected_fp8_min))
            assert not moe._use_routed_kernels(_heads(expected_fp8_min))
        else:
            assert not quantized._use_routed_kernels(_heads(expected_fp8_min))

        monkeypatch.setattr(modeling_module, "_ROUTED_KERNEL_MIN_TOKENS", 1)
        exact_bf16_w = _exact(moe, x, probs, ids)
        exact_fp8 = _exact(quantized, x, probs, ids)
        loop = quantized._experts_reference(x, probs, ids)
        if not has_fp8:
            assert not quantized._use_routed_kernels(x)
            fallback = quantized._experts(x, probs, ids)
            assert _relative_error(fallback, exact_bf16_w) < 0.01
            return

        assert quantized._use_routed_kernels(x)
        fused = quantized._experts(x, probs, ids)
        assert fused.dtype == x.dtype and fused.shape == x.shape
        assert _relative_error(fused, exact_bf16_w) < 0.01
        fused_error, loop_error = _relative_error(fused, exact_fp8), _relative_error(loop, exact_fp8)
        assert fused_error < 3e-3
        assert fused_error <= loop_error * 1.02
        with monkeypatch.context() as patch:
            patch.setattr(modeling_module.execution_policy, "deterministic", lambda: True)
            assert not quantized._use_routed_kernels(x)
            called = []
            orig_ref = quantized._experts_reference

            def _spy_ref(*a, **kw):
                called.append(True)
                return orig_ref(*a, **kw)

            patch.setattr(quantized, "_experts_reference", _spy_ref)
            det_out = quantized._experts(x, probs, ids)
            assert called == [True]
            assert _relative_error(det_out, exact_bf16_w) < 0.01
        assert not kernels.routed_experts_supported(x, quantized.W_gate_up, quantized.W_down)
        assert not kernels.routed_experts_supported(
            x, quantized.W_gate_up, quantized.W_down, quantized.W_gate_up_scale.bfloat16(), quantized.W_down_scale
        )
        assert not kernels.routed_experts_supported(
            x, quantized.W_gate_up, quantized.W_down, quantized.W_gate_up_scale[:, :-1], quantized.W_down_scale
        )
        bytes_per_token = _HEADS * _TOP_K * _D_EXPERT * 2
        chunked = kernels.routed_experts(
            x,
            probs,
            ids,
            quantized.W_gate_up,
            quantized.W_down,
            w_gate_up_scale=quantized.W_gate_up_scale,
            w_down_scale=quantized.W_down_scale,
            max_intermediate_bytes=37 * bytes_per_token,
        )
        assert torch.equal(fused, chunked)


@hardware_test(res=_CUDA, num_cards=1)
def test_routed_kernels_chunk_tokens_without_changing_the_result():
    moe, x = _moe(), _heads(700)
    with torch.inference_mode():
        probs, ids = moe._route(x)
        whole = kernels.routed_experts_bf16(x, probs, ids, moe.W_gate_up, moe.W_down)
        bytes_per_token = _HEADS * _TOP_K * _D_EXPERT * 2
        chunked = kernels.routed_experts_bf16(
            x, probs, ids, moe.W_gate_up, moe.W_down, max_intermediate_bytes=97 * bytes_per_token
        )
    assert torch.equal(whole, chunked)


@hardware_test(res=_CUDA, num_cards=1)
def test_paired_gate_up_matches_separate_dots(monkeypatch):
    from vllm.platforms.interface import DeviceCapability

    x = _bf16(129, 1, 512)
    gate_up = _bf16(8, 4096, 512, seed=1, scale=512**-0.5)
    down = _bf16(8, 512, 2048, seed=2, scale=2048**-0.5)
    probs, ids = _fp32(1, 129, 8).softmax(-1).topk(8)
    supports_fp8 = kernels._device_supports_fp8_e4m3(x.device)
    monkeypatch.setattr(kernels, "_RESOLVED_TILES", {})
    run, launches = kernels._routed_gate_up_kernel.run, []

    def record_launch(*args, **kwargs):
        launches.append(kwargs["PAIRED"])
        return run(*args, **kwargs)

    monkeypatch.setattr(kernels._routed_gate_up_kernel, "run", record_launch)
    monkeypatch.setattr(
        kernels.current_omni_platform, "get_device_capability", lambda device_id: DeviceCapability(9, 0)
    )
    expected = kernels.routed_experts(x, probs, ids, gate_up, down)
    monkeypatch.setattr(
        kernels.current_omni_platform, "get_device_capability", lambda device_id: DeviceCapability(12, 0)
    )
    actual = kernels.routed_experts(x, probs, ids, gate_up, down)
    assert torch.equal(actual, expected)

    kernels._RESOLVED_TILES[x.device, torch.bfloat16, 512, 2048] = kernels._TILE_CANDIDATES[1]
    fallback = kernels.routed_experts(x, probs, ids, gate_up, down)
    assert launches == [False, True, False]
    torch.testing.assert_close(fallback.float(), expected.float(), atol=2e-2, rtol=2e-2)

    if supports_fp8:
        weights = [w.to(torch.float8_e4m3fn) for w in (gate_up, down)]
        scales = [torch.ones(w.shape[:-1], device=x.device, dtype=torch.float32) for w in weights]
        fp8 = kernels.routed_experts(x, probs, ids, *weights, w_gate_up_scale=scales[0], w_down_scale=scales[1])
        assert launches == [False, True, False, False]
        assert torch.isfinite(fp8).all()


@hardware_test(res=_CUDA, num_cards=1)
def test_routed_kernels_fall_back_to_a_smaller_tile(monkeypatch):
    moe, x = _moe(), _heads(300)
    launch, attempts = kernels._launch, []

    def reject_first_tile(*args):
        attempts.append(args[-1])
        if args[-1] == kernels._TILE_CANDIDATES[0]:
            raise kernels.triton.runtime.errors.OutOfResources(528, 512, "shared memory")
        return launch(*args)

    with torch.inference_mode():
        probs, ids = moe._route(x)
        expected = kernels.routed_experts_bf16(x, probs, ids, moe.W_gate_up, moe.W_down)
        monkeypatch.setattr(kernels, "_RESOLVED_TILES", {})
        monkeypatch.setattr(kernels, "_launch", reject_first_tile)
        first = kernels.routed_experts_bf16(x, probs, ids, moe.W_gate_up, moe.W_down)
        second = kernels.routed_experts_bf16(x, probs, ids, moe.W_gate_up, moe.W_down)

    assert attempts == [kernels._TILE_CANDIDATES[0], kernels._TILE_CANDIDATES[1], kernels._TILE_CANDIDATES[1]]
    # Tiles change how a row is blocked, not the order of its FP32 sum.
    torch.testing.assert_close(first.float(), expected.float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(first, second)


@hardware_test(res=_CUDA, num_cards=1)
def test_deterministic_mode_keeps_the_reference_expert_loop(monkeypatch):
    moe, x = _moe(), _heads(64)
    monkeypatch.setattr(modeling_module, "_ROUTED_KERNEL_MIN_TOKENS", 1)
    monkeypatch.setattr(modeling_module.execution_policy, "deterministic", lambda: False)
    assert moe._use_routed_kernels(x)
    with torch.inference_mode():
        probs, ids = moe._route(x)
        fused = moe._experts(x, probs, ids)
        assert torch.equal(fused, kernels.routed_experts_bf16(x, probs, ids, moe.W_gate_up, moe.W_down))
        with monkeypatch.context() as patch:
            patch.setattr(modeling_module.execution_policy, "deterministic", lambda: True)
            patch.setattr(kernels, "routed_experts_bf16", lambda *_: pytest.fail("routed kernel in deterministic mode"))
            assert not moe._use_routed_kernels(x)
            # The reference loop itself is not bit-reproducible on ROCm.
            torch.testing.assert_close(
                moe._experts(x, probs, ids).float(),
                moe._experts_reference(x, probs, ids).float(),
                atol=2e-2,
                rtol=2e-2,
            )

    monkeypatch.setattr(modeling_module, "_ROUTED_KERNEL_MIN_TOKENS", 4096)
    assert not moe._use_routed_kernels(x)
    assert not moe._use_routed_kernels(x.float())


def _bf16(*shape: int, seed: int = 0, scale: float = 1.0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=generator) * scale).to(torch.bfloat16).cuda()


def _fp32(*shape: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator).cuda()


def _assert_as_accurate(fused: torch.Tensor, eager: torch.Tensor, exact: torch.Tensor) -> None:
    """``fused`` rounds the same exact value as ``eager``: no further from it, and within a BF16 step of ``eager``."""

    assert fused.dtype == eager.dtype and fused.shape == eager.shape
    assert _relative_error(fused, exact) <= _relative_error(eager, exact) * 1.02
    torch.testing.assert_close(fused.float(), eager.float(), atol=1e-6, rtol=2**-7)


@hardware_test(res=_CUDA, num_cards=1)
def test_mhc_kernels_match_the_eager_stream_mixes():
    rows, streams, features = 301, 4, 4100
    s = _bf16(rows, streams, features, seed=1)
    weights, branch = _fp32(rows, streams, seed=2).sigmoid().bfloat16(), _bf16(rows, features, seed=3)
    h_post, h_res = _bf16(rows, streams, seed=4), _fp32(rows, streams, streams, seed=5).softmax(-1).bfloat16()
    assert mhc_kernels.mhc_kernels_supported(s)

    mean_square = mhc_kernels.mhc_mean_square(s)
    cast = torch.empty_like(s.flatten(1), dtype=torch.float32)
    assert torch.equal(mhc_kernels.mhc_mean_square(s, cast_out=cast), mean_square)
    assert torch.equal(cast, s.flatten(1).float())
    with pytest.raises(ValueError, match="FP32"):
        mhc_kernels.mhc_mean_square(s, cast_out=s.flatten(1))
    torch.testing.assert_close(mean_square.double(), s.double().pow(2).flatten(1).mean(-1), rtol=1e-6, atol=0)

    eager = torch.einsum("tn,tnc->tc", weights.float(), s.float()).to(s.dtype)
    exact = torch.einsum("tn,tnc->tc", weights.double(), s.double())
    _assert_as_accurate(mhc_kernels.mhc_pre_mix(s, weights), eager, exact)

    spread = torch.einsum("tn,tc->tnc", h_post.float(), branch.float())
    eager = (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)
    exact = torch.einsum("tij,tjc->tic", h_res.double(), s.double())
    exact = exact + torch.einsum("tn,tc->tnc", h_post.double(), branch.double())
    _assert_as_accurate(mhc_kernels.mhc_post_mix(s, branch, h_post, h_res), eager, exact)


@hardware_test(res=_CUDA, num_cards=1)
def test_sinkhorn_kernel_matches_the_eager_normalization():
    rows, n, eps = 333, 4, 1e-12
    # The mixing logits are the last columns of the coefficient projection.
    logits = (_fp32(rows, 2 * n + n * n, seed=16) * 3)[:, 2 * n :]

    def sinkhorn(dtype: torch.dtype) -> torch.Tensor:
        m = torch.softmax(logits.to(dtype).view(rows, n, n), dim=-1) + eps
        for _ in range(20):
            m = m / (m.sum(dim=-2, keepdim=True) + eps)
            m = m / (m.sum(dim=-1, keepdim=True) + eps)
        return m

    fused = mhc_kernels.mhc_sinkhorn(logits, n, eps, 20, torch.bfloat16)
    _assert_as_accurate(fused, sinkhorn(torch.float32).bfloat16(), sinkhorn(torch.float64))
    torch.testing.assert_close(fused.float().sum(-1), torch.ones(rows, n, device="cuda"), atol=2e-2, rtol=0)


@hardware_test(res=_CUDA, num_cards=1)
def test_fused_routing_picks_the_reference_experts(monkeypatch):
    moe, x = _moe(), _heads(513)
    with torch.inference_mode():
        monkeypatch.setattr(modeling_module.execution_policy, "deterministic", lambda: True)
        probs, ids = moe._route(x)
        monkeypatch.setattr(modeling_module.execution_policy, "deterministic", lambda: False)
        fused_probs, fused_ids = moe._route(x)
    assert fused_ids.dtype == ids.dtype and fused_probs.dtype == probs.dtype
    assert torch.equal(fused_ids, ids)
    torch.testing.assert_close(fused_probs, probs, rtol=1e-5, atol=0)
    torch.testing.assert_close(fused_probs.sum(-1), torch.full_like(probs[..., 0], moe.route_scale), rtol=1e-5, atol=0)


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("sizes", [[37, 0, 0], [20, 9, 8], [0, 30, 7]])
def test_rms_norm_kernel_matches_the_eager_norm(sizes):
    rows, dim = sum(sizes), 4100
    x = _bf16(rows, dim, seed=6, scale=3.0)
    for modalities in (1, 3):
        weight = _fp32(modalities * dim, seed=7)
        eager = rms_norm(x, weight, sizes, 1e-6, x.dtype)
        t = x.double()
        w = weight.double().view(modalities, dim)
        if modalities > 1:
            w = w.repeat_interleave(torch.tensor(sizes, device=x.device), dim=0)
        exact = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w
        _assert_as_accurate(row_kernels.rms_norm_rows(x, weight, sizes, 1e-6), eager, exact)


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("heads", [1, 8, 24])
@pytest.mark.parametrize("modalities", [1, 3])
def test_norm_rope_kernel_matches_norm_then_permute_then_rope(heads, modalities):
    sizes, dim, half = [20, 9, 8], 32, 12
    rows = sum(sizes)
    # Like the query slice of the fused qkv projection: rows are strided, features contiguous.
    x = _bf16(rows, heads * dim + 5, seed=8, scale=2.0)[:, : heads * dim].reshape(rows, heads, dim)
    weight, rope = _fp32(modalities * dim, seed=9), _fp32(rows, 2 * half, seed=10)
    groups = torch.repeat_interleave(torch.arange(3), torch.tensor(sizes)).to(torch.int32).cuda()
    index = torch.randperm(rows, generator=torch.Generator().manual_seed(11)).cuda()
    assert row_kernels.row_kernels_supported(x) and not x.is_contiguous()

    eager = apply_rope(rms_norm(x, weight, sizes, 1e-6, torch.float32)[index], rope)
    t = x.double()
    w = weight.double().view(modalities, 1, dim)
    if modalities > 1:
        w = w[groups.long()]
    normed = (t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w)[index]
    sin, cos = rope.double()[:, None].tensor_split(2, -1)
    x1, x2, rest = normed[..., :half], normed[..., half : 2 * half], normed[..., 2 * half :]
    exact = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1)

    fused = row_kernels.norm_permute_rope(x, weight, groups, index, rope, 1e-6)
    assert _relative_error(fused, exact) <= _relative_error(eager, exact) * 1.02
    # A rotated feature is a difference of two products: compare on the scale of the head.
    assert (fused.float() - eager.float()).abs().max() <= 2**-7 * eager.float().abs().max()
    assert torch.equal(fused[..., 2 * half :], eager[..., 2 * half :])


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("heads", [3, 8, 40])
def test_scale_kernel_is_bit_identical_to_the_eager_product(heads):
    rows, dim = 53, 16
    src, scale = _bf16(rows, heads, dim, seed=12), _fp32(rows, heads, seed=13).sigmoid()
    index = torch.randperm(rows, generator=torch.Generator().manual_seed(14)).cuda()

    assert torch.equal(row_kernels.scale_rows(src, scale), (src.float() * scale[..., None]).to(src.dtype))
    gathered = (src[index].float() * scale[..., None]).to(src.dtype)
    assert torch.equal(row_kernels.scale_rows(src, scale, index), gathered)
    # Fewer scale rows than source rows: the rows past them are left to the caller.
    out = torch.zeros_like(src)
    row_kernels.scale_rows(src, scale[:40], out=out)
    assert torch.equal(out[:40], (src[:40].float() * scale[:40, :, None]).to(src.dtype)) and not out[40:].any()


@hardware_test(res=_CUDA, num_cards=1)
def test_kernels_decline_layouts_they_do_not_run():
    assert row_kernels.row_kernels_supported(_bf16(4, 6, 32), _bf16(4, 100))
    # A head width the register tiles cannot hold, a wider dtype, a host tensor, strided features.
    assert not row_kernels.row_kernels_supported(_bf16(4, 6, 24))
    assert not row_kernels.row_kernels_supported(_bf16(4, 6, 32).float())
    assert not row_kernels.row_kernels_supported(_bf16(4, 6, 32).cpu())
    assert not row_kernels.row_kernels_supported(_bf16(4, 6, 32)[..., ::2])
    assert mhc_kernels.mhc_kernels_supported(_bf16(5, 4, 12))
    assert not mhc_kernels.mhc_kernels_supported(_bf16(5, 3, 12))
    assert not mhc_kernels.mhc_kernels_supported(_bf16(5, 4, 12).float())
    assert not kernels.routed_experts_supported(_bf16(5, 2, 96), _bf16(4, 512, 96), _bf16(4, 96, 256))


@hardware_test(res=_CUDA, num_cards=1)
def test_widen_rows_matches_float_for_partial_blocks_and_strided_views():
    data = _bf16(2311, 2, 63, seed=3)
    for x in (data, data[:15], data[::2], data[:, 0], data.float()):
        assert torch.equal(row_kernels.widen_rows(x).view(torch.int32), x.float().view(torch.int32))


@hardware_test(res=_CUDA, num_cards=1)
def test_swiglu_kernel_matches_the_eager_activation():
    x = _bf16(67, 2 * 2100, seed=15, scale=4.0)
    x[0, :8] = torch.tensor([9.0, -9.0, 7.0, -7.0, 0.0, 30.0, -30.0, 1.0])
    gate, linear = x.double().chunk(2, dim=-1)
    gate, linear = gate.clamp(max=7.0), linear.clamp(-7.0, 7.0)
    exact = gate * torch.sigmoid(1.702 * gate) * (linear + 1)
    _assert_as_accurate(row_kernels.swiglu7_rows(x), swiglu7(x).to(x.dtype), exact)


@hardware_test(res=_CUDA, num_cards=1)
def test_fused_kernels_keep_the_model_output_and_deterministic_mode_keeps_the_reference(monkeypatch):
    model = Magi2Transformer(_tiny_config()).eval()
    _initialize(model)
    x, text, coords, modality, time_features, valid = _inputs()
    with torch.inference_mode():
        reference = model(x, text, coords, modality, time_features, valid)
        model = model.cuda()
        args = [tensor.cuda() for tensor in (x, text, coords, modality, time_features)]

        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            eager = model(*args, valid)
            assert torch.equal(eager, model(*args, valid))
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn_only)

        monkeypatch.setattr(modeling_module.execution_policy, "deterministic", lambda: False)
        used: list[str] = []

        def track(module, name):
            kernel = getattr(module, name)

            def run(*args, **kwargs):
                used.append(name)
                return kernel(*args, **kwargs)

            monkeypatch.setattr(module, name, run)

        for name in ("rms_norm_rows", "norm_permute_rope", "scale_rows", "swiglu7_rows"):
            track(row_kernels, name)
        for name in ("mhc_mean_square_project", "mhc_sinkhorn", "mhc_pre_mix", "mhc_post_mix"):
            track(mhc_kernels, name)
        fused = model(*args, valid)
        assert torch.equal(fused, model(*args, valid))

        for layer in model.layers:
            monkeypatch.setattr(layer.attention, "_can_overlap_gate", True)
        assert torch.equal(fused, model(*args, valid))
        monkeypatch.setattr(modeling_module, "_optimized_kernels_enabled", lambda _: False)
        calls = len(used)
        unfused = model(*args, valid)
        assert len(used) == calls

    assert set(used) == {
        "rms_norm_rows",
        "norm_permute_rope",
        "scale_rows",
        "swiglu7_rows",
        "mhc_mean_square_project",
        "mhc_sinkhorn",
        "mhc_pre_mix",
        "mhc_post_mix",
    }
    # The kernels move a few BF16 roundings, which the routed layers amplify:
    # the same spread as between the host and the device arithmetic.
    spread = ((eager.cpu() - reference).norm() / reference.norm()).item()
    for output in (fused, unfused):
        assert ((output - eager).norm() / eager.norm()).item() <= max(2 * spread, 0.05)


@hardware_test(res=_CUDA, num_cards=1)
def test_pinned_video_to_host_matches_synchronous_transfer():
    from vllm_omni.diffusion.models.magi2.pipeline import _video_to_host

    x = torch.linspace(-1.2, 1.2, 3 * 33 * 64 * 48, device="cuda", dtype=torch.float32).reshape(3, 33, 64, 48)
    expected = _video_to_host(x, pin_memory=False)
    actual = _video_to_host(x, pin_memory=True)
    assert actual.flags.c_contiguous
    assert (actual == expected).all()


_CUDA_FP8 = {"cuda": ["L4", "B200"]}


@hardware_test(res=_CUDA_FP8, num_cards=1)
def test_fp8_routed_kernels_architecture_guard_strided_scales_and_validation(monkeypatch):
    """Verify SM89+ architecture guard, strided scales, route validation, and BF16/FP8 tile cache separation."""
    from vllm.platforms.interface import DeviceCapability

    moe, x = _moe(), _heads(97)
    config = Magi2MoEConfig(
        num_heads=_HEADS, num_experts=_EXPERTS, top_k=_TOP_K, expert_intermediate_size=_D_EXPERT, online_fp8=True
    )
    quantized = Magi2MultiHeadMoE(_HEADS * _D_HEAD, config, ep_group=moe.ep_group).cuda().eval()
    with torch.inference_mode():
        probs, ids = moe._route(x)
        for name in ("W_gate_up", "W_down"):
            load_fp8_bank(getattr(quantized, name), getattr(quantized, f"{name}_scale"), getattr(moe, name))

        monkeypatch.setattr(
            kernels.current_omni_platform, "get_device_capability", lambda _dev=0: DeviceCapability(major=8, minor=0)
        )
        assert not kernels.routed_experts_supported(
            x, quantized.W_gate_up, quantized.W_down, quantized.W_gate_up_scale, quantized.W_down_scale
        )
        for cap in ((8, 9), (9, 0)):
            monkeypatch.setattr(
                kernels.current_omni_platform,
                "get_device_capability",
                lambda _dev=0, c=cap: DeviceCapability(major=c[0], minor=c[1]),
            )
            assert kernels.routed_experts_supported(
                x, quantized.W_gate_up, quantized.W_down, quantized.W_gate_up_scale, quantized.W_down_scale
            )
        monkeypatch.setattr(kernels.current_omni_platform, "is_cuda", lambda: False)
        assert not kernels.routed_experts_supported(
            x, quantized.W_gate_up, quantized.W_down, quantized.W_gate_up_scale, quantized.W_down_scale
        )
    monkeypatch.undo()

    if not kernels._device_supports_fp8_e4m3(x.device):
        pytest.skip("FP8 Triton routed kernels require CUDA SM89+")

    with torch.inference_mode():
        probs, ids = moe._route(x)
        baseline = kernels.routed_experts(
            x,
            probs,
            ids,
            quantized.W_gate_up,
            quantized.W_down,
            w_gate_up_scale=quantized.W_gate_up_scale,
            w_down_scale=quantized.W_down_scale,
        )
        gu_scale_padded = torch.zeros(
            quantized.W_gate_up_scale.shape[0] * 2,
            quantized.W_gate_up_scale.shape[1] * 2,
            device=x.device,
            dtype=torch.float32,
        )
        gu_scale_padded[::2, ::2].copy_(quantized.W_gate_up_scale)
        dn_scale_padded = torch.zeros(
            quantized.W_down_scale.shape[0] * 2,
            quantized.W_down_scale.shape[1] * 2,
            device=x.device,
            dtype=torch.float32,
        )
        dn_scale_padded[::2, ::2].copy_(quantized.W_down_scale)
        strided_out = kernels.routed_experts(
            x,
            probs,
            ids,
            quantized.W_gate_up,
            quantized.W_down,
            w_gate_up_scale=gu_scale_padded[::2, ::2],
            w_down_scale=dn_scale_padded[::2, ::2],
        )
        assert torch.equal(baseline, strided_out)

        with pytest.raises(ValueError, match="top_k"):
            kernels.routed_experts(x, probs[:, :, :0], ids[:, :, :0], moe.W_gate_up, moe.W_down)
        with pytest.raises(ValueError, match="shape"):
            kernels.routed_experts(x, probs[:1], ids, moe.W_gate_up, moe.W_down)
        with pytest.raises(ValueError, match="device"):
            kernels.routed_experts(x, probs.cpu(), ids, moe.W_gate_up, moe.W_down)
        with pytest.raises(ValueError, match="integer"):
            kernels.routed_experts(x, probs, ids.float(), moe.W_gate_up, moe.W_down)
        assert not kernels.routed_experts_supported(
            torch.empty(4, 0, _D_HEAD, device=x.device, dtype=torch.bfloat16), moe.W_gate_up, moe.W_down
        )

        orig_launch = kernels._launch
        fp8_attempts = []

        def _reject_fp8_first(*args):
            if args[1].dtype == torch.float8_e4m3fn:
                fp8_attempts.append(args[-1])
                if args[-1] == kernels._TILE_CANDIDATES[0]:
                    raise kernels.triton.runtime.errors.OutOfResources(528, 512, "shared memory")
            return orig_launch(*args)

        monkeypatch.setattr(kernels, "_RESOLVED_TILES", {})
        monkeypatch.setattr(kernels, "_launch", _reject_fp8_first)
        bf16_out = kernels.routed_experts(x, probs, ids, moe.W_gate_up, moe.W_down)
        fp8_first = kernels.routed_experts(
            x,
            probs,
            ids,
            quantized.W_gate_up,
            quantized.W_down,
            w_gate_up_scale=quantized.W_gate_up_scale,
            w_down_scale=quantized.W_down_scale,
        )
        fp8_second = kernels.routed_experts(
            x,
            probs,
            ids,
            quantized.W_gate_up,
            quantized.W_down,
            w_gate_up_scale=quantized.W_gate_up_scale,
            w_down_scale=quantized.W_down_scale,
        )
        assert fp8_attempts == [kernels._TILE_CANDIDATES[0], kernels._TILE_CANDIDATES[1], kernels._TILE_CANDIDATES[1]]
        assert kernels._RESOLVED_TILES[(x.device, torch.bfloat16, _D_HEAD, _D_EXPERT)] == kernels._TILE_CANDIDATES[0]
        assert (
            kernels._RESOLVED_TILES[(x.device, torch.float8_e4m3fn, _D_HEAD, _D_EXPERT)] == kernels._TILE_CANDIDATES[1]
        )
        assert torch.equal(fp8_first, fp8_second)
        assert bf16_out.shape == x.shape


@hardware_test(res=_CUDA_FP8, num_cards=1)
def test_fp8_routed_kernels_offset_transposed_scales_and_route_validation():
    """Verify nonzero-offset transposed scales, large-stride weights, and host-side route validation."""
    from vllm_omni.diffusion.models.magi2.layers.cuda.moe_kernels import routed_experts

    device = torch.device("cuda:0")
    if not kernels._device_supports_fp8_e4m3(device):
        pytest.skip("FP8 Triton routed kernels require CUDA SM89+")
    torch.manual_seed(7)
    num_tokens, num_heads, experts_per_head, top_k = 32, 2, 4, 2
    d_head, d_expert = 128, 128
    total_experts = num_heads * experts_per_head

    x = torch.randn((num_tokens, num_heads, d_head), dtype=torch.bfloat16, device=device)
    probs = torch.softmax(torch.randn((num_heads, num_tokens, top_k), device=device), dim=-1)
    indices = torch.randint(0, experts_per_head, (num_heads, num_tokens, top_k), dtype=torch.int64, device=device)

    gu_base = torch.randn((total_experts, 2 * d_expert, d_head), dtype=torch.bfloat16, device=device) * 0.05
    dn_base = torch.randn((total_experts, d_head, d_expert), dtype=torch.bfloat16, device=device) * 0.05
    max_fp8 = torch.finfo(torch.float8_e4m3fn).max
    gu_s_contig = (gu_base.float().abs().amax(dim=-1).clamp(min=1e-6) / max_fp8).float()
    dn_s_contig = (dn_base.float().abs().amax(dim=-1).clamp(min=1e-6) / max_fp8).float()
    w_gu = (gu_base.float() / gu_s_contig.unsqueeze(-1)).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn)
    w_dn = (dn_base.float() / dn_s_contig.unsqueeze(-1)).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn)

    gu_backing = torch.zeros((2 * d_expert * 2 + 5, total_experts * 2 + 3), dtype=torch.float32, device=device)
    gu_scale_view = gu_backing[3 : 3 + 2 * d_expert * 2 : 2, 1 : 1 + total_experts * 2 : 2].t()
    gu_scale_view.copy_(gu_s_contig)
    assert gu_scale_view.storage_offset() > 0
    assert not gu_scale_view.is_contiguous()

    dn_backing = torch.zeros((d_head * 2 + 7, total_experts * 2 + 5), dtype=torch.float32, device=device)
    dn_scale_view = dn_backing[5 : 5 + d_head * 2 : 2, 2 : 2 + total_experts * 2 : 2].t()
    dn_scale_view.copy_(dn_s_contig)
    assert dn_scale_view.storage_offset() > 0
    assert not dn_scale_view.is_contiguous()

    w_gu_pad = torch.empty((total_experts * 2 + 1, 2 * d_expert, d_head), dtype=torch.float8_e4m3fn, device=device)
    w_gu_view = w_gu_pad[1::2]
    w_gu_view.copy_(w_gu)
    assert w_gu_view.storage_offset() > 0 and not w_gu_view.is_contiguous()

    y_contig = routed_experts(x, probs, indices, w_gu, w_dn, w_gate_up_scale=gu_s_contig, w_down_scale=dn_s_contig)
    y_strided = routed_experts(
        x, probs, indices, w_gu_view, w_dn, w_gate_up_scale=gu_scale_view, w_down_scale=dn_scale_view
    )
    torch.testing.assert_close(y_strided, y_contig, atol=0, rtol=0)

    complex_idx = indices.to(torch.complex64)
    with pytest.raises(ValueError, match="integer tensor"):
        routed_experts(x, probs, complex_idx, w_gu, w_dn, w_gate_up_scale=gu_s_contig, w_down_scale=dn_s_contig)

    bad_probs = torch.ones((num_heads, num_tokens, experts_per_head + 1), device=device)
    bad_idx = torch.zeros((num_heads, num_tokens, experts_per_head + 1), dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="cannot exceed experts per head"):
        routed_experts(x, bad_probs, bad_idx, w_gu, w_dn, w_gate_up_scale=gu_s_contig, w_down_scale=dn_s_contig)


@hardware_test(res=_CUDA_FP8, num_cards=1)
def test_fp8_routed_kernels_accept_narrow_uint8_and_int8_ids():
    """Verify uint8 [0..255] with 256 experts and int8 [0..127] with 128 experts match int64."""
    from vllm_omni.diffusion.models.magi2.layers.cuda.moe_kernels import routed_experts

    device = torch.device("cuda:0")
    if not kernels._device_supports_fp8_e4m3(device):
        pytest.skip("FP8 Triton routed kernels require CUDA SM89+")
    torch.manual_seed(19)
    num_tokens, num_heads, top_k, d_head, d_expert = 16, 1, 2, 128, 128
    x = torch.randn((num_tokens, num_heads, d_head), dtype=torch.bfloat16, device=device)
    probs = torch.full((num_heads, num_tokens, top_k), 0.5, dtype=torch.float32, device=device)

    for experts_per_head, idx_dtype, valid_vals in (
        (256, torch.uint8, [0, 1, 127, 255]),
        (128, torch.int8, [0, 1, 63, 127]),
    ):
        w_gu = torch.ones((experts_per_head, 2 * d_expert, d_head), dtype=torch.bfloat16, device=device).to(
            torch.float8_e4m3fn
        )
        w_dn = torch.ones((experts_per_head, d_head, d_expert), dtype=torch.bfloat16, device=device).to(
            torch.float8_e4m3fn
        )
        gu_s = torch.full((experts_per_head, 2 * d_expert), 0.01, dtype=torch.float32, device=device)
        dn_s = torch.full((experts_per_head, d_head), 0.01, dtype=torch.float32, device=device)
        idx = (
            torch.tensor(valid_vals, dtype=idx_dtype, device=device)
            .repeat((num_tokens * top_k + len(valid_vals) - 1) // len(valid_vals))[: num_tokens * top_k]
            .view(num_heads, num_tokens, top_k)
        )
        out = routed_experts(x, probs, idx, w_gu, w_dn, w_gate_up_scale=gu_s, w_down_scale=dn_s)
        ref = routed_experts(x, probs, idx.to(torch.int64), w_gu, w_dn, w_gate_up_scale=gu_s, w_down_scale=dn_s)
        torch.testing.assert_close(out, ref, atol=0, rtol=0)


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize(
    ("rows", "num_modality", "sizes"),
    [
        (0, 1, [0]),
        (1, 1, [1]),
        (63, 1, [63]),
        (64, 1, [64]),
        (65, 1, [65]),
        (131, 1, [131]),
        (131, 3, [0, 65, 66]),
        (301, 3, [100, 101, 100]),
    ],
)
@torch.inference_mode()
def test_mhc_mean_square_project_matches_reference(rows, num_modality, sizes):
    s = _bf16(rows, 4, 6144, seed=11)
    weight = _fp32(num_modality * 24, 4 * 6144, seed=12) * 0.006
    mean, logits = mhc_kernels.mhc_mean_square_project(s, weight, num_modality, sizes)
    assert mean.shape == (rows,) and mean.dtype == torch.float32
    assert logits.shape == (rows, 24) and logits.dtype == torch.float32
    if rows == 0:
        return
    exact_mean = s.double().pow(2).flatten(1).mean(-1)
    w_grouped = weight.double().view(num_modality, 24, -1)
    s_double = s.double().flatten(1)
    exact_logits = torch.cat(
        [part @ w_grouped[idx].t() for idx, part in enumerate(s_double.split(sizes)) if part.shape[0]],
        dim=0,
    )
    torch.testing.assert_close(mean.double(), exact_mean, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logits.double(), exact_logits, rtol=1e-4, atol=1e-4)


@hardware_test(res=_CUDA, num_cards=1)
@torch.inference_mode()
def test_mhc_pre_dispatch_and_parity(monkeypatch):
    rows = 131
    sizes = [0, 65, 66]
    layer = modeling_module.Magi2HyperConnection(modeling_module.Magi2Config(), 3).cuda().eval()
    layer.proj.weight.copy_(_fp32(*layer.proj.weight.shape, seed=19) * 0.006)
    layer.bias.copy_(_fp32(*layer.bias.shape, seed=20) * 0.1)
    s = _bf16(rows, 4, 6144, seed=21)
    modality = torch.repeat_interleave(torch.arange(3), torch.tensor(sizes))
    ctx = modeling_module.ForwardContext(modality, rows, [rows])

    monkeypatch.setattr(modeling_module.execution_policy, "deterministic", lambda: False)
    hits: list[str] = []
    for name in ("try_mhc_mean_square_project", "mhc_mean_square"):
        orig = getattr(mhc_kernels, name)

        def _record(*a, _n=name, _f=orig, **kw):
            hits.append(_n)
            return _f(*a, **kw)

        monkeypatch.setattr(mhc_kernels, name, _record)

    fused = layer.pre(s, ctx)
    assert hits == ["try_mhc_mean_square_project"]

    hits.clear()
    monkeypatch.setattr(mhc_kernels, "try_mhc_mean_square_project", lambda *a, **kw: None)
    fallback = layer.pre(s, ctx)
    assert hits == ["mhc_mean_square"]
    for actual, expected in zip(fused, fallback, strict=True):
        assert actual.dtype == expected.dtype == torch.bfloat16 and actual.shape == expected.shape
        assert (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-8) < 1e-3

    single_layer = modeling_module.Magi2HyperConnection(modeling_module.Magi2Config(), 1).cuda().eval()
    single_layer.proj.weight.copy_(_fp32(*single_layer.proj.weight.shape, seed=24) * 0.006)
    single_layer.bias.copy_(_fp32(*single_layer.bias.shape, seed=25) * 0.1)
    single_out = single_layer.pre(s, ctx)
    assert all(t.dtype == torch.bfloat16 for t in single_out)


@hardware_test(res=_CUDA, num_cards=1)
@torch.inference_mode()
def test_mhc_mean_square_project_rejects_invalid_inputs(monkeypatch):
    s = _bf16(8, 4, 6144, seed=15)
    w = _fp32(24, 4 * 6144, seed=16)
    assert mhc_kernels.mhc_mean_square_project_supported(s, w, 1)
    assert not mhc_kernels.mhc_mean_square_project_supported(s.flatten(1), w, 1)
    assert not mhc_kernels.mhc_mean_square_project_supported(s, w, 0)
    assert not mhc_kernels.mhc_mean_square_project_supported(s, _fp32(73, 4 * 6144, seed=22), 3)
    assert not mhc_kernels.mhc_mean_square_project_supported(s, _fp32(80, 4 * 6144, seed=17), 1)
    assert mhc_kernels.try_mhc_mean_square_project(s, _fp32(73, 4 * 6144, seed=22), 3, [2, 3, 3]) is None
    with pytest.raises(ValueError, match="unsupported"):
        mhc_kernels.mhc_mean_square_project(s.flatten(1), w, 1, [8])
    with pytest.raises(ValueError, match="unsupported"):
        mhc_kernels.mhc_mean_square_project(s, w, 0, [])
    with pytest.raises(ValueError, match="unsupported"):
        mhc_kernels.mhc_mean_square_project(s, _fp32(80, 4 * 6144, seed=17), 1, [8])
    with pytest.raises(ValueError, match="non-negative"):
        mhc_kernels.mhc_mean_square_project(s, w, 1, [3, 5])
    with pytest.raises(ValueError, match="non-negative"):
        mhc_kernels.mhc_mean_square_project(s, _fp32(72, 4 * 6144, seed=18), 3, [10, -2, 0])

    layer = modeling_module.Magi2HyperConnection(modeling_module.Magi2Config(), 3).cuda().eval()
    layer.proj.weight = torch.nn.Parameter(_fp32(73, 4 * 6144, seed=23))
    monkeypatch.setattr(modeling_module.execution_policy, "deterministic", lambda: False)
    hits: list[str] = []
    orig = mhc_kernels.mhc_mean_square

    def _record_fallback(*a, **kw):
        hits.append("fallback")
        return orig(*a, **kw)

    monkeypatch.setattr(mhc_kernels, "mhc_mean_square", _record_fallback)
    monkeypatch.setattr(layer.proj, "forward", lambda x, sizes: torch.zeros((x.shape[0], 24), device=x.device))
    ctx = modeling_module.ForwardContext(torch.zeros(8, dtype=torch.long), 8, [8])
    layer.pre(s, ctx)
    assert hits == ["fallback"]


@hardware_test(res=_CUDA, num_cards=1)
@torch.inference_mode()
def test_mhc_mean_square_project_bounds_memory():
    rows = 16384
    s = _bf16(rows, 4, 6144, seed=13)
    weight = _fp32(24, 4 * 6144, seed=14) * 0.006
    torch.accelerator.synchronize()
    base_mem = torch.accelerator.memory_allocated()
    torch.accelerator.reset_peak_memory_stats()
    mean, logits = mhc_kernels.mhc_mean_square_project(s, weight, 1, [rows])
    torch.accelerator.synchronize()
    peak_delta = torch.accelerator.max_memory_allocated() - base_mem
    assert mean.shape == (rows,) and logits.shape == (rows, 24)
    assert peak_delta < (64 << 20)
