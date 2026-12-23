# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2-specific Ascend RMSNorm, RoPE and mHC kernels."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.layers.mhc import MHCMix, sinkhorn_knopp
from vllm_omni.diffusion.models.magi2.common_layers import ModalityDispatcher
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2NpuOptions, Magi2PreviewConfig
from vllm_omni.diffusion.models.magi2.layers.native.normalization import (
    MultiModalityRMSNorm as NativeMultiModalityRMSNorm,
)
from vllm_omni.diffusion.models.magi2.layers.native.rope import apply_rotary_emb as native_apply_rotary_emb
from vllm_omni.diffusion.models.magi2.layers.npu import mhc as npu_mhc
from vllm_omni.diffusion.models.magi2.layers.npu import normalization as npu_normalization
from vllm_omni.diffusion.models.magi2.layers.npu import rope as npu_rope
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2TransformerLayer
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.sampler_magi2 import Magi2PreviewSampler
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.fixture
def npu_runtime():
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an available NPU")
    return torch_npu


def _norm_pair(dim=64, *, num_modality=1, num_patterns=1, out_dtype=None):
    kwargs = dict(eps=1e-5, num_modality=num_modality, num_patterns=num_patterns, out_dtype=out_dtype)
    reference = NativeMultiModalityRMSNorm(dim, **kwargs)
    adapter = npu_normalization.MultiModalityRMSNorm(dim, **kwargs)
    with torch.no_grad():
        reference.weight.copy_(torch.linspace(-0.4, 0.6, reference.weight.numel()))
        adapter.load_state_dict(reference.state_dict())
    return reference, adapter


@pytest.mark.cpu
def test_npu_rmsnorm_cpu_inputs_match_native():
    reference, adapter = _norm_pair(num_modality=3, out_dtype=torch.float32)
    x = torch.randn(5, 2, 64, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
    dispatcher = ModalityDispatcher(torch.tensor([0, 0, 2, 2, 2]), 3)

    with torch.no_grad():
        expected = reference(x, dispatcher)
        actual = adapter(x, dispatcher)

    assert actual.shape == x.shape and actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize(
    "group_sizes,heads,out_dtype",
    [
        pytest.param((5,), None, None, id="single-modality-hidden"),
        pytest.param((2, 1, 2), 2, torch.float32, id="multimodal-qk-fp32-output"),
        pytest.param((2, 0, 3), 2, None, id="multimodal-empty-group"),
    ],
)
@pytest.mark.parametrize("use_bf16", [False, True])
def test_real_npu_rmsnorm_matches_native(mocker, npu_runtime, group_sizes, heads, out_dtype, use_bf16):
    reference, adapter = _norm_pair(num_modality=len(group_sizes), out_dtype=out_dtype)
    adapter.use_bf16_input = use_bf16
    shape = (sum(group_sizes), 64) if heads is None else (sum(group_sizes), heads, 64)
    x = torch.randn(shape, generator=torch.Generator().manual_seed(11)).to(torch.bfloat16)
    modalities = torch.cat([torch.full((size,), index, dtype=torch.int64) for index, size in enumerate(group_sizes)])
    dispatcher = ModalityDispatcher(modalities, len(group_sizes))
    device_dispatcher = ModalityDispatcher(modalities.to("npu"), len(group_sizes))
    adapter = adapter.to("npu")
    provider = mocker.spy(npu_runtime, "npu_rms_norm")

    with torch.no_grad():
        expected = reference(x, dispatcher)
        actual = adapter(x.to("npu"), device_dispatcher)

    assert provider.call_count == sum(size > 0 for size in group_sizes)
    weights = reference.weight.view(len(group_sizes), 64) + 1.0
    nonempty = [index for index, size in enumerate(group_sizes) if size]
    for call, index in zip(provider.call_args_list, nonempty, strict=True):
        expected_dtype = torch.bfloat16 if use_bf16 and out_dtype != torch.float32 else torch.float32
        assert call.args[0].dtype == expected_dtype
        assert call.args[0].shape[0] == group_sizes[index]
        assert call.kwargs["epsilon"] == 1e-5
        assert call.kwargs["gamma"].dtype == torch.float32
        torch.testing.assert_close(call.kwargs["gamma"].cpu(), weights[index], rtol=0, atol=0)
    assert actual.shape == x.shape and actual.dtype == (out_dtype or x.dtype)
    assert torch.isfinite(actual).all()
    tolerance = dict(rtol=2e-5, atol=3e-6) if out_dtype == torch.float32 else dict(rtol=1e-2, atol=2e-3)
    torch.testing.assert_close(actual.cpu(), expected, **tolerance)
    torch.testing.assert_close(adapter.weight.cpu(), reference.weight, rtol=0, atol=0)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
def test_real_npu_rmsnorm_bf16_input_flag_parity(mocker, npu_runtime):
    """Compare BF16 and FP32 inputs on the tested NPU runtime."""
    reference, adapter = _norm_pair(dim=64)
    x = torch.randn(17, 64, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    adapter = adapter.to("npu")
    provider = mocker.spy(npu_runtime, "npu_rms_norm")

    with torch.no_grad():
        expected = reference(x)

        assert not adapter.use_bf16_input
        flag_off = adapter(x.to("npu"))

        adapter.use_bf16_input = True
        flag_on = adapter(x.to("npu"))

    assert provider.call_args_list[0].args[0].dtype == torch.float32
    assert provider.call_args_list[-1].args[0].dtype == torch.bfloat16
    assert torch.equal(flag_on, flag_off)
    torch.testing.assert_close(flag_off.cpu(), expected, rtol=1e-2, atol=2e-3)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize(
    "shape,dim,num_patterns",
    [
        pytest.param((5, 2, 32), 64, 1, id="split-features"),
        pytest.param((5, 2, 64), 64, 2, id="multiple-patterns"),
    ],
)
def test_npu_rmsnorm_unsupported_layouts_use_native(mocker, npu_runtime, shape, dim, num_patterns):
    reference, adapter = _norm_pair(dim, num_patterns=num_patterns, out_dtype=torch.float32)
    x = torch.randn(shape, generator=torch.Generator().manual_seed(13)).to(torch.bfloat16)
    provider = mocker.spy(npu_runtime, "npu_rms_norm")

    with torch.no_grad():
        expected = reference(x)
        actual = adapter.to("npu")(x.to("npu"))

    provider.assert_not_called()
    assert actual.shape == x.shape and actual.dtype == torch.float32
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=3e-6)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("angle_ndim", [2, 3])
def test_real_npu_rope_fp32_partial_rotation_matches_native(mocker, npu_runtime, angle_ndim):
    generator = torch.Generator().manual_seed(17)
    # MAGI-2 normalizes Q/K to FP32 and casts to checkpoint dtype after RoPE.
    x = torch.randn(1, 11, 3, 128, generator=generator)
    angles = torch.randn(11, 48, generator=generator)
    cos, sin = angles.cos(), angles.sin()
    if angle_ndim == 3:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    expected = native_apply_rotary_emb(x, cos, sin)
    device_x = x.to("npu").transpose(1, 2).contiguous().transpose(1, 2)
    assert not device_x.is_contiguous()
    provider = mocker.spy(npu_rope, "apply_rotary_emb_torch_npu")
    fallback = mocker.spy(npu_rope, "native_apply_rotary_emb")

    with torch.inference_mode():
        actual = npu_rope.apply_rotary_emb(device_x, cos.to("npu"), sin.to("npu"))

    provider.assert_called_once()
    fallback.assert_not_called()
    args, kwargs = provider.call_args
    assert args[0].shape == (1, 11, 3, 96) and args[0].is_contiguous()
    assert all(tensor.dtype == torch.float32 for tensor in args)
    assert kwargs == {"interleaved": False, "half_head_dim": True}
    assert actual.shape == x.shape and actual.dtype == torch.float32
    assert torch.equal(actual[..., 96:], device_x[..., 96:])
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(device_x.cpu(), x, rtol=0, atol=0)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize(
    "batch,shared_angles,interleaved",
    [
        pytest.param(2, False, False, id="batch-specific-angles"),
        pytest.param(1, True, True, id="interleaved"),
    ],
)
def test_npu_rope_unsupported_contracts_use_native(mocker, npu_runtime, batch, shared_angles, interleaved):
    generator = torch.Generator().manual_seed(23)
    x = torch.randn(batch, 11, 3, 128, generator=generator)
    angle_shape = (11, 48) if shared_angles else (batch, 11, 48)
    angles = torch.randn(angle_shape, generator=generator)
    cos, sin = angles.cos(), angles.sin()
    expected = native_apply_rotary_emb(x, cos, sin, interleaved=interleaved)
    provider = mocker.spy(npu_rope, "apply_rotary_emb_torch_npu")
    fallback = mocker.spy(npu_rope, "native_apply_rotary_emb")

    with torch.inference_mode():
        actual = npu_rope.apply_rotary_emb(x.to("npu"), cos.to("npu"), sin.to("npu"), interleaved=interleaved)

    provider.assert_not_called()
    fallback.assert_called_once()
    assert actual.shape == x.shape and actual.dtype == torch.float32
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.cpu
@pytest.mark.parametrize("interleaved", [False, True])
def test_npu_rope_cpu_inputs_use_native(mocker, interleaved):
    generator = torch.Generator().manual_seed(29)
    x = torch.randn(1, 7, 2, 64, generator=generator)
    angles = torch.randn(7, 24, generator=generator)
    cos, sin = angles.cos(), angles.sin()
    expected = native_apply_rotary_emb(x, cos, sin, interleaved=interleaved)
    provider = mocker.spy(npu_rope, "apply_rotary_emb_torch_npu")
    fallback = mocker.spy(npu_rope, "native_apply_rotary_emb")

    actual = npu_rope.apply_rotary_emb(x, cos, sin, interleaved=interleaved)

    provider.assert_not_called()
    fallback.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_real_npu_mhc_post_residual_split_matches_native(monkeypatch, mocker, npu_runtime, out_dtype):
    tokens = 37
    rng = torch.Generator().manual_seed(17)
    projection = torch.randn(tokens, 24, generator=rng)
    _, post_logits, residual_logits = projection.to("npu").split((4, 4, 16), dim=-1)
    bias_post = torch.randn(4, generator=rng).to("npu")
    bias_residual = torch.randn(4, 4, generator=rng).to("npu")
    post = (torch.tensor([0.5], device="npu"), bias_post, post_logits)
    residual = (torch.tensor([0.75], device="npu"), bias_residual, residual_logits.view(tokens, 4, 4))
    handler = npu_mhc.MHCHandler(4, 3072)
    split = mocker.spy(npu_mhc, "try_mhc_post_residual_split")
    sinkhorn = mocker.spy(npu_mhc, "try_mhc_sinkhorn")

    with torch.inference_mode():
        reference = handler.compute_post_residual(post, residual, out_dtype=out_dtype)
        split.assert_not_called()

        handler.options = Magi2NpuOptions(sinkhorn=True)
        actual = handler.compute_post_residual(post, residual, out_dtype=out_dtype)
        split.assert_called_once()
        sinkhorn.assert_called_once()

    torch.testing.assert_close(actual[0], reference[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], reference[1], rtol=2e-3, atol=1e-4)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
def test_sinkhorn_op_numerical_contract_on_device(npu_runtime, monkeypatch):
    rng = torch.Generator().manual_seed(3)
    bounded = torch.randn(4096, 4, 4, generator=rng).npu()
    op = npu_mhc.try_mhc_sinkhorn(bounded, iterations=20, epsilon=1e-12)
    assert op is not None
    reference = sinkhorn_knopp(bounded, 20, 1e-12)
    torch.testing.assert_close(op, reference, rtol=2e-3, atol=1e-4)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("dim", [1, 2])
def test_sinkhorn_degenerate_sums_attempt_fusion(npu_runtime, monkeypatch, mocker, dim):
    handler = npu_mhc.MHCHandler(4, 3072)
    handler.options = Magi2NpuOptions(sinkhorn=True)
    logits = torch.zeros(16, 4, 4, dtype=torch.float32, device="npu")
    logits[-1].narrow(dim - 1, 1, 3).fill_(-1e9)
    post = torch.ones(16, 4, device="npu")
    raw = npu_runtime.npu_mhc_sinkhorn(logits.transpose(-1, -2).contiguous(), eps=0.0, num_iters=20, out_flag=0)[
        0
    ].transpose(-1, -2)
    op = mocker.spy(npu_runtime, "npu_mhc_sinkhorn")
    _, actual = handler.compute_post_residual_from_gates(post, logits, out_dtype=torch.float32)
    op.assert_called_once()
    expected = raw if torch.isfinite(raw).all() else sinkhorn_knopp(logits, 20, 1e-12)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_sampler_rejects_invalid_sinkhorn_before_unpack(npu_runtime, monkeypatch, mocker, invalid):
    good = torch.full((16, 4, 4), 0.25, device="npu")
    bad = good.clone()
    bad[0, 0, 0] = invalid
    op = mocker.patch.object(npu_runtime, "npu_mhc_sinkhorn", side_effect=[(bad,), (good,), (good,), (good,)])
    proxy = mocker.Mock()
    proxy.process_input.return_value.model_args = ()
    group = Magi2ParallelGroup(None, 1, 0)

    def forward():
        for _ in range(2):
            assert npu_mhc.try_mhc_sinkhorn(good, iterations=20, epsilon=1e-12) is not None
        return good

    sampler = Magi2PreviewSampler(forward, proxy, device="npu", sinkhorn_group=group, sinkhorn_enabled=True)
    with pytest.raises(FloatingPointError, match="non-finite"):
        sampler.forward(None)
    assert op.call_count == 2
    proxy.process_output.assert_not_called()
    sampler.forward(None)
    proxy.process_output.assert_called_once()


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_sinkhorn_nonfinite_vendor_result_retries_eager(npu_runtime, monkeypatch, mocker, invalid):
    handler = npu_mhc.MHCHandler(4, 3072)
    handler.options = Magi2NpuOptions(sinkhorn=True)
    logits = torch.zeros(16, 4, 4, dtype=torch.float32, device="npu")
    bad = torch.full_like(logits, 0.25)
    bad[0, 0, 0] = invalid
    op = mocker.patch.object(npu_runtime, "npu_mhc_sinkhorn", return_value=(bad,))
    post = torch.ones(16, 4, device="npu")
    _, actual = handler.compute_post_residual_from_gates(post, logits, out_dtype=torch.float32)
    op.assert_called_once()
    torch.testing.assert_close(actual, sinkhorn_knopp(logits, 20, 1e-12), rtol=0, atol=0)
    alpha = torch.ones(1, device="npu")
    split = npu_mhc.try_mhc_post_residual_split(
        (alpha, post[0], post),
        (alpha, logits[0], logits),
        scale=1.0,
        iterations=20,
        epsilon=1e-12,
        out_dtype=torch.float32,
    )
    assert split is not None and op.call_count == 2
    torch.testing.assert_close(split[1], actual, rtol=0, atol=0)
    mocker.patch.object(npu_mhc, "sinkhorn_knopp", return_value=bad)
    mocker.patch.object(npu_mhc.dist, "is_initialized", return_value=False)
    with pytest.raises(FloatingPointError, match="non-finite"):
        handler.compute_post_residual_from_gates(post, logits, out_dtype=torch.float32)
    mocker.patch.object(npu_mhc.dist, "is_initialized", return_value=True)
    mocker.patch.object(npu_mhc.dist, "get_world_size", return_value=2)
    with pytest.raises(SystemExit, match="non-finite"):
        handler.compute_post_residual_from_gates(post, logits, out_dtype=torch.float32)


@pytest.mark.cpu
def test_overlap_mismatch_flag_agreed_over_ulysses_group(monkeypatch):
    """The plain-vs-overlap fallback decision must be collective.

    ``torch.equal`` only sees this rank's shard: without the reduction, one
    rank whose shard matched would keep the chunked exchange while a
    mismatching rank goes plain(), splitting the group across two different
    collective sequences and hanging the next all-to-all.
    """

    from types import SimpleNamespace

    import vllm_omni.diffusion.models.magi2.attention as magi2_attention

    group = SimpleNamespace(world_size=2, group=object())
    device = torch.device("cpu")

    monkeypatch.setattr(magi2_attention.dist, "is_available", lambda: True)
    monkeypatch.setattr(magi2_attention.dist, "is_initialized", lambda: True)

    def fake_all_reduce(remote_mismatch):
        def reduce(flag, op=None, group=None):
            flag.fill_(max(int(flag.item()), remote_mismatch))

        return reduce

    monkeypatch.setattr(magi2_attention.dist, "all_reduce", fake_all_reduce(1))
    assert magi2_attention._overlap_mismatch_agreed(False, device, group) is True

    monkeypatch.setattr(magi2_attention.dist, "all_reduce", fake_all_reduce(0))
    assert magi2_attention._overlap_mismatch_agreed(False, device, group) is False

    monkeypatch.setattr(magi2_attention.dist, "all_reduce", fake_all_reduce(0))
    assert magi2_attention._overlap_mismatch_agreed(True, device, group) is True

    solo = SimpleNamespace(world_size=1, group=None)
    assert magi2_attention._overlap_mismatch_agreed(True, device, solo) is True
    monkeypatch.setattr(magi2_attention.dist, "is_initialized", lambda: False)
    assert magi2_attention._overlap_mismatch_agreed(True, device, group) is True


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@torch.inference_mode()
def test_real_npu_mhc_post_matches_native(npu_runtime, monkeypatch, mocker):
    monkeypatch.setattr(npu_mhc, "_FAILED_MHC_KERNELS", set())
    rng = torch.Generator().manual_seed(42)

    def bounded(*shape):
        return torch.rand(*shape, generator=rng).to(device="npu", dtype=torch.bfloat16)

    args = (bounded(32, 4, 3072), bounded(32, 3072), bounded(32, 4), bounded(32, 4, 4))
    handler = npu_mhc.MHCHandler(4, 3072)
    handler.options = Magi2NpuOptions(mhc_post=True)
    vendor = mocker.spy(npu_runtime, "npu_mhc_post")
    actual = handler.hyper_connect(*args)
    vendor.assert_called_once()
    assert actual is vendor.spy_return
    torch.testing.assert_close(actual, MHCMix.forward_native(*args), atol=0.01, rtol=0.016)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@torch.inference_mode()
def test_real_npu_mhc_pre_matches_eager(npu_runtime, monkeypatch, mocker):
    monkeypatch.setattr(npu_mhc, "_FAILED_MHC_KERNELS", set())
    rng = torch.Generator().manual_seed(13)
    layer = Magi2TransformerLayer.__new__(Magi2TransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.config = Magi2PreviewConfig(hidden_size=3072, npu=Magi2NpuOptions(mhc_pre=True))
    layer._init_mhc(num_modality=1)
    layer.mhc_phi_fused_attn.normal_(generator=rng)
    for name in ("pre", "post", "res"):
        getattr(layer, f"mhc_alpha_{name}_attn").fill_(0.25)
        getattr(layer, f"mhc_bias_{name}_attn").uniform_(-0.5, 0.5, generator=rng)
    layer.to("npu")
    streams = torch.rand(32, 4, 3072, generator=rng).to(device="npu", dtype=torch.bfloat16)
    vendor = mocker.spy(npu_runtime, "npu_mhc_pre")
    fused = layer._branch_logits(streams, "attn", None)
    vendor.assert_called_once()
    assert isinstance(fused, npu_mhc.MHCFusedPre)
    layer._fused_pre = None
    logits = layer._branch_logits(streams, "attn", None)
    expected = layer._branch_input(streams, "attn", logits)
    torch.testing.assert_close(fused.branch_input, expected, atol=0.01, rtol=0.016)
    _, post, residual = logits
    scale = layer.mhc_handler.matmul_scale
    post = 2 * torch.sigmoid(layer.mhc_alpha_post_attn * scale * post + layer.mhc_bias_post_attn)
    residual = layer.mhc_alpha_res_attn * scale * residual + layer.mhc_bias_res_attn
    torch.testing.assert_close(fused.post_coefficients, post, atol=1e-4, rtol=0.002)
    torch.testing.assert_close(fused.gated_residual, residual, atol=1e-4, rtol=0.002)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
def test_pre_failure_skips_projection_in_next_layer(npu_runtime, monkeypatch, mocker):
    monkeypatch.setattr(npu_mhc, "_FAILED_MHC_KERNELS", set())
    monkeypatch.setattr(npu_mhc, "_cache_mhc_kernel_failure", lambda key, error: npu_mhc._FAILED_MHC_KERNELS.add(key))
    vendor = mocker.patch.object(npu_runtime, "npu_mhc_pre", side_effect=RuntimeError("unsupported"), create=True)
    with torch.device("npu"), torch.inference_mode():
        streams = torch.ones(8, 4, 64, dtype=torch.bfloat16)
        for idx in range(2):
            layer = Magi2TransformerLayer.__new__(Magi2TransformerLayer)
            torch.nn.Module.__init__(layer)
            layer.config = Magi2PreviewConfig(hidden_size=64, npu=Magi2NpuOptions(mhc_pre=True))
            layer._init_mhc(num_modality=1)
            if idx:
                layer.mhc_phi_fused_attn = None
            assert layer._fused_pre(layer, streams, "attn") is None
            assert not layer.mhc_handler._pre_projections
    vendor.assert_called_once()


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("enabled", [False, True], ids=["unset", "enabled"])
def test_npu_fused_qkv_startup(npu_runtime, enabled):
    """Import the model in a fresh interpreter because the fusion switch is read at import time."""
    from vllm_omni.platforms.npu import is_a5

    if not is_a5():
        pytest.skip("requires Ascend 950")

    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    code = "from vllm_omni.diffusion.models.magi2 import modeling_magi2\n"
    if enabled:
        env["MAGI2_NORM_ROPE"] = "1"
        code += "from vllm_omni.diffusion.models.magi2.layers.npu.norm_rope import try_fused_qkv\n"
        code += "assert modeling_magi2.try_fused_qkv is try_fused_qkv"
    else:
        env.pop("MAGI2_NORM_ROPE", None)
        code += "assert modeling_magi2.try_fused_qkv is None"
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[4],
        env=env,
        check=True,
        timeout=300,
    )


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("num_modality", [1, 3])
@torch.inference_mode()
def test_npu_fused_qkv_project(monkeypatch, npu_runtime, num_modality):
    """Compare the same projections against the reference with non-identity token order.

    With a grid of two, output row 0 reads grouped row 3 and the last launch has one row.
    """
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.magi2 import modeling_magi2
    from vllm_omni.diffusion.models.magi2.layers.npu import norm_rope

    if not norm_rope.is_a5():
        pytest.skip("requires Ascend 950")

    gen = torch.Generator().manual_seed(42)
    dispatcher = ModalityDispatcher(torch.tensor([2, 0, 1, 0, 2], device="npu"), 3)
    packed = torch.randn(5, 9216, generator=gen).to(device="npu", dtype=torch.bfloat16)
    gates = torch.randn(5, 24, generator=gen).to(packed)
    angles = torch.randn(5, 48, generator=gen)
    rope = torch.cat((angles.sin(), angles.cos()), dim=-1).to("npu")
    norms = [_norm_pair(128, num_modality=num_modality, out_dtype=torch.float32)[1].to("npu") for _ in range(2)]
    norms[1].weight.neg_()
    attention = SimpleNamespace(
        tp_group=SimpleNamespace(world_size=1),
        num_heads_q=24,
        num_heads_kv=24,
        head_dim=128,
        q_size=3072,
        kv_size=3072,
        config=SimpleNamespace(params_dtype=torch.bfloat16),
        pre_norm=lambda x, d: x,
        linear_g=lambda x, d: gates,
        linear_qkv=lambda x, d: packed,
        q_norm=norms[0],
        k_norm=norms[1],
    )

    def project():
        return modeling_magi2.Magi2Attention.project(attention, packed, rope, dispatcher)

    monkeypatch.setattr(modeling_magi2, "try_fused_qkv", None)
    expected = project()

    def unexpected_fusion(*args, **kwargs):
        pytest.fail("The projection must bypass the fused adapter under TP or compilation")

    with monkeypatch.context() as mp:
        mp.setattr(modeling_magi2, "try_fused_qkv", unexpected_fusion)
        mp.setattr(attention.tp_group, "world_size", 2)
        torch.testing.assert_close(project(), expected, rtol=0, atol=0)
    with monkeypatch.context() as mp:
        mp.setattr(modeling_magi2, "try_fused_qkv", unexpected_fusion)
        mp.setattr(torch.compiler, "is_compiling", lambda: True)
        torch.testing.assert_close(project(), expected, rtol=0, atol=0)

    monkeypatch.setattr(modeling_magi2, "try_fused_qkv", norm_rope.try_fused_qkv)
    with monkeypatch.context() as mp:
        mp.setattr(norm_rope, "extract_slice", None)
        torch.testing.assert_close(project(), expected, rtol=0, atol=0)
    assert norm_rope.try_fused_qkv(packed, rope[:, :48], dispatcher, *norms, packed.dtype) is None
    assert norm_rope.try_fused_qkv(packed, rope, dispatcher, *norms, torch.float32) is None
    strided = packed.t().contiguous().t()
    assert norm_rope.try_fused_qkv(strided, rope, dispatcher, *norms, packed.dtype) is None
    with monkeypatch.context() as mp:
        mp.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        assert norm_rope.try_fused_qkv(packed, rope, dispatcher, *norms, packed.dtype) is None
        torch.testing.assert_close(project(), expected, rtol=0, atol=0)

    if not norm_rope._has_ascend_triton():
        pytest.skip("requires Triton Ascend with CANN slice intrinsics")
    monkeypatch.setattr(dispatcher, "inverse_permute", lambda x: pytest.fail("unexpected native fallback"))
    for limit in (norm_rope._MAX_GRID, 2):
        monkeypatch.setattr(norm_rope, "_MAX_GRID", limit)
        actual = project()
        assert actual[3].shape == (5, 24, 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
